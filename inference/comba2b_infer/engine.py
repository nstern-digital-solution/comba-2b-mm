"""Generation engine: one request -> text, images and audio, all produced by comba-2b-mm itself.

Generation engine without any web-page event protocol, time budgets, stop flags or previews. Decoding rules (everything else is the model's own distribution, nothing re-ranked or rewritten):

  * at a text position: candidates = the whole text space [0, 131072), which holds BOI/BOA/BOV and every control
    token, so the model can open an image or audio block by itself. EOT ends the document; in the chat layout the
    model's own turn end (id 17) ends the answer. A video block is not supported: generation stops there.
  * after BOI: the resolution token is sampled among the 9 resolution tokens, then the quality token among the 5 level
    tokens, then exactly k image codes (k = the level's code count); EOI is appended by the grammar. The size and/or the
    quality can be fixed instead.
  * after BOA: audio codes + EOA, at most `max_audio_codes`.
mode "image" / "speech" opens the BOI / BOA block right after the prompt (the interface, not the model, does that).

`model` must provide .session() -> object with .feed(tokens) -> next-token logits (torch tensor or numpy), .forwards, .ids
(comba2b_infer.model.Comba2B does). `codec` must provide decode_image / decode_audio (+ encode_* for media in the prompt)
and may be None for text-only use.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import format as F
from . import sampling as S


@dataclass
class Settings:
    temperature: float = 0.9
    top_p: float = 0.95
    max_new_tokens: int = 192
    max_audio_codes: int = 750          # 10 s
    seed: int = 0
    res: int | None = None              # image size index (None = the model chooses); see spec.resolutions
    level: int | None = None            # image quality index (None = the model chooses); see spec.image_levels
    repetition_penalty: float = 1.0     # text only


@dataclass
class Segment:
    kind: str                           # text | tag | image | audio
    text: str = ""                      # text / tag name
    data: dict = field(default_factory=dict)


class Engine:
    def __init__(self, model, codec, tok=None, spec=None, fmt: str = "chat"):
        if fmt not in ("chat", "base"):
            raise ValueError("fmt must be chat or base")
        self.model, self.codec, self.fmt = model, codec, fmt
        self.tok = tok or (codec.tok if codec is not None else F.load_tokenizer())
        self.spec = spec or (codec.spec if codec is not None else F.load_spec())
        sp = self.spec
        self.cand_text = np.arange(0, F.TEXT_VOCAB, dtype=np.int64)
        self.cand_image = np.arange(F.IMAGE_BASE, F.IMAGE_BASE + F.IMAGE_CODES, dtype=np.int64)
        self.cand_audio = np.concatenate([np.arange(F.AUDIO_BASE, F.AUDIO_BASE + F.AUDIO_CODES, dtype=np.int64),
                                          np.array([sp.EOA], dtype=np.int64)])
        self.res_tokens = [sp.res_token(r) for r in range(len(sp.resolutions))]
        self.level_tokens = [sp.img_level_token(L) for L in range(len(sp.image_levels))]
        self.names = {sp.BOS: "<|bos|>", sp.BOI: "<|boi|>", sp.EOI: "<|eoi|>", sp.BOA: "<|boa|>", sp.EOA: "<|eoa|>",
                      sp.BOV: "<|bov|>", sp.EOV: "<|eov|>"}
        self.names.update({t: "<|res_%d|>" % r for t, r in sp.res_of_token.items()})
        self.names.update({t: "<|img_q%d|>" % L for t, L in sp.level_of_token.items()})
        self.names.update({t: "<|fps_%d|>" % f for t, f in sp.fps_of_token.items()})

    # -- the document ----------------------------------------------------------------------------------
    def build_document(self, turns):
        enc_i = self.codec.encode_image if self.codec is not None and self.codec.image is not None else None
        enc_a = self.codec.encode_audio if self.codec is not None and self.codec.audio is not None else None
        return F.build_document(self.tok, self.spec, turns, self.fmt, image_encoder=enc_i, audio_encoder=enc_a)

    # -- one request -----------------------------------------------------------------------------------
    def generate(self, turns, mode: str = "auto", settings: Settings | None = None):
        """Generator of Segment objects; the last item yielded is Segment('done', data={...stats...})."""
        if mode not in ("auto", "image", "speech"):
            raise ValueError("mode must be auto, image or speech")
        st = settings or Settings()
        sp = self.spec
        ids = self.build_document(turns)
        rng = np.random.default_rng(st.seed)
        sess = self.model.session()
        stats = {"new_tokens": 0, "image_codes": 0, "audio_codes": 0, "images": 0, "prompt_tokens": len(ids), "seed": st.seed}
        stop_reason, dec, seen = "max_tokens", None, set()
        pending = ids                                  # tokens not yet fed to the model
        force = {"image": sp.BOI, "speech": sp.BOA}.get(mode)

        def flush():
            nonlocal dec
            out = []
            if dec is not None:
                rest = dec.flush()
                if rest:
                    out.append(Segment("text", rest))
                dec = None
            return out

        while True:
            if force is not None:
                nxt, force = force, None
            else:
                if stats["new_tokens"] >= st.max_new_tokens:
                    stop_reason = "max_tokens"
                    break
                lg = sess.feed(pending)
                pending = []
                nxt = S.pick(lg, self.cand_text, st.temperature, st.top_p, rng, seen, st.repetition_penalty, penalise=True)
                stats["new_tokens"] += 1
            if nxt == F.EOT or (self.fmt == "chat" and nxt == F.TURN_END):      # chat: 17 = the model closes its own turn
                yield from flush()
                stop_reason = "eot"
                break
            if nxt == sp.BOI:
                yield from flush()
                ok, pending = yield from self._image(sess, pending + [nxt], st, rng, stats)
                if not ok:
                    stop_reason = "incomplete_image"
                    break
                continue
            if nxt == sp.BOA:
                yield from flush()
                ok, pending = yield from self._audio(sess, pending + [nxt], st, rng, stats)
                if not ok:
                    stop_reason = "incomplete_audio"
                    break
                continue
            if nxt == sp.BOV:
                yield from flush()
                yield Segment("tag", self.names[nxt])
                stop_reason = "video_open"
                break
            pending = pending + [nxt]
            if nxt in self.names or nxt < 3 or 3 <= nxt < 67:     # a control / reserved id with no role here: shown by name
                yield from flush()
                yield Segment("tag", self.names.get(nxt) or (self.tok.id_to_token(nxt) or "<|%d|>" % nxt))
                continue
            seen.add(nxt)
            if dec is None:
                dec = F.StreamDecoder(self.tok)
            piece = dec.push(nxt)
            if piece:
                yield Segment("text", piece)
        yield from flush()
        stats["forwards"] = getattr(sess, "forwards", None)
        stats["stop_reason"] = stop_reason
        yield Segment("done", data=stats)

    # -- image block ---------------------------------------------------------------------------------
    def _image(self, sess, pending, st, rng, stats):
        """pending ends with BOI. -> (completed, pending tokens for the next feed). Yields one 'image' Segment."""
        sp = self.spec
        lg = sess.feed(pending)
        decisions = {}
        if st.res is not None:
            res, size_by = st.res, "setting"
        else:
            tok, probs = S.choice(lg, self.res_tokens, st.temperature, st.top_p, rng)
            res, size_by = sp.res_of_token[tok], "model"
            decisions["size"] = [{"size": "%dx%d" % sp.resolutions[i], "p": p} for i, p in probs[:3]]
        lg = sess.feed([sp.res_token(res)])
        if st.level is not None:
            level, level_by = st.level, "setting"
        else:
            tok, probs = S.choice(lg, self.level_tokens, st.temperature, st.top_p, rng)
            level, level_by = sp.level_of_token[tok], "model"
            decisions["quality"] = [{"codes": sp.image_levels[i], "p": p} for i, p in probs[:3]]
        k = sp.k_for_level(level)
        w, h = sp.resolutions[res]
        lg = sess.feed([sp.img_level_token(level)])
        codes = []
        while len(codes) < k:
            c = S.pick(lg, self.cand_image, st.temperature, st.top_p, rng)
            codes.append(c - F.IMAGE_BASE)
            stats["image_codes"] += 1
            if len(codes) < k:
                lg = sess.feed([c])
        stats["images"] += 1
        pixels = self.codec.decode_image(codes, w, h) if self.codec is not None and self.codec.image is not None else None
        yield Segment("image", data={"codes": codes, "res": res, "level": level, "width": w, "height": h, "k": k,
                                     "rgba": pixels, "size_chosen_by": size_by, "quality_chosen_by": level_by,
                                     "decisions": decisions or None})
        return True, [F.IMAGE_BASE + codes[-1], sp.EOI]      # the last code was not fed yet; EOI by the grammar

    # -- audio block ---------------------------------------------------------------------------------
    def _audio(self, sess, pending, st, rng, stats):
        """pending ends with BOA. -> (ok, pending tokens for the next feed). Yields one 'audio' Segment."""
        sp = self.spec
        lg = sess.feed(pending)
        codes, closed = [], False
        while len(codes) < st.max_audio_codes:
            nxt = S.pick(lg, self.cand_audio, st.temperature, st.top_p, rng)
            if nxt == sp.EOA:
                closed = True
                break
            codes.append(nxt - F.AUDIO_BASE)
            lg = sess.feed([nxt])
        stats["audio_codes"] += len(codes)
        wav, note = None, None
        if not codes:
            note = "the model closed the audio block without any code"
        elif self.codec is not None and self.codec.audio is not None:
            try:
                wav = self.codec.decode_audio(codes)
            except Exception as exc:  # noqa: BLE001
                note = "decoding failed: %s" % str(exc)[:160]
        yield Segment("audio", data={"codes": codes, "n_codes": len(codes), "seconds": round(len(codes) / 75, 2),
                                     "closed_by": "model" if closed else "limit", "samples": wav, "note": note})
        ok = closed or len(codes) >= st.max_audio_codes
        return ok, [sp.EOA]
