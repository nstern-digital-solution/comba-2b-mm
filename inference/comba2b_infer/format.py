"""Token grammar and document layout of comba-2b-mm (no torch: numpy + tokenizers only).

Unified vocabulary, 200,704 ids:
    text   [0, 131072)        BPE + control tokens (EOT = 0, BOS = 9, structural tokens = reserved slots 3..66)
    image  [131072, 196608)   65,536 codes of the FLUX.2 1D image tokenizer
    audio  [196608, 200704)   4,096 WavTokenizer codes (75 per second, 24 kHz)

Blocks:  image  BOI <res token> <quality token> k image-codes EOI   (k = 8, 16, 32, 128 or 1024 by quality level)
         audio  BOA audio-codes EOA

Two document layouts (see README):
  base  BOS  <user turn 1> <assistant turn 1> "\\n\\n" <user turn 2> ...        (pretraining-style document)
  chat  per turn   16 [19271 265] user-parts 17   16 [822 54828 265] assistant-parts 17     (SFT checkpoint; no BOS)
        16 / 17 = <|reserved_13|> / <|reserved_14|>, [19271 265] = "user\\n", [822 54828 265] = "assistant\\n".
        The model closes its own turn with 17.

Chat layout and image/audio grammar used by the SFT checkpoint.
"""
from __future__ import annotations

from pathlib import Path

from . import ASSETS

TEXT_VOCAB = 131072
IMAGE_BASE, IMAGE_CODES = 131072, 65536
AUDIO_BASE, AUDIO_CODES = 196608, 4096
TOTAL_VOCAB = AUDIO_BASE + AUDIO_CODES          # 200,704
EOT = 0
TURN_START, TURN_END = 16, 17
ROLE_IDS = {"user": [19271, 265], "assistant": [822, 54828, 265]}
SAMPLE_RATE = 24000


class ChatFormatError(ValueError):
    """A request that cannot be laid out (bad media, empty message ...)."""


def load_tokenizer(path=None):
    """The REAL tokenizer (assets/tokenizer.json). The tokenizer.json inside the Hugging Face model repos is a stub."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path or ASSETS / "tokenizer.json"))
    if tok.get_vocab_size() != TEXT_VOCAB:
        raise RuntimeError("tokenizer has %d entries, expected %d (a stub tokenizer.json?)" % (tok.get_vocab_size(), TEXT_VOCAB))
    return tok


def load_spec(path=None):
    """mmcodec.MMSpec with the calibrated quality levels (8, 16, 32, 128, 1024 codes)."""
    from mmcodec.spec import MMSpec
    return MMSpec.from_calibration(str(path or ASSETS / "quality_levels.json"))


class StreamDecoder:
    """Incremental detokeniser for one run of text ids (a trailing U+FFFD = unfinished multi-byte character)."""

    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], 0

    def push(self, tok_id: int) -> str:
        self.ids.append(int(tok_id))
        text = self.tok.decode(self.ids, skip_special_tokens=False)
        stable = text[:-1] if text.endswith("�") else text
        new = stable[self.sent:]
        self.sent = len(stable)
        return new

    def flush(self) -> str:
        text = self.tok.decode(self.ids, skip_special_tokens=False) if self.ids else ""
        new = text[self.sent:]
        self.sent = len(text)
        return new


def default_format(label) -> str:
    """chat for a checkpoint whose name contains 'sft', else base."""
    return "chat" if "sft" in str(label or "").lower() else "base"


# ------------------------------------------------------------------------------------------------ blocks
def image_block_ids(spec, res: int, level: int, codes) -> list[int]:
    """BOI res-token level-token codes EOI, codes = LOCAL ids in [0, 65536); len must equal the level's k."""
    codes = [int(c) for c in codes]
    if not 0 <= res < len(spec.resolutions) or not 0 <= level < len(spec.image_levels):
        raise ChatFormatError("invalid image size / quality index")
    if len(codes) != spec.k_for_level(level) or any(not 0 <= c < IMAGE_CODES for c in codes):
        raise ChatFormatError("an image block needs exactly %d codes in [0, %d)" % (spec.k_for_level(level), IMAGE_CODES))
    return [spec.BOI, spec.res_token(res), spec.img_level_token(level), *(IMAGE_BASE + c for c in codes), spec.EOI]


def audio_block_ids(spec, codes) -> list[int]:
    """BOA codes EOA; codes may be local ([0, 4096)) or global ([196608, 200704)) ids."""
    out = []
    for c in codes:
        c = int(c)
        c = c - AUDIO_BASE if c >= AUDIO_BASE else c
        if not 0 <= c < AUDIO_CODES:
            raise ChatFormatError("invalid audio code %d" % c)
        out.append(AUDIO_BASE + c)
    if not out:
        raise ChatFormatError("empty audio clip")
    return [spec.BOA, *out, spec.EOA]


def parse_blocks(spec, ids):
    """Split a token stream into ('text', [ids]) / ('image', {res, level, codes, closed}) / ('audio', {codes, closed}).
    Used to decode model output and to validate the grammar."""
    out, i, n = [], 0, len(ids)
    text = []
    while i < n:
        t = int(ids[i])
        if t == spec.BOI:
            if text:
                out.append(("text", text))
                text = []
            res = spec.res_of_token.get(int(ids[i + 1])) if i + 1 < n else None
            lev = spec.level_of_token.get(int(ids[i + 2])) if i + 2 < n else None
            j = i + 3
            codes = []
            while j < n and IMAGE_BASE <= ids[j] < IMAGE_BASE + IMAGE_CODES:
                codes.append(int(ids[j]) - IMAGE_BASE)
                j += 1
            closed = j < n and ids[j] == spec.EOI
            out.append(("image", {"res": res, "level": lev, "codes": codes, "closed": closed}))
            i = j + (1 if closed else 0)
        elif t == spec.BOA:
            if text:
                out.append(("text", text))
                text = []
            j = i + 1
            codes = []
            while j < n and AUDIO_BASE <= ids[j] < AUDIO_BASE + AUDIO_CODES:
                codes.append(int(ids[j]) - AUDIO_BASE)
                j += 1
            closed = j < n and ids[j] == spec.EOA
            out.append(("audio", {"codes": codes, "closed": closed}))
            i = j + (1 if closed else 0)
        else:
            text.append(t)
            i += 1
    if text:
        out.append(("text", text))
    return out


# ------------------------------------------------------------------------------------------------ documents
def build_document(tok, spec, turns, fmt: str, image_encoder=None, audio_encoder=None):
    """turns -> token ids ending where the model starts writing the assistant answer.

    turns = [{"role": "user"|"assistant", "parts": [part, ...]}], the last one a user turn.
    part  = {"type": "text", "text": str}
          | {"type": "image", "codes": [...local ids], "res": int, "level": int}   (already tokenised, e.g. the model's own image)
          | {"type": "image", "path": str} or {"type": "image", "bytes": bytes}    (needs image_encoder(raw) -> (codes, res))
          | {"type": "audio", "codes": [...]}                                      (local or global ids)
          | {"type": "audio", "samples": float32 mono 24 kHz array}                (needs audio_encoder(samples) -> codes)
    """
    if fmt not in ("chat", "base"):
        raise ValueError("fmt must be chat or base")
    if not isinstance(turns, list) or not turns:
        raise ChatFormatError("empty conversation")
    if turns[-1].get("role") != "user":
        raise ChatFormatError("the conversation must end with a user message")
    chat = fmt == "chat"
    sep = tok.encode("\n\n", add_special_tokens=False).ids
    ids = [] if chat else [spec.BOS]
    for ti, t in enumerate(turns):
        role = t.get("role")
        if role not in ("user", "assistant"):
            raise ChatFormatError("unknown role %r" % role)
        if chat:
            ids += [TURN_START, *ROLE_IDS[role]]
        elif role == "user" and ti > 0:
            ids += sep
        n_parts = 0
        for p in t.get("parts") or []:
            kind = p.get("type")
            if kind == "text":
                if p.get("text"):
                    ids += tok.encode(str(p["text"]), add_special_tokens=False).ids
                    n_parts += 1
            elif kind == "image":
                if p.get("codes") is not None:
                    ids += image_block_ids(spec, p["res"], p["level"], p["codes"])
                else:
                    if image_encoder is None:
                        raise ChatFormatError("an image codec is needed to tokenise an image file")
                    raw = p["bytes"] if "bytes" in p else Path(p["path"]).read_bytes()
                    codes, res = image_encoder(raw)
                    level = len(spec.image_levels) - 1          # 1024 codes (default level for uploaded images)
                    ids += image_block_ids(spec, res, level, list(codes)[:spec.k_for_level(level)])
                n_parts += 1
            elif kind == "audio":
                if p.get("codes") is not None:
                    codes = p["codes"]
                else:
                    if audio_encoder is None:
                        raise ChatFormatError("an audio codec is needed to tokenise a waveform")
                    codes = audio_encoder(p["samples"])
                ids += audio_block_ids(spec, codes)
                n_parts += 1
            elif kind == "tag" and role == "assistant":
                continue
            else:
                raise ChatFormatError("unknown part type %r" % kind)
        if role == "user" and not n_parts:
            raise ChatFormatError("empty message")
        if chat and ti < len(turns) - 1:
            ids.append(TURN_END)
    if chat:
        ids += [TURN_END, TURN_START, *ROLE_IDS["assistant"]]      # the model writes the answer from here
    return ids


def load_wav(path, sample_rate: int = SAMPLE_RATE):
    """16-bit PCM WAV -> float32 mono at 24 kHz (stdlib wave + numpy; other rates are resampled with scipy)."""
    import wave

    import numpy as np
    with wave.open(str(path)) as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        pcm = w.readframes(n)
    if sw != 2:
        raise ChatFormatError("audio must be 16-bit PCM WAV (got %d-bit)" % (sw * 8))
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != sample_rate:
        from math import gcd

        from scipy.signal import resample_poly
        g = gcd(sr, sample_rate)
        x = resample_poly(x, sample_rate // g, sr // g).astype(np.float32)
    if len(x) < sample_rate // 10:
        raise ChatFormatError("the audio clip is too short")
    return x


def save_wav(path, x, sample_rate: int = SAMPLE_RATE):
    import wave

    import numpy as np
    pcm = (np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
