"""
LEGACY: needs the original codec asset layout (--mmcodec-dir with mmcodec_decode/ and assets/run.pt), which is not part
of this repository; use inference/generate.py instead.

Offline multimodal sample generation from a 2B checkpoint.

Runs as a standalone job on the LATEST checkpoint (like the NIAH sweeps) — NOT
inside the training loop — so it can never deadlock FSDP or bloat the hot loop
with the 2.8GB mmcodec decoders.

The model emits ONE interleaved early-fusion document (text -> image -> text ->
audio -> video -> ...). We decode it IN ORDER and render each sample as a single
interleaved document (an HTML page with text, inline images, audio players and
video), not as separate per-modality dumps.

Video: a <|bov|> span carries a resolution token + frame-level + fps in its header,
then bare <|boi|>frame<|eoi|><|boa|>audio<|eoa|> chunks. EVERY frame of a given
video is decoded at THAT video's resolution (from its header res token), then the
frames are assembled at the header fps and muxed with the decoded audio track.

IMPORTANT: generation uses `use_cache=False` (re-feeds the whole growing sequence
each step). The KV-cache path is untested for these custom models; the full-forward
path is the one training exercises. O(n^2) but fine for a handful of samples.

Setup of mmcodec (once, on the node) — see the corpus handoff:
    aws s3 --endpoint-url $EP cp <corpus-bucket>/mmcodec_decoder.tgz . && tar xzf mmcodec_decoder.tgz
    aws s3 --endpoint-url $EP cp <corpus-bucket>/assets.tgz         . && tar xzf assets.tgz
    pip install -e ./flux2_tokenizer -e ".[image,audio]"
Then pass that working dir as --mmcodec-dir. Without it, the script still runs and
dumps raw ids + a per-segment modality summary + decoded TEXT.

Usage (on-cluster, DCP checkpoint):
    python sample_gen.py --config .../comba_swa_2B_mm.json --checkpoint .../checkpoint/step-XXXX \
        --output-dir .../samples/step-XXXX [--mmcodec-dir $WORK/mmcodec_decode] \
        [--num-samples 6] [--max-new-tokens 4096] [--temperature 0.9] [--top-p 0.95] \
        [--video-frame-size 256]   # fallback ONLY if a video span has no res token

Usage (local, HuggingFace repo + your own text prompts — needs a CUDA GPU + the mmcodec):
    python sample_gen.py --from-hf <user>/comba-2b-mm-step-XXXX --mmcodec-dir ./mmcodec_decode \
        --output-dir ./out --max-new-tokens 1024 \
        --text-prompts "Once upon a time," "A recipe for bread:" "The capital of France is"
    # NB this is a BASE model: a prompt is a prefix to CONTINUE, not an instruction to follow.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))  # so `custom_models` / `mmcodec` import without PYTHONPATH=src

import argparse
import base64
import html as htmlmod
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

import custom_models  # noqa: F401  (registers the ple_comba / custom models)

sys.path.insert(0, str(Path(__file__).parent))
from eval_checkpoint import load_model, strip_ac_prefix  # noqa: E402

# Unified-vocab layout (must match the corpus / model config).
IMAGE_BASE = 131072
AUDIO_BASE = 196608
VOCAB = 200704
EOT = 0
BOS = 9


def load_hf_or_dcp(args, device: str):
    """Load from a HF save_pretrained repo/dir (--from-hf, the local-friendly path) or a torchtitan
    DCP checkpoint (--config + --checkpoint, the on-cluster path)."""
    if args.from_hf:
        print(f"Loading HF model {args.from_hf} on {device} ...")
        # transformers' from_pretrained does strict key-mapping that trips on the wrapper's aliased
        # tensors ("state dictionary ... corrupted"). Build from config + load weights manually with
        # strict=False (the same robust path eval_checkpoint uses for DCP).
        from huggingface_hub import hf_hub_download
        cfg = AutoConfig.from_pretrained(args.from_hf)
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = AutoModelForCausalLM.from_config(cfg)
        finally:
            torch.set_default_dtype(torch.float32)
        try:
            from safetensors.torch import load_file
            state = load_file(hf_hub_download(args.from_hf, "model.safetensors"))
        except Exception:
            state = torch.load(hf_hub_download(args.from_hf, "pytorch_model.bin"),
                               map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(strip_ac_prefix(state), strict=False)
        real_missing = [k for k in missing if "lm_head" not in k]
        if real_missing:
            print(f"  WARN {len(real_missing)} missing params, e.g. {real_missing[:5]}")
        if unexpected:
            print(f"  note: {len(unexpected)} unexpected keys ignored (aliases), e.g. {unexpected[:3]}")
        return model.to(device=device, dtype=torch.bfloat16).eval()
    if not (args.config and args.checkpoint):
        raise SystemExit("give either --from-hf, or BOTH --config and --checkpoint")
    return load_model(args.config, args.checkpoint, dtype=torch.bfloat16)   # DCP path (uses cuda)


def encode_text(mmcodec_dir: str, text: str) -> list:
    """Encode a prompt STRING to unified-vocab text ids with the SAME tokenizer.json the corpus was
    built with (text base = 0, so the ids drop straight in). No specials added — caller prepends BOS."""
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(os.path.join(mmcodec_dir, "tokenizer.json"))
    return list(tk.encode(text, add_special_tokens=False).ids)


def top_p_sample(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    """Nucleus sampling over a 1-D logits vector; returns a token id (int)."""
    if temperature <= 0:
        return int(logits.argmax().item())
    probs = torch.softmax(logits / temperature, dim=-1)
    sp, si = torch.sort(probs, descending=True)
    cum = torch.cumsum(sp, dim=-1)
    keep = cum <= top_p
    keep[0] = True
    sp = torch.where(keep, sp, torch.zeros_like(sp))
    sp = sp / sp.sum()
    return int(si[torch.multinomial(sp, 1)].item())


def _apply_rep_penalty(logits, seen, rep_penalty):
    """CTRL-style repetition penalty on already-seen TEXT tokens (in-place)."""
    if rep_penalty != 1.0 and seen:
        idx = torch.tensor(tuple(seen), device=logits.device)
        v = logits[idx]
        logits[idx] = torch.where(v > 0, v / rep_penalty, v * rep_penalty)


@torch.inference_mode()
def generate(model, prompt_ids, max_new_tokens, temperature, top_p, device="cuda",
             level_tokens=None, force_level_token=None, rep_penalty=1.0, grammar=frozenset()):
    out = list(prompt_ids)
    seen = set()                                     # real text tokens seen -> penalized for repetition
    for _ in range(max_new_tokens):
        ids = torch.tensor([out], dtype=torch.long, device=device)
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        _apply_rep_penalty(logits, seen, rep_penalty)
        logits[VOCAB:] = float("-inf")
        tok = top_p_sample(logits, temperature, top_p)
        if force_level_token is not None and level_tokens and tok in level_tokens:
            tok = force_level_token       # override the image/video quality the model picked
        out.append(tok)
        if tok < IMAGE_BASE and tok not in grammar:  # penalize real text repetition only (not codes/grammar)
            seen.add(tok)
        if tok == EOT:
            break
    return out


@torch.inference_mode()
def generate_cached(model, prompt_ids, max_new_tokens, temperature, top_p, device="cuda",
                    level_tokens=None, force_level_token=None, rep_penalty=1.0, grammar=frozenset()):
    """KV-cached generation: forwards only the NEW token each step (O(1) seq), so total is O(n)
    not O(n^2). Vastly faster on long sequences and avoids the Windows GPU-timeout (TDR) that a
    growing full-sequence forward triggers. The wrapper passes past_key_values through to FLA."""
    out = list(prompt_ids)
    seen = set()
    past = None
    cur = torch.tensor([out], dtype=torch.long, device=device)   # full prompt on the first step
    for _ in range(max_new_tokens):
        res = model(input_ids=cur, use_cache=True, past_key_values=past, logits_to_keep=1)
        past = res.past_key_values
        logits = res.logits[0, -1].float()
        _apply_rep_penalty(logits, seen, rep_penalty)
        logits[VOCAB:] = float("-inf")
        tok = top_p_sample(logits, temperature, top_p)
        if force_level_token is not None and level_tokens and tok in level_tokens:
            tok = force_level_token
        out.append(tok)
        if tok < IMAGE_BASE and tok not in grammar:
            seen.add(tok)
        if tok == EOT:
            break
        cur = torch.tensor([[tok]], dtype=torch.long, device=device)   # only the new token next
    return out


# ----------------------------------------------------------------- decode (in order)
def walk_document(ids, spec):
    """Parse the interleaved uint32 stream into ORDERED segments. Like
    UnifiedCodec.decode_document, but captures each image's AND each video's
    resolution token (the header tokens after BOI/BOV are read order-independently
    via the spec token maps, so a res token is picked up wherever it sits):

        ("text",  [ids])
        ("image", res, level, [local])
        ("audio", [local])
        ("video", res, frame_level, fps_index, [("image",[local]), ("audio",[local]), ...])
    """
    ids = [int(t) for t in ids]
    n = len(ids)
    segs, run, i = [], [], 0

    def flush():
        if run:
            segs.append(("text", run.copy()))
            run.clear()

    def read_header(j):
        """Consume res/level/fps header tokens (any order); return (res, level, fps, j)."""
        res = level = fps = None
        while j < n:
            t = ids[j]
            if t in spec.res_of_token:
                res = spec.res_of_token[t]
            elif t in spec.level_of_token:
                level = spec.level_of_token[t]
            elif t in spec.fps_of_token:
                fps = spec.fps_of_token[t]
            else:
                break
            j += 1
        return res, level, fps, j

    def read_codes(j, closer, base):
        local = []
        while j < n and ids[j] != closer:
            local.append(ids[j] - base)
            j += 1
        return local, j + 1

    while i < n:
        t = ids[i]
        if t == spec.BOI:
            flush()
            res, level, _, j = read_header(i + 1)
            local, i = read_codes(j, spec.EOI, spec.image_base)
            segs.append(("image", res, level, local))
        elif t == spec.BOA:
            flush()
            local, i = read_codes(i + 1, spec.EOA, spec.audio_base)
            segs.append(("audio", local))
        elif t == spec.BOV:
            flush()
            res, frame_level, fps_index, j = read_header(i + 1)
            i = j
            chunks = []
            while i < n and ids[i] != spec.EOV:
                if ids[i] == spec.BOI:
                    loc, i = read_codes(i + 1, spec.EOI, spec.image_base)
                    chunks.append(("image", loc))
                elif ids[i] == spec.BOA:
                    loc, i = read_codes(i + 1, spec.EOA, spec.audio_base)
                    chunks.append(("audio", loc))
                else:
                    i += 1
            i += 1  # consume EOV
            segs.append(("video", res, frame_level, fps_index, chunks))
        elif t in spec.structural:
            i += 1  # stray delimiter
        else:
            run.append(t)
            i += 1
    flush()
    return segs


def _wh(codec, spec, res, fallback):
    """(w,h) for a resolution index; fallback (square) if the span had no res token."""
    if res is not None:
        return spec.resolutions[res]
    return (fallback, fallback)


def _img_to_png_bytes(px):
    """(1,3,H,W) or (3,H,W) in [-1,1] -> PNG bytes."""
    import io
    import numpy as np
    from PIL import Image
    a = px[0] if px.ndim == 4 else px
    arr = (a.clamp(-1, 1).float().cpu().numpy().transpose(1, 2, 0) * 127.5 + 127.5).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def decode_segments(codec, spec, segs, video_frame_fallback):
    """Decode ordered segments into ordered render items. Each item:
        {"kind": "text"|"image"|"audio"|"video", ...bytes/meta...}
    Video frames are decoded at the VIDEO's resolution and assembled at its fps.
    """
    import numpy as np
    items = []
    for seg in segs:
        kind = seg[0]
        try:
            if kind == "text":
                s = codec.text.decode(seg[1]) if not isinstance(seg[1], str) else seg[1]
                items.append({"kind": "text", "text": s})
            elif kind == "image":
                _, res, level, local = seg
                w, h = _wh(codec, spec, res, 512)
                px = codec.image.decode(local, width=w, height=h)
                items.append({"kind": "image", "png": _img_to_png_bytes(px), "w": w, "h": h,
                              "res": res, "level": level})
            elif kind == "audio":
                import soundfile as sf
                import io
                wav = codec.audio.decode(seg[1])
                buf = io.BytesIO()
                sf.write(buf, wav[0].float().cpu().numpy(), 24000, format="WAV")
                items.append({"kind": "audio", "wav": buf.getvalue(),
                              "seconds": round(wav.shape[-1] / 24000, 2)})
            elif kind == "video":
                _, res, frame_level, fps_index, chunks = seg
                w, h = _wh(codec, spec, res, video_frame_fallback)
                fps = spec.fps_value(fps_index) if fps_index is not None else 2.0
                frames, audio = [], []
                for ck, loc in chunks:
                    if ck == "image":
                        frames.append(codec.image.decode(loc, width=w, height=h))
                    else:
                        audio.append(codec.audio.decode(loc))
                item = {"kind": "video", "w": w, "h": h, "res": res, "fps": fps,
                        "n_frames": len(frames)}
                item["gif"] = _frames_to_gif(frames, fps) if frames else None
                if audio:
                    import soundfile as sf
                    import io
                    track = torch.cat([a[0] for a in audio], dim=-1).float().cpu().numpy()
                    buf = io.BytesIO()
                    sf.write(buf, track, 24000, format="WAV")
                    item["wav"] = buf.getvalue()
                    item["seconds"] = round(len(track) / 24000, 2)
                items.append(item)
        except Exception as e:
            items.append({"kind": kind, "error": repr(e)})
    return items


def _frames_to_gif(frames, fps):
    """List of (1,3,H,W) [-1,1] frame tensors -> animated GIF bytes at `fps`."""
    import io
    import numpy as np
    from PIL import Image
    imgs = []
    for f in frames:
        a = f[0] if f.ndim == 4 else f
        arr = (a.clamp(-1, 1).float().cpu().numpy().transpose(1, 2, 0) * 127.5 + 127.5).astype(np.uint8)
        imgs.append(Image.fromarray(arr))
    buf = io.BytesIO()
    imgs[0].save(buf, format="GIF", save_all=True, append_images=imgs[1:],
                 duration=int(1000 / max(fps, 0.5)), loop=0)
    return buf.getvalue()


# ----------------------------------------------------------------- HTML gallery
def _data_uri(mime, raw):
    return f"data:{mime};base64,{base64.b64encode(raw).decode()}"


def write_html(samples, out_dir: Path, checkpoint: str):
    """One self-contained page. Each sample is its interleaved document rendered
    IN ORDER; media is base64-embedded so the single .html is portable off-cluster."""
    css = ("body{background:#0f1115;color:#e7e9ee;font:14px/1.6 system-ui,sans-serif;margin:0;padding:28px;max-width:900px}"
           "h1{color:#fff;font-size:18px} .ck{color:#9aa0aa;font-size:12px;margin-bottom:20px}"
           ".s{border:1px solid #262a33;border-radius:12px;margin:0 0 22px;padding:18px;background:#161a23}"
           ".sh{color:#8ab4f8;font-weight:600;font-size:13px;margin-bottom:12px}"
           ".txt{white-space:pre-wrap;background:#0b0d12;padding:12px;border-radius:8px;margin:8px 0}"
           "img{max-width:100%;height:auto;border-radius:8px;background:#000;display:block;margin:8px 0}"
           "audio{width:100%;margin:8px 0} .tag{color:#9aa0aa;font-size:11px}"
           ".err{color:#f28b82;font-size:12px}")
    p = ["<meta charset=utf-8><title>samples</title><style>", css, "</style>",
         f"<h1>Interleaved samples</h1><div class=ck>{htmlmod.escape(checkpoint)}</div>"]
    for s in samples:
        p.append("<div class=s>")
        h = s["summary"]
        p.append(f"<div class=sh>sample {s['idx']} · {s['n_tokens']} tok · "
                 f"text {h['text']} · img {h['image']} · aud {h['audio']} · vid {h['video']} · {s['seconds']}s</div>")
        if s.get("prompt_text"):
            p.append(f"<div class=tag>prompt: {htmlmod.escape(s['prompt_text'])}</div>")
        for it in s["items"]:
            k = it["kind"]
            if "error" in it:
                p.append(f"<div class=err>[{htmlmod.escape(k)} decode error: {htmlmod.escape(it['error'])}]</div>")
            elif k == "text":
                p.append(f"<div class=txt>{htmlmod.escape(it['text'])}</div>")
            elif k == "image":
                p.append(f"<div class=tag>image {it['w']}x{it['h']}</div>"
                         f"<img src='{_data_uri('image/png', it['png'])}'>")
            elif k == "audio":
                p.append(f"<div class=tag>audio {it.get('seconds','?')}s</div>"
                         f"<audio controls src='{_data_uri('audio/wav', it['wav'])}'></audio>")
            elif k == "video":
                p.append(f"<div class=tag>video {it['w']}x{it['h']} · {it['n_frames']} frames @ {it['fps']}fps</div>")
                if it.get("gif"):
                    p.append(f"<img src='{_data_uri('image/gif', it['gif'])}'>")
                if it.get("wav"):
                    p.append(f"<audio controls src='{_data_uri('audio/wav', it['wav'])}'></audio>")
        p.append("</div>")
    (out_dir / "index.html").write_text("\n".join(p), encoding="utf-8")


def summarize(segs):
    h = {"text": 0, "image": 0, "audio": 0, "video": 0}
    for seg in segs:
        k = seg[0]
        if k == "text":
            h["text"] += len(seg[1])
        elif k == "image":
            h["image"] += 1
        elif k == "audio":
            h["audio"] += 1
        elif k == "video":
            h["video"] += 1
    return h


def setup_codec(mmcodec_dir):
    sys.path.insert(0, os.path.join(mmcodec_dir, "vendor", "WavTokenizer"))
    from mmcodec import MMSpec, TextCodec, ImageCodec, AudioCodec, UnifiedCodec
    spec = MMSpec.from_calibration(os.path.join(mmcodec_dir, "quality_levels.json"))
    text = TextCodec(os.path.join(mmcodec_dir, "tokenizer.json"))
    image = ImageCodec.from_pretrained(os.path.join(mmcodec_dir, "assets", "run.pt"),
                                       vae_id=os.path.join(mmcodec_dir, "assets", "vae"))
    audio = AudioCodec.from_pretrained(os.path.join(mmcodec_dir, "assets", "wavtokenizer.yaml"),
                                       os.path.join(mmcodec_dir, "assets", "wavtokenizer.ckpt"))
    return UnifiedCodec(spec, text=text, image=image, audio=audio), spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-hf", default=None,
                    help="HF repo id OR local save_pretrained dir; loads via from_pretrained "
                         "(the local-friendly alternative to --config/--checkpoint).")
    ap.add_argument("--config", default=None, help="model config JSON (DCP path; unused with --from-hf)")
    ap.add_argument("--checkpoint", default=None, help="DCP checkpoint dir (DCP path; unused with --from-hf)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--mmcodec-dir", default=os.environ.get("MMCODEC_DIR"))
    ap.add_argument("--num-samples", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--image-quality", type=int, default=None,
                    help="force EVERY image to this quality = codes/image (one of the codec image_levels "
                         "8/16/32/128/1024) instead of letting the model choose. Needs --mmcodec-dir. "
                         "Higher = sharper but MUCH slower (each image emits that many code tokens).")
    ap.add_argument("--video-frame-size", type=int, default=256,
                    help="fallback square size ONLY when a video span carries no res token")
    ap.add_argument("--kv-cache", action="store_true",
                    help="KV-cached generation: O(n) not O(n^2), ~orders faster on long sequences and "
                         "avoids the Windows GPU-timeout (TDR) that long full-forward steps trigger.")
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="penalize repeated TEXT tokens to curb looping (>1 discourages; ~1.15-1.3 typical; "
                         "1.0 = off). Text only — never image/audio codes or grammar/control tokens.")
    ap.add_argument("--prompts-file", default=None, help="JSON list of raw token-id lists (advanced)")
    ap.add_argument("--text-prompts", nargs="+", default=None,
                    help="one or more prompt STRINGS; each is tokenized (needs --mmcodec-dir), "
                         "BOS-prefixed, and continued. Sets the sample count.")
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no CUDA GPU visible — FLA kernels fall back to CPU and generation will be "
              "extremely slow. A CUDA GPU (Linux/WSL) is strongly recommended.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # mmcodec FIRST — it holds the tokenizer used to encode text prompts, and the decoders.
    codec = spec = None
    if args.mmcodec_dir:
        try:
            codec, spec = setup_codec(args.mmcodec_dir)
            print(f"mmcodec loaded from {args.mmcodec_dir}")
        except Exception as e:
            print(f"WARNING: mmcodec unavailable ({e!r}); dumping raw ids + text only")
    else:
        print("No --mmcodec-dir; dumping raw ids only")

    # Optional: force a fixed image/video quality level (codes-per-image) instead of the model's choice.
    level_tokens = force_level_token = None
    if args.image_quality is not None:
        if spec is None:
            raise SystemExit("--image-quality needs --mmcodec-dir (to resolve the codec's level tokens)")
        levels = list(spec.image_levels)
        if args.image_quality not in levels:
            raise SystemExit(f"--image-quality must be one of {levels}, got {args.image_quality}")
        idx = levels.index(args.image_quality)
        force_level_token = {v: k for k, v in spec.level_of_token.items()}[idx]   # level-index -> token id
        level_tokens = set(spec.level_of_token)
        print(f"forcing image quality = {args.image_quality} codes/image (level idx {idx}, token {force_level_token})")

    # Grammar/control tokens are EXEMPT from the text repetition penalty — penalizing EOT, the modality
    # delimiters (BOI/EOI/BOA/EOA/BOV/EOV), or header tokens would break stopping / modality switching.
    if spec is not None:
        grammar = frozenset(set(spec.structural) | set(spec.res_of_token) | set(spec.level_of_token)
                            | set(spec.fps_of_token) | {EOT, BOS})
    else:
        grammar = frozenset({EOT, BOS, 3, 4, 5, 6, 7, 8})

    # Build the prompts (+ human-readable labels for the gallery).
    prompt_texts = None
    if args.text_prompts:
        if not args.mmcodec_dir:
            raise SystemExit("--text-prompts needs --mmcodec-dir (for the text tokenizer.json)")
        prompts = [[BOS] + encode_text(args.mmcodec_dir, t) for t in args.text_prompts]
        prompt_texts = list(args.text_prompts)
        print(f"encoded {len(prompts)} text prompt(s)")
    elif args.prompts_file:
        prompts = json.loads(Path(args.prompts_file).read_text())
    else:
        prompts = [[BOS] for _ in range(args.num_samples)]

    model = load_hf_or_dcp(args, device)

    src = args.from_hf or args.checkpoint
    samples, manifest = [], {"model": src, "samples": []}
    for i, prompt in enumerate(prompts):
        t0 = time.time()
        gen_fn = generate_cached if args.kv_cache else generate
        gen = gen_fn(model, prompt, args.max_new_tokens, args.temperature, args.top_p, device=device,
                     level_tokens=level_tokens, force_level_token=force_level_token,
                     rep_penalty=args.repetition_penalty, grammar=grammar)
        (out_dir / f"sample{i}_ids.json").write_text(json.dumps(gen))
        if spec is not None:
            segs = walk_document(gen, spec)
            summary = summarize(segs)
            items = decode_segments(codec, spec, segs, args.video_frame_size)
        else:
            summary = {"text": len(gen), "image": 0, "audio": 0, "video": 0}
            items = [{"kind": "text", "text": "(no mmcodec — see sample_ids.json)"}]
        secs = round(time.time() - t0, 1)
        sample = {"idx": i, "n_tokens": len(gen), "summary": summary, "items": items, "seconds": secs}
        meta = {"idx": i, "n_tokens": len(gen), "summary": summary, "seconds": secs}
        if prompt_texts:
            sample["prompt_text"] = prompt_texts[i]
            meta["prompt_text"] = prompt_texts[i]
        samples.append(sample)
        manifest["samples"].append(meta)
        print(f"  sample {i}: {len(gen)} tok  {summary}  ({secs}s)")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if spec is not None:
        write_html(samples, out_dir, src)
        print(f"Wrote {out_dir/'index.html'}")
    print(f"\nWrote {len(prompts)} samples to {out_dir}")

    if args.wandb:
        try:
            import wandb
            wandb.init(project="eurohpc-mm-samples", dir=str(out_dir), reinit=True)
            html = (out_dir / "index.html")
            log = {"n_samples": len(samples)}
            if html.exists():
                log["gallery"] = wandb.Html(html.read_text(encoding="utf-8"))
            wandb.log(log)
            wandb.finish()
        except Exception as e:
            print(f"WARNING: wandb logging failed (non-fatal): {e!r}")


if __name__ == "__main__":
    main()
