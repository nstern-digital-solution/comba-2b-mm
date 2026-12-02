#!/usr/bin/env python3
"""comba-2b-mm command line: text, image and speech generation, optionally with an image / audio in the prompt.

    python inference/generate.py text   --prompt "What is the capital of France?"
    python inference/generate.py text   --model fmorgens/comba-2b-mm-step-96038 --prompt "The capital of France is"
    python inference/generate.py image  --prompt "A red bicycle leaning on a brick wall" --size 512x512 --level 1024 --out bike.png
    python inference/generate.py speech --prompt "Good morning, how are you today?" --out hello.wav
    python inference/generate.py text   --prompt "Describe this picture." --image-in photo.jpg      # image understanding
    python inference/generate.py text   --prompt "Transcribe this recording." --audio-in clip.wav   # speech in

--model is a Hugging Face repo id or a local directory (config.json + pytorch_model.bin / model.safetensors).
--format chat (the SFT checkpoint's layout) or base (pretraining layout); default: chat when the model name contains "sft".
The base checkpoint is not an assistant: a prompt is a prefix it continues. Use --format base for it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from comba2b_infer import format as F  # noqa: E402  (also puts src/ on sys.path)
from comba2b_infer.engine import Engine, Settings  # noqa: E402

DEFAULT_MODEL = "fmorgens/comba-2b-mm-sft-v1"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["text", "image", "speech"])
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="HF repo id or local directory (default: %(default)s)")
    ap.add_argument("--format", choices=["auto", "chat", "base"], default="auto")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="output file (image: .png, speech: .wav); several images get _1, _2 ... suffixes")
    ap.add_argument("--image-in", action="append", default=[], help="image file(s) placed before the prompt text")
    ap.add_argument("--audio-in", action="append", default=[], help="16-bit PCM wav file(s) placed before the prompt text")
    ap.add_argument("--size", default=None, help="image size WxH from 256/512/768 per side (default: the model chooses)")
    ap.add_argument("--level", type=int, default=None, help="image codes: 8, 16, 32, 128 or 1024 (default: the model chooses)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--max-audio-seconds", type=float, default=10.0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--vae-id", default=None, help="override the FLUX.2 VAE used by the image tokenizer package")
    ap.add_argument("--wavtokenizer-ckpt", default=None, help="local WavTokenizer checkpoint (sha256-checked)")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    from comba2b_infer.codec import Codec2B
    from comba2b_infer.model import Comba2B

    fmt = F.default_format(a.model) if a.format == "auto" else a.format
    need_image = a.task == "image" or bool(a.image_in)
    need_audio = a.task == "speech" or bool(a.audio_in)
    model = Comba2B.from_pretrained(a.model, device=a.device)
    codec = Codec2B(device=a.device, image=need_image, audio=need_audio, vae_id=a.vae_id,
                    wavtokenizer_ckpt=a.wavtokenizer_ckpt)
    eng = Engine(model, codec, fmt=fmt)

    spec = eng.spec
    res = level = None
    if a.size:
        w, h = (int(v) for v in a.size.lower().split("x"))
        res = spec.res_index(w, h)
    if a.level is not None:
        level = list(spec.image_levels).index(a.level)
    st = Settings(temperature=a.temperature, top_p=a.top_p, max_new_tokens=a.max_new_tokens, seed=a.seed, res=res, level=level,
                  max_audio_codes=int(a.max_audio_seconds * 75), repetition_penalty=a.repetition_penalty)

    parts = [{"type": "image", "path": p} for p in a.image_in]
    parts += [{"type": "audio", "samples": F.load_wav(p)} for p in a.audio_in]
    parts.append({"type": "text", "text": a.prompt})
    turns = [{"role": "user", "parts": parts}]
    mode = {"text": "auto", "image": "image", "speech": "speech"}[a.task]

    n_img = n_aud = 0
    for seg in eng.generate(turns, mode=mode, settings=st):
        if seg.kind == "text":
            sys.stdout.write(seg.text)
            sys.stdout.flush()
        elif seg.kind == "tag":
            sys.stdout.write(seg.text)
        elif seg.kind == "image":
            n_img += 1
            out = Path(a.out or "image.png")
            if n_img > 1:
                out = out.with_name("%s_%d%s" % (out.stem, n_img, out.suffix))
            from PIL import Image
            Image.fromarray(seg.data["rgba"]).save(out)
            print("\n[image %dx%d, %d codes -> %s]" % (seg.data["width"], seg.data["height"], seg.data["k"], out))
        elif seg.kind == "audio":
            n_aud += 1
            out = Path(a.out or "speech.wav")
            if n_aud > 1:
                out = out.with_name("%s_%d%s" % (out.stem, n_aud, out.suffix))
            if seg.data["samples"] is not None:
                F.save_wav(out, seg.data["samples"])
                print("\n[audio %.2f s -> %s]" % (seg.data["seconds"], out))
            else:
                print("\n[audio block with %d codes, not decoded: %s]" % (seg.data["n_codes"], seg.data["note"]))
        elif seg.kind == "done":
            print("\n[done: %s]" % seg.data)


if __name__ == "__main__":
    main()
