"""Decode a pretokenized shard back to text + images and save the images, to
eyeball that the round-trip works on real data.

    python verify_decode.py --tokens smoke_tokens/ --out decoded/ --docs 2
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # console may be cp1252

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _here]

from mmcodec import MMSpec, UnifiedCodec, TextCodec, ImageCodec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True, help="dir with shard_*.bin + index.jsonl")
    ap.add_argument("--out", default="decoded")
    ap.add_argument("--quality-levels", default="quality_levels.json")
    ap.add_argument("--docs", type=int, default=2, help="how many docs to decode")
    args = ap.parse_args()

    tok = Path(args.tokens)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    spec = MMSpec.from_calibration(args.quality_levels)
    codec = UnifiedCodec(spec, text=TextCodec("tokenizer.json"),
                         image=ImageCodec.from_pretrained())

    index = [json.loads(l) for l in io.open(tok / "index.jsonl", encoding="utf-8") if l.strip()]
    import torch
    for di, row in enumerate(index[:args.docs]):
        shard = np.fromfile(tok / f"shard_{row['shard']:05d}.bin", dtype=np.uint32)
        ids = shard[row["offset"]: row["offset"] + row["length"]]
        segs = codec.decode_document(ids)
        kinds = [s[0] for s in segs]
        print(f"\n=== doc {di} ({row['doc'][:16]}..) | {len(ids)} tokens | segments: {kinds} ===")
        for si, seg in enumerate(segs):
            if seg[0] == "text":
                txt = codec.text.decode(seg[1])
                print(f"  [text] {txt[:220].strip()!r}")
            elif seg[0] == "image":
                _, level, res, local = seg
                w, h = spec.resolution(res)
                x = codec.image.decode(local, w, h)[0]            # (3,h,w) in [-1,1]
                arr = ((x.float().clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()
                from PIL import Image
                fn = out / f"doc{di}_img{si}_L{level}_k{spec.k_for_level(level)}_{w}x{h}.png"
                Image.fromarray(arr).save(fn)
                print(f"  [image] level={level} k={spec.k_for_level(level)} {w}x{h} -> {fn.name}")
    print(f"\ndecoded images written to {out}/")


if __name__ == "__main__":
    main()
