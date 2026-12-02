"""Compute image quality levels from the tokenizer's rate-distortion curve.

The Flux2 tokenizer emits codes coarse-to-fine, so decoding the first k of 1024
gives a valid lower-rate reconstruction. We sweep k, measure distortion, and put
the LEVELS at the curve's knees -- the k values where adding more tokens stops
buying much quality. Output feeds MMSpec.from_calibration().

    python calibrate_image.py --images sample/ --out quality_levels.json \
        --num-levels 4 --metric lpips

Distortion metrics:
  mse   -- pixel MSE (fast, no extra deps)
  lpips -- perceptual (needs `pip install lpips`; better-aligned knees)

Run on a GPU box with the tokenizer checkpoint + a representative image sample
(a few thousand images spanning your resolutions). Egress-free if run in
eu-central against the corpus.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

# Drop this script's own dir (repo root) from sys.path so the outer
# ./flux2_tokenizer/ folder can't shadow the pip-installed package.
_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _here]

from flux2_tokenizer import Flux2Tokenizer
from mmcodec.calibration import K_GRID, SELECTORS


def load_metric(name):
    if name == "mse":
        return lambda a, b: torch.mean((a - b) ** 2, dim=(1, 2, 3))
    if name == "lpips":
        import lpips
        net = lpips.LPIPS(net="vgg").eval()
        return lambda a, b: net(a, b).flatten()
    raise ValueError(name)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="dir or glob of sample images")
    ap.add_argument("--out", default="quality_levels.json")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--num-levels", type=int, default=5)
    ap.add_argument("--spacing", choices=list(SELECTORS), default="equal-distortion",
                    help="how to pick levels from the RD curve")
    ap.add_argument("--video-fps", type=float, nargs="+", default=[1.0, 2.0, 4.0],
                    help="fps options (a video uses one img-level token for frame_k + one fps token)")
    ap.add_argument("--metric", choices=["mse", "lpips"], default="mse")
    ap.add_argument("--max-images", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=6, help="batch at 512x512; scaled down for larger res")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.images, "**", "*"), recursive=True)
                   if os.path.isdir(args.images) else glob.glob(args.images))
    paths = [p for p in paths if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    paths = paths[:args.max_images]
    if not paths:
        raise SystemExit(f"no images found under {args.images}")
    print(f"{len(paths)} images, metric={args.metric}")

    tok = Flux2Tokenizer.from_pretrained(args.checkpoint)
    metric = load_metric(args.metric)
    sums = {k: 0.0 for k in K_GRID}
    n = 0

    # Preprocess every image at its PRODUCTION resolution (closest of 9 + crop),
    # then bucket by (w,h) so each batch is a single size. The curve is pooled
    # across the real resolution mix -> one representative ladder.
    from collections import defaultdict
    from mmcodec import preprocess
    buckets = defaultdict(list)
    for p in paths:
        try:
            x, res = preprocess.load(p)
            buckets[res].append(x)
        except Exception:
            continue
    res_counts = {preprocess.RESOLUTIONS[r]: len(v) for r, v in sorted(buckets.items())}
    print(f"resolution mix: {res_counts}", flush=True)

    base_px = 512 * 512                                           # --batch is the 512^2 size
    for res, xs in buckets.items():
        w, h = preprocess.RESOLUTIONS[res]
        bs = max(1, round(args.batch * base_px / (w * h)))        # scale batch -> ~constant VRAM
        if torch.cuda.is_available():
            torch.cuda.empty_cache()                              # release reserve between sizes
            torch.cuda.reset_peak_memory_stats()
        for i in range(0, len(xs), bs):
            imgs = torch.cat(xs[i:i + bs]).to(tok.device)
            codes = tok.encode(imgs)                               # (B,1024)
            for k in K_GRID:
                recon = tok.decode(codes[:, :k], width=w, height=h).to(imgs.dtype)
                sums[k] += float(metric(recon, imgs).sum())
            n += imgs.shape[0]
            if (n % 40) < bs or n >= len(paths):
                mem = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
                print(f"  swept {n}/{len(paths)} | {w}x{h} bs={bs} | peak VRAM {mem:.1f} GB", flush=True)

    curve = [(k, sums[k] / n) for k in K_GRID]
    dist = [d for _, d in curve]
    levels = SELECTORS[args.spacing](K_GRID, dist, args.num_levels)
    print(f"\nrate-distortion ({args.metric}, levels by {args.spacing}):")
    for k, d in curve:
        print(f"  k={k:5d}  d={d:.5f}" + ("   <-- LEVEL" if k in levels else ""))
    print(f"chosen image_levels = {levels}")

    # video: frame_k reuses the image levels (one img-level token), fps is separate
    print(f"video frame_k (= image levels) = {levels} | fps options = {args.video_fps}")

    out = {"image_levels": levels, "fps_options": args.video_fps,
           "image_rd_curve": curve, "metric": args.metric, "n_images": n,
           "resolution_mix": [[w, h, c] for (w, h), c in res_counts.items()]}
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
