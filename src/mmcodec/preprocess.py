"""Shared image preprocessing: pick the closest of the 9 supported resolutions,
center-crop to that aspect, resize. Used by BOTH the pretokenizer and the
calibration so they can never drift.

Why it matters: the tokenizer emits a fixed 1024 codes at every resolution, so a
given token count k is much higher fidelity at 256x256 (256 latent patches) than
at 768x768 (2304 patches). Encoding (and calibrating) at the real production
resolution is therefore necessary for the quality ladder to mean anything.

Resolution choice (closest of 9): pick the supported (w,h) whose aspect is
closest to native (minimize cropping). Aspect strictly dominates; for the square
aspect (3 options) the nearest side breaks the tie.

Fitting into the chosen (w,h) ALWAYS downscales (the whole image is resized into
the bucket); cropping only removes the aspect residual. No letterboxing -- we
never pad, so there are no wasted tokens.
"""
from __future__ import annotations

import math

from .spec import RESOLUTIONS


def crop_fraction(a: float, ar: float) -> float:
    """Fraction of the long dimension cropped to turn native aspect `a` into `ar`."""
    return 1.0 - (ar / a if a >= ar else a / ar)


def choose_resolution(width: int, height: int) -> int:
    """Native (W,H) -> index into RESOLUTIONS. Crop (aspect) strictly dominates;
    nearest size is only a tiebreak."""
    a = width / height
    short_n = min(width, height)

    def key(i):
        w, h = RESOLUTIONS[i]
        crop = crop_fraction(a, w / h)
        size = abs(math.log(min(w, h) / short_n))
        return (round(crop, 3), size)                 # tuple compare -> aspect first

    return min(range(len(RESOLUTIONS)), key=key)


def resolution_index(width: int, height: int) -> int:
    """Index of an exact supported (w,h); errors if not one of the 9."""
    return RESOLUTIONS.index((width, height))


def crop_resize(im, res: int):
    """PIL image -> PIL image at RESOLUTIONS[res]: center-crop the aspect residual,
    then downscale the whole frame into the bucket. No padding."""
    from PIL import Image
    w, h = RESOLUTIONS[res]
    W, H = im.size
    tar = w / h
    if W / H > tar:                                   # too wide -> crop width
        nw = round(H * tar); x0 = (W - nw) // 2
        im = im.crop((x0, 0, x0 + nw, H))
    else:                                             # too tall -> crop height
        nh = round(W / tar); y0 = (H - nh) // 2
        im = im.crop((0, y0, W, y0 + nh))
    return im.resize((w, h), Image.BICUBIC)


def to_tensor(im):
    """PIL RGB -> (1,3,H,W) float in [-1,1]."""
    import numpy as np
    import torch
    x = torch.from_numpy(np.asarray(im).copy()).float().permute(2, 0, 1) / 127.5 - 1.0
    return x.unsqueeze(0)


def load(source, res: int | None = None):
    """path | bytes | PIL.Image -> (tensor (1,3,h,w) in [-1,1], res_index).
    res defaults to the closest-of-9 for the source's native size."""
    import io
    from PIL import Image
    if isinstance(source, (bytes, bytearray)):
        im = Image.open(io.BytesIO(source))
    elif isinstance(source, str):
        im = Image.open(source)
    else:
        im = source
    im = im.convert("RGB")
    if res is None:
        res = choose_resolution(*im.size)
    return to_tensor(crop_resize(im, res)), res
