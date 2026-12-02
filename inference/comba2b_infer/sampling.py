"""Next-token sampling over a restricted candidate set (numpy only).

Rules: softmax(logits / T), nucleus (top-p) cut that
always keeps the best token, optional repetition penalty on text. Nothing is re-ranked or filtered beyond the
candidate set (text positions: the text space; image positions: the 65,536 image codes; audio positions: the audio
codes + EOA).

The random stream comes from numpy's default_rng(seed), not torch.Generator, so a seed does not reproduce torch-based
samples token for token.
"""
from __future__ import annotations

import numpy as np


def to_numpy(logits) -> np.ndarray:
    """torch tensor (any device / dtype) or array-like -> float32 numpy vector."""
    if hasattr(logits, "detach"):
        logits = logits.detach().float().cpu().numpy()
    return np.asarray(logits, dtype=np.float32)


def pick(logits, cand, temperature: float, top_p: float, rng, seen=None, rep_penalty: float = 1.0,
         penalise: bool = False) -> int:
    """Sample one id from `cand` (1-D int array of vocabulary ids). temperature <= 0 -> argmax."""
    lg = to_numpy(logits)[cand].copy()
    if penalise and seen and rep_penalty != 1.0:
        pos = {int(t): i for i, t in enumerate(cand)}
        for t in seen:
            i = pos.get(int(t))
            if i is not None:
                lg[i] = lg[i] / rep_penalty if lg[i] > 0 else lg[i] * rep_penalty
    if temperature <= 0:
        return int(cand[int(np.argmax(lg))])
    z = lg / max(temperature, 1e-5)
    z = z - z.max()
    p = np.exp(z.astype(np.float64))
    p /= p.sum()
    if top_p < 1.0:
        order = np.argsort(-p, kind="stable")
        s = p[order]
        keep = (np.cumsum(s) - s) < top_p
        keep[0] = True
        mask = np.zeros_like(p, dtype=bool)
        mask[order[keep]] = True
        p = np.where(mask, p, 0.0)
        p /= p.sum()
    return int(cand[int(rng.choice(len(cand), p=p))])


def choice(logits, tokens, temperature: float, top_p: float, rng):
    """Pick one of a few header tokens (size / quality). -> (token, [(index, probability)] sorted high to low)."""
    cand = np.asarray(tokens, dtype=np.int64)
    probs = []
    if temperature > 0:
        z = to_numpy(logits)[cand] / max(temperature, 1e-5)
        z = z - z.max()
        p = np.exp(z.astype(np.float64))
        p /= p.sum()
        probs = sorted(((i, round(float(p[i]), 3)) for i in range(len(cand))), key=lambda x: -x[1])
    return pick(logits, cand, temperature, top_p, rng), probs
