"""Pure-numpy quality-level selection (no torch) so it is unit-testable locally.

`knees()` turns a rate-distortion curve distortion(k) into the level k-values, at
the points where the curve bows furthest below the rate--distortion chord
(Kneedle-style). `calibrate_image.py` produces the curve on a GPU box and calls
this to pick levels.
"""
from __future__ import annotations

import numpy as np

# k grid to probe (always include the full 1024). Extends down to 8 to
# characterize the very-low-rate regime for a genuinely cheap quality tier.
K_GRID = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]


def knees(ks, dist, num_levels):
    """ks: probed token counts (ascending). dist: mean distortion at each k
    (descending, diminishing returns). Returns `num_levels` ascending k-values,
    always including the full-rate end.

    The chord is measured in LOG-k space -- token budgets are geometric, and a
    linear-k chord squashes the whole elbow into the low-k corner (which made the
    first MSE run pick 128/192/256 bunched together)."""
    ks = list(ks)
    lk = np.log(np.array(ks, float))
    x = (lk - lk[0]) / (lk[-1] - lk[0])              # geometric spacing in [0,1]
    y = np.array(dist, float) - dist[-1]
    y = y / (y[0] if y[0] else 1.0)                  # 1 at k0 -> 0 at full rate
    chord = y[0] + (y[-1] - y[0]) * x
    gap = chord - y                                  # bow below the chord
    order = np.argsort(gap)[::-1]
    picks = {ks[i] for i in order[:max(num_levels - 1, 1)]} | {ks[-1]}
    picks = sorted(picks)
    return picks[:num_levels] if len(picks) >= num_levels else picks


def equal_distortion(ks, dist, num_levels):
    """Levels evenly spaced in DISTORTION -> each level is a roughly equal quality
    step (cheap..full). The right objective for a usable tail-drop ladder: an RD
    curve has one elbow, so knee-picking clusters; equal steps spread the rungs."""
    ks, dist = list(ks), list(dist)
    targets = np.linspace(dist[0], dist[-1], num_levels)
    picks = {ks[int(np.argmin([abs(d - t) for d in dist]))] for t in targets}
    picks.add(ks[-1])
    return sorted(picks)


def log_spaced(ks, dist, num_levels):
    """Levels evenly spaced in LOG-k -> equal token-budget steps (ignores the curve)."""
    ks = list(ks)
    lk = np.linspace(np.log(ks[0]), np.log(ks[-1]), num_levels)
    picks = {min(ks, key=lambda k: abs(np.log(k) - t)) for t in lk}
    return sorted(picks)


SELECTORS = {"equal-distortion": equal_distortion, "knee": knees, "log-k": log_spaced}
