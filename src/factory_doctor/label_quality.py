"""Improvement cycle 1, E3: conservative suspected-label flagging (self-confidence, capped).

Pure functions. The caller passes inner cross-fitted probabilities for OUTER-TRAINING rows only;
outer validation labels never reach this module. Flags are "suspected", never treated as truth:
rows are down-weighted, labels are never edited.
"""
from __future__ import annotations

import numpy as np

from .data import CLASS_ORDER


def self_confidence(P: np.ndarray, y) -> np.ndarray:
    """Probability assigned to the given label (columns of P in CLASS_ORDER)."""
    idx = np.array([CLASS_ORDER.index(v) for v in y])
    return P[np.arange(len(idx)), idx]


def flag_suspects(P: np.ndarray, y, p_given_max: float = 0.01, p_pred_min: float = 0.9,
                  cap_frac: float = 0.01, max_class_frac: float = 0.02) -> np.ndarray:
    """Boolean mask of suspected label errors.

    Eligible: p(given label) < p_given_max AND max probability >= p_pred_min (a confident, different
    prediction). Ranked by ascending self-confidence; at most cap_frac of all rows and at most
    max_class_frac of each given class are flagged (so no class is disproportionately discarded).
    """
    P = np.asarray(P, dtype=np.float64)
    y = np.asarray(y)
    if P.shape != (len(y), len(CLASS_ORDER)) or not np.isfinite(P).all():
        raise ValueError("P must be finite with shape (n_rows, 5) in CLASS_ORDER")
    sc = self_confidence(P, y)
    eligible = (sc < p_given_max) & (P.max(axis=1) >= p_pred_min)
    cap_total = int(np.floor(cap_frac * len(y)))
    cap_class = {c: int(np.floor(max_class_frac * (y == c).sum())) for c in CLASS_ORDER}
    used = {c: 0 for c in CLASS_ORDER}
    mask = np.zeros(len(y), dtype=bool)
    for i in np.argsort(sc, kind="stable"):
        if not eligible[i] or mask.sum() >= cap_total:
            continue
        if used[y[i]] < cap_class[y[i]]:
            mask[i] = True
            used[y[i]] += 1
    return mask
