"""Time-domain waveform-shape indicators (looseness: clipped, lopsided waveform). Per row; no fitting."""
from __future__ import annotations

import numpy as np

DEFAULTS = {"clip_rel": 0.98, "eps": 1e-6}


def feature_names(cfg: dict | None = None) -> list[str]:
    return ["ts_peak_to_peak", "ts_asymmetry", "ts_pos_neg_peak_ratio", "ts_clip_fraction",
            "ts_impulse_factor", "ts_shape_factor", "ts_margin_factor"]


def compute(X: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    c = DEFAULTS | (cfg or {})
    if X.dtype != np.float32:
        raise ValueError("signal batch must be float32")
    eps = c["eps"]
    x = X.astype(np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    mx, mn = x.max(axis=1), x.min(axis=1)
    peak = np.maximum(mx, -mn)
    rms = np.sqrt((x ** 2).mean(axis=1))
    mean_abs = np.abs(x).mean(axis=1)
    sqrt_mean = (np.sqrt(np.abs(x)).mean(axis=1)) ** 2
    # share of samples within (1 - clip_rel) of the extreme on either side (flat-topped / clipped)
    clip = ((x >= c["clip_rel"] * mx[:, None]) | (x <= c["clip_rel"] * mn[:, None])).mean(axis=1)
    return np.column_stack([
        mx - mn,
        (mx + mn) / (mx - mn + eps),
        mx / (-mn + eps),
        clip,
        peak / (mean_abs + eps),
        rms / (mean_abs + eps),
        peak / (sqrt_mean + eps),
    ])
