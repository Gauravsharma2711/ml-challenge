"""Bearing envelope-spectrum features. Deterministic per row; nothing is fitted.

Pipeline per row (float32 input, float64 internally):
  1. Band-pass [400, 1000] Hz: Butterworth, order 4, second-order sections (numerically stable),
     zero-phase `sosfiltfilt` with odd-extension padding to limit start-up transients in a 1 s record.
  2. Envelope = |hilbert(band-passed)|. Its mean is removed, it is Hann-windowed (edge-leakage
     control instead of trimming, which would break the 1 Hz bin = 1 Hz mapping), and an amplitude
     spectrum is taken (DC and Nyquist not doubled).
  3. Targets come from each row's rpm and bearing geometry (bearings.csv, joined many-to-one by
     the loader): BPFO = bpfo_order * shaft, BPFI = bpfi_order * shaft, BSF2 = 2 * bsf_order * shaft,
     cage = ftf_order * shaft. Each target reads the peak in [f - tol, f + tol] with
     tol = max(min_tol_hz, rel_tol * f). Harmonics and sidebands are included only while they stay
     inside the valid band; an out-of-range window raises (see order_spectrum.peak_in_windows).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from .order_spectrum import NYQ_BIN, amplitude_spectrum, peak_in_windows

FS = 2048
DEFAULTS = {
    "band_hz": [400, 1000],
    "filter_order": 4,
    "rel_tol": 0.01,
    "min_tol_hz": 1.0,
    "harmonics": [1, 2],
    "eps": 1e-6,
    "floor_band_hz": [5, 500],
}
TARGETS = ("bpfo", "bpfi", "bsf2")


def feature_names(cfg: dict | None = None) -> list[str]:
    c = DEFAULTS | (cfg or {})
    names = []
    for t in TARGETS:
        names += [f"be_{t}_h{h}" for h in c["harmonics"]] + [f"be_{t}_snr"]
    names += ["be_bpfi_sb_minus", "be_bpfi_sb_plus", "be_bsf2_cage_minus", "be_bsf2_cage_plus",
              "be_shaft_1x", "be_floor", "be_band_rms", "be_band_kurtosis", "be_env_rms", "be_env_crest"]
    return names


def filter_sos(cfg: dict | None = None) -> np.ndarray:
    c = DEFAULTS | (cfg or {})
    lo, hi = c["band_hz"]
    if not (0 < lo < hi < FS / 2):
        raise ValueError(f"band {c['band_hz']} must satisfy 0 < lo < hi < {FS / 2}")
    return butter(c["filter_order"], [lo, hi], btype="bandpass", fs=FS, output="sos")


def compute(X: np.ndarray, meta: dict[str, np.ndarray], cfg: dict | None = None) -> np.ndarray:
    """X: float32 (n, 2048). meta: rpm, bpfo_order, bpfi_order, bsf_order, ftf_order arrays (n,)."""
    c = DEFAULTS | (cfg or {})
    if X.dtype != np.float32:
        raise ValueError("signal batch must be float32")
    eps, rt, mt = c["eps"], c["rel_tol"], c["min_tol_hz"]
    shaft = np.asarray(meta["rpm"], dtype=np.float64) / 60.0
    xf = sosfiltfilt(filter_sos(c), X.astype(np.float64), axis=1, padtype="odd")
    env = np.abs(hilbert(xf, axis=1))
    E = amplitude_spectrum(env.astype(np.float32), "hann", remove_mean=True).astype(np.float64)
    lo_b, hi_b = c["floor_band_hz"]
    floor = np.median(E[:, lo_b:hi_b], axis=1)
    f = {"bpfo": meta["bpfo_order"] * shaft, "bpfi": meta["bpfi_order"] * shaft,
         "bsf2": 2.0 * meta["bsf_order"] * shaft}
    cage = meta["ftf_order"] * shaft
    cols = []
    for t in TARGETS:
        hs = [peak_in_windows(E, h * f[t], rt, mt) for h in c["harmonics"]]
        cols += hs + [hs[0] / (floor + eps)]
    cols += [peak_in_windows(E, f["bpfi"] - shaft, rt, mt), peak_in_windows(E, f["bpfi"] + shaft, rt, mt),
             peak_in_windows(E, f["bsf2"] - cage, rt, mt), peak_in_windows(E, f["bsf2"] + cage, rt, mt),
             peak_in_windows(E, shaft, rt, mt), floor]
    band_rms = np.sqrt((xf ** 2).mean(axis=1))
    centered = xf - xf.mean(axis=1, keepdims=True)
    m2 = (centered ** 2).mean(axis=1)
    kurt = (centered ** 4).mean(axis=1) / (m2 ** 2 + 1e-30) - 3.0
    env_rms = np.sqrt((env ** 2).mean(axis=1))
    cols += [band_rms, kurt, env_rms, env.max(axis=1) / (env_rms + eps)]
    return np.column_stack(cols)


def max_target_hz(rpm_max: float, bearings) -> float:
    """Highest frequency read (incl. tolerance) for bounds documentation."""
    shaft = rpm_max / 60.0
    c = DEFAULTS
    top = max(max(c["harmonics"]) * max(bearings["bpfo_order"].max(), bearings["bpfi_order"].max(),
                                         2 * bearings["bsf_order"].max()) * shaft,
              (bearings["bpfi_order"].max() + 1) * shaft)
    return top * (1 + c["rel_tol"])
