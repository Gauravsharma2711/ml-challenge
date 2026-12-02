"""RPM-aware (order-tracked) spectral features. Deterministic per row; nothing is fitted.

Spectrum: n = 2048 samples at 2048 Hz, so FFT bin k is exactly k Hz (1 Hz resolution; no
zero-padding, which would interpolate but not resolve). Single-sided amplitude spectrum:
    A[k] = c_k * |rfft(w * (x - mean(x)))| / sum(w),   c_k = 2 except at DC (k = 0) and Nyquist (k = 1024)
so a sinusoid of amplitude a that lies exactly on a bin reads about a (Hann scalloping up to about 15% between bins).

Order targets f = order * rpm / 60 are rarely integers. Each target reads the PEAK of A over
bins [f - tol, f + tol], tol = max(min_tol_hz, rel_tol * f), where rel_tol covers the ±0.5%
tachometer error plus margin. Windows are clipped to [1, 1023]. A window outside that range
(or empty) raises, rather than silently reading a wrong bin.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import get_window

FS = 2048
N = 2048
NYQ_BIN = N // 2

DEFAULTS = {
    "window": "hann",
    "remove_mean": True,
    "orders": [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10],
    "rel_tol": 0.01,
    "min_tol_hz": 1.0,
    "eps": 1e-6,                    # g; added to ratio denominators
    "floor_band_hz": [1, 400],      # band for the median noise floor
    "hum_hz": [50, 100],
}


def _name(o: float) -> str:
    return f"o{str(o).replace('.', 'p').removesuffix('p0')}x"


def feature_names(cfg: dict | None = None) -> list[str]:
    c = DEFAULTS | (cfg or {})
    names = [f"os_amp_{_name(o)}" for o in c["orders"]]
    names += ["os_ratio_2x_1x", "os_ratio_3x_1x", "os_ratio_h3to10_1x", "os_ratio_half_1x",
              "os_snr_1x", "os_snr_2x", "os_harm_concentration", "os_flatness", "os_entropy", "os_centroid_hz",
              "os_floor"]
    names += [f"os_hum_{h}hz" for h in c["hum_hz"]] + ["os_d1x_hum_hz", "os_d2x_hum_hz"]
    return names


def amplitude_spectrum(X: np.ndarray, window: str = "hann", remove_mean: bool = True) -> np.ndarray:
    if X.dtype != np.float32 or X.shape[1] != N:
        raise ValueError(f"expected float32 rows of {N} samples, got {X.dtype} {X.shape}")
    w = get_window(window, N, fftbins=True).astype(np.float32)
    x = X - X.mean(axis=1, keepdims=True) if remove_mean else X
    A = np.abs(np.fft.rfft(x * w, axis=1)) / w.sum()
    A[:, 1:NYQ_BIN] *= 2.0                       # DC and Nyquist bins are not doubled
    return A


def peak_in_windows(A: np.ndarray, f_hz: np.ndarray, rel_tol: float, min_tol_hz: float) -> np.ndarray:
    """Max of A over [f - tol, f + tol] per row. A: (n, 1025); f_hz: (n,). Raises on invalid windows."""
    tol = np.maximum(min_tol_hz, rel_tol * f_hz)
    lo = np.ceil(f_hz - tol).astype(int)
    hi = np.floor(f_hz + tol).astype(int)
    if (lo < 1).any() or (hi > NYQ_BIN - 1).any() or (hi < lo).any():
        bad = np.flatnonzero((lo < 1) | (hi > NYQ_BIN - 1) | (hi < lo))[:3]
        raise ValueError(f"frequency window outside [1, {NYQ_BIN - 1}] Hz for rows {bad.tolist()} "
                         f"(f = {f_hz[bad].round(2).tolist()} Hz)")
    width = int((hi - lo).max()) + 1
    idx = lo[:, None] + np.arange(width)[None, :]
    valid = idx <= hi[:, None]
    vals = np.take_along_axis(A, np.minimum(idx, NYQ_BIN - 1), axis=1)
    return np.where(valid, vals, -np.inf).max(axis=1)


def compute(X: np.ndarray, rpm: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    """Return (n, len(feature_names(cfg))) float64 for a float32 batch and its rpm values."""
    c = DEFAULTS | (cfg or {})
    eps = c["eps"]
    shaft = np.asarray(rpm, dtype=np.float64) / 60.0
    A = amplitude_spectrum(X, c["window"], c["remove_mean"]).astype(np.float64)
    amps = {o: peak_in_windows(A, o * shaft, c["rel_tol"], c["min_tol_hz"]) for o in c["orders"]}
    a1 = amps[1]
    lo_b, hi_b = c["floor_band_hz"]
    floor = np.median(A[:, lo_b:hi_b], axis=1)
    P = A[:, 1:NYQ_BIN] ** 2                                  # power, excluding DC and Nyquist
    total = P.sum(axis=1)
    harm_power = sum(amps[o] ** 2 for o in c["orders"] if float(o).is_integer())
    p_norm = P / (total[:, None] + eps ** 2)
    entropy = -(p_norm * np.log(p_norm + 1e-30)).sum(axis=1) / np.log(P.shape[1])
    flatness = np.exp(np.log(P + 1e-30).mean(axis=1)) / (P.mean(axis=1) + 1e-30)
    freqs = np.arange(1, NYQ_BIN, dtype=np.float64)
    centroid = (P * freqs).sum(axis=1) / (total + 1e-30)
    high = sum(amps[o] for o in c["orders"] if float(o).is_integer() and 3 <= o <= 10)
    half = sum(amps[o] for o in c["orders"] if not float(o).is_integer())
    cols = [amps[o] for o in c["orders"]]
    cols += [amps[2] / (a1 + eps), amps[3] / (a1 + eps), high / (a1 + eps), half / (a1 + eps),
             a1 / (floor + eps), amps[2] / (floor + eps), harm_power / (total + eps ** 2), flatness, entropy, centroid,
             floor]
    hum = [peak_in_windows(A, np.full_like(shaft, h), 0.0, c["min_tol_hz"]) for h in c["hum_hz"]]
    hums = np.array(c["hum_hz"], dtype=np.float64)
    d1 = np.abs(shaft[:, None] - hums[None, :]).min(axis=1)
    d2 = np.abs(2 * shaft[:, None] - hums[None, :]).min(axis=1)
    out = np.column_stack(cols + hum + [d1, d2])
    return out
