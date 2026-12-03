"""Dense speed-normalized spectra (experiment ds-001; not used by the production pipeline).

Two per-row representations on fixed shaft-order grids (order = frequency / shaft_hz, shaft_hz = rpm / 60):

* ``dso_*`` dense ORDER spectrum of the raw signal. Orders, not Hz, because the fault signatures this data is
  labelled by (1X imbalance, 2X/3X misalignment, many harmonics and half orders for looseness) sit at fixed
  multiples of running speed; on an order axis the same physical line lands in the same column for every RPM.
* ``dse_*`` dense ENVELOPE spectrum, also on an order axis: bearing defect frequencies are fixed multiples of
  shaft speed for a given bearing (BPFO/BPFI/BSF orders in bearings.csv), so the same bearing's lines align
  across RPMs. The envelope is exactly the verified bearing_envelope procedure: 4th-order Butterworth band-pass
  400-1000 Hz applied forward-backward (sosfiltfilt, odd padding), |hilbert|, then the same amplitude spectrum.

Spectrum: float32 rows, mean removed, periodic Hann window, |rfft| / sum(window), non-DC/non-Nyquist bins doubled
(order_spectrum.amplitude_spectrum): a stationary sinusoid on a bin centre reads its amplitude in g. Bin k = k Hz
(2048 samples at 2048 Hz), so the physical resolution is 1 Hz = 1/shaft_hz orders (0.017-0.086 order for the
supplied 696-3613 rpm). Nothing here creates finer resolution.

Pooling onto the grid (no interpolation): grid point o covers [o - step/2, o + step/2] orders, i.e.
[lo, hi] Hz = that interval x shaft_hz. Its value is the MAX amplitude over FFT bins floor(lo) .. ceil(hi)
(the bins enclosing the interval). Max pooling keeps a narrow line's height instead of averaging it away; where a
cell is narrower than one bin (slow machines) the two enclosing bins are used, so adjacent cells can share a bin
- the representation never invents values between bins. A grid cell whose enclosing bins fall outside
[1, 1023] Hz (DC or the undoubled Nyquist bin) raises ValueError: out-of-range cells are never padded with zeros.
The default grids (0.25-16 orders; envelope 0.25-12) are inside that range for every supplied train/test row.

Compression: log1p(amplitude / 1e-3 g), a fixed (not learned) monotone map. Tree models are invariant to it;
it is documented for other consumers. Absolute level stays available through the existing rms / amplitude
features. No normalization is learned across machines, so nothing here needs fitting inside a training fold;
features depend only on the signal row and its rpm (never on id, label, fold or row_index).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import hilbert, sosfiltfilt

from . import bearing_envelope, order_spectrum
from .data import Dataset, iter_signal_batches
from .order_spectrum import amplitude_spectrum

CODE_VERSION = "dense-spectrum-1"
VALID_BINS = (1, 1023)              # Hz; bin 0 = DC, bin 1024 = Nyquist (not doubled)
DEFAULTS = {
    "representations": ["order", "envelope"],
    "order_grid": {"start": 0.25, "stop": 16.0, "step": 0.05},
    "envelope_grid": {"start": 0.25, "stop": 12.0, "step": 0.05},
    "log_ref_g": 1e-3,
    "batch_rows": 1000,
}
PREFIX = {"order": "dso", "envelope": "dse"}
REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "cache" / "features"                            # git-ignored


def _cfg(cfg: dict | None) -> dict:
    c = DEFAULTS | (cfg or {})
    bad = set(c["representations"]) - set(PREFIX)
    if bad or not c["representations"]:
        raise ValueError(f"representations must be a non-empty subset of {sorted(PREFIX)}, got {c['representations']}")
    return c


def grid(g: dict) -> np.ndarray:
    n = int(round((g["stop"] - g["start"]) / g["step"]))
    if n < 1 or g["start"] <= 0 or g["step"] <= 0:
        raise ValueError(f"invalid grid {g}")
    return np.round(g["start"] + g["step"] * np.arange(n + 1), 6)


def feature_names(cfg: dict | None = None) -> list[str]:
    c = _cfg(cfg)
    names = []
    for rep in c["representations"]:
        names += [f"{PREFIX[rep]}_{o:05.2f}".replace(".", "p") for o in grid(c[f"{rep}_grid"])]
    return names


def pool_orders(A: np.ndarray, shaft_hz: np.ndarray, g: dict) -> np.ndarray:
    """Max-pool an amplitude spectrum A (n, 1025; bin k = k Hz) onto the order grid g. Raises outside VALID_BINS."""
    o = grid(g)
    half = g["step"] / 2.0
    lo = np.floor((o[None, :] - half) * shaft_hz[:, None]).astype(np.int64)
    hi = np.ceil((o[None, :] + half) * shaft_hz[:, None]).astype(np.int64)
    bad = (lo < VALID_BINS[0]) | (hi > VALID_BINS[1])
    if bad.any():
        r = np.unique(np.nonzero(bad)[0])
        raise ValueError(f"order grid {g} leaves [{VALID_BINS[0]}, {VALID_BINS[1]}] Hz for batch rows {r[:10].tolist()} "
                         f"(shaft_hz {shaft_hz[r[:3]].tolist()}); narrow the grid instead of padding")
    out = np.take_along_axis(A, lo, axis=1)
    for j in range(1, int((hi - lo).max()) + 1):
        out = np.maximum(out, np.take_along_axis(A, np.minimum(lo + j, hi), axis=1))
    return out


def envelope_spectrum(X: np.ndarray) -> np.ndarray:
    """bearing_envelope's verified envelope: sosfiltfilt band-pass (default 400-1000 Hz) -> |hilbert| -> spectrum."""
    xf = sosfiltfilt(bearing_envelope.filter_sos(), X.astype(np.float64), axis=1, padtype="odd")
    env = np.abs(hilbert(xf, axis=1))
    return amplitude_spectrum(env.astype(np.float32), "hann", remove_mean=True).astype(np.float64)


def compute(X: np.ndarray, rpm: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    """Dense features for a float32 batch (n, 2048) with its rpm (n,). Columns in feature_names(cfg) order."""
    c = _cfg(cfg)
    if X.dtype != np.float32:
        raise ValueError("signal batch must be float32")
    rpm = np.asarray(rpm, dtype=np.float64)
    if rpm.shape != (len(X),) or not np.isfinite(rpm).all() or (rpm <= 0).any():
        raise ValueError("rpm must be finite, positive and one per row")
    shaft = rpm / 60.0
    cols = []
    for rep in c["representations"]:
        A = amplitude_spectrum(X).astype(np.float64) if rep == "order" else envelope_spectrum(X)
        cols.append(np.log1p(pool_orders(A, shaft, c[f"{rep}_grid"]) / c["log_ref_g"]))
    out = np.hstack(cols)
    if not np.isfinite(out).all():
        raise ValueError("non-finite dense spectrum values")
    return out


def _source_sha256() -> str:
    """Source version of everything this module computes with (CRLF-normalized, so checkouts agree)."""
    h = hashlib.sha256()
    for mod in (__file__, order_spectrum.__file__, bearing_envelope.__file__):
        h.update(Path(mod).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def cache_key(manifest_hash: str, split: str, cfg: dict | None = None) -> str:
    payload = {"manifest_hash": manifest_hash, "split": split, "config": _cfg(cfg), "code_version": CODE_VERSION,
               "source_sha256": _source_sha256(), "columns": feature_names(cfg),
               "fitted_scope": "none (per-row deterministic; no cross-machine statistics)"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def build(ds: Dataset, cfg: dict | None = None, batch_rows: int | None = None) -> pd.DataFrame:
    c = _cfg(cfg)
    meta = ds.meta.sort_values("row_index").set_index("row_index")
    if not np.array_equal(meta.index.to_numpy(), np.arange(len(meta))):
        raise ValueError("dataset meta must cover row_index 0..n-1")
    parts = [compute(x, meta.loc[rows, "rpm"].to_numpy(), c)
             for rows, x in iter_signal_batches(ds.signals, batch_rows=batch_rows or c["batch_rows"])]
    return pd.DataFrame(np.vstack(parts), columns=feature_names(c), index=pd.Index(meta.index.to_numpy(), name="row_index"))


def load_or_build(ds: Dataset, split: str, cfg: dict | None, manifest_hash: str,
                  use_cache: bool = True) -> tuple[pd.DataFrame, dict]:
    key = cache_key(manifest_hash, split, cfg)
    names = feature_names(cfg)
    path = CACHE_DIR / f"dense_{split}_{key[:24]}.npz"
    info = {"cache_key": key, "cache_path": path.relative_to(REPO_ROOT).as_posix(), "cache_hit": False}
    if use_cache and path.exists():
        z = np.load(path, allow_pickle=False)
        if str(z["key"]) != key or list(z["columns"]) != names or len(z["row_index"]) != len(ds.meta):
            raise ValueError(f"stale dense cache {path.name}; delete it and rerun")
        info["cache_hit"] = True
        return pd.DataFrame(z["X"], columns=names, index=pd.Index(z["row_index"], name="row_index")), info
    feats = build(ds, cfg)
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(path, X=feats.to_numpy(), row_index=feats.index.to_numpy(), columns=np.array(names), key=np.array(key))
    return feats, info
