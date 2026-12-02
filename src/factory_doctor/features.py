"""Baseline feature extraction (Phase 2).

baseline_v1 reproduces ``simple_features`` from starter_notebook.ipynb exactly:
    rms = X.std(1)              (standard deviation, despite the name)
    crest = peak / X.std(1)
baseline_v2 changes ONLY those two statistics:
    rms = sqrt(mean(x**2))      (true RMS)
    crest = peak / true RMS
Everything else (column order, FFT power, band edges, log(sum + 1e-9), metadata encoding)
is identical. No RPM-order or bearing-envelope features (Phase 3).

Signals are read in bounded float16 batches and cast to float32 before any calculation, as the
notebook does with ``.astype(np.float32)``. Computations are per row, so results do not depend
on batch size. Output columns are cast to float64 losslessly, which matches what
HistGradientBoostingClassifier does internally, and are indexed by the original ``row_index``.
Identifier, label and split columns are never inputs to the features.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .data import Dataset, iter_signal_batches

FEATURE_CODE_VERSION = "baseline-features-1"
BANDS_HZ = [0, 50, 100, 200, 400, 1025]
LOG_EPS = 1e-9
MACHINE_TYPES = ["pump", "fan", "compressor", "conveyor_motor"]   # notebook's one-hot order
NUMERIC_META = ["rpm", "load_pct", "power_kw", "age_years", "temperature_c"]
REQUIRED_META = NUMERIC_META + ["sensor_mount", "machine_type"]
VARIANTS = ("v1_std", "v2_true_rms")

SIGNAL_COLUMNS = ["rms", "peak", "crest", "kurtosis", "skew", "p01", "p99"]
BAND_COLUMNS = [f"band_{a}_{b}" for a, b in zip(BANDS_HZ[:-1], BANDS_HZ[1:])]
META_COLUMNS = NUMERIC_META + ["motor_base"] + MACHINE_TYPES
FEATURE_COLUMNS = SIGNAL_COLUMNS + BAND_COLUMNS + META_COLUMNS          # 22, fixed order

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "cache" / "features"                            # git-ignored


class FeatureError(ValueError):
    pass


def signal_features(X: np.ndarray, variant: str) -> pd.DataFrame:
    """Per-row signal statistics + band energies for a float32 batch (rows x 2048)."""
    if variant not in VARIANTS:
        raise FeatureError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    if X.dtype != np.float32:
        raise FeatureError(f"signal batch must be float32, got {X.dtype}")
    S = np.abs(np.fft.rfft(X, axis=1)) ** 2
    peak = np.abs(X).max(1)
    if variant == "v1_std":
        level = X.std(1)                                   # notebook behaviour
    else:
        level = np.sqrt(np.mean(np.square(X), axis=1))     # true RMS (float32 accumulation, like X.std)
    with np.errstate(divide="ignore", invalid="ignore"):   # zero denominators surface as inf/nan, then fail below
        crest = peak / level
    f = pd.DataFrame({
        "rms": level, "peak": peak, "crest": crest,
        "kurtosis": stats.kurtosis(X, axis=1), "skew": stats.skew(X, axis=1),
        "p01": np.percentile(X, 1, axis=1), "p99": np.percentile(X, 99, axis=1),
    })
    for (a, b), col in zip(zip(BANDS_HZ[:-1], BANDS_HZ[1:]), BAND_COLUMNS):
        f[col] = np.log(S[:, a:b].sum(1) + LOG_EPS)
    return f


def metadata_features(meta: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_META if c not in meta.columns]
    if missing:
        raise FeatureError(f"missing required metadata columns: {missing}")
    f = pd.DataFrame({c: meta[c].to_numpy() for c in NUMERIC_META})
    f["motor_base"] = (meta["sensor_mount"] == "motor_base").astype(int).to_numpy()
    for ty in MACHINE_TYPES:
        f[ty] = (meta["machine_type"] == ty).astype(int).to_numpy()
    return f


def extract(ds: Dataset, variant: str, batch_rows: int = 1000) -> pd.DataFrame:
    """22 features for every row of ``ds`` (original order), float64, index = row_index."""
    meta = ds.meta.sort_values("row_index")
    if not np.array_equal(meta["row_index"].to_numpy(), np.arange(len(meta))):
        raise FeatureError("dataset meta must cover row_index 0..n-1")
    parts = [signal_features(x, variant) for _, x in iter_signal_batches(ds.signals, batch_rows=batch_rows)]
    sig = pd.concat(parts, ignore_index=True)
    out = pd.concat([sig, metadata_features(meta)], axis=1)[FEATURE_COLUMNS].astype(np.float64)
    out.index = pd.Index(meta["row_index"].to_numpy(), name="row_index")
    bad = ~np.isfinite(out.to_numpy())
    if bad.any():
        r, c = np.argwhere(bad)[0]
        raise FeatureError(f"{int(bad.sum())} non-finite feature values (first: row_index {out.index[r]}, "
                           f"column {FEATURE_COLUMNS[c]}); a zero denominator or constant signal is the usual cause")
    return out


# ----------------------------------------------------------------------------- cache
def cache_key(manifest_hash: str, split: str, feature_cfg: dict) -> str:
    payload = {"manifest_hash": manifest_hash, "split": split, "feature_config": feature_cfg,
               "code_version": FEATURE_CODE_VERSION, "columns": FEATURE_COLUMNS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_or_extract(ds: Dataset, split: str, feature_cfg: dict, manifest_hash: str,
                    use_cache: bool = True) -> tuple[pd.DataFrame, dict]:
    """Return (features, info). The cache is keyed by manifest hash, feature config and code version."""
    key = cache_key(manifest_hash, split, feature_cfg)
    path = CACHE_DIR / f"{split}_{key[:24]}.npz"
    shown = path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path.name
    info = {"cache_key": key, "cache_path": shown, "cache_hit": False}
    if use_cache and path.exists():
        z = np.load(path, allow_pickle=False)
        stored_key = str(z["key"])
        if stored_key != key or list(z["columns"]) != FEATURE_COLUMNS or len(z["row_index"]) != len(ds.meta):
            raise FeatureError(f"stale or mismatched feature cache {path.name}: stored key {stored_key[:16]}…, "
                               f"expected {key[:16]}…. Delete it and rerun.")
        info["cache_hit"] = True
        return pd.DataFrame(z["X"], columns=FEATURE_COLUMNS,
                            index=pd.Index(z["row_index"], name="row_index")), info
    feats = extract(ds, feature_cfg["variant"], feature_cfg.get("batch_rows", 1000))
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(path, X=feats.to_numpy(), row_index=feats.index.to_numpy(),
                 columns=np.array(FEATURE_COLUMNS), key=np.array(key))
    return feats, info
