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
    if feature_cfg.get("set") == "composite":      # baseline keys stay identical to Phase 2
        payload["composite_code_version"] = COMPOSITE_CODE_VERSION
        payload["columns"] = feature_names_for(feature_cfg)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_or_extract(ds: Dataset, split: str, feature_cfg: dict, manifest_hash: str,
                    use_cache: bool = True) -> tuple[pd.DataFrame, dict]:
    """Return (features, info). The cache is keyed by manifest hash, feature config and code version."""
    key = cache_key(manifest_hash, split, feature_cfg)
    names = feature_names_for(feature_cfg)
    path = CACHE_DIR / f"{split}_{key[:24]}.npz"
    shown = path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path.name
    info = {"cache_key": key, "cache_path": shown, "cache_hit": False}
    if use_cache and path.exists():
        z = np.load(path, allow_pickle=False)
        stored_key = str(z["key"])
        if stored_key != key or list(z["columns"]) != names or len(z["row_index"]) != len(ds.meta):
            raise FeatureError(f"stale or mismatched feature cache {path.name}: stored key {stored_key[:16]}…, "
                               f"expected {key[:16]}…. Delete it and rerun.")
        info["cache_hit"] = True
        return pd.DataFrame(z["X"], columns=names,
                            index=pd.Index(z["row_index"], name="row_index")), info
    feats = build_features(ds, feature_cfg)
    if list(feats.columns) != names:
        raise FeatureError("built feature columns differ from feature_names_for(config)")
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(path, X=feats.to_numpy(), row_index=feats.index.to_numpy(),
                 columns=np.array(names), key=np.array(key))
    return feats, info


# ----------------------------------------------------------------------------- Phase 3 composite sets
COMPOSITE_CODE_VERSION = "p3-features-1"
FAMILIES = ("order_spectrum", "bearing_envelope", "time_shape")


def _family_module(name: str):
    from . import bearing_envelope, order_spectrum, time_shape
    return {"order_spectrum": order_spectrum, "bearing_envelope": bearing_envelope, "time_shape": time_shape}[name]


def feature_names_for(feature_cfg: dict) -> list[str]:
    """Column list for a feature config: 'baseline' (22) or 'composite' (baseline variant + families)."""
    if feature_cfg.get("set", "baseline") == "baseline":
        return list(FEATURE_COLUMNS)
    if feature_cfg["set"] != "composite":
        raise FeatureError(f"unknown feature set {feature_cfg['set']!r}")
    names = list(FEATURE_COLUMNS) if feature_cfg.get("include_baseline", True) else []
    for fam in feature_cfg.get("families", []):
        if fam not in FAMILIES:
            raise FeatureError(f"unknown feature family {fam!r}; expected one of {FAMILIES}")
        names += _family_module(fam).feature_names(feature_cfg.get(fam))
    if len(set(names)) != len(names):
        raise FeatureError("duplicate feature names")
    return names


def build_features(ds: Dataset, feature_cfg: dict) -> pd.DataFrame:
    """All features for every row of ds, float64, index = original row_index, in feature_names_for order."""
    batch_rows = feature_cfg.get("batch_rows", 1000)
    if feature_cfg.get("set", "baseline") == "baseline":
        return extract(ds, feature_cfg["variant"], batch_rows)
    names = feature_names_for(feature_cfg)
    base = extract(ds, feature_cfg["variant"], batch_rows)
    meta = ds.meta.sort_values("row_index").set_index("row_index")
    parts = []
    for rows, x in iter_signal_batches(ds.signals, batch_rows=batch_rows):
        m = meta.loc[rows]
        cols = []
        for fam in feature_cfg.get("families", []):
            sub = feature_cfg.get(fam)
            if fam == "order_spectrum":
                cols.append(_family_module(fam).compute(x, m["rpm"].to_numpy(), sub))
            elif fam == "bearing_envelope":
                cols.append(_family_module(fam).compute(
                    x, {k: m[k].to_numpy(dtype=np.float64) for k in ("rpm", "bpfo_order", "bpfi_order", "bsf_order", "ftf_order")}, sub))
            else:
                cols.append(_family_module(fam).compute(x, sub))
        parts.append(np.hstack(cols) if cols else np.empty((len(rows), 0)))
    fam_names = names[len(FEATURE_COLUMNS):] if feature_cfg.get("include_baseline", True) else names
    fam = pd.DataFrame(np.vstack(parts), columns=fam_names, index=base.index)
    out = pd.concat([base, fam], axis=1) if feature_cfg.get("include_baseline", True) else fam
    out = out[names].astype(np.float64)
    bad = ~np.isfinite(out.to_numpy())
    if bad.any():
        r, c = np.argwhere(bad)[0]
        raise FeatureError(f"{int(bad.sum())} non-finite feature values (first: row_index {out.index[r]}, column {names[c]})")
    return out
