"""Phase 5 frozen pipeline: configs/final_pipeline.json (single p3-002 model, argmax).

Shared by scripts/train_final.py, scripts/predict.py and scripts/verify_phase5.py so that
confirmation, full-data fitting and inference run the identical code path.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluation as ev
from .data import Dataset, load_dataset
from .features import feature_names_for, load_or_extract

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "final_pipeline.json"
PROBA_TOL = 1e-6


class PipelineError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


def load_config() -> dict:
    """Load the frozen config and refuse to run if any pinned hash or the class order has drifted."""
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    base = REPO_ROOT / cfg["base_config"]
    if sha256_file(base) != cfg["base_config_file_sha256"]:
        raise PipelineError(f"{cfg['base_config']} changed since the recipe was frozen")
    base_cfg = json.loads(base.read_text(encoding="utf-8"))
    if base_cfg["features"] != cfg["features"] or base_cfg["model"] != cfg["model"]:
        raise PipelineError("final_pipeline.json features/model differ from the frozen base config")
    if cfg["class_order"] != ev.class_order():
        raise PipelineError("class_order differs from the evaluation contract")
    if json.loads(ev.INPUT_MANIFEST.read_text(encoding="utf-8"))["manifest_hash"] != cfg["input_manifest_hash"]:
        raise PipelineError("input manifest hash differs from the frozen value")
    if json.loads(ev.SPLIT_MANIFEST.read_text(encoding="utf-8"))["split_hash"] != cfg["split_hash"]:
        raise PipelineError("split hash differs from the frozen value")
    return cfg


def features(ds: Dataset, split: str, cfg: dict, use_cache: bool = True) -> tuple[pd.DataFrame, dict]:
    """Per-row features indexed by original row_index, in original row order."""
    X, info = load_or_extract(ds, split, cfg["features"], cfg["input_manifest_hash"], use_cache=use_cache)
    if list(X.columns) != feature_names_for(cfg["features"]):
        raise PipelineError("feature columns differ from the documented order")
    if not np.array_equal(X.index.to_numpy(), ds.meta["row_index"].to_numpy()):
        raise PipelineError(f"{split}: feature rows are not in original row order")
    return X, info


def load(split: str, cfg: dict, data_dir=None, use_cache: bool = True) -> tuple[Dataset, pd.DataFrame, dict]:
    ds = load_dataset(split, data_dir)
    X, info = features(ds, split, cfg, use_cache)
    return ds, X, info


def fit(cfg: dict, X: pd.DataFrame, y: np.ndarray):
    est = ev.build_estimator(cfg["model"])
    est.fit(X, y)
    if sorted(est.classes_) != sorted(cfg["class_order"]):
        raise PipelineError(f"fitted classes {list(est.classes_)} differ from the contract")
    return est


def predict(cfg: dict, est, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (probabilities aligned to class_order, labels by argmax) after validating the probabilities."""
    order = cfg["class_order"]
    cols = list(est.classes_)
    P = est.predict_proba(X)[:, [cols.index(c) for c in order]]
    if P.shape != (len(X), len(order)):
        raise PipelineError(f"probability shape {P.shape}")
    if not np.isfinite(P).all() or (P < 0).any() or (P > 1).any():
        raise PipelineError("probabilities not finite or outside [0, 1]")
    if np.abs(P.sum(axis=1) - 1).max() > PROBA_TOL:
        raise PipelineError("probability rows do not sum to 1")
    labels = np.array(order)[np.argmax(P, axis=1)]
    return P, labels
