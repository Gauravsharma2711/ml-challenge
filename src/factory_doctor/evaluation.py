"""Out-of-fold evaluation on the fixed Phase 1 development folds (evaluation contract)."""
from __future__ import annotations

import ctypes
import hashlib
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .data import CLASS_ORDER
from .splits import read_assignments, sha256_bytes

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_CONTRACT = REPO_ROOT / "configs" / "evaluation.json"
SPLIT_MANIFEST = REPO_ROOT / "reports" / "splits" / "manifest.json"
INPUT_MANIFEST = REPO_ROOT / "reports" / "input_manifest.json"
DEV, HOLD = "development", "confirmation_holdout"


class EvaluationError(ValueError):
    pass


def class_order() -> list[str]:
    order = json.loads(EVAL_CONTRACT.read_text(encoding="utf-8"))["class_order"]
    if tuple(order) != CLASS_ORDER:
        raise EvaluationError(f"class order mismatch: contract {order} vs code {list(CLASS_ORDER)}")
    return order


def load_development_folds(assignments_path: Path | None = None, train_meta: pd.DataFrame | None = None) -> pd.DataFrame:
    """Validated fold assignments for development rows only (holdout rows dropped here)."""
    manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    path = assignments_path or (REPO_ROOT / manifest["assignments_path"])
    raw = path.read_bytes()
    if sha256_bytes(raw) != manifest["assignments_sha256"]:
        raise EvaluationError(f"split assignments checksum {sha256_bytes(raw)[:16]}… does not match manifest "
                              f"{manifest['assignments_sha256'][:16]}…; refusing to evaluate on a changed split")
    input_hash = json.loads(INPUT_MANIFEST.read_text(encoding="utf-8"))["manifest_hash"]
    if manifest["data_manifest_hash"] != input_hash:
        raise EvaluationError("split manifest was built for a different input manifest")
    a = read_assignments(path)
    if list(a.columns) != ["id", "row_index", "partition", "fold"]:
        raise EvaluationError(f"invalid assignment columns {list(a.columns)}")
    if train_meta is not None:
        m = train_meta.set_index("row_index").loc[a["row_index"], "id"].to_numpy()
        if not (m == a["id"].to_numpy()).all():
            raise EvaluationError("assignment ids do not match train ids at the same row_index")
    dev = a[a["partition"] == DEV].copy()
    dev["fold"] = dev["fold"].astype(int)
    if sorted(dev["fold"].unique()) != [0, 1, 2, 3, 4] or dev["row_index"].duplicated().any():
        raise EvaluationError("development rows must each have exactly one fold in 0..4")
    return dev.reset_index(drop=True)


def build_estimator(model_cfg: dict):
    module, _, cls = model_cfg["class"].rpartition(".")
    return getattr(importlib.import_module(module), cls)(**model_cfg.get("params", {}))


def peak_memory_mb() -> float | None:
    """Peak working set of this process (Windows); None elsewhere."""
    if sys.platform != "win32":
        return None

    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    fn = k32.K32GetProcessMemoryInfo
    fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    fn.restype = ctypes.c_int
    ok = fn(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return round(c.PeakWorkingSetSize / 2**20, 1) if ok else None


def run_oof(features: pd.DataFrame, labels: pd.Series, dev: pd.DataFrame, model_cfg: dict) -> dict:
    """Fresh estimator per fold; fit on other dev folds; predict only that fold. Holdout never touched."""
    order = class_order()
    n = len(dev)
    proba = np.full((n, len(order)), np.nan)
    pred = np.empty(n, dtype=object)
    folds, params, timings = [], None, []
    dev_rows = dev["row_index"].to_numpy()
    for k in range(5):
        va_mask = dev["fold"].to_numpy() == k
        tr_rows, va_rows = dev_rows[~va_mask], dev_rows[va_mask]
        if set(tr_rows) & set(va_rows):
            raise EvaluationError(f"fold {k}: train/validation overlap")
        est = build_estimator(model_cfg)
        if params is None:
            params = {k2: (v if isinstance(v, (int, float, str, bool, type(None))) else repr(v))
                      for k2, v in est.get_params().items()}
        Xtr, ytr = features.loc[tr_rows], labels.loc[tr_rows].to_numpy()
        Xva = features.loc[va_rows]
        t0 = time.perf_counter()
        est.fit(Xtr, ytr)
        t1 = time.perf_counter()
        p = est.predict_proba(Xva)
        yhat = est.predict(Xva)
        t2 = time.perf_counter()
        cols = list(est.classes_)
        if sorted(cols) != sorted(order):
            raise EvaluationError(f"fold {k}: estimator classes {cols} != contract classes")
        proba[va_mask] = p[:, [cols.index(c) for c in order]]     # explicit reorder to contract order
        pred[va_mask] = yhat
        info = {"fold": k, "n_train": int(len(tr_rows)), "n_valid": int(len(va_rows)),
                "fit_seconds": round(t1 - t0, 3), "predict_seconds": round(t2 - t1, 3)}
        if hasattr(est, "n_iter_"):
            info["n_iter"] = int(est.n_iter_)
        if hasattr(est, "do_early_stopping_"):
            info["early_stopping_active"] = bool(est.do_early_stopping_)
        timings.append(info)
        folds.append(metrics(labels.loc[va_rows].to_numpy(), yhat) | {"fold": k})
    oof = pd.DataFrame({"id": dev["id"].to_numpy(), "row_index": dev_rows, "fold": dev["fold"].to_numpy(),
                        "label": labels.loc[dev_rows].to_numpy(), "pred": pred})
    for j, c in enumerate(order):
        oof[f"p_{c}"] = proba[:, j]
    return {"oof": oof, "folds": folds, "fold_runtime": timings, "resolved_params": params}


def metrics(y_true, y_pred) -> dict:
    order = class_order()
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=order, zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=order, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(order)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=order).tolist(),
    }


def check_oof(oof: pd.DataFrame, dev: pd.DataFrame, holdout_rows: set[int]) -> list[str]:
    """Return a list of failures (empty == all checks pass)."""
    order = class_order()
    errs = []
    P = oof[[f"p_{c}" for c in order]].to_numpy()
    if P.shape != (len(dev), len(order)):
        errs.append(f"probability shape {P.shape} != {(len(dev), len(order))}")
    if not np.isfinite(P).all():
        errs.append("non-finite probabilities")
    if not np.allclose(P.sum(1), 1.0, atol=1e-6):
        errs.append(f"probability rows do not sum to 1 (max dev {np.abs(P.sum(1) - 1).max():.2e})")
    if oof["row_index"].duplicated().any() or set(oof["row_index"]) != set(dev["row_index"]):
        errs.append("each development row must have exactly one OOF prediction")
    if set(oof["row_index"]) & holdout_rows:
        errs.append("confirmation-holdout rows present in OOF predictions")
    if not set(oof["pred"]).issubset(order):
        errs.append("predicted labels outside the contract classes")
    if not (oof.set_index("row_index").loc[dev["row_index"], "id"].to_numpy() == dev["id"].to_numpy()).all():
        errs.append("OOF id/row_index pairing differs from split assignments")
    return errs


def summarize(oof: pd.DataFrame, folds: list[dict]) -> dict:
    agg = metrics(oof["label"].to_numpy(), oof["pred"].to_numpy())
    f1s = np.array([f["macro_f1"] for f in folds])
    accs = np.array([f["accuracy"] for f in folds])
    return {
        "oof_macro_f1": agg["macro_f1"], "oof_accuracy": agg["accuracy"],
        "cv_macro_f1_mean_folds": float(f1s.mean()), "cv_macro_f1_std_folds": float(f1s.std(ddof=1)),
        "cv_accuracy_mean_folds": float(accs.mean()), "cv_accuracy_std_folds": float(accs.std(ddof=1)),
        "oof_per_class": agg["per_class"], "oof_confusion_matrix": agg["confusion_matrix"],
    }


def source_snapshot_hash(paths=("src", "scripts", "configs")) -> str:
    """SHA-256 over the contents of all .py/.json files under the given dirs (covers uncommitted code)."""
    h = hashlib.sha256()
    for d in paths:
        for p in sorted((REPO_ROOT / d).rglob("*")):
            if p.suffix in {".py", ".json"} and "__pycache__" not in p.parts:
                h.update(str(p.relative_to(REPO_ROOT).as_posix()).encode())
                h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def git_state() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain"))}
