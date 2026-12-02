#!/usr/bin/env python
"""Predict the test set with the saved final model and write a validated submission.

    .venv/Scripts/python.exe scripts/predict.py [--model models/phase05/final_model.joblib]
        [--out submissions/factory_doctor_final-p3-002.csv] [--proba-out reports/phase05/test_probabilities.csv]
        [--no-cache] [--data-dir DIR]

Reads only test_machines.csv and test_vibration.npy (no labels exist or are used). Rows stay in
original test order; ids are copied from test_machines.csv. The written CSV is reopened and validated.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from factory_doctor import final_pipeline as fp  # noqa: E402
from factory_doctor.submission import validate_submission  # noqa: E402

DEFAULT_MODEL = "models/phase05/final_model.joblib"
DEFAULT_OUT = "submissions/factory_doctor_final-p3-002.csv"


def resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--proba-out", default="reports/phase05/test_probabilities.csv")
    ap.add_argument("--no-cache", action="store_true", help="recompute test features")
    ap.add_argument("--data-dir")
    args = ap.parse_args()

    cfg = fp.load_config()
    bundle = joblib.load(resolve(args.model))
    if bundle["config_file_sha256"] != fp.sha256_file(fp.CONFIG_PATH) or bundle["class_order"] != cfg["class_order"]:
        raise fp.PipelineError("saved model was trained under a different final_pipeline.json or class order")
    ds, X, _ = fp.load("test", cfg, args.data_dir, use_cache=not args.no_cache)
    if "label" in ds.meta.columns:
        raise fp.PipelineError("test metadata unexpectedly contains labels")
    if list(X.columns) != bundle["feature_names"]:
        raise fp.PipelineError("test feature columns differ from training")
    P, labels = fp.predict(cfg, bundle["estimator"], X)

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ds.meta["id"].to_numpy(), "label": labels}).to_csv(out, index=False, lineterminator="\n")
    errors = validate_submission(out, ds.meta["id"], require_order=True)
    if errors:
        print(f"INVALID {out.name}: {errors}")
        return 1
    proba = pd.DataFrame({"id": ds.meta["id"].to_numpy(), "row_index": ds.meta["row_index"].to_numpy(), "pred": labels})
    for j, c in enumerate(cfg["class_order"]):
        proba[f"p_{c}"] = P[:, j]
    pout = resolve(args.proba_out)
    pout.parent.mkdir(parents=True, exist_ok=True)
    proba.to_csv(pout, index=False, float_format="%.8g", lineterminator="\n")
    counts = pd.Series(labels).value_counts().reindex(cfg["class_order"]).fillna(0).astype(int)
    print(f"VALID {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out}: {len(labels)} rows | "
          f"sha256 {fp.sha256_file(out)} | max |row sum - 1| {np.abs(P.sum(1) - 1).max():.2e}")
    print("  predicted counts: " + ", ".join(f"{c} {n}" for c, n in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
