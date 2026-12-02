#!/usr/bin/env python
"""Phase 5 training for the frozen pipeline (configs/final_pipeline.json).

    .venv/Scripts/python.exe scripts/train_final.py confirm   # fit on 16,000 development rows, score the holdout ONCE
    .venv/Scripts/python.exe scripts/train_final.py full      # refit on all 20,000 training rows, save the model

`confirm` writes reports/phase05/confirmation/ and refuses to run again once its metrics exist,
so the holdout cannot be re-scored by accident. `full` writes models/phase05/final_model.joblib
(git-ignored) and reports/phase05/final_artifact_manifest.json. No test data is read here.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402

from factory_doctor import evaluation as ev  # noqa: E402
from factory_doctor import final_pipeline as fp  # noqa: E402

REPORTS = REPO_ROOT / "reports" / "phase05"
MODEL_DIR = REPO_ROOT / "models" / "phase05"
MODEL_PATH = MODEL_DIR / "final_model.joblib"


def provenance(cfg: dict) -> dict:
    return {"config_path": "configs/final_pipeline.json", "config_file_sha256": fp.sha256_file(fp.CONFIG_PATH),
            "base_config_file_sha256": cfg["base_config_file_sha256"],
            "input_manifest_hash": cfg["input_manifest_hash"], "split_hash": cfg["split_hash"],
            "source_snapshot_sha256": ev.source_snapshot_hash(), "git": ev.git_state(),
            "seeds": cfg["seeds"], "python": sys.version.split()[0], "platform": platform.platform(),
            "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                         "scikit-learn": sklearn.__version__, "joblib": joblib.__version__}}


def fit_info(est, n_train: int, seconds: float) -> dict:
    return {"n_train": n_train, "fit_seconds": round(seconds, 3), "n_iter": int(est.n_iter_),
            "early_stopping_active": bool(est.do_early_stopping_)}


def confirm(cfg: dict, data_dir) -> int:
    out = REPORTS / "confirmation"
    if (out / "confirmation_metrics.json").exists():
        print(f"REFUSED: {out.relative_to(REPO_ROOT)}/confirmation_metrics.json exists; the holdout is scored once.")
        return 2
    started = datetime.now().astimezone()
    ds, X, info = fp.load("train", cfg, data_dir)
    assign = pd.read_csv(REPO_ROOT / json.loads(ev.SPLIT_MANIFEST.read_text(encoding="utf-8"))["assignments_path"],
                         dtype={"id": str, "fold": str}, keep_default_na=False)
    if not (assign["row_index"].to_numpy() == ds.meta["row_index"].to_numpy()).all() or \
            not (assign["id"].to_numpy() == ds.meta["id"].to_numpy()).all():
        raise fp.PipelineError("split assignments are not aligned with train_machines.csv")
    dev_rows = assign.loc[assign["partition"] == "development", "row_index"].to_numpy()
    hold = assign.loc[assign["partition"] == "confirmation_holdout"]
    hold_rows = hold["row_index"].to_numpy()
    if len(dev_rows) != 16000 or len(hold_rows) != 4000 or set(dev_rows) & set(hold_rows):
        raise fp.PipelineError("unexpected development/holdout partition")
    y = ds.meta.set_index("row_index")["label"]

    t0 = time.perf_counter()
    est = fp.fit(cfg, X.loc[dev_rows], y.loc[dev_rows].to_numpy())
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    P, pred = fp.predict(cfg, est, X.loc[hold_rows])
    pred_s = time.perf_counter() - t1
    y_hold = y.loc[hold_rows].to_numpy()
    m = ev.metrics(y_hold, pred)
    order = cfg["class_order"]

    out.mkdir(parents=True, exist_ok=True)
    preds = pd.DataFrame({"id": hold["id"].to_numpy(), "row_index": hold_rows, "label": y_hold, "pred": pred})
    for j, c in enumerate(order):
        preds[f"p_{c}"] = P[:, j]
    preds.to_csv(out / "confirmation_predictions.csv", index=False, float_format="%.8g", lineterminator="\n")
    rep = pd.DataFrame(m["per_class"]).T.reindex(order)
    rep.index.name = "class"
    rep.to_csv(out / "class_report.csv", float_format="%.6f", lineterminator="\n")
    pd.DataFrame(m["confusion_matrix"], index=[f"true_{c}" for c in order],
                 columns=[f"pred_{c}" for c in order]).to_csv(out / "confusion_matrix.csv", lineterminator="\n")
    dev_m = json.loads((REPO_ROOT / "reports/phase03/p3-002/metrics.json").read_text(encoding="utf-8"))
    result = {
        "evaluation": "one-time confirmation of the frozen pipeline: fit on 16,000 development rows, "
                      "scored on the 4,000 confirmation-holdout rows",
        "run_started": started.isoformat(timespec="seconds"), "status": "COMPLETE",
        "first_look": True, "holdout_rows": int(len(hold_rows)), "development_rows": int(len(dev_rows)),
        "confirmation_macro_f1": m["macro_f1"], "confirmation_accuracy": m["accuracy"],
        "class_order": order, "per_class": m["per_class"], "confusion_matrix": m["confusion_matrix"],
        "development_reference": {"source": "reports/phase03/p3-002/metrics.json (5-fold OOF, selection-biased)",
                                  "oof_macro_f1": dev_m["oof_macro_f1"], "oof_accuracy": dev_m["oof_accuracy"]},
        "argmax_agrees_with_estimator_predict": int((est.predict(X.loc[hold_rows]) == pred).sum()),
        "fit": fit_info(est, len(dev_rows), fit_s), "predict_seconds": round(pred_s, 3),
        "feature_cache": info, "peak_working_set_mb": ev.peak_memory_mb(), "provenance": provenance(cfg),
    }
    (out / "confirmation_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"CONFIRMATION (first look, 4,000 holdout rows): macro-F1 {m['macro_f1']:.4f} | accuracy {m['accuracy']:.4f} "
          f"| n_iter {est.n_iter_} | fit {fit_s:.1f}s")
    print("  class F1: " + ", ".join(f"{c} {m['per_class'][c]['f1']:.4f}" for c in order))
    return 0


def full(cfg: dict, data_dir) -> int:
    started = datetime.now().astimezone()
    ds, X, info = fp.load("train", cfg, data_dir)
    if len(X) != 20000:
        raise fp.PipelineError(f"expected 20,000 training rows, got {len(X)}")
    y = ds.meta["label"].to_numpy()
    t0 = time.perf_counter()
    est = fp.fit(cfg, X, y)
    fit_s = time.perf_counter() - t0
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"estimator": est, "class_order": cfg["class_order"], "feature_names": list(X.columns),
                 "config_file_sha256": fp.sha256_file(fp.CONFIG_PATH)}, MODEL_PATH)
    counts = pd.Series(y).value_counts().reindex(cfg["class_order"]).astype(int).to_dict()
    manifest = {
        "stage": "final full-data fit (no held-out score: training-set performance is not reported)",
        "run_started": started.isoformat(timespec="seconds"), "status": "COMPLETE",
        "model_path": MODEL_PATH.relative_to(REPO_ROOT).as_posix(), "model_sha256": fp.sha256_file(MODEL_PATH),
        "model_bytes": MODEL_PATH.stat().st_size, "storage": "local only (models/ is git-ignored)",
        "training_rows": int(len(X)), "training_label_counts": counts, "n_features": int(X.shape[1]),
        "fit": fit_info(est, len(X), fit_s), "feature_cache": info,
        "peak_working_set_mb": ev.peak_memory_mb(), "provenance": provenance(cfg),
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "final_artifact_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"FINAL FIT: {len(X)} rows | n_iter {est.n_iter_} (early stopping {est.do_early_stopping_}) | "
          f"fit {fit_s:.1f}s | {manifest['model_path']} sha256 {manifest['model_sha256'][:16]}...")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["confirm", "full"])
    ap.add_argument("--data-dir")
    args = ap.parse_args()
    cfg = fp.load_config()
    return confirm(cfg, args.data_dir) if args.stage == "confirm" else full(cfg, args.data_dir)


if __name__ == "__main__":
    sys.exit(main())
