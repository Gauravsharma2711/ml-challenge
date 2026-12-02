#!/usr/bin/env python
"""Evaluate one experiment config with 5-fold out-of-fold predictions on the fixed development folds.

    .venv/Scripts/python.exe scripts/evaluate_baseline.py --config configs/baseline_v1.json [--out-dir DIR] [--no-cache]

The confirmation holdout is never trained on, tuned on or scored. No test predictions are made.
Writes to reports/phase02/<config name>/ by default:
    metrics.json, oof_predictions.csv, class_report.csv, confusion_matrix.csv, config.json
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from factory_doctor import evaluation as ev  # noqa: E402
from factory_doctor.data import load_dataset  # noqa: E402
from factory_doctor.features import COMPOSITE_CODE_VERSION, FEATURE_CODE_VERSION, feature_names_for, load_or_extract  # noqa: E402
from factory_doctor.splits import config_hash  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--data-dir")
    ap.add_argument("--no-cache", action="store_true", help="Recompute features; do not read or write the cache")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out = Path(args.out_dir) if args.out_dir else REPO_ROOT / "reports" / "phase02" / cfg["name"]
    started = datetime.now().astimezone()
    order = ev.class_order()
    if cfg["class_order"] != order:
        raise ev.EvaluationError("config class_order differs from the evaluation contract")
    split_manifest = json.loads(ev.SPLIT_MANIFEST.read_text(encoding="utf-8"))
    if cfg["split_hash"] != split_manifest["split_hash"]:
        raise ev.EvaluationError("config split_hash differs from reports/splits/manifest.json")
    manifest_hash = json.loads(ev.INPUT_MANIFEST.read_text(encoding="utf-8"))["manifest_hash"]

    ds = load_dataset("train", args.data_dir)
    dev = ev.load_development_folds(train_meta=ds.meta)
    holdout_rows = set(ds.meta["row_index"]) - set(dev["row_index"])

    t0 = time.perf_counter()
    feats, cache_info = load_or_extract(ds, "train", cfg["features"], manifest_hash, use_cache=not args.no_cache)
    feat_seconds = time.perf_counter() - t0
    if list(feats.columns) != feature_names_for(cfg["features"]):
        raise ev.EvaluationError("feature columns differ from the documented order")
    labels = ds.meta.set_index("row_index")["label"]

    t1 = time.perf_counter()
    res = ev.run_oof(feats, labels, dev, cfg["model"])
    cv_seconds = time.perf_counter() - t1
    errors = ev.check_oof(res["oof"], dev, holdout_rows)
    if errors:
        print("FAIL OOF checks:", errors)
        return 1

    summary = ev.summarize(res["oof"], res["folds"])
    import sklearn, scipy  # noqa: E401
    metrics = {
        "experiment": cfg["name"], "run_started": started.isoformat(timespec="seconds"),
        "status": "COMPLETE", "confirmation_holdout": "NOT EVALUATED",
        **{k: summary[k] for k in ("oof_macro_f1", "oof_accuracy", "cv_macro_f1_mean_folds", "cv_macro_f1_std_folds",
                                   "cv_accuracy_mean_folds", "cv_accuracy_std_folds")},
        "class_order": order,
        "oof_per_class": summary["oof_per_class"], "oof_confusion_matrix": summary["oof_confusion_matrix"],
        "folds": res["folds"], "fold_runtime": res["fold_runtime"],
        "runtime": {"feature_seconds": round(feat_seconds, 3), "feature_cache_hit": cache_info["cache_hit"],
                    "cv_total_seconds": round(cv_seconds, 3),
                    "fit_seconds_total": round(sum(f["fit_seconds"] for f in res["fold_runtime"]), 3),
                    "predict_seconds_total": round(sum(f["predict_seconds"] for f in res["fold_runtime"]), 3),
                    "peak_working_set_mb": ev.peak_memory_mb()},
        "resolved_estimator_params": res["resolved_params"],
        "oof_checks": "PASS",
        "provenance": {
            "config_path": cfg_path.as_posix() if not cfg_path.is_absolute() else cfg_path.name,
            "config_sha256": config_hash(cfg), "input_manifest_hash": manifest_hash,
            "split_hash": split_manifest["split_hash"], "feature_code_version": FEATURE_CODE_VERSION,
            "composite_code_version": COMPOSITE_CODE_VERSION if cfg["features"].get("set") == "composite" else None,
            "n_features": int(feats.shape[1]),
            "feature_cache_key": cache_info["cache_key"], "source_snapshot_sha256": ev.source_snapshot_hash(),
            "git": ev.git_state(), "seed_split": 42, "seed_model": cfg["model"].get("params", {}).get("random_state"),
            "python": sys.version.split()[0], "platform": platform.platform(),
            "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                         "scikit-learn": sklearn.__version__},
        },
    }

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    res["oof"].to_csv(out / "oof_predictions.csv", index=False, float_format="%.8g", lineterminator="\n")
    rep = pd.DataFrame(summary["oof_per_class"]).T.reindex(order)
    rep.index.name = "class"
    rep.to_csv(out / "class_report.csv", float_format="%.6f", lineterminator="\n")
    cm = pd.DataFrame(summary["oof_confusion_matrix"], index=[f"true_{c}" for c in order],
                      columns=[f"pred_{c}" for c in order])
    cm.to_csv(out / "confusion_matrix.csv", lineterminator="\n")

    print(f"{cfg['name']}: OOF macro-F1 {summary['oof_macro_f1']:.4f} | OOF accuracy {summary['oof_accuracy']:.4f} | "
          f"mean fold macro-F1 {summary['cv_macro_f1_mean_folds']:.4f} +/- {summary['cv_macro_f1_std_folds']:.4f} | "
          f"features {feat_seconds:.1f}s (cache hit: {cache_info['cache_hit']}) | CV {cv_seconds:.1f}s | "
          f"peak WS {metrics['runtime']['peak_working_set_mb']} MB")
    print(f"Wrote {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
