#!/usr/bin/env python
"""Improvement cycle 1, E3: nested, cross-fitted suspected-label zero-weighting.

    .venv/Scripts/python.exe scripts/run_noise_weighting.py --config configs/experiments/i1-e3.json \
        --incumbent <run dir of the unchanged-training parent> --out-dir reports/improvement_r1/i1-e3

Per outer fold k (saved folds):
  1. inner 4-fold OOF probabilities on the 12,800 outer-training rows, using the parent model config
     (explicit early stopping, so 9,600-row inner fits stop early like every other fit);
  2. label_quality.flag_suspects on those inner probabilities and the outer-training labels only;
  3. refit the parent model on all outer-training rows with flagged rows at sample_weight 0;
  4. predict fold k and score it against its ORIGINAL supplied labels.
Fold-k labels are never used for flagging, weighting or fitting. Labels are never edited.
Writes the run_experiment artifacts plus flag_report.json (per-fold flags by class and sensor_mount).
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
from factory_doctor.comparison import decide, paired, slice_report  # noqa: E402
from factory_doctor.data import load_dataset, load_machines  # noqa: E402
from factory_doctor.features import feature_names_for, load_or_extract  # noqa: E402
from factory_doctor.label_quality import flag_suspects  # noqa: E402
from factory_doctor.splits import config_hash  # noqa: E402


def aligned_proba(est, X, order):
    cols = list(est.classes_)
    return est.predict_proba(X)[:, [cols.index(c) for c in order]]


def flags_for_outer_fold(k, feats, labels, dev, model_cfg, nq):
    """Inner cross-fitted flags for outer fold k. Only outer-training rows and labels are touched."""
    order = ev.class_order()
    tr = dev[dev["fold"] != k]
    tr_rows, tr_folds = tr["row_index"].to_numpy(), tr["fold"].to_numpy()
    P = np.full((len(tr_rows), len(order)), np.nan)
    inner = []
    for j in sorted(set(tr_folds)):
        fit_rows, pred_mask = tr_rows[tr_folds != j], tr_folds == j
        est = ev.build_estimator(model_cfg)
        est.fit(feats.loc[fit_rows], labels.loc[fit_rows].to_numpy())
        P[pred_mask] = aligned_proba(est, feats.loc[tr_rows[pred_mask]], order)
        inner.append({"inner_fold": int(j), "n_train": int(len(fit_rows)), "n_iter": int(est.n_iter_),
                      "early_stopping_active": bool(est.do_early_stopping_)})
    y_tr = labels.loc[tr_rows].to_numpy()
    mask = flag_suspects(P, y_tr, **nq)
    return tr_rows, mask, P, inner


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--incumbent", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    cfg = json.loads((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    order = ev.class_order()
    sm = json.loads(ev.SPLIT_MANIFEST.read_text(encoding="utf-8"))
    if cfg["class_order"] != order or cfg["split_hash"] != sm["split_hash"]:
        raise ev.EvaluationError("class order or split hash differs")
    manifest = json.loads(ev.INPUT_MANIFEST.read_text(encoding="utf-8"))["manifest_hash"]
    started = datetime.now().astimezone()
    ds = load_dataset("train")
    dev = ev.load_development_folds(train_meta=ds.meta)
    holdout_rows = set(ds.meta["row_index"]) - set(dev["row_index"])
    feats, cache_info = load_or_extract(ds, "train", cfg["features"], manifest)
    if list(feats.columns) != feature_names_for(cfg["features"]):
        raise ev.EvaluationError("feature columns differ")
    labels = ds.meta.set_index("row_index")["label"]
    mount = ds.meta.set_index("row_index")["sensor_mount"]
    nq = cfg["noise_handling"]["flag_params"]

    n = len(dev)
    proba = np.full((n, len(order)), np.nan)
    pred = np.empty(n, dtype=object)
    folds, timings, flag_rep = [], [], []
    dev_rows = dev["row_index"].to_numpy()
    for k in range(5):
        va_mask = dev["fold"].to_numpy() == k
        va_rows = dev_rows[va_mask]
        t0 = time.perf_counter()
        tr_rows, flagged, _, inner = flags_for_outer_fold(k, feats, labels, dev, cfg["model"], nq)
        if set(tr_rows[flagged]) & set(va_rows):
            raise ev.EvaluationError("a flagged row belongs to the outer validation fold")
        w = np.where(flagged, cfg["noise_handling"]["flagged_weight"], 1.0)
        est = ev.build_estimator(cfg["model"])
        est.fit(feats.loc[tr_rows], labels.loc[tr_rows].to_numpy(), sample_weight=w)
        t1 = time.perf_counter()
        P = aligned_proba(est, feats.loc[va_rows], order)
        t2 = time.perf_counter()
        proba[va_mask] = P
        pred[va_mask] = np.array(order)[P.argmax(axis=1)]
        y_tr = labels.loc[tr_rows].to_numpy()
        fl = pd.DataFrame({"label": y_tr[flagged], "mount": mount.loc[tr_rows[flagged]].to_numpy()})
        flag_rep.append({
            "outer_fold": k, "n_outer_train": int(len(tr_rows)), "n_flagged": int(flagged.sum()),
            "flagged_by_class": {c: int((fl["label"] == c).sum()) for c in order},
            "train_class_counts": {c: int((y_tr == c).sum()) for c in order},
            "flagged_motor_base_share": round(float((fl["mount"] == "motor_base").mean()), 4) if len(fl) else None,
            "train_motor_base_share": round(float((mount.loc[tr_rows] == "motor_base").mean()), 4),
            "flagged_row_index": tr_rows[flagged].tolist(), "inner_fits": inner})
        timings.append({"fold": k, "n_train": int(len(tr_rows)), "n_valid": int(len(va_rows)),
                        "fit_seconds": round(t1 - t0, 3), "predict_seconds": round(t2 - t1, 3),
                        "n_iter": int(est.n_iter_), "early_stopping_active": bool(est.do_early_stopping_),
                        "note": "fit_seconds includes the 4 inner fits"})
        folds.append(ev.metrics(labels.loc[va_rows].to_numpy(), pred[va_mask]) | {"fold": k})
        print(f"fold {k}: flagged {flagged.sum()} ({flag_rep[-1]['flagged_by_class']}) | macro-F1 {folds[-1]['macro_f1']:.4f} "
              f"| n_iter {est.n_iter_} | {t1 - t0:.0f}s", flush=True)

    oof = pd.DataFrame({"id": dev["id"].to_numpy(), "row_index": dev_rows, "fold": dev["fold"].to_numpy(),
                        "label": labels.loc[dev_rows].to_numpy(), "pred": pred})
    for j, c in enumerate(order):
        oof[f"p_{c}"] = proba[:, j]
    errs = ev.check_oof(oof, dev, holdout_rows)
    if errs:
        print("FAIL OOF checks:", errs)
        return 1
    summary = ev.summarize(oof, folds)
    import scipy, sklearn  # noqa: E401
    metrics = {
        "experiment": cfg["name"], "run_started": started.isoformat(timespec="seconds"), "status": "COMPLETE",
        "confirmation_holdout": "NOT EVALUATED",
        **{k: summary[k] for k in ("oof_macro_f1", "oof_accuracy", "cv_macro_f1_mean_folds", "cv_macro_f1_std_folds",
                                   "cv_accuracy_mean_folds", "cv_accuracy_std_folds")},
        "class_order": order, "oof_per_class": summary["oof_per_class"],
        "oof_confusion_matrix": summary["oof_confusion_matrix"], "folds": folds, "fold_runtime": timings,
        "runtime": {"feature_seconds": 0.0, "feature_cache_hit": cache_info["cache_hit"],
                    "fit_seconds_total": round(sum(t["fit_seconds"] for t in timings), 3),
                    "predict_seconds_total": round(sum(t["predict_seconds"] for t in timings), 3),
                    "peak_working_set_mb": ev.peak_memory_mb()},
        "evaluation_labels": "original supplied labels for every outer validation row (nothing removed)",
        "oof_checks": "PASS",
        "provenance": {"config_path": args.config.replace("\\", "/"), "config_sha256": config_hash(cfg),
                       "input_manifest_hash": manifest, "split_hash": sm["split_hash"],
                       "source_snapshot_sha256": ev.source_snapshot_hash(), "git": ev.git_state(),
                       "seed_model": 0, "python": sys.version.split()[0], "platform": platform.platform(),
                       "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                                    "scikit-learn": sklearn.__version__}},
    }
    out = REPO_ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (out / "flag_report.json").write_text(json.dumps(flag_rep, indent=2) + "\n", encoding="utf-8")
    oof.to_csv(out / "oof_predictions.csv", index=False, float_format="%.8g", lineterminator="\n")
    rep = pd.DataFrame(summary["oof_per_class"]).T.reindex(order)
    rep.index.name = "class"
    rep.to_csv(out / "class_report.csv", float_format="%.6f", lineterminator="\n")
    pd.DataFrame(summary["oof_confusion_matrix"], index=[f"true_{c}" for c in order],
                 columns=[f"pred_{c}" for c in order]).to_csv(out / "confusion_matrix.csv", lineterminator="\n")
    inc_dir = REPO_ROOT / args.incumbent
    inc_m = json.loads((inc_dir / "metrics.json").read_text(encoding="utf-8"))
    inc = pd.read_csv(inc_dir / "oof_predictions.csv", dtype={"id": str})
    cand = pd.read_csv(out / "oof_predictions.csv", dtype={"id": str})
    pair = paired(inc, cand)
    dec = decide(inc_m, metrics, pair)
    (out / "comparison.json").write_text(json.dumps(
        {"candidate": cfg["name"], "incumbent": args.incumbent.replace("\\", "/"), "hypothesis": cfg.get("hypothesis"),
         "change": cfg.get("change"), "candidate_oof_macro_f1": metrics["oof_macro_f1"],
         "incumbent_oof_macro_f1": inc_m["oof_macro_f1"], "paired": pair, **dec}, indent=2) + "\n", encoding="utf-8")
    slice_report(inc, cand, load_machines("train")).to_csv(out / "slice_report.csv", index=False, float_format="%.4f",
                                                           lineterminator="\n")
    print(f"{cfg['name']}: OOF macro-F1 {metrics['oof_macro_f1']:.4f} | accuracy {metrics['oof_accuracy']:.4f} | "
          f"delta {dec['delta_oof_macro_f1']:+.4f} (CI {pair['bootstrap_95ci'][0]:+.4f}..{pair['bootstrap_95ci'][1]:+.4f}) | "
          f"folds improved {dec['folds_improved']}/5 | policy: {dec['policy_decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
