#!/usr/bin/env python
"""Compare saved Phase 2 runs on identical development folds (no refitting).

    .venv/Scripts/python.exe scripts/compare_baselines.py

Reads reports/phase02/<run>/ and writes reports/phase02/comparison.json. The paired uncertainty
(row bootstrap of the macro-F1 difference, exact McNemar on correctness) is descriptive: OOF rows
are not independent test draws, and none of this predicts private-leaderboard differences.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from factory_doctor.data import CLASS_ORDER  # noqa: E402

RUNS = ["majority_reference", "baseline_v1", "baseline_v2"]
BOOTSTRAP = 2000


def paired(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    assert (a["row_index"].to_numpy() == b["row_index"].to_numpy()).all()
    y, pa, pb = a["label"].to_numpy(), a["pred"].to_numpy(), b["pred"].to_numpy()
    ca, cb = pa == y, pb == y
    n_b_only, n_a_only = int((~ca & cb).sum()), int((ca & ~cb).sum())
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(BOOTSTRAP):
        i = rng.integers(0, len(y), len(y))
        diffs.append(f1_score(y[i], pb[i], labels=list(CLASS_ORDER), average="macro", zero_division=0) -
                     f1_score(y[i], pa[i], labels=list(CLASS_ORDER), average="macro", zero_division=0))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"b_correct_a_wrong": n_b_only, "a_correct_b_wrong": n_a_only,
            "mcnemar_exact_p": float(binomtest(n_b_only, n_b_only + n_a_only).pvalue) if n_a_only + n_b_only else 1.0,
            "bootstrap_macro_f1_diff_mean": float(np.mean(diffs)), "bootstrap_95ci": [float(lo), float(hi)],
            "bootstrap_resamples": BOOTSTRAP, "bootstrap_seed": 0}


def main() -> int:
    m = {r: json.loads((REPO_ROOT / "reports" / "phase02" / r / "metrics.json").read_text(encoding="utf-8")) for r in RUNS}
    oof = {r: pd.read_csv(REPO_ROOT / "reports" / "phase02" / r / "oof_predictions.csv", dtype={"id": str}) for r in RUNS}
    rows = []
    for r in RUNS:
        x = m[r]
        rows.append({"experiment": r, "oof_macro_f1": x["oof_macro_f1"], "oof_accuracy": x["oof_accuracy"],
                     "cv_macro_f1_mean_folds": x["cv_macro_f1_mean_folds"], "cv_macro_f1_std_folds": x["cv_macro_f1_std_folds"],
                     "fold_macro_f1": [f["macro_f1"] for f in x["folds"]],
                     "per_class_f1": {c: v["f1"] for c, v in x["oof_per_class"].items()},
                     "feature_seconds": x["runtime"]["feature_seconds"], "fit_seconds_total": x["runtime"]["fit_seconds_total"],
                     "predict_seconds_total": x["runtime"]["predict_seconds_total"],
                     "peak_working_set_mb": x["runtime"]["peak_working_set_mb"],
                     "n_iter_per_fold": [f.get("n_iter") for f in x["fold_runtime"]]})
    v1, v2 = m["baseline_v1"], m["baseline_v2"]
    fold_delta = [b["macro_f1"] - a["macro_f1"] for a, b in zip(v1["folds"], v2["folds"])]
    out = {
        "runs": rows,
        "v2_minus_v1": {"oof_macro_f1": v2["oof_macro_f1"] - v1["oof_macro_f1"],
                        "oof_accuracy": v2["oof_accuracy"] - v1["oof_accuracy"],
                        "fold_macro_f1_deltas": fold_delta, "folds_v2_better": sum(d > 0 for d in fold_delta),
                        "per_class_f1": {c: v2["oof_per_class"][c]["f1"] - v1["oof_per_class"][c]["f1"] for c in CLASS_ORDER},
                        "paired": paired(oof["baseline_v1"], oof["baseline_v2"])},
        "v1_minus_majority_oof_macro_f1": v1["oof_macro_f1"] - m["majority_reference"]["oof_macro_f1"],
    }
    best = max(["baseline_v1", "baseline_v2"], key=lambda r: m[r]["oof_macro_f1"])
    ci = out["v2_minus_v1"]["paired"]["bootstrap_95ci"]
    robust = (ci[0] > 0 or ci[1] < 0) and out["v2_minus_v1"]["folds_v2_better"] in (0, 5)
    out["decision"] = {"provisional_incumbent": best, "rule": "highest oof_macro_f1 (configs/evaluation.json)",
                       "difference_robust": bool(robust),
                       "note": "Bootstrap CI excludes 0 and all folds agree" if robust else
                               "Difference is within noise (bootstrap CI includes 0 and/or folds disagree)"}
    (REPO_ROOT / "reports" / "phase02" / "comparison.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("| Experiment | OOF macro-F1 | OOF Accuracy | Mean fold macro-F1 | Fold SD |")
    for r in rows:
        print(f"| {r['experiment']} | {r['oof_macro_f1']:.4f} | {r['oof_accuracy']:.4f} | "
              f"{r['cv_macro_f1_mean_folds']:.4f} | {r['cv_macro_f1_std_folds']:.4f} |")
    print(json.dumps({"v2_minus_v1": {k: v for k, v in out["v2_minus_v1"].items()}, "decision": out["decision"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
