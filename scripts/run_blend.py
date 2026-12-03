#!/usr/bin/env python
"""Improvement cycle 1, E2b: fixed equal-weight probability blend of two saved OOF runs.

    .venv/Scripts/python.exe scripts/run_blend.py --name i1-e2b --a reports/improvement_r1/i1-c0 \
        --b reports/improvement_r1/i1-e2a --out-dir reports/improvement_r1/i1-e2b --a-feature-seconds 11.251

The weights (0.5/0.5) are fixed in advance, so no parameter is fitted on any label and each row's blended
prediction stays out-of-fold. Both inputs must carry genuine probabilities (rows sum to 1) aligned on
id, row_index, fold and label. Compared with run A (the incumbent) under the Phase 4 policy:
delta >= +0.003, bootstrap CI lower > 0, >= 4/5 folds, no class F1 drop > 0.01, inference cost <= 3x
unless delta >= 0.01.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from factory_doctor import evaluation as ev  # noqa: E402
from factory_doctor.comparison import paired, slice_report  # noqa: E402
from factory_doctor.data import load_machines  # noqa: E402

PHASE4_POLICY = {"min_delta": 0.003, "min_folds_improved": 4, "max_class_drop": 0.01, "max_inference_ratio": 3.0,
                 "large_delta_cost_exempt": 0.01}


def inference_seconds_per_row(m: dict, feature_seconds: float) -> float:
    """Per-row inference: uncached feature extraction for 20,000 rows / 20,000 + per-row predict time."""
    return feature_seconds / 20000 + m["runtime"]["predict_seconds_total"] / 16000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--a", required=True, help="incumbent run dir")
    ap.add_argument("--b", required=True, help="second run dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--a-feature-seconds", type=float, required=True,
                    help="UNCACHED feature-extraction seconds of run A for 20,000 rows (cached runs report ~0 s)")
    args = ap.parse_args()
    order = ev.class_order()
    pc = [f"p_{c}" for c in order]
    A = pd.read_csv(REPO_ROOT / args.a / "oof_predictions.csv", dtype={"id": str})
    B = pd.read_csv(REPO_ROOT / args.b / "oof_predictions.csv", dtype={"id": str})
    for c in ("id", "row_index", "fold", "label"):
        if not (A[c].astype(str).to_numpy() == B[c].astype(str).to_numpy()).all():
            raise ev.EvaluationError(f"OOF files not aligned on {c}")
    for name, D in (("a", A), ("b", B)):
        P = D[pc].to_numpy()
        if not np.isfinite(P).all() or np.abs(P.sum(1) - 1).max() > 1e-6 or (P < 0).any():
            raise ev.EvaluationError(f"run {name}: not a valid probability matrix")
    P = 0.5 * A[pc].to_numpy() + 0.5 * B[pc].to_numpy()
    P /= P.sum(1, keepdims=True)
    out_df = A[["id", "row_index", "fold", "label"]].copy()
    out_df["pred"] = np.array(order)[P.argmax(1)]
    for j, c in enumerate(pc):
        out_df[c] = P[:, j]
    folds = [ev.metrics(g["label"].to_numpy(), g["pred"].to_numpy()) | {"fold": int(k)} for k, g in out_df.groupby("fold")]
    s = ev.summarize(out_df, folds)
    ma = json.loads((REPO_ROOT / args.a / "metrics.json").read_text(encoding="utf-8"))
    mb = json.loads((REPO_ROOT / args.b / "metrics.json").read_text(encoding="utf-8"))
    pair = paired(A, out_df)
    delta = s["oof_macro_f1"] - ma["oof_macro_f1"]
    fold_d = [f["macro_f1"] - g["macro_f1"] for f, g in zip(folds, ma["folds"])]
    class_d = {c: s["oof_per_class"][c]["f1"] - ma["oof_per_class"][c]["f1"] for c in order}
    base = inference_seconds_per_row(ma, args.a_feature_seconds)
    ratio = (base + mb["runtime"]["predict_seconds_total"] / 16000) / base
    crit = {"delta_ge_0.003": delta >= PHASE4_POLICY["min_delta"], "ci_lower_gt_0": pair["bootstrap_95ci"][0] > 0,
            "folds_improved_ge_4": sum(d > 0 for d in fold_d) >= 4,
            "no_class_drop_gt_0.01": min(class_d.values()) >= -PHASE4_POLICY["max_class_drop"],
            "inference_cost_ok": ratio <= PHASE4_POLICY["max_inference_ratio"] or delta >= PHASE4_POLICY["large_delta_cost_exempt"]}
    ya = A["label"].to_numpy()
    ca, cb = A["pred"].to_numpy() == ya, B["pred"].to_numpy() == ya
    diversity = {"disagreement": float((A["pred"] != B["pred"]).mean()),
                 "error_overlap": float((~ca & ~cb).sum() / max((~ca | ~cb).sum(), 1)),
                 "oracle_accuracy": float((ca | cb).mean()),
                 "probability_correlation": float(np.corrcoef(A[pc].to_numpy().ravel(), B[pc].to_numpy().ravel())[0, 1])}
    out = REPO_ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    metrics = {"experiment": args.name, "run_started": datetime.now().astimezone().isoformat(timespec="seconds"),
               "status": "COMPLETE", "confirmation_holdout": "NOT EVALUATED",
               "combination": {"method": "equal-weight probability mean, then argmax", "weights": [0.5, 0.5],
                               "inputs": [args.a.replace("\\", "/"), args.b.replace("\\", "/")], "fitted_parameters": "none"},
               **{k: s[k] for k in ("oof_macro_f1", "oof_accuracy", "cv_macro_f1_mean_folds", "cv_macro_f1_std_folds",
                                    "cv_accuracy_mean_folds", "cv_accuracy_std_folds")},
               "class_order": order, "oof_per_class": s["oof_per_class"], "oof_confusion_matrix": s["oof_confusion_matrix"],
               "folds": folds, "diversity_vs_a": diversity,
               "oof_log_loss": float(-np.mean(np.log(np.clip(P[np.arange(len(P)), [order.index(v) for v in ya]], 1e-12, 1))))}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    out_df.to_csv(out / "oof_predictions.csv", index=False, float_format="%.8g", lineterminator="\n")
    rep = pd.DataFrame(s["oof_per_class"]).T.reindex(order)
    rep.index.name = "class"
    rep.to_csv(out / "class_report.csv", float_format="%.6f", lineterminator="\n")
    pd.DataFrame(s["oof_confusion_matrix"], index=[f"true_{c}" for c in order],
                 columns=[f"pred_{c}" for c in order]).to_csv(out / "confusion_matrix.csv", lineterminator="\n")
    decision = "accept" if all(crit.values()) else ("retain_as_alternative" if delta > 0 else "reject")
    (out / "comparison.json").write_text(json.dumps(
        {"candidate": args.name, "incumbent": args.a.replace("\\", "/"), "delta_oof_macro_f1": delta,
         "delta_oof_accuracy": s["oof_accuracy"] - ma["oof_accuracy"], "paired": pair, "fold_deltas": fold_d,
         "folds_improved": sum(d > 0 for d in fold_d), "class_f1_deltas": class_d, "inference_cost_ratio": ratio,
         "criteria": crit, "policy": PHASE4_POLICY, "policy_decision": decision}, indent=2) + "\n", encoding="utf-8")
    slice_report(A, out_df, load_machines("train")).to_csv(out / "slice_report.csv", index=False, float_format="%.4f",
                                                           lineterminator="\n")
    print(f"{args.name}: OOF macro-F1 {s['oof_macro_f1']:.4f} | accuracy {s['oof_accuracy']:.4f} | delta {delta:+.4f} "
          f"(CI {pair['bootstrap_95ci'][0]:+.4f}..{pair['bootstrap_95ci'][1]:+.4f}) | folds {sum(d > 0 for d in fold_d)}/5 | "
          f"inference x{ratio:.1f} | disagreement {diversity['disagreement']:.4f} oracle {diversity['oracle_accuracy']:.4f} "
          f"| policy: {decision}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
