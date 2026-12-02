"""Paired candidate-vs-incumbent comparison, pre-registered promotion policy, and slice reports."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from .data import CLASS_ORDER

POLICY = {"min_delta": 0.003, "min_folds_improved": 4, "max_class_drop": 0.01, "max_cost_ratio": 5.0,
          "large_delta_cost_exempt": 0.01, "bootstrap": 2000, "seed": 0}
RPM_BINS = [0, 1200, 1800, 2400, 4000]
LOAD_BINS = [0, 40, 60, 80, 101]


def _f1(y, p):
    return f1_score(y, p, labels=list(CLASS_ORDER), average="macro", zero_division=0)


def paired(inc: pd.DataFrame, cand: pd.DataFrame) -> dict:
    if not (inc["row_index"].to_numpy() == cand["row_index"].to_numpy()).all():
        raise ValueError("OOF files are not aligned on row_index")
    y, pa, pb = inc["label"].to_numpy(), inc["pred"].to_numpy(), cand["pred"].to_numpy()
    ca, cb = pa == y, pb == y
    b_only, a_only = int((~ca & cb).sum()), int((ca & ~cb).sum())
    rng = np.random.default_rng(POLICY["seed"])
    diffs = np.empty(POLICY["bootstrap"])
    for i in range(POLICY["bootstrap"]):
        s = rng.integers(0, len(y), len(y))
        diffs[i] = _f1(y[s], pb[s]) - _f1(y[s], pa[s])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"cand_correct_inc_wrong": b_only, "inc_correct_cand_wrong": a_only,
            "mcnemar_exact_p": float(binomtest(b_only, b_only + a_only).pvalue) if a_only + b_only else 1.0,
            "bootstrap_delta_mean": float(diffs.mean()), "bootstrap_95ci": [float(lo), float(hi)]}


def decide(inc_m: dict, cand_m: dict, pair: dict) -> dict:
    delta = cand_m["oof_macro_f1"] - inc_m["oof_macro_f1"]
    fold_d = [b["macro_f1"] - a["macro_f1"] for a, b in zip(inc_m["folds"], cand_m["folds"])]
    class_d = {c: cand_m["oof_per_class"][c]["f1"] - inc_m["oof_per_class"][c]["f1"] for c in CLASS_ORDER}
    cost = lambda m: m["runtime"]["feature_seconds"] + m["runtime"]["fit_seconds_total"]  # noqa: E731
    ratio = cost(cand_m) / max(cost(inc_m), 1e-9)
    crit = {
        "delta_ge_min": delta >= POLICY["min_delta"],
        "ci_lower_gt_0": pair["bootstrap_95ci"][0] > 0,
        "folds_improved_ge_4": sum(d > 0 for d in fold_d) >= POLICY["min_folds_improved"],
        "no_class_drop_gt_0.01": min(class_d.values()) >= -POLICY["max_class_drop"],
        "cost_ok": ratio <= POLICY["max_cost_ratio"] or delta >= POLICY["large_delta_cost_exempt"],
    }
    if all(crit.values()):
        decision = "accept"
    elif delta > 0:
        decision = "retain_as_alternative"
    else:
        decision = "reject"
    return {"delta_oof_macro_f1": delta, "delta_oof_accuracy": cand_m["oof_accuracy"] - inc_m["oof_accuracy"],
            "fold_deltas": fold_d, "folds_improved": sum(d > 0 for d in fold_d), "class_f1_deltas": class_d,
            "cost_seconds": {"incumbent": cost(inc_m), "candidate": cost(cand_m), "ratio": ratio},
            "criteria": crit, "policy_decision": decision, "policy": POLICY}


def slice_report(inc: pd.DataFrame, cand: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    m = meta.set_index("row_index").loc[cand["row_index"]]
    keys = {
        "machine_type": m["machine_type"].to_numpy(),
        "sensor_mount": m["sensor_mount"].to_numpy(),
        "bearing_model": m["bearing_model"].to_numpy(),
        "rpm_bin": pd.cut(m["rpm"], RPM_BINS, right=False).astype(str).to_numpy(),
        "load_bin": pd.cut(m["load_pct"], LOAD_BINS, right=False).astype(str).to_numpy(),
    }
    y, pi, pc = cand["label"].to_numpy(), inc["pred"].to_numpy(), cand["pred"].to_numpy()
    rows = []
    for dim, vals in keys.items():
        for v in sorted(set(vals)):
            s = vals == v
            bf = s & (y == "bearing_fault")
            rows.append({
                "slice": dim, "value": v, "support": int(s.sum()), "bearing_fault_support": int(bf.sum()),
                "inc_macro_f1": _f1(y[s], pi[s]), "cand_macro_f1": _f1(y[s], pc[s]),
                "inc_accuracy": float((pi[s] == y[s]).mean()), "cand_accuracy": float((pc[s] == y[s]).mean()),
                "inc_bearing_fault_recall": float((pi[bf] == "bearing_fault").mean()) if bf.any() else np.nan,
                "cand_bearing_fault_recall": float((pc[bf] == "bearing_fault").mean()) if bf.any() else np.nan,
                "inc_looseness_f1": float(f1_score(y[s] == "looseness", pi[s] == "looseness", zero_division=0)),
                "cand_looseness_f1": float(f1_score(y[s] == "looseness", pc[s] == "looseness", zero_division=0)),
            })
    out = pd.DataFrame(rows)
    out["delta_macro_f1"] = out["cand_macro_f1"] - out["inc_macro_f1"]
    return out
