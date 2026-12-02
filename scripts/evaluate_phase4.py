#!/usr/bin/env python
"""Phase 4: honest (nested cross-fitted) evaluation of blends, decision rules, calibration, stacking.

    .venv/Scripts/python.exe scripts/evaluate_phase4.py audit
    .venv/Scripts/python.exe scripts/evaluate_phase4.py inner --candidate p3-002      # one per shortlisted model
    .venv/Scripts/python.exe scripts/evaluate_phase4.py spotcheck
    .venv/Scripts/python.exe scripts/evaluate_phase4.py evaluate [--out-root DIR]

Design (phases/04_ensemble/PHASE4_PLAN.md):
  outer fold k = one saved development fold. Rules are fitted only on INNER OOF probabilities of the
  outer-training rows (models fitted on outer-train minus inner fold j, predicting fold j). Outer
  base probabilities for fold k are the Phase 3 OOF predictions (model fitted on exactly the
  outer-training rows); `spotcheck` refits them to confirm. The confirmation holdout is never loaded
  into any fit or score.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from factory_doctor import ensemble as en  # noqa: E402
from factory_doctor import evaluation as ev  # noqa: E402
from factory_doctor.comparison import paired, slice_report  # noqa: E402
from factory_doctor.data import CLASS_ORDER, load_dataset, load_machines  # noqa: E402
from factory_doctor.features import load_or_extract  # noqa: E402
from factory_doctor.splits import config_hash  # noqa: E402

SHORTLIST = ["p3-002", "p3-003", "p3-001"]          # order matters for blend weights
ALL_CANDIDATES = ["p3-001", "p3-002", "p3-003", "p3-004", "p3-005", "p3-006"]
REFERENCE = "p3-002"
INNER_CODE_VERSION = "p4-inner-1"
P_COLS = [f"p_{c}" for c in CLASS_ORDER]
CACHE = REPO_ROOT / "cache" / "phase04"
OUT = REPO_ROOT / "reports" / "phase04"


def manifests():
    return (json.loads(ev.INPUT_MANIFEST.read_text(encoding="utf-8"))["manifest_hash"],
            json.loads(ev.SPLIT_MANIFEST.read_text(encoding="utf-8"))["split_hash"])


def cand_cfg(name):
    return json.loads((REPO_ROOT / "configs" / "experiments" / f"{name}.json").read_text(encoding="utf-8"))


def load_oof(name) -> pd.DataFrame:
    return pd.read_csv(REPO_ROOT / "reports" / "phase03" / name / "oof_predictions.csv", dtype={"id": str})


# ----------------------------------------------------------------------------- audit
def audit() -> int:
    meta = load_machines("train")
    dev = ev.load_development_folds(train_meta=meta)
    holdout = set(meta["row_index"]) - set(dev["row_index"])
    im, sh = manifests()
    rows, oofs, ok = [], {}, True
    for n in ALL_CANDIDATES:
        m = json.loads((REPO_ROOT / "reports" / "phase03" / n / "metrics.json").read_text(encoding="utf-8"))
        o = load_oof(n)
        rec = ev.summarize(o, m["folds"])
        true = meta.set_index("row_index").loc[o["row_index"], "label"].to_numpy()
        P = o[P_COLS].to_numpy()
        r = {"candidate": n, "oof_checks": ev.check_oof(o, dev, holdout),
             "labels_match_train_csv": bool((o["label"].to_numpy() == true).all()),
             "metrics_recompute": abs(rec["oof_macro_f1"] - m["oof_macro_f1"]) < 1e-12,
             "recomputed_oof_macro_f1": rec["oof_macro_f1"], "recomputed_oof_accuracy": rec["oof_accuracy"],
             "input_manifest_match": m["provenance"]["input_manifest_hash"] == im,
             "split_hash_match": m["provenance"]["split_hash"] == sh,
             "config_hash_match": config_hash(cand_cfg(n)) == m["provenance"]["config_sha256"],
             "source_snapshot": m["provenance"]["source_snapshot_sha256"],
             "prob_bounds_ok": bool(((P >= 0) & (P <= 1)).all()),
             "max_abs_row_sum_error": float(np.abs(P.sum(axis=1) - 1).max()),
             "pred_equals_argmax": bool((o["pred"].to_numpy() == en.argmax_labels(P)).all()),
             "training_boundary": "each row predicted by a model fit on the other 4 development folds (Phase 2/3 harness)"}
        r["pass"] = (not r["oof_checks"] and r["labels_match_train_csv"] and r["metrics_recompute"] and
                     r["input_manifest_match"] and r["split_hash_match"] and r["config_hash_match"] and
                     r["prob_bounds_ok"] and r["max_abs_row_sum_error"] < 1e-6 and r["pred_equals_argmax"])
        ok &= r["pass"]
        rows.append(r)
        oofs[n] = o
    y = oofs[REFERENCE]["label"].to_numpy()
    div = []
    for a, b in itertools.combinations(ALL_CANDIDATES, 2):
        pa, pb = oofs[a]["pred"].to_numpy(), oofs[b]["pred"].to_numpy()
        wa, wb = pa != y, pb != y
        div.append({"a": a, "b": b, "disagreement": float(np.mean(pa != pb)),
                    "error_jaccard": float((wa & wb).sum() / max((wa | wb).sum(), 1)),
                    "oracle_accuracy": float(np.mean(~wa | ~wb)),
                    "prob_correlation": float(np.corrcoef(oofs[a][P_COLS].to_numpy().ravel(),
                                                          oofs[b][P_COLS].to_numpy().ravel())[0, 1])})
    correct_any = np.zeros(len(y), bool)
    for n in SHORTLIST:
        correct_any |= oofs[n]["pred"].to_numpy() == y
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "candidate_audit.json").write_text(json.dumps(
        {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"), "all_pass": bool(ok),
         "candidates": rows, "pairwise_diversity": div, "shortlist": SHORTLIST,
         "shortlist_oracle_accuracy": float(correct_any.mean()),
         "reference_accuracy": float(np.mean(oofs[REFERENCE]["pred"].to_numpy() == y))}, indent=2) + "\n",
        encoding="utf-8")
    print(f"audit: {'PASS' if ok else 'FAIL'} ({len(rows)} candidates); shortlist oracle accuracy {correct_any.mean():.4f}")
    return 0 if ok else 1


# ----------------------------------------------------------------------------- base-model fits
def features_for(cfg, ds):
    im, _ = manifests()
    feats, _ = load_or_extract(ds, "train", cfg["features"], im, use_cache=True)
    return feats


def fit_predict(cfg, feats, labels, train_rows, pred_rows) -> np.ndarray:
    est = ev.build_estimator(cfg["model"])
    est.fit(feats.loc[train_rows], labels.loc[train_rows].to_numpy())
    p = est.predict_proba(feats.loc[pred_rows])
    cols = list(est.classes_)
    if sorted(cols) != sorted(CLASS_ORDER):
        raise ValueError(f"estimator classes {cols} differ from contract")
    return p[:, [cols.index(c) for c in CLASS_ORDER]]


def inner_key(name):
    im, sh = manifests()
    payload = {"candidate": name, "config_sha256": config_hash(cand_cfg(name)), "input_manifest": im, "split": sh,
               "code": INNER_CODE_VERSION}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def inner_path(name):
    return CACHE / f"inner_{name}_{inner_key(name)[:20]}.npz"


def inner(name: str) -> int:
    cfg = cand_cfg(name)
    ds = load_dataset("train")
    dev = ev.load_development_folds(train_meta=ds.meta)
    feats = features_for(cfg, ds)
    labels = ds.meta.set_index("row_index")["label"]
    rows, folds = dev["row_index"].to_numpy(), dev["fold"].to_numpy()
    out = np.full((5, len(rows), len(CLASS_ORDER)), np.nan)   # out[k] = inner OOF for outer fold k (NaN on fold k)
    fit_log = []
    t0 = time.perf_counter()
    for k in range(5):
        for j in range(5):
            if j == k:
                continue
            tr = rows[(folds != k) & (folds != j)]
            va_mask = folds == j
            t = time.perf_counter()
            out[k, va_mask] = fit_predict(cfg, feats, labels, tr, rows[va_mask])
            fit_log.append({"outer": k, "inner": j, "n_train": int(len(tr)), "n_pred": int(va_mask.sum()),
                            "seconds": round(time.perf_counter() - t, 2)})
        assert np.isnan(out[k, folds == k]).all() and np.isfinite(out[k, folds != k]).all()
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(inner_path(name), P=out, row_index=rows, fold=folds, key=np.array(inner_key(name)))
    (OUT / "inner_fit_log").mkdir(parents=True, exist_ok=True)
    (OUT / "inner_fit_log" / f"{name}.json").write_text(json.dumps(
        {"candidate": name, "key": inner_key(name), "total_seconds": round(time.perf_counter() - t0, 1),
         "fits": fit_log}, indent=2) + "\n", encoding="utf-8")
    print(f"inner[{name}]: 20 fits in {time.perf_counter() - t0:.0f}s -> {inner_path(name).name}")
    return 0


def load_inner(name, dev) -> np.ndarray:
    p = inner_path(name)
    if not p.exists():
        raise FileNotFoundError(f"inner predictions for {name} missing; run: evaluate_phase4.py inner --candidate {name}")
    z = np.load(p, allow_pickle=False)
    if str(z["key"]) != inner_key(name) or not np.array_equal(z["row_index"], dev["row_index"].to_numpy()):
        raise ValueError(f"stale inner cache for {name}; delete {p.name} and regenerate")
    return z["P"]


def spotcheck() -> int:
    """Refit each shortlisted model on outer-train of fold 0 and compare with the reused Phase 3 OOF."""
    ds = load_dataset("train")
    dev = ev.load_development_folds(train_meta=ds.meta)
    labels = ds.meta.set_index("row_index")["label"]
    rows, folds = dev["row_index"].to_numpy(), dev["fold"].to_numpy()
    res, ok = [], True
    for n in SHORTLIST:
        cfg = cand_cfg(n)
        p = fit_predict(cfg, features_for(cfg, ds), labels, rows[folds != 0], rows[folds == 0])
        o = load_oof(n).set_index("row_index").loc[rows[folds == 0], P_COLS].to_numpy()
        d = float(np.abs(p - o).max())
        same = bool((en.argmax_labels(p) == en.argmax_labels(o)).all())
        res.append({"candidate": n, "outer_fold": 0, "max_abs_prob_diff_vs_saved": d, "identical_labels": same})
        ok &= same and d < 1e-7          # saved CSV keeps 8 significant digits
        print(f"spotcheck[{n}] fold 0: max |p - saved| = {d:.2e}, identical labels: {same}")
    (OUT / "outer_reuse_spotcheck.json").write_text(json.dumps({"pass": bool(ok), "results": res}, indent=2) + "\n",
                                                    encoding="utf-8")
    return 0 if ok else 1


# ----------------------------------------------------------------------------- configurations
def evaluate(out_root: Path) -> int:
    meta = load_machines("train")
    dev = ev.load_development_folds(train_meta=meta)
    holdout = set(meta["row_index"]) - set(dev["row_index"])
    rows, folds = dev["row_index"].to_numpy(), dev["fold"].to_numpy()
    y = meta.set_index("row_index").loc[rows, "label"].to_numpy()
    outer = {n: load_oof(n).set_index("row_index").loc[rows, P_COLS].to_numpy() for n in SHORTLIST}
    inner_P = {n: load_inner(n, dev) for n in SHORTLIST}
    phase3 = {n: json.loads((REPO_ROOT / "reports" / "phase03" / n / "metrics.json").read_text(encoding="utf-8"))
              for n in SHORTLIST}
    base_cost = {n: {"fit_seconds_5fold": phase3[n]["runtime"]["fit_seconds_total"],
                     "predict_seconds_5fold": phase3[n]["runtime"]["predict_seconds_total"]} for n in SHORTLIST}

    def run(cid, description, models, rule):
        """rule(k, inner_list, y_in, outer_list) -> (P_outer or None, labels_outer, params)."""
        t0 = time.perf_counter()
        P_all = np.full((len(rows), len(CLASS_ORDER)), np.nan)
        pred = np.empty(len(rows), dtype=object)
        fold_params = []
        for k in range(5):
            m_in = folds != k
            inner_list = [inner_P[n][k][m_in] for n in models]
            outer_list = [outer[n][folds == k] for n in models]
            P_k, lab_k, params = rule(k, inner_list, y[m_in], outer_list)
            if P_k is not None:
                P_all[folds == k] = P_k
            pred[folds == k] = lab_k
            fold_params.append({"outer_fold": k, **params})
        return finish(cid, description, models, P_all, pred, fold_params, time.perf_counter() - t0)

    results = {}

    def finish(cid, description, models, P_all, pred, fold_params, rule_seconds):
        d = out_root / cid
        d.mkdir(parents=True, exist_ok=True)
        oof = pd.DataFrame({"id": dev["id"].to_numpy(), "row_index": rows, "fold": folds, "label": y, "pred": pred})
        for j, c in enumerate(CLASS_ORDER):
            oof[f"p_{c}"] = P_all[:, j]
        if not set(oof["pred"]).issubset(CLASS_ORDER) or oof["pred"].isna().any():
            raise ValueError(f"{cid}: invalid predicted labels")
        if set(oof["row_index"]) & holdout or len(oof) != 16000:
            raise ValueError(f"{cid}: coverage/holdout violation")
        folds_m = [ev.metrics(y[folds == k], pred[folds == k]) | {"fold": k} for k in range(5)]
        s = ev.summarize(oof, folds_m)
        has_p = np.isfinite(P_all).all()
        prob = ({"outer_log_loss": en.log_loss(P_all, y), "outer_brier": en.brier(P_all, y),
                 "fold_log_loss": [en.log_loss(P_all[folds == k], y[folds == k]) for k in range(5)]} if has_p else {})
        cost = {"base_models": len(models),
                "fit_seconds_5fold_sum": round(sum(base_cost[n]["fit_seconds_5fold"] for n in models), 1),
                "predict_seconds_5fold_sum": round(sum(base_cost[n]["predict_seconds_5fold"] for n in models), 3),
                "rule_fit_and_apply_seconds": round(rule_seconds, 2)}
        m = {"configuration": cid, "description": description, "models": models, "evaluation": "nested cross-fitting; "
             "outer predictions held out from every fitted parameter", "confirmation_holdout": "NOT EVALUATED",
             **{k: s[k] for k in ("oof_macro_f1", "oof_accuracy", "cv_macro_f1_mean_folds", "cv_macro_f1_std_folds",
                                  "cv_accuracy_mean_folds", "cv_accuracy_std_folds")},
             **prob, "class_order": list(CLASS_ORDER), "oof_per_class": s["oof_per_class"],
             "oof_confusion_matrix": s["oof_confusion_matrix"], "folds": folds_m,
             "fitted_rule_per_outer_fold": fold_params,
             "note_fit_scores": "fit_* values inside fitted_rule_per_outer_fold are scores on the inner-OOF rows used "
                                "for fitting (outer-training only); they are NOT held-out results",
             "cost": cost}
        oof.to_csv(d / "outer_oof_predictions.csv", index=False, float_format="%.8g", lineterminator="\n")
        rep = pd.DataFrame(s["oof_per_class"]).T.reindex(list(CLASS_ORDER))
        rep.index.name = "class"
        rep.to_csv(d / "class_report.csv", float_format="%.6f", lineterminator="\n")
        pd.DataFrame(s["oof_confusion_matrix"], index=[f"true_{c}" for c in CLASS_ORDER],
                     columns=[f"pred_{c}" for c in CLASS_ORDER]).to_csv(d / "confusion_matrix.csv", lineterminator="\n")
        results[cid] = (m, oof)
        (d / "metrics.json").write_text(json.dumps(m, indent=2, default=float) + "\n", encoding="utf-8")
        print(f"{cid}: outer macro-F1 {s['oof_macro_f1']:.4f} acc {s['oof_accuracy']:.4f} "
              f"folds {[round(f['macro_f1'], 4) for f in folds_m]}"
              + (f" logloss {prob['outer_log_loss']:.4f} brier {prob['outer_brier']:.4f}" if prob else ""))

    # c0: reference (no learned parameters)
    run("c0_single_p3-002", "p3-002 alone, argmax", ["p3-002"],
        lambda k, inn, yi, out: (out[0], en.argmax_labels(out[0]), {}))
    # c1: equal-weight blend (no learned parameters)
    w_eq = [1 / 3] * 3
    run("c1_equal_blend", "equal-weight mean of p3-002, p3-003, p3-001", SHORTLIST,
        lambda k, inn, yi, out: (en.blend(out, w_eq), en.argmax_labels(en.blend(out, w_eq)), {"weights": w_eq}))

    # c2: learned blend weights
    def c2(k, inn, yi, out):
        fit = en.fit_blend_weights(inn, yi, step=0.25)
        P = en.blend(out, fit["weights"])
        return P, en.argmax_labels(P), fit
    run("c2_learned_blend", "grid-searched blend weights (simplex step 0.25) fitted on inner OOF", SHORTLIST, c2)

    # c3: decision weights on the single model
    def c3(k, inn, yi, out):
        fit = en.fit_class_weights(inn[0], yi)
        w = np.array([fit["class_weights"][c] for c in CLASS_ORDER])
        return out[0], en.argmax_labels(out[0], w), fit
    run("c3_single_decision_weights", "p3-002 with argmax(w*p), weights fitted on inner OOF", ["p3-002"], c3)

    # c4: learned blend + decision weights
    def c4(k, inn, yi, out):
        bw = en.fit_blend_weights(inn, yi, step=0.25)
        fit = en.fit_class_weights(en.blend(inn, bw["weights"]), yi)
        w = np.array([fit["class_weights"][c] for c in CLASS_ORDER])
        P = en.blend(out, bw["weights"])
        return P, en.argmax_labels(P, w), {"blend": bw, "decision": fit}
    run("c4_blend_plus_decision", "c2 blend followed by decision weights, both fitted on inner OOF", SHORTLIST, c4)

    # c5: temperature scaling of the single model (argmax-preserving)
    def c5(k, inn, yi, out):
        fit = en.fit_temperature(inn[0], yi)
        P = en.apply_temperature(out[0], fit["temperature"])
        return P, en.argmax_labels(P), fit
    run("c5_single_temperature", "p3-002 with temperature scaling fitted on inner OOF log loss", ["p3-002"], c5)

    # c6: conditional stacking
    oracle = json.loads((OUT / "candidate_audit.json").read_text(encoding="utf-8"))["shortlist_oracle_accuracy"]
    best_simple = max(results[c][0]["oof_accuracy"] for c in
                      ["c1_equal_blend", "c2_learned_blend", "c3_single_decision_weights", "c4_blend_plus_decision"])
    gap = oracle - best_simple
    stack_run = gap >= 0.01
    print(f"c6 condition: oracle {oracle:.4f} - best simple accuracy {best_simple:.4f} = {gap:.4f} "
          f"-> {'RUN' if stack_run else 'SKIPPED (< 0.010)'}")
    if stack_run:
        def c6(k, inn, yi, out):
            m = en.fit_stacker(inn, yi)
            P = en.stacker_proba(m, out)
            return P, en.argmax_labels(P), {"C": 1.0}
        run("c6_stacking", "multinomial logistic regression on inner-OOF log-probabilities", SHORTLIST, c6)

    # comparisons vs c0 and policy
    ref_m, ref_oof = results["c0_single_p3-002"]
    table = []
    for cid, (m, oof) in results.items():
        row = {"configuration": cid, "outer_oof_macro_f1": m["oof_macro_f1"], "outer_oof_accuracy": m["oof_accuracy"],
               "fold_macro_f1": [f["macro_f1"] for f in m["folds"]], "cv_macro_f1_std_folds": m["cv_macro_f1_std_folds"],
               "outer_log_loss": m.get("outer_log_loss"), "outer_brier": m.get("outer_brier"),
               "base_models": m["cost"]["base_models"], "fit_seconds_5fold_sum": m["cost"]["fit_seconds_5fold_sum"],
               "predict_seconds_5fold_sum": m["cost"]["predict_seconds_5fold_sum"]}
        if cid != "c0_single_p3-002":
            pr = paired(ref_oof, oof)
            fd = [b["macro_f1"] - a["macro_f1"] for a, b in zip(ref_m["folds"], m["folds"])]
            cd = {c: m["oof_per_class"][c]["f1"] - ref_m["oof_per_class"][c]["f1"] for c in CLASS_ORDER}
            delta = m["oof_macro_f1"] - ref_m["oof_macro_f1"]
            cost_ratio = row["predict_seconds_5fold_sum"] / max(ref_m["cost"]["predict_seconds_5fold_sum"], 1e-9)
            crit = {"delta_ge_0.003": delta >= 0.003, "ci_lower_gt_0": pr["bootstrap_95ci"][0] > 0,
                    "folds_improved_ge_4": sum(x > 0 for x in fd) >= 4, "no_class_drop_gt_0.01": min(cd.values()) >= -0.01,
                    "inference_cost_ok": cost_ratio <= 3 or delta >= 0.01}
            decision = "replace_reference" if all(crit.values()) else ("not_justified" if delta > 0 else "reject")
            row.update({"delta_macro_f1": delta, "delta_accuracy": m["oof_accuracy"] - ref_m["oof_accuracy"],
                        "bootstrap_95ci": pr["bootstrap_95ci"], "mcnemar_p": pr["mcnemar_exact_p"],
                        "folds_improved": sum(x > 0 for x in fd), "fold_deltas": fd, "class_f1_deltas": cd,
                        "inference_cost_ratio": cost_ratio, "criteria": crit, "decision": decision})
            (out_root / cid / "comparison.json").write_text(json.dumps(row, indent=2, default=float) + "\n", encoding="utf-8")
            slice_report(ref_oof, oof, meta).to_csv(out_root / cid / "slice_report.csv", index=False,
                                                    float_format="%.4f", lineterminator="\n")
            print(f"  {cid} vs c0: delta {delta:+.4f} CI [{pr['bootstrap_95ci'][0]:+.4f}, {pr['bootstrap_95ci'][1]:+.4f}] "
                  f"acc {row['delta_accuracy']:+.4f} folds {row['folds_improved']}/5 -> {decision}")
        else:
            row["decision"] = "reference"
        table.append(row)
    pd.DataFrame(table).to_csv(out_root / "ablation_report.csv", index=False, float_format="%.6f", lineterminator="\n")
    (out_root / "selection.json").write_text(json.dumps(
        {"evaluated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
         "stacking_condition": {"oracle_accuracy": oracle, "best_simple_accuracy": best_simple, "gap": gap,
                                "threshold": 0.01, "run": stack_run},
         "replacements": [r["configuration"] for r in table if r["decision"] == "replace_reference"],
         "table": table}, indent=2, default=float) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["audit", "inner", "spotcheck", "evaluate"])
    ap.add_argument("--candidate", choices=SHORTLIST)
    ap.add_argument("--out-root", default=str(OUT))
    a = ap.parse_args()
    if a.stage == "audit":
        return audit()
    if a.stage == "inner":
        if not a.candidate:
            ap.error("--candidate is required for inner")
        return inner(a.candidate)
    if a.stage == "spotcheck":
        return spotcheck()
    return evaluate(Path(a.out_root))


if __name__ == "__main__":
    sys.exit(main())
