#!/usr/bin/env python
"""Dense-spectrum experiment: incumbent features + dense order/envelope spectra, incumbent model unchanged.

    .venv/Scripts/python.exe scripts/run_dense_spectrum.py --config configs/experiments/ds-001.json \
        --incumbent reports/improvement_r1/i1-c0 --out-dir reports/dense_spectrum/ds-001 [--screen-fold 0]

--screen-fold K fits fold K only and writes screening_fold<K>.json, labelled SCREENING ONLY (cost measurement;
never a promotion input). Without it: fresh estimator per saved development fold (evaluation.run_oof), exactly one
OOF prediction per development row scored against the original labels, the run_experiment artifacts, and
comparison.json / comparison.md under the decision rule fixed in the config before the run. The confirmation
holdout and the test set are never read. Production code, configs and artifacts are not touched.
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

from factory_doctor import dense_spectrum as dsp  # noqa: E402
from factory_doctor import evaluation as ev  # noqa: E402
from factory_doctor.comparison import decide, paired, slice_report  # noqa: E402
from factory_doctor.data import load_dataset, load_machines  # noqa: E402
from factory_doctor.features import feature_names_for, load_or_extract  # noqa: E402
from factory_doctor.splits import config_hash  # noqa: E402

N_BOOT, SEED = 2000, 0
PAIRS = [("imbalance", "healthy"), ("healthy", "imbalance"), ("bearing_fault", "healthy"), ("healthy", "bearing_fault")]


def macro_f1_counts(y: np.ndarray, p: np.ndarray, k: int) -> float:
    """Macro-F1 from integer-coded labels (classes 0..k-1); a class with no TP scores 0."""
    tp = np.bincount(y[y == p], minlength=k)
    fp = np.bincount(p, minlength=k) - tp
    fn = np.bincount(y, minlength=k) - tp
    den = 2 * tp + fp + fn
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


def joint_bootstrap(y, pi, pc, order) -> dict:
    """Paired bootstrap over development rows: same resample for incumbent and candidate, both metrics."""
    code = {c: i for i, c in enumerate(order)}
    y, pi, pc = (np.array([code[v] for v in a]) for a in (y, pi, pc))
    rng = np.random.default_rng(SEED)
    df, da = np.empty(N_BOOT), np.empty(N_BOOT)
    for b in range(N_BOOT):
        s = rng.integers(0, len(y), len(y))
        df[b] = macro_f1_counts(y[s], pc[s], len(order)) - macro_f1_counts(y[s], pi[s], len(order))
        da[b] = (pc[s] == y[s]).mean() - (pi[s] == y[s]).mean()
    q = lambda d: [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]  # noqa: E731
    return {"n_boot": N_BOOT, "seed": SEED, "macro_f1_ci95": q(df), "accuracy_ci95": q(da)}


def features(cfg, ds, manifest):
    t0 = time.perf_counter()
    base, binfo = load_or_extract(ds, "train", cfg["features"], manifest)
    t1 = time.perf_counter()
    dense, dinfo = dsp.load_or_build(ds, "train", cfg["dense"], manifest)
    t2 = time.perf_counter()
    if list(base.columns) != feature_names_for(cfg["features"]) or list(dense.columns) != dsp.feature_names(cfg["dense"]):
        raise ev.EvaluationError("feature columns differ from the documented order")
    if not base.index.equals(dense.index):
        raise ev.EvaluationError("incumbent and dense features are not aligned on row_index")
    X = pd.concat([base, dense], axis=1)
    if X.columns.duplicated().any() or {"id", "label", "fold", "row_index"} & set(X.columns):
        raise ev.EvaluationError("duplicate or forbidden predictor columns")
    timing = {"incumbent_feature_seconds": round(t1 - t0, 3), "incumbent_feature_cache_hit": binfo["cache_hit"],
              "dense_feature_seconds": round(t2 - t1, 3), "dense_feature_cache_hit": dinfo["cache_hit"],
              "dense_cache_key": dinfo["cache_key"], "incumbent_cache_key": binfo["cache_key"]}
    return X, timing


def screen(cfg, X, labels, dev, k, inc, out, timing) -> int:
    rows = dev["row_index"].to_numpy()
    va = dev["fold"].to_numpy() == k
    est = ev.build_estimator(cfg["model"])
    t0 = time.perf_counter()
    est.fit(X.loc[rows[~va]], labels.loc[rows[~va]].to_numpy())
    t1 = time.perf_counter()
    yhat = est.predict(X.loc[rows[va]])
    t2 = time.perf_counter()
    m = ev.metrics(labels.loc[rows[va]].to_numpy(), yhat)
    ig = inc[inc["fold"] == k]
    mi = ev.metrics(ig["label"].to_numpy(), ig["pred"].to_numpy())
    rep = {"label": "SCREENING ONLY - one fold; not comparable with full CV and never used for promotion",
           "fold": k, "n_features": int(X.shape[1]), "n_train": int((~va).sum()), "n_valid": int(va.sum()),
           "fit_seconds": round(t1 - t0, 3), "predict_seconds": round(t2 - t1, 3), "n_iter": int(est.n_iter_),
           "early_stopping_active": bool(est.do_early_stopping_), "peak_working_set_mb": ev.peak_memory_mb(),
           "feature_timing": timing, "fold_macro_f1": m["macro_f1"], "fold_accuracy": m["accuracy"],
           "incumbent_fold_macro_f1": mi["macro_f1"], "incumbent_fold_accuracy": mi["accuracy"]}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"screening_fold{k}.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"SCREENING ONLY fold {k}: fit {rep['fit_seconds']}s ({rep['n_iter']} iters) | predict {rep['predict_seconds']}s | "
          f"peak WS {rep['peak_working_set_mb']} MB | dense extraction {timing['dense_feature_seconds']}s "
          f"(cache hit {timing['dense_feature_cache_hit']}) | fold macro-F1 {m['macro_f1']:.4f} vs incumbent "
          f"{mi['macro_f1']:.4f}")
    return 0


def error_counts(df: pd.DataFrame) -> dict:
    return {f"{a}->{b}": int(((df["label"] == a) & (df["pred"] == b)).sum()) for a, b in PAIRS}


def bf_by_mount(df: pd.DataFrame, mount: pd.Series) -> dict:
    out = {}
    m = mount.loc[df["row_index"]].to_numpy()
    for v in sorted(set(m)):
        s = df[m == v]
        tp = int(((s["label"] == "bearing_fault") & (s["pred"] == "bearing_fault")).sum())
        sup = int((s["label"] == "bearing_fault").sum())
        npred = int((s["pred"] == "bearing_fault").sum())
        p, r = (tp / npred if npred else 0.0), (tp / sup if sup else 0.0)
        out[v] = {"support": sup, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
                  "bearing_fault->healthy": int(((s["label"] == "bearing_fault") & (s["pred"] == "healthy")).sum())}
    return out


def apply_rule(inc_m, cand_m, boot, order) -> dict:
    d_f1 = cand_m["oof_macro_f1"] - inc_m["oof_macro_f1"]
    d_acc = cand_m["oof_accuracy"] - inc_m["oof_accuracy"]
    f_f1 = [b["macro_f1"] - a["macro_f1"] for a, b in zip(inc_m["folds"], cand_m["folds"])]
    f_acc = [b["accuracy"] - a["accuracy"] for a, b in zip(inc_m["folds"], cand_m["folds"])]
    cls = {c: cand_m["oof_per_class"][c]["f1"] - inc_m["oof_per_class"][c]["f1"] for c in order}
    cred_f1 = boot["macro_f1_ci95"][0] > 0 and sum(d > 0 for d in f_f1) >= 4
    cred_acc = boot["accuracy_ci95"][0] > 0 and sum(d > 0 for d in f_acc) >= 4
    crit = {"macro_f1_not_lower": d_f1 >= 0, "accuracy_not_lower": d_acc >= 0,
            "credible_improvement_macro_f1": bool(cred_f1), "credible_improvement_accuracy": bool(cred_acc),
            "no_class_f1_drop_gt_0.01": min(cls.values()) >= -0.01}
    ok = crit["macro_f1_not_lower"] and crit["accuracy_not_lower"] and (cred_f1 or cred_acc) and crit["no_class_f1_drop_gt_0.01"]
    decision = ("PROMOTE AFTER REVIEW" if ok else
                "EXPERIMENTAL CANDIDATE" if (d_f1 > 0 or d_acc > 0) and d_f1 >= 0 and d_acc >= 0 else "KEEP INCUMBENT")
    return {"delta_macro_f1": d_f1, "delta_accuracy": d_acc, "fold_delta_macro_f1": f_f1, "fold_delta_accuracy": f_acc,
            "folds_improved_macro_f1": sum(d > 0 for d in f_f1), "folds_improved_accuracy": sum(d > 0 for d in f_acc),
            "class_f1_deltas": cls, "criteria": crit, "decision": decision}


def write_md(path, name, inc_name, inc_m, cand_m, rule, boot, pair, errs, bfm, timing_c, timing_i, order, p3):
    L = [f"# {name} vs {inc_name}: dense-spectrum comparison", "",
         "Development 5-fold OOF on the same 16,000 saved development rows and original labels. These are local "
         "development scores, selection-biased (repeated use of the same folds), and are **not** comparable with the "
         "public leaderboard macro-F1 (0.9733, user-reported, different rows and quantity).", "",
         "| Metric | Incumbent | Candidate | Difference |", "|---|---|---|---|",
         f"| Aggregate development macro-F1 | {inc_m['oof_macro_f1']:.4f} | {cand_m['oof_macro_f1']:.4f} | {rule['delta_macro_f1']:+.4f} (95% CI {boot['macro_f1_ci95'][0]:+.4f} to {boot['macro_f1_ci95'][1]:+.4f}) |",
         f"| Development Accuracy | {inc_m['oof_accuracy']:.4f} | {cand_m['oof_accuracy']:.4f} | {rule['delta_accuracy']:+.4f} (95% CI {boot['accuracy_ci95'][0]:+.4f} to {boot['accuracy_ci95'][1]:+.4f}) |"]
    for k in errs["inc"]:
        a, b = k.split("->")
        L.append(f"| {a} → {b} errors | {errs['inc'][k]} | {errs['cand'][k]} | {errs['cand'][k] - errs['inc'][k]:+d} |")
    L += ["", f"Paired row changes: candidate right / incumbent wrong **{pair['cand_correct_inc_wrong']}**, incumbent right / "
          f"candidate wrong **{pair['inc_correct_cand_wrong']}** (exact McNemar p = {pair['mcnemar_exact_p']:.3g}).", "",
          "## Per fold", "", "| Fold | Inc macro-F1 | Cand macro-F1 | Δ | Inc Acc | Cand Acc | Δ |", "|---|---|---|---|---|---|---|"]
    for a, b in zip(inc_m["folds"], cand_m["folds"]):
        L.append(f"| {a['fold']} | {a['macro_f1']:.4f} | {b['macro_f1']:.4f} | {b['macro_f1'] - a['macro_f1']:+.4f} | "
                 f"{a['accuracy']:.4f} | {b['accuracy']:.4f} | {b['accuracy'] - a['accuracy']:+.4f} |")
    L += ["", "## Per class (OOF)", "", "| Class | Support | Inc P / R / F1 | Cand P / R / F1 | Δ F1 |", "|---|---|---|---|---|"]
    for c in order:
        i, d = inc_m["oof_per_class"][c], cand_m["oof_per_class"][c]
        L.append(f"| {c} | {d['support']} | {i['precision']:.4f} / {i['recall']:.4f} / {i['f1']:.4f} | "
                 f"{d['precision']:.4f} / {d['recall']:.4f} / {d['f1']:.4f} | {d['f1'] - i['f1']:+.4f} |")
    L += ["", "## Confusion matrix (rows true, columns predicted; candidate, incumbent in brackets)", "",
          "| true \\ pred | " + " | ".join(order) + " |", "|---" * (len(order) + 1) + "|"]
    for r, c in enumerate(order):
        L.append(f"| {c} | " + " | ".join(f"{cand_m['oof_confusion_matrix'][r][j]} ({inc_m['oof_confusion_matrix'][r][j]})"
                                          for j in range(len(order))) + " |")
    L += ["", "## Bearing fault by sensor mount", "", "| Mount | Support | Inc P / R / F1 | Cand P / R / F1 | bearing_fault → healthy (inc → cand) |",
          "|---|---|---|---|---|"]
    for v in bfm["cand"]:
        i, d = bfm["inc"][v], bfm["cand"][v]
        L.append(f"| {v} | {d['support']} | {i['precision']:.4f} / {i['recall']:.4f} / {i['f1']:.4f} | "
                 f"{d['precision']:.4f} / {d['recall']:.4f} / {d['f1']:.4f} | {i['bearing_fault->healthy']} → {d['bearing_fault->healthy']} |")
    L += ["", "## Cost (this machine)", "",
          f"- Features: incumbent {cand_m['n_features_incumbent']} + dense {cand_m['n_features_dense']} = {cand_m['n_features']}.",
          f"- Dense extraction for 20,000 rows: {timing_c['dense_feature_seconds_uncached']} s uncached (measured when the cache was built).",
          f"- 5-fold fit: incumbent {timing_i['fit_seconds_total']} s, candidate {timing_c['fit_seconds_total']} s "
          f"(×{timing_c['fit_seconds_total'] / max(timing_i['fit_seconds_total'], 1e-9):.1f}); predict {timing_i['predict_seconds_total']} s → "
          f"{timing_c['predict_seconds_total']} s; peak working set {timing_c['peak_working_set_mb']} MB.",
          f"- Early stopping iterations (candidate): {[f['n_iter'] for f in cand_m['fold_runtime']]}; "
          f"incumbent {[f['n_iter'] for f in inc_m['fold_runtime']]}.", "",
          "## Decision (rule fixed in the config before the run)", ""]
    L += [f"- {k}: {'yes' if v else 'no'}" for k, v in rule["criteria"].items()]
    L += [f"- Fold improvements: macro-F1 {rule['folds_improved_macro_f1']}/5, Accuracy {rule['folds_improved_accuracy']}/5.",
          f"- Phase 3 policy (continuity): {p3['policy_decision']} ({', '.join(f'{k} {v}' for k, v in p3['criteria'].items())}).",
          "", f"**Decision: {rule['decision']}.**", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--incumbent", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--screen-fold", type=int)
    args = ap.parse_args()
    cfg = json.loads((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    order = ev.class_order()
    sm = json.loads(ev.SPLIT_MANIFEST.read_text(encoding="utf-8"))
    if cfg["class_order"] != order or cfg["split_hash"] != sm["split_hash"]:
        raise ev.EvaluationError("class order or split hash differs from the contract")
    manifest = json.loads(ev.INPUT_MANIFEST.read_text(encoding="utf-8"))["manifest_hash"]
    out = REPO_ROOT / args.out_dir
    started = datetime.now().astimezone()
    ds = load_dataset("train")
    dev = ev.load_development_folds(train_meta=ds.meta)
    holdout_rows = set(ds.meta["row_index"]) - set(dev["row_index"])
    labels = ds.meta.set_index("row_index")["label"]
    X, timing = features(cfg, ds, manifest)
    inc_dir = REPO_ROOT / args.incumbent
    inc = pd.read_csv(inc_dir / "oof_predictions.csv", dtype={"id": str})
    inc_m = json.loads((inc_dir / "metrics.json").read_text(encoding="utf-8"))
    if args.screen_fold is not None:
        return screen(cfg, X, labels, dev, args.screen_fold, inc, out, timing)

    t0 = time.perf_counter()
    res = ev.run_oof(X, labels, dev, cfg["model"])
    cv_seconds = time.perf_counter() - t0
    errors = ev.check_oof(res["oof"], dev, holdout_rows)
    if errors:
        print("FAIL OOF checks:", errors)
        return 1
    summary = ev.summarize(res["oof"], res["folds"])
    screen_file = out / "screening_fold0.json"
    uncached = None                       # dense extraction time for 20,000 rows when the cache was actually built
    if not timing["dense_feature_cache_hit"]:
        uncached = timing["dense_feature_seconds"]
    elif screen_file.exists():
        st = json.loads(screen_file.read_text(encoding="utf-8"))["feature_timing"]
        uncached = st["dense_feature_seconds"] if not st["dense_feature_cache_hit"] else None
    import scipy, sklearn  # noqa: E401
    metrics = {
        "experiment": cfg["name"], "run_started": started.isoformat(timespec="seconds"), "status": "COMPLETE",
        "confirmation_holdout": "NOT EVALUATED",
        **{k: summary[k] for k in ("oof_macro_f1", "oof_accuracy", "cv_macro_f1_mean_folds", "cv_macro_f1_std_folds",
                                   "cv_accuracy_mean_folds", "cv_accuracy_std_folds")},
        "class_order": order, "oof_per_class": summary["oof_per_class"],
        "oof_confusion_matrix": summary["oof_confusion_matrix"], "folds": res["folds"], "fold_runtime": res["fold_runtime"],
        "n_features": int(X.shape[1]), "n_features_incumbent": len(feature_names_for(cfg["features"])),
        "n_features_dense": len(dsp.feature_names(cfg["dense"])),
        "runtime": {"feature_seconds": round(timing["incumbent_feature_seconds"] + timing["dense_feature_seconds"], 3),
                    **timing, "dense_feature_seconds_uncached": uncached, "cv_total_seconds": round(cv_seconds, 3),
                    "fit_seconds_total": round(sum(f["fit_seconds"] for f in res["fold_runtime"]), 3),
                    "predict_seconds_total": round(sum(f["predict_seconds"] for f in res["fold_runtime"]), 3),
                    "peak_working_set_mb": ev.peak_memory_mb()},
        "resolved_estimator_params": res["resolved_params"], "oof_checks": "PASS",
        "evaluation_labels": "original supplied labels for every development row",
        "provenance": {"config_path": args.config.replace("\\", "/"), "config_sha256": config_hash(cfg),
                       "input_manifest_hash": manifest, "split_hash": sm["split_hash"],
                       "dense_code_version": dsp.CODE_VERSION, "dense_source_sha256": dsp._source_sha256(),
                       "source_snapshot_sha256": ev.source_snapshot_hash(), "git": ev.git_state(), "seed_split": 42,
                       "seed_model": cfg["model"]["params"]["random_state"], "python": sys.version.split()[0],
                       "platform": platform.platform(),
                       "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                                    "scikit-learn": sklearn.__version__}},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    res["oof"].to_csv(out / "oof_predictions.csv", index=False, float_format="%.8g", lineterminator="\n")
    rep = pd.DataFrame(summary["oof_per_class"]).T.reindex(order)
    rep.index.name = "class"
    rep.to_csv(out / "class_report.csv", float_format="%.6f", lineterminator="\n")
    pd.DataFrame(summary["oof_confusion_matrix"], index=[f"true_{c}" for c in order],
                 columns=[f"pred_{c}" for c in order]).to_csv(out / "confusion_matrix.csv", lineterminator="\n")

    cand = pd.read_csv(out / "oof_predictions.csv", dtype={"id": str})
    if not (inc["row_index"].to_numpy() == cand["row_index"].to_numpy()).all() or not (inc["label"] == cand["label"]).all():
        raise ev.EvaluationError("incumbent and candidate OOF rows or labels differ")
    pair = paired(inc, cand)
    p3 = decide(inc_m, metrics, pair)
    boot = joint_bootstrap(cand["label"].to_numpy(), inc["pred"].to_numpy(), cand["pred"].to_numpy(), order)
    rule = apply_rule(inc_m, metrics, boot, order)
    mount = ds.meta.set_index("row_index")["sensor_mount"]
    errs = {"inc": error_counts(inc), "cand": error_counts(cand)}
    bfm = {"inc": bf_by_mount(inc, mount), "cand": bf_by_mount(cand, mount)}
    (out / "comparison.json").write_text(json.dumps(
        {"candidate": cfg["name"], "incumbent": args.incumbent.replace("\\", "/"), "hypothesis": cfg["hypothesis"],
         "decision_rule": cfg["decision_rule"], "rule_result": rule, "bootstrap": boot, "paired": pair,
         "error_counts": errs, "bearing_fault_by_mount": bfm, "phase3_policy": p3}, indent=2) + "\n", encoding="utf-8")
    slice_report(inc, cand, load_machines("train")).to_csv(out / "slice_report.csv", index=False, float_format="%.4f",
                                                           lineterminator="\n")
    write_md(out / "comparison.md", cfg["name"], Path(args.incumbent).name, inc_m, metrics, rule, boot, pair, errs, bfm,
             metrics["runtime"], inc_m["runtime"], order, p3)
    print(f"{cfg['name']}: OOF macro-F1 {metrics['oof_macro_f1']:.4f} ({rule['delta_macro_f1']:+.4f}, CI "
          f"{boot['macro_f1_ci95'][0]:+.4f}..{boot['macro_f1_ci95'][1]:+.4f}, folds {rule['folds_improved_macro_f1']}/5) | "
          f"accuracy {metrics['oof_accuracy']:.4f} ({rule['delta_accuracy']:+.4f}, CI {boot['accuracy_ci95'][0]:+.4f}.."
          f"{boot['accuracy_ci95'][1]:+.4f}, folds {rule['folds_improved_accuracy']}/5) | errors {errs['cand']} vs {errs['inc']} | "
          f"decision: {rule['decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
