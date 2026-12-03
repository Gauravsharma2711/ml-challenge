#!/usr/bin/env python
"""Improvement cycle 1, E2a: MultiRocket raw-signal model, 5-fold OOF on the fixed development folds.

Runs in the ISOLATED environment .venv-e2 (requirements-e2.txt). aeon 1.6.0 needs numpy<2.5,
pandas<3.1 and scipy 1.17, which conflict with the main pinned stack, so the main .venv is untouched.

    .venv-e2/Scripts/python.exe scripts/run_multirocket.py --config configs/experiments/i1-e2a.json \
        --incumbent reports/improvement_r1/i1-c0 --out-dir reports/improvement_r1/i1-e2a [--pilot-rows N]

Per fold k: MultiRocket (bias quantiles fitted on fold-k TRAINING signals only, normalise=False so
absolute amplitude is kept) -> StandardScaler (training rows only) -> multinomial LogisticRegression
(fixed C). predict_proba is a genuine softmax probability, columns reordered to the contract order.
Writes the same artifacts as scripts/run_experiment.py. The holdout and test are never read.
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
from factory_doctor.data import get_signals, load_dataset, load_machines  # noqa: E402
from factory_doctor.splits import config_hash  # noqa: E402


def transform(trf, S, rows: np.ndarray, chunk: int) -> np.ndarray:
    out = []
    for s in range(0, len(rows), chunk):
        X = get_signals(S, rows[s:s + chunk]).astype(np.float64)[:, None, :]
        out.append(trf.transform(X).astype(np.float32))
    return np.vstack(out)


def make_model(p: dict):
    from aeon.transformations.collection.convolution_based import MultiRocket
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    trf = MultiRocket(n_kernels=p["n_kernels"], max_dilations_per_kernel=p["max_dilations_per_kernel"],
                      n_features_per_kernel=p["n_features_per_kernel"], normalise=p["normalise"],
                      n_jobs=p["n_jobs"], random_state=p["random_state"])
    clf = LogisticRegression(C=p["logreg_C"], max_iter=p["logreg_max_iter"])
    return trf, StandardScaler(copy=False), clf


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--incumbent", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pilot-rows", type=int, default=0, help="timing pilot only: fit/transform on N fold-0 rows")
    args = ap.parse_args()
    cfg = json.loads((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    p = cfg["model"]["params"]
    order = ev.class_order()
    if cfg["class_order"] != order:
        raise ev.EvaluationError("class_order differs from the contract")
    sm = json.loads(ev.SPLIT_MANIFEST.read_text(encoding="utf-8"))
    if cfg["split_hash"] != sm["split_hash"]:
        raise ev.EvaluationError("split_hash differs")
    ds = load_dataset("train")
    dev = ev.load_development_folds(train_meta=ds.meta)
    holdout_rows = set(ds.meta["row_index"]) - set(dev["row_index"])
    labels = ds.meta.set_index("row_index")["label"]
    S = ds.signals

    if args.pilot_rows:
        tr = dev.loc[dev["fold"] != 0, "row_index"].to_numpy()[: args.pilot_rows]
        trf, sc, clf = make_model(p)
        t0 = time.perf_counter()
        trf.fit(get_signals(S, tr).astype(np.float64)[:, None, :])
        t1 = time.perf_counter()
        Z = transform(trf, S, tr, p["chunk_rows"])
        t2 = time.perf_counter()
        clf.fit(sc.fit_transform(Z), labels.loc[tr].to_numpy())
        t3 = time.perf_counter()
        print(f"PILOT {len(tr)} rows: features {Z.shape[1]} | transform fit {t1 - t0:.1f}s | transform {t2 - t1:.1f}s "
              f"({(t2 - t1) / len(tr) * 1000:.2f} ms/row) | logreg fit {t3 - t2:.1f}s | n_iter {clf.n_iter_}")
        return 0

    started = datetime.now().astimezone()
    n = len(dev)
    proba = np.full((n, len(order)), np.nan)
    pred = np.empty(n, dtype=object)
    folds, timings = [], []
    dev_rows = dev["row_index"].to_numpy()
    for k in range(5):
        va_mask = dev["fold"].to_numpy() == k
        tr_rows, va_rows = dev_rows[~va_mask], dev_rows[va_mask]
        trf, sc, clf = make_model(p)
        t0 = time.perf_counter()
        trf.fit(get_signals(S, tr_rows).astype(np.float64)[:, None, :])     # bias quantiles: training rows only
        Ztr = transform(trf, S, tr_rows, p["chunk_rows"])
        Ztr = sc.fit_transform(Ztr)
        clf.fit(Ztr, labels.loc[tr_rows].to_numpy())
        del Ztr
        t1 = time.perf_counter()
        Zva = sc.transform(transform(trf, S, va_rows, p["chunk_rows"]))
        P = clf.predict_proba(Zva)
        t2 = time.perf_counter()
        cols = list(clf.classes_)
        if sorted(cols) != sorted(order):
            raise ev.EvaluationError(f"fold {k}: classes {cols}")
        P = P[:, [cols.index(c) for c in order]]
        proba[va_mask] = P
        pred[va_mask] = np.array(order)[P.argmax(axis=1)]
        timings.append({"fold": k, "n_train": int(len(tr_rows)), "n_valid": int(len(va_rows)),
                        "fit_seconds": round(t1 - t0, 3), "predict_seconds": round(t2 - t1, 3),
                        "logreg_n_iter": int(np.max(clf.n_iter_)), "n_features": int(Zva.shape[1]),
                        "converged": bool(np.max(clf.n_iter_) < p["logreg_max_iter"])})
        folds.append(ev.metrics(labels.loc[va_rows].to_numpy(), pred[va_mask]) | {"fold": k})
        print(f"fold {k}: macro-F1 {folds[-1]['macro_f1']:.4f} | fit {t1 - t0:.0f}s | predict {t2 - t1:.0f}s | "
              f"logreg iters {timings[-1]['logreg_n_iter']}", flush=True)

    oof = pd.DataFrame({"id": dev["id"].to_numpy(), "row_index": dev_rows, "fold": dev["fold"].to_numpy(),
                        "label": labels.loc[dev_rows].to_numpy(), "pred": pred})
    for j, c in enumerate(order):
        oof[f"p_{c}"] = proba[:, j]
    errs = ev.check_oof(oof, dev, holdout_rows)
    if errs:
        print("FAIL OOF checks:", errs)
        return 1
    summary = ev.summarize(oof, folds)
    import aeon, numba, scipy, sklearn  # noqa: E401
    fit_total = sum(t["fit_seconds"] for t in timings)
    metrics = {
        "experiment": cfg["name"], "run_started": started.isoformat(timespec="seconds"), "status": "COMPLETE",
        "confirmation_holdout": "NOT EVALUATED",
        **{k: summary[k] for k in ("oof_macro_f1", "oof_accuracy", "cv_macro_f1_mean_folds", "cv_macro_f1_std_folds",
                                   "cv_accuracy_mean_folds", "cv_accuracy_std_folds")},
        "class_order": order, "oof_per_class": summary["oof_per_class"],
        "oof_confusion_matrix": summary["oof_confusion_matrix"], "folds": folds, "fold_runtime": timings,
        "runtime": {"feature_seconds": 0.0, "fit_seconds_total": round(fit_total, 3),
                    "predict_seconds_total": round(sum(t["predict_seconds"] for t in timings), 3),
                    "note": "fit_seconds includes the MultiRocket fit and the training-row transform",
                    "peak_working_set_mb": ev.peak_memory_mb()},
        "oof_checks": "PASS",
        "provenance": {"config_path": args.config.replace("\\", "/"), "config_sha256": config_hash(cfg),
                       "input_manifest_hash": json.loads(ev.INPUT_MANIFEST.read_text(encoding="utf-8"))["manifest_hash"],
                       "split_hash": sm["split_hash"], "source_snapshot_sha256": ev.source_snapshot_hash(),
                       "git": ev.git_state(), "environment": ".venv-e2 (requirements-e2.txt)",
                       "python": sys.version.split()[0], "platform": platform.platform(),
                       "versions": {"aeon": aeon.__version__, "numba": numba.__version__, "numpy": np.__version__,
                                    "pandas": pd.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}},
    }
    out = Path(args.out_dir) if Path(args.out_dir).is_absolute() else REPO_ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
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
          f"delta vs incumbent {dec['delta_oof_macro_f1']:+.4f} (CI {pair['bootstrap_95ci'][0]:+.4f}..{pair['bootstrap_95ci'][1]:+.4f}) "
          f"| standalone decision (diagnostic): {dec['policy_decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
