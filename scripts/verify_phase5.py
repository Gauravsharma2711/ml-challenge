#!/usr/bin/env python
"""Phase 5 verification: submission format, saved-model reproduction, confirmation artifacts, integrity.

    .venv/Scripts/python.exe scripts/verify_phase5.py [--submission submissions/factory_doctor_final-p3-002.csv]

Writes reports/phase05/submission_validation.json and reports/phase05/phase5_verification.json.
Exit 0 only if every check passes. Never re-scores the confirmation holdout with a new model; it only
recomputes metrics from the saved one-time confirmation predictions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from factory_doctor import evaluation as ev  # noqa: E402
from factory_doctor import final_pipeline as fp  # noqa: E402
from factory_doctor.data import CLASS_ORDER, load_machines  # noqa: E402
from factory_doctor.paths import resolve_data_dir  # noqa: E402

P05 = REPO_ROOT / "reports" / "phase05"
PROBA_TOL = 1e-7          # probabilities are stored with 8 significant digits
checks: list[dict] = []


def check(name, ok, expected=None, observed=None):
    checks.append({"check": name, "status": "PASS" if ok else "FAIL", "expected": expected, "observed": observed})
    print(f"{'PASS' if ok else 'FAIL'} {name}" + ("" if ok else f": expected={expected!r} observed={observed!r}"))


def submission_checks(path: Path) -> dict:
    """Reopen the written file with the csv module (independent of pandas) and check the contract."""
    raw = path.read_bytes()
    test = load_machines("test")
    ids = test["id"].astype(str).tolist()
    check("submission: no UTF-8 BOM", not raw.startswith(b"\xef\xbb\xbf"), "no BOM", raw[:3].hex())
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    check("submission: header is exactly id,label", header == ["id", "label"], ["id", "label"], header)
    check("submission: exactly 10000 data rows", len(body) == 10000, 10000, len(body))
    check("submission: every row has exactly 2 fields", all(len(r) == 2 for r in body), 2,
          sorted({len(r) for r in body}))
    sub_ids = [r[0] for r in body]
    labels = [r[1] for r in body]
    check("submission: no empty id or label", all(r[0].strip() and r[1].strip() for r in body), 0,
          sum(not (r[0].strip() and r[1].strip()) for r in body))
    check("submission: ids unique", len(set(sub_ids)) == len(sub_ids), len(sub_ids), len(set(sub_ids)))
    check("submission: id set equals test ids (none missing, none extra)", set(sub_ids) == set(ids), 0,
          len(set(sub_ids) ^ set(ids)))
    check("submission: ids in canonical test_machines.csv order", sub_ids == ids, "identical order",
          next((i for i, (a, b) in enumerate(zip(sub_ids, ids)) if a != b), None))
    check("submission: only the five allowed labels", set(labels) <= set(CLASS_ORDER), CLASS_ORDER,
          sorted(set(labels) - set(CLASS_ORDER)))
    check("submission: no whitespace or quoting artefacts",
          all(re.fullmatch(r"[A-Za-z0-9_\-]+", v) for r in body for v in r), True, "ok")
    check("submission: sample_submission ids match in the same order",
          pd.read_csv(resolve_data_dir(None)[0] / "sample_submission.csv", dtype=str)["id"].tolist() == sub_ids,
          True, "compared")
    counts = pd.Series(labels).value_counts().reindex(CLASS_ORDER).fillna(0).astype(int).to_dict()
    return {"path": path.relative_to(REPO_ROOT).as_posix(), "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw), "rows": len(body), "columns": header,
            "predicted_class_counts_diagnostic_only": counts}


def reproduction_checks(sub: Path):
    """Fresh process: reload the saved model, recompute test features without the cache, compare outputs."""
    saved = pd.read_csv(P05 / "test_probabilities.csv", dtype={"id": str})
    with tempfile.TemporaryDirectory() as tmp:
        out, pout = Path(tmp) / "sub.csv", Path(tmp) / "proba.csv"
        r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "predict.py"), "--no-cache",
                            "--out", str(out), "--proba-out", str(pout)], capture_output=True, text=True)
        check("repro: fresh-process predict.py (saved model, features recomputed) completed", r.returncode == 0, 0,
              r.returncode if r.returncode == 0 else r.stdout[-500:] + r.stderr[-500:])
        if r.returncode:
            return
        check("repro: submission byte-identical", out.read_bytes() == sub.read_bytes(), "identical", "compared")
        new = pd.read_csv(pout, dtype={"id": str})
        cols = [f"p_{c}" for c in CLASS_ORDER]
        diff = float(np.abs(new[cols].to_numpy() - saved[cols].to_numpy()).max())
        check(f"repro: test probabilities equal within {PROBA_TOL}", diff <= PROBA_TOL, PROBA_TOL, diff)

    # Refit determinism: the full-data fit from scratch in this process must give the same predictions.
    cfg = fp.load_config()
    ds, X, _ = fp.load("train", cfg)
    est = fp.fit(cfg, X, ds.meta["label"].to_numpy())
    bundle = joblib.load(REPO_ROOT / "models" / "phase05" / "final_model.joblib")
    _, Xt, _ = fp.load("test", cfg)
    Pa, la = fp.predict(cfg, est, Xt)
    Pb, lb = fp.predict(cfg, bundle["estimator"], Xt)
    check("repro: independent refit on 20,000 rows reproduces saved-model labels", (la == lb).all(), 0,
          int((la != lb).sum()))
    check("repro: independent refit reproduces saved-model probabilities (max abs diff)",
          float(np.abs(Pa - Pb).max()) <= 1e-12, 1e-12, float(np.abs(Pa - Pb).max()))
    check("repro: refit n_iter equals saved model", est.n_iter_ == bundle["estimator"].n_iter_,
          bundle["estimator"].n_iter_, est.n_iter_)
    man = json.loads((P05 / "final_artifact_manifest.json").read_text(encoding="utf-8"))
    check("artifact: saved model SHA-256 matches manifest",
          fp.sha256_file(REPO_ROOT / man["model_path"]) == man["model_sha256"], man["model_sha256"], "recomputed")


def confirmation_checks() -> dict:
    d = P05 / "confirmation"
    m = json.loads((d / "confirmation_metrics.json").read_text(encoding="utf-8"))
    p = pd.read_csv(d / "confirmation_predictions.csv", dtype={"id": str})
    assign = pd.read_csv(REPO_ROOT / "reports" / "splits" / "train_assignments.csv", dtype={"id": str, "fold": str},
                         keep_default_na=False)
    hold = assign[assign["partition"] == "confirmation_holdout"]
    check("confirmation: predictions cover exactly the 4000 holdout rows (ids and row_index)",
          len(p) == 4000 and set(p["row_index"]) == set(hold["row_index"]) and set(p["id"]) == set(hold["id"]),
          4000, len(p))
    meta = load_machines("train").set_index("row_index")
    check("confirmation: saved labels equal train_machines.csv labels",
          (meta.loc[p["row_index"], "label"].to_numpy() == p["label"].to_numpy()).all(), True, "compared")
    rec = ev.metrics(p["label"], p["pred"])
    check("confirmation: metrics recompute from saved predictions",
          abs(rec["macro_f1"] - m["confirmation_macro_f1"]) < 1e-12 and abs(rec["accuracy"] - m["confirmation_accuracy"]) < 1e-12,
          [m["confirmation_macro_f1"], m["confirmation_accuracy"]], [rec["macro_f1"], rec["accuracy"]])
    check("confirmation: model fitted on 16,000 development rows only", m["fit"]["n_train"] == 16000, 16000,
          m["fit"]["n_train"])
    # Descriptive uncertainty of the one-time score (bootstrap over holdout rows; not used for any decision).
    rng = np.random.default_rng(0)
    y, yhat = p["label"].to_numpy(), p["pred"].to_numpy()
    from sklearn.metrics import f1_score
    boots = [f1_score(y[i], yhat[i], labels=CLASS_ORDER, average="macro", zero_division=0)
             for i in (rng.integers(0, len(y), len(y)) for _ in range(2000))]
    return {"confirmation_macro_f1_bootstrap_95ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "bootstrap": "2,000 row resamples of the 4,000 holdout predictions, seed 0; descriptive only"}


def integrity_checks():
    im = json.loads(ev.INPUT_MANIFEST.read_text(encoding="utf-8"))
    sm = json.loads(ev.SPLIT_MANIFEST.read_text(encoding="utf-8"))
    d, _ = resolve_data_dir(None)
    changed = [f for f, v in im["files"].items() if fp.sha256_file(d / f) != v["sha256"]]
    check("integrity: raw input SHA-256 unchanged", not changed, [], changed)
    s = fp.sha256_file(REPO_ROOT / sm["assignments_path"])
    check("integrity: split assignments unchanged", s == sm["assignments_sha256"], sm["assignments_sha256"], s)
    texts = {p: p.read_text(encoding="utf-8") for p in
             [fp.CONFIG_PATH, P05 / "final_artifact_manifest.json", P05 / "confirmation" / "confirmation_metrics.json"]}
    leaks = [p.name for p, t in texts.items() if re.search(r"[A-Za-z]:[\\/]|/Users/|\\\\Users\\\\", t)]
    check("portability: no machine-specific absolute paths in config or manifests", not leaks, [], leaks)
    bundle = joblib.load(REPO_ROOT / "models" / "phase05" / "final_model.joblib")
    check("portability: saved bundle holds only estimator, class order, feature names, config hash",
          set(bundle) == {"estimator", "class_order", "feature_names", "config_file_sha256"}, "4 keys", sorted(bundle))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submission", default="submissions/factory_doctor_final-p3-002.csv")
    args = ap.parse_args()
    started = datetime.now().astimezone()
    sub = REPO_ROOT / args.submission
    results = {}
    for name, fn in (("submission", lambda: submission_checks(sub)), ("reproduction", lambda: reproduction_checks(sub)),
                     ("confirmation", confirmation_checks), ("integrity", integrity_checks)):
        try:
            results[name] = fn()
        except Exception as e:  # noqa: BLE001
            check(f"{name}: completed without exception", False, "no exception", f"{type(e).__name__}: {e}")
    fails = [c for c in checks if c["status"] == "FAIL"]
    sub_checks = [c for c in checks if c["check"].startswith("submission:")]
    (P05 / "submission_validation.json").write_text(json.dumps(
        {"run_at": started.isoformat(timespec="seconds"),
         "result": "PASS" if all(c["status"] == "PASS" for c in sub_checks) else "FAIL",
         **(results.get("submission") or {}), "checks": sub_checks}, indent=2) + "\n", encoding="utf-8")
    (P05 / "phase5_verification.json").write_text(json.dumps(
        {"run_at": started.isoformat(timespec="seconds"), "result": "PASS" if not fails else "FAIL",
         "checks_total": len(checks), "failures": len(fails), "diagnostics": results.get("confirmation"),
         "checks": checks}, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Phase 5 checks: {len(checks) - len(fails)}/{len(checks)} passed")
    if results.get("confirmation"):
        print("confirmation macro-F1 bootstrap 95% CI:", [round(v, 4) for v in results["confirmation"]["confirmation_macro_f1_bootstrap_95ci"]])
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
