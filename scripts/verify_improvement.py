#!/usr/bin/env python
"""Improvement cycle 1 verification (round 2).

    .venv/Scripts/python.exe scripts/verify_improvement.py

Checks: C0 byte-identity with p3-002; every run's OOF coverage, probabilities, id/fold mapping and metric
recomputation; HealthyReferenceHGB reference isolation; label_quality unit behaviour; E3 outer-label
independence (scrambling fold-k labels leaves fold-k flags and predictions unchanged); main dependency lock
unchanged; raw-input and split integrity. Writes reports/improvement_r1/verification.json.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from factory_doctor import evaluation as ev  # noqa: E402
from factory_doctor.data import CLASS_ORDER, load_dataset  # noqa: E402
from factory_doctor.features import load_or_extract  # noqa: E402
from factory_doctor.label_quality import flag_suspects  # noqa: E402
from factory_doctor.models import HealthyReferenceHGB  # noqa: E402
from factory_doctor.paths import resolve_data_dir  # noqa: E402

R1 = REPO_ROOT / "reports" / "improvement_r1"
RUNS = ["i1-c0", "i1-e1", "i1-e1ab", "i1-e2a", "i1-e2b", "i1-e3"]
PRE_ROUND_LOCK_COMMIT = "8c396c0"   # last commit before improvement cycle 1 round 2 (main lock reference)
checks: list[dict] = []


def check(name, ok, expected=None, observed=None):
    checks.append({"check": name, "status": "PASS" if ok else "FAIL", "expected": expected, "observed": observed})
    print(f"{'PASS' if ok else 'FAIL'} {name}" + ("" if ok else f": expected={expected!r} observed={observed!r}"))


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


def run_checks(dev, holdout):
    a = (R1 / "i1-c0" / "oof_predictions.csv").read_bytes()
    b = (REPO_ROOT / "reports/phase03/p3-002/oof_predictions.csv").read_bytes()
    check("C0: OOF byte-identical to p3-002 (explicit early stopping changes nothing at 12,800 rows)", a == b)
    m0 = json.loads((R1 / "i1-c0" / "metrics.json").read_text(encoding="utf-8"))
    m2 = json.loads((REPO_ROOT / "reports/phase03/p3-002/metrics.json").read_text(encoding="utf-8"))
    check("C0: identical n_iter per fold", [f["n_iter"] for f in m0["fold_runtime"]] == [f["n_iter"] for f in m2["fold_runtime"]],
          [f["n_iter"] for f in m2["fold_runtime"]], [f["n_iter"] for f in m0["fold_runtime"]])
    pc = [f"p_{c}" for c in CLASS_ORDER]
    for r in RUNS:
        d = R1 / r
        if not (d / "oof_predictions.csv").exists():
            check(f"{r}: artifacts exist", False, "present", "missing")
            continue
        o = pd.read_csv(d / "oof_predictions.csv", dtype={"id": str})
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        ok = (len(o) == 16000 and not o["row_index"].duplicated().any() and set(o["row_index"]) == set(dev["row_index"])
              and not set(o["row_index"]) & holdout)
        check(f"{r}: 16000 unique development rows, no holdout rows", ok)
        P = o[pc].to_numpy()
        check(f"{r}: probabilities finite, in [0,1], rows sum to 1",
              np.isfinite(P).all() and (P >= 0).all() and (P <= 1).all() and np.abs(P.sum(1) - 1).max() < 1e-6,
              "valid", float(np.abs(P.sum(1) - 1).max()))
        check(f"{r}: prediction equals argmax of saved probabilities",
              (np.array(CLASS_ORDER)[P.argmax(1)] == o["pred"].to_numpy()).mean() > 0.9999)
        same = (o.set_index("row_index").loc[dev["row_index"], ["id", "fold"]].astype(str).to_numpy()
                == dev[["id", "fold"]].astype(str).to_numpy()).all()
        check(f"{r}: id/row_index/fold mapping matches the saved split", bool(same))
        rec = ev.metrics(o["label"], o["pred"])
        check(f"{r}: macro-F1 recomputes from saved predictions", abs(rec["macro_f1"] - m["oof_macro_f1"]) < 1e-12,
              m["oof_macro_f1"], rec["macro_f1"])


def unit_checks(feats, labels, dev):
    tr = dev.loc[dev["fold"] != 0, "row_index"].to_numpy()
    X, y = feats.loc[tr], labels.loc[tr].to_numpy()
    est = HealthyReferenceHGB(hgb_params={"max_iter": 5, "random_state": 0}).fit(X, y)
    X2 = X.copy()
    X2.loc[y != "healthy", "os_amp_o1x"] *= 10          # non-reference rows must not move the reference
    est2 = HealthyReferenceHGB(hgb_params={"max_iter": 5, "random_state": 0}).fit(X2, y)
    check("E1: healthy reference ignores non-healthy rows",
          all(np.allclose(est.coef_[c], est2.coef_[c]) for c in est.coef_))
    rng = np.random.default_rng(0)
    yy = np.array(CLASS_ORDER)[rng.integers(0, 5, 1000)]
    Pm = np.full((1000, 5), 0.0025)
    Pm[np.arange(1000), [CLASS_ORDER.index(v) for v in yy]] = 0.99
    Pm[:30] = 0.0025
    Pm[np.arange(30), [(CLASS_ORDER.index(yy[i]) + 1) % 5 for i in range(30)]] = 0.99
    mk = flag_suspects(Pm, yy)
    check("E3: flags capped at 1% and only confident disagreements", mk.sum() == 10 and set(np.flatnonzero(mk)) <= set(range(30)))


def e3_independence(feats, labels, dev):
    import run_noise_weighting as rn
    cfg = json.loads((REPO_ROOT / "configs/experiments/i1-e3.json").read_text(encoding="utf-8"))
    nq = cfg["noise_handling"]["flag_params"]
    k = 0
    va = dev.loc[dev["fold"] == k, "row_index"].to_numpy()
    scr = labels.copy()
    scr.loc[va] = np.random.default_rng(1).permutation(scr.loc[va].to_numpy())
    r1, m1, _, _ = rn.flags_for_outer_fold(k, feats, labels, dev, cfg["model"], nq)
    r2, m2, _, _ = rn.flags_for_outer_fold(k, feats, scr, dev, cfg["model"], nq)
    check("E3: scrambling outer fold 0 labels leaves its flagged set unchanged",
          (r1 == r2).all() and (m1 == m2).all(), int(m1.sum()), int(m2.sum()))
    rep = json.loads((R1 / "i1-e3" / "flag_report.json").read_text(encoding="utf-8"))
    check("E3: saved fold-0 flags equal a recomputation", sorted(r1[m1].tolist()) == sorted(rep[0]["flagged_row_index"]))
    check("E3: no flagged row is in its own outer validation fold",
          all(not set(f["flagged_row_index"]) & set(dev.loc[dev["fold"] == f["outer_fold"], "row_index"]) for f in rep))
    check("E3: inner 9,600-row fits had early stopping active",
          all(i["early_stopping_active"] for f in rep for i in f["inner_fits"]))


def integrity():
    # Compare with the lock as it was before improvement cycle 1 round 2 (not HEAD, which would pass even if a
    # changed lock had been committed). git diff normalizes line endings (autocrlf), so a raw byte hash is not used.
    # Exit codes: 0 identical, 1 differs, 128 base commit unavailable (e.g. shallow clone) -> FAIL either way.
    diff = subprocess.run(["git", "diff", "--quiet", PRE_ROUND_LOCK_COMMIT, "--", "requirements.txt"],
                          cwd=REPO_ROOT, capture_output=True).returncode
    check(f"dependencies: main requirements.txt identical to the pre-round lock at {PRE_ROUND_LOCK_COMMIT} "
          "(aeon isolated in .venv-e2)", diff == 0, "git diff exit 0", f"git diff exit {diff}")
    im = json.loads(ev.INPUT_MANIFEST.read_text(encoding="utf-8"))
    sm = json.loads(ev.SPLIT_MANIFEST.read_text(encoding="utf-8"))
    d, _ = resolve_data_dir(None)
    changed = [f for f, v in im["files"].items() if sha(d / f) != v["sha256"]]
    check("integrity: raw input SHA-256 unchanged", not changed, [], changed)
    s = sha(REPO_ROOT / sm["assignments_path"])
    check("integrity: split assignments unchanged", s == sm["assignments_sha256"], sm["assignments_sha256"], s)


def main() -> int:
    started = datetime.now().astimezone()
    ds = load_dataset("train")
    dev = ev.load_development_folds(train_meta=ds.meta)
    holdout = set(ds.meta["row_index"]) - set(dev["row_index"])
    cfg = json.loads((REPO_ROOT / "configs/experiments/i1-c0.json").read_text(encoding="utf-8"))
    feats, _ = load_or_extract(ds, "train", cfg["features"],
                               json.loads(ev.INPUT_MANIFEST.read_text(encoding="utf-8"))["manifest_hash"])
    labels = ds.meta.set_index("row_index")["label"]
    for name, fn in (("runs", lambda: run_checks(dev, holdout)), ("units", lambda: unit_checks(feats, labels, dev)),
                     ("e3", lambda: e3_independence(feats, labels, dev)), ("integrity", integrity)):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            check(f"{name}: completed without exception", False, "no exception", f"{type(e).__name__}: {e}")
    fails = [c for c in checks if c["status"] == "FAIL"]
    (R1 / "verification.json").write_text(json.dumps(
        {"run_at": started.isoformat(timespec="seconds"), "result": "PASS" if not fails else "FAIL",
         "checks_total": len(checks), "failures": len(fails), "checks": checks}, indent=2, default=str) + "\n",
        encoding="utf-8")
    print(f"Improvement round 2 checks: {len(checks) - len(fails)}/{len(checks)} passed")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
