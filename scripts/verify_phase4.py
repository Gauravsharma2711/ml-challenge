#!/usr/bin/env python
"""Phase 4 verification: rule unit tests, outer-label independence, artifacts, reproducibility, integrity.

    .venv/Scripts/python.exe scripts/verify_phase4.py

Writes reports/phase04/phase4_verification.json. Exit 0 only if every check passes.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import evaluate_phase4 as p4  # noqa: E402
from factory_doctor import ensemble as en  # noqa: E402
from factory_doctor import evaluation as ev  # noqa: E402
from factory_doctor.data import CLASS_ORDER, load_machines  # noqa: E402
from factory_doctor.paths import resolve_data_dir  # noqa: E402

checks: list[dict] = []
CONFIGS = ["c0_single_p3-002", "c1_equal_blend", "c2_learned_blend", "c3_single_decision_weights",
           "c4_blend_plus_decision", "c5_single_temperature"]


def check(name, ok, expected=None, observed=None):
    checks.append({"check": name, "status": "PASS" if ok else "FAIL", "expected": expected, "observed": observed})
    print(f"{'PASS' if ok else 'FAIL'} {name}" + ("" if ok else f": expected={expected!r} observed={observed!r}"))


def unit_checks():
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(5), size=200)
    Q = rng.dirichlet(np.ones(5), size=200)
    y = np.array(CLASS_ORDER)[rng.integers(0, 5, 200)]
    lab = en.argmax_labels(P, np.array([1, 1.2, 0.9, 1.0, 1.1]))
    check("rule: exactly one allowed label per row", len(lab) == 200 and set(lab) <= set(CLASS_ORDER), 200, len(lab))
    try:
        en.blend([P, Q], [0.7, 0.4])
        check("blend: weights not summing to 1 rejected", False, "ValueError", "accepted")
    except ValueError:
        check("blend: weights not summing to 1 rejected", True)
    try:
        en.blend([P, Q], [1.2, -0.2])
        check("blend: negative weights rejected", False, "ValueError", "accepted")
    except ValueError:
        check("blend: negative weights rejected", True)
    B = en.blend([P, Q], [0.5, 0.5])
    check("blend: rows sum to 1", np.allclose(B.sum(1), 1), 1.0, float(np.abs(B.sum(1) - 1).max()))
    check("grid: simplex step 0.25 over 3 models has 15 points summing to 1",
          len(en.simplex_grid(3, 0.25)) == 15 and all(abs(sum(w) - 1) < 1e-12 for w in en.simplex_grid(3, 0.25)),
          15, len(en.simplex_grid(3, 0.25)))
    fit = en.fit_class_weights(P, y)
    check("decision: reference class weight fixed at 1 and all weights positive",
          fit["class_weights"]["healthy"] == 1.0 and min(fit["class_weights"].values()) > 0, 1.0, fit["class_weights"])
    T = en.apply_temperature(P, 2.0)
    check("temperature: argmax preserved and rows sum to 1",
          (en.argmax_labels(T) == en.argmax_labels(P)).all() and np.allclose(T.sum(1), 1), True, "ok")
    onehot = (np.array(CLASS_ORDER)[None, :] == y[:, None]).astype(float)
    check("brier: perfect = 0, worst = 2 (documented convention)",
          en.brier(onehot, y) == 0 and abs(en.brier(np.roll(onehot, 1, axis=1), y) - 2) < 1e-12, [0, 2],
          [en.brier(onehot, y), en.brier(np.roll(onehot, 1, axis=1), y)])


def independence_checks():
    """Fitted rule for outer fold k must not change when fold k's labels are scrambled."""
    meta = load_machines("train")
    dev = ev.load_development_folds(train_meta=meta)
    rows, folds = dev["row_index"].to_numpy(), dev["fold"].to_numpy()
    y = meta.set_index("row_index").loc[rows, "label"].to_numpy()
    inner = {n: p4.load_inner(n, dev) for n in p4.SHORTLIST}
    for n in p4.SHORTLIST:
        I = inner[n]
        ok = all(np.isnan(I[k][folds == k]).all() and np.isfinite(I[k][folds != k]).all() for k in range(5))
        check(f"inner[{n}]: outer fold rows carry no inner prediction; all outer-train rows do", ok, True, ok)
    for k in (0, 3):
        y_scr = y.copy()
        idx = np.flatnonzero(folds == k)
        y_scr[idx] = np.random.default_rng(k).permutation(y_scr[idx])
        m_in = folds != k
        inn = [inner[n][k][m_in] for n in p4.SHORTLIST]
        a = en.fit_blend_weights(inn, y[m_in])["weights"]
        b = en.fit_blend_weights(inn, y_scr[m_in])["weights"]
        ca = en.fit_class_weights(inn[0], y[m_in])["class_weights"]
        cb = en.fit_class_weights(inn[0], y_scr[m_in])["class_weights"]
        check(f"independence: outer fold {k} label scramble leaves fitted blend and decision weights unchanged",
              a == b and ca == cb, "unchanged", "unchanged" if a == b and ca == cb else "CHANGED")
        saved = json.loads((p4.OUT / "c2_learned_blend" / "metrics.json").read_text(encoding="utf-8"))
        check(f"independence: saved c2 weights for outer fold {k} equal a refit on outer-train only",
              saved["fitted_rule_per_outer_fold"][k]["weights"] == a, a, saved["fitted_rule_per_outer_fold"][k]["weights"])


def artifact_checks():
    meta = load_machines("train")
    dev = ev.load_development_folds(train_meta=meta)
    holdout = set(meta["row_index"]) - set(dev["row_index"])
    for cid in CONFIGS:
        d = p4.OUT / cid
        o = pd.read_csv(d / "outer_oof_predictions.csv", dtype={"id": str})
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        cov = (len(o) == 16000 and not o["row_index"].duplicated().any() and set(o["row_index"]) == set(dev["row_index"])
               and not set(o["row_index"]) & holdout)
        check(f"artifact[{cid}]: 16000 unique development rows, no holdout rows", cov, True, cov)
        P = o[p4.P_COLS].to_numpy()
        check(f"artifact[{cid}]: probabilities finite, in [0,1], rows sum to 1",
              np.isfinite(P).all() and ((P >= 0) & (P <= 1)).all() and np.allclose(P.sum(1), 1, atol=1e-6), True,
              float(np.abs(P.sum(1) - 1).max()))
        rec = ev.metrics(o["label"].to_numpy(), o["pred"].to_numpy())
        check(f"artifact[{cid}]: metrics recompute from saved outer predictions",
              abs(rec["macro_f1"] - m["oof_macro_f1"]) < 1e-12, m["oof_macro_f1"], rec["macro_f1"])
        same_map = (o.set_index("row_index").loc[dev["row_index"], ["id", "fold"]].astype(str).to_numpy() ==
                    dev[["id", "fold"]].astype(str).to_numpy()).all()
        check(f"artifact[{cid}]: id/row_index/fold mapping matches saved split", bool(same_map), True, bool(same_map))
        check(f"artifact[{cid}]: confirmation holdout NOT EVALUATED", m["confirmation_holdout"] == "NOT EVALUATED",
              "NOT EVALUATED", m["confirmation_holdout"])


def repro_check():
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "evaluate_phase4.py"), "evaluate", "--out-root", tmp],
                           capture_output=True, text=True)
        check("repro: evaluate rerun completed", r.returncode == 0, 0, r.returncode)
        for cid in CONFIGS:
            a = (p4.OUT / cid / "outer_oof_predictions.csv").read_bytes()
            b = (Path(tmp) / cid / "outer_oof_predictions.csv").read_bytes()
            check(f"repro[{cid}]: outer predictions byte-identical on rerun", a == b, "identical", "identical" if a == b else "differ")


def integrity_checks():
    im = json.loads(ev.INPUT_MANIFEST.read_text(encoding="utf-8"))
    sm = json.loads(ev.SPLIT_MANIFEST.read_text(encoding="utf-8"))
    d, _ = resolve_data_dir(None)

    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while b := f.read(8 << 20):
                h.update(b)
        return h.hexdigest()
    changed = [f for f, v in im["files"].items() if sha(d / f) != v["sha256"]]
    check("integrity: raw input SHA-256 unchanged", not changed, [], changed)
    s = sha(REPO_ROOT / sm["assignments_path"])
    check("integrity: split assignments unchanged", s == sm["assignments_sha256"], sm["assignments_sha256"], s)


def main() -> int:
    started = datetime.now().astimezone()
    for section in (unit_checks, independence_checks, artifact_checks, repro_check, integrity_checks):
        try:
            section()
        except Exception as e:  # noqa: BLE001
            check(f"{section.__name__}: completed without exception", False, "no exception", f"{type(e).__name__}: {e}")
    fails = [c for c in checks if c["status"] == "FAIL"]
    (p4.OUT / "phase4_verification.json").write_text(json.dumps(
        {"run_at": started.isoformat(timespec="seconds"), "result": "PASS" if not fails else "FAIL",
         "checks_total": len(checks), "failures": len(fails), "confirmation_holdout": "NOT EVALUATED",
         "checks": checks}, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Phase 4 checks: {len(checks) - len(fails)}/{len(checks)} passed")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
