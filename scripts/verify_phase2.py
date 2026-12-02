#!/usr/bin/env python
"""Phase 2 verification: features, failure handling, OOF artifacts, reproducibility, submission validator.

    .venv/Scripts/python.exe scripts/verify_phase2.py [--data-dir PATH] [--repro-config configs/baseline_v2.json]

Writes reports/phase02/phase2_verification.json. Exit 0 only if every check passes.
Only the notebook's feature-function *definition* is executed (for an equivalence check);
no notebook training cell is run. Nothing is fit here except the reproducibility rerun of
the selected baseline on the same development folds (via scripts/evaluate_baseline.py).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from factory_doctor import evaluation as ev  # noqa: E402
from factory_doctor import features as fx  # noqa: E402
from factory_doctor.data import CLASS_ORDER, NON_FEATURE_COLUMNS, Dataset, load_dataset, load_machines  # noqa: E402
from factory_doctor.paths import resolve_data_dir  # noqa: E402
from factory_doctor.submission import validate_submission  # noqa: E402

checks: list[dict] = []


def check(name, ok, expected=None, observed=None):
    checks.append({"check": name, "status": "PASS" if ok else "FAIL", "expected": expected, "observed": observed})
    print(f"{'PASS' if ok else 'FAIL'} {name}" + ("" if ok else f": expected={expected!r} observed={observed!r}"))
    return ok


def raises(name, fn, exc_type, needle=""):
    try:
        fn()
    except exc_type as e:
        return check(name, needle in str(e), f"{exc_type.__name__} containing {needle!r}", str(e)[:160])
    except Exception as e:  # noqa: BLE001
        return check(name, False, exc_type.__name__, f"{type(e).__name__}: {e}"[:160])
    return check(name, False, exc_type.__name__, "no error")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- formulas
def formula_checks():
    n = 2048
    t = np.arange(n) / 2048
    const = np.full((1, n), 2.0, dtype=np.float32)
    v1 = fx.signal_features(const, "v1_std").iloc[0]
    v2 = fx.signal_features(const, "v2_true_rms").iloc[0]
    check("formula: constant 2.0 -> v1 rms (std) = 0", v1["rms"] == 0.0, 0.0, float(v1["rms"]))
    check("formula: constant 2.0 -> v1 crest = peak/0 is undefined (inf)", np.isinf(v1["crest"]), "inf", float(v1["crest"]))
    check("formula: constant 2.0 -> v2 true RMS = 2", abs(v2["rms"] - 2.0) < 1e-6, 2.0, float(v2["rms"]))
    check("formula: constant 2.0 -> v2 crest = 1", abs(v2["crest"] - 1.0) < 1e-6, 1.0, float(v2["crest"]))

    sine = np.sin(2 * np.pi * 16 * t).astype(np.float32)[None, :]      # integer cycles; a sample hits the peak
    s1, s2 = fx.signal_features(sine, "v1_std").iloc[0], fx.signal_features(sine, "v2_true_rms").iloc[0]
    check("formula: unit sine -> v2 RMS = 1/sqrt(2)", abs(s2["rms"] - 2 ** -0.5) < 1e-5, 2 ** -0.5, float(s2["rms"]))
    check("formula: unit sine -> v2 crest = sqrt(2)", abs(s2["crest"] - 2 ** 0.5) < 1e-4, 2 ** 0.5, float(s2["crest"]))
    check("formula: zero-mean sine -> v1 and v2 rms agree", abs(s1["rms"] - s2["rms"]) < 1e-6, "equal",
          float(s1["rms"] - s2["rms"]))
    offset = (sine + 0.5).astype(np.float32)
    o1, o2 = fx.signal_features(offset, "v1_std").iloc[0], fx.signal_features(offset, "v2_true_rms").iloc[0]
    check("formula: sine + 0.5 offset -> v2 RMS = sqrt(0.5 + 0.25), v1 unchanged",
          abs(o2["rms"] - 0.75 ** 0.5) < 1e-5 and abs(o1["rms"] - s1["rms"]) < 1e-5,
          [0.75 ** 0.5, float(s1["rms"])], [float(o2["rms"]), float(o1["rms"])])
    tone = np.sin(2 * np.pi * 30 * t).astype(np.float32)[None, :]
    b = fx.signal_features(tone, "v1_std").iloc[0]
    check("formula: 30 Hz unit tone -> band_0_50 = log(1024^2 + 1e-9)", abs(b["band_0_50"] - np.log(1024.0 ** 2)) < 1e-3,
          float(np.log(1024.0 ** 2)), float(b["band_0_50"]))
    check("formula: 30 Hz unit tone -> other bands near log(1e-9) floor", b[fx.BAND_COLUMNS[1:]].max() < -5, "< -5",
          float(b[fx.BAND_COLUMNS[1:]].max()))
    zero = np.zeros((1, n), dtype=np.float32)
    z = fx.signal_features(zero, "v2_true_rms").iloc[0]
    check("formula: all-zero signal -> v2 crest 0/0 is NaN (guarded at extract)", np.isnan(z["crest"]), "nan", float(z["crest"]))
    raises("formula: float16 batch rejected (must cast to float32)",
           lambda: fx.signal_features(const.astype(np.float16), "v1_std"), fx.FeatureError, "float32")

    meta = pd.DataFrame({"row_index": [0, 1], "id": ["A", "B"], "rpm": [1500.0, 1500.0], "load_pct": [50.0, 50.0],
                         "power_kw": [5.0, 5.0], "age_years": [1.0, 1.0], "temperature_c": [40.0, 40.0],
                         "sensor_mount": ["motor_base", "bearing_housing"], "machine_type": ["fan", "pump"]})
    sig = np.vstack([np.full(n, 0.3), np.sin(2 * np.pi * 16 * t)]).astype(np.float16)
    raises("extract: constant signal under v1 fails clearly (non-finite crest/kurtosis)",
           lambda: fx.extract(Dataset(meta, sig), "v1_std"), fx.FeatureError, "non-finite")
    raises("extract: missing metadata column fails clearly",
           lambda: fx.extract(Dataset(meta.drop(columns=["rpm"]), sig[[1, 1]]), "v1_std"), fx.FeatureError,
           "missing required metadata columns")


# ----------------------------------------------------------------------------- real data features
def notebook_simple_features():
    """Compile only BANDS + simple_features from the notebook source (no other cell code)."""
    d, _ = resolve_data_dir(None)
    nb = json.loads((d / "starter_notebook.ipynb").read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        if cell["cell_type"] == "code" and "def simple_features" in src:
            tree = ast.parse(src)
            keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == "simple_features") or
                    (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "BANDS" for t in n.targets))]
            ns = {"np": np, "pd": pd, "stats": stats}
            exec(compile(ast.Module(body=keep, type_ignores=[]), "starter_notebook[simple_features]", "exec"), ns)
            return ns["simple_features"]
    raise RuntimeError("simple_features not found in notebook")


def feature_checks(data_dir, manifest_hash):
    ds = load_dataset("train", data_dir)
    v1 = fx.extract(ds, "v1_std")
    v2 = fx.extract(ds, "v2_true_rms")
    check("features: 22 columns in documented order", list(v1.columns) == fx.FEATURE_COLUMNS and len(v1.columns) == 22,
          22, len(v1.columns))
    check("features: no id/row_index/label/split columns", not set(v1.columns) & NON_FEATURE_COLUMNS, [],
          sorted(set(v1.columns) & NON_FEATURE_COLUMNS))
    check("features: all float64 and finite (v1, v2)", all(str(t) == "float64" for t in v1.dtypes) and
          np.isfinite(v1.to_numpy()).all() and np.isfinite(v2.to_numpy()).all(), "float64 finite", "ok")
    check("features: indexed by original row_index", np.array_equal(v1.index.to_numpy(), np.arange(len(v1))), "0..n-1", "ok")

    # Faithfulness to the notebook (whole-array computation, as in the notebook)
    simple_features = notebook_simple_features()
    X = np.asarray(ds.signals, dtype=np.float32)
    train_df = load_machines("train", data_dir).drop(columns=["row_index"])
    nbf = simple_features(X, train_df)
    del X
    check("faithful: notebook feature names/order == baseline_v1", list(nbf.columns) == fx.FEATURE_COLUMNS,
          fx.FEATURE_COLUMNS, list(nbf.columns))
    diff = np.abs(nbf.to_numpy(dtype=np.float64) - v1.to_numpy())
    check("faithful: batched baseline_v1 == notebook simple_features (all 20000 rows)", float(diff.max()) == 0.0,
          0.0, float(diff.max()))

    # v2 differs only in rms and crest
    same = [c for c in fx.FEATURE_COLUMNS if c not in ("rms", "crest")]
    check("v2: all columns except rms/crest identical to v1", np.array_equal(v1[same].to_numpy(), v2[same].to_numpy()),
          "identical", "ok")
    check("v2: rms and crest differ from v1", not np.array_equal(v1[["rms", "crest"]].to_numpy(), v2[["rms", "crest"]].to_numpy()),
          "differ", "differ")
    check("v2: true RMS >= std for every row", bool((v2["rms"] >= v1["rms"] - 1e-6).all()), True,
          int((v2["rms"] < v1["rms"] - 1e-6).sum()))

    # Label/ID independence: drop labels, scramble ids -> identical features
    meta2 = ds.meta.drop(columns=["label"]).copy()
    meta2["id"] = meta2["id"].sample(frac=1.0, random_state=1).to_numpy()
    v1b = fx.extract(Dataset(meta2, ds.signals), "v1_std")
    check("independence: features identical without labels and with scrambled ids", v1.equals(v1b), "identical", "ok")

    # Batch size does not change results
    v1c = fx.extract(ds, "v1_std", batch_rows=777)
    check("features: batch size 777 vs 1000 identical", v1.equals(v1c), "identical", "ok")

    # Stale / mismatched cache detection
    with tempfile.TemporaryDirectory() as tmp:
        orig = fx.CACHE_DIR
        fx.CACHE_DIR = Path(tmp)
        try:
            cfg = {"set": "baseline", "variant": "v1_std", "batch_rows": 1000}
            key = fx.cache_key(manifest_hash, "train", cfg)
            np.savez(Path(tmp) / f"train_{key[:24]}.npz", X=v1.to_numpy(), row_index=v1.index.to_numpy(),
                     columns=np.array(fx.FEATURE_COLUMNS), key=np.array("0" * 64))
            raises("cache: stale cache (embedded key mismatch) fails clearly",
                   lambda: fx.load_or_extract(ds, "train", cfg, manifest_hash), fx.FeatureError, "stale")
            check("cache: key changes with manifest hash, variant and code version",
                  len({fx.cache_key(manifest_hash, "train", cfg), fx.cache_key("x" * 64, "train", cfg),
                       fx.cache_key(manifest_hash, "train", cfg | {"variant": "v2_true_rms"})}) == 3, 3, "distinct")
        finally:
            fx.CACHE_DIR = orig
    return ds


# ----------------------------------------------------------------------------- evaluation guards
def guard_checks(ds):
    split_manifest = json.loads(ev.SPLIT_MANIFEST.read_text(encoding="utf-8"))
    path = REPO_ROOT / split_manifest["assignments_path"]
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "assign.csv"
        raw = path.read_bytes().replace(b"FD3240032,0,development,0", b"FD3240032,0,development,1", 1)
        bad.write_bytes(raw)
        raises("guard: modified split assignments rejected", lambda: ev.load_development_folds(bad, ds.meta),
               ev.EvaluationError, "checksum")
        fake_manifest = Path(tmp) / "input_manifest.json"
        fake_manifest.write_text(json.dumps({"manifest_hash": "0" * 64}), encoding="utf-8")
        orig = ev.INPUT_MANIFEST
        ev.INPUT_MANIFEST = fake_manifest
        try:
            raises("guard: mismatched input manifest rejected", lambda: ev.load_development_folds(None, ds.meta),
                   ev.EvaluationError, "different input manifest")
        finally:
            ev.INPUT_MANIFEST = orig
        cfg = json.loads((REPO_ROOT / "configs" / "baseline_v1.json").read_text(encoding="utf-8"))
        cfg["split_hash"] = "0" * 64
        bad_cfg = Path(tmp) / "bad_cfg.json"
        bad_cfg.write_text(json.dumps(cfg), encoding="utf-8")
        r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "evaluate_baseline.py"), "--config", str(bad_cfg),
                            "--out-dir", str(Path(tmp) / "out")], capture_output=True, text=True)
        check("guard: config with wrong split_hash refused", r.returncode != 0 and "split_hash" in (r.stderr + r.stdout),
              "nonzero exit mentioning split_hash", f"exit {r.returncode}")
    dev = ev.load_development_folds(train_meta=ds.meta)
    check("guard: development folds = 16000 rows, 5 x 3200", len(dev) == 16000 and
          set(dev["fold"].value_counts()) == {3200}, 16000, len(dev))
    return dev


# ----------------------------------------------------------------------------- OOF artifacts
def oof_checks(ds, dev):
    holdout = set(ds.meta["row_index"]) - set(dev["row_index"])
    for name in ("majority_reference", "baseline_v1", "baseline_v2"):
        d = REPO_ROOT / "reports" / "phase02" / name
        oof = pd.read_csv(d / "oof_predictions.csv", dtype={"id": str})
        cols = ["id", "row_index", "fold", "label", "pred"] + [f"p_{c}" for c in CLASS_ORDER]
        check(f"oof[{name}]: columns and probability class order", list(oof.columns) == cols, cols, list(oof.columns))
        errs = ev.check_oof(oof, dev, holdout)
        check(f"oof[{name}]: shape, finite, row sums, coverage, no holdout rows", not errs, [], errs)
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        recomputed = ev.summarize(oof, m["folds"])
        check(f"oof[{name}]: saved metrics recompute from saved OOF file",
              abs(recomputed["oof_macro_f1"] - m["oof_macro_f1"]) < 1e-12 and
              abs(recomputed["oof_accuracy"] - m["oof_accuracy"]) < 1e-12,
              m["oof_macro_f1"], recomputed["oof_macro_f1"])
        same_fold = (oof.set_index("row_index").loc[dev["row_index"], "fold"].to_numpy() == dev["fold"].to_numpy()).all()
        check(f"oof[{name}]: fold per row matches saved split", bool(same_fold), True, bool(same_fold))
        check(f"oof[{name}]: confirmation holdout NOT EVALUATED", m["confirmation_holdout"] == "NOT EVALUATED",
              "NOT EVALUATED", m["confirmation_holdout"])


def repro_check(repro_config: str):
    name = json.loads((REPO_ROOT / repro_config).read_text(encoding="utf-8"))["name"]
    first = REPO_ROOT / "reports" / "phase02" / name
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "evaluate_baseline.py"), "--config",
                            str(REPO_ROOT / repro_config), "--out-dir", tmp, "--no-cache"], capture_output=True, text=True)
        check(f"repro[{name}]: rerun completed", r.returncode == 0, 0, r.returncode)
        if r.returncode:
            print(r.stdout, r.stderr)
            return {}
        a = pd.read_csv(first / "oof_predictions.csv", dtype={"id": str})
        b = pd.read_csv(Path(tmp) / "oof_predictions.csv", dtype={"id": str})
        pcols = [f"p_{c}" for c in CLASS_ORDER]
        same_pred = bool((a["pred"] == b["pred"]).all() and (a["row_index"] == b["row_index"]).all())
        max_p = float(np.abs(a[pcols].to_numpy() - b[pcols].to_numpy()).max())
        ma = json.loads((first / "metrics.json").read_text(encoding="utf-8"))
        mb = json.loads((Path(tmp) / "metrics.json").read_text(encoding="utf-8"))
        check(f"repro[{name}]: identical predicted labels for all 16000 rows", same_pred, True, same_pred)
        check(f"repro[{name}]: probabilities identical (as saved, 8 significant digits)", max_p == 0.0, 0.0, max_p)
        check(f"repro[{name}]: identical OOF macro-F1 / accuracy / fold scores",
              ma["oof_macro_f1"] == mb["oof_macro_f1"] and ma["oof_accuracy"] == mb["oof_accuracy"] and
              [f["macro_f1"] for f in ma["folds"]] == [f["macro_f1"] for f in mb["folds"]],
              [ma["oof_macro_f1"], ma["oof_accuracy"]], [mb["oof_macro_f1"], mb["oof_accuracy"]])
        check(f"repro[{name}]: identical early-stopping iterations per fold",
              [f.get("n_iter") for f in ma["fold_runtime"]] == [f.get("n_iter") for f in mb["fold_runtime"]],
              [f.get("n_iter") for f in ma["fold_runtime"]], [f.get("n_iter") for f in mb["fold_runtime"]])
        return {"config": repro_config, "identical_predictions": same_pred, "max_abs_probability_diff": max_p,
                "oof_macro_f1": [ma["oof_macro_f1"], mb["oof_macro_f1"]],
                "rerun_runtime": mb["runtime"]}


# ----------------------------------------------------------------------------- submission validator
def submission_checks(data_dir):
    d, _ = resolve_data_dir(data_dir)
    test_ids = load_machines("test", data_dir)["id"]
    sample = pd.read_csv(d / "sample_submission.csv", dtype=str, keep_default_na=False)
    check("submission: sample_submission.csv valid (format fixture only, not a scored prediction)",
          validate_submission(d / "sample_submission.csv", test_ids) == [], [], validate_submission(d / "sample_submission.csv", test_ids))
    cases = {
        "duplicate id": (lambda s: s.assign(id=s["id"].where(s.index != 1, s["id"].iloc[0])), "duplicated ids"),
        "invalid label": (lambda s: s.assign(label=s["label"].where(s.index != 5, "broken_bearing")), "invalid labels"),
        "missing rows": (lambda s: s.iloc[:-10], "expected 10000 rows"),
        "extra id": (lambda s: pd.concat([s, pd.DataFrame({"id": ["FX0000000"], "label": ["healthy"]})]), "not in the test set"),
        "wrong column order": (lambda s: s[["label", "id"]], "columns must be exactly"),
        "missing label value": (lambda s: s.assign(label=s["label"].where(s.index != 3, "")), "missing values"),
        "shuffled order": (lambda s: s.sample(frac=1.0, random_state=0), "canonical"),
    }
    with tempfile.TemporaryDirectory() as tmp:
        for case, (mutate, needle) in cases.items():
            p = Path(tmp) / f"{case.replace(' ', '_')}.csv"
            mutate(sample.copy()).to_csv(p, index=False)
            errs = validate_submission(p, test_ids)
            check(f"submission: rejects {case}", bool(errs) and any(needle in e for e in errs), needle, errs[:2])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir")
    ap.add_argument("--repro-config", default="configs/baseline_v2.json")
    args = ap.parse_args()
    started = datetime.now().astimezone()
    input_manifest = json.loads(ev.INPUT_MANIFEST.read_text(encoding="utf-8"))
    split_manifest = json.loads(ev.SPLIT_MANIFEST.read_text(encoding="utf-8"))
    repro = {}
    for section in ("formulas", "features", "guards", "oof", "repro", "submission"):
        try:
            if section == "formulas":
                formula_checks()
            elif section == "features":
                ds = feature_checks(args.data_dir, input_manifest["manifest_hash"])
            elif section == "guards":
                dev = guard_checks(ds)
            elif section == "oof":
                oof_checks(ds, dev)
            elif section == "repro":
                repro = repro_check(args.repro_config)
            else:
                submission_checks(args.data_dir)
        except Exception as e:  # noqa: BLE001
            check(f"{section}: completed without exception", False, "no exception", f"{type(e).__name__}: {e}")

    d, _ = resolve_data_dir(args.data_dir)
    changed = [f for f, v in input_manifest["files"].items() if sha256(d / f) != v["sha256"]]
    check("integrity: raw input SHA-256 unchanged", not changed, [], changed)
    split_sha = sha256(REPO_ROOT / split_manifest["assignments_path"])
    check("integrity: split assignments unchanged", split_sha == split_manifest["assignments_sha256"],
          split_manifest["assignments_sha256"], split_sha)

    failures = [c for c in checks if c["status"] == "FAIL"]
    out = {"run_at": started.isoformat(timespec="seconds"), "result": "PASS" if not failures else "FAIL",
           "checks_total": len(checks), "failures": len(failures), "confirmation_holdout": "NOT EVALUATED",
           "reproducibility": repro, "checks": checks}
    path = REPO_ROOT / "reports" / "phase02" / "phase2_verification.json"
    path.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Phase 2 checks: {len(checks) - len(failures)}/{len(checks)} passed")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
