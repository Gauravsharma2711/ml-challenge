#!/usr/bin/env python
"""Phase 3 verification: feature-family correctness on known signals, bounds, finiteness on real
data, leakage independence, experiment artifacts, raw/split integrity.

    .venv/Scripts/python.exe scripts/verify_phase3.py [--units-only]

Writes reports/phase03/phase3_verification.json (unless --units-only). Exit 0 only if all checks pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from factory_doctor import bearing_envelope as be  # noqa: E402
from factory_doctor import evaluation as ev  # noqa: E402
from factory_doctor import features as fx  # noqa: E402
from factory_doctor import order_spectrum as os_  # noqa: E402
from factory_doctor import time_shape as ts  # noqa: E402
from factory_doctor.data import NON_FEATURE_COLUMNS, Dataset, load_bearings, load_dataset  # noqa: E402
from factory_doctor.paths import resolve_data_dir  # noqa: E402

checks: list[dict] = []
T = np.arange(2048) / 2048.0


def check(name, ok, expected=None, observed=None):
    checks.append({"check": name, "status": "PASS" if ok else "FAIL", "expected": expected, "observed": observed})
    print(f"{'PASS' if ok else 'FAIL'} {name}" + ("" if ok else f": expected={expected!r} observed={observed!r}"))


def raises(name, fn, needle):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return check(name, needle in str(e), needle, str(e)[:150])
    check(name, False, "error", "no error")


def unit_checks():
    names = os_.feature_names()
    col = {n: i for i, n in enumerate(names)}
    # 1X sine of amplitude 0.3 g at a non-integer frequency (1530 rpm -> 25.5 Hz) + 2X at 0.1 g
    rpm = np.array([1530.0])
    x = (0.3 * np.sin(2 * np.pi * 25.5 * T) + 0.1 * np.sin(2 * np.pi * 51.0 * T)).astype(np.float32)[None]
    f = os_.compute(x, rpm)[0]
    check("order: 1X amplitude of a 0.3 g tone at non-integer 25.5 Hz within Hann scalloping (0.25-0.31)",
          0.25 <= f[col["os_amp_o1x"]] <= 0.31, [0.25, 0.31], float(f[col["os_amp_o1x"]]))
    check("order: on-bin 2X (51 Hz) amplitude 0.1 g within 2%", abs(f[col["os_amp_o2x"]] - 0.1) < 0.002, 0.1,
          float(f[col["os_amp_o2x"]]))
    check("order: 2X/1X ratio reflects 0.1/0.3 (0.30-0.40)", 0.30 <= f[col["os_ratio_2x_1x"]] <= 0.40, [0.30, 0.40],
          float(f[col["os_ratio_2x_1x"]]))
    check("order: absent 5X near zero", f[col["os_amp_o5x"]] < 0.01, "< 0.01", float(f[col["os_amp_o5x"]]))
    check("order: 2X-to-hum distance = |51 - 50| = 1 Hz", abs(f[col["os_d2x_hum_hz"]] - 1.0) < 1e-9, 1.0,
          float(f[col["os_d2x_hum_hz"]]))
    dc = np.full((1, 2048), 0.5, dtype=np.float32)
    fdc = os_.compute(dc, np.array([1500.0]))[0]
    check("order: pure DC offset gives no order amplitude (mean removed; DC bin excluded)",
          float(np.max(fdc[:13])) < 1e-6, "< 1e-6", float(np.max(fdc[:13])))
    nyq = np.cos(np.pi * np.arange(2048)).astype(np.float32)[None]          # Nyquist tone
    A = os_.amplitude_spectrum(nyq, "boxcar", remove_mean=False)
    check("order: Nyquist bin not doubled (unit Nyquist tone reads 1.0 with boxcar)", abs(A[0, 1024] - 1.0) < 1e-5, 1.0,
          float(A[0, 1024]))
    raises("order: window beyond Nyquist raises instead of reading wrong bins",
           lambda: os_.peak_in_windows(A, np.array([1030.0]), 0.01, 1.0), "outside")
    raises("order: window touching DC raises", lambda: os_.peak_in_windows(A, np.array([0.4]), 0.01, 1.0), "outside")
    check("order: all features finite on a noise row", np.isfinite(os_.compute(
        np.random.default_rng(0).normal(0, 0.05, (1, 2048)).astype(np.float32), np.array([900.0]))).all(), True, "finite")

    # Envelope: 700 Hz bursts repeating at BPFO
    bear = {"rpm": np.array([1800.0]), "bpfo_order": np.array([3.585]), "bpfi_order": np.array([5.415]),
            "bsf_order": np.array([2.357]), "ftf_order": np.array([0.398])}
    bpfo = 3.585 * 30.0
    impulses = np.zeros(2048)
    for k in np.arange(0, 1.0, 1.0 / bpfo):
        i = int(round(k * 2048))
        n = np.arange(2048 - i)
        impulses[i:] += np.exp(-n / 2048 * 600.0) * np.sin(2 * np.pi * 700 * n / 2048)
    rng = np.random.default_rng(1)
    xb = (0.2 * impulses + rng.normal(0, 0.02, 2048)).astype(np.float32)[None]
    xn = rng.normal(0, 0.02, (1, 2048)).astype(np.float32)
    bn = be.feature_names()
    fb, fn = be.compute(xb, bear)[0], be.compute(xn, bear)[0]
    i_bpfo, i_bpfi = bn.index("be_bpfo_snr"), bn.index("be_bpfi_snr")
    check("envelope: synthetic BPFO bursts give BPFO SNR > 5 and > 3x BPFI SNR",
          fb[i_bpfo] > 5 and fb[i_bpfo] > 3 * fb[i_bpfi], "> 5 and > 3x bpfi", [float(fb[i_bpfo]), float(fb[i_bpfi])])
    check("envelope: plain noise BPFO SNR < 3", fn[i_bpfo] < 3, "< 3", float(fn[i_bpfo]))
    sos = be.filter_sos()
    from scipy.signal import sosfreqz
    w, h = sosfreqz(sos, worN=[100, 400, 700, 1000, 1020], fs=2048)
    g = np.abs(h)
    check("envelope: band-pass gain ~1 at 700 Hz, about -3 dB at edges, < 0.01 at 100 Hz",
          abs(g[2] - 1) < 0.01 and 0.6 < g[1] < 0.8 and 0.6 < g[3] < 0.8 and g[0] < 0.01,
          "700:1, 400/1000:~0.707, 100:<0.01", g.round(4).tolist())
    raises("envelope: invalid band rejected", lambda: be.filter_sos({"band_hz": [400, 1100]}), "must satisfy")
    b = load_bearings()
    top = be.max_target_hz(3613.0, b)
    check("envelope: highest target (incl. tolerance) at max train/test rpm stays below 1023 Hz", top < 1023,
          "< 1023", round(top, 1))

    # Time shape
    sq = np.clip(np.sin(2 * np.pi * 10 * T) * 2, -1, 1).astype(np.float32)[None]   # clipped sine
    s = ts.compute(sq)[0]
    sn = ts.compute(np.sin(2 * np.pi * 10 * T).astype(np.float32)[None])[0]
    tn = ts.feature_names()
    check("time_shape: clipped sine has larger clip fraction than a pure sine", s[tn.index("ts_clip_fraction")] >
          sn[tn.index("ts_clip_fraction")] + 0.2, "clip >> sine", [float(s[3]), float(sn[3])])
    lop = (np.sin(2 * np.pi * 10 * T) + 0.6 * np.maximum(np.sin(2 * np.pi * 10 * T), 0)).astype(np.float32)[None]
    check("time_shape: lopsided waveform has |asymmetry| > pure sine", abs(ts.compute(lop)[0][1]) > abs(sn[1]) + 0.05,
          "larger", [float(ts.compute(lop)[0][1]), float(sn[1])])
    raises("composite: unknown family rejected",
           lambda: fx.feature_names_for({"set": "composite", "variant": "v2_true_rms", "families": ["nope"]}), "unknown")


def data_checks(cfgs: list[str]):
    ds = load_dataset("train")
    for cfg_path in cfgs:
        cfg = json.loads((REPO_ROOT / cfg_path).read_text(encoding="utf-8"))
        names = fx.feature_names_for(cfg["features"])
        feats = fx.build_features(ds, cfg["features"])
        check(f"data[{cfg['name']}]: {len(names)} finite float64 features, original row order",
              list(feats.columns) == names and np.isfinite(feats.to_numpy()).all() and
              np.array_equal(feats.index.to_numpy(), np.arange(len(ds.meta))), len(names), feats.shape[1])
        check(f"data[{cfg['name']}]: no id/row_index/label/split predictors", not set(names) & NON_FEATURE_COLUMNS,
              [], sorted(set(names) & NON_FEATURE_COLUMNS))
    # label/ID independence for the richest set
    cfg = json.loads((REPO_ROOT / cfgs[-1]).read_text(encoding="utf-8"))
    sub = ds.meta.drop(columns=["label"]).copy()
    sub["id"] = sub["id"].sample(frac=1.0, random_state=3).to_numpy()
    a = fx.build_features(ds, cfg["features"])
    b = fx.build_features(Dataset(sub, ds.signals), cfg["features"])
    check(f"independence[{cfg['name']}]: identical features without labels and with scrambled ids", a.equals(b),
          "identical", "ok")
    c = fx.build_features(ds, cfg["features"] | {"batch_rows": 613})
    check(f"independence[{cfg['name']}]: batch size 613 vs 1000 identical", a.equals(c), "identical", "ok")
    test = load_dataset("test")
    tf = fx.build_features(test, cfg["features"])
    check(f"data[{cfg['name']}]: test features finite too (bounds hold on test rpm)", np.isfinite(tf.to_numpy()).all(),
          True, "finite")


def artifact_checks(run_dirs: list[str]):
    ds = load_dataset("train")
    dev = ev.load_development_folds(train_meta=ds.meta)
    holdout = set(ds.meta["row_index"]) - set(dev["row_index"])
    for d in run_dirs:
        p = REPO_ROOT / d
        oof = pd.read_csv(p / "oof_predictions.csv", dtype={"id": str})
        errs = ev.check_oof(oof, dev, holdout)
        m = json.loads((p / "metrics.json").read_text(encoding="utf-8"))
        rec = ev.summarize(oof, m["folds"])
        check(f"artifact[{p.name}]: OOF coverage/leakage checks", not errs, [], errs)
        check(f"artifact[{p.name}]: metrics recompute from saved OOF", abs(rec["oof_macro_f1"] - m["oof_macro_f1"]) < 1e-12,
              m["oof_macro_f1"], rec["oof_macro_f1"])
        check(f"artifact[{p.name}]: holdout NOT EVALUATED", m["confirmation_holdout"] == "NOT EVALUATED", True,
              m["confirmation_holdout"])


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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--units-only", action="store_true")
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("--runs", nargs="*", default=[])
    args = ap.parse_args()
    started = datetime.now().astimezone()
    sections = [unit_checks] + ([] if args.units_only else
                                [lambda: data_checks(args.configs), lambda: artifact_checks(args.runs), integrity_checks])
    for s in sections:
        try:
            s()
        except Exception as e:  # noqa: BLE001
            check("section completed without exception", False, "no exception", f"{type(e).__name__}: {e}")
    fails = [c for c in checks if c["status"] == "FAIL"]
    if not args.units_only:
        out = {"run_at": started.isoformat(timespec="seconds"), "result": "PASS" if not fails else "FAIL",
               "checks_total": len(checks), "failures": len(fails), "confirmation_holdout": "NOT EVALUATED",
               "configs": args.configs, "runs": args.runs, "checks": checks}
        (REPO_ROOT / "reports" / "phase03").mkdir(parents=True, exist_ok=True)
        (REPO_ROOT / "reports" / "phase03" / "phase3_verification.json").write_text(
            json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Phase 3 checks: {len(checks) - len(fails)}/{len(checks)} passed")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
