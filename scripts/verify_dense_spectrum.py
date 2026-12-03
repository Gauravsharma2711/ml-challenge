#!/usr/bin/env python
"""Feature checks for the dense-spectrum experiment (src/factory_doctor/dense_spectrum.py).

    .venv/Scripts/python.exe scripts/verify_dense_spectrum.py

Known-frequency tones (and the same order at other RPMs), envelope detection and consistency with the verified
bearing_envelope family, band-pass response, frequency-bound failures, finiteness, determinism, batch-size
invariance, signal-row alignment, independence from id/label, stable column order and cache-key sensitivity.
Writes reports/dense_spectrum/feature_verification.json.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
from scipy.signal import sosfreqz  # noqa: E402

from factory_doctor import bearing_envelope as be  # noqa: E402
from factory_doctor import dense_spectrum as dsp  # noqa: E402
from factory_doctor.data import Dataset, get_signals, load_dataset  # noqa: E402
from factory_doctor.order_spectrum import peak_in_windows  # noqa: E402

OUT = REPO_ROOT / "reports" / "dense_spectrum" / "feature_verification.json"
T = np.arange(2048) / 2048
checks: list[dict] = []


def check(name, ok, expected=None, observed=None):
    checks.append({"check": name, "status": "PASS" if ok else "FAIL", "expected": expected, "observed": observed})
    print(f"{'PASS' if ok else 'FAIL'} {name}" + ("" if ok else f": expected={expected!r} observed={observed!r}"))


def amp(v):                       # undo the fixed log1p compression
    return np.expm1(v) * DEFAULT["log_ref_g"]


DEFAULT = dsp._cfg(None)
NAMES = dsp.feature_names()
O_GRID = dsp.grid(DEFAULT["order_grid"])
E_GRID = dsp.grid(DEFAULT["envelope_grid"])
NO = len(O_GRID)


def known_signals():
    for rpm in (900.0, 1800.0, 3000.0):           # order 2 lands on bins 30, 60 and 100 Hz
        x = (0.5 * np.sin(2 * np.pi * 2 * rpm / 60 * T)).astype(np.float32)
        v = amp(dsp.compute(x[None], np.array([rpm]))[0, :NO])
        at = v[np.isclose(O_GRID, 2.0)][0]
        # Resolution is 1 Hz = 1/shaft order, and a Hann-windowed on-bin tone also occupies bins +-1. So "away from
        # the line" is defined in bins: cells whose enclosing bins are all >= 2 bins from the tone bin.
        f0, s = 2 * rpm / 60, DEFAULT["order_grid"]["step"] / 2
        lo, hi = np.floor((O_GRID - s) * rpm / 60), np.ceil((O_GRID + s) * rpm / 60)
        away = (hi <= f0 - 2) | (lo >= f0 + 2)
        far = v[away].max()
        check(f"order tone: 0.5 g at order 2, rpm {rpm:.0f} -> cell 2.00 reads 0.5 g within 2%", abs(at - 0.5) < 0.01,
              0.5, round(float(at), 4))
        check(f"order tone: rpm {rpm:.0f}, cells whose bins are >= 2 bins from the line stay < 5% of it", far < 0.025,
              "< 0.025", round(float(far), 5))
    rpm = 1500.0                                   # 1X 25 Hz, 3X 75 Hz, 5.5X 137.5 Hz (half-bin line)
    x = (0.3 * np.sin(2 * np.pi * 25 * T) + 0.2 * np.sin(2 * np.pi * 75 * T) + 0.1 * np.sin(2 * np.pi * 137.5 * T))
    v = amp(dsp.compute(x.astype(np.float32)[None], np.array([rpm]))[0, :NO])
    got = [float(v[np.isclose(O_GRID, o)][0]) for o in (1.0, 3.0, 5.5)]
    check("order tones 1X/3X/5.5X at rpm 1500 read 0.3/0.2/(0.1 x Hann half-bin scalloping 0.85)",
          abs(got[0] - 0.3) < 0.006 and abs(got[1] - 0.2) < 0.004 and 0.08 < got[2] < 0.09, [0.3, 0.2, 0.085],
          [round(g, 4) for g in got])
    shaft = 25.0
    bpfo = 3.585 * shaft
    xam = ((1 + 0.5 * np.sin(2 * np.pi * bpfo * T)) * np.sin(2 * np.pi * 700 * T)).astype(np.float32)
    e = amp(dsp.compute(xam[None], np.array([shaft * 60]))[0, NO:])
    peak_order = float(E_GRID[np.argmax(e)])
    check("envelope: 700 Hz carrier modulated at BPFO (order 3.585) peaks within 0.05 order of 3.585",
          abs(peak_order - 3.585) <= 0.05 + 1e-9, 3.585, peak_order)
    w, h = sosfreqz(be.filter_sos(), worN=[300, 400, 700, 1000], fs=2048)
    g2 = [round(float(abs(v_) ** 2), 3) for v_ in h]
    check("band-pass (forward-backward) power gain 0.5 at 400/1000 Hz, 1 at 700 Hz, < 0.06 at 300 Hz",
          g2[0] < 0.06 and abs(g2[1] - 0.5) < 0.01 and abs(g2[2] - 1) < 0.01 and abs(g2[3] - 0.5) < 0.01,
          [0.05, 0.5, 1.0, 0.5], g2)
    x = np.zeros((1, 2048), np.float32) + np.float32(0.01) * np.sin(2 * np.pi * 30 * T).astype(np.float32)
    for rpm in (4000.0, 200.0):
        try:
            dsp.compute(x, np.array([rpm]))
            ok = False
        except ValueError:
            ok = True
        check(f"frequency bounds: rpm {rpm:.0f} (grid leaves 1-1023 Hz) raises instead of padding", ok)
    try:
        dsp.compute(x.astype(np.float64), np.array([1500.0]))
        ok = False
    except ValueError:
        ok = True
    check("non-float32 batch is rejected", ok)


def real_data():
    ds = load_dataset("train")
    rows = np.arange(2000)
    sub = Dataset(meta=ds.meta[ds.meta["row_index"].isin(rows)].reset_index(drop=True), signals=ds.signals[:2000])
    a = dsp.build(sub, batch_rows=1000)
    b = dsp.build(sub, batch_rows=137)
    c = dsp.build(sub, batch_rows=2000)
    check("batch-size invariance (1000 / 137 / 2000 rows per batch)", np.array_equal(a.to_numpy(), b.to_numpy())
          and np.array_equal(a.to_numpy(), c.to_numpy()))
    check("determinism: identical on a second extraction", np.array_equal(a.to_numpy(), dsp.build(sub).to_numpy()))
    check("finite outputs on 2,000 real rows", bool(np.isfinite(a.to_numpy()).all()))
    check("column order equals feature_names() (552 = 316 order + 236 envelope)", list(a.columns) == NAMES
          and len(NAMES) == 552 and NO == 316)
    check("index is the original row_index 0..1999", np.array_equal(a.index.to_numpy(), rows))
    r = 1234
    one = dsp.compute(get_signals(ds.signals, [r]), ds.meta.set_index("row_index").loc[[r], "rpm"].to_numpy())
    check("row alignment: row 1234 from its own signal row equals the batch result", np.array_equal(one[0], a.loc[r].to_numpy()))
    m2 = sub.meta.copy()
    m2["id"] = np.random.default_rng(0).permutation(m2["id"].to_numpy())
    m2 = m2.drop(columns=["label"])
    check("independence: permuted ids and removed labels give identical features",
          np.array_equal(dsp.build(Dataset(meta=m2, signals=sub.signals)).to_numpy(), a.to_numpy()))
    check("no identifier/label/fold/row_index column among predictors",
          not {"id", "label", "fold", "row_index", "partition"} & set(NAMES))
    X = get_signals(ds.signals, rows[:200])
    meta = ds.meta.set_index("row_index").loc[rows[:200]]
    bem = {k: meta[k].to_numpy(dtype=np.float64) for k in ("rpm", "bpfo_order", "bpfi_order", "bsf_order", "ftf_order")}
    ref = be.compute(X, bem)[:, be.feature_names().index("be_shaft_1x")]
    mine = peak_in_windows(dsp.envelope_spectrum(X), bem["rpm"] / 60, be.DEFAULTS["rel_tol"], be.DEFAULTS["min_tol_hz"])
    check("envelope spectrum is the verified bearing_envelope one (be_shaft_1x reproduced on 200 rows)",
          np.allclose(ref, mine, rtol=0, atol=1e-12), 0, float(np.abs(ref - mine).max()))
    k0 = dsp.cache_key("m", "train")
    check("cache key changes with grid, representation set and split",
          len({k0, dsp.cache_key("m", "train", {"order_grid": {"start": 0.25, "stop": 16.0, "step": 0.1}}),
               dsp.cache_key("m", "train", {"representations": ["order"]}), dsp.cache_key("m", "test")}) == 4)
    check("cache key is bound to the source version (dense_spectrum, order_spectrum, bearing_envelope)",
          len(dsp._source_sha256()) == 64)
    rng_tr = (ds.meta["rpm"].min(), ds.meta["rpm"].max())
    te = load_dataset("test").meta["rpm"]
    lo = min(rng_tr[0], te.min()) / 60
    hi = max(rng_tr[1], te.max()) / 60
    ok = all(np.floor((g[0] - s["step"] / 2) * lo) >= 1 and np.ceil((g[-1] + s["step"] / 2) * hi) <= 1023
             for g, s in ((O_GRID, DEFAULT["order_grid"]), (E_GRID, DEFAULT["envelope_grid"])))
    check("default grids lie inside 1-1023 Hz for every supplied train and test rpm", bool(ok),
          "inside", {"rpm_min": float(lo * 60), "rpm_max": float(hi * 60)})


def main() -> int:
    started = datetime.now().astimezone()
    for fn in (known_signals, real_data):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            check(f"{fn.__name__}: completed without exception", False, "no exception", f"{type(e).__name__}: {e}")
    fails = [c for c in checks if c["status"] == "FAIL"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"run_at": started.isoformat(timespec="seconds"), "result": "FAIL" if fails else "PASS",
                               "checks_total": len(checks), "failures": len(fails), "checks": checks},
                              indent=2, default=str) + "\n", encoding="utf-8")
    print(f"dense-spectrum feature checks: {len(checks) - len(fails)}/{len(checks)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
