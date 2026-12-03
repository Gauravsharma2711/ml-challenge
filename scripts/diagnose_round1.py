#!/usr/bin/env python
"""Improvement round 1 error diagnosis (read-only; trains no classifier).

    .venv/Scripts/python.exe scripts/diagnose_round1.py

Uses only the 16,000 development rows: the saved p3-002 5-fold OOF predictions, the cached
p3-002 features, and development signals. Confirmation-holdout rows and test rows are never read
for diagnosis. Writes reports/improvement_r1/error_diagnosis.json.

Every "AUC" below is a single-feature, descriptive separability measure. Normalization
references are cross-fitted on the saved folds (fitted on healthy rows of the other four folds).
They indicate where information may exist; they are not model results.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402
from scipy.signal import butter, hilbert, sosfiltfilt  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from factory_doctor import evaluation as ev  # noqa: E402
from factory_doctor.data import load_dataset  # noqa: E402
from factory_doctor.features import load_or_extract  # noqa: E402
from factory_doctor.order_spectrum import amplitude_spectrum, peak_in_windows  # noqa: E402

OUT = REPO_ROOT / "reports" / "improvement_r1"
RUN = REPO_ROOT / "reports" / "phase03" / "p3-002"
FS = 2048


def auc(y, s) -> float:
    return round(float(roc_auc_score(y, s)), 4)


def crossfit_residual(d: pd.DataFrame, col: str, covariates: bool = True) -> pd.Series:
    """log(col) minus a linear healthy reference fitted on healthy rows of the other folds."""
    grp = d["machine_type"].astype(str) + "_" + d["sensor_mount"].astype(str)
    D = pd.get_dummies(grp).astype(float)
    if covariates:
        D["load"] = d["load_pct"]
        D["lrpm"] = np.log(d["rpm"])
        D["lkw"] = np.log(d["power_kw"])
    else:
        D["lrpm"] = np.log(d["rpm"])
        D["lkw"] = np.log(d["power_kw"])
    ly = np.log(d[col])
    res = pd.Series(np.nan, index=d.index)
    for k in range(5):
        tr = (d["fold"] != k) & (d["label"] == "healthy")
        te = d["fold"] == k
        b = np.linalg.lstsq(D[tr].to_numpy(), ly[tr].to_numpy(), rcond=None)[0]
        res[te] = ly[te] - D[te].to_numpy() @ b
    return res


def crossfit_group_median(d: pd.DataFrame, col: str, healthy_only: bool) -> pd.Series:
    grp = d["machine_type"].astype(str) + "_" + d["sensor_mount"].astype(str)
    ly = np.log(d[col])
    res = pd.Series(np.nan, index=d.index)
    for k in range(5):
        tr = d["fold"] != k
        if healthy_only:
            tr &= d["label"] == "healthy"
        te = d["fold"] == k
        res[te] = ly[te] - grp[te].map(ly[tr].groupby(grp[tr]).median())
    return res


def envelope_scores(S, rows: pd.DataFrame, band=(400, 1000)) -> pd.DataFrame:
    sos = butter(4, list(band), btype="bandpass", fs=FS, output="sos")
    X = np.asarray(S[rows.index.to_numpy()], dtype=np.float32).astype(np.float64)
    xb = sosfiltfilt(sos, X, axis=1, padtype="odd")
    E = amplitude_spectrum(np.abs(hilbert(xb, axis=1)).astype(np.float32)).astype(np.float64)
    floor = np.median(E[:, 5:500], axis=1)
    sh = rows["shaft"].to_numpy()
    h1, s5 = [], []
    for o in ("bpfo_order", "bpfi_order", "bsf2_order"):
        f = rows[o].to_numpy() * sh
        hs = []
        for h in range(1, 6):
            ok = h * f * 1.01 < band[1]
            v = np.zeros(len(rows))
            v[ok] = peak_in_windows(E[ok], h * f[ok], 0.01, 1.0)
            hs.append(v)
        h1.append(hs[0] / floor)
        s5.append(np.sum(hs, axis=0) / floor)
    return pd.DataFrame({"best_h1": np.max(h1, axis=0), "best_sum5": np.max(s5, axis=0)}, index=rows.index)


def band_scan(x: np.ndarray, targets: list[float]) -> tuple[float, float]:
    """Kurtosis-selected band (100/200 Hz wide, centres 250-950 Hz) -> (max kurtosis, envelope SNR there)."""
    best = (-np.inf, 0.0)
    for c in range(250, 951, 50):
        for w in (100, 200):
            lo, hi = c - w / 2, c + w / 2
            if hi >= 1020 or lo <= 20:
                continue
            xb = sosfiltfilt(butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos"), x.astype(np.float64))
            xc = xb - xb.mean()
            k = (xc ** 4).mean() / ((xc ** 2).mean() ** 2) - 3
            if k > best[0]:
                E = amplitude_spectrum(np.abs(hilbert(xb))[None].astype(np.float32)).astype(np.float64)
                fl = np.median(E[0, 5:500])
                snr = max(peak_in_windows(E, np.array([f]), 0.01, 1.0)[0] for f in targets) / (fl + 1e-9)
                best = (k, snr)
    return best


def sinusoid_r2(x: np.ndarray, f: float) -> float:
    """Share of 1X-band variance explained by one bounded-frequency sinusoid (scipy least_squares, trf)."""
    t = np.arange(len(x)) / FS
    xb = sosfiltfilt(butter(2, [0.7 * f, 1.4 * f], btype="bandpass", fs=FS, output="sos"), x.astype(np.float64))
    s = least_squares(lambda p: p[0] * np.sin(2 * np.pi * p[2] * t) + p[1] * np.cos(2 * np.pi * p[2] * t) - xb,
                      [0.0, 0.0, f], bounds=([-np.inf, -np.inf, 0.99 * f], [np.inf, np.inf, 1.01 * f]))
    return float(1 - np.mean(s.fun[200:-200] ** 2) / np.mean(xb[200:-200] ** 2))


def main() -> int:
    started = datetime.now().astimezone()
    order = ev.class_order()
    oof = pd.read_csv(RUN / "oof_predictions.csv", dtype={"id": str})
    saved = json.loads((RUN / "metrics.json").read_text(encoding="utf-8"))
    rec = ev.metrics(oof["label"], oof["pred"])
    cfg = json.loads((REPO_ROOT / "configs/experiments/p3-002.json").read_text(encoding="utf-8"))
    manifest = json.loads(ev.INPUT_MANIFEST.read_text(encoding="utf-8"))["manifest_hash"]
    ds = load_dataset("train")
    feats, _ = load_or_extract(ds, "train", cfg["features"], manifest)
    meta = ds.meta.set_index("row_index")
    dev_rows = oof["row_index"].to_numpy()
    d = oof.set_index("row_index").join(meta.drop(columns=["id", "label"]).loc[dev_rows])
    d = d.join(feats.loc[dev_rows, [c for c in feats.columns if c not in d.columns]])
    d["err"] = d["label"] != d["pred"]
    d["shaft"] = d["rpm"] / 60
    d["bsf2_order"] = 2 * d["bsf_order"]
    pcols = [f"p_{c}" for c in order]
    p_true = d[pcols].to_numpy()[np.arange(len(d)), [order.index(v) for v in d["label"]]]
    pmax = d[pcols].to_numpy().max(axis=1)
    R: dict = {"run_at": started.isoformat(timespec="seconds"), "scope": "16,000 development rows only",
               "confirmation_holdout": "NOT USED", "test": "NOT USED"}

    R["recomputed"] = {"oof_macro_f1": rec["macro_f1"], "oof_accuracy": rec["accuracy"],
                       "matches_saved": abs(rec["macro_f1"] - saved["oof_macro_f1"]) < 1e-12,
                       "fold_n_iter": [f["n_iter"] for f in saved["fold_runtime"]],
                       "fold_early_stopping_active": [f["early_stopping_active"] for f in saved["fold_runtime"]]}
    pairs = d[d["err"]].groupby(["label", "pred"]).size().sort_values(ascending=False)
    R["errors_total"] = int(d["err"].sum())
    R["error_pairs"] = {f"{a}->{b}": int(n) for (a, b), n in pairs.items()}
    R["confusion_matrix"] = pd.crosstab(d["label"], d["pred"]).reindex(index=order, columns=order, fill_value=0).to_numpy().tolist()

    def rate(mask):
        return {"n": int(mask.sum()), "error_rate": round(float(d.loc[mask, "err"].mean()), 4)}
    R["slices"] = {
        "sensor_mount": {m: rate(d["sensor_mount"] == m) for m in d["sensor_mount"].unique()},
        "machine_type": {m: rate(d["machine_type"] == m) for m in d["machine_type"].unique()},
    }
    frac = np.abs(d["shaft"] - np.round(d["shaft"]))
    R["slices"]["1x_offset_from_bin_hz"] = {f"{a:.1f}-{a + 0.1:.1f}": rate((frac >= a) & (frac < a + 0.1 + 1e-9 * (a == 0.4)))
                                            for a in (0.0, 0.1, 0.2, 0.3, 0.4)}
    for k in (1, 2, 3):
        near = np.minimum(np.abs(k * d["shaft"] - 50), np.abs(k * d["shaft"] - 100)) < 1.5
        R["slices"][f"{k}x_within_1.5hz_of_50_or_100hz"] = {"near": rate(near), "other": rate(~near)}
    bf = d[d["label"] == "bearing_fault"]
    R["bearing_fault_to_healthy_rate"] = {m: round(float((bf[bf["sensor_mount"] == m]["pred"] == "healthy").mean()), 4)
                                          for m in ("bearing_housing", "motor_base")}
    R["label_noise_indicators"] = {
        "rows_p_given_label_lt_0.01": int((p_true < 0.01).sum()),
        "errors_with_max_prob_gt_0.99": int((d["err"] & (pmax > 0.99)).sum()),
        "note": "consistent with the organizer's ~1% look-alike label noise; not proof of any individual mislabel",
    }

    # Imbalance / misalignment vs healthy: amplitude references
    hard = (d["label"] == "healthy") | ((d["label"] == "imbalance") & (d["pred"] == "healthy"))
    y = (d.loc[hard, "label"] == "imbalance").astype(int)
    variants = {"raw_1x": np.log(d["os_amp_o1x"]),
                "p3-003_style_all_rows_group_median": crossfit_group_median(d, "os_amp_o1x", healthy_only=False),
                "healthy_group_median": crossfit_group_median(d, "os_amp_o1x", healthy_only=True),
                "healthy_regression_no_load": crossfit_residual(d, "os_amp_o1x", covariates=False),
                "healthy_regression_with_load": crossfit_residual(d, "os_amp_o1x", covariates=True)}
    R["imbalance_missed_vs_healthy_auc"] = {k: auc(y, v[hard]) for k, v in variants.items()}
    allhi = d["label"].isin(["healthy", "imbalance"])
    R["imbalance_vs_healthy_all_auc"] = {k: auc((d.loc[allhi, "label"] == "imbalance").astype(int), variants[k][allhi])
                                         for k in ("raw_1x", "healthy_regression_with_load")}
    hm = (d["label"] == "healthy") | ((d["label"] == "misalignment") & (d["pred"] == "healthy"))
    y2 = (d.loc[hm, "label"] == "misalignment").astype(int)
    R["misalignment_missed_vs_healthy_auc"] = {"raw_2x": auc(y2, d.loc[hm, "os_amp_o2x"]),
                                               "healthy_regression_with_load_2x": auc(y2, crossfit_residual(d, "os_amp_o2x")[hm])}
    R["healthy_log_1x_corr"] = {c: round(float(np.corrcoef(d.loc[d["label"] == "healthy", c],
                                                           np.log(d.loc[d["label"] == "healthy", "os_amp_o1x"]))[0, 1]), 3)
                                for c in ("load_pct", "age_years", "temperature_c")}

    rng = np.random.default_rng(0)
    S = ds.signals
    # Sinusoid-fit "cleanliness" at 1X (sample of 300 healthy + all missed imbalance)
    hi_idx = np.concatenate([rng.choice(d.index[d["label"] == "healthy"], 300, replace=False),
                             d.index[(d["label"] == "imbalance") & (d["pred"] == "healthy")].to_numpy()])
    r2 = np.array([sinusoid_r2(np.asarray(S[i], dtype=np.float32), d.at[i, "shaft"]) for i in hi_idx])
    R["sinusoid_fit_r2_missed_imbalance_vs_healthy"] = {
        "auc": auc((d.loc[hi_idx, "label"] == "imbalance").astype(int), r2),
        "median_r2_healthy": round(float(np.median(r2[: 300])), 4), "median_r2_missed_imbalance": round(float(np.median(r2[300:])), 4)}

    # Bearing faults at motor_base: envelope variants vs healthy motor_base
    miss = d[(d["label"] == "bearing_fault") & (d["sensor_mount"] == "motor_base") & (d["pred"] == "healthy")]
    hmb = d.loc[rng.choice(d.index[(d["label"] == "healthy") & (d["sensor_mount"] == "motor_base")], 300, replace=False)]
    ea, eb = envelope_scores(S, miss), envelope_scores(S, hmb)
    yy = np.r_[np.ones(len(ea)), np.zeros(len(eb))]
    R["bearing_missed_motor_base_vs_healthy_auc"] = {
        "n_missed": len(ea), "n_healthy": len(eb),
        "fixed_400_1000_h1_snr": auc(yy, np.r_[ea["best_h1"], eb["best_h1"]]),
        "fixed_400_1000_harmonic_sum_1_to_5": auc(yy, np.r_[ea["best_sum5"], eb["best_sum5"]])}
    scan_m = [band_scan(np.asarray(S[i], dtype=np.float32),
                        [d.at[i, o] * d.at[i, "shaft"] for o in ("bpfo_order", "bpfi_order", "bsf2_order")])
              for i in rng.choice(miss.index, min(60, len(miss)), replace=False)]
    scan_h = [band_scan(np.asarray(S[i], dtype=np.float32),
                        [d.at[i, o] * d.at[i, "shaft"] for o in ("bpfo_order", "bpfi_order", "bsf2_order")])
              for i in rng.choice(hmb.index, 60, replace=False)]
    ys = np.r_[np.ones(len(scan_m)), np.zeros(len(scan_h))]
    R["bearing_missed_motor_base_vs_healthy_auc"].update({
        "kurtosis_selected_band_max_kurtosis_60v60": auc(ys, [s[0] for s in scan_m + scan_h]),
        "kurtosis_selected_band_envelope_snr_60v60": auc(ys, [s[1] for s in scan_m + scan_h])})

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "error_diagnosis.json").write_text(json.dumps(R, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: R[k] for k in ("recomputed", "imbalance_missed_vs_healthy_auc", "misalignment_missed_vs_healthy_auc",
                                        "sinusoid_fit_r2_missed_imbalance_vs_healthy", "bearing_missed_motor_base_vs_healthy_auc")},
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
