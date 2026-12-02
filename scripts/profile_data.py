#!/usr/bin/env python
"""Descriptive data and leakage profile for Phase 1. Read-only; trains nothing; uses no labels
beyond class counts.

    .venv/Scripts/python.exe scripts/profile_data.py [--data-dir PATH]

Writes reports/data_profile.json and phases/01_data_integrity/DATA_PROFILE.md.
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
from scipy import stats  # noqa: E402

from factory_doctor.data import (CLASS_ORDER, iter_signal_batches, load_bearings, load_dataset,  # noqa: E402
                                 _read_csv)
from factory_doctor.paths import resolve_data_dir  # noqa: E402

NUMERIC = ["rpm", "load_pct", "power_kw", "age_years", "temperature_c"]
CATEGORICAL = ["machine_type", "bearing_model", "sensor_mount"]


def signal_stats(ds) -> tuple[pd.DataFrame, list[bytes]]:
    """Per-row float32 statistics plus 1X-alignment evidence; also exact-row hashes."""
    rpm = ds.meta["rpm"].to_numpy(dtype=np.float64)
    shaft_bin = np.rint(rpm / 60.0).astype(int)  # FFT bin k == k Hz for 2048 samples @ 2048 Hz
    rng = np.random.default_rng(0)
    perm_bin = shaft_bin[rng.permutation(len(shaft_bin))]
    rows, hashes = [], []
    for idx, x in iter_signal_batches(ds.signals, batch_rows=1000):
        hashes.extend(hashlib.blake2b(r.tobytes(), digest_size=16).digest()
                      for r in np.ascontiguousarray(ds.signals[idx[0]:idx[-1] + 1]))
        mag = np.abs(np.fft.rfft(x, axis=1))
        floor = np.median(mag[:, 1:400], axis=1) + 1e-12

        def peak_ratio(bins):
            b = bins[idx]
            win = np.stack([mag[np.arange(len(idx)), np.clip(b + o, 1, mag.shape[1] - 1)] for o in (-1, 0, 1)], axis=1)
            return win.max(axis=1) / floor

        rows.append(pd.DataFrame({
            "row_index": idx,
            "mean": x.mean(1), "std": x.std(1), "true_rms": np.sqrt((x.astype(np.float64) ** 2).mean(1)),
            "peak_abs": np.abs(x).max(1), "min": x.min(1), "max": x.max(1),
            "kurtosis": stats.kurtosis(x, axis=1),
            "r1x_aligned": peak_ratio(shaft_bin), "r1x_shuffled": peak_ratio(perm_bin),
        }))
    return pd.concat(rows, ignore_index=True), hashes


def q(s: pd.Series) -> dict:
    return {k: float(v) for k, v in zip(["min", "p01", "p50", "p99", "max"], s.quantile([0, .01, .5, .99, 1]))} | {
        "mean": float(s.mean()), "std": float(s.std())}


def fmt(v, nd=4):
    return f"{v:.{nd}g}" if isinstance(v, float) else str(v)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir")
    args = ap.parse_args()
    d, _ = resolve_data_dir(args.data_dir)
    tr, te = load_dataset("train", args.data_dir), load_dataset("test", args.data_dir)
    bearings = load_bearings(args.data_dir)
    sample = _read_csv(d / "sample_submission.csv")
    split_manifest = json.loads((REPO_ROOT / "reports" / "splits" / "manifest.json").read_text(encoding="utf-8"))
    input_manifest = json.loads((REPO_ROOT / "reports" / "input_manifest.json").read_text(encoding="utf-8"))
    P: dict = {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
               "data_manifest_hash": input_manifest["manifest_hash"], "split_hash": split_manifest["split_hash"]}

    # Schema & missing values (raw CSV columns only; row_index/bearing orders are loader additions)
    raw_frames = {"train_machines.csv": _read_csv(d / "train_machines.csv"),
                  "test_machines.csv": _read_csv(d / "test_machines.csv"),
                  "bearings.csv": bearings, "sample_submission.csv": sample}
    P["schema"] = {f: [{"column": c, "dtype": str(df[c].dtype), "missing": int(df[c].isna().sum()),
                        "unique": int(df[c].nunique())} for c in df.columns] for f, df in raw_frames.items()}

    lab = tr.meta["label"].value_counts()
    P["class_counts"] = {c: int(lab.get(c, 0)) for c in CLASS_ORDER}
    P["class_proportions"] = {c: float(lab.get(c, 0) / len(tr.meta)) for c in CLASS_ORDER}

    P["categorical"] = {}
    for col in CATEGORICAL:
        a = tr.meta[col].value_counts(normalize=True)
        b = te.meta[col].value_counts(normalize=True)
        keys = sorted(set(a.index) | set(b.index))
        P["categorical"][col] = {k: {"train_count": int((tr.meta[col] == k).sum()), "train_pct": float(a.get(k, 0) * 100),
                                     "test_count": int((te.meta[col] == k).sum()), "test_pct": float(b.get(k, 0) * 100)}
                                 for k in keys}

    P["numeric"] = {}
    for col in NUMERIC:
        ks = stats.ks_2samp(tr.meta[col], te.meta[col])
        P["numeric"][col] = {"train": q(tr.meta[col]), "test": q(te.meta[col]),
                             "ks_stat": float(ks.statistic), "ks_pvalue": float(ks.pvalue)}

    s_tr, h_tr = signal_stats(tr)
    s_te, h_te = signal_stats(te)
    P["signals"] = {}
    for name, s in (("train", s_tr), ("test", s_te)):
        P["signals"][name] = {col: q(s[col]) for col in ["mean", "std", "true_rms", "peak_abs", "kurtosis"]}
        P["signals"][name]["rms_minus_std_max"] = float((s["true_rms"] - s["std"]).max())
        P["signals"][name]["alignment_1x"] = {
            "median_ratio_aligned": float(s["r1x_aligned"].median()),
            "median_ratio_shuffled_control": float(s["r1x_shuffled"].median()),
            "frac_ratio_gt5_aligned": float((s["r1x_aligned"] > 5).mean()),
            "frac_ratio_gt5_shuffled_control": float((s["r1x_shuffled"] > 5).mean())}
    P["signals"]["ks_true_rms_train_vs_test"] = float(stats.ks_2samp(s_tr["true_rms"], s_te["true_rms"]).statistic)

    meta_cols = ["machine_type", "rpm", "load_pct", "power_kw", "bearing_model", "sensor_mount", "age_years",
                 "temperature_c"]
    tr_tuples = set(map(tuple, tr.meta[meta_cols].astype(str).to_numpy()))
    te_tuples = set(map(tuple, te.meta[meta_cols].astype(str).to_numpy()))
    P["duplicates"] = {
        "exact_signal_within_train": len(h_tr) - len(set(h_tr)),
        "exact_signal_within_test": len(h_te) - len(set(h_te)),
        "exact_signal_across": len(set(h_tr) & set(h_te)),
        "metadata_tuple_dups_within_train": int(tr.meta[meta_cols].duplicated().sum()),
        "metadata_tuple_dups_within_test": int(te.meta[meta_cols].duplicated().sum()),
        "metadata_tuples_shared_train_test": len(tr_tuples & te_tuples),
    }
    P["ids"] = {
        "train_unique": int(tr.meta["id"].nunique()), "test_unique": int(te.meta["id"].nunique()),
        "overlap": len(set(tr.meta["id"]) & set(te.meta["id"])),
        "train_prefixes": tr.meta["id"].str[:2].value_counts().to_dict(),
        "test_prefixes": te.meta["id"].str[:2].value_counts().to_dict(),
        "train_lengths": tr.meta["id"].str.len().value_counts().to_dict(),
        "test_lengths": te.meta["id"].str.len().value_counts().to_dict(),
        "sample_ids_equal_test_order": bool((sample["id"].to_numpy() == te.meta["id"].to_numpy()).all()),
    }
    P["reference_join"] = {
        "bearing_models": bearings["bearing_model"].tolist(),
        "train_rows_joined": int(tr.meta["bpfo_order"].notna().sum()), "train_rows": int(len(tr.meta)),
        "test_rows_joined": int(te.meta["bpfo_order"].notna().sum()), "test_rows": int(len(te.meta)),
    }
    (REPO_ROOT / "reports" / "data_profile.json").write_text(json.dumps(P, indent=2, default=str) + "\n", encoding="utf-8")

    # ---- Markdown
    L = ["# Phase 1 data profile (generated)", "",
         f"Generated {P['generated_at']} by `scripts/profile_data.py`. Data manifest `{P['data_manifest_hash'][:16]}…`, "
         f"split `{P['split_hash'][:16]}…`. Descriptive only: no model, no test-label inference.", "",
         "## Schema and missing values", ""]
    for f, cols in P["schema"].items():
        L += [f"**{f}**", "", "| column | dtype | missing | unique |", "|---|---|---|---|"]
        L += [f"| {c['column']} | {c['dtype']} | {c['missing']} | {c['unique']} |" for c in cols] + [""]
    L += ["## Class counts (train)", "", "| label | count | share |", "|---|---|---|"]
    L += [f"| {c} | {P['class_counts'][c]} | {P['class_proportions'][c]*100:.2f}% |" for c in CLASS_ORDER] + [""]
    L += ["## Categorical distributions (train vs test)", ""]
    for col, vals in P["categorical"].items():
        L += [f"**{col}**", "", "| value | train n | train % | test n | test % |", "|---|---|---|---|---|"]
        L += [f"| {k} | {v['train_count']} | {v['train_pct']:.2f} | {v['test_count']} | {v['test_pct']:.2f} |"
              for k, v in vals.items()] + [""]
    L += ["## Numeric columns (train vs test)", "",
          "| column | split | min | p01 | median | p99 | max | mean | std |", "|---|---|---|---|---|---|---|---|---|"]
    for col, v in P["numeric"].items():
        for sp in ("train", "test"):
            s = v[sp]
            L.append(f"| {col} | {sp} | {fmt(s['min'])} | {fmt(s['p01'])} | {fmt(s['p50'])} | {fmt(s['p99'])} | "
                     f"{fmt(s['max'])} | {fmt(s['mean'])} | {fmt(s['std'])} |")
    L += ["", "Two-sample KS statistic, train vs test: " +
          ", ".join(f"{c} {v['ks_stat']:.4f} (p={v['ks_pvalue']:.3g})" for c, v in P["numeric"].items()), ""]
    L += ["## Signals (float32 statistics per row, summarized)", "",
          "| split | stat | min | p01 | median | p99 | max |", "|---|---|---|---|---|---|---|"]
    for sp in ("train", "test"):
        for st in ("mean", "std", "true_rms", "peak_abs", "kurtosis"):
            s = P["signals"][sp][st]
            L.append(f"| {sp} | {st} | {fmt(s['min'])} | {fmt(s['p01'])} | {fmt(s['p50'])} | {fmt(s['p99'])} | {fmt(s['max'])} |")
    L += ["", f"`true_rms` = sqrt(mean(x²)); `std` removes the per-row mean. Max (true_rms − std): "
          f"train {P['signals']['train']['rms_minus_std_max']:.3g} g, test {P['signals']['test']['rms_minus_std_max']:.3g} g. "
          f"KS(true_rms train vs test) = {P['signals']['ks_true_rms_train_vs_test']:.4f}.", ""]
    L += ["### 1X alignment evidence (no labels used)", "",
          "Ratio = max |FFT| within ±1 bin of rpm/60 Hz ÷ median |FFT| over 1–399 Hz. Pairing each signal with its own "
          "CSV rpm is compared against a random re-pairing (control).", "",
          "| split | median ratio (own rpm) | median ratio (shuffled rpm) | share > 5 (own) | share > 5 (shuffled) |",
          "|---|---|---|---|---|"]
    for sp in ("train", "test"):
        a = P["signals"][sp]["alignment_1x"]
        L.append(f"| {sp} | {a['median_ratio_aligned']:.2f} | {a['median_ratio_shuffled_control']:.2f} | "
                 f"{a['frac_ratio_gt5_aligned']:.3f} | {a['frac_ratio_gt5_shuffled_control']:.3f} |")
    L += ["", "## Duplicates, IDs, reference join", "", "| check | value |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in P["duplicates"].items()]
    L += [f"| id {k} | {v} |" for k, v in P["ids"].items()]
    L += [f"| {k} | {v} |" for k, v in P["reference_join"].items()] + [""]
    (REPO_ROOT / "phases" / "01_data_integrity" / "DATA_PROFILE.md").write_text("\n".join(L), encoding="utf-8")
    print("Wrote reports/data_profile.json and phases/01_data_integrity/DATA_PROFILE.md")
    print(json.dumps({"duplicates": P["duplicates"], "alignment_train": P["signals"]["train"]["alignment_1x"],
                      "alignment_test": P["signals"]["test"]["alignment_1x"],
                      "ks": {c: round(v["ks_stat"], 4) for c, v in P["numeric"].items()},
                      "ids": {k: P["ids"][k] for k in ("overlap", "train_prefixes", "test_prefixes", "train_lengths", "test_lengths")}},
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
