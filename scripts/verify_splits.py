#!/usr/bin/env python
"""Phase 1 checks: split integrity/reproducibility and loader alignment. Trains nothing.

    .venv/Scripts/python.exe scripts/verify_splits.py [--data-dir PATH]

Writes reports/phase1_verification.json. Exit 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from factory_doctor.data import (CLASS_ORDER, DataIntegrityError, NON_FEATURE_COLUMNS, feature_columns,  # noqa: E402
                                 get_signals, iter_signal_batches, join_bearings, load_bearings,
                                 load_dataset, load_machines, open_signals)
from factory_doctor.paths import resolve_data_dir  # noqa: E402
from factory_doctor.splits import (ASSIGNMENT_COLUMNS, assignments_bytes, build_assignments,  # noqa: E402
                                   config_hash, exact_duplicate_groups, load_config, read_assignments,
                                   sha256_bytes)

checks: list[dict] = []


def check(name: str, ok: bool, expected=None, observed=None) -> bool:
    checks.append({"check": name, "status": "PASS" if ok else "FAIL", "expected": expected, "observed": observed})
    print(f"{'PASS' if ok else 'FAIL'} {name}" + ("" if ok else f": expected={expected!r} observed={observed!r}"))
    return ok


def expect_error(name: str, fn, needle: str) -> None:
    try:
        fn()
    except DataIntegrityError as exc:
        check(name, needle in str(exc), f"DataIntegrityError containing {needle!r}", str(exc))
        return
    except Exception as exc:  # noqa: BLE001
        check(name, False, "DataIntegrityError", f"{type(exc).__name__}: {exc}")
        return
    check(name, False, "DataIntegrityError", "no error raised")


def split_checks(data_dir: str | None) -> None:
    cfg = load_config()
    manifest = json.loads((REPO_ROOT / cfg["outputs"]["manifest"]).read_text(encoding="utf-8"))
    data_manifest = json.loads((REPO_ROOT / "reports" / "input_manifest.json").read_text(encoding="utf-8"))
    path = REPO_ROOT / cfg["outputs"]["assignments"]
    raw = path.read_bytes()

    check("split: assignments checksum matches split manifest", sha256_bytes(raw) == manifest["assignments_sha256"],
          manifest["assignments_sha256"], sha256_bytes(raw))
    check("split: config unchanged since split creation", config_hash(cfg) == manifest["config_sha256"],
          manifest["config_sha256"], config_hash(cfg))
    check("split: data manifest hash matches accepted input manifest",
          manifest["data_manifest_hash"] == data_manifest["manifest_hash"],
          data_manifest["manifest_hash"], manifest["data_manifest_hash"])

    a = read_assignments(path)
    meta = load_machines("train", data_dir)
    check("split: columns", list(a.columns) == ASSIGNMENT_COLUMNS, ASSIGNMENT_COLUMNS, list(a.columns))
    check("split: one row per train row (complete coverage)", len(a) == len(meta), len(meta), len(a))
    check("split: row_index is 0..n-1 in order", np.array_equal(a["row_index"].to_numpy(), meta["row_index"].to_numpy()),
          "0..19999", "match" if np.array_equal(a["row_index"], meta["row_index"]) else "mismatch")
    check("split: id matches train CSV at each row_index", bool((a["id"].to_numpy() == meta["id"].to_numpy()).all()),
          "all match", int((a["id"].to_numpy() != meta["id"].to_numpy()).sum()))

    hold_name = cfg["holdout"]["partition_name"]
    dev_name = cfg["development"]["partition_name"]
    parts = set(a["partition"])
    check("split: partition values", parts == {hold_name, dev_name}, sorted([hold_name, dev_name]), sorted(parts))
    hold, dev = a[a["partition"] == hold_name], a[a["partition"] == dev_name]
    check("split: development/holdout disjoint (row_index)", not set(hold["row_index"]) & set(dev["row_index"]), 0,
          len(set(hold["row_index"]) & set(dev["row_index"])))
    check("split: development/holdout disjoint (id)", not set(hold["id"]) & set(dev["id"]), 0,
          len(set(hold["id"]) & set(dev["id"])))
    check("split: holdout size", len(hold) == 4000, 4000, len(hold))
    check("split: development size", len(dev) == 16000, 16000, len(dev))
    check("split: holdout rows have no fold", bool((hold["fold"] == "").all()), "all empty",
          int((hold["fold"] != "").sum()))
    folds = sorted(dev["fold"].unique())
    check("split: each development row in exactly one fold 0-4", folds == ["0", "1", "2", "3", "4"] and
          not dev["row_index"].duplicated().any(), ["0", "1", "2", "3", "4"], folds)
    sizes = dev["fold"].value_counts().sort_index().to_dict()
    check("split: fold sizes 5 x 3200", all(v == 3200 for v in sizes.values()), 3200, sizes)

    labels = meta.set_index("row_index")["label"]
    overall = labels.value_counts(normalize=True)
    groups = {f"fold {f}": dev[dev["fold"] == f]["row_index"] for f in folds}
    groups["holdout"] = hold["row_index"]
    max_dev = 0.0
    for gname, rows in groups.items():
        present = set(labels.loc[rows])
        check(f"split: all 5 classes present in {gname}", present == set(CLASS_ORDER), sorted(CLASS_ORDER), sorted(present))
        prop = labels.loc[rows].value_counts(normalize=True)
        max_dev = max(max_dev, float((prop - overall).abs().max()))
    check("split: class proportions within 0.5 pp of overall in every fold/holdout", max_dev < 0.005, "< 0.005",
          round(max_dev, 6))

    regenerated = assignments_bytes(build_assignments(meta, cfg))
    check("split: regeneration is byte-identical (reproducible)", regenerated == raw, manifest["assignments_sha256"],
          sha256_bytes(regenerated))

    signals = open_signals("train", data_dir, expected_rows=len(meta))
    dups = exact_duplicate_groups(signals)
    check("split: no exact-duplicate signal groups (none can cross a boundary)", not dups, 0, len(dups))


def loader_checks(data_dir: str | None) -> None:
    for split in ("train", "test"):
        ds = load_dataset(split, data_dir)
        m = ds.meta
        check(f"loader[{split}]: row_index assigned from original order",
              np.array_equal(m["row_index"].to_numpy(), np.arange(len(m))), "0..n-1", "ok")
        check(f"loader[{split}]: id and bearing_model are strings",
              all(isinstance(v, str) for v in m["id"].head(50)) and all(isinstance(v, str) for v in m["bearing_model"]),
              "str", f"{m['id'].dtype}/{m['bearing_model'].dtype}")
        check(f"loader[{split}]: bearing orders present for every row",
              not m[["bpfo_order", "bpfi_order", "bsf_order", "ftf_order"]].isna().any().any(), 0, "ok")
        leaked = sorted(set(feature_columns(m)) & NON_FEATURE_COLUMNS)
        check(f"loader[{split}]: id/row_index/label/split columns excluded from features", not leaked, [], leaked)

        # Signals fetched via the joined frame must equal the raw NPY rows at the same positions.
        d, _ = resolve_data_dir(data_dir)
        raw = np.load(d / f"{split}_vibration.npy", mmap_mode="r", allow_pickle=False)
        rng = np.random.default_rng(0)
        perm = m.sample(frac=1.0, random_state=0)                    # shuffled frame
        rejoined = join_bearings(perm.drop(columns=["bpfo_order", "bpfi_order", "bsf_order", "ftf_order"]),
                                 load_bearings(data_dir))
        check(f"loader[{split}]: join preserves order of a shuffled frame",
              np.array_equal(rejoined["row_index"].to_numpy(), perm["row_index"].to_numpy()), "same order", "ok")
        check(f"loader[{split}]: join on shuffled frame keeps id<->row_index pairing",
              bool((rejoined["id"].to_numpy() == m.loc[rejoined.index, "id"].to_numpy()).all()), "all pairs kept", "ok")
        sample = rejoined.iloc[rng.choice(len(rejoined), 64, replace=False)]
        got = ds.signals_for(sample)
        exp = np.asarray(raw[sample["row_index"].to_numpy()], dtype=np.float32)
        check(f"loader[{split}]: signals after join equal raw NPY rows (64 random rows)",
              got.dtype == np.float32 and np.array_equal(got, exp), "identical float32", str(got.dtype))
        first_last = get_signals(ds.signals, [0, len(m) - 1])
        check(f"loader[{split}]: first/last rows align",
              np.array_equal(first_last, np.asarray(raw[[0, len(m) - 1]], dtype=np.float32)), "identical", "ok")
        total = sum(len(b) for b, _ in iter_signal_batches(ds.signals, batch_rows=4096))
        check(f"loader[{split}]: batched iteration covers all rows", total == len(m), len(m), total)
        check(f"loader[{split}]: signal memmap is read-only", not ds.signals.flags.writeable, False,
              bool(ds.signals.flags.writeable))

    # Negative tests on synthetic in-memory frames (raw files untouched).
    machines = pd.DataFrame({"row_index": [0, 1, 2], "id": ["A", "B", "C"], "bearing_model": ["6205", "NU206", "6205"]})
    good = pd.DataFrame({"bearing_model": ["6205", "NU206"], "bpfo_order": [3.1, 4.0], "bpfi_order": [4.9, 6.0],
                         "bsf_order": [2.0, 2.3], "ftf_order": [0.38, 0.4]})
    out = join_bearings(machines.iloc[[2, 0, 1]], good)
    check("loader: synthetic join keeps input order [2,0,1]", out["row_index"].tolist() == [2, 0, 1], [2, 0, 1],
          out["row_index"].tolist())
    dup_ref = pd.concat([good, good.iloc[[0]]], ignore_index=True)
    expect_error("loader: duplicate bearing key fails clearly", lambda: join_bearings(machines, dup_ref),
                 "duplicate bearing_model keys")
    missing_ref = good.iloc[[0]]
    expect_error("loader: unmatched bearing reference fails clearly", lambda: join_bearings(machines, missing_ref),
                 "unmatched bearing_model")
    numeric_like = pd.DataFrame({"row_index": [0], "id": ["X"], "bearing_model": ["06205"]})
    expect_error("loader: bearing_model compared as string ('06205' != '6205')",
                 lambda: join_bearings(numeric_like, good), "unmatched bearing_model")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir")
    args = ap.parse_args()
    started = datetime.now().astimezone()
    for section in (split_checks, loader_checks):
        try:
            section(args.data_dir)
        except Exception as exc:  # noqa: BLE001
            check(f"{section.__name__}: completed without exception", False, "no exception", f"{type(exc).__name__}: {exc}")
    failures = [c for c in checks if c["status"] == "FAIL"]
    out = {"run_at": started.isoformat(timespec="seconds"), "result": "PASS" if not failures else "FAIL",
           "checks_total": len(checks), "failures": len(failures), "models_trained": 0,
           "accuracy": "NOT RUN", "macro_f1": "NOT RUN", "checks": checks}
    (REPO_ROOT / "reports" / "phase1_verification.json").write_text(json.dumps(out, indent=2, default=str) + "\n",
                                                                     encoding="utf-8")
    print(f"Phase 1 checks: {len(checks) - len(failures)}/{len(checks)} passed")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
