#!/usr/bin/env python
"""Create (or confirm) the fixed Phase 1 split. Never silently replaces a different split.

    .venv/Scripts/python.exe scripts/make_splits.py [--data-dir PATH]

If the assignments file already exists, the split is regenerated in memory and compared
byte-for-byte. A mismatch is an error (exit 1), and nothing is overwritten.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from factory_doctor.data import load_machines, open_signals  # noqa: E402
from factory_doctor.splits import (assignments_bytes, build_assignments, config_hash,  # noqa: E402
                                   exact_duplicate_groups, load_config, sha256_bytes)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir")
    args = ap.parse_args()
    cfg = load_config()
    out_csv = REPO_ROOT / cfg["outputs"]["assignments"]
    out_manifest = REPO_ROOT / cfg["outputs"]["manifest"]
    data_manifest = json.loads((REPO_ROOT / "reports" / "input_manifest.json").read_text(encoding="utf-8"))

    meta = load_machines("train", args.data_dir)
    signals = open_signals("train", args.data_dir, expected_rows=len(meta))
    dups = exact_duplicate_groups(signals)
    if dups:
        print(f"FAIL: {len(dups)} exact-duplicate signal groups in train (e.g. {dups[:3]}). "
              "Design and document a grouped split before splitting.")
        return 1

    assign = build_assignments(meta, cfg)
    payload = assignments_bytes(assign)
    digest = sha256_bytes(payload)

    if out_csv.exists():
        existing = out_csv.read_bytes()
        if existing == payload:
            print(f"Existing split matches the regenerated split (sha256 {digest}); reused, not rewritten.")
            return 0
        print(f"FAIL: existing {cfg['outputs']['assignments']} differs from the configured split "
              f"(existing sha256 {sha256_bytes(existing)}, regenerated {digest}). Not overwritten.")
        return 1

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_csv.write_bytes(payload)
    counts = assign.groupby(["partition", "fold"]).size()
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_manifest_hash": data_manifest["manifest_hash"],
        "train_machines_sha256": data_manifest["files"]["train_machines.csv"]["sha256"],
        "config_path": "configs/validation.json",
        "config_sha256": config_hash(cfg),
        "config": cfg,
        "assignments_path": cfg["outputs"]["assignments"],
        "assignments_sha256": digest,
        "split_hash": digest,
        "rows": int(len(assign)),
        "exact_duplicate_groups_in_train": 0,
        "counts": {f"{p}|fold={f or '-'}": int(n) for (p, f), n in counts.items()},
        "versions": {"scikit-learn": __import__("sklearn").__version__, "numpy": __import__("numpy").__version__},
    }
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {cfg['outputs']['assignments']} ({len(assign)} rows, sha256 {digest})")
    print(f"Wrote {cfg['outputs']['manifest']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
