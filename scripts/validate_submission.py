#!/usr/bin/env python
"""Validate a submission CSV's format against test_machines.csv. Format only, never a score.

    .venv/Scripts/python.exe scripts/validate_submission.py PATH [--data-dir DIR] [--allow-any-order]

Exit 0 if valid, 1 otherwise.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from factory_doctor.data import load_machines  # noqa: E402
from factory_doctor.submission import validate_submission  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--data-dir")
    ap.add_argument("--allow-any-order", action="store_true")
    args = ap.parse_args()
    test_ids = load_machines("test", args.data_dir)["id"]
    errors = validate_submission(args.path, test_ids, require_order=not args.allow_any_order)
    name = Path(args.path).name
    if errors:
        print(f"INVALID {name}")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(f"VALID {name}: id,label; {len(test_ids)} rows; every test id once; allowed labels; canonical order")
    return 0


if __name__ == "__main__":
    sys.exit(main())
