#!/usr/bin/env python
"""Run one Phase 3 experiment and compare it with the incumbent on identical development rows.

    .venv/Scripts/python.exe scripts/run_experiment.py --config configs/experiments/p3-001.json \
        --incumbent reports/phase02/baseline_v2 [--no-cache]

1. scripts/evaluate_baseline.py → reports/phase03/<name>/ (metrics, OOF, class report, confusion matrix)
2. comparison.json: paired bootstrap / McNemar, fold and class deltas, pre-registered policy decision
3. slice_report.csv: machine type, sensor mount, bearing model, rpm and load bins (support counts included)
The confirmation holdout is never touched.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from factory_doctor.comparison import decide, paired, slice_report  # noqa: E402
from factory_doctor.data import load_machines  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--incumbent", required=True, help="run directory of the current incumbent")
    ap.add_argument("--out-dir")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    cfg = json.loads((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    out = Path(args.out_dir) if args.out_dir else REPO_ROOT / "reports" / "phase03" / cfg["name"]
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "evaluate_baseline.py"), "--config", args.config,
           "--out-dir", str(out)] + (["--no-cache"] if args.no_cache else [])
    r = subprocess.run(cmd, cwd=REPO_ROOT)
    if r.returncode:
        print(f"FAILED: evaluate_baseline exited {r.returncode}")
        return r.returncode

    inc_dir = REPO_ROOT / args.incumbent
    inc_m = json.loads((inc_dir / "metrics.json").read_text(encoding="utf-8"))
    cand_m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    inc = pd.read_csv(inc_dir / "oof_predictions.csv", dtype={"id": str})
    cand = pd.read_csv(out / "oof_predictions.csv", dtype={"id": str})
    pair = paired(inc, cand)
    dec = decide(inc_m, cand_m, pair)
    comp = {"candidate": cfg["name"], "incumbent": args.incumbent.replace("\\", "/"),
            "hypothesis": cfg.get("hypothesis"), "change": cfg.get("change"),
            "incumbent_oof_macro_f1": inc_m["oof_macro_f1"], "candidate_oof_macro_f1": cand_m["oof_macro_f1"],
            "incumbent_oof_accuracy": inc_m["oof_accuracy"], "candidate_oof_accuracy": cand_m["oof_accuracy"],
            "paired": pair, **dec}
    (out / "comparison.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    sl = slice_report(inc, cand, load_machines("train"))
    sl.to_csv(out / "slice_report.csv", index=False, float_format="%.4f", lineterminator="\n")
    print(f"{cfg['name']} vs {Path(args.incumbent).name}: delta macro-F1 {dec['delta_oof_macro_f1']:+.4f} "
          f"(95% CI {pair['bootstrap_95ci'][0]:+.4f}..{pair['bootstrap_95ci'][1]:+.4f}), delta acc "
          f"{dec['delta_oof_accuracy']:+.4f}, folds improved {dec['folds_improved']}/5, "
          f"class delta {', '.join(f'{k} {v:+.3f}' for k, v in dec['class_f1_deltas'].items())}, "
          f"cost x{dec['cost_seconds']['ratio']:.2f} -> policy: {dec['policy_decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
