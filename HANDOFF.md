# Handoff

Update this file on every push. Keep earlier handoffs in the history section below; don't erase them.

## Current state

- **Current phase:** 2 of 5, Baseline & Evaluation Harness. **Implementation COMPLETE.** Publishing is waiting for the owner's manual commit and push.
- **Current owner:** Gauravsharma2711
- **Branch:** `main` (remote `origin` = https://github.com/Gauravsharma2711/ml-challenge)
- **Phase 2 starting commit:** `16d69b9c1794387a3affdaed608a803a0f081304`
- **Best measured development result (5-fold OOF, 16,000 rows):** baseline_v2, **macro-F1 0.8458** and **Accuracy 0.8441**. Mean fold macro-F1 is 0.8458 ± 0.0092.
- **Incumbent:** `configs/baseline_v2.json`, provisional. It is the 22 starter features with true RMS, fed to `HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, class_weight='balanced', random_state=0)`.
- **Confirmation holdout:** NOT EVALUATED. **Leaderboard:** nothing uploaded.
- **Data-manifest hash:** `e6e64f9c2998f72401b0a5bd374e3899e9cda8c2bf64152286fbbe8eec583c31` (unchanged)
- **Split hash:** `58b330a454af7c4eb18776d9e2efe6c058f578d2e41b32cd7001c7d66fa8a548` (unchanged)

## Phase 2 artifacts

| What | Where |
|---|---|
| Report (results, harness, features, hypotheses) | `phases/02_baseline/BASELINE_REPORT.md` |
| Per-run metrics, OOF predictions, class report, confusion matrix | `reports/phase02/{majority_reference,baseline_v1,baseline_v2}/` |
| Comparison and paired uncertainty | `reports/phase02/comparison.json` |
| Verification (61 checks) | `reports/phase02/phase2_verification.json` |
| Configs | `configs/{majority_reference,baseline_v1,baseline_v2}.json` |
| Code | `src/factory_doctor/{features,evaluation,submission}.py`; `scripts/{evaluate_baseline,compare_baselines,verify_phase2,validate_submission}.py` |
| Feature cache (local only, git-ignored) | `cache/features/` |

## For the next teammate

1. `git pull --ff-only` on `main`, set up `.venv` from `requirements.txt` (see README), and point `FACTORY_DOCTOR_DATA_DIR` at your copy of the inputs.
2. Run these checks:
   - `scripts\verify_inputs.py --reports-dir $env:TEMP\fd_check`: the manifest hash must match.
   - `scripts\verify_splits.py`: must report 48/48.
   - `scripts\verify_phase2.py`: must report 61/61. It reruns baseline_v2 and compares with the saved OOF files. A mismatch on your machine is a cross-platform reproducibility finding; log it instead of overwriting the saved results.
3. `verify_splits.py` and `verify_phase2.py` rewrite their JSON reports. If only `run_at` changed, revert those files with `git checkout -- <file>`.
4. Evaluate new ideas with `scripts\evaluate_baseline.py --config <new config>`. Development folds only.

## Uncertainty and limitations

- v2 vs v1 is **within noise**: +0.0015 macro-F1, 3 of 5 folds better, bootstrap CI [−0.0010, +0.0042]. Treat the two as tied.
- Reproducibility was verified on one machine only (bit-identical reruns); cross-platform results are untested.
- Development OOF scores are not the notebook's single-split score and not a confirmation-holdout or leaderboard result.
- The weakest class is looseness (F1 0.715), and the main confusion is healthy ↔ looseness.

## Blockers / open issues

- The GitHub repository is **still public** (rechecked at the end of Phase 2, 2026-12-02). Phase 2 adds modelling code and OOF predictions, and competition rules forbid sharing code between teams. **Make it private before pushing.**

## Hypotheses for Phase 3 (ranked; details in BASELINE_REPORT.md)

1. Order-tracked harmonic amplitudes (0.5X–10X of rpm/60) and their ratios
2. Bearing envelope spectrum at BPFO, BPFI and 2×BSF from `bearings.csv`
3. Look-alike handling: 50/100 Hz hum overlapping 1X/2X; fan blade-pass tones
4. Per-machine-type and mount normalization, fitted within training folds only
5. Model family or 1D CNN changes, only after the feature work

## Next action

**Phase 3 of 5, Core Iterative Optimization.** Start it only when separately authorized. Keep the confirmation holdout untouched.

## Handoff history

- 2026-12-02 · Gauravsharma2711 · setup-001: workspace initialized; inputs verified; metrics NOT RUN.
- 2026-12-02 · Gauravsharma2711 · p1-001: Phase 1 complete; split `58b330a4…` frozen; 48/48 checks; metrics NOT RUN.
- 2026-12-02 · Gauravsharma2711 · p2-001…004: Phase 2 complete; provisional incumbent baseline_v2, OOF macro-F1 0.8458 / Acc 0.8441 (within noise of v1); 61/61 checks; holdout NOT EVALUATED.
