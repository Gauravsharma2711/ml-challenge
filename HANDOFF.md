# Handoff

Update this file on every push. Keep earlier handoffs in the history section below; don't erase them.

## Current state

- **Current phase:** 3 of 5, Core Iterative Optimization. **Iteration 1 COMPLETE.** Publishing is waiting for the owner's manual commit and push.
- **Current owner:** Gauravsharma2711
- **Branch:** `main` (remote `origin` = https://github.com/Gauravsharma2711/ml-challenge)
- **Iteration 1 starting commit:** `ee348cc73a2f6678bfbaa65e433ea720c4f46338` (Phase 2). It was local-only when Phase 3 began and was on `origin/main` by the end of the iteration.
- **Incumbent:** `configs/experiments/p3-002.json`. It has 69 features (baseline_v2's 22, order_spectrum 28, bearing_envelope 19) and the unchanged starter `HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, class_weight='balanced', random_state=0)`.
- **Incumbent scores (5-fold OOF, 16,000 development rows):** **macro-F1 0.9631** and **Accuracy 0.9603**. Mean fold macro-F1 is 0.9631 ± 0.0022.
- **Change from the previous incumbent** (baseline_v2, 0.8458 / 0.8441): +0.1173 macro-F1 and +0.1162 Accuracy. The gain comes from adding the order-spectrum family (+0.1107) and the bearing-envelope family (+0.0066).
- **Confirmation holdout:** NOT EVALUATED. **Leaderboard:** nothing uploaded.
- **Data-manifest hash:** `e6e64f9c…` (unchanged). **Split hash:** `58b330a4…a548` (unchanged).

## Artifacts

| What | Where |
|---|---|
| Plan written before the results (budget, policy) | `phases/03_iterative_optimization/ITERATION_PLAN.md` |
| Iteration report | `phases/03_iterative_optimization/ITERATION_REPORT.md` |
| Incumbent run | `reports/phase03/p3-002/` (metrics, OOF probabilities, class report, confusion matrix, comparison, slices) |
| Alternatives for Phase 4 | `reports/phase03/p3-003/` (in-fold normalization), `reports/phase03/p3-006/` (lr 0.03) |
| Previous incumbent (recoverable) | `configs/baseline_v2.json`, `reports/phase02/baseline_v2/` |
| Reproducibility / verification | `reports/phase03/p3-002_reproducibility.json`, `reports/phase03/phase3_verification.json` (48/48) |

## Rejected hypotheses (iteration 1)

- **time_shape features (p3-004):** Δ −0.0000. Redundant once the harmonic features are present.
- **class_weight=None (p3-005):** Δ −0.0005, better in only 2 of 5 folds. Balanced weighting is kept.
- **lr 0.03 / max_iter 1000 (p3-006):** Δ −0.0001 with twice the iterations. The model is not step-limited.
- **In-fold machine-type normalization (p3-003):** +0.0011, CI includes 0. Retained as an alternative, not rejected.

## For the next teammate

1. `git pull --ff-only` on `main`, set up `.venv` from `requirements.txt`, and set `FACTORY_DOCTOR_DATA_DIR`.
2. Check that these pass:
   - `scripts\verify_inputs.py --reports-dir $env:TEMP\fd_check` (manifest hash must match)
   - `scripts\verify_splits.py` (48/48)
   - `scripts\verify_phase2.py` (61/61)
   - `scripts\verify_phase3.py` with the arguments in EXPERIMENT_LOG.md (48/48)
   These rewrite their JSON reports. Revert with `git checkout -- <file>` if only `run_at` changed.
3. **Compute:**
   - Feature extraction for the incumbent's 69 features takes about 11–14 s per 20,000 rows.
   - A 5-fold fit takes about 1 minute on CPU; peak memory is about 333 MB.
   - `cache/features/` (git-ignored) makes reruns faster.

## Limitations

- **Optimism:** 7 configurations were selected on the same development folds, so the incumbent's score is optimistic. Phase 5's one-time holdout evaluation is the unbiased check.
- **Reproducibility:** verified on one machine only.
- **Remaining weak spots:** bearing_fault recall at motor_base is 0.899 (n = 897), 165 imbalance rows are predicted healthy, and 128 bearing_fault rows are predicted healthy. About 1% of training labels are noisy (per the organizer); no rows were relabelled.

## Blockers / open issues

- The GitHub repository is **public** (rechecked at the start of Phase 3, 2026-12-02). This push adds the modelling code and OOF predictions, and competition rules forbid sharing code between teams. **Make it private before pushing.**

## Remaining hypotheses (ranked)

1. **Envelope in a second, lower band** (for example 250–600 Hz), for motor_base bearing faults.
2. **1X amplitude normalized by load or power**, for imbalance → healthy errors.
3. **LightGBM or XGBoost**, only with a clear hypothesis and an updated, pinned `requirements.txt`.
4. **Compact 1D CNN on the log spectrum.** Higher compute; only if Phase 4 diversity is insufficient.

## Recommendation and next action

**Advance to Phase 4 of 5, Ensembling.**

- The iteration budget is used up, and the last four changes gave no reliable gain.
- Complementary candidate OOF predictions exist on identical rows and folds: p3-002, p3-003 and p3-006.

Start Phase 4 only when separately authorized. If another Phase 3 iteration is preferred instead, start with hypothesis 1 above.

## Handoff history

- 2026-12-02 · Gauravsharma2711 · setup-001: workspace initialized; inputs verified; metrics NOT RUN.
- 2026-12-02 · Gauravsharma2711 · p1-001: Phase 1 complete; split `58b330a4…` frozen; 48/48 checks; metrics NOT RUN.
- 2026-12-02 · Gauravsharma2711 · p2-001…004: Phase 2 complete; provisional incumbent baseline_v2, OOF macro-F1 0.8458 / Acc 0.8441 (within noise of v1); 61/61 checks; holdout NOT EVALUATED.
- 2026-12-02 · Gauravsharma2711 · p3 iteration 1: 6 experiments + ablation; incumbent p3-002, OOF macro-F1 0.9631 / Acc 0.9603; 48/48 checks; holdout NOT EVALUATED; recommend Phase 4.
