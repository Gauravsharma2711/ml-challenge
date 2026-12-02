# Handoff

Update this file on every push. Keep earlier handoffs in the history section below; don't erase them.

## Current state

- **Current phase:** 4 of 5, Ensembling, Calibration & Decision Tuning. **COMPLETE.** Publishing is waiting for the owner's manual commit and push.
- **Current owner:** Gauravsharma2711
- **Branch:** `main` (remote `origin` = https://github.com/Gauravsharma2711/ml-challenge)
- **Phase 4 starting commit:** `62399b4` (Phase 3, on `origin/main`)
- **Best single model:** p3-002 (`configs/experiments/p3-002.json`). It has 69 features and `HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, class_weight='balanced', random_state=0)`.
- **Selected pipeline:** **p3-002 alone with plain argmax.** No blend, calibration or decision rule.
- **Measured (outer OOF, 16,000 development rows):** **macro-F1 0.9631** and **Accuracy 0.9603**, with fold std 0.0022. Same as Phase 3, because nothing was added.
- **Frozen recipe:** `phases/04_ensemble/FROZEN_RECIPE.md`
- **Confirmation holdout:** NOT EVALUATED. **Test set:** not used. **Leaderboard:** nothing uploaded.
- **Data-manifest hash:** `e6e64f9c…` (unchanged). **Split hash:** `58b330a4…a548` (unchanged).

## Phase 4 results (nested cross-fitting; details in `phases/04_ensemble/SELECTION_REPORT.md`)

| Configuration | Macro-F1 | Accuracy | Δ vs c0 (95% CI) | Folds better | Decision |
|---|---|---|---|---|---|
| c0 p3-002 argmax | 0.9631 | 0.9603 | — | — | **kept** |
| c1 equal blend of p3-002, p3-003, p3-001 | 0.9643 | 0.9616 | +0.0012 (+0.0001, +0.0022) | 4/5 | not justified: below +0.003, 3.6x cost |
| c2 learned blend | 0.9632 | 0.9604 | +0.0001 (−0.0008, +0.0011) | 3/5 | not justified; weights unstable across folds |
| c3 class-weighted argmax | 0.9634 | 0.9606 | +0.0003 (−0.0005, +0.0010) | 4/5 | not justified; weights unstable |
| c4 blend + class weights | 0.9633 | 0.9604 | +0.0002 (−0.0008, +0.0011) | 3/5 | not justified |
| c5 temperature scaling | 0.9631 | 0.9603 | 0 | 0/5 | rejected: held-out log loss 0.1605 → 0.4367 |
| c6 stacking | — | — | — | — | skipped: oracle gap 0.6 pp < 1.0 pp |

**Why calibration failed:** scikit-learn's `early_stopping='auto'` switches on only above 10,000 training rows. The 9,600-row inner fits ran all 300 iterations and were overconfident; the 12,800-row outer fits stopped early. The fitted temperature (about 2.9) corrected overconfidence the real models don't have. Phase 5 fits (16,000 and 20,000 rows) behave like the outer fits.

## Artifacts

| What | Where |
|---|---|
| Plan (written before fitting) | `phases/04_ensemble/PHASE4_PLAN.md` |
| Selection report | `phases/04_ensemble/SELECTION_REPORT.md` |
| Frozen Phase 5 recipe | `phases/04_ensemble/FROZEN_RECIPE.md` |
| Candidate audit, reuse spot-check, inner fit logs | `reports/phase04/candidate_audit.json`, `outer_reuse_spotcheck.json`, `inner_fit_log/` |
| Per-configuration outer predictions and reports | `reports/phase04/<config>/` (outer_oof_predictions, metrics, class report, confusion matrix, comparison, slices) |
| Ablation and selection | `reports/phase04/ablation_report.csv`, `reports/phase04/selection.json` |
| Verification | `reports/phase04/phase4_verification.json` (54/54 PASS, including a byte-identical rerun) |
| Inner OOF probabilities (git-ignored, regenerable) | `cache/phase04/inner_*.npz` |

## For the next teammate

1. `git pull --ff-only` on `main`, set up `.venv` from `requirements.txt`, and set `FACTORY_DOCTOR_DATA_DIR`.
2. Check that these pass: `scripts\verify_inputs.py --reports-dir $env:TEMP\fd_check`, `scripts\verify_splits.py` (48/48), and `scripts\verify_phase4.py`. These rewrite their JSON reports; revert with `git checkout -- <file>` if only `run_at` changed.
3. **Compute:** regenerating Phase 4 inner predictions takes about 5–7 minutes per model (20 fits each). `evaluate` and `verify_phase4.py` reuse them from `cache/phase04/`; `verify_phase4.py` reruns `evaluate` and takes several minutes.
4. Follow `phases/04_ensemble/FROZEN_RECIPE.md` exactly in Phase 5.

## Limitations

- **Optimism:** 13 configurations (Phase 3 and 4) were scored on the same development folds, so 0.9631 is optimistic. Phase 5's one-time holdout evaluation is the unbiased check.
- **Inner/outer mismatch:** inner models (9,600 rows) train without early stopping, outer ones with it. This invalidated temperature scaling and may slightly understate c2–c4. It does not change the decision, because the equal blend (c1) learns nothing from inner fits and still falls short. Future nested work should set `early_stopping` explicitly.
- **Reproducibility:** verified on one machine only.
- **Remaining weak spots (unchanged):** bearing_fault recall at motor_base is 0.899, and healthy is confused with imbalance and bearing_fault. About 1% of training labels are noisy.

## Blockers / open issues

- The GitHub repository is **public** (rechecked at the start of Phase 4, 2026-12-02). Competition rules forbid sharing code between teams. **Make it private before pushing.**

## Recommendation and next action

**Next action: Phase 5 of 5, Final Confirmation & Submission.** Follow `phases/04_ensemble/FROZEN_RECIPE.md`:

1. Fit on the 16,000 development rows and evaluate the confirmation holdout once.
2. Refit on all 20,000 rows.
3. Predict the test rows in their original order and validate the submission format.

Start Phase 5 only when separately authorized.

## Handoff history

- 2026-12-02 · Gauravsharma2711 · setup-001: workspace initialized; inputs verified; metrics NOT RUN.
- 2026-12-02 · Gauravsharma2711 · p1-001: Phase 1 complete; split `58b330a4…` frozen; 48/48 checks; metrics NOT RUN.
- 2026-12-02 · Gauravsharma2711 · p2-001…004: Phase 2 complete; provisional incumbent baseline_v2, OOF macro-F1 0.8458 / Acc 0.8441 (within noise of v1); 61/61 checks; holdout NOT EVALUATED.
- 2026-12-02 · Gauravsharma2711 · p3 iteration 1: 6 experiments + ablation; incumbent p3-002, OOF macro-F1 0.9631 / Acc 0.9603; 48/48 checks; holdout NOT EVALUATED; recommend Phase 4.
