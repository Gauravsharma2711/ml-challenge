# Handoff

Update this file on every push. Keep earlier handoffs in the history section below; don't erase them.

## Current state: dense-spectrum experiment ds-001 COMPLETE: KEEP INCUMBENT

```
Historical public macro-F1: 0.9733 — user reported (link to the submission file not yet recorded)
Candidate public macro-F1: NOT UPLOADED
Incumbent artifacts unchanged: VERIFIED (protect_incumbent.py --check: 36/36 files, 3/3 backups, cache key unchanged)
Candidate local result: ds-001 development OOF macro-F1 0.9621 (−0.0010), Accuracy 0.9592 (−0.0011); lower in 5/5 folds
Decision: KEEP INCUMBENT
Code review: NOT REQUESTED (no candidate to promote)
Candidate submission: NOT CREATED
Original submission: submissions/factory_doctor_final-p3-002.csv (SHA-256 3902c1c72853b922f71a4aae00aaa50049b6b2e17539de7ff014ee71cb386585)
Git publishing: Awaiting user-run commands
```

- **What was tested:** the incumbent's 69 features plus 552 dense values (316 max-pooled shaft-order spectrum cells and 236 envelope-spectrum cells), with the model unchanged. The rule was fixed before the run. Details are in `EXPERIMENT_LOG.md` and `reports/dense_spectrum/ds-001/comparison.md`.
- **Result:**
  - Imbalance → healthy errors rose from 165 to 178; bearing_fault → healthy stayed at 128.
  - Training cost was ×9.7.
  - No ablation was run and nothing escalated (no neural network): the plan stops on a negative result.
- **Production is unchanged:** `configs/final_pipeline.json`, `models/phase05/final_model.joblib` and `submissions/factory_doctor_final-p3-002.csv`. The new code is additive: `src/factory_doctor/dense_spectrum.py` and `scripts/{protect_incumbent,verify_dense_spectrum,run_dense_spectrum}.py`.
- **Rollback / reproduce the original pipeline** (nothing needs rolling back; for reference):
  - Rebuild the model: `.\.venv\Scripts\python.exe scripts\train_final.py full`
  - Regenerate the submission: `.\.venv\Scripts\python.exe scripts\predict.py`
  - Verify: `.\.venv\Scripts\python.exe scripts\verify_phase5.py`
  - Local backups: `models/backups/incumbent_p3-002/` (model, submission, `source_e21df79.zip`)
  - Confirm integrity: `.\.venv\Scripts\python.exe scripts\protect_incumbent.py --check`
- **Selection bias:** 20 configurations have now been scored on the same development folds.
- **Pending manual actions (owner):**
  1. Make the GitHub repository private: it was public on 2026-12-03; rule line 134.
  2. Commit and push this experiment.
  3. Fill in upload #1 in `UPLOAD_RECORD.md`.

## Improvement cycle 1, round 3 state (superseded by ds-001)

```
Review verdict: NO PROMOTION
Material findings: P0 public GitHub repository (owner action; rule line 134); 3 × P3 fixed (verifier lock check, report placeholder, stale README)
Incumbent development macro-F1: 0.9631 (Accuracy 0.9603), independently recomputed
Candidate development macro-F1: 0.9631 (i1-c0, byte-identical to incumbent); best alternative i1-e3 0.9636 not promoted
Final refit: NOT RUN (no promoted candidate; saved Phase 5 model kept)
Submission: no new file; release file stays submissions/factory_doctor_final-p3-002.csv
SHA-256: 3902c1c72853b922f71a4aae00aaa50049b6b2e17539de7ff014ee71cb386585
Historical public macro-F1: 0.9733 — user reported (file mapping not yet recorded)
New public macro-F1: NOT UPLOADED (no new submission)
Git publishing: Awaiting manual commands
```

- **Why no promotion:** i1-c0 only restates p3-002 with explicit early stopping, and its predictions are byte-identical. i1-e3 (+0.0005; CI −0.0009 to +0.0019; 3/5 folds; 5.03× cost) fails the fixed policy. 19 configurations have been scored on the same folds, so gains this small are noise.
- **What was verified independently** (details in `EXPERIMENT_LOG.md`, round 3):
  - all OOF metrics and CIs
  - row, id, fold and original-label alignment
  - raw-data and split hashes
  - known-signal feature tests
  - leakage boundaries
  - exact fresh-process, no-cache reproduction of the released submission from the saved model
- **The deployed pipeline is unchanged:**
  - `configs/final_pipeline.json` (still `'auto'` early stopping; it resolves to the i1-c0 settings at 20,000 rows)
  - `models/phase05/final_model.joblib`
  - `submissions/factory_doctor_final-p3-002.csv`
- **Next action:** none required for Round 1. Any further modelling needs a new architecture decision and a new development evaluation. The confirmation holdout cannot be reused as an untouched check.
- **Pending manual actions (owner):**
  1. **Make the GitHub repository private now.** It was still public on 2026-12-03 and contains code, test predictions and training labels; rule line 134 forbids sharing these between teams.
  2. Commit and push the round-3 record and fixes.
  3. Fill in upload #1 in `phases/05_final_submission/UPLOAD_RECORD.md` with what was actually observed (time, uploader, accepted, public score).

## Improvement cycle 1, round 2 state (superseded by round 3)

```
Current public leaderboard macro-F1: 0.9733 — historical user report (file mapping UNVERIFIED)
New candidate development macro-F1: none promoted (incumbent 0.9631; best non-promoted i1-e3 0.9636, delta +0.0005, CI includes 0)
New candidate public macro-F1: NOT UPLOADED
Candidate configuration: configs/experiments/i1-c0.json (incumbent p3-002 with explicit early stopping; byte-identical OOF)
Reproduction: run_experiment.py --config configs\experiments\i1-c0.json -> OOF byte-identical to p3-002; verify_improvement.py 41/41 PASS
Review status: PENDING
Final full-data training: NOT RUN in this round
Git publishing: Awaiting manual commands
```

- **Batch 1 results** (details in `phases/03_iterative_optimization/IMPLEMENTATION_REPORT_R2.md`):
  - E1 healthy-reference residuals: Δ −0.0000, rejected.
  - E1 ablation: +0.0003, not promoted.
  - E2a MultiRocket standalone: 0.8553. Errors are complementary but the model is weak.
  - E2b equal blend: −0.0403, rejected.
  - E3 noisy-label zero-weighting: +0.0005, CI includes 0, not promoted.
- **Budget:** 6 of 8 configurations used. The reserve (E4 hum-resolved fit, final combination) was not run.
- **Environment:** aeon lives only in the isolated `.venv-e2` (`requirements-e2.txt`). Installing it in `.venv` would downgrade numpy, pandas and scipy. The main `requirements.txt` is unchanged.
- **Early stopping:** explicit in all new configs; inner 9,600-row fits now stop early. When the final pipeline is next refitted, switch `configs/final_pipeline.json` to the i1-c0 parameters. This is behavior-identical above 10,000 rows. It was not edited now because it is hash-pinned to the saved model.
- **The deployed submission is unchanged:** `submissions/factory_doctor_final-p3-002.csv`.
- **Next action:** round 3 (code review) of the round-2 code and decisions. Any further modelling needs a new architecture decision; candidate ideas are in the report's last section.
- **Pending manual actions:**
  1. Make the GitHub repo private (still publicly reachable).
  2. Commit and push this round.
  3. Record the 0.9733 upload in `UPLOAD_RECORD.md`.

## Phase 5 state (final pipeline, still the incumbent)

- **Current phase:** 5 of 5, Final Confirmation, Full-Data Training & Submission. **Implementation COMPLETE.**
- **Git publishing:** PENDING (owner runs the manual commit and push).
- **Leaderboard upload:** PENDING (owner uploads the validated file).
- **Public score:** PENDING. **Private score:** UNKNOWN.
- **Current owner:** Gauravsharma2711
- **Branch:** `main` (remote `origin` = https://github.com/Gauravsharma2711/ml-challenge)
- **Phase 5 starting commit:** `6e84285` (Phase 4, equal to `origin/main`, clean)
- **Final pipeline:** `configs/final_pipeline.json`, frozen before the confirmation run.
  - Model: p3-002 alone (69 features), `HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, class_weight='balanced', random_state=0)`.
  - Decision: plain argmax. No blend, calibration or decision rule.
- **Development (5-fold OOF, 16,000 rows; selection-biased):** macro-F1 **0.9631**, Accuracy **0.9603**.
- **Confirmation holdout (one-time first look, 4,000 rows; model fitted on 16,000 development rows):** macro-F1 **0.9670** (bootstrap 95% CI 0.9616–0.9721), Accuracy **0.9645**.
  - Holdout labels were never used for fitting or selection. Before this run they were used only for split stratification and aggregate class counts.
- **Final model:** refitted on all 20,000 training rows. Early stopping stopped at 79 iterations; the fit took 14.6 s.
  - Stored at `models/phase05/final_model.joblib` (local, git-ignored), SHA-256 `206d7774…5b5a0e09`.
- **Submission:** `submissions/factory_doctor_final-p3-002.csv`, SHA-256 `3902c1c72853b922f71a4aae00aaa50049b6b2e17539de7ff014ee71cb386585`.
  - 10,000 rows, validated.
  - Predicted counts: healthy 3,107, imbalance 1,890, misalignment 1,789, bearing_fault 1,746, looseness 1,468 (diagnostic only).
- **Verification:** `scripts/verify_phase5.py` 26/26 PASS. The fresh-process prediction is byte-identical, and an independent refit gives identical labels.
- **Data-manifest hash:** `e6e64f9c…` (unchanged). **Split hash:** `58b330a4…a548` (unchanged).

## Artifacts

| What | Where |
|---|---|
| Final report | `phases/05_final_submission/FINAL_REPORT.md` |
| Upload record (template) | `phases/05_final_submission/UPLOAD_RECORD.md` |
| Frozen pipeline config | `configs/final_pipeline.json`; recipe in `phases/04_ensemble/FROZEN_RECIPE.md` |
| Pipeline code | `src/factory_doctor/final_pipeline.py`, `scripts/train_final.py`, `scripts/predict.py` |
| Confirmation results | `reports/phase05/confirmation/` (metrics, predictions with probabilities, class report, confusion matrix) |
| Final-fit manifest | `reports/phase05/final_artifact_manifest.json` |
| Test probabilities | `reports/phase05/test_probabilities.csv` |
| Submission and validation | `submissions/factory_doctor_final-p3-002.csv`, `reports/phase05/submission_validation.json` |
| Verification | `reports/phase05/phase5_verification.json` (26/26) |
| Phase 4 selection (why the single model) | `phases/04_ensemble/SELECTION_REPORT.md` |

## Reproduction

```powershell
.\.venv\Scripts\python.exe scripts\train_final.py full    # refit on 20,000 rows -> models\phase05\final_model.joblib
.\.venv\Scripts\python.exe scripts\predict.py             # -> submissions\factory_doctor_final-p3-002.csv (validated)
.\.venv\Scripts\python.exe scripts\verify_phase5.py       # 26 checks
```

`scripts\train_final.py confirm` has already run. It refuses to re-score the holdout.

## Pending manual actions

1. **Make the GitHub repository private.** It was still publicly reachable at the start of Phase 5 (2026-12-02), and competition rules forbid sharing code.
2. **Commit and push** the Phase 5 files (commands in the final message of this phase; commit message `feat: finalize validated factory doctor submission`).
3. **Upload** `submissions/factory_doctor_final-p3-002.csv` through the team's Leaderboard tab. The window opens 3 Dec 2026 10:00 AM IST, per the problem statement. Check the SHA-256 first, and record the result in `UPLOAD_RECORD.md`.

## Limitations

- **Optimism:** the development score is selection-biased (13 configurations). The confirmation score is a single 4,000-row sample.
- **Unknown test performance:** leaderboard scores cannot be predicted from these numbers.
- **Label noise:** about 1% of training labels are noisy (organizer). None were relabelled.
- **Weak spots:** imbalance predicted as healthy (40 of 789 on the holdout) and bearing_fault predicted as healthy (25 of 735).
- **Reproducibility:** verified on one Windows machine with pinned versions.

## Recommendation and next action

The project's implementation is complete. What remains is manual: make the repo private, commit and push, then upload and record the public score as observed.

If the team wants to use more of its upload allowance, any new model must go back through development evaluation (Phase 3/4). The confirmation holdout has been used and can't serve as an untouched check again.

## Handoff history

- 2026-12-02 · Gauravsharma2711 · setup-001: workspace initialized; inputs verified; metrics NOT RUN.
- 2026-12-02 · Gauravsharma2711 · p1-001: Phase 1 complete; split `58b330a4…` frozen; 48/48 checks; metrics NOT RUN.
- 2026-12-02 · Gauravsharma2711 · p2-001…004: Phase 2 complete; provisional incumbent baseline_v2, OOF macro-F1 0.8458 / Acc 0.8441 (within noise of v1); 61/61 checks; holdout NOT EVALUATED.
- 2026-12-02 · Gauravsharma2711 · p3 iteration 1: 6 experiments + ablation; incumbent p3-002, OOF macro-F1 0.9631 / Acc 0.9603; 48/48 checks; holdout NOT EVALUATED; recommend Phase 4.
- 2026-12-02 · Gauravsharma2711 · p4: Phase 4 complete; nested cross-fitting of 6 configurations; single model p3-002 kept (0.9631 / 0.9603); 54/54 checks; holdout NOT EVALUATED.
- 2026-12-02 · Gauravsharma2711 · p5: Phase 5 implementation complete; confirmation 0.9670 / 0.9645 (one-time); final fit on 20,000 rows; submission validated (sha256 3902c1c7…); 26/26 checks; Git push and upload PENDING.
- 2026-12-03 · Gauravsharma2711 · improvement cycle 1 round 1: diagnosis and plan (no training); public 0.9733 user reported (mapping UNVERIFIED); next: C0 → E1 → E2 → E3.
- 2026-12-03 · Gauravsharma2711 · improvement cycle 1 round 2: batch 1 (C0, E1, E1-ab, E2a, E2b, E3) measured; no promotion; incumbent unchanged; 41/41 checks; review PENDING.
- 2026-12-03 · Gauravsharma2711 · improvement cycle 1 round 3: independent review; NO PROMOTION; incumbent p3-002 and submission 3902c1c7… kept; no refit; 3 P3 fixes; P0 public-repository owner action.
- 2026-12-03 · Gauravsharma2711 · ds-001 dense order/envelope spectra (+552 features): OOF 0.9621 / 0.9592 vs 0.9631 / 0.9603, lower in 5/5 folds; KEEP INCUMBENT; protected artifacts verified unchanged; no submission.
