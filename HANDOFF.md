# Handoff

Update this file on every push. Keep earlier handoffs in the history section below; don't erase them.

## Current state: improvement cycle 1, round 1 of 3 (architecture and diagnosis) COMPLETE

- **Status:** design only. No model trained and no new score. Publishing is waiting for the owner's manual commit and push.
- **Incumbent (unchanged):** the Phase 5 final pipeline (p3-002, `configs/final_pipeline.json`). Details below.
- **Score ledger:**
  - Public leaderboard macro-F1 **0.9733**: user reported. Its link to `submissions/factory_doctor_final-p3-002.csv` is **UNVERIFIED**; fill in `phases/05_final_submission/UPLOAD_RECORD.md`.
  - Development OOF **0.9631 / 0.9603**: recomputed.
  - Historical confirmation **0.9670 / 0.9645**: already used; never reuse it for selection.
- **Plan:** `phases/03_iterative_optimization/IMPROVEMENT_PLAN.md`. Diagnosis: `scripts/diagnose_round1.py` → `reports/improvement_r1/error_diagnosis.json`. References and licenses: `phases/03_iterative_optimization/REFERENCE_REGISTER.md`.
- **Next action (round 2, code-writer):** implement and run batch 1 in this order, within at most 8 configurations in total:
  1. **C0:** explicit early stopping. Must reproduce p3-002 OOF byte-for-byte.
  2. **E1:** load-aware, healthy-only, in-fold amplitude reference residuals (+ ablation without load).
  3. **E2:** aeon MultiRocket raw-signal model and its equal blend. Needs a new pinned dependency; check Python 3.13 wheels first.
  4. **E3:** capped, cross-fitted noisy-label zero-weighting.

  Contracts are in plan §10.
- **Pending manual actions:**
  1. Make the GitHub repo private. It was still public at the Phase 5 check.
  2. Commit and push this round.
  3. Record the 0.9733 upload (file, SHA-256, time) in `UPLOAD_RECORD.md`.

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
