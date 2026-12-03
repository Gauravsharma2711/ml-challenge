# Phase 5 final report: confirmation, full-data training and submission

**Implementation status:** COMPLETE (2026-12-02).

**Pending manual actions:**

- **Git publishing:** waiting for the owner to commit and push.
- **Leaderboard upload:** waiting for the owner. Nothing has been uploaded, and no leaderboard score is known.

## 1. Selected pipeline (frozen before the confirmation evaluation)

| Item | Value |
|---|---|
| Frozen config | `configs/final_pipeline.json` (SHA-256 `f06da8a9…d033695`). It pins `configs/experiments/p3-002.json` (`3b8b0bec…c59c97a99a`). |
| Features | 69 per-row features: v2_true_rms baseline (22) + order_spectrum (28) + bearing_envelope (19). Nothing in preprocessing is fitted. |
| Model | `HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, class_weight='balanced', random_state=0)` |
| Learned from training data only | trees, balanced class weights, and the iteration count. Early stopping (`'auto'`, active above 10,000 rows) holds out 10% of the **training** rows. |
| Combination / calibration | none / none |
| Decision rule | argmax over probabilities aligned to `healthy, imbalance, misalignment, bearing_fault, looseness` |
| Seeds | split 42, model 0 |
| Fallback policy (pre-existing) | this pipeline. `configs/baseline_v2.json` is the recoverable earlier reference. No new rule was added after confirmation. |

**Provenance:**

- Data-manifest hash: `e6e64f9c2998f72401b0a5bd374e3899e9cda8c2bf64152286fbbe8eec583c31`
- Split hash: `58b330a454af7c4eb18776d9e2efe6c058f578d2e41b32cd7001c7d66fa8a548`
- Code: commit `6e84285`, plus the uncommitted Phase 5 files. Source snapshot `d9d2b4e8854e3b4f…` is recorded in every Phase 5 manifest.

## 2. Results (development and confirmation are kept separate)

| Evaluation | Rows | Training rows per model | Macro-F1 | Accuracy | Status |
|---|---|---|---|---|---|
| Development 5-fold OOF (Phase 3/4) | 16,000 | 12,800 | 0.9631 | 0.9603 | selection-biased: 13 configurations were compared on these folds |
| **Confirmation holdout (one-time, first look)** | **4,000** | **16,000** | **0.9670** | **0.9645** | not used for any earlier decision; nothing tuned afterwards |

The confirmation macro-F1 has a descriptive bootstrap 95% CI of [0.9616, 0.9721] (2,000 row resamples, seed 0).

The confirmation score is 0.004 higher than development. The two numbers are not directly comparable estimates:

- The confirmation model trained on 16,000 rows, not 12,800.
- 4,000 rows is a small sample.
- The development figure is the selection-biased one.

Either way, the holdout gives no sign that development selection over-fitted.

**Per class:**

| Class | Confirmation precision | Recall | F1 | Support | Development F1 |
|---|---|---|---|---|---|
| healthy | 0.9367 | 0.9665 | 0.9514 | 1,164 | 0.9436 |
| imbalance | 0.9649 | 0.9417 | 0.9532 | 789 | 0.9549 |
| misalignment | 0.9708 | 0.9817 | 0.9762 | 711 | 0.9739 |
| bearing_fault | 0.9874 | 0.9578 | 0.9724 | 735 | 0.9657 |
| looseness | 0.9849 | 0.9784 | 0.9816 | 601 | 0.9775 |

**Confirmation confusion matrix** (rows are true labels, columns are predictions, both in contract order):

```
              healthy  imbalance  misalign  bearing  looseness
healthy          1125         21         8        8          2
imbalance          40        743         6        0          0
misalignment        5          6       698        0          2
bearing_fault      25          0         1      704          5
looseness           6          0         6        1        588
```

The main errors are the same as in development: imbalance predicted as healthy (40) and bearing_fault predicted as healthy (25).

Artifacts are in `reports/phase05/confirmation/`: `confirmation_metrics.json`, `confirmation_predictions.csv` (with probabilities), `class_report.csv` and `confusion_matrix.csv`.

## 3. Confirmation-holdout integrity

**Verified before scoring.** The holdout rows' labels were used only for:

1. stratifying the Phase 1 split (by design)
2. Phase 1's check that class proportions match across folds and the holdout
3. Phase 1's descriptive class counts over all 20,000 training rows (`DATA_PROFILE.md`)

**Never used for:**

- feature design (Phase 3 hypotheses came from development OOF errors)
- model fitting, feature caching or any OOF prediction (every Phase 2–4 artifact check confirms no holdout rows)
- the Phase 4 rules or the selection decision

The holdout was scored **once**. `scripts/train_final.py confirm` refuses to run again once its metrics file exists.

**Limitation:** the class counts in (1)–(3) touched holdout labels in aggregate. This is standard stratification and does not depend on any model.

## 4. Final training (all 20,000 training rows)

`scripts/train_final.py full` fitted the identical pipeline on 20,000 rows: development plus the former holdout.

- **Training label counts:** healthy 5,821, imbalance 3,945, misalignment 3,553, bearing_fault 3,675, looseness 3,006
- **Fit:** early stopping active, 79 iterations, 14.6 s fit time, peak working set 193 MB
- **Model:** `models/phase05/final_model.joblib` (1,565,589 bytes, SHA-256 `206d7774d16ef938f0d02261e53590259aa2a8da0df9536f9e5d65cb5b5a0e09`). It is **local only**, because `models/` is git-ignored. Regenerate it with the command in section 7; the result is deterministic (section 6).
- **Manifest:** `reports/phase05/final_artifact_manifest.json`
- **No training-set score is reported:** it would not be an unbiased estimate.

## 5. Submission

| Item | Value |
|---|---|
| File | `submissions/factory_doctor_final-p3-002.csv` |
| SHA-256 | `3902c1c72853b922f71a4aae00aaa50049b6b2e17539de7ff014ee71cb386585` |
| Size | 206,146 bytes |
| Format | `id,label`; 10,000 rows; every test id once, in `test_machines.csv` order; five allowed labels only; no missing values, index column or BOM |
| Validation | `reports/phase05/submission_validation.json`: 11/11 PASS (independent csv-module reread). `scripts/validate_submission.py` also passes. |
| Predicted counts (diagnostic only) | healthy 3,107, imbalance 1,890, misalignment 1,789, bearing_fault 1,746, looseness 1,468 |
| Test probabilities | `reports/phase05/test_probabilities.csv` (max deviation of row sums from 1 is 4.4e-16) |

The predicted counts are diagnostics, not evidence of correctness, and were not adjusted toward the training proportions. Test performance is **unknown** until the organizer scores the file.

## 6. Verification (`scripts/verify_phase5.py`: 26/26 PASS, `reports/phase05/phase5_verification.json`)

- **Submission:** 11 format and id checks.
- **Fresh-process reproduction:**
  - `predict.py` reloaded the saved model and recomputed the test features without the cache. The submission was byte-identical, and probabilities matched to within 1e-7 (the storage precision).
- **Refit determinism:**
  - An independent 20,000-row refit gave identical labels, a maximum probability difference ≤ 1e-12, and the same n_iter (79).
  - The saved model's SHA-256 matches the manifest.
- **Confirmation artifacts:**
  - exactly the 4,000 holdout rows
  - labels match `train_machines.csv`
  - metrics recompute exactly
  - fitted on 16,000 rows
- **Integrity:**
  - raw-input SHA-256 and split checksum unchanged
  - no absolute machine paths in the config or manifests
  - the model bundle holds only the estimator, class order, feature names and config hash
- **Runs in this phase:** `verify_inputs.py` (0 required errors, manifest hash matches) and `verify_splits.py` (48/48) both passed before the confirmation.

## 7. Reproduction

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:FACTORY_DOCTOR_DATA_DIR = "<folder with the organizer files>"
.\.venv\Scripts\python.exe scripts\train_final.py confirm   # one-time; refuses to rerun once reports\phase05\confirmation exists
.\.venv\Scripts\python.exe scripts\train_final.py full      # ~15 s fit (+ ~1-2 min feature extraction without cache)
.\.venv\Scripts\python.exe scripts\predict.py               # writes and validates the submission
.\.venv\Scripts\python.exe scripts\validate_submission.py submissions\factory_doctor_final-p3-002.csv
.\.venv\Scripts\python.exe scripts\verify_phase5.py         # 26 checks, ~1 min with cached features
```

- **Environment:** Python 3.13.5; numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0. CPU only, peak memory about 200 MB.
- **Inputs:** test labels are neither needed nor used. No hidden local files are needed beyond the organizer inputs.

## 8. Known limitations

- **Label noise:** the organizer reports about 1% noisy training labels. None were relabelled, and the confirmation score includes that noise.
- **Public test set:** the 30% public leaderboard split is a small, noisy sample. Private-leaderboard performance cannot be predicted from development or confirmation scores.
- **Weak spots:** imbalance and bearing_fault rows predicted as healthy remain the largest error sources.
- **Reproducibility:** verified on one Windows machine with pinned versions. Other BLAS or OS builds were not tested.
- **Model storage:** the model binary is not in Git. It is regenerated deterministically.

## 9. Post-release review: improvement cycle 1, round 3 (2026-12-03)

- **Verdict:** NO PROMOTION. The pipeline, model and submission in sections 1–5 remain the release artifacts. Nothing was refitted, no new submission was generated, and the confirmation holdout was **not** re-scored.
- **Candidates reviewed** (5-fold development OOF, 16,000 rows; selection-biased, 19 configurations scored on the same folds):
  - i1-c0 (p3-002 with explicit early stopping): 0.9631 / 0.9603, byte-identical to p3-002.
  - Best alternative i1-e3 (nested noisy-label zero-weighting): 0.9636 / 0.9609. Δ +0.0005, CI −0.0009 to +0.0019, 3/5 folds, 5.03× training cost. Not promoted.
  - The other runs (E1, E1-ab, E2a, E2b) were rejected or not promoted. See `phases/03_iterative_optimization/IMPLEMENTATION_REPORT_R2.md`.
- **Independent re-verification of this release:**
  - The saved model reproduced `submissions/factory_doctor_final-p3-002.csv` exactly in a fresh process without the feature cache: 10,000/10,000 labels; probabilities within 5e-9 of `reports/phase05/test_probabilities.csv`.
  - The file has 10,000 rows, columns `id,label`, test ids in `test_machines.csv` order, no duplicates or blanks, and the five allowed labels only. SHA-256 unchanged (`3902c1c7…b386585`).
  - Raw-input and split hashes match their manifests. Feature code is unchanged since p3-002, and known-signal checks of the harmonic, filter and envelope features pass.
- **Public leaderboard:** 0.9733 is user-reported. Which file produced it is not yet recorded in `UPLOAD_RECORD.md`. No new public score exists.
- **Compliance (owner action):** the GitHub repository was publicly reachable on 2026-12-03. PROBLEM_STATEMENT.md line 134 forbids sharing code, predictions or labels between teams. Make it private.
