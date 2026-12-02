# Phase 1 — Data Integrity & Leakage Audit

**Status:** COMPLETE (2026-12-02). No model trained. Accuracy: NOT RUN. Macro-F1: NOT RUN.

| Item | Value |
|---|---|
| Data manifest hash | `e6e64f9c2998f72401b0a5bd374e3899e9cda8c2bf64152286fbbe8eec583c31` (unchanged from setup-001) |
| Split hash (SHA-256 of `reports/splits/train_assignments.csv`) | `58b330a454af7c4eb18776d9e2efe6c058f578d2e41b32cd7001c7d66fa8a548` |
| Split config | `configs/validation.json` |
| Detailed numbers | [DATA_PROFILE.md](DATA_PROFILE.md), `reports/data_profile.json` |
| Check results | `reports/setup_verification.json` (input checks), `reports/phase1_verification.json` (48 split/loader checks) |

## 1. Input integrity (all eight files)

`scripts/verify_inputs.py` was rerun with its reports written to a scratch folder, so the accepted manifest was not overwritten. All required checks passed (0 errors). Every file's size and SHA-256 matched `reports/input_manifest.json`, so no input changed.

- **Schemas match the specification exactly.** No CSV cell is missing. All numeric columns are numeric and finite. Categories are limited to the documented values.
- **Train class counts** match the expected values: healthy 5821, imbalance 3945, bearing_fault 3675, misalignment 3553, looseness 3006.
- **IDs:** 20,000 unique in train and 10,000 unique in test, with no overlap. `sample_submission.csv` IDs equal the test IDs in the same order. Its labels are all `healthy` placeholders, not ground truth.
- **Bearings:** the six `bearing_model` keys (`6205`, `6206`, `6305`, `6308`, `NU206`, `22310`) are unique. They are kept as strings, and every train and test row resolves to one of them.
- **Signals:** both arrays were scanned in full in batches and converted to float32. All values are finite and no signal is constant. There are no exact duplicates within train, within test, or between them.

## 2. Distributions (summary; tables in DATA_PROFILE.md)

- **Classes:** healthy 29.1%, imbalance 19.7%, bearing_fault 18.4%, misalignment 17.8%, looseness 15.0%. The imbalance between classes is moderate.
- **Categories:** machine_type, bearing_model and sensor_mount proportions agree between train and test within about 1 percentage point (pp). The six bearing models each cover roughly 16–17% of rows; sensor mount is about 70% bearing_housing.
- **Numeric columns:** train and test ranges and quantiles nearly coincide. The largest two-sample KS statistic is 0.017 (age_years); no material covariate shift was observed.
- **Signal amplitude:** median std is about 0.071 g; p99 is 0.34 g in train and 0.35 g in test. Peak |x| reaches 1.64 g in train and 1.85 g in test. True RMS, sqrt(mean(x²)), differs from std by at most 0.0017 g, because per-row means are near zero (|mean| ≤ 0.026 g). The starter notebook's `rms` feature is really std; that difference is left to Phase 2. Kurtosis ranges from about −1.7 to 7.6.

## 3. Row alignment: documented vs. evidenced

- **Documented:** the organizer states that CSV row *i* is NPY row *i*. The NPY files contain no IDs, so this pairing can't be proven from the files alone. Matching row counts (20,000 and 10,000) are necessary but **do not prove** semantic alignment.
- **Independent evidence (no labels used):**
  - Each signal's spectrum was checked for a peak at its own CSV `rpm/60` Hz.
  - With the documented pairing, 100% of train and test rows have a 1X peak above 5× the spectral median. The median ratio is about 76.
  - Under a random re-pairing (the control), only about 34% of rows pass, with a median ratio of about 3.
  - This strongly supports the positional pairing. It still isn't proof of row-level identity: a few rows swapped between machines with similar rpm would not be detected.
- **Loader guarantees, tested:**
  - `row_index` is assigned before any transformation.
  - The bearing join preserves the row order of shuffled and subset frames.
  - Signals fetched after a join exactly match the raw NPY rows at the same positions.

## 4. Fixed validation protocol

- **Confirmation holdout:** 4,000 rows, a stratified 20% split (`train_test_split`, `random_state=42`).
- **Development set:** the other 16,000 rows, divided into 5 stratified folds of 3,200 (`StratifiedKFold`, `shuffle=True`, `random_state=42`).
- **Checks:** the holdout and development sets are disjoint by row_index and by id, and together cover all rows. Each development row is in exactly one fold, and holdout rows have no fold. All five classes appear in every fold and in the holdout, each within 0.5 pp of the overall class share.
- **Reproducible:** regenerating the split gives byte-identical output. `make_splits.py` refuses to overwrite a split file that differs (tested with a tampered copy).
- **No grouping:** there are zero exact-duplicate signals and zero duplicate metadata rows (all 8 non-ID columns), within or across splits. Nothing indicates shared machines, so no group constraint is applied. Machine_type and bearing_model are not grouped on, because repeated categories alone are not evidence of dependence.
- **Holdout use:** the holdout is used for Phase 1 integrity checks and for **one** final evaluation in Phase 5. Never use it for model, feature, ensemble or threshold selection.

## 5. Limits of the duplicate checks

The duplicate checks compare the float16 bytes of whole rows, which only catches **exact** copies. They would miss:

- near-duplicates (the same recording re-scaled, shifted, cropped or re-noised)
- several recordings of one physical machine with different metadata
- hidden time or batch structure

The absence of exact duplicates and of duplicate metadata rows lowers leakage risk. It does not rule leakage out.

## 6. Leakage checklist for all later phases

| Risk | Rule | Status |
|---|---|---|
| IDs | `id` is never a feature. Train IDs all start `FD` and test IDs `FX`, so the prefix alone reveals the split. `row_index`, partition and fold are not features either. | Enforced by `feature_columns()`; verified |
| Preprocessing fitted outside training folds | Scalers, encoders, PCA, feature selection, target/class statistics and normalization by machine type must be fitted on the training fold only, then applied to validation, holdout and test | Contract (EVALUATION_CONTRACT.md) |
| Duplicate observations | No exact duplicates exist. Near-duplicates have not been tested; investigate if CV and leaderboard scores diverge unexpectedly | Checked (exact) |
| Holdout reuse | The confirmation holdout is evaluated once, in Phase 5. Each look is logged in EXPERIMENT_LOG.md | Protocol |
| Label-derived features | No feature may use `label`, out-of-fold target encodings fitted on validation rows, or per-class statistics computed beyond the training fold | Contract |
| Test data | Test rows are never used for fitting or label inference. Unsupervised statistics over test are disallowed unless declared and logged | Contract |
| Label noise (~1%) | Labels are not corrected and samples are not dropped automatically. Any noise-handling method must be applied within training folds only and logged | Contract |
| Sample submission | Its labels are placeholders, never targets | Verified |

## 7. Reproduce

```powershell
.\.venv\Scripts\python.exe scripts\verify_inputs.py --reports-dir <scratch>   # compare manifest with reports/input_manifest.json
.\.venv\Scripts\python.exe scripts\make_splits.py                             # reuses the split if identical, fails if different
.\.venv\Scripts\python.exe scripts\verify_splits.py                           # 48 split + loader checks
.\.venv\Scripts\python.exe scripts\profile_data.py                            # regenerates DATA_PROFILE.md / data_profile.json
```
