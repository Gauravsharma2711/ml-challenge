# Phase 2 — Baseline & Evaluation Harness

**Implementation status:** COMPLETE (2026-12-02). Confirmation holdout: **NOT EVALUATED**. No test predictions, no full-data refit, no upload.

Every number comes from 5-fold out-of-fold (OOF) evaluation on the **16,000 development rows**, using the fixed Phase 1 folds (split `58b330a4…a548`). These are **not** the notebook's original single-split score and not independent confirmation. A small development gain does not guarantee a leaderboard gain.

## Results

| Experiment | Aggregate OOF macro-F1 | OOF Accuracy | Mean fold macro-F1 | Fold SD | Decision |
|---|---|---|---|---|---|
| majority_reference | 0.0902 | 0.2911 | 0.0902 | 0.0000 | reference |
| baseline_v1 | 0.8443 | 0.8425 | 0.8443 | 0.0077 | superseded (provisionally) |
| baseline_v2 | **0.8458** | **0.8441** | 0.8458 | 0.0092 | **provisional incumbent** |

- **Aggregate OOF** = one score over all 16,000 OOF predictions. **Mean fold** = the average of the five per-fold scores, with the sample SD (ddof = 1). The two happen to coincide here to 4 decimals.
- **Per-fold macro-F1:**
  - v1: 0.8426, 0.8453, 0.8426, 0.8348, 0.8562
  - v2: 0.8400, 0.8469, 0.8481, 0.8348, 0.8592
- **Majority reference:** every fold's training rows have `healthy` as the majority, so it predicts `healthy` for everything. Healthy F1 is 0.4509 and the other classes score 0.

### v2 vs v1 (identical folds, identical classifier)

- **OOF macro-F1:** +0.0015. **OOF accuracy:** +0.0016. Every class's F1 rises by 0.001–0.002.
- **Folds:** v2 is better in 3 of 5 (deltas −0.0026, +0.0016, +0.0055, −0.0000, +0.0030).
- **Paired, row-level comparison:**
  - v2 is right where v1 is wrong on 249 rows; the reverse happens on 224. Exact McNemar test: p = 0.27.
  - The bootstrap 95% CI for the macro-F1 difference is [−0.0010, +0.0042] (2,000 resamples, seed 0).
- **Decision:** baseline_v2 is the **provisional** incumbent. Its OOF macro-F1 is higher, Accuracy does not trade off (it also rises), and it computes RMS correctly. **The improvement is within noise and is not established.** Both are effectively equal; v2 is kept because its definitions are correct, not because it is proven better.

### Per-class (OOF, baseline_v2)

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| healthy | 0.7882 | 0.8033 | 0.7957 | 4657 |
| imbalance | 0.9416 | 0.9195 | 0.9304 | 3156 |
| misalignment | 0.8661 | 0.8487 | 0.8573 | 2842 |
| bearing_fault | 0.9636 | 0.9003 | 0.9309 | 2940 |
| looseness | 0.6830 | 0.7497 | 0.7148 | 2405 |

Confusion matrix for baseline_v2, in class order (rows = true, columns = predicted):

```
               healthy  imbalance  misalign  bearing  looseness
healthy           3741         88       156       74        598
imbalance          166       2902        68        0         20
misalignment       186         74      2412        1        169
bearing_fault      231          4         8     2647         50
looseness          422         14       141       25       1803
```

The dominant error is **healthy ↔ looseness** (598 + 422 rows). Next come bearing_fault → healthy (231) and misalignment ↔ looseness/healthy. Full matrices for every run are in `reports/phase02/<run>/confusion_matrix.csv`.

## Runtime and memory (one process per run, Windows 11, Python 3.13.5)

| Run | Feature extraction (20,000 rows, uncached) | Fit, 5 folds | Predict, 5 folds | Peak working set |
|---|---|---|---|---|
| majority_reference | 3.6 s | 0.05 s | <0.01 s | 264 MB |
| baseline_v1 | 3.6 s | 23.6 s | 0.54 s | 264 MB |
| baseline_v2 | 3.6 s | 24.5 s | 0.57 s | 264 MB |

Signals are read in batches of 1,000 rows from a memory map, so the full float32 array (about 160 MB) is never held at once.

## Features

`src/factory_doctor/features.py` produces 22 float64 columns in this fixed order:

```
rms, peak, crest, kurtosis, skew, p01, p99,
band_0_50, band_50_100, band_100_200, band_200_400, band_400_1025,
rpm, load_pct, power_kw, age_years, temperature_c, motor_base, pump, fan, compressor, conveyor_motor
```

- **baseline_v1 (faithful):**
  - These are the notebook's `simple_features`: float32 signals, `S = |rfft(x)|²`, bands as `log(S[:, a:b].sum() + 1e-9)` over half-open FFT-bin (= Hz) ranges, scipy kurtosis (Fisher, biased) and skew, percentiles 1 and 99, and the notebook's one-hot order.
  - **Verified identical** to the notebook's own function: its definition was compiled from the notebook source and run on all 20,000 rows (max abs difference 0.0). No notebook training cell was run.
- **baseline_v2 (controlled correction):**
  - `rms = sqrt(mean(x²))` and `crest = peak / true RMS`. Nothing else changes; verified column by column.
  - The notebook's `rms` is the **standard deviation**, which removes the per-row mean. True RMS ≥ std, and the two differ when a signal has a DC offset. In this data the means are small (|mean| ≤ 0.026 g), which fits the small effect observed.
- **Known-signal tests:**
  - For a constant 2.0 signal: v1 gives std 0 and crest = inf (undefined); v2 gives RMS 2 and crest 1.
  - For a unit sine: v2 gives RMS 1/√2 and crest √2.
  - Adding a +0.5 offset changes v2's RMS to √0.75, while v1 is unchanged.
  - A 30 Hz unit tone puts log(1024²) into `band_0_50`.
- **Zero denominators:** neither variant guards them, to stay faithful. Any non-finite feature (for example from a constant or all-zero signal) makes extraction fail with the row and column named. On the real data, all 20,000 rows give finite features in both variants (Phase 1 found no constant signals).
- **Leakage:** features never read `id`, `label`, `row_index` or the split columns. Dropping the labels and scrambling the IDs gives identical features. Rows stay mapped through the index (`row_index`).
- **Cache:** `cache/features/*.npz` is git-ignored. Its key covers the input-manifest hash, the split, the feature config, `FEATURE_CODE_VERSION` and the column list. A key mismatch fails with "stale … delete it and rerun". The reported runs used `--no-cache`.
- **Deviation from the notebook:** features are computed in row batches, which gives identical results to the notebook's whole-array computation (verified). Nothing else differs.

## Harness

`src/factory_doctor/evaluation.py` and `scripts/evaluate_baseline.py`:

- **Inputs:** the fold assignments are loaded only after their SHA-256, the input-manifest hash and the id↔row_index pairing are checked. Holdout rows are dropped before anything else.
- **Per fold:** a fresh estimator is built from the config, fitted on the other 4 folds (12,800 rows) and asked to predict only the held-out fold (3,200 rows). There is no learned preprocessing.
- **Probabilities:** columns are explicitly reordered from `estimator.classes_` to the contract order. Predicted labels come from `estimator.predict`.
- **Classifier:** the starter's `HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, class_weight='balanced', random_state=0)`. Resolved defaults that matter:
  - With `early_stopping='auto'` and 12,800 training rows (> 10,000), early stopping is **active**, using `validation_fraction=0.1`, `n_iter_no_change=10` and `scoring='loss'`. Its internal validation split comes only from that fold's training rows. It stopped after 93–130 iterations.
  - Other defaults: `max_leaf_nodes=31`, `l2_regularization=0.0`, `categorical_features='from_dtype'` (all features numeric).
  - The full parameter list is in each `metrics.json`.
- **OOF checks, all passing:**
  - one prediction per development row
  - no holdout rows
  - probabilities finite, summing to 1, in contract column order
  - id↔row_index pairing and folds matching the split file
  - saved metrics recomputing exactly from the saved OOF file
- **Metrics:** `f1_score(..., labels=CLASS_ORDER, average='macro', zero_division=0)`.

## Reproducibility

`verify_phase2.py` reran baseline_v2 from scratch (`--no-cache`) with the same environment and seeds:

- all 16,000 predicted labels identical
- probabilities identical (max abs difference 0.0 at the 8 significant digits saved)
- identical fold scores and early-stopping iteration counts

All three configs were run four times during this phase (cached and uncached), and the scores were the same every time. **Not tested:** different machines, operating systems, CPU instruction sets or library versions. Floating-point differences across platforms are possible.

## Verification summary

`reports/phase02/phase2_verification.json`: **61/61 PASS**. It covers:

- formula tests and notebook equivalence
- label and ID independence, and batch-size invariance
- stale-cache, missing-column, modified-split, mismatched-manifest and wrong-split-hash failures
- OOF artifact checks for all three runs
- the reproducibility rerun
- the submission validator: `sample_submission.csv` valid as a **format fixture only**; rejected duplicate IDs, an invalid label, missing rows, an extra ID, wrong column order, a missing value, and shuffled order
- raw-input SHA-256 and split checksum unchanged

## Provenance

| Item | Value |
|---|---|
| Starting commit | `16d69b9c1794387a3affdaed608a803a0f081304` (main; experiment code uncommitted at run time) |
| Source snapshot (src/, scripts/, configs/ .py/.json) | `674f4eb5cb96212075579daa2d690a360ba1f7106ccfc34a74f6905a483c212e` |
| Input manifest | `e6e64f9c2998f72401b0a5bd374e3899e9cda8c2bf64152286fbbe8eec583c31` |
| Split hash | `58b330a454af7c4eb18776d9e2efe6c058f578d2e41b32cd7001c7d66fa8a548` |
| Config SHA-256 | majority `ac9d656c…`, v1 `626f8eae…`, v2 `0ff036e9…` (full values in each `metrics.json`) |
| Seeds | split 42 (Phase 1); model `random_state=0` |
| Environment | Python 3.13.5; numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1 |

## Commands

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_baseline.py --config configs\majority_reference.json --no-cache
.\.venv\Scripts\python.exe scripts\evaluate_baseline.py --config configs\baseline_v1.json --no-cache
.\.venv\Scripts\python.exe scripts\evaluate_baseline.py --config configs\baseline_v2.json --no-cache
.\.venv\Scripts\python.exe scripts\compare_baselines.py
.\.venv\Scripts\python.exe scripts\verify_phase2.py            # includes the reproducibility rerun
.\.venv\Scripts\python.exe scripts\validate_submission.py <path-to-submission.csv>
```

## Hypotheses for Phase 3 (ranked)

1. **Order-tracked harmonics:** spectrum amplitudes at 0.5X–10X of `rpm/60`, plus ratios such as 2X/1X and Σ(3X–10X)/1X. These target the dominant healthy ↔ looseness confusion, and misalignment.
2. **Bearing envelope spectrum:** band-pass about 400–1,000 Hz, take the Hilbert envelope, and read peaks at BPFO, BPFI and 2×BSF × `rpm/60` from `bearings.csv`. This targets bearing_fault recall (0.90) and the bearing_fault → healthy errors.
3. **Look-alike handling:** flag 50/100 Hz electrical hum coinciding with 1X/2X, and fan blade-pass tones. This targets false misalignment and looseness calls.
4. **Per-machine-type and mount normalization** of amplitude features, fitted within training folds only.
5. After that: a different model family or a 1D CNN on the log spectrum. That comes only after the feature work above, per the phase plan.
