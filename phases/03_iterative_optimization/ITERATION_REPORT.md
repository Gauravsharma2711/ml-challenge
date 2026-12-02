# Phase 3, iteration 1: report

**Status:** COMPLETE (2026-12-02). 6 budgeted experiments, 1 ablation and 1 reproducibility rerun. **Confirmation holdout: NOT EVALUATED.** No test predictions and no uploads.

The plan, budget and promotion policy were fixed beforehand in [ITERATION_PLAN.md](ITERATION_PLAN.md). Every score below is an aggregate out-of-fold (OOF) score on the 16,000 development rows, using the fixed Phase 1 folds (split `58b330a4…a548`).

> **Optimism warning:** 7 configurations were selected on the same development folds. The incumbent's development score is therefore biased upward. The confirmation holdout (Phase 5) is the unbiased check, and nothing here predicts leaderboard movement.

## Results

| Experiment | Change (vs. its parent) | OOF macro-F1 | OOF Accuracy | Δ macro-F1 [95% CI] | Folds improved | Decision |
|---|---|---|---|---|---|---|
| baseline_v2 | Phase 2 incumbent | 0.8458 | 0.8441 | — | — | starting reference |
| **p3-001** | + order_spectrum (28 features) | 0.9565 | 0.9530 | **+0.1107** [+0.1057, +0.1159] | 5/5 | **accepted** |
| **p3-002** | + bearing_envelope (19 features), on p3-001 | **0.9631** | **0.9603** | **+0.0066** [+0.0047, +0.0084] | 5/5 | **accepted → incumbent** |
| p3-003 | in-fold machine_type × mount median normalization (model wrapper), on p3-002 | 0.9642 | 0.9616 | +0.0011 [−0.0002, +0.0024] | 4/5 | retained as alternative (CI includes 0; Δ below +0.003) |
| p3-004 | + time_shape (7 features), on p3-002 | 0.9631 | 0.9603 | −0.0000 [−0.0010, +0.0010] | 3/5 | rejected |
| p3-005 | class_weight=None (model only), on p3-002 | 0.9626 | 0.9598 | −0.0005 [−0.0019, +0.0007] | 2/5 | rejected |
| p3-006 | lr 0.03, max_iter 1000 (model only), on p3-002 | 0.9630 | 0.9603 | −0.0001 [−0.0010, +0.0009] | 3/5 | rejected |
| p3-ab1 | ablation: p3-002 minus order_spectrum | 0.8523 | 0.8516 | −0.1109 [−0.1160, −0.1058] vs p3-002 | 0/5 | ablation (confirms the order family) |

The paired statistics are a row bootstrap of the macro-F1 difference (2,000 resamples, seed 0) and an exact McNemar test (all in `comparison.json`). OOF rows are not independent test draws, so the CIs are descriptive.

## New incumbent: p3-002

`configs/experiments/p3-002.json` uses 69 features: the 22 baseline_v2 features, 28 order-spectrum features and 19 bearing-envelope features. The model is unchanged from the starter: `HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, class_weight='balanced', random_state=0)`.

**Scores:**

- OOF macro-F1 **0.9631** and Accuracy **0.9603**.
- Mean fold macro-F1 0.9631 ± 0.0022; per fold 0.9597, 0.9635, 0.9627, 0.9643, 0.9655.
- Change from the Phase 2 incumbent: **+0.1173 macro-F1** and **+0.1162 Accuracy**. Every class improves.

| class | precision | recall | F1 | support | F1 change vs baseline_v2 |
|---|---|---|---|---|---|
| healthy | 0.9237 | 0.9644 | 0.9436 | 4657 | +0.148 |
| imbalance | 0.9669 | 0.9433 | 0.9549 | 3156 | +0.025 |
| misalignment | 0.9756 | 0.9722 | 0.9739 | 2842 | +0.117 |
| bearing_fault | 0.9831 | 0.9490 | 0.9657 | 2940 | +0.035 |
| looseness | 0.9807 | 0.9742 | 0.9775 | 2405 | +0.263 |

**Confusion matrix** (rows = true, columns = predicted, in class order):

```
               healthy  imbalance  misalign  bearing  looseness
healthy           4491         88        34       32         12
imbalance          165       2977        14        0          0
misalignment        52         13      2763        1         13
bearing_fault      128          1         0     2790         21
looseness           26          0        21       15       2343
```

**Remaining errors** are almost all faults predicted as healthy: imbalance → healthy 165, bearing_fault → healthy 128, and healthy → imbalance 88. The organizer says about 1% of training labels are wrong between look-alike classes, which could account for part of these. Nothing was relabelled.

## Slices for p3-002 (`reports/phase03/p3-002/slice_report.csv`)

- **Sensor mount (bearing_fault):**
  - bearing_housing: recall **0.971** (n = 2,043 bearing-fault rows). It was 0.943 with p3-001.
  - motor_base: recall **0.899** (n = 897). It was 0.832 with p3-001.
  - The envelope family helped the motor_base slice most, but it is still the weakest bearing slice, as the physics predicts (weaker knocks, more noise).
- **Macro-F1 by mount:** bearing_housing 0.970 (n = 11,251), motor_base 0.947 (n = 4,749).
- **Machine type:** compressor 0.954 (n = 3,189), conveyor_motor 0.962 (3,544), fan 0.965 (4,132), pump 0.968 (5,135).
- **Bearing models:** macro-F1 0.958–0.967 across all six (n about 2,630–2,705 each). Bearing-fault recall ranges from 0.933 (6205) to 0.963 (22310).
- **RPM bins:** macro-F1 0.958–0.970. The lowest is ≥ 2,400 rpm (0.9575, n = 5,111). Below 1,200 rpm it is 0.962; this slice was 0.794 for baseline_v2.
- **Load bins:** macro-F1 0.960–0.967.

## Feature families (all deterministic per row; nothing fitted across rows)

- **order_spectrum** (`src/factory_doctor/order_spectrum.py`, 28 features):
  - **Spectrum:** Hann-windowed, mean-removed single-sided amplitude spectrum (DC and Nyquist not doubled) with 1 Hz bins and no zero-padding.
  - **Orders:** peak amplitude at 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9 and 10 × rpm/60. Each target reads the window ± max(1 Hz, 1% × f), which covers non-integer targets and the ±0.5% tachometer error.
  - **Ratios:** 2X/1X, 3X/1X, Σ(3–10X)/1X and Σ(half-orders)/1X, plus 1X and 2X relative to the median noise floor over 1–399 Hz.
  - **Shape of the spectrum:** harmonic power concentration, flatness, normalized entropy, centroid and floor.
  - **Hum controls:** 50 Hz and 100 Hz amplitudes, and the distance of 1X and 2X from those lines.
  - **Guards:** absolute amplitudes are kept alongside the ratios. Denominators get eps = 1e-6 g. A window outside [1, 1023] Hz raises instead of reading a wrong bin. The highest window used is 10X at 3,613 rpm, about 608 Hz.
- **bearing_envelope** (`src/factory_doctor/bearing_envelope.py`, 19 features):
  - **Filtering:** band-pass 400–1,000 Hz, Butterworth order 4, second-order sections, zero-phase `sosfiltfilt` with odd padding. The measured gain is 1.0 at 700 Hz and about 0.707 at the band edges.
  - **Envelope:** Hilbert envelope, mean removed, Hann window (instead of trimming, which would break the 1 Hz bins), then the amplitude spectrum.
  - **Targets:** BPFO, BPFI and 2×BSF, plus their second harmonics, from each row's rpm and bearing geometry (joined many-to-one by the loader). Also BPFI ± shaft sidebands, 2×BSF ± cage sidebands and shaft 1X in the envelope.
  - **Other features:** SNR relative to the median envelope floor over 5–499 Hz, band RMS, band kurtosis, envelope RMS and envelope crest.
  - **Bounds:** the highest target, 2×BPFI at maximum rpm plus 1% tolerance, is 934 Hz, below the 1,023 Hz limit (checked).
- **time_shape** (7 features, rejected): peak-to-peak, asymmetry, positive/negative peak ratio, clip fraction, impulse factor, shape factor and margin factor.
- **Known-signal tests** (`scripts/verify_phase3.py`):
  - a tone at a non-integer frequency reads within Hann scalloping limits; an on-bin tone reads within 2%
  - pure DC gives no order amplitude; the Nyquist bin is not doubled
  - out-of-range windows raise
  - synthetic 700 Hz bursts repeating at BPFO give a BPFO SNR above 5 and above 3× the BPFI SNR, while plain noise stays below 3
  - clipped and lopsided waveforms move their time-shape indicators

## What was learned

1. **Running-speed-aware spectra were the decisive change** (+0.111). The ablation confirms it: removing the order family from p3-002 loses 0.111. Looseness F1 went from 0.715 to 0.978, and healthy and misalignment improved by more than 0.11 each.
2. **Envelope features give a smaller but robust gain** (+0.0066, 5/5 folds), mostly on bearing_fault (+0.023 F1) and the motor_base slice.
3. **Normalizing by machine-type median** (fitted inside each fold) is directionally positive but not established. It is kept for Phase 4 diversity.
4. **No gain from:** time-domain shape features (redundant once the harmonics are in), removing class weighting, or a smaller learning rate with more iterations (twice the iterations, same score). The model isn't limited by step size or class weighting.

## Deviations from the plan

- The planned p3-003 ("combine 001 and 002") was redundant, because experiments ran one after another and p3-002 already combined them. That slot went to the deferred in-fold normalization item, which targets the largest remaining error. The budget of 6 was kept.
- **Cost ratios:** p3-005 and p3-006 used the feature cache (feature time about 0.2–0.3 s), so their cost ratios understate feature cost. Their fit times are comparable.
- **Source snapshot hashes differ between runs.** The snapshot covers every file under `configs/`, and each new experiment config changes it. The only code edits between runs were a console-print fix in `run_experiment.py` after p3-001, and `models.py` added for p3-003. Neither affects p3-002's features or model. The final reproducibility rerun used the end-of-iteration code.

## Reproducibility and integrity

- **p3-002 rerun with `--no-cache`:** identical labels for all 16,000 rows, max probability difference 0.0, identical fold scores and early-stopping iterations (65, 62, 71, 74, 59). See `reports/phase03/p3-002_reproducibility.json`. Same machine only.
- **`reports/phase03/phase3_verification.json`: 48/48 PASS.** It covers:
  - unit checks on known signals
  - finite features in original order for train and test
  - no id, row_index, label or split predictors
  - identical features without labels, with scrambled IDs, and with a different batch size
  - OOF coverage and leakage checks, and metrics that recompute from the saved OOF files, for all 7 runs
  - raw-input SHA-256 and split assignments unchanged
- **Phase 2 checks rerun after the shared-code changes:** 61/61 PASS (the baseline feature cache keys are unchanged).
- **Runtime:** the incumbent extracts features in about 11–14 s for 20,000 rows and fits in about 62–64 s for 5 folds. Peak working set is about 333 MB.

## Recommendation

**Advance to Phase 4.**

- The agreed budget is used up.
- The last four substantive changes (p3-003 to p3-006) gave no reliable gain.
- Complementary candidate OOF predictions exist: p3-002 (incumbent), p3-003 (in-fold normalization) and p3-006 (a different boosting trajectory), all on identical rows and folds.

If one more bounded Phase 3 iteration is preferred instead, the specific next hypothesis is **fault-vs-healthy separation on motor_base and imbalance rows**. Bearing-fault recall at motor_base is 0.899, and 165 imbalance rows are predicted healthy. The candidates are:

- envelope features from a second, lower band (for example 250–600 Hz), tested as one change
- a 1X amplitude-to-load-normalized feature

## Artifacts

- Per experiment, `reports/phase03/<id>/`: `metrics.json`, `oof_predictions.csv`, `class_report.csv`, `confusion_matrix.csv`, `config.json`, `comparison.json`, `slice_report.csv`
- Configs: `configs/experiments/p3-00{1..6}.json` and `p3-ab1.json`
- Code:
  - `src/factory_doctor/{order_spectrum,bearing_envelope,time_shape,comparison,models}.py`
  - `src/factory_doctor/features.py` (composite feature sets, keyed cache)
  - `scripts/{run_experiment,verify_phase3}.py`
- Provenance:
  - starting commit `ee348cc` (Phase 2; pushed to origin/main during the iteration)
  - input manifest `e6e64f9c…`; split `58b330a4…`
  - seeds: split 42, model 0
  - Python 3.13.5; numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1
  - config and source hashes in each `metrics.json`
