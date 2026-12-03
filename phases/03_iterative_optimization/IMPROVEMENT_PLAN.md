# Improvement cycle, round 1 of 3: architecture and error diagnosis

**Status:** Design complete and **implementation-ready for batch 1**. No model was trained in this round.

- **Written:** 2026-12-03
- **Starting commit:** `5bee7af` (main = origin/main)
- **Diagnosis:** `scripts/diagnose_round1.py` writes `reports/improvement_r1/error_diagnosis.json`. It is read-only and trains no classifier.
- **References and licenses:** `REFERENCE_REGISTER.md`

## 1. Score ledger (kept separate)

| Score | Value | Source / status |
|---|---|---|
| Public leaderboard macro-F1 | **0.9733** | **user reported**; not independently verified |
| Associated submission / configuration | **UNVERIFIED** | Only one submission file exists locally: `submissions/factory_doctor_final-p3-002.csv` (SHA-256 `3902c1c7…b386585`, from `configs/final_pipeline.json`, i.e. p3-002 refitted on 20,000 rows). `UPLOAD_RECORD.md` was never filled in, so no record links the 0.9733 upload to this file. Probable but not verified. |
| Development OOF macro-F1 / Accuracy | **0.9631 / 0.9603** | artifact-verified: recomputed from `reports/phase03/p3-002/oof_predictions.csv` (0.963128 / 0.96025, identical to the saved metrics). Selection-biased: 13 configurations were compared. |
| Historical confirmation macro-F1 / Accuracy | **0.9670 / 0.9645** | artifact-verified (`reports/phase05/confirmation/`). **Already used once.** It is not used for any selection in this cycle, and no re-split of it may be called untouched. |

These scores are not interchangeable:

- The public score covers 30% of the test set and comes from a model trained on 20,000 rows.
- The development and confirmation scores come from models trained on 12,800 and 16,000 rows.
- The development labels carry the organizer-stated ~1% look-alike noise; the organizer says the test labels are clean.

The higher public score is consistent with these differences but proves nothing about the private 70%.

## 2. Requirements and constraints

- **Objective:** improve rule-compliant generalization in macro-F1 (primary), tracking Accuracy. Competitors are reported near 1.0; that is context only. No score target or gain is promised.
- **Hard constraints:**
  - Train only on supplied data.
  - No outside labelled data or pretrained weights.
  - No hand-labelling, leaderboard probing or test pseudo-labels (excluded for this cycle).
  - Nothing shared outside the team.
  - Keep raw data, labels, row alignment, split assignments and fold boundaries unchanged.
- **Validation:** the 5 saved development folds (16,000 rows) are the only selection set. Anything learned (label-quality scores, normalization references, feature selection, calibration, combination weights) is fitted inside the relevant training fold.
  - The confirmation holdout is spent.
  - After this cycle, the only independent signal left is the public leaderboard. It is noisy (30% of test) and must not be used for tuning.
- **Hardware (measured 2026-12-03):** Intel i5-10400H (4 cores, 8 threads), 15.6 GB RAM, of which 3.3 GB was free at measurement time. CPU only.
- **Software:** catboost, aeon, numba, cleanlab and torch are **not installed**.
- **Time:** uploads close 5 Dec 2026 10:00 IST. Experiments must fit in hours, not days.

## 3. What has already been tested (do not repeat unchanged)

| Tested | Result | Status |
|---|---|---|
| Order-tracked FFT peaks at 0.5X–10X, ratios, SNRs, hum peaks at 50/100 Hz and distance of 1X/2X to hum (`order_spectrum`, 28 features) | +0.1107 | in incumbent |
| Envelope spectrum, single 400–1000 Hz band: BPFO/BPFI/2×BSF h1–h2, SNR, BPFI shaft sidebands, cage sidebands, band kurtosis, envelope crest (`bearing_envelope`, 19) | +0.0066 | in incumbent |
| In-fold type × mount **median over all training rows** normalization of 6 amplitudes (p3-003) | +0.0011, CI includes 0 | alternative, not promoted |
| time_shape (7) | −0.0000 | rejected |
| class_weight=None | −0.0005 | rejected |
| lr 0.03 / 1000 iterations | −0.0001 | rejected |
| Equal / learned blend of p3-002, p3-003, p3-001; class-weighted argmax; temperature; stacking (Phase 4) | best +0.0012 | rejected or skipped |

## 4. Error diagnosis (development OOF of p3-002, 636 errors in 16,000 rows)

| Error pair (true → predicted) | Count | Share of errors |
|---|---|---|
| imbalance ↔ healthy | 165 + 88 = **253** | 40% |
| bearing_fault ↔ healthy | 128 + 32 = **160** | 25% |
| misalignment ↔ healthy | 52 + 34 = **86** | 14% |
| looseness / misalignment / bearing look-alikes, other | 137 | 21% |

**Findings** (single-feature AUCs are descriptive separability on development rows, not model results):

1. **Imbalance vs healthy is mostly an amplitude-reference problem.**
   - Healthy log 1X correlates with `load_pct` (r = 0.41). It is unrelated to age (0.002) and temperature (−0.002).
   - On healthy rows vs the 165 missed imbalance rows:

     | 1X feature | AUC |
     |---|---|
     | raw 1X | 0.646 |
     | p3-003-style all-rows group median | 0.681 |
     | healthy-only group median | 0.683 |
     | healthy-only regression without load | 0.682 |
     | **healthy-only regression on type × mount + load + log rpm + log kW (cross-fitted)** | **0.741** |

   - The **load covariate** is the ingredient p3-003 lacked.
   - Over all healthy and imbalance rows, AUC rises from 0.948 (raw 1X) to 0.970 (healthy regression).
   - Misalignment missed vs healthy: 2X raw 0.830, healthy-regression residual 0.873.
2. **Sinusoid-fit "cleanliness" adds nothing beyond amplitude.**
   - A bounded single-sinusoid least-squares fit at 1X explains median R² 0.994 for healthy and 0.996 for missed imbalance rows.
   - Its AUC is 0.630, against 0.646 for raw 1X amplitude.
   - Healthy 1X is also a clean sine. The published idea is valid, but it gives no lever on this dataset for the observed errors.
3. **Harmonic peak vs integrated energy: no scalloping effect.** Error rate against 1X offset from the nearest FFT bin is 0.041 / 0.044 / 0.038 / 0.044 / 0.032 for 0.0–0.5 Hz offsets. That is not monotone, so peak-reading loss between bins is not a visible error driver.
4. **Hum coincidence is a real slice.**
   - 1X within 1.5 Hz of 50/100 Hz: error rate 6.6% (n = 1,003), against 3.8% elsewhere.
   - 2X near hum: 5.7% (n = 1,328), against 3.8% elsewhere.
   - Roughly 50 excess errors (slices overlap).
5. **Bearing faults at motor_base.**
   - Missed rate is 9.5% at motor_base, against 2.1% at bearing_housing, and 13.8% in the lowest motor_base rpm quartile (exploratory run).
   - For the 85 missed motor_base rows vs 300 healthy motor_base rows:

     | Envelope variant | AUC |
     |---|---|
     | existing fixed 400–1000 Hz h1 envelope SNR | **0.722** |
     | harmonic sum of h1–h5 | 0.629 |
     | **kurtosis-selected band** (100/200 Hz bands, centres 250–950 Hz; 60 vs 60 rows) | 0.49 (max kurtosis), 0.59 (envelope SNR) |

   - The published spectral-kurtosis band selection did **not** recover these rows. In one second at 2,048 Hz, the missed faults look close to noise in every tested demodulation.
6. **Label noise.**
   - 189 development rows (1.2%) receive less than 1% probability for their given label.
   - 110 errors have a max probability above 0.99, mostly between the look-alike pairs named by the organizer.
   - This is consistent with the stated ~1% noise. It is not proof that any individual row is mislabelled, and it does not define an exact score ceiling.
7. **Early stopping.**
   - All p3-002 fits with 12,800 or more rows had early stopping on (n_iter 59–74).
   - Phase 4 inner fits with 9,600 rows had it off, because scikit-learn's `'auto'` switches on only above 10,000 rows.
   - Any rule fitted on inner predictions must use an explicit setting.

## 5. Ranked experiments

Ranking criteria, in order: error coverage, information gained, implementation cost, runtime on this machine. No expected score gains are stated; the decision criteria decide.

| # | Experiment | Existing limitation | Controlled change | Reference | Validation | Cost | Decision criterion |
|---|---|---|---|---|---|---|---|
| C0 | Explicit early stopping (control) | `'auto'` gives different behavior below and above 10,000 rows | p3-002 with `early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, scoring='loss', tol=1e-7` stated explicitly | scikit-learn behavior verified in Phase 4 | 5 saved folds | ~1.5 min | Must give **byte-identical OOF** to p3-002. All 12,800-row fits already stop early. Any difference is a defect, not a result. |
| **E1** | Healthy-referenced amplitude residuals | 1X/2X compared with a reference that ignores load (p3-003) or with no reference | In-fold wrapper: from **healthy training-fold rows only**, fit log(v) ~ type × mount one-hot + load_pct + log rpm + log power_kw for v ∈ {os_amp_o1x, os_amp_o2x, os_amp_o3x, rms}; append the 4 residuals | Diagnostic findings 1–2 (this dataset); no external claim | 5 saved folds, compared with C0 | ~1.5 min | Phase 3 policy: Δ ≥ +0.003, CI lower > 0, ≥ 4/5 folds, no class F1 drop > 0.01, cost ≤ 5× |
| E1-ab | Ablation: E1 without load | — | Same, with `load_pct` removed from the reference | — | as E1 | ~1.5 min | Shows whether load drives any E1 gain |
| **E2** | MultiRocket raw-signal model | All candidates are trees on the same features (Phase 4 prob. correlation 0.990–0.999; oracle gap 0.6 pp) | (a) standalone MultiRocket transform (fitted per training fold) + in-fold StandardScaler + LogisticRegression (L2, C = 1, fixed in advance); (b) **equal-weight** probability average of (a) and the incumbent (no learned weights, so no nested fit is needed) | Tan et al. 2021 (UCR benchmark claims only); aeon implementation | 5 saved folds; outer predictions only | Pilot first; transform likely dominant (estimate unknown, see §7) | (a) diagnostic: macro-F1, error overlap and oracle with the incumbent. (b) Phase 4 policy: Δ ≥ +0.003, CI lower > 0, ≥ 4/5 folds, no class drop > 0.01, inference ≤ 3× unless Δ ≥ 0.01 |
| **E3** | Conservative noisy-label down-weighting | ~1% look-alike noise is trained on at full weight | Inside each outer training fold: inner 4-fold OOF with C0 settings; flag rows with given-label probability < 0.01 **and** predicted-class probability ≥ 0.9, ranked by self-confidence and **capped at 1.0%** of training rows; give them sample_weight 0; refit | Northcutt et al. (confident learning; class-conditional noise assumption) | Nested in the saved folds; outer labels are original and unmodified | ~25 fits, ~6 min | Phase 3 policy on the **original (noisy) outer labels**. Secondary diagnostic only: scores excluding pre-registered suspect rows |
| E4 (batch 2) | Hum-resolved 1X/2X | 50/100 Hz hum shares bins with 1X or 2X | Joint bounded least-squares fit of fixed 50/100 Hz plus k·shaft (±0.6%) sinusoids, for rows where they are within 2 Hz | SciPy `least_squares` (trf, bounds) | 5 saved folds | ~1–3 min features | Phase 3 policy; also the near-hum slice error rate |
| E5 (deferred) | CatBoost | Same-feature trees were redundant | CatBoost with categorical type, mount and bearing_model | Prokhorenkova et al. | 5 saved folds | new dependency | Only if E1 changes the feature set materially; Phase 3 policy |

**Budget:** at most **8 configurations**.

- **Batch 1 (6):** C0, E1, E1-ab, E2a, E2b, E3.
- **Reserve (2):** E4, plus one final combination of promoted components. CatBoost replaces E4 only if batch 1 justifies it.

Bootstrap: 2,000 resamples, seed 0, as before.

## 6. Experiment specifications (batch 1)

### C0: explicit early stopping (prerequisite control)

- **Parent:** `configs/experiments/p3-002.json`. **Change:** model params only, as in the table.
- **Boundaries:** standard 5-fold OOF harness. The HGB validation split (10%) is drawn from each training fold by `random_state=0`.
- **Check:** OOF probabilities byte-identical to `reports/phase03/p3-002/oof_predictions.csv`, and n_iter per fold identical (65, 62, 71, 74, 59).
- **Use:** C0 is the parent and comparison baseline for E1 and E3, and the model setting for every inner fit from now on.

### E1: healthy-referenced amplitude residuals

- **Hypothesis:** missed imbalance and misalignment rows are high relative to what a healthy machine of the same type, mount, load, speed and rating would show. A load-aware healthy reference exposes this; raw or median-normalized amplitudes don't.
- **Parent:** C0. **Change:** a new model wrapper (pattern of `models.GroupNormalizedHGB`).
  - `fit(X, y)` selects rows where `y == "healthy"`.
  - For each v, it fits ordinary least squares of log(v + eps) on [type × mount one-hot (8), load_pct, log rpm, log power_kw].
  - It stores the coefficients and appends `hr_<v> = log(v + eps) − prediction`.
  - `predict` applies the stored coefficients.
  - Features and HGB parameters are otherwise unchanged.
- **Boundaries:** the reference uses only training-fold healthy rows; validation rows never enter it.
- **Leakage checks:**
  1. Scrambling validation-fold labels leaves the validation residuals unchanged.
  2. Coefficients differ per fold and are saved in metrics.json.
  3. Residual columns have no NaN or inf.
  4. Raise if any type × mount group has fewer than `min_group_rows` = 150 healthy training rows. The smallest group in the saved training folds is 212–234 healthy rows (measured), so 150 leaves margin.
- **Memory/runtime:** negligible over C0.
- **Ablation:** E1-ab without load. If E1 is accepted, also report E1 with only the 1X residual, as a non-budget diagnostic using cached features.
- **Reproduction:** rerun with `--no-cache`; OOF must be identical.

### E2: MultiRocket complementary raw-signal model

- **Hypothesis:** a raw-waveform convolutional-kernel model makes errors that differ from the feature-based trees (for example looseness clipping/asymmetry, or impulsive bursts), so an equal blend lowers errors.
- **Parent:** (a) none (standalone); (b) the incumbent after the E1 decision, either C0 or E1.
- **Change:**
  - **Input:** raw float32 signals, 16,000 × 2,048, with **no per-series z-normalization**, because absolute amplitude carries the imbalance signal (§4.1).
  - **Transform:** aeon MultiRocket. Its bias quantiles are fitted per training fold (the transform is data-dependent and must never see validation rows), with `random_state=0`.
  - **Feature cap:** total features ≤ 20,000, chosen before running and recorded. 16,000 × 20,000 float32 is 1.28 GB.
  - **Fallback:** if the 1,000-row pilot projects more than 60 minutes for the 5-fold transform and fit, use 10,000 features. This rule is fixed now.
  - **Classifier:** in-fold StandardScaler + `LogisticRegression(C=1.0, max_iter=1000)`, multinomial, with probabilities aligned to the contract class order.
  - **Blend (b):** equal 0.5/0.5 probability average, then argmax.
- **Boundaries:** no learned blend weights, so the outer OOF is honest without nesting. If a learned blend or calibration is attempted later, it must use nested inner fits with C0's explicit early stopping.
- **Leakage checks:**
  1. The transform is fitted only on training-fold rows; a fold-0 refit must reproduce predictions.
  2. Coverage is 16,000 rows with no holdout rows.
  3. Probability rows are finite and sum to 1.
- **Dependencies:** `aeon` (BSD-3-Clause; needs numba; Python ≥ 3.10).
  - Install into `.venv` and pin it in `requirements.txt` in its own commit.
  - **Verify Python 3.13.5 wheels before committing to E2.** If they don't install, E2 is blocked; do not fall back to the GPL-3.0 reference repository code.
- **Memory:** transform in ≤ 2,000-row chunks. Close other applications (only 3.3 GB was free at measurement).
- **Ablation:** if (b) is accepted, report (a) alone and the 3-model variant only as a diagnostic.
- **Reproduction:** rerun fold 0 and require identical probabilities within 1e-9 (numba parallel reductions may need `n_jobs=1` for determinism; record this).

### E3: conservative noisy-label down-weighting

- **Hypothesis:** training on the ~1% look-alike mislabels shifts decision boundaries between look-alike classes. Removing only the most confident suspects from **training** improves held-out macro-F1 measured on the original labels.
- **Parent:** the incumbent HGB after the E1 decision (C0 or E1).
- **Change:** per outer fold k:
  1. Inner 4-fold OOF probabilities on the 12,800 outer-training rows, with C0's explicit early stopping, so the 9,600-row inner fits stop early like the outer fits.
  2. Flag rows by the pre-registered rule: p(given) < 0.01 and max p ≥ 0.9, highest-confidence first, capped at 1.0% (128 rows).
  3. Refit on the outer-training rows with flagged rows at sample_weight 0 (still multiplied with class weighting).
  4. Predict fold k.
- **Boundaries:** fold-k labels are never used to flag, weight or tune. Labels are never edited, only weighted.
- **Leakage checks:**
  1. Scrambling fold-k labels leaves the fold-k flagged set and predictions unchanged (as in `verify_phase4.py`).
  2. Flag counts per fold and the class-pair table of flagged rows are saved.
  3. No flagged row belongs to fold k.
- **Evaluation:** primary on the original outer labels. A secondary diagnostic excludes rows flagged by the fixed p3-002 OOF rule (§4.6). It is reported for every configuration equally and never used for promotion, because it favors models that agree with p3-002.
- **Runtime:** about 25 HGB fits at about 12 s each.
- **Implementation:** confident-learning ranking implemented in about 30 lines in this repository. cleanlab (Apache-2.0) is optional and not required.
- **Reproduction:** rerun gives an identical flagged set and OOF.

## 7. Feasibility and risk

| Risk | Mitigation |
|---|---|
| MultiRocket runtime and memory unknown on this CPU | 1,000-row pilot first; fixed feature cap and fallback; chunked transform; abandon E2 if Python 3.13 wheels are unavailable |
| Noisy development labels hide real gains or create fake ones | Unchanged primary metric; paired bootstrap and fold rule; noise diagnostic never used for promotion |
| Selection bias grows with every configuration | Hard cap of 8; no leaderboard-driven tuning; report the cumulative number of configurations |
| Leaderboard over-interpretation | One upload per promoted pipeline, recorded in `UPLOAD_RECORD.md`; public score never used to choose between close configurations |
| Upload deadline (5 Dec 10:00 IST) | Batch 1 order puts the cheapest high-coverage experiment first |

## 8. Execution order (batch 1)

1. **C0**: fix early stopping explicitly; verify byte-identical OOF.
2. **E1**: highest error coverage (339 of 636 errors in its target pairs), strongest diagnostic evidence, negligible cost.
3. **E2**: highest information on model diversity, the main gap Phase 4 exposed; most expensive; depends on a new dependency.
4. **E3**: cheap, but its effect is measured against noisy labels, so the expected information is lowest.

Promotion decisions follow §5. Any promoted pipeline repeats the Phase 5 final-fit, inference, validation and reproduction steps, with no new confirmation-holdout scoring.

## 9. Deferred or rejected, with reasons

- **Spectral-kurtosis or multi-band demodulation:** diagnostic negative. A kurtosis-selected band gave AUC 0.49–0.59 against 0.72 for the existing fixed band on missed motor_base bearing rows. Revisit only if E2 shows bearing gains, which would show that recoverable signal exists.
- **Envelope harmonic summation:** negative (0.63 vs 0.72).
- **Sinusoid-fit cleanliness features:** no information beyond amplitude (0.63 vs 0.65).
- **Integrated band energy instead of peaks:** no scalloping-related error trend.
- **CatBoost (E5):** Phase 4 showed same-feature tree models are near-duplicates, and it adds a dependency. Deferred unless E1 changes the feature set materially.
- **Hum-resolved fit (E4):** about 50 excess errors. In a 1 s record, frequencies within about 1 Hz are poorly separable, and the tachometer allows ±0.5%. Kept in reserve for batch 2.
- **Relearned blends or calibration:** only after a new, diverse candidate exists, and only with explicit early stopping in the inner fits.
- **Order-domain (angular) resampling for MultiRocket:** at low rpm, a fixed samples-per-revolution grid cannot keep the 500–900 Hz ringing. Deferred.
- **Test pseudo-labels:** excluded for this cycle by instruction.

## 10. Architecture handoff for the code-writing skill

**New components** (proposed; nothing exists yet):

| Component | Responsibility | Contract |
|---|---|---|
| `configs/experiments/i1-c0.json`, `i1-e1.json`, … (prefix i1 = improvement cycle 1) | p3-002 with explicit early-stopping params | same schema as `p3-002.json` |
| `src/factory_doctor/models.py::HealthyReferenceHGB` | E1 wrapper (sklearn estimator: `fit`, `predict_proba`, `predict`, `classes_`, `n_iter_`, `do_early_stopping_`) | Input: the feature DataFrame (needs MACHINE_COLS, motor_base, load_pct, rpm, power_kw and the value columns). Fit uses only rows with y == healthy. Output columns `hr_<v>`. Raises if any group has fewer than `min_group_rows`. |
| `src/factory_doctor/raw_models.py::MultiRocketLogit` | E2a, sklearn-compatible | Input: a row_index-aligned float32 signal matrix (not the feature table). The harness needs a small extension: a `signals` input mode in `run_oof`. Transform, scaler and logistic fitted per fold. |
| `scripts/run_blend.py` | E2b equal blend of two saved OOF files | Checks identical row_index, id, fold and label; equal weights; writes the Phase 4-style comparison |
| `src/factory_doctor/label_quality.py` | E3 flagging: `flag_suspects(P_inner, y, p_given_max=0.01, p_pred_min=0.9, cap_frac=0.01) -> bool mask` | Pure function; never sees outer labels |
| `scripts/verify_improvement.py` | C0 identity, leakage scrambles, coverage, rerun identity, raw and split integrity | Writes `reports/improvement_r1/verification.json` |

**Invariants:**

- class order from `configs/evaluation.json`
- `row_index` alignment
- 16,000 development rows only
- holdout and test untouched during selection
- every learned statistic fitted inside the training fold
- `split_hash` and `input_manifest` checked by each run
- results under `reports/improvement_r1/<config>/`, mirroring Phase 3

Promotion and comparison reuse `comparison.paired` and `comparison.decide` (Phase 3 policy) and the Phase 4 policy for blends.
