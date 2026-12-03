# Improvement cycle 1, round 2 of 3: implementation and measurement

**Status:** batch 1 COMPLETE (2026-12-03).

- **Outcome:** **no configuration met the promotion policy.**
- **Incumbent:** unchanged, the p3-002 pipeline. It is now expressed with explicit early stopping as `configs/experiments/i1-c0.json`, which gives byte-identical predictions.
- **Not run in this round:** final full-data training, test predictions, submission, upload.
- **Confirmation holdout:** not used.
- **Plan followed:** `IMPROVEMENT_PLAN.md`, batch 1 only (C0, E1, E1-ab, E2a, E2b, E3).
- **Budget:** 6 of 8 configurations used. The 2 reserve configurations (E4 hum-resolved fit, final combination) were **not run**.
- **Starting commit:** `8c396c0` (main = origin/main).
- **Hashes:** data-manifest `e6e64f9c…` and split `58b330a4…a548`, both unchanged.
- **Seeds:** split 42, model 0, MultiRocket 0, bootstrap 0.

## Score ledger (kept separate)

| Score | Value | Status |
|---|---|---|
| Public leaderboard macro-F1 | 0.9733 | historical user report. The link to `submissions/factory_doctor_final-p3-002.csv` is still **UNVERIFIED** (UPLOAD_RECORD.md unfilled). |
| Development OOF (incumbent i1-c0 ≡ p3-002) | 0.9631 / Acc 0.9603 | recomputed; selection-biased |
| Historical confirmation | 0.9670 / 0.9645 | already used; not consulted in this round |
| New candidate development macro-F1 | none promoted | best non-promoted: i1-e3 at 0.9636 (Δ +0.0005, CI includes 0) |

## Results (5 saved folds, 16,000 development rows; each run compared with i1-c0 on identical rows)

| Experiment | Change | OOF macro-F1 | Accuracy | Δ vs incumbent (95% CI) | Fold consistency | Decision |
|---|---|---|---|---|---|---|
| i1-c0 | p3-002 with early stopping stated explicitly (`early_stopping=True`, `validation_fraction=0.1`, `n_iter_no_change=10`, `scoring='loss'`, `tol=1e-7`) | 0.9631 | 0.9603 | 0.0000 (byte-identical OOF; n_iter 65/62/71/74/59 identical) | std 0.0022 | **incumbent** (control passed) |
| i1-e1 | In-fold healthy-only OLS reference of log 1X/2X/3X/rms on type × mount + load + log rpm + log kW; residuals appended | 0.9631 | 0.9604 | −0.0000 (−0.0014, +0.0015) | 4/5 folds (fold 0 −0.0032); std 0.0040 | **reject**: no gain |
| i1-e1ab | E1 without load (ablation) | 0.9634 | 0.9607 | +0.0003 (−0.0010, +0.0017) | 3/5; std 0.0040 | not promoted (below +0.003; CI includes 0) |
| i1-e2a | MultiRocket (aeon 1.6.0; 19,488 features; no per-series normalization) + scaler + logistic regression, raw signals only | 0.8553 | 0.8528 | −0.1079 (−0.1130, −0.1029) | 0/5; std 0.0086 | diagnostic only: much weaker standalone |
| i1-e2b | Fixed 0.5/0.5 probability blend of i1-c0 and i1-e2a | 0.9228 | 0.9193 | −0.0403 (−0.0438, −0.0368) | 0/5 | **reject**: worse in every class, 16.8× inference cost |
| i1-e3 | Nested inner-cross-fitted self-confidence flags (p(given) < 0.01, max p ≥ 0.9; cap 1% overall, 2% per class) at sample_weight 0; scored on original labels | 0.9636 | 0.9609 | +0.0005 (−0.0009, +0.0019) | 3/5; std 0.0030 | not promoted (below +0.003; CI includes 0; 5.0× training cost) |

**Per-class F1 (OOF):**

| Run | healthy | imbalance | misalignment | bearing_fault | looseness |
|---|---|---|---|---|---|
| i1-c0 | 0.9436 | 0.9549 | 0.9739 | 0.9657 | 0.9775 |
| i1-e1 | 0.9441 | 0.9568 | 0.9732 | 0.9654 | 0.9762 |
| i1-e3 | 0.9449 | 0.9557 | 0.9753 | 0.9653 | 0.9770 |
| i1-e2a | 0.8058 | 0.9128 | 0.8725 | 0.9209 | 0.7644 |

**motor_base slice (macro-F1, incumbent → candidate):**

| Run | motor_base (n = 4,749) | bearing_housing (n = 11,251) |
|---|---|---|
| i1-e1 | 0.9473 → 0.9493 | 0.9699 → 0.9691 |
| i1-e3 | 0.9473 → 0.9503 | 0.9699 → 0.9694 |

motor_base bearing_fault recall: E1 0.8986 → 0.8997; E3 0.8986 → 0.8963.

These are all small changes, within fold noise.

## Interpretation

- **E1:** the cross-fitted healthy reference separated the missed imbalance rows better as a single feature (AUC 0.646 → 0.741, round 1). As an added model input it changed nothing measurable. The plausible explanation is that the trees already combine raw 1X with load, type and mount, so the residual adds no new split power. The ablation shows load was not a measurable active ingredient inside the model. The hypothesis is rejected as stated.
- **E2:** MultiRocket on raw waveforms, without RPM or metadata, cannot order-track. It reached 0.855 on its own.
  - Its errors are genuinely different from the incumbent's: error overlap 0.20, disagreement 12.8%, probability correlation 0.87, oracle accuracy 0.9690 against 0.9603.
  - It is too weak for an equal blend.
  - A learned or stacked blend was **not attempted**. The Phase 4 rule fixed in advance requires an oracle gap of ≥ 1.0 pp, and this gap is 0.87 pp. Inference would also cost about 17× more.
- **E3:** removing the 1% most confidently suspected training labels gave +0.0005. Its effect is measured against noisy development labels, so a small real effect could be masked. It was not promoted under the fixed policy, and no claim is made about clean test labels.
  - Flags per fold: 128, of which bearing_fault 37–44 (≤ 2% of the class), healthy 13–18.
  - motor_base share of flagged rows: 0.30–0.35, against 0.29–0.30 among training rows (slight over-representation in folds 2–3).

## Early-stopping consistency

| Fit | Rows | Early stopping | Iterations |
|---|---|---|---|
| Outer 5-fold fits (C0, E1, E1-ab, E3 refits) | 12,800 | on | C0: 65, 62, 71, 74, 59 |
| E3 inner fits | 9,600 | **on** (fixed versus Phase 4's `'auto'`) | 60–76 |
| Frozen Phase 5 final fits (16,000 / 20,000 rows) | 16,000 / 20,000 | on under `'auto'` | 63 and 79 |

All runs record the resolved parameters and the iterations reached.

The final pipeline config (`configs/final_pipeline.json`) was **not edited**: it is hash-pinned to the saved model, and this round stops before final training. The next final fit should switch it to the explicit i1-c0 parameters. C0 proves this is behavior-identical for the 12,800-row fits; the 16,000- and 20,000-row fits are covered because `'auto'` resolves to the same settings above 10,000 rows.

## Scope adjustments (recorded)

1. **E2 environment:** aeon 1.6.0 requires numpy < 2.5, pandas < 3.1 and scipy 1.17. Installing it into `.venv` would downgrade the pinned stack the incumbent's features were computed with.
   - E2a therefore ran in an isolated `.venv-e2`, locked in `requirements-e2.txt` and git-ignored via `.venv-*/`.
   - Only its OOF file crosses to the main environment.
   - The main `requirements.txt` is unchanged (verified).
2. **E2a feature count:** 19,488 (`n_kernels=2500`), not the planned 20,000. The 1,000-row pilot projected about 45 minutes, under the 60-minute fallback rule; the actual run took 18 minutes.
3. **E1 run timing:** `models.py` gained `sample_weight` support (for E3) while E1-ab was running. With `sample_weight=None` the code path is identical, so E1 and E1-ab ran equivalent code. Their source-snapshot hashes differ.
4. **Plan text:** the plan's E2 cost criterion is "inference ≤ 3×"; it was measured with the uncached p3-002 feature time (11.25 s per 20,000 rows) because the C0 run used the feature cache.

## Verification (`scripts/verify_improvement.py`: 41/41 PASS, `reports/improvement_r1/verification.json`)

- **C0:** OOF byte-identical to p3-002, with identical n_iter.
- **All 6 runs:** 16,000 unique development rows and no holdout rows; valid probabilities; prediction equals argmax; id/fold mapping correct; metrics recompute.
- **E1:** the healthy reference ignores non-healthy rows.
- **E3:**
  - flag rule unit test passes
  - scrambling outer fold 0's labels leaves its flagged set unchanged
  - saved flags equal a recomputation
  - no flagged row is in its own validation fold
  - inner fits had early stopping on
- **Environment and integrity:** main lock unchanged; raw SHA-256 and split checksum unchanged.

**Not run:**

- No rerun of the full E2a (it is rejected, and a rerun costs 18 minutes).
- No `--no-cache` rerun of E1 or E3 (neither was promoted).

## Reproduction

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment.py --config configs\experiments\i1-c0.json --incumbent reports\phase03\p3-002 --out-dir reports\improvement_r1\i1-c0
.\.venv\Scripts\python.exe scripts\run_experiment.py --config configs\experiments\i1-e1.json --incumbent reports\improvement_r1\i1-c0 --out-dir reports\improvement_r1\i1-e1
.\.venv\Scripts\python.exe scripts\run_experiment.py --config configs\experiments\i1-e1ab.json --incumbent reports\improvement_r1\i1-c0 --out-dir reports\improvement_r1\i1-e1ab
# E2a needs the isolated environment:
<Python 3.13.5 executable> -m venv .venv-e2; .\.venv-e2\Scripts\python.exe -m pip install -r requirements-e2.txt
.\.venv-e2\Scripts\python.exe scripts\run_multirocket.py --config configs\experiments\i1-e2a.json --incumbent reports\improvement_r1\i1-c0 --out-dir reports\improvement_r1\i1-e2a
.\.venv\Scripts\python.exe scripts\run_blend.py --name i1-e2b --a reports\improvement_r1\i1-c0 --b reports\improvement_r1\i1-e2a --out-dir reports\improvement_r1\i1-e2b --a-feature-seconds 11.251
.\.venv\Scripts\python.exe scripts\run_noise_weighting.py --config configs\experiments\i1-e3.json --incumbent reports\improvement_r1\i1-c0 --out-dir reports\improvement_r1\i1-e3
.\.venv\Scripts\python.exe scripts\verify_improvement.py
```

**Runtimes (this machine):**

| Run | Time |
|---|---|
| C0 / E1 / E1-ab | about 1 minute of fitting each (about 3 minutes with bootstrap and slices) |
| E2a | 18 minutes |
| E2b | about 2–3 minutes (bootstrap) |
| E3 | 7.3 minutes |
| Verification | 1.7 minutes |

## Remaining issues and options for round 3 (review)

- **Candidate for review:** `configs/experiments/i1-c0.json`, the incumbent with explicit early stopping. No new modelling candidate exists. Changing nothing is a valid outcome of this batch.
- **Unused reserve (2 configurations):**
  - E4 (hum-resolved 1X/2X fit) still targets a measured slice with about 50 excess errors.
  - E2's complementary errors (overlap 0.20) suggest a raw-signal model that has RPM information could be valuable, for example order-normalized or spectrum-input variants. That would be a new hypothesis requiring an architecture decision, not a batch-1 rerun.
- **Selection bias:** 19 configurations have now been scored on these development folds. Small deltas should be treated as noise.
- **Open owner actions:**
  - Make the GitHub repository private (it was publicly reachable at the start of this round).
  - Record the 0.9733 upload in `UPLOAD_RECORD.md`.
