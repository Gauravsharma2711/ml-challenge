# Experiment Log

Append-only. Never delete or rewrite earlier entries; add a correction entry instead.

## Promotion policy

- **Primary:** cross-validated macro-F1 (all five labels, equal weight) on the fixed Phase 1 split.
- **Secondary:** Accuracy. Use it to break near-ties, never to override a clear macro-F1 gain.
- Every promotion records the tradeoffs: change in each class's F1, Accuracy, runtime, and complexity.
- Only measured numbers are logged. Anything not run is marked `NOT RUN`. Leaderboard scores are logged only as observed.

## Summary

| ID | Phase | Timestamp | Result | Accuracy | Macro-F1 |
|---|---|---|---|---|---|
| setup-001 | setup | 2026-12-02T19:19:04+05:30 | Inputs verified: PASS, 0 required errors (119 checks) | NOT RUN | NOT RUN |
| p1-001 | 01_data_integrity | 2026-12-02T19:29:51+05:30 | Inputs unchanged (0 errors); split fixed; 48/48 split+loader checks PASS | NOT RUN | NOT RUN |
| p2-001 | 02_baseline | 2026-12-02T19:47:01+05:30 | majority_reference (training-fold most_frequent); 5-fold OOF on development | 0.2911 | 0.0902 |
| p2-002 | 02_baseline | 2026-12-02T19:47:08+05:30 | baseline_v1 (faithful starter features + starter HGB) | 0.8425 | 0.8443 |
| p2-003 | 02_baseline | 2026-12-02T19:47:40+05:30 | baseline_v2 (true RMS + crest/true RMS); provisional incumbent; within noise vs v1 | 0.8441 | 0.8458 |
| p2-004 | 02_baseline | 2026-12-02T19:50:37+05:30 | Reproducibility rerun of baseline_v2: identical predictions and metrics | 0.8441 | 0.8458 |
| p3-001 | 03_iterative_optimization | 2026-12-02T20:00:47+05:30 | + order_spectrum (28): accepted (+0.1107, 5/5 folds) | 0.9530 | 0.9565 |
| p3-002 | 03_iterative_optimization | 2026-12-02T20:04:41+05:30 | + bearing_envelope (19): accepted, **incumbent** (+0.0066, 5/5 folds) | 0.9603 | 0.9631 |
| p3-003 | 03_iterative_optimization | 2026-12-02T20:09:06+05:30 | in-fold machine_type x mount normalization: retained as alternative (+0.0011, CI includes 0) | 0.9616 | 0.9642 |
| p3-004 | 03_iterative_optimization | 2026-12-02T20:13:08+05:30 | + time_shape (7): rejected (-0.0000) | 0.9603 | 0.9631 |
| p3-005 | 03_iterative_optimization | 2026-12-02T20:17:26+05:30 | class_weight None: rejected (-0.0005) | 0.9598 | 0.9626 |
| p3-006 | 03_iterative_optimization | 2026-12-02T20:20:54+05:30 | lr 0.03 / max_iter 1000: rejected (-0.0001) | 0.9603 | 0.9630 |
| p3-ab1 | 03_iterative_optimization | 2026-12-02T20:25:14+05:30 | ablation: p3-002 minus order_spectrum (-0.1109) | 0.8516 | 0.8523 |
| p4-c0 | 04_ensemble | 2026-12-02T21:25:25+05:30 | p3-002 alone, argmax (nested outer OOF): **selected** | 0.9603 | 0.9631 |
| p4-c1 | 04_ensemble | 2026-12-02T21:25:25+05:30 | equal blend p3-002/p3-003/p3-001: not justified (+0.0012 < +0.003; 3.6x cost) | 0.9616 | 0.9643 |
| p4-c2 | 04_ensemble | 2026-12-02T21:25:25+05:30 | learned blend weights: not justified (+0.0001, CI includes 0) | 0.9604 | 0.9632 |
| p4-c3 | 04_ensemble | 2026-12-02T21:25:25+05:30 | class-weighted argmax: not justified (+0.0003, CI includes 0) | 0.9606 | 0.9634 |
| p4-c4 | 04_ensemble | 2026-12-02T21:25:25+05:30 | learned blend + class weights: not justified (+0.0002) | 0.9604 | 0.9633 |
| p4-c5 | 04_ensemble | 2026-12-02T21:25:25+05:30 | temperature scaling: rejected (log loss 0.1605 -> 0.4367) | 0.9603 | 0.9631 |
| p4-c6 | 04_ensemble | NOT RUN | stacking: skipped by pre-registered condition (oracle gap 0.0061 < 0.010) | NOT RUN | NOT RUN |
| p5-confirm | 05_final_submission | 2026-12-02T22:08:20+05:30 | **CONFIRMATION HOLDOUT** (one-time, 4,000 rows; fit on 16,000 development rows) | 0.9645 | 0.9670 |
| p5-final | 05_final_submission | 2026-12-02T22:08:47+05:30 | final fit on all 20,000 rows (no held-out score) + test inference; submission validated | n/a | n/a |

From Phase 2 to Phase 4, Accuracy and Macro-F1 are aggregate out-of-fold scores on the 16,000 development rows (fixed folds). They are not holdout or leaderboard scores. The p5-confirm row is the only confirmation-holdout score. No leaderboard score has been observed.

---

## setup-001: Workspace initialization

- **Author:** Gauravsharma2711
- **Timestamp:** 2026-12-02T19:19:04+05:30 (verifier run)
- **Phase:** setup
- **Status:** COMPLETE. No model trained, no notebook cells executed.
- **Environment:** Python 3.13.5 (64-bit, from `C:\Users\<user>\AppData\Local\Programs\Python\Python313`), Windows-11-10.0.26200-SP0, pip 26.3.
  numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, matplotlib 3.11.2, scikit-learn 1.9.1. Full lock in `requirements.txt`.
- **Commands:**
  ```powershell
  py -3.13 -m venv .venv            # actual: ...\Python313\python.exe -m venv .venv
  .\.venv\Scripts\python.exe -m pip install --upgrade pip
  .\.venv\Scripts\python.exe -m pip install numpy pandas scipy matplotlib "scikit-learn>=1.2"
  .\.venv\Scripts\python.exe -m pip check                          # No broken requirements found.
  .\.venv\Scripts\python.exe -c "<import smoke + HistGradientBoostingClassifier(class_weight='balanced') constructed, not fitted>"
  .\.venv\Scripts\python.exe -m pip freeze > requirements.txt
  $env:FACTORY_DOCTOR_DATA_DIR = "<local data dir>"
  .\.venv\Scripts\python.exe scripts\verify_inputs.py            # exit 0
  ```
- **Verification results:** (from `reports/setup_verification.md`)
  ```
  PASS PROBLEM_STATEMENT.md: complete text read (8370 bytes, 8336 chars)
  PASS starter_notebook.ipynb: 11 cells; 5 code cells parsed; execution skipped
  PASS bearings.csv: (6, 5)
  PASS train_machines.csv: (20000, 10)
  PASS test_machines.csv: (10000, 9)
  PASS sample_submission.csv: (10000, 2); test ID order matches
  PASS train_vibration.npy: (20000, 2048), float16; all values scanned
  PASS test_vibration.npy: (10000, 2048), float16; all values scanned
  Required verification errors: 0
  ```
- **Data-manifest hash:** `e6e64f9c2998f72401b0a5bd374e3899e9cda8c2bf64152286fbbe8eec583c31` (SHA-256 over the per-file sizes and SHA-256s in `reports/input_manifest.json`)
- **Split hash:** N/A (no split defined yet; Phase 1)
- **Accuracy:** NOT RUN. **Macro-F1:** NOT RUN
- **Caveats:** CSV↔NPY alignment is positional per spec; count checks do not prove semantic alignment. Duplicate checks are exact-byte only and do not rule out all leakage.
- **Artifacts:** `reports/input_manifest.json`, `reports/setup_verification.json`, `reports/setup_verification.md`

---

## p1-001: Phase 1, data integrity and leakage-free validation

- **Author:** Gauravsharma2711
- **Timestamp:** 2026-12-02T19:29:51+05:30 (verify_splits run). Other run times are in `reports/phase1_verification.json` and `reports/splits/manifest.json`.
- **Phase:** 01_data_integrity
- **Status:** COMPLETE. No model trained. No notebook cells executed.
- **Starting commit:** `36128659d726dde601b58a9fc2762afaefedc886` (main, clean, up to date with origin)
- **Hypothesis:** N/A (integrity phase)
- **Data-manifest hash:** `e6e64f9c2998f72401b0a5bd374e3899e9cda8c2bf64152286fbbe8eec583c31`. Unchanged: the per-file SHA-256s were recomputed and matched.
- **Split hash:** `58b330a454af7c4eb18776d9e2efe6c058f578d2e41b32cd7001c7d66fa8a548` (`reports/splits/train_assignments.csv`)
- **Config:** `configs/validation.json`
  - Holdout: stratified 20%, `random_state=42`.
  - Development: `StratifiedKFold(5, shuffle=True, random_state=42)`.
  - No grouping.
- **Seed:** 42 (splits only)
- **Commands:**
  ```powershell
  .\.venv\Scripts\python.exe -m pip check                                     # No broken requirements found.
  .\.venv\Scripts\python.exe scripts\verify_inputs.py --reports-dir <scratch> # 0 required errors; manifest hash identical
  .\.venv\Scripts\python.exe scripts\make_splits.py                           # wrote split; rerun: "reused, not rewritten"
  .\.venv\Scripts\python.exe scripts\verify_splits.py                         # Phase 1 checks: 48/48 passed
  .\.venv\Scripts\python.exe scripts\profile_data.py                          # DATA_PROFILE.md, data_profile.json
  ```
- **Results:**
  - **Split sizes:** development 16,000 (5 folds × 3,200) and confirmation holdout 4,000. The two are disjoint and cover every row. All five classes appear in every fold and in the holdout, each within 0.5 pp of the overall share. Regeneration is byte-identical.
  - **Tamper test:** with an edited split file present, `make_splits.py` exited 1 without overwriting it.
  - **Loader:**
    - Signals fetched after a bearing join on a shuffled frame equal the raw NPY rows.
    - A duplicate bearing key and an unmatched bearing both raise `DataIntegrityError`.
    - `bearing_model` is compared as a string.
  - **Duplicates:** 0 exact signal duplicates within or across splits, and 0 duplicate metadata rows within or across splits.
  - **Alignment evidence:** a 1X peak at the row's own CSV rpm/60 shows in 100% of train and test rows, versus about 34% under random re-pairing. This is evidence for the positional pairing, not proof.
- **Accuracy:** NOT RUN. **Macro-F1:** NOT RUN. Class F1: NOT RUN.
- **Decision:** Phase 1 exit criteria met. The split and the evaluation contract are frozen for Phases 2–5.
- **Artifacts:**
  - `phases/01_data_integrity/{AUDIT_REPORT,DATA_PROFILE,EVALUATION_CONTRACT}.md`
  - `configs/{validation,evaluation}.json`
  - `reports/splits/{train_assignments.csv,manifest.json}`
  - `reports/{phase1_verification,data_profile}.json`
  - `src/factory_doctor/{data,splits}.py`
  - `scripts/{make_splits,verify_splits,profile_data}.py`

---

## p2-001 … p2-004: Phase 2, baseline and evaluation harness

Common to all four records:

- **Author:** Gauravsharma2711
- **Phase:** 02_baseline
- **Status:** COMPLETE
- **Starting commit:** `16d69b9c1794387a3affdaed608a803a0f081304` (main). The Phase 2 code was uncommitted at run time.
- **Source snapshot:** `674f4eb5cb96212075579daa2d690a360ba1f7106ccfc34a74f6905a483c212e`
- **Data-manifest hash:** `e6e64f9c2998f72401b0a5bd374e3899e9cda8c2bf64152286fbbe8eec583c31`
- **Split hash:** `58b330a454af7c4eb18776d9e2efe6c058f578d2e41b32cd7001c7d66fa8a548`
- **Evaluation:** 5-fold OOF on the 16,000 development rows; macro-F1 with `labels=CLASS_ORDER` and `zero_division=0`. **Confirmation holdout: NOT EVALUATED.**
- **Seeds:** split 42; model `random_state=0`
- **Environment:** Python 3.13.5; numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1
- **Features:** 22 baseline features. `--no-cache` extraction took about 3.6 s for 20,000 rows; peak working set was about 264 MB per run.

| ID | Config (sha256) | Model / features | OOF macro-F1 | OOF Acc | Mean fold F1 ± SD | Fold macro-F1 | Fit / predict (5 folds) |
|---|---|---|---|---|---|---|---|
| p2-001 | `configs/majority_reference.json` (`ac9d656c…`) | DummyClassifier(most_frequent) | 0.0902 | 0.2911 | 0.0902 ± 0.0000 | 0.0901, 0.0901, 0.0901, 0.0902, 0.0902 | 0.05 s / <0.01 s |
| p2-002 | `configs/baseline_v1.json` (`626f8eae…`) | HGB starter params; v1 features (rms = std) | 0.8443 | 0.8425 | 0.8443 ± 0.0077 | 0.8426, 0.8453, 0.8426, 0.8348, 0.8562 | 23.6 s / 0.54 s |
| p2-003 | `configs/baseline_v2.json` (`0ff036e9…`) | HGB starter params; v2 features (true RMS) | 0.8458 | 0.8441 | 0.8458 ± 0.0092 | 0.8400, 0.8469, 0.8481, 0.8348, 0.8592 | 24.5 s / 0.57 s |
| p2-004 | rerun of p2-003, `--no-cache` | same | 0.8458 | 0.8441 | identical | identical | 24.5 s / 0.57 s |

**Class F1** (OOF, in the order healthy / imbalance / misalignment / bearing_fault / looseness):

- **p2-001:** 0.4509 / 0 / 0 / 0 / 0
- **p2-002:** 0.7939 / 0.9284 / 0.8562 / 0.9299 / 0.7131
- **p2-003:** 0.7957 / 0.9304 / 0.8573 / 0.9309 / 0.7148

**Hypothesis (p2-003):** replacing std with true RMS in `rms` and crest changes macro-F1, with everything else fixed.

**Result (p2-003 vs p2-002):** +0.0015 macro-F1 and +0.0016 Accuracy, with v2 better in 3 of 5 folds. The paired bootstrap 95% CI is [−0.0010, +0.0042]; McNemar p = 0.27. **Not a robust improvement.**

**Decision:** baseline_v2 is the **provisional** development incumbent. It has the highest OOF macro-F1, there is no Accuracy tradeoff, and its RMS definition is correct. The difference from v1 is within noise.

**Reproducibility (p2-004):** identical labels for all 16,000 rows, probability difference 0.0, identical fold scores and early-stopping iterations. Not tested across machines.

**Verification:** `reports/phase02/phase2_verification.json`, 61/61 PASS.

**Artifacts:**

- `reports/phase02/{majority_reference,baseline_v1,baseline_v2}/{metrics.json,oof_predictions.csv,class_report.csv,confusion_matrix.csv,config.json}`
- `reports/phase02/comparison.json`
- `phases/02_baseline/BASELINE_REPORT.md`

---

## Template for future experiments (copy and append below)

```yaml
experiment_id:        # unique, e.g. p2-001
author:
timestamp:            # ISO 8601 with timezone, e.g. 2026-12-03T10:15:00+05:30
phase:                # 01_data_integrity | 02_baseline | 03_iterative_optimization | 04_ensemble | 05_final_submission
hypothesis:           # one testable change
data_manifest_hash:   # from reports/input_manifest.json
split_hash:
code_version:         # git commit SHA (+ "dirty" if uncommitted changes)
config:               # path to config file
seed:
model_features:
fold_macro_f1: []     # per fold
macro_f1: null        # aggregate CV
accuracy: null
class_f1: {healthy: null, imbalance: null, misalignment: null, bearing_fault: null, looseness: null}
runtime:
status: NOT RUN       # NOT RUN | RUNNING | COMPLETE | FAILED
decision: pending     # pending | promote | reject (+ tradeoffs)
artifacts:            # paths (large binaries stay local/ignored)
```

---

## Phase 3, iteration 1: running log (one line per experiment as it completes; full entry below when the iteration closes)

- **p3-001** · order_spectrum (+28 features) on baseline_v2 · OOF macro-F1 0.9565 / Acc 0.9530 vs incumbent baseline_v2 0.8458 / 0.8441 · Δ +0.1107 (CI +0.1057..+0.1159), 5/5 folds, no class drops, cost 1.8x · **policy: accept** (provisional; ablation and rerun pending)
- **p3-002** · bearing_envelope (+19) on p3-001 · OOF macro-F1 0.9631 / Acc 0.9603 vs p3-001 0.9565 / 0.9530 · Δ +0.0066 (CI +0.0047..+0.0084), 5/5 folds, bearing_fault F1 +0.023, healthy +0.011, max class drop -0.001, cost 1.43x · **policy: accept** (provisional; ablation and rerun pending)
- **p3-003** · in-fold machine_type x mount median normalization of 6 amplitudes (model wrapper) on p3-002 · OOF macro-F1 0.9642 / Acc 0.9616 vs p3-002 0.9631 / 0.9603 · Δ +0.0011 (CI -0.0002..+0.0024), 4/5 folds, cost 1.09x · **policy: retain_as_alternative** (CI includes 0). Replaces the planned p3-003 combination run, which p3-002 already covers.
- **p3-004** · time_shape (+7) on p3-002 · OOF macro-F1 0.9631 / Acc 0.9603 vs p3-002 0.9631 / 0.9603 · Δ -0.0000 (CI -0.0010..+0.0010), 3/5 folds, cost 1.16x · **policy: reject** (no gain; looseness is already captured by the order features)
- **p3-005** · class_weight None (model only) on p3-002 features · OOF macro-F1 0.9626 / Acc 0.9598 vs p3-002 0.9631 / 0.9603 · Δ -0.0005 (CI -0.0019..+0.0007), 2/5 folds · **policy: reject**; balanced weighting kept. (Its 0.28x cost ratio is not comparable: features came from the cache.)
- **p3-006** · HGB lr 0.03 / max_iter 1000 (model only) on p3-002 features · OOF macro-F1 0.9630 / Acc 0.9603 vs p3-002 · Δ -0.0001 (CI -0.0010..+0.0009), 3/5 folds, about 2x iterations (120-140 vs 59-74) · **policy: reject** (not step-limited). Budget of 6 used up.
- **p3-ab1** (ablation, not budget) · p3-002 minus order_spectrum · OOF macro-F1 0.8523 / Acc 0.8516 · Δ -0.1109 vs p3-002, 0/5 folds: removing the order family loses its whole gain. The envelope ablation (p3-002 minus envelope) is p3-001: -0.0066.
- **Reproducibility** · p3-002 rerun with --no-cache: identical predictions, max probability difference 0.0, identical folds and iterations (`reports/phase03/p3-002_reproducibility.json`)

### Phase 3 iteration 1: closing summary

- **Author:** Gauravsharma2711
- **Starting commit:** `ee348cc73a2f6678bfbaa65e433ea720c4f46338` (on origin/main by the end of the iteration)
- **Plan:** `phases/03_iterative_optimization/ITERATION_PLAN.md`, written before any result
- **Data-manifest hash:** `e6e64f9c2998f72401b0a5bd374e3899e9cda8c2bf64152286fbbe8eec583c31`
- **Split hash:** `58b330a454af7c4eb18776d9e2efe6c058f578d2e41b32cd7001c7d66fa8a548`
- **Seeds:** split 42, model 0
- **Environment:** Python 3.13.5; numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1
- **Config and source hashes:** in each `reports/phase03/<id>/metrics.json`
- **Commands:**
  ```powershell
  .\.venv\Scripts\python.exe scripts\run_experiment.py --config configs\experiments\<id>.json --incumbent <incumbent run dir> [--no-cache]
  .\.venv\Scripts\python.exe scripts\verify_phase3.py --configs configs\experiments\p3-001.json configs\experiments\p3-004.json --runs reports\phase03\p3-001 ... reports\phase03\p3-ab1   # 48/48 PASS
  ```
- **Incumbent:** p3-002, OOF macro-F1 **0.9631** and Accuracy **0.9603**. That is +0.1173 / +0.1162 over baseline_v2, and every class improves.
- **Class F1:** healthy 0.9436, imbalance 0.9549, misalignment 0.9739, bearing_fault 0.9657, looseness 0.9775
- **Reproducibility:** bit-identical rerun on the same machine
- **Confirmation holdout:** NOT EVALUATED
- **Caveat:** 7 configurations were selected on the same folds, so the incumbent's score is optimistic.
- **Recommendation:** advance to Phase 4. Details in `phases/03_iterative_optimization/ITERATION_REPORT.md`.

---

## Phase 4: Ensembling, Calibration & Decision Tuning

- **Author:** Gauravsharma2711
- **Timestamp:** 2026-12-02T21:25:25+05:30 (outer evaluation)
- **Starting commit:** `62399b4f357178596e8c05248590a7f03bdbc2db` (main = origin/main, clean)
- **Plan (written before fitting):** `phases/04_ensemble/PHASE4_PLAN.md`
- **Data-manifest hash:** `e6e64f9c2998f72401b0a5bd374e3899e9cda8c2bf64152286fbbe8eec583c31`
- **Split hash:** `58b330a454af7c4eb18776d9e2efe6c058f578d2e41b32cd7001c7d66fa8a548`
- **Seeds:** split 42, model 0, bootstrap 0 (2,000 resamples)
- **Environment:** Python 3.13.5; numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1
- **Source hashes (SHA-256, first 16 hex characters):** `src/factory_doctor/ensemble.py` 0d74831fea385403, `scripts/evaluate_phase4.py` 6ca3464df39e41b7, `scripts/verify_phase4.py` f4234b037a6077ba. Inner-prediction code version `p4-inner-1`.
- **Candidate audit:** all 6 Phase 3 runs PASS. The shortlist is p3-002, p3-003 and p3-001. Diversity is low: probability correlation 0.990–0.999, disagreement 0.4–1.8%, oracle accuracy 0.9676 against 0.9603.
- **Design:** nested cross-fitting on the saved 5 folds.
  - **Inner OOF:** 4 inner fits per model per outer fold (60 fits) on the outer-training rows.
  - **Rules:** fitted only on the inner OOF.
  - **Outer base predictions:** the Phase 3 OOF predictions, with a fold-0 refit matching to a maximum difference of 5e-9.
- **Commands:**
  ```powershell
  .\.venv\Scripts\python.exe scripts\evaluate_phase4.py audit
  .\.venv\Scripts\python.exe scripts\evaluate_phase4.py spotcheck
  .\.venv\Scripts\python.exe scripts\evaluate_phase4.py inner --candidate p3-002   # also p3-003, p3-001
  .\.venv\Scripts\python.exe scripts\evaluate_phase4.py evaluate
  .\.venv\Scripts\python.exe scripts\verify_phase4.py
  ```
- **Results (outer OOF, 16,000 development rows; macro-F1 / Accuracy / Δ macro-F1 vs c0 with CI / folds improved):**
  - c0 p3-002 argmax: 0.9631 / 0.9603. **Selected.**
  - c1 equal blend: 0.9643 / 0.9616, +0.0012 [+0.0001, +0.0022], 4/5. Not justified: below +0.003 and 3.6x inference cost.
  - c2 learned blend: 0.9632 / 0.9604, +0.0001 [−0.0008, +0.0011], 3/5. Not justified.
  - c3 class-weighted argmax: 0.9634 / 0.9606, +0.0003 [−0.0005, +0.0010], 4/5. Not justified.
  - c4 blend + class weights: 0.9633 / 0.9604, +0.0002 [−0.0008, +0.0011], 3/5. Not justified.
  - c5 temperature scaling: labels identical; held-out log loss 0.1605 → 0.4367 and Brier 0.0664 → 0.1693. **Rejected.**
  - c6 stacking: NOT RUN (oracle gap 0.0061 < 0.010).
- **Calibration finding:** the inner models (9,600 rows) train without early stopping, because scikit-learn's `early_stopping='auto'` only applies above 10,000 rows. They are overconfident: inner log loss at T=1 was 0.26–0.35, against 0.19 outer. The fitted T of about 2.9 therefore over-softened the outer predictions. This is not an alignment bug: inner accuracy was 0.961–0.968.
- **Verification:** 54/54 PASS: rule units, label independence for outer folds 0 and 3, artifacts, byte-identical rerun of `evaluate`, raw SHA-256 and split checksum (`reports/phase04/phase4_verification.json`)
- **Confirmation holdout:** NOT EVALUATED. **Test:** not used. **Submission:** none.
- **Decision:** keep the single model p3-002. Frozen recipe: `phases/04_ensemble/FROZEN_RECIPE.md`. Report: `phases/04_ensemble/SELECTION_REPORT.md`.
- **Caveat:** 13 configurations have now been scored on these development folds, so 0.9631 is optimistic.
- **Next action:** Phase 5, Final Confirmation & Submission.

---

## Phase 5: Final Confirmation, Full-Data Training & Submission

- **Author:** Gauravsharma2711
- **Starting commit:** `6e842859d00ecd45b29a345840c396eada1577c7` (main = origin/main, clean). Phase 5 code was uncommitted at run time; source snapshot `d9d2b4e8854e3b4f…` is in each manifest.
- **Data-manifest hash:** `e6e64f9c2998f72401b0a5bd374e3899e9cda8c2bf64152286fbbe8eec583c31`. `verify_inputs.py` reported 0 required errors.
- **Split hash:** `58b330a454af7c4eb18776d9e2efe6c058f578d2e41b32cd7001c7d66fa8a548`. `verify_splits.py` passed 48/48.
- **Seeds:** split 42, model 0
- **Environment:** Python 3.13.5; numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0
- **Frozen config (written before confirmation):** `configs/final_pipeline.json`, SHA-256 `f06da8a9ce4d95fd6f6fbfdc09c92ee60c68462ff758a059cea1b10ced033695`. It pins p3-002 (`3b8b0bec…`). Decision rule: argmax. No blend or calibration.
- **Holdout integrity:** before this run, holdout labels were used only for split stratification, the Phase 1 class-proportion check and aggregate class counts. No model, feature or rule fitting or selection used them. This was the first and only scoring.

### p5-confirm (2026-12-02T22:08:20+05:30)

- **Command:** `scripts\train_final.py confirm`
- **Fit:** 16,000 development rows; 63 iterations (early stopping); 12.4 s.
- **Holdout result (4,000 rows):** **macro-F1 0.9670**, Accuracy **0.9645**. Descriptive bootstrap 95% CI for macro-F1: 0.9616–0.9721.
- **Class F1:** healthy 0.9514, imbalance 0.9532, misalignment 0.9762, bearing_fault 0.9724, looseness 0.9816.
- **Largest confusions:** 40 imbalance → healthy, 25 bearing_fault → healthy, 21 healthy → imbalance.
- **Comparison with development (0.9631 / 0.9603):** not directly equivalent. The confirmation model trained on more rows, and the development figure is selection-biased.
- **After this run:** nothing tuned.
- **Artifacts:** `reports/phase05/confirmation/`

### p5-final (2026-12-02T22:08:47+05:30)

- **Command:** `scripts\train_final.py full`
- **Fit:** 20,000 rows (healthy 5,821, imbalance 3,945, misalignment 3,553, bearing_fault 3,675, looseness 3,006); 79 iterations (early stopping); 14.6 s; peak working set 193 MB.
- **Model:** `models/phase05/final_model.joblib` (local, git-ignored), SHA-256 `206d7774d16ef938f0d02261e53590259aa2a8da0df9536f9e5d65cb5b5a0e09`.
- **No training-set score reported.**
- **Inference:** `scripts\predict.py` wrote `submissions/factory_doctor_final-p3-002.csv`.
  - SHA-256 `3902c1c72853b922f71a4aae00aaa50049b6b2e17539de7ff014ee71cb386585`; 10,000 rows.
  - Predicted counts (diagnostic only): healthy 3,107, imbalance 1,890, misalignment 1,789, bearing_fault 1,746, looseness 1,468.
- **Validation:** `scripts\validate_submission.py` VALID. `scripts\verify_phase5.py` 26/26 PASS:
  - 11 submission format checks
  - fresh-process reload with recomputed features, byte-identical
  - independent refit with identical labels
  - confirmation artifacts
  - raw and split integrity
  - portability
- **Source hashes (SHA-256, first 16 hex characters):** `final_pipeline.py` 38bfa2300faaf515, `train_final.py` e41b30912b1c50e6, `predict.py` a74ca77a400e2726, `verify_phase5.py` 70be1404450d4492
- **Leaderboard:** nothing uploaded. Public score PENDING; private score UNKNOWN.
- **Report:** `phases/05_final_submission/FINAL_REPORT.md`

---

## Improvement cycle 1, round 1: architecture and error diagnosis (no training)

- **Author:** Gauravsharma2711
- **Timestamp:** 2026-12-03 (diagnosis run recorded in `reports/improvement_r1/error_diagnosis.json`)
- **Starting commit:** `5bee7af` (main = origin/main)
- **Hashes:** data-manifest `e6e64f9c…` and split `58b330a4…a548`, both unchanged
- **Score ledger (kept separate):**
  - Public leaderboard macro-F1 **0.9733**: user reported. Its link to `submissions/factory_doctor_final-p3-002.csv` (SHA-256 `3902c1c7…`) is **UNVERIFIED**, because the upload was never recorded in `UPLOAD_RECORD.md`.
  - Development OOF **0.9631 / 0.9603**: recomputed from saved predictions, identical to the saved metrics.
  - Historical confirmation **0.9670 / 0.9645**: already used; not used for selection.
- **Command:** `.\.venv\Scripts\python.exe scripts\diagnose_round1.py`. Read-only: development rows only, no classifier trained.
- **Findings** (single-feature AUCs, descriptive):
  - **Error pairs (636 errors):** imbalance↔healthy 253, bearing_fault↔healthy 160, misalignment↔healthy 86.
  - **Missed imbalance vs healthy (1X):** raw 0.646; p3-003-style median 0.681; healthy-only reference without load 0.682; **with load 0.741**. Missed misalignment (2X): 0.830 raw, 0.873 with the reference.
  - **Sinusoid-fit R² at 1X:** 0.630. No information beyond amplitude; healthy 1X is also a clean sine.
  - **Scalloping:** no error trend against 1X bin offset.
  - **Hum coincidence:** 1X within 1.5 Hz of 50/100 Hz gives 6.6% error (n = 1,003), against 3.8% elsewhere.
  - **Missed bearing faults at motor_base** (9.5% missed, against 2.1% at bearing_housing): fixed-band envelope SNR 0.722; harmonic sum 0.629; kurtosis-selected band 0.49 / 0.59.
  - **Label noise:** 189 rows (1.2%) have p(given) < 0.01, consistent with the organizer's ~1% noise. No exact score ceiling is implied.
- **Plan:** `phases/03_iterative_optimization/IMPROVEMENT_PLAN.md`; references in `REFERENCE_REGISTER.md`.
  - **Budget:** at most 8 configurations.
  - **Batch 1 order:** C0 (explicit early stopping; byte-identity control) → E1 (load-aware healthy-reference amplitude residuals) → E2 (MultiRocket raw-signal model plus equal blend) → E3 (capped, cross-fitted noisy-label zero-weighting).
  - **Deferred:** spectral-kurtosis or multi-band demodulation (diagnostic negative), envelope harmonic summation, sinusoid cleanliness, CatBoost, hum-resolved fit (reserve), relearned blends or calibration.
- **Status:** design complete; no configuration run; no new scores.

---

## Improvement cycle 1, round 2: implementation and measurement (batch 1)

- **Author:** Gauravsharma2711
- **Run date:** 2026-12-03, 11:30–12:10 IST
- **Starting commit:** `8c396c0`
- **Hashes:** data-manifest `e6e64f9c…` and split `58b330a4…a548`, both unchanged
- **Seeds:** split 42, model 0, MultiRocket 0, bootstrap 0
- **Environment:** main `.venv` unchanged (Python 3.13.5, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1). E2a ran in an isolated `.venv-e2` (`requirements-e2.txt`: aeon 1.6.0, numba 0.63.1, numpy 2.3.5, pandas 3.0.6, scipy 1.17.1, scikit-learn 1.9.1).
- **Source hashes (SHA-256, first 16):** `models.py` cda42fb79f186a30, `label_quality.py` 16a8fd4e9050aa67, `run_multirocket.py` aaa2887a7b7d6871, `run_blend.py` f733a22f020418e9, `run_noise_weighting.py` 6bee9f759f30f500, `verify_improvement.py` 2d55f150fda122f0
- **Results** (OOF on 16,000 development rows, compared with i1-c0):

  | Run | Macro-F1 | Accuracy | Δ macro-F1 (CI) | Folds | Decision |
  |---|---|---|---|---|---|
  | **i1-c0** explicit early stopping | 0.9631 | 0.9603 | byte-identical OOF to p3-002 | — | control PASS; incumbent |
  | **i1-e1** healthy-reference residuals with load | 0.9631 | 0.9604 | −0.0000 (−0.0014, +0.0015) | 4/5 | **reject** |
  | **i1-e1ab** without load | 0.9634 | 0.9607 | +0.0003 (−0.0010, +0.0017) | 3/5 | not promoted |
  | **i1-e2a** MultiRocket raw-signal model | 0.8553 | 0.8528 | −0.1079 | 0/5 | diagnostic: weak standalone; error overlap with incumbent 0.20, oracle 0.9690 |
  | **i1-e2b** equal blend with i1-e2a | 0.9228 | 0.9193 | −0.0403 | 0/5 | **reject** (16.8× inference); learned blend not run (oracle gap 0.87 pp < 1.0 pp rule) |
  | **i1-e3** nested 1%-capped noisy-label zero-weighting, scored on original labels | 0.9636 | 0.9609 | +0.0005 (−0.0009, +0.0019) | 3/5 | not promoted (5.0× training cost) |

- **Verification:** `scripts/verify_improvement.py` 41/41 PASS
- **Not run:** reserve configurations (E4 hum fit; final combination); final full-data training; submission; upload. The confirmation holdout was not used.
- **Report:** `phases/03_iterative_optimization/IMPLEMENTATION_REPORT_R2.md`
- **Decision:** the incumbent is unchanged (p3-002 ≡ i1-c0). 19 configurations have now been scored on these development folds.

---

## Improvement cycle 1, round 3: review and release decision

- **Author:** Gauravsharma2711
- **Review date:** 2026-12-03
- **Reviewed commit:** `925d436` (round 2), base `8c396c0`
- **Verdict:** **NO PROMOTION.** The incumbent p3-002 stays the release pipeline. No refit, no new submission, no upload.
- **Candidate:** `configs/experiments/i1-c0.json` is byte-identical to p3-002 (OOF macro-F1 0.9631, Accuracy 0.9603), so promoting it would change nothing.
- **Best alternative:** i1-e3 at 0.9636 / 0.9609. Δ +0.0005 (bootstrap 95% CI −0.0009 to +0.0019), 3/5 folds, training cost 5.03×. It fails the fixed policy (Δ ≥ +0.003, CI lower bound > 0, ≥ 4/5 folds, cost ≤ 5×).
- **Independent checks (scratch scripts outside the repository; nothing in the repository changed):**
  - Macro-F1 and Accuracy for p3-002 and all 6 round-2 runs recomputed with separate code: every saved value matches exactly.
  - A separate bootstrap (seed 12345, 3,000 resamples) reproduces the reported CIs.
  - Every run: 16,000 unique development rows, no holdout rows; id and fold match the split; labels equal the raw supplied labels; probabilities valid; prediction equals argmax.
  - Raw inputs (8 files) and split assignments match their manifests. Feature, data and evaluation code are unchanged since the p3-002 commit.
  - Known-signal tests of the incumbent features passed:
    - integer-bin 1X/2X/3X amplitudes 0.8/0.3/0.1 recovered exactly
    - half-bin Hann scalloping 0.679
    - no 50 Hz hum leakage into 1X
    - band-pass |H|² 0.5 at 400 and 1000 Hz, 1.0 at 700 Hz
    - synthetic BPFO amplitude modulation detected at the BPFO order
  - Leakage review: the E1 reference, E3 flags (inner folds on outer-training rows only) and MultiRocket transform/scaler are all fitted on training rows only. No network access, test data, external labelled data or pretrained weights in round-2 code.
  - The saved model (`models/phase05/final_model.joblib`, SHA-256 `206d7774…`; early stopping active, 79 iterations) reproduces `submissions/factory_doctor_final-p3-002.csv` exactly in a fresh process without the feature cache (10,000/10,000 labels; probabilities within 5e-9 of `reports/phase05/test_probabilities.csv`).
- **Findings:**
  - **P0 (owner action):** the GitHub repository was publicly reachable (GitHub API `visibility: public`, 0 forks, checked 2026-12-03). It contains code, test predictions and the 22 OOF files that carry training labels. PROBLEM_STATEMENT.md line 134 forbids sharing code, predictions or labels between teams.
  - **P3, fixed:** `scripts/verify_improvement.py` compared `requirements.txt` with HEAD; it now compares with the pre-round lock at `8c396c0`.
  - **P3, fixed:** the E2a reproduction placeholder in `IMPLEMENTATION_REPORT_R2.md` is now `py -3.13`.
  - **P3, fixed:** stale `README.md` lines (current metrics; submissions row).
- **Verification after fixes:** `scripts/verify_improvement.py` rerun, **41/41 PASS** (`reports/improvement_r1/verification.json`).
  - The lock check now runs `git diff --quiet 8c396c0 -- requirements.txt`. This normalizes CRLF; a raw byte hash would differ under autocrlf.
  - The failure paths were exercised: a changed file gives exit 1 and a missing base commit gives exit 128; both count as FAIL.
- **Scores (kept separate):**
  - Public 0.9733: user-reported; its link to the submission file is still not recorded in `UPLOAD_RECORD.md`.
  - Development 0.9631 / 0.9603: selection-biased, 19 configurations scored on the same folds.
  - Historical confirmation 0.9670 / 0.9645: already used, not re-scored.

---

## Dense-spectrum experiment ds-001 (negative result)

- **Author:** Gauravsharma2711
- **Run date:** 2026-12-03
- **Starting commit:** `e21df79` (= origin/main, clean)
- **Hashes:** data-manifest `e6e64f9c…` and split `58b330a4…a548`, both unchanged
- **Seeds:** split 42, model 0, bootstrap 0
- **Comparator:** `reports/improvement_r1/i1-c0`, which is p3-002 with explicit early stopping (OOF byte-identical to p3-002). Development OOF recomputed: 0.9631 / 0.9603.
- **Incumbent protection:**
  - `scripts/protect_incumbent.py` wrote `reports/dense_spectrum/incumbent_protection.json` before any change: SHA-256 of 36 files (submission, model, frozen and experiment configs, both locks, manifests, Phase 5 reports, incumbent OOF, `src/factory_doctor/*.py`, train/predict scripts) and the incumbent feature-cache key.
  - Git-ignored backups in `models/backups/incumbent_p3-002/`: model, submission, and a `git archive` of `e21df79`.
  - `--check` after the run: 36/36 unchanged, 3/3 backups intact, cache key unchanged.
- **Records check (brief vs repository):** "correcting off-bin 1X amplitude bias did not help" is a round-1 *diagnostic*. Error rate showed no trend with 1X bin offset; no amplitude-correction model was trained. MultiRocket's complementary errors are recorded (i1-e2a, error overlap 0.20).
- **Hypothesis:** dense shaft-order amplitude spectra and bearing-envelope spectra keep information that selected peaks and summary statistics discard.
- **Change:** the incumbent's 69 features plus 552 dense values, with the model unchanged (i1-c0 parameters). Code is in `src/factory_doctor/dense_spectrum.py`, a new module; no production file was edited.
  - **Order spectrum, 316 cells (0.25–16 orders, step 0.05):** mean removed, periodic Hann window, amplitude-normalized `order_spectrum.amplitude_spectrum`. Each grid cell is the max over the FFT bins enclosing its Hz interval, so narrow lines keep their height. There is no interpolation and no claimed extra resolution: 1 Hz = 0.017–0.086 order.
  - **Envelope spectrum, 236 cells (0.25–12 orders):** the verified bearing_envelope procedure (sosfiltfilt band-pass 400–1000 Hz, |hilbert|, the same spectrum), max-pooled the same way.
  - **Compression:** log1p(A / 1e-3 g). Nothing is learned across machines.
  - **Out-of-range cells:** raise an error instead of padding. The grids are inside 1–1023 Hz for every train and test rpm (696–3613).
  - **Cache:** `cache/features/dense_*`, keyed by manifest hash, split, config, code version and the SHA-256 of the three source modules.
- **Feature verification:** `scripts/verify_dense_spectrum.py`, 24/24 PASS (`reports/dense_spectrum/feature_verification.json`):
  - known tones at 3 RPMs read 0.5 g in the right cell
  - 1X/3X and half-bin 5.5X amplitudes correct
  - envelope BPFO detected
  - band-pass gains correct
  - bounds raise
  - finite, deterministic, batch-size invariant, row-aligned
  - permuted ids and removed labels give identical features
  - envelope equals the bearing_envelope family (`be_shaft_1x` reproduced)
  - cache key sensitive to config, split and source
  - One check was corrected during development: "cells 0.10 order away are near zero" is wrong at 900 rpm, where 0.10 order is 1.5 bins and the Hann main lobe covers ±1 bin. It is now expressed in bins.
- **Decision rule (fixed in `configs/experiments/ds-001.json` before the run):** macro-F1 and Accuracy both no lower; a credible improvement in at least one (paired bootstrap CI lower bound > 0 and ≥ 4/5 folds); no class F1 drop > 0.01.
- **Screening (fold 0 only, SCREENING ONLY, cost):**
  - dense extraction 5.6 s for 20,000 rows
  - fit 113 s (incumbent about 11 s)
  - peak working set 622 MB
  - fold-0 macro-F1 0.9594 vs 0.9597 (not used for the decision)
- **Result (5-fold OOF, 16,000 development rows, original labels):**

  | Metric | Incumbent i1-c0 | ds-001 | Difference |
  |---|---|---|---|
  | Development macro-F1 | 0.9631 | 0.9621 | −0.0010 (95% CI −0.0023 to +0.0003) |
  | Development Accuracy | 0.9603 | 0.9592 | −0.0011 (95% CI −0.0025 to +0.0004) |
  | imbalance → healthy errors | 165 | 178 | +13 |
  | healthy → imbalance errors | 88 | 83 | −5 |
  | bearing_fault → healthy errors | 128 | 128 | 0 |
  | healthy → bearing_fault errors | 32 | 32 | 0 |

  - **Folds:** lower on both metrics in all 5 folds (−0.0003 to −0.0016).
  - **Paired rows:** 56 fixed, 73 broken (McNemar p = 0.16).
  - **Class F1:** every class −0.0000 to −0.0015.
  - **bearing_fault by mount:** motor_base recall 0.8986 → 0.8997; bearing_housing 0.9711 → 0.9701.
  - **Cost:** 5-fold fit 553.6 s vs 57.2 s (×9.7); 621 features.
  - Metrics recomputed independently from the saved OOF.
- **Decision:** **KEEP INCUMBENT.** No ablation and no reproduction run: the plan stops on a negative result. No refit, no candidate submission, no upload. 20 configurations have now been scored on the same development folds.
- **Interpretation (hypothesis, not tested):** the 69 engineered features already contain the order and envelope peaks the trees use. 552 extra correlated columns mostly add split candidates, and the remaining healthy-vs-mild-fault errors are not resolved by more spectral detail at 1 Hz resolution.
- **Report:** `reports/dense_spectrum/ds-001/comparison.md`
