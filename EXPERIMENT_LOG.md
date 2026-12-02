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

From Phase 2 on, Accuracy and Macro-F1 are aggregate out-of-fold scores on the 16,000 development rows (fixed folds). They are not holdout or leaderboard scores.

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
