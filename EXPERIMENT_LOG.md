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
