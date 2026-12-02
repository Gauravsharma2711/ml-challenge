# Handoff

Update this file on every push. Keep earlier handoffs in the history section below; don't erase them.

## Current state

- **Current phase:** 1 of 5, Data Integrity & Leakage-Free Validation. **COMPLETE.**
- **Current owner:** Gauravsharma2711 (hands off after pushing Phase 1)
- **Branch:** `main` (remote `origin` = https://github.com/Gauravsharma2711/ml-challenge)
- **Phase 1 starting commit:** `36128659d726dde601b58a9fc2762afaefedc886` (setup commit)
- **Setup state:** complete and re-verified (`pip check` clean; input verifier 0 errors).
- **Current best model:** none. **Accuracy:** NOT RUN. **Macro-F1:** NOT RUN.
- **Data-manifest hash:** `e6e64f9c2998f72401b0a5bd374e3899e9cda8c2bf64152286fbbe8eec583c31` (unchanged)
- **Split hash:** `58b330a454af7c4eb18776d9e2efe6c058f578d2e41b32cd7001c7d66fa8a548`

## Phase 1 artifacts

| What | Where |
|---|---|
| Audit and leakage report | `phases/01_data_integrity/AUDIT_REPORT.md` |
| Generated data profile | `phases/01_data_integrity/DATA_PROFILE.md`, `reports/data_profile.json` |
| Evaluation contract | `phases/01_data_integrity/EVALUATION_CONTRACT.md`, `configs/evaluation.json` |
| Fixed split | `reports/splits/train_assignments.csv` (`id,row_index,partition,fold`), `reports/splits/manifest.json`, `configs/validation.json` |
| Split and loader verification | `reports/phase1_verification.json` (48/48 PASS) |
| Loader | `src/factory_doctor/data.py` (`load_dataset`, `join_bearings`, `get_signals`, `iter_signal_batches`, `feature_columns`) |
| Scripts | `scripts/make_splits.py`, `scripts/verify_splits.py`, `scripts/profile_data.py` |

## For the next teammate

1. `git pull --ff-only` on `main`.
2. Environment: follow README "Setup". Install from `requirements.txt` as-is (Python 3.13). Report any incompatibility here; don't re-lock silently.
3. Data: get the same 8 organizer files from the Hack4Hack portal into any local folder. Set `FACTORY_DOCTOR_DATA_DIR` or pass `--data-dir`.
4. Verify:
   - Run `.\.venv\Scripts\python.exe scripts\verify_inputs.py --reports-dir $env:TEMP\fd_check`. It must exit 0, and the manifest hash must equal the one above.
   - Run `.\.venv\Scripts\python.exe scripts\verify_splits.py`. It must report 48/48 passed.
   - Rerunning `scripts\make_splits.py` must print "reused, not rewritten".
5. Use only the development folds for Phases 2–4. **Don't touch the confirmation holdout** until the one-time Phase 5 evaluation.

## Limitations

- The CSV↔NPY pairing is positional, per the organizer. 1X-peak evidence strongly supports it (100% of rows vs. about 34% under re-pairing), but it is not proven at row level.
- Duplicate checks are exact-only; near-duplicates and shared physical machines have not been tested.
- About 1% of training labels are noisy (per the organizer); they are not corrected.

## Blockers / open issues

- The GitHub repository is **still public** (checked 2026-12-02). Competition rules forbid sharing code, predictions or labels between teams. Make it private before Phase 2 modelling code is pushed. Raw data stays git-ignored.

## Next action

**Phase 2 of 5, Baseline & Evaluation Harness.** Start it only when separately authorized. Follow `phases/01_data_integrity/EVALUATION_CONTRACT.md` and `phases/02_baseline/README.md`.

## Handoff history

- 2026-12-02 · Gauravsharma2711 · setup-001: workspace initialized; inputs verified; metrics NOT RUN.
- 2026-12-02 · Gauravsharma2711 · p1-001: Phase 1 complete; split `58b330a4…` frozen; 48/48 checks; metrics NOT RUN.
