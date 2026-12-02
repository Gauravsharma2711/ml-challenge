# Handoff

Update this file on every push. Keep earlier handoffs in the history section below; don't erase them.

## Current state

- **Current owner:** Gauravsharma2711 (hands off after this push)
- **Branch:** `main` (remote `origin` = https://github.com/Gauravsharma2711/ml-challenge)
- **Starting commit:** none. The remote was empty (no refs, default branch `main`) when setup began. The repo was initialized in place so the local `raw/` data folder stayed untouched.
- **Setup state:** complete. `.venv` created, dependencies pinned in `requirements.txt`, inputs verified (0 required errors; `reports/setup_verification.md`).
- **Current best model:** none. **Accuracy:** NOT RUN. **Macro-F1:** NOT RUN.
- **Data-manifest hash:** `e6e64f9c2998f72401b0a5bd374e3899e9cda8c2bf64152286fbbe8eec583c31`

## For the next teammate

1. `git pull --ff-only` on `main`.
2. Environment: follow README "Setup". Install from `requirements.txt` as-is (Python 3.13). Report any incompatibility here; don't re-lock silently.
3. Data: get the same 8 organizer files from the Hack4Hack portal into any local folder. Set `FACTORY_DOCTOR_DATA_DIR` or pass `--data-dir`.
4. Run `.\.venv\Scripts\python.exe scripts\verify_inputs.py`. It must exit 0, and `git diff reports/input_manifest.json` must show only `generated_at` changing (same checksums). Revert the regenerated reports if nothing else changed.

## Blockers / open issues

- The GitHub repository is **public**. Competition rules forbid sharing code, predictions or labels between teams. Consider making it private before modelling code or submissions are pushed. Raw data is git-ignored for this reason.

## Next action

Request or execute **Phase 1 (data integrity)** only when it has been separately authorized. See `phases/01_data_integrity/README.md`.

## Handoff history

- 2026-12-02 · Gauravsharma2711 · setup-001: workspace initialized; inputs verified; metrics NOT RUN.
