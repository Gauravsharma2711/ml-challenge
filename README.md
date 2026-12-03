# Factory Doctor — Hack4Hack ML Challenge, Round 1

Single-label classification of machine vibration (1 s, 2048 samples @ 2048 Hz, in g) into
`healthy`, `imbalance`, `misalignment`, `bearing_fault`, `looseness`.

- **Primary metric:** macro-F1 over all five labels. **Secondary:** Accuracy.
- **Current model:** p3-002 (69 features, HistGradientBoosting), unchanged after improvement cycle 1 (round 3 review: no promotion).
  - Development 5-fold OOF (16,000 rows, selection-biased): macro-F1 0.9631, Accuracy 0.9603.
  - Confirmation holdout (4,000 rows, used once): macro-F1 0.9670, Accuracy 0.9645.
  - Public leaderboard: 0.9733 user-reported; its link to the submission file is not yet recorded in `UPLOAD_RECORD.md`.
  - Details: `EXPERIMENT_LOG.md`, `phases/05_final_submission/FINAL_REPORT.md`.

## Layout

| Path | Purpose |
|---|---|
| `src/factory_doctor/` | Project package (`paths.py`: data-directory resolution) |
| `configs/` | `expected_inputs.json` (audit expectations), `data.example.env` (template) |
| `scripts/verify_inputs.py` | Read-only verification of all organizer inputs |
| `src/factory_doctor/data.py` | Order-preserving loader (`row_index`, bearing join, memmapped float16 → float32 batches) |
| `scripts/make_splits.py` / `verify_splits.py` | Fixed split (`reports/splits/`) and its 48 integrity/loader checks |
| `scripts/profile_data.py` | Descriptive data profile (`phases/01_data_integrity/DATA_PROFILE.md`) |
| `src/factory_doctor/features.py` | Baseline features: `v1_std` (faithful starter) and `v2_true_rms`, plus a keyed feature cache |
| `src/factory_doctor/evaluation.py` | OOF harness on the fixed development folds (evaluation contract) |
| `scripts/evaluate_baseline.py --config <cfg>` | Runs one config → `reports/phase02/<name>/` |
| `scripts/compare_baselines.py` / `verify_phase2.py` | Paired comparison; 61 Phase 2 checks including a reproducibility rerun |
| `scripts/validate_submission.py <csv>` | Submission format validator (format only, not a score) |
| `src/factory_doctor/{order_spectrum,bearing_envelope,time_shape}.py` | Phase 3 per-row feature families (composite sets in `features.py`) |
| `scripts/run_experiment.py` | Runs one experiment and compares it with the incumbent (paired stats, pre-registered policy, slices) → `reports/phase03/<id>/` |
| `scripts/verify_phase3.py` | Phase 3 checks (known signals, bounds, leakage, artifacts, integrity) |
| `src/factory_doctor/ensemble.py` | Phase 4 blend, class-weighted argmax, temperature and stacking rules (pure functions) |
| `scripts/evaluate_phase4.py` | Phase 4 audit, inner cross-fitting, outer evaluation and selection → `reports/phase04/` |
| `scripts/verify_phase4.py` | Phase 4 checks (rule units, label independence, artifacts, reproducibility rerun, integrity) |
| `configs/final_pipeline.json` / `src/factory_doctor/final_pipeline.py` | Frozen final pipeline (hash-pinned config) and its shared fit/predict code |
| `scripts/train_final.py confirm\|full` | One-time confirmation-holdout evaluation; final fit on all 20,000 rows → `models/phase05/` (git-ignored) |
| `scripts/predict.py` | Test inference with the saved model → validated `submissions/factory_doctor_final-p3-002.csv` |
| `scripts/diagnose_round1.py` | Improvement cycle 1 read-only error diagnosis on development rows → `reports/improvement_r1/error_diagnosis.json` |
| `src/factory_doctor/label_quality.py` / `models.py::HealthyReferenceHGB` | Improvement cycle 1: capped suspected-label flagging; in-fold healthy-reference residual wrapper |
| `scripts/run_multirocket.py` | Cycle 1 E2a MultiRocket OOF run (isolated `.venv-e2`, `requirements-e2.txt`) |
| `scripts/run_blend.py` / `run_noise_weighting.py` / `verify_improvement.py` | Cycle 1 fixed equal blend; nested noisy-label down-weighting; round-2 verification |
| `scripts/protect_incumbent.py [--check]` | Records / re-checks SHA-256 of the production pipeline → `reports/dense_spectrum/incumbent_protection.json`; local backups in `models/backups/` (git-ignored) |
| `src/factory_doctor/dense_spectrum.py` / `scripts/run_dense_spectrum.py` / `verify_dense_spectrum.py` | Experiment ds-001: dense shaft-order and envelope spectra (not in production; result: keep incumbent) → `reports/dense_spectrum/` |
| `scripts/verify_phase5.py` | Phase 5 checks (submission contract, fresh-process reproduction, refit determinism, integrity) |
| `reports/` | Input manifest (SHA-256), setup verification JSON + summary |
| `submissions/` | Validated submission CSVs; current release `factory_doctor_final-p3-002.csv` (see `phases/05_final_submission/UPLOAD_RECORD.md`) |
| `phases/01…05/` | Phase objectives, deliverables, exit criteria |
| `EXPERIMENT_LOG.md` / `HANDOFF.md` | Relay logs: append, never erase |

## Setup (Windows PowerShell; each teammate)

1. **Python 3.13** (verified with 3.13.5, 64-bit). Use a real install, e.g. from `py -0p`; a Windows Store
   `python.exe` alias that cannot run is not acceptable.
2. Create and populate the virtual environment from the pinned lock **without upgrading it**:
   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1          # if blocked, skip activation; the explicit path below works anyway
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pip check
   ```
   If the pinned versions fail to install on your machine, **report the incompatibility in `HANDOFF.md`**
   instead of regenerating `requirements.txt`. Do not change machine-wide execution policy.
3. **Obtain the organizer inputs** (the same 8 files from the Hack4Hack portal) into any local folder.
   Raw data is never committed (the repository is public; `raw/` and `*.npy` are git-ignored; no LFS).
4. Point the code at that folder with **one** of:
   - `--data-dir <path>` on the command line
   - `$env:FACTORY_DOCTOR_DATA_DIR = "<path>"`
   - a git-ignored `.env` at the repo root (copy `configs/data.example.env`)
   - default: `./raw/factory_doctor_round1`

   Local example (one teammate): `C:\Gaurav's Den\hackathon-projects\ml-hackathon\raw\factory_doctor_round1`
5. Verify the inputs, then compare checksums with `reports/input_manifest.json` (the verifier rewrites the
   report; `git diff reports/input_manifest.json` must show only the timestamp changing):
   ```powershell
   .\.venv\Scripts\python.exe scripts\verify_inputs.py
   ```
   Exit code 0 = all required checks passed.

## Data rules (apply to all phases)

- Preserve raw files and their row order; CSV row *i* ↔ NPY row *i* (positional; NPY has no IDs).
- `id` is never a feature. `bearing_model` is a string (e.g. `6205`, `NU206`).
- Cast float16 signal batches to float32 before statistics; never rewrite the source arrays.
- `sample_submission.csv` labels are placeholders, not test truth. ~1% of train labels are noisy:
  do not silently relabel or drop samples.

## Relay workflow

Only one teammate pushes at a time: `git pull --ff-only` → work → append to `EXPERIMENT_LOG.md` →
update `HANDOFF.md` → commit → `git push` (never force) → hand off.
