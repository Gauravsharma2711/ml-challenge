# Phase 1 — Data integrity

**Status:** COMPLETE (2026-12-02). See [AUDIT_REPORT.md](AUDIT_REPORT.md), [DATA_PROFILE.md](DATA_PROFILE.md), [EVALUATION_CONTRACT.md](EVALUATION_CONTRACT.md).

**Objective:** Go beyond the setup verifier: characterize the data (per-class/per-machine-type distributions, rpm ranges, mount effects, train/test covariate shift) and fix a reproducible, stratified cross-validation split.

**Deliverables:**
- EDA notes and compact figures under `phases/01_data_integrity/`
- A committed split definition (fold assignment by original row position) and its SHA-256 `split_hash`
- An EXPERIMENT_LOG entry referencing the current `reports/input_manifest.json` hash

**Exit criteria:**
- `scripts/verify_inputs.py` passes on the owner's machine
- Split file committed, hash recorded, class balance per fold documented
- No model trained; no test labels inferred
