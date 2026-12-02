# Phase 2 — Baseline

**Status:** COMPLETE (2026-12-02). See [BASELINE_REPORT.md](BASELINE_REPORT.md). Provisional incumbent: baseline_v2 (OOF macro-F1 0.8458; difference from v1 within noise).

**Objective:** Reproduce the starter-notebook baseline (simple statistics + wide FFT bands + HistGradientBoostingClassifier with `class_weight='balanced'`) as a script on the Phase 1 split.

**Deliverables:**
- Baseline script under `src/`/`scripts/` with a config in `configs/`
- Per-fold and aggregate macro-F1, Accuracy, per-class F1 logged in EXPERIMENT_LOG.md

**Exit criteria:**
- Baseline cross-validated metrics recorded with seed, split hash, data-manifest hash and commit
- Result reproducible by the other teammate from a clean checkout
