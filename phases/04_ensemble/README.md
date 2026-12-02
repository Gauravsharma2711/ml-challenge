# Phase 4 — Ensemble

**Status:** NOT STARTED (requires separate authorization)

**Objective:** Combine diverse promoted models (out-of-fold predictions on the fixed split) and test whether the blend improves macro-F1.

**Deliverables:**
- Out-of-fold probability files (kept local/ignored if large) and blend config
- EXPERIMENT_LOG entry comparing ensemble vs best single model

**Exit criteria:**
- Ensemble adopted only if CV macro-F1 improves; tradeoffs (Accuracy, per-class F1, runtime) recorded
