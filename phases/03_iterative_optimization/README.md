# Phase 3 — Iterative optimization

**Status:** Iteration 1 COMPLETE (2026-12-02). Incumbent p3-002 (OOF macro-F1 0.9631, Accuracy 0.9603). See [ITERATION_PLAN.md](ITERATION_PLAN.md) and [ITERATION_REPORT.md](ITERATION_REPORT.md).

**Objective:** Improve macro-F1 one hypothesis at a time (order-tracked harmonics, half-orders, envelope spectrum at bearing frequencies, machine-type normalization, alternative models).

**Deliverables:**
- One EXPERIMENT_LOG entry per hypothesis, with a keep/reject decision
- Feature/model code and configs for every kept change

**Exit criteria:**
- A promoted model that beats the Phase 2 baseline on CV macro-F1 under the promotion policy in EXPERIMENT_LOG.md
- Rejected experiments still logged
