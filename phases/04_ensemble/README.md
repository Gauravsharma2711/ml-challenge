# Phase 4: Ensembling, Calibration & Decision Tuning

**Status:** COMPLETE (2026-12-02). The selected pipeline is the single model p3-002 with argmax; no combination was justified.

**Objective:** Test with honest nested cross-fitting whether blending Phase 3 models, calibrating them, or tuning class-weighted decisions improves development macro-F1. Keep the best single model if not.

| Document | Content |
|---|---|
| `PHASE4_PLAN.md` | Audit, shortlist, nested design and selection policy, written before fitting |
| `SELECTION_REPORT.md` | Results, uncertainty, rejected configurations, calibration diagnosis |
| `FROZEN_RECIPE.md` | Exact Phase 5 training and inference recipe |

**Commands:**

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_phase4.py audit
.\.venv\Scripts\python.exe scripts\evaluate_phase4.py spotcheck
.\.venv\Scripts\python.exe scripts\evaluate_phase4.py inner --candidate p3-002   # likewise p3-003 and p3-001; about 5-7 min each, cached in cache\phase04\
.\.venv\Scripts\python.exe scripts\evaluate_phase4.py evaluate
.\.venv\Scripts\python.exe scripts\verify_phase4.py
```

**Exit criteria:**

- [x] Candidate provenance and alignment verified
- [x] Learned rules evaluated with outer folds whose labels were never used to fit them
- [x] Single-model fallback kept and selected
- [x] Added complexity measured and rejected
- [x] Frozen recipe documented
- [x] Raw data, split and holdout isolation unchanged
