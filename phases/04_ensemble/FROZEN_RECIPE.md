# Frozen Phase 5 recipe

Frozen at the end of Phase 4 (2026-12-02). Phase 5 must follow this recipe exactly. Any change needs a new development evaluation and is not allowed after the confirmation holdout has been scored.

## Pipeline

| Item | Value |
|---|---|
| Configuration | `configs/experiments/p3-002.json` (SHA-256 `3b8b0bec…c59c97a99a` at commit `62399b4`) |
| Features | 69 per-row features: `composite` set, `v2_true_rms` baseline (22), `order_spectrum` (28), `bearing_envelope` (19). `src/factory_doctor/features.py` produces them via `load_or_extract` / `build_features`. All are per-row, so nothing in preprocessing is fitted. |
| Excluded from features | `id`, `row_index`, `partition`, `fold`, `label`. `bearing_model` is a string, joined to `bearings.csv` only to get the bearing fault orders. |
| Model | `sklearn.ensemble.HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, class_weight='balanced', random_state=0)`, other parameters at their defaults. `early_stopping='auto'` is active, because every Phase 5 fit has more than 10,000 rows. |
| Class order | `healthy, imbalance, misalignment, bearing_fault, looseness` (`configs/evaluation.json`). Align probability columns to this order explicitly via `model.classes_`. |
| Combination | none (single model) |
| Calibration | none |
| Decision rule | plain argmax over the aligned probabilities, with ties going to the first class in contract order. Exactly one label per row. |
| Seeds | model `random_state=0`; split seed 42 (already frozen in `reports/splits/`) |
| Environment | Python 3.13.5; numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1 (`requirements.txt`) |

**Development evidence (selection-biased):** OOF macro-F1 0.9631 and Accuracy 0.9603 on 16,000 rows (`reports/phase03/p3-002/`, `reports/phase04/c0_single_p3-002/`).

## Phase 5 procedure

1. **Verify** inputs (manifest hash `e6e64f9c…`), the split (`58b330a4…a548`) and `requirements.txt` versions.
2. **Confirmation fit:** fit the pipeline above once on all 16,000 development rows.
3. **One-time holdout evaluation:** predict the 4,000 confirmation-holdout rows once. Report macro-F1, Accuracy, the per-class report and the confusion matrix. No tuning after this, whatever the result.
4. **Final fit:** refit the same pipeline on all 20,000 training rows (development + holdout). No parameter changes.
5. **Predict test:**
   - Run on the 10,000 test rows in original `test_machines.csv` order: one label per row from the five allowed labels, with the `id` column taken unchanged from `test_machines.csv`.
   - Do not use `sample_submission.csv` labels; they are placeholders.
6. **Validate** with `scripts/validate_submission.py <csv>` (format only). Upload only when the owner says to.

**No cross-fitted components to regenerate.** No calibrator, blend weights, decision weights or meta-model were kept, so the final full-data fit is just steps 2 and 4.

## Fallback

The fallback is this pipeline. If Phase 5 cannot run it, the earlier recoverable reference is `configs/baseline_v2.json`, with OOF macro-F1 0.8458.

## Rejected Phase 4 components (do not add in Phase 5)

The equal three-model blend, learned blend, class-weighted argmax, blend plus class weights, temperature scaling and stacking were all rejected or skipped. Reasons are in `SELECTION_REPORT.md`.
