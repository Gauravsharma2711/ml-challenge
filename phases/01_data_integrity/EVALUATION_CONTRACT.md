# Evaluation Contract (Phases 2–5)

Machine-readable copy: `configs/evaluation.json`. Every reported score must follow this contract.

## Classes and data

- **Fixed class order:** `healthy, imbalance, misalignment, bearing_fault, looseness`. Use it as `labels=` in every metric call and in every confusion matrix's rows (true class) and columns (predicted class).
- **Development data:** the 16,000 `partition == development` rows of `reports/splits/train_assignments.csv`, using the folds in that file. The split is identified by SHA-256 `58b330a4…a548`; log it with every result.
- **Confirmation holdout:** 4,000 rows, evaluated **once** in Phase 5 with the final frozen pipeline. Never use it for selecting a model, features, ensemble or thresholds.

## Metrics

- **Primary metric:** macro-F1 = `f1_score(y_true, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0)`. All five classes count, including any class with no predictions.
- **Secondary metric:** Accuracy.
- **Report every time:**
  - per-class precision, recall and F1 (`labels=CLASS_ORDER`, `zero_division=0`)
  - confusion matrix in class order
  - per-fold macro-F1 and Accuracy
  - aggregate scores
- **Two aggregates, kept apart:**
  - `cv_macro_f1_mean_folds` (with its std) is the mean of the five per-fold macro-F1 values.
  - `oof_macro_f1` is a single macro-F1 over all 16,000 out-of-fold predictions together.
  - Report both and keep their names distinct. **Promotions are decided on `oof_macro_f1`, with the fold mean ± std as a stability check.**
- **Fixed thresholds:** report `oof_accuracy` and the OOF per-class F1 as well. Decision thresholds and class weights count as model choices: tune them inside training folds or on OOF development predictions, never on the holdout.

## Leakage-free procedure

1. For each fold k, train on development rows with `fold != k` and predict rows with `fold == k`. Every out-of-fold prediction must come from a model that never saw that row.
2. **All learned preprocessing is fitted on the training-fold rows only**, then applied to the held-out fold. That includes scaling, encoding, PCA, feature selection, per-machine-type normalization, imputation and noise filtering. Fixed, non-learned transforms such as an FFT can be computed for all rows.
3. Never use `id`, `row_index`, `partition`, `fold` or `label` as features (see `factory_doctor.data.feature_columns`).
4. Fix and log the seeds. Never change split seeds to improve results.
5. Test-set predictions come from a model refit on development rows, or on development plus holdout only after the one-time Phase 5 holdout evaluation, as declared in the log.

## Promotion policy

- A change is promoted only if `oof_macro_f1` improves, and the log records the change in each class's F1, Accuracy and runtime.
- If macro-F1 rises while Accuracy falls, that tradeoff must be stated explicitly. Accuracy only breaks near-ties.
- All numbers are measured. Anything not run is `NOT RUN`.
