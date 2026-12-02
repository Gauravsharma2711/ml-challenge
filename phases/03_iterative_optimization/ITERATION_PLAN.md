# Phase 3 — Iteration 1 plan

This plan was written **before** any Phase 3 result was produced. It may not be edited after results come in; any deviation is logged in ITERATION_REPORT.md.

## Starting point (measured in Phase 2; `reports/phase02/baseline_v2/metrics.json`)

- **Incumbent:** `configs/baseline_v2.json`. It uses the 22 starter features with true RMS, fed to `HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, class_weight='balanced', random_state=0)`.
- **Scores:** OOF macro-F1 **0.8458** and OOF Accuracy **0.8441**. Mean fold macro-F1 is 0.8458 ± 0.0092; the folds score 0.8400, 0.8469, 0.8481, 0.8348 and 0.8592.
- **Class F1:** healthy 0.7957 / imbalance 0.9304 / misalignment 0.8573 / bearing_fault 0.9309 / looseness 0.7148.
- **Main errors:** healthy ↔ looseness (598 + 422 rows), bearing_fault → healthy (231), and misalignment ↔ looseness (169 + 141).
- **Runtime:** features about 3.6 s per 20,000 rows; 5-fold fit about 24.5 s.
- **Rejected so far:** nothing. v1 vs v2 was a tie and v2 was kept for correctness. The same comparison won't be repeated.
- **Starting commit:** `ee348cc` (Phase 2, committed locally and not yet pushed). The split hash is `58b330a4…a548`.

## Budget

At most **6 substantive experiments** (p3-001 … p3-006). Each is one feature family or one model change, fully evaluated on all 5 fixed development folds; there is no partial-fold screening. On top of that:

- **Ablations** of any promoted feature family against the previous incumbent. These are not counted in the budget.
- **One reproducibility rerun** of the final incumbent.

Expected runtime is under 2 minutes per experiment on CPU, about 15 minutes for the iteration. No new dependencies; only the scipy, numpy and scikit-learn already pinned.

## Backlog (ranked by Phase 2 errors and signal physics)

| ID | Hypothesis | Single change |
|---|---|---|
| p3-001 | Order-tracked amplitudes at 0.5X–10X of rpm/60, plus ratios (2X/1X, Σ3–10X/1X, half-orders/1X), harmonic concentration, flatness and entropy, separate healthy/looseness/misalignment better than wide fixed bands. 50/100 Hz hum amplitudes and the distance of 1X/2X from the hum lines are included as controls. | Add the `order_spectrum` family to the incumbent's features |
| p3-002 | Envelope-spectrum peaks at BPFO, BPFI and 2×BSF (from `bearings.csv` and rpm), with harmonics and shaft/cage sidebands, raise bearing_fault recall, especially at `motor_base` | Add the `bearing_envelope` family to the incumbent's features |
| p3-003 | The two families are complementary | Incumbent + whichever of 001/002 were accepted or retained (skipped if neither helped) |
| p3-004 | Time-domain shape indicators (peak-to-peak, asymmetry, clipping fraction, impulse/shape/margin factors) capture looseness's "clipped, lopsided waveform" | Add the `time_shape` family to the best feature set so far |
| p3-005 | `class_weight='balanced'` is not optimal for macro-F1 | Best feature set with `class_weight=None` (model change only) |
| p3-006 | The baseline HGB is capacity- or step-limited once the features are richer | Best set with `learning_rate=0.03, max_iter=1000` (early stopping unchanged; one change) |

Deferred to later iterations: per-machine-type normalization fitted within folds, interaction features, LightGBM/XGBoost, a 1D CNN. Ensembling, calibration and threshold tuning belong to Phase 4.

## Promotion policy (fixed in advance)

Each candidate is compared with the **current incumbent** on the same 16,000 development rows and folds. The comparison covers:

- OOF macro-F1
- OOF Accuracy
- per-class F1
- fold deltas
- a paired row bootstrap (2,000 resamples, seed 0) and an exact McNemar test

**Accept (new incumbent)** only if all of these hold:

1. Δ OOF macro-F1 ≥ +0.003
2. the bootstrap 95% CI lower bound for Δ macro-F1 is > 0
3. at least 4 of 5 folds improve
4. no class F1 drops by more than 0.01
5. fit-plus-feature cost is no more than 5× the incumbent's, unless Δ ≥ +0.01

Accuracy changes are recorded alongside. If macro-F1 rises while Accuracy falls, the tradeoff is stated.

**Retain as alternative:** Δ > 0 but at least one criterion fails. Kept for Phase 4 diversity; not promoted.

**Reject:** Δ ≤ 0, or a class regression > 0.01 with no offsetting robust gain.

An accepted feature family must also pass an **ablation**: removing it from the new incumbent must lose most of the gain.

## Integrity rules

- No row is ever used to train the model that predicts it.
- No transforms are fitted across folds; every Phase 3 feature is a deterministic per-row function of that row's signal, rpm and bearing model.
- Early stopping uses only the training fold.
- The confirmation holdout is **not evaluated**. No test predictions, no leaderboard.
- No relabelling or dropping of rows.
- Every score is a development OOF score. Choosing among 6+ candidates on the same folds makes the winner optimistic.
