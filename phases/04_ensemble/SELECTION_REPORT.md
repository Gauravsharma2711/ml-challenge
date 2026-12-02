# Phase 4 selection report: ensembling, calibration and decision tuning

**Decision: keep the single model p3-002 with plain argmax.** No blend, calibration, decision rule or stacker met the selection policy that was fixed before fitting (`PHASE4_PLAN.md`).

- **Starting commit:** `62399b4` (main)
- **Data-manifest hash:** `e6e64f9c2998f72401b0a5bd374e3899e9cda8c2bf64152286fbbe8eec583c31`
- **Split hash:** `58b330a454af7c4eb18776d9e2efe6c058f578d2e41b32cd7001c7d66fa8a548`
- **Confirmation holdout:** NOT EVALUATED. **Test set:** not touched. **Leaderboard:** nothing uploaded.

All scores below are development-selection results. Each row's prediction comes from rules fitted without that row's outer-fold labels. They are still not an independent confirmation, because the configuration is chosen by looking at these numbers.

## 1. Candidate audit

All six Phase 3 runs pass (`reports/phase04/candidate_audit.json`). Each run has:

- one OOF row for each of the 16,000 development rows, and no holdout or test rows
- id, row_index, label and fold mapping that match the saved split
- data-manifest, split and config hashes that match
- finite probabilities in [0, 1], rows summing to 1 (largest deviation 1.4e-8), columns in contract order, and predictions equal to the argmax
- metrics that recompute exactly from the saved predictions

**Outer-prediction reuse:** refitting fold 0 for p3-002, p3-003 and p3-001 reproduces the saved Phase 3 OOF probabilities. The largest absolute difference is 5e-9 and the labels are identical (`reports/phase04/outer_reuse_spotcheck.json`).

## 2. Diversity and shortlist

The candidates are highly redundant:

- **Probability correlation:** 0.990–0.999
- **Disagreement:** 0.4–1.8% of rows
- **Error overlap:** 0.66–0.90
- **Oracle accuracy:** 0.9676 for the three-model shortlist, against 0.9603 for p3-002. This is the most that any combination of these models could gain, and no realistic rule reaches it.

| Shortlisted | Reason |
|---|---|
| p3-002 | the incumbent |
| p3-003 | strongest alternative |
| p3-001 | most different errors |

p3-004 and p3-006 are near-copies of p3-002. p3-005 was rejected in Phase 3.

## 3. Evaluation design

Nested cross-fitting on the five saved development folds:

1. For outer fold k, the outer-training rows are the other 12,800.
2. Each shortlisted model is refitted four times on 9,600 rows (inner folds j ≠ k) to produce inner OOF probabilities for every outer-training row. In total that is 60 inner fits, cached in `cache/phase04/` (git-ignored).
3. Blend weights, decision weights and temperature are fitted only on those inner OOF probabilities and outer-training labels.
4. The rule is applied to the outer fold-k probabilities. These come from each model refitted on the 12,800 outer-training rows, which are the verified Phase 3 OOF predictions.

The verification suite checks label independence directly: scrambling outer fold k's labels leaves every fitted rule unchanged (`scripts/verify_phase4.py`).

## 4. Results (outer OOF, 16,000 development rows)

| Configuration | Macro-F1 | Accuracy | Fold macro-F1 | Log loss | Brier | Cost (inference vs c0) | Decision |
|---|---|---|---|---|---|---|---|
| c0 p3-002, argmax | **0.9631** | **0.9603** | 0.9597 / 0.9635 / 0.9627 / 0.9643 / 0.9655 (std 0.0022) | 0.1605 | 0.0664 | 1.0× | **reference, kept** |
| c1 equal blend (p3-002, p3-003, p3-001) | 0.9643 | 0.9616 | 0.9584 / 0.9669 / 0.9637 / 0.9657 / 0.9668 (std 0.0035) | 0.1569 | 0.0655 | 3.6× | not justified |
| c2 learned blend (grid step 0.25) | 0.9632 | 0.9604 | 0.9576 / 0.9640 / 0.9646 / 0.9651 / 0.9648 (std 0.0032) | 0.1568 | 0.0653 | 3.6× | not justified |
| c3 p3-002 + class-weighted argmax | 0.9634 | 0.9606 | 0.9588 / 0.9642 / 0.9633 / 0.9643 / 0.9662 (std 0.0028) | 0.1605 | 0.0664 | 1.0× | not justified |
| c4 learned blend + class weights | 0.9633 | 0.9604 | 0.9574 / 0.9640 / 0.9648 / 0.9651 / 0.9651 (std 0.0033) | 0.1568 | 0.0653 | 3.6× | not justified |
| c5 p3-002 + temperature scaling | 0.9631 | 0.9603 | identical to c0 | **0.4367** | **0.1693** | 1.0× | rejected (worse probabilities) |
| c6 stacking | — | — | — | — | — | — | SKIPPED: oracle gap 0.0061 < 0.010 |

**Brier convention:** mean over rows of Σ_c (p_c − 1[y = c])², with values from 0 to 2.

**Paired comparison with c0** (same 16,000 rows; 2,000 bootstrap resamples with seed 0):

| Configuration | Δ macro-F1 | 95% CI | Δ Accuracy | Folds improved | McNemar p | Largest class F1 drop | Policy result |
|---|---|---|---|---|---|---|---|
| c1 | +0.0012 | [+0.0001, +0.0022] | +0.0013 | 4/5 | 0.033 | −0.00004 (bearing_fault) | fails Δ ≥ 0.003 and cost ≤ 3× |
| c2 | +0.0001 | [−0.0008, +0.0011] | +0.0001 | 3/5 | 0.90 | −0.0004 | fails Δ, CI and folds |
| c3 | +0.0003 | [−0.0005, +0.0010] | +0.0003 | 4/5 | 0.54 | −0.0002 | fails Δ and CI |
| c4 | +0.0002 | [−0.0008, +0.0011] | +0.0002 | 3/5 | 0.80 | −0.0003 | fails Δ, CI and folds |
| c5 | 0.0000 | [0, 0] | 0.0000 | 0/5 | 1.0 | 0 | labels unchanged; probabilities worse |

Full table: `reports/phase04/ablation_report.csv` and `reports/phase04/selection.json`.

## 5. Interpretation and uncertainty

- **c1, the equal blend, is the only configuration with a CI above zero.** Its gain of +0.0012 is less than half the pre-registered +0.003 bar, it costs 3.6× more to train and predict, and it increases fold variance (std 0.0035 against 0.0022). Fold 0 gets worse.
  - Most of the gain probably comes from p3-003 on its own, which scored 0.9642 in Phase 3 (+0.0011, CI including 0).
  - This is a small, uncertain gain. It is not a reason to add two more models to the final pipeline.
- **Learned weights (c2, c4) do worse than equal weights.** The fitted blend weights change from fold to fold: (0.25, 0.5, 0.25), (0.75, 0.25, 0), (0.5, 0.5, 0), (0.5, 0.25, 0.25), (0.75, 0, 0.25). This pattern means the rule is fitting noise, not a stable signal.
- **Decision weights (c3) are unstable too.** For example, the imbalance weight ranges from 0.8 to 1.25 across folds. The +0.0003 change is noise.
- **Stacking was skipped by the rule fixed in advance.** Even a perfect chooser could gain at most 0.6 percentage points of accuracy over c1.

### Why temperature scaling made probabilities worse (c5)

The fitted temperature was about 2.9 in all five outer folds, but applying it raised held-out log loss from 0.1605 to 0.4367. This is a real effect, not an alignment bug.

**Checks:**

- Inner predictions are aligned: inner-OOF accuracy is 0.961–0.968 on each inner fold of outer fold 0, compared with 0.957 on the outer fold.
- The inner models are much more confident: mean max-probability is 0.993–0.995, against 0.968 for the outer models.
- Inner log loss at T = 1 is 0.26–0.35, against 0.19 on the outer fold.

**Cause:**

- `HistGradientBoostingClassifier(early_stopping='auto')` turns early stopping on only when the training set has more than 10,000 rows.
- The inner fits use 9,600 rows, so they run all 300 iterations and become overconfident.
- The outer fits use 12,800 rows, so they stop early.
- A synthetic check confirmed this on scikit-learn 1.9.1: 9,600 rows ran 300 iterations, while 12,800 rows stopped early at 81.

The temperature therefore corrected overconfidence that the outer and final models do not have.

**Implications:**

- **For Phase 5:** fits on 16,000 or 20,000 rows have early stopping on, like the outer fits. The frozen recipe is unaffected.
- **For c2–c4:** their rules were fitted on more confident inner probabilities than the ones they are applied to. This mismatch is conservative and could slightly understate them. It cannot explain the decision, though: c1 learns nothing from the inner fits and still falls short of the bar.
- **Future rule fitting** on smaller inner folds should fix `early_stopping` explicitly so inner and outer models are trained the same way (listed in HANDOFF).

No probability-quality requirement exists (the competition scores labels), so calibration would not be kept even if it had helped.

## 6. Reproducibility and verification

`scripts/verify_phase4.py` covers:

- unit checks on the rules
- label independence for outer folds 0 and 3
- a refit of the saved c2 weights
- artifact coverage and metric recomputation
- a full rerun of the `evaluate` stage, compared byte for byte with the saved outer predictions
- raw-input SHA-256 and split checksum

The result is in `reports/phase04/phase4_verification.json`. The run summary is in `EXPERIMENT_LOG.md`.

## 7. Selected pipeline

**p3-002 alone with plain argmax** (`configs/experiments/p3-002.json`). Outer OOF macro-F1 is **0.9631** and Accuracy **0.9603**. These are the same as the Phase 3 development OOF scores, because no Phase 4 component was retained.

The frozen procedure is in `FROZEN_RECIPE.md`.

**Optimism caveat:** across Phases 3 and 4, 13 configurations were scored on the same development folds. 0.9631 is a development estimate. The one-time evaluation of the confirmation holdout in Phase 5 is the unbiased check.
