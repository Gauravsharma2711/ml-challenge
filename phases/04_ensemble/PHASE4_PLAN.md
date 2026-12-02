# Phase 4 plan (written before any combination rule was fitted)

**Starting commit:** `62399b4` (main, pushed, clean).

**Single-model reference:** p3-002, with development OOF macro-F1 0.9631 and Accuracy 0.9603 (`reports/phase03/p3-002/`).

## Candidate audit (all six Phase 3 runs pass)

Each candidate has:

- one OOF prediction per development row (16,000 rows) and no holdout rows
- ids, row_index, labels and folds that match the split
- input-manifest, split and config hashes that match their configs
- probabilities finite, in [0, 1], with rows summing to 1 within 1.4e-8, columns in contract order, and the predicted label equal to the argmax
- metrics that recompute exactly from the saved files

Every row's prediction comes from a model fitted on the other four development folds (Phase 2/3 harness; preprocessing is per row, or fitted in-fold for p3-003). Full audit: `reports/phase04/candidate_audit.json`.

## Diversity (from the existing OOF files; diagnostic only)

The candidates are highly redundant:

- **Probability correlation:** 0.990–0.999 between candidates.
- **Disagreement:** 0.4–1.8% of rows.
- **Error overlap** (rows both get wrong ÷ rows either gets wrong): 0.66–0.90.
- **Oracle accuracy** (correct if any shortlisted model is correct): 0.9676 for the three-model shortlist, against 0.9603 for p3-002. That gap is the upper bound on what selection between these models could gain.

## Shortlist

| Candidate | Why |
|---|---|
| p3-002 | the incumbent, best reproducible single model |
| p3-003 | strongest alternative (in-fold normalization); disagrees with p3-002 on 0.88% of rows, error overlap 0.80 |
| p3-001 | most different errors (smaller feature set); disagrees on 1.67%, error overlap 0.68 |

**Excluded:**

- p3-004 and p3-006: near-copies of p3-002 (probability correlation ≥ 0.999, error overlap ≥ 0.88).
- p3-005: rejected in Phase 3, with diversity similar to p3-003 but a lower score.

## Evaluation design: nested cross-fitting on the saved folds

For each outer fold k in 0–4:

1. **Outer-training rows:** the development rows not in fold k (12,800 rows). Fold k's labels are never used to fit anything applied to fold k.
2. **Inner OOF:** for each inner fold j ≠ k, each shortlisted model is fitted on the outer-training rows not in fold j (9,600 rows) and predicts fold j. This gives inner OOF probabilities for all 12,800 outer-training rows (4 inner fits per model per outer fold).
3. **Fit the rule:** blend weights, decision weights, temperature or meta-model are fitted only on those inner OOF probabilities and outer-training labels.
4. **Outer base predictions:** each model fitted on all outer-training rows predicts fold k. These are exactly the Phase 3 OOF predictions for fold k (same rows, configuration and seed). They are reused after a spot-refit check confirms they are identical.
5. **Apply:** the rule learned in step 3 is applied to the fold-k probabilities. Fold-k predictions from all five outer folds are collected into the outer OOF set.

Inner fits use 9,600 rows instead of 12,800, so the inner probabilities come from slightly weaker models than the ones the rule is applied to. This is a known, conservative mismatch.

## Configurations (budget: 6 plus one conditional)

| ID | Configuration | Learned parameters |
|---|---|---|
| c0 | p3-002 alone, argmax | none (reference) |
| c1 | equal-weight mean of p3-002, p3-003, p3-001 | none |
| c2 | weighted mean; weights from the simplex grid with step 0.25 (15 weight vectors) | weights chosen by inner-OOF macro-F1 (ties go to the most equal weights) |
| c3 | p3-002 with class-weighted argmax, argmax_c(w_c · p_c), w_healthy = 1 | other w_c from {0.8, 0.9, 1.0, 1.1, 1.25}; 2 passes of coordinate ascent on inner-OOF macro-F1 (ties keep 1.0) |
| c4 | c2 followed by the c3-style decision weights | both fitted on inner OOF |
| c5 | temperature scaling of p3-002 (calibration) | T fitted by minimizing inner-OOF log loss, bounded to [0.25, 4]. For a single model this leaves the argmax unchanged, so it is judged on held-out log loss and Brier score only. |
| c6 (conditional) | stacking: multinomial logistic regression (L2, C = 1) on the log-probabilities of the three models | fitted on inner OOF. **Run only if** 3-model oracle accuracy minus the best of c1–c4's outer accuracy is ≥ 1.0 percentage point. |

**Brier convention:** mean over rows of Σ_c (p_c − 1[y = c])², with values from 0 to 2.

## Selection policy (fixed now)

A configuration replaces c0 only if all of these hold, on outer OOF rows compared with c0:

1. Δ macro-F1 ≥ +0.003
2. the paired bootstrap 95% CI lower bound is > 0
3. at least 4 of 5 outer folds improve
4. no class F1 drops by more than 0.01
5. inference cost is no more than 3× c0's, unless Δ ≥ +0.01

Otherwise **p3-002 alone remains the Phase 5 pipeline.** Calibration (c5) is kept only if a documented probability-quality requirement exists. None does yet: the competition scores labels.

Every outer result is a development-selection result, not an independent confirmation. The confirmation holdout is not touched in Phase 4.
