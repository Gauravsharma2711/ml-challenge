# ds-001 vs i1-c0: dense-spectrum comparison

Development 5-fold OOF on the same 16,000 saved development rows and original labels. These are local development scores, selection-biased (repeated use of the same folds), and are **not** comparable with the public leaderboard macro-F1 (0.9733, user-reported, different rows and quantity).

| Metric | Incumbent | Candidate | Difference |
|---|---|---|---|
| Aggregate development macro-F1 | 0.9631 | 0.9621 | -0.0010 (95% CI -0.0023 to +0.0003) |
| Development Accuracy | 0.9603 | 0.9592 | -0.0011 (95% CI -0.0025 to +0.0004) |
| imbalance → healthy errors | 165 | 178 | +13 |
| healthy → imbalance errors | 88 | 83 | -5 |
| bearing_fault → healthy errors | 128 | 128 | +0 |
| healthy → bearing_fault errors | 32 | 32 | +0 |

Paired row changes: candidate right / incumbent wrong **56**, incumbent right / candidate wrong **73** (exact McNemar p = 0.159).

## Per fold

| Fold | Inc macro-F1 | Cand macro-F1 | Δ | Inc Acc | Cand Acc | Δ |
|---|---|---|---|---|---|---|
| 0 | 0.9597 | 0.9594 | -0.0003 | 0.9569 | 0.9566 | -0.0003 |
| 1 | 0.9635 | 0.9620 | -0.0014 | 0.9600 | 0.9584 | -0.0016 |
| 2 | 0.9627 | 0.9614 | -0.0013 | 0.9600 | 0.9584 | -0.0016 |
| 3 | 0.9643 | 0.9634 | -0.0008 | 0.9619 | 0.9609 | -0.0009 |
| 4 | 0.9655 | 0.9644 | -0.0011 | 0.9625 | 0.9616 | -0.0009 |

## Per class (OOF)

| Class | Support | Inc P / R / F1 | Cand P / R / F1 | Δ F1 |
|---|---|---|---|---|
| healthy | 4657 | 0.9237 / 0.9644 / 0.9436 | 0.9198 / 0.9656 / 0.9422 | -0.0014 |
| imbalance | 3156 | 0.9669 / 0.9433 / 0.9549 | 0.9680 / 0.9395 / 0.9535 | -0.0014 |
| misalignment | 2842 | 0.9756 / 0.9722 / 0.9739 | 0.9756 / 0.9708 / 0.9732 | -0.0007 |
| bearing_fault | 2940 | 0.9831 / 0.9490 / 0.9657 | 0.9834 / 0.9486 / 0.9657 | -0.0000 |
| looseness | 2405 | 0.9807 / 0.9742 / 0.9775 | 0.9803 / 0.9717 / 0.9760 | -0.0015 |

## Confusion matrix (rows true, columns predicted; candidate, incumbent in brackets)

| true \ pred | healthy | imbalance | misalignment | bearing_fault | looseness |
|---|---|---|---|---|---|
| healthy | 4497 (4491) | 83 (88) | 33 (34) | 32 (32) | 12 (12) |
| imbalance | 178 (165) | 2965 (2977) | 13 (14) | 0 (0) | 0 (0) |
| misalignment | 54 (52) | 14 (13) | 2759 (2763) | 0 (1) | 15 (13) |
| bearing_fault | 128 (128) | 1 (1) | 2 (0) | 2789 (2790) | 20 (21) |
| looseness | 32 (26) | 0 (0) | 21 (21) | 15 (15) | 2337 (2343) |

## Bearing fault by sensor mount

| Mount | Support | Inc P / R / F1 | Cand P / R / F1 | bearing_fault → healthy (inc → cand) |
|---|---|---|---|---|
| bearing_housing | 2043 | 0.9915 / 0.9711 / 0.9812 | 0.9915 / 0.9701 / 0.9807 | 43 → 44 |
| motor_base | 897 | 0.9630 / 0.8986 / 0.9296 | 0.9642 / 0.8997 / 0.9308 | 85 → 84 |

## Cost (this machine)

- Features: incumbent 69 + dense 552 = 621.
- Dense extraction for 20,000 rows: 5.555 s uncached (measured when the cache was built).
- 5-fold fit: incumbent 57.171 s, candidate 553.57 s (×9.7); predict 0.343 s → 0.526 s; peak working set 559.3 MB.
- Early stopping iterations (candidate): [63, 60, 62, 70, 59]; incumbent [65, 62, 71, 74, 59].

## Decision (rule fixed in the config before the run)

- macro_f1_not_lower: no
- accuracy_not_lower: no
- credible_improvement_macro_f1: no
- credible_improvement_accuracy: no
- no_class_f1_drop_gt_0.01: yes
- Fold improvements: macro-F1 0/5, Accuracy 0/5.
- Phase 3 policy (continuity): reject (delta_ge_min False, ci_lower_gt_0 False, folds_improved_ge_4 False, no_class_drop_gt_0.01 True, cost_ok False).

**Decision: KEEP INCUMBENT.**
