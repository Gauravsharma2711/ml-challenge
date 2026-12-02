# Phase 1 data profile (generated)

Generated 2026-12-02T19:31:13+05:30 by `scripts/profile_data.py`. Data manifest `e6e64f9c2998f724…`, split `58b330a454af7c4e…`. Descriptive only: no model, no test-label inference.

## Schema and missing values

**train_machines.csv**

| column | dtype | missing | unique |
|---|---|---|---|
| id | str | 0 | 20000 |
| machine_type | str | 0 | 4 |
| rpm | int64 | 0 | 2887 |
| load_pct | int64 | 0 | 81 |
| power_kw | float64 | 0 | 10 |
| bearing_model | str | 0 | 6 |
| sensor_mount | str | 0 | 2 |
| age_years | float64 | 0 | 227 |
| temperature_c | float64 | 0 | 453 |
| label | str | 0 | 5 |

**test_machines.csv**

| column | dtype | missing | unique |
|---|---|---|---|
| id | str | 0 | 10000 |
| machine_type | str | 0 | 4 |
| rpm | int64 | 0 | 2704 |
| load_pct | int64 | 0 | 81 |
| power_kw | float64 | 0 | 10 |
| bearing_model | str | 0 | 6 |
| sensor_mount | str | 0 | 2 |
| age_years | float64 | 0 | 206 |
| temperature_c | float64 | 0 | 430 |

**bearings.csv**

| column | dtype | missing | unique |
|---|---|---|---|
| bearing_model | str | 0 | 6 |
| bpfo_order | float64 | 0 | 6 |
| bpfi_order | float64 | 0 | 6 |
| bsf_order | float64 | 0 | 6 |
| ftf_order | float64 | 0 | 6 |

**sample_submission.csv**

| column | dtype | missing | unique |
|---|---|---|---|
| id | str | 0 | 10000 |
| label | str | 0 | 1 |

## Class counts (train)

| label | count | share |
|---|---|---|
| healthy | 5821 | 29.10% |
| imbalance | 3945 | 19.73% |
| misalignment | 3553 | 17.77% |
| bearing_fault | 3675 | 18.38% |
| looseness | 3006 | 15.03% |

## Categorical distributions (train vs test)

**machine_type**

| value | train n | train % | test n | test % |
|---|---|---|---|---|
| compressor | 4000 | 20.00 | 1958 | 19.58 |
| conveyor_motor | 4396 | 21.98 | 2239 | 22.39 |
| fan | 5202 | 26.01 | 2609 | 26.09 |
| pump | 6402 | 32.01 | 3194 | 31.94 |

**bearing_model**

| value | train n | train % | test n | test % |
|---|---|---|---|---|
| 22310 | 3343 | 16.71 | 1693 | 16.93 |
| 6205 | 3307 | 16.54 | 1739 | 17.39 |
| 6206 | 3329 | 16.64 | 1644 | 16.44 |
| 6305 | 3375 | 16.88 | 1684 | 16.84 |
| 6308 | 3360 | 16.80 | 1625 | 16.25 |
| NU206 | 3286 | 16.43 | 1615 | 16.15 |

**sensor_mount**

| value | train n | train % | test n | test % |
|---|---|---|---|---|
| bearing_housing | 14026 | 70.13 | 7002 | 70.02 |
| motor_base | 5974 | 29.87 | 2998 | 29.98 |

## Numeric columns (train vs test)

| column | split | min | p01 | median | p99 | max | mean | std |
|---|---|---|---|---|---|---|---|---|
| rpm | train | 696 | 737 | 1677 | 3541 | 3613 | 1939 | 843.4 |
| rpm | test | 696 | 732 | 1676 | 3547 | 3602 | 1929 | 842.9 |
| load_pct | train | 20 | 21 | 60 | 99 | 100 | 59.74 | 23.13 |
| load_pct | test | 20 | 21 | 60 | 99 | 100 | 60.33 | 22.83 |
| power_kw | train | 1.5 | 1.5 | 15 | 75 | 75 | 23.49 | 23.71 |
| power_kw | test | 1.5 | 1.5 | 15 | 75 | 75 | 23.43 | 23.69 |
| age_years | train | 0 | 0.4 | 4.3 | 15.9 | 32.9 | 5.061 | 3.389 |
| age_years | test | 0 | 0.4 | 4.5 | 15.5 | 27.2 | 5.129 | 3.379 |
| temperature_c | train | 20.3 | 30.1 | 45.8 | 62.8 | 79.3 | 45.88 | 7.001 |
| temperature_c | test | 19.5 | 30.1 | 45.7 | 62.8 | 77.7 | 45.83 | 6.991 |

Two-sample KS statistic, train vs test: rpm 0.0116 (p=0.334), load_pct 0.0163 (p=0.0585), power_kw 0.0041 (p=1), age_years 0.0171 (p=0.0392), temperature_c 0.0099 (p=0.527)

## Signals (float32 statistics per row, summarized)

| split | stat | min | p01 | median | p99 | max |
|---|---|---|---|---|---|---|
| train | mean | -0.02087 | -0.008616 | -0.0002098 | 0.003101 | 0.01159 |
| train | std | 0.009664 | 0.02092 | 0.07119 | 0.3393 | 0.7714 |
| train | true_rms | 0.009665 | 0.02092 | 0.07121 | 0.3393 | 0.7715 |
| train | peak_abs | 0.02493 | 0.05453 | 0.1937 | 0.7564 | 1.636 |
| train | kurtosis | -1.7 | -1.498 | -0.7051 | 2.867 | 7.199 |
| test | mean | -0.02553 | -0.008798 | -0.0002031 | 0.00332 | 0.01246 |
| test | std | 0.01153 | 0.02149 | 0.07079 | 0.3541 | 0.9489 |
| test | true_rms | 0.01153 | 0.02149 | 0.0708 | 0.3541 | 0.949 |
| test | peak_abs | 0.02895 | 0.05655 | 0.1938 | 0.7808 | 1.849 |
| test | kurtosis | -1.739 | -1.493 | -0.7009 | 2.688 | 7.559 |

`true_rms` = sqrt(mean(x²)); `std` removes the per-row mean. Max (true_rms − std): train 0.00123 g, test 0.00166 g. KS(true_rms train vs test) = 0.0087.

### 1X alignment evidence (no labels used)

Ratio = max |FFT| within ±1 bin of rpm/60 Hz ÷ median |FFT| over 1–399 Hz. Pairing each signal with its own CSV rpm is compared against a random re-pairing (control).

| split | median ratio (own rpm) | median ratio (shuffled rpm) | share > 5 (own) | share > 5 (shuffled) |
|---|---|---|---|---|
| train | 76.39 | 2.97 | 1.000 | 0.342 |
| test | 75.94 | 2.99 | 1.000 | 0.346 |

## Duplicates, IDs, reference join

| check | value |
|---|---|
| exact_signal_within_train | 0 |
| exact_signal_within_test | 0 |
| exact_signal_across | 0 |
| metadata_tuple_dups_within_train | 0 |
| metadata_tuple_dups_within_test | 0 |
| metadata_tuples_shared_train_test | 0 |
| id train_unique | 20000 |
| id test_unique | 10000 |
| id overlap | 0 |
| id train_prefixes | {'FD': 20000} |
| id test_prefixes | {'FX': 10000} |
| id train_lengths | {9: 20000} |
| id test_lengths | {9: 10000} |
| id sample_ids_equal_test_order | True |
| bearing_models | ['6205', '6206', '6305', '6308', 'NU206', '22310'] |
| train_rows_joined | 20000 |
| train_rows | 20000 |
| test_rows_joined | 10000 |
| test_rows | 10000 |
