### Control reproduction (sklearn + E9.1, recomputed)

| Seed | Control full VN1 old validation | Control full VN1 selection | E9.1-S After (old validation / selection) | Difference | Within 0.006 | Pre-registered target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 57.2293 | 62.9056 | 57.2293 / 62.9056 | +0.0000 / +0.0000 | ok | 57.23 / 62.91 (gate, tolerance 0.006) |
| 1 | 56.9452 | 62.9683 | 56.9452 / 62.9683 | +0.0000 / +0.0000 | ok | no gate |
| 2 | 57.3086 | 62.8592 | 57.3086 / 62.8592 | +0.0000 / +0.0000 | ok | no gate |

### Label-free matching checks per seed

| Seed | Origins with identical rows | Max T1 difference | Mean XGBoost rounds | Mean sklearn n_iter | All forecasts finite and non-negative | max_delta_step fallbacks | Unseen category cells | Mean forecast ratio xgb/sk (informational) | Min Pearson (informational) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 29/29 | 0.0e+00 | 250.0 | 250.0 | yes | 0 | 52 | 0.970 to 1.036 | 0.970 |
| 1 | 29/29 | 0.0e+00 | 250.0 | 250.0 | yes | 0 | 52 | 0.978 to 1.051 | 0.975 |
| 2 | 29/29 | 0.0e+00 | 250.0 | 250.0 | yes | 0 | 65 | 0.982 to 1.048 | 0.984 |

### Before and After, old validation (4 origins), mean over seeds [0, 1, 2]

Before is sklearn HGB + E9.1 and After is XGBoost matched + E9.1, each as the GBM component of the published group blend (percent).

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 (old validation) | 57.16 | 56.89 | -0.27 |
| Full MAE (old validation) | 51.34 | 51.26 | -0.08 |
| Full Bias (old validation) | -5.82 | -5.63 | +0.19 |
| Client 0 (labels not trusted) VN1 (old validation) | 78.94 | 78.49 | -0.45 |
| Client 0 (labels not trusted) MAE (old validation) | 62.22 | 62.06 | -0.15 |
| Client 0 (labels not trusted) Bias (old validation) | 16.72 | 16.43 | -0.30 |
| Other 45 clients VN1 (old validation) | 59.18 | 58.84 | -0.33 |
| Other 45 clients MAE (old validation) | 50.63 | 50.53 | -0.10 |
| Other 45 clients Bias (old validation) | -8.54 | -8.31 | +0.23 |
| Top 10 clients pooled VN1 (old validation) | 55.11 | 54.78 | -0.33 |
| Top 10 clients pooled MAE (old validation) | 50.51 | 50.37 | -0.14 |
| Top 10 clients pooled Bias (old validation) | -4.60 | -4.41 | +0.19 |

### Before and After, selection (29 origins), mean over seeds [0, 1, 2]

Before is sklearn HGB + E9.1 and After is XGBoost matched + E9.1, each as the GBM component of the published group blend (percent).

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 (selection) | 62.91 | 63.02 | +0.11 |
| Full MAE (selection) | 52.54 | 52.63 | +0.08 |
| Full Bias (selection) | -7.45 | -7.24 | +0.21 |
| Client 0 (labels not trusted) VN1 (selection) | 81.83 | 82.68 | +0.85 |
| Client 0 (labels not trusted) MAE (selection) | 62.90 | 63.29 | +0.39 |
| Client 0 (labels not trusted) Bias (selection) | 18.93 | 19.37 | +0.44 |
| Other 45 clients VN1 (selection) | 63.61 | 63.70 | +0.08 |
| Other 45 clients MAE (selection) | 51.80 | 51.85 | +0.05 |
| Other 45 clients Bias (selection) | -9.19 | -9.02 | +0.18 |
| Top 10 clients pooled VN1 (selection) | 62.37 | 62.52 | +0.15 |
| Top 10 clients pooled MAE (selection) | 51.84 | 51.93 | +0.09 |
| Top 10 clients pooled Bias (selection) | -6.94 | -6.70 | +0.24 |

### Full VN1 per seed

| Seed | Old val Before | After | delta | Origins improved | Selection Before | After | delta | Origins improved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 57.23 | 57.03 | -0.20 | 2/4 | 62.91 | 63.01 | +0.10 | 12/29 |
| 1 | 56.95 | 56.97 | +0.03 | 2/4 | 62.97 | 63.20 | +0.23 | 13/29 |
| 2 | 57.31 | 56.67 | -0.64 | 3/4 | 62.86 | 62.85 | -0.01 | 20/29 |
| mean |  |  | -0.27 |  |  |  | +0.11 |  |
| std (n-1) |  |  | 0.34 |  |  |  | 0.12 |  |

### Top 10 clients by revenue share (weeks at most 130), mean over seeds [0, 1, 2]

| Client | Share | Old val VN1 B | A | delta | bias B | bias A | Sel VN1 B | A | delta | bias B | bias A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0 | 32.0% | 78.94 | 78.49 | -0.45 | 16.72 | 16.43 | 81.83 | 82.68 | +0.85 | 18.93 | 19.37 |
| Client 18 | 13.3% | 69.32 | 68.67 | -0.65 | -15.04 | -14.09 | 73.98 | 74.02 | +0.04 | -15.56 | -15.60 |
| Client 41 | 8.5% | 35.77 | 35.33 | -0.44 | -1.20 | -1.40 | 41.95 | 42.05 | +0.10 | -4.99 | -4.64 |
| Client 14 | 6.8% | 125.85 | 126.60 | +0.75 | 11.40 | 12.08 | 107.97 | 108.56 | +0.59 | 3.47 | 3.52 |
| Client 38 | 5.7% | 40.63 | 40.11 | -0.52 | -14.56 | -14.28 | 41.97 | 41.73 | -0.25 | -14.95 | -14.75 |
| Client 22 | 5.6% | 65.20 | 64.36 | -0.85 | -2.26 | -1.88 | 54.39 | 54.12 | -0.26 | -4.15 | -3.72 |
| Client 30 | 5.3% | 89.21 | 89.04 | -0.17 | -9.53 | -10.16 | 105.37 | 105.83 | +0.46 | -0.95 | -0.69 |
| Client 42 | 3.7% | 56.13 | 56.87 | +0.74 | -5.92 | -5.81 | 61.16 | 61.46 | +0.30 | -9.43 | -9.29 |
| Client 5 | 3.2% | 69.23 | 70.21 | +0.98 | -11.03 | -11.75 | 79.17 | 79.58 | +0.41 | -11.66 | -11.38 |
| Client 16 | 2.3% | 92.19 | 93.82 | +1.63 | 8.50 | 9.55 | 98.30 | 99.99 | +1.69 | 6.82 | 7.75 |

### By horizon bucket, mean over seeds [0, 1, 2]

Slice VN1 (MAE + |bias| of the slice, averaged over origins) is only comparable between slices.

| Split | Scope | Bucket | bias B | bias A | MAE B | MAE A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Full | h1-3 | -2.75 | -2.38 | 41.82 | 42.01 | 46.10 | 46.87 | +0.77 |
| old validation | Full | h4-6 | -4.95 | -5.04 | 48.11 | 48.06 | 53.06 | 53.10 | +0.05 |
| old validation | Full | h7-9 | -7.77 | -7.59 | 53.92 | 53.71 | 61.69 | 61.31 | -0.39 |
| old validation | Full | h10-13 | -6.03 | -5.81 | 57.72 | 57.57 | 63.84 | 63.48 | -0.36 |
| old validation | Other 45 clients | h1-3 | -5.50 | -5.27 | 40.74 | 40.78 | 46.93 | 47.35 | +0.42 |
| old validation | Other 45 clients | h4-6 | -5.70 | -5.73 | 46.88 | 46.82 | 52.58 | 52.56 | -0.02 |
| old validation | Other 45 clients | h7-9 | -11.30 | -10.95 | 53.14 | 52.96 | 64.44 | 63.90 | -0.54 |
| old validation | Other 45 clients | h10-13 | -8.82 | -8.58 | 57.72 | 57.61 | 66.64 | 66.28 | -0.36 |
| selection | Full | h1-3 | -2.92 | -2.63 | 41.49 | 41.62 | 49.43 | 49.81 | +0.37 |
| selection | Full | h4-6 | -7.00 | -6.86 | 50.37 | 50.44 | 61.31 | 61.61 | +0.30 |
| selection | Full | h7-9 | -7.97 | -7.85 | 55.26 | 55.30 | 66.50 | 66.64 | +0.14 |
| selection | Full | h10-13 | -8.27 | -7.99 | 58.84 | 58.95 | 69.86 | 69.96 | +0.10 |
| selection | Other 45 clients | h1-3 | -4.03 | -3.76 | 40.50 | 40.61 | 48.65 | 48.97 | +0.32 |
| selection | Other 45 clients | h4-6 | -8.07 | -7.94 | 49.41 | 49.46 | 60.58 | 60.81 | +0.23 |
| selection | Other 45 clients | h7-9 | -9.60 | -9.52 | 54.59 | 54.61 | 66.78 | 66.90 | +0.12 |
| selection | Other 45 clients | h10-13 | -10.57 | -10.37 | 58.46 | 58.50 | 71.52 | 71.58 | +0.05 |

### Quarterly by target quarter, Full, selection, mean over seeds [0, 1, 2]

Weekly errors are aggregated within origin and quarter with actual-revenue weights, VN1 is quarterly MAE plus the absolute quarterly bias, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.

| Target quarter | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | 6 | 6 | 59.81 | 60.06 | -16.80 | -16.35 | 94.84 | 95.74 | +0.90 |
| 2022Q1 | 13 | 12 | 51.39 | 51.59 | -7.45 | -7.21 | 64.30 | 64.61 | +0.30 |
| 2022Q2 | 13 | 12 | 46.94 | 46.98 | -2.65 | -2.48 | 50.63 | 50.73 | +0.10 |
| 2022Q3 | 13 | 12 | 51.92 | 51.90 | -4.36 | -4.24 | 58.99 | 58.92 | -0.07 |
| 2022Q4 | 8 | 7 | 56.39 | 56.48 | -7.10 | -6.84 | 63.79 | 63.79 | +0.00 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 56.62 | 56.81 | -24.49 | -24.23 | 81.11 | 81.03 | -0.08 |

### Quarterly by target quarter, Other 45 clients, selection, mean over seeds [0, 1, 2]

Weekly errors are aggregated within origin and quarter with actual-revenue weights, VN1 is quarterly MAE plus the absolute quarterly bias, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.

| Target quarter | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | 6 | 6 | 59.81 | 60.06 | -16.80 | -16.35 | 94.84 | 95.74 | +0.90 |
| 2022Q1 | 13 | 12 | 51.39 | 51.59 | -7.45 | -7.21 | 64.30 | 64.61 | +0.30 |
| 2022Q2 | 13 | 12 | 46.94 | 46.98 | -2.65 | -2.48 | 50.63 | 50.73 | +0.10 |
| 2022Q3 | 13 | 12 | 49.18 | 49.14 | -6.77 | -6.67 | 56.98 | 56.80 | -0.18 |
| 2022Q4 | 8 | 7 | 55.99 | 55.86 | -12.32 | -12.31 | 68.31 | 68.18 | -0.13 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 59.16 | 59.31 | -31.02 | -30.86 | 90.17 | 90.16 | -0.01 |

### Quarterly by target quarter, Full, old validation, mean over seeds [0, 1, 2]

Weekly errors are aggregated within origin and quarter with actual-revenue weights, VN1 is quarterly MAE plus the absolute quarterly bias, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.

| Target quarter | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | 1 (fewer than 3 origins) | 1 | 48.82 | 48.53 | -0.72 | -0.59 | 49.53 | 49.12 | -0.41 |
| 2022Q2 | 2 (fewer than 3 origins) | 2 | 52.08 | 52.08 | -0.91 | -0.70 | 55.23 | 55.32 | +0.09 |
| 2022Q3 | 2 (fewer than 3 origins) | 2 | 53.17 | 53.12 | -7.33 | -7.42 | 60.50 | 60.54 | +0.05 |
| 2022Q4 | 2 (fewer than 3 origins) | 2 | 55.49 | 55.34 | -8.82 | -8.50 | 64.31 | 63.84 | -0.47 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 56.62 | 56.81 | -24.49 | -24.23 | 81.11 | 81.03 | -0.08 |

### Quarterly by target quarter, Other 45 clients, old validation, mean over seeds [0, 1, 2]

Weekly errors are aggregated within origin and quarter with actual-revenue weights, VN1 is quarterly MAE plus the absolute quarterly bias, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.

| Target quarter | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | 1 (fewer than 3 origins) | 1 | 48.82 | 48.53 | -0.72 | -0.59 | 49.53 | 49.12 | -0.41 |
| 2022Q2 | 2 (fewer than 3 origins) | 2 | 52.08 | 52.08 | -0.91 | -0.70 | 55.23 | 55.32 | +0.09 |
| 2022Q3 | 2 (fewer than 3 origins) | 2 | 52.26 | 52.29 | -9.20 | -9.23 | 61.46 | 61.52 | +0.06 |
| 2022Q4 | 2 (fewer than 3 origins) | 2 | 56.53 | 56.34 | -12.21 | -11.87 | 68.74 | 68.21 | -0.53 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 59.16 | 59.31 | -31.02 | -30.86 | 90.17 | 90.16 | -0.01 |

### Decision (pre-registered)

| Quantity | Value |
| --- | ---: |
| dS, 3-seed mean full VN1 After minus Before, selection (pp) | +0.110 |
| dO, same, old validation (pp) | -0.270 |
| Tolerance equivalent: absolute dS at most 0.3, absolute dO at most 0.5 | yes |
| Noise floor s (larger of 0.30 and the seed standard deviation) selection / old validation | 0.30 / 0.34 |
| Verdict | EQUIVALENT |

Gates (used only for the BETTER row):

| Check | Result |
| --- | ---: |
| G2 full VN1 on selection not worse (tolerance 0.005 pp) | fail |
| G3 other 45 clients not worse by more than 0.10 pp (selection) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (old validation) | pass |
| G4 improvement of at least 0.10 pp without the 2021 origins (66 to 76 removed) | fail |
| G4 improvement of at least 0.10 pp without the 2022 origins (78 to 118 removed) | fail |
