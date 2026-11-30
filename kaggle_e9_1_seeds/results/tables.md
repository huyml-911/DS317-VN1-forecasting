### Seed 0, old validation (4 origins)

Before is the control GBM inside the final group blend, After adds the fresh partial-horizon rows (percent).
Origins improved (full VN1): 3 of 4.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 58.12 | 57.23 | -0.89 |
| Full MAE | 51.63 | 51.24 | -0.39 |
| Full Bias | -5.65 | -5.99 | -0.34 |
| Client 0 (labels not trusted) VN1 | 83.99 | 80.40 | -3.59 |
| Client 0 (labels not trusted) MAE | 63.70 | 62.95 | -0.76 |
| Client 0 (labels not trusted) Bias | 20.29 | 17.45 | -2.83 |
| Other 45 clients VN1 | 60.35 | 59.26 | -1.08 |
| Other 45 clients MAE | 50.79 | 50.46 | -0.33 |
| Other 45 clients Bias | -8.71 | -8.80 | -0.09 |
| Full bias h1-6 | -3.79 | -4.02 | -0.23 |
| Other 45 clients bias h1-6 | -5.69 | -5.70 | -0.00 |

### Seed 0, selection (29 origins)

Before is the control GBM inside the final group blend, After adds the fresh partial-horizon rows (percent).
Origins improved (full VN1): 23 of 29.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 64.05 | 62.91 | -1.14 |
| Full MAE | 53.10 | 52.48 | -0.63 |
| Full Bias | -8.17 | -7.54 | +0.64 |
| Client 0 (labels not trusted) VN1 | 80.70 | 81.88 | +1.18 |
| Client 0 (labels not trusted) MAE | 62.17 | 62.99 | +0.82 |
| Client 0 (labels not trusted) Bias | 18.53 | 18.89 | +0.36 |
| Other 45 clients VN1 | 64.94 | 63.62 | -1.32 |
| Other 45 clients MAE | 52.40 | 51.71 | -0.69 |
| Other 45 clients Bias | -9.92 | -9.32 | +0.61 |
| Full bias h1-6 | -6.19 | -5.37 | +0.82 |
| Other 45 clients bias h1-6 | -7.34 | -6.49 | +0.85 |

#### Seed 0, quarterly by target quarter, full scope, selection

| Target quarter | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | 6 | 6 | 63.48 | 59.69 | -18.40 | -16.97 | 102.90 | 94.45 | -8.44 |
| 2022Q1 | 13 | 12 | 51.65 | 51.34 | -7.75 | -7.55 | 64.74 | 64.33 | -0.40 |
| 2022Q2 | 13 | 12 | 47.54 | 46.86 | -3.21 | -2.78 | 52.04 | 50.52 | -1.52 |
| 2022Q3 | 13 | 12 | 52.25 | 51.89 | -4.73 | -4.38 | 59.32 | 58.92 | -0.39 |
| 2022Q4 | 8 | 7 | 56.48 | 56.35 | -7.31 | -7.22 | 63.79 | 63.85 | +0.06 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 57.17 | 56.97 | -24.55 | -24.89 | 81.72 | 81.86 | +0.14 |

#### Seed 0, quarterly by target quarter, full scope, old validation

| Target quarter | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | 1 (fewer than 3 origins) | 1 | 48.92 | 48.54 | 1.61 | -1.11 | 50.53 | 49.65 | -0.88 |
| 2022Q2 | 2 (fewer than 3 origins) | 2 | 52.03 | 51.92 | -1.83 | -1.05 | 56.50 | 54.96 | -1.54 |
| 2022Q3 | 2 (fewer than 3 origins) | 2 | 53.66 | 53.37 | -7.74 | -7.06 | 61.40 | 60.43 | -0.98 |
| 2022Q4 | 2 (fewer than 3 origins) | 2 | 55.76 | 55.54 | -7.97 | -8.78 | 63.73 | 64.32 | +0.59 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 57.17 | 56.97 | -24.55 | -24.89 | 81.72 | 81.86 | +0.14 |

### Seed 1, old validation (4 origins)

Before is the control GBM inside the final group blend, After adds the fresh partial-horizon rows (percent).
Origins improved (full VN1): 3 of 4.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 58.14 | 56.95 | -1.19 |
| Full MAE | 51.67 | 51.39 | -0.29 |
| Full Bias | -5.47 | -5.56 | -0.09 |
| Client 0 (labels not trusted) VN1 | 78.64 | 79.47 | +0.83 |
| Client 0 (labels not trusted) MAE | 61.92 | 62.26 | +0.34 |
| Client 0 (labels not trusted) Bias | 16.72 | 17.20 | +0.49 |
| Other 45 clients VN1 | 60.17 | 58.97 | -1.20 |
| Other 45 clients MAE | 50.97 | 50.67 | -0.30 |
| Other 45 clients Bias | -8.20 | -8.29 | -0.10 |
| Full bias h1-6 | -3.63 | -3.74 | -0.11 |
| Other 45 clients bias h1-6 | -5.41 | -5.45 | -0.04 |

### Seed 1, selection (29 origins)

Before is the control GBM inside the final group blend, After adds the fresh partial-horizon rows (percent).
Origins improved (full VN1): 21 of 29.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 63.57 | 62.97 | -0.61 |
| Full MAE | 53.02 | 52.55 | -0.47 |
| Full Bias | -8.36 | -7.46 | +0.90 |
| Client 0 (labels not trusted) VN1 | 81.84 | 81.90 | +0.06 |
| Client 0 (labels not trusted) MAE | 62.74 | 62.82 | +0.09 |
| Client 0 (labels not trusted) Bias | 19.11 | 19.08 | -0.03 |
| Other 45 clients VN1 | 64.54 | 63.74 | -0.80 |
| Other 45 clients MAE | 52.32 | 51.83 | -0.49 |
| Other 45 clients Bias | -10.10 | -9.18 | +0.93 |
| Full bias h1-6 | -6.46 | -5.43 | +1.02 |
| Other 45 clients bias h1-6 | -7.58 | -6.50 | +1.08 |

#### Seed 1, quarterly by target quarter, full scope, selection

| Target quarter | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | 6 | 6 | 62.74 | 60.02 | -20.41 | -16.84 | 102.68 | 95.44 | -7.25 |
| 2022Q1 | 13 | 12 | 51.45 | 51.48 | -8.44 | -7.18 | 64.35 | 64.45 | +0.10 |
| 2022Q2 | 13 | 12 | 47.56 | 46.92 | -3.14 | -2.68 | 52.10 | 50.61 | -1.50 |
| 2022Q3 | 13 | 12 | 52.18 | 51.82 | -4.67 | -4.43 | 58.92 | 58.81 | -0.11 |
| 2022Q4 | 8 | 7 | 56.49 | 56.25 | -7.10 | -7.12 | 63.60 | 63.37 | -0.23 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 56.72 | 56.48 | -25.35 | -24.63 | 82.07 | 81.11 | -0.97 |

#### Seed 1, quarterly by target quarter, full scope, old validation

| Target quarter | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | 1 (fewer than 3 origins) | 1 | 49.78 | 48.95 | 1.86 | -0.52 | 51.63 | 49.47 | -2.16 |
| 2022Q2 | 2 (fewer than 3 origins) | 2 | 52.55 | 52.10 | -1.02 | -0.84 | 57.26 | 54.99 | -2.27 |
| 2022Q3 | 2 (fewer than 3 origins) | 2 | 53.30 | 52.99 | -8.23 | -7.24 | 61.53 | 60.23 | -1.30 |
| 2022Q4 | 2 (fewer than 3 origins) | 2 | 55.58 | 55.48 | -8.42 | -8.43 | 64.00 | 63.91 | -0.09 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 56.72 | 56.48 | -25.35 | -24.63 | 82.07 | 81.11 | -0.97 |

### Seed 2, old validation (4 origins)

Before is the control GBM inside the final group blend, After adds the fresh partial-horizon rows (percent).
Origins improved (full VN1): 2 of 4.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 57.69 | 57.31 | -0.38 |
| Full MAE | 51.37 | 51.40 | +0.03 |
| Full Bias | -5.70 | -5.91 | -0.20 |
| Client 0 (labels not trusted) VN1 | 80.39 | 76.96 | -3.43 |
| Client 0 (labels not trusted) MAE | 62.28 | 61.44 | -0.84 |
| Client 0 (labels not trusted) Bias | 18.11 | 15.51 | -2.60 |
| Other 45 clients VN1 | 59.78 | 59.30 | -0.49 |
| Other 45 clients MAE | 50.65 | 50.76 | +0.11 |
| Other 45 clients Bias | -8.52 | -8.53 | -0.02 |
| Full bias h1-6 | -3.76 | -4.03 | -0.27 |
| Other 45 clients bias h1-6 | -5.49 | -5.71 | -0.23 |

### Seed 2, selection (29 origins)

Before is the control GBM inside the final group blend, After adds the fresh partial-horizon rows (percent).
Origins improved (full VN1): 21 of 29.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 63.61 | 62.86 | -0.75 |
| Full MAE | 52.95 | 52.61 | -0.35 |
| Full Bias | -8.51 | -7.36 | +1.14 |
| Client 0 (labels not trusted) VN1 | 81.08 | 81.71 | +0.63 |
| Client 0 (labels not trusted) MAE | 62.37 | 62.89 | +0.52 |
| Client 0 (labels not trusted) Bias | 18.71 | 18.82 | +0.11 |
| Other 45 clients VN1 | 64.62 | 63.48 | -1.14 |
| Other 45 clients MAE | 52.28 | 51.86 | -0.41 |
| Other 45 clients Bias | -10.23 | -9.09 | +1.14 |
| Full bias h1-6 | -6.69 | -5.18 | +1.51 |
| Other 45 clients bias h1-6 | -7.78 | -6.29 | +1.49 |

#### Seed 2, quarterly by target quarter, full scope, selection

| Target quarter | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | 6 | 6 | 61.74 | 59.74 | -21.45 | -16.61 | 100.00 | 94.64 | -5.36 |
| 2022Q1 | 13 | 12 | 51.43 | 51.36 | -8.24 | -7.60 | 64.39 | 64.13 | -0.27 |
| 2022Q2 | 13 | 12 | 47.39 | 47.03 | -3.56 | -2.48 | 52.15 | 50.77 | -1.37 |
| 2022Q3 | 13 | 12 | 52.19 | 52.04 | -4.85 | -4.28 | 58.90 | 59.24 | +0.33 |
| 2022Q4 | 8 | 7 | 56.28 | 56.55 | -7.26 | -6.95 | 63.53 | 64.14 | +0.61 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 56.63 | 56.42 | -24.38 | -23.94 | 81.01 | 80.36 | -0.65 |

#### Seed 2, quarterly by target quarter, full scope, old validation

| Target quarter | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | 1 (fewer than 3 origins) | 1 | 48.89 | 48.96 | 1.18 | -0.52 | 50.07 | 49.48 | -0.59 |
| 2022Q2 | 2 (fewer than 3 origins) | 2 | 51.87 | 52.22 | -2.00 | -0.83 | 55.70 | 55.75 | +0.05 |
| 2022Q3 | 2 (fewer than 3 origins) | 2 | 53.37 | 53.16 | -7.71 | -7.67 | 61.08 | 60.83 | -0.25 |
| 2022Q4 | 2 (fewer than 3 origins) | 2 | 55.13 | 55.45 | -8.52 | -9.26 | 63.65 | 64.71 | +1.06 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 56.63 | 56.42 | -24.38 | -23.94 | 81.01 | 80.36 | -0.65 |

## Three-seed summary

### Selection (29 origins)

| Seed | Full VN1 Before (sel) | Full VN1 After (sel) | Gain full (sel) | Gain other 45 (sel) | Origins improved | Bias h1-6 full B | A | Bias h1-6 other 45 B | A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 64.05 | 62.91 | -1.14 | -1.32 | 23/29 | -6.19 | -5.37 | -7.34 | -6.49 |
| 1 | 63.57 | 62.97 | -0.61 | -0.80 | 21/29 | -6.46 | -5.43 | -7.58 | -6.50 |
| 2 | 63.61 | 62.86 | -0.75 | -1.14 | 21/29 | -6.69 | -5.18 | -7.78 | -6.29 |

### Old validation (4 origins)

| Seed | Full VN1 Before (old val) | Full VN1 After (old val) | Gain full (old val) | Gain other 45 (old val) | Origins improved | Bias h1-6 full B | A | Bias h1-6 other 45 B | A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 58.12 | 57.23 | -0.89 | -1.08 | 3/4 | -3.79 | -4.02 | -5.69 | -5.70 |
| 1 | 58.14 | 56.95 | -1.19 | -1.20 | 3/4 | -3.63 | -3.74 | -5.41 | -5.45 |
| 2 | 57.69 | 57.31 | -0.38 | -0.49 | 2/4 | -3.76 | -4.03 | -5.49 | -5.71 |

### Spread of the gain across seeds

| Quantity (pp, After minus Before) | Mean | Min | Max | Range | Std (n-1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full VN1 gain, selection | -0.83 | -1.14 | -0.61 | 0.54 | 0.28 |
| Full VN1 gain, old validation | -0.82 | -1.19 | -0.38 | 0.81 | 0.41 |
| Other 45 gain, selection | -1.08 | -1.32 | -0.80 | 0.52 | 0.26 |
| Other 45 gain, old validation | -0.92 | -1.20 | -0.49 | 0.72 | 0.38 |

### Pre-registered decision rule

| Check | Result |
| --- | ---: |
| Selection full-VN1 gain at most -0.10 for every seed [(0, '-1.14'), (1, '-0.61'), (2, '-0.75')] | pass |
| Selection mean gain over seeds at most -0.50 (mean -0.83) | pass |
| Old validation mean gain negative (mean -0.82) | pass |

Verdict: **seed-stable**.

