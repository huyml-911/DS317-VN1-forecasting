### Control reproduction

| Split | Published | Recomputed control (same kernel) |
| --- | ---: | ---: |
| Full VN1, old validation | 58.12 | 58.1201 |
| Full VN1, selection | 64.05 | 64.0467 |

### Before and After, old validation (4 origins)

Before is the control GBM inside the final group blend, After uses recency-decayed sample weights exp(-(o - t) / 52) (percent).

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 58.12 | 57.95 | -0.17 |
| Full MAE | 51.63 | 51.34 | -0.29 |
| Full Bias | -5.65 | -5.78 | -0.13 |
| Client 0 (labels not trusted) VN1 | 83.99 | 75.41 | -8.58 |
| Client 0 (labels not trusted) MAE | 63.70 | 60.71 | -2.99 |
| Client 0 (labels not trusted) Bias | 20.29 | 14.70 | -5.59 |
| Other 45 clients VN1 | 60.35 | 59.93 | -0.42 |
| Other 45 clients MAE | 50.79 | 50.75 | -0.04 |
| Other 45 clients Bias | -8.71 | -8.34 | +0.37 |
| Top 10 pooled VN1 | 56.56 | 56.17 | -0.38 |
| Top 10 pooled MAE | 50.70 | 50.30 | -0.40 |
| Top 10 pooled Bias | -4.57 | -4.89 | -0.31 |
| Client 18 VN1 | 71.19 | 70.47 | -0.72 |
| Client 18 MAE | 52.77 | 52.90 | +0.13 |
| Client 18 Bias | -16.24 | -16.39 | -0.15 |
| Client 22 VN1 | 63.64 | 63.82 | +0.18 |
| Client 22 MAE | 39.08 | 39.10 | +0.02 |
| Client 22 Bias | -1.04 | -0.52 | +0.52 |
| Client 30 VN1 | 91.86 | 93.19 | +1.34 |
| Client 30 MAE | 70.81 | 71.45 | +0.64 |
| Client 30 Bias | -9.67 | -7.70 | +1.97 |
| Client 14 VN1 | 125.23 | 125.41 | +0.18 |
| Client 14 MAE | 93.33 | 93.21 | -0.12 |
| Client 14 Bias | 10.39 | 10.18 | -0.21 |
| WH177 VN1 | 66.56 | 65.77 | -0.79 |
| WH177 MAE | 48.85 | 48.93 | +0.08 |
| WH177 Bias | -16.83 | -16.84 | -0.01 |

### Before and After, selection (29 origins)

Before is the control GBM inside the final group blend, After uses recency-decayed sample weights exp(-(o - t) / 52) (percent).

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 64.05 | 63.73 | -0.31 |
| Full MAE | 53.10 | 53.14 | +0.04 |
| Full Bias | -8.17 | -7.99 | +0.18 |
| Client 0 (labels not trusted) VN1 | 80.70 | 81.61 | +0.91 |
| Client 0 (labels not trusted) MAE | 62.17 | 62.66 | +0.49 |
| Client 0 (labels not trusted) Bias | 18.53 | 18.95 | +0.42 |
| Other 45 clients VN1 | 64.94 | 64.75 | -0.19 |
| Other 45 clients MAE | 52.40 | 52.44 | +0.04 |
| Other 45 clients Bias | -9.92 | -9.74 | +0.18 |
| Top 10 pooled VN1 | 63.89 | 63.44 | -0.45 |
| Top 10 pooled MAE | 52.35 | 52.25 | -0.09 |
| Top 10 pooled Bias | -7.77 | -7.75 | +0.02 |
| Client 18 VN1 | 75.89 | 75.48 | -0.41 |
| Client 18 MAE | 54.51 | 54.41 | -0.09 |
| Client 18 Bias | -17.46 | -17.53 | -0.07 |
| Client 22 VN1 | 56.71 | 56.30 | -0.42 |
| Client 22 MAE | 36.76 | 36.74 | -0.02 |
| Client 22 Bias | -3.82 | -3.60 | +0.23 |
| Client 30 VN1 | 106.11 | 106.46 | +0.35 |
| Client 30 MAE | 75.87 | 76.01 | +0.14 |
| Client 30 Bias | -3.07 | -2.65 | +0.42 |
| Client 14 VN1 | 109.58 | 109.82 | +0.23 |
| Client 14 MAE | 85.70 | 85.62 | -0.09 |
| Client 14 Bias | 3.96 | 3.70 | -0.26 |
| WH177 VN1 | 72.40 | 72.09 | -0.31 |
| WH177 MAE | 51.05 | 50.95 | -0.10 |
| WH177 Bias | -18.04 | -18.14 | -0.10 |

### Top 10 contributors by revenue share (weeks up to 130)

| Client | Share | Old val VN1 B | A | delta | bias B | bias A | Sel VN1 B | A | delta | bias B | bias A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0 | 32.0% | 83.99 | 75.41 | -8.58 | 20.29 | 14.70 | 80.70 | 81.61 | +0.91 | 18.53 | 18.95 |
| Client 18 | 13.3% | 71.19 | 70.47 | -0.72 | -16.24 | -16.39 | 75.89 | 75.48 | -0.41 | -17.46 | -17.53 |
| Client 41 | 8.5% | 35.54 | 34.79 | -0.75 | -1.76 | -1.93 | 41.76 | 42.17 | +0.41 | -5.62 | -5.67 |
| Client 14 | 6.8% | 125.23 | 125.41 | +0.18 | 10.39 | 10.18 | 109.58 | 109.82 | +0.23 | 3.96 | 3.70 |
| Client 38 | 5.7% | 42.57 | 40.12 | -2.45 | -15.92 | -14.35 | 43.95 | 42.50 | -1.45 | -16.34 | -15.53 |
| Client 22 | 5.6% | 63.64 | 63.82 | +0.18 | -1.04 | -0.52 | 56.71 | 56.30 | -0.42 | -3.82 | -3.60 |
| Client 30 | 5.3% | 91.86 | 93.19 | +1.34 | -9.67 | -7.70 | 106.11 | 106.46 | +0.35 | -3.07 | -2.65 |
| Client 42 | 3.7% | 55.75 | 57.73 | +1.98 | -6.75 | -6.25 | 64.03 | 63.63 | -0.39 | -7.75 | -8.52 |
| Client 5 | 3.2% | 67.65 | 70.36 | +2.71 | -8.63 | -9.31 | 80.09 | 80.59 | +0.50 | -12.58 | -12.92 |
| Client 16 | 2.3% | 98.56 | 95.95 | -2.61 | 12.60 | 11.04 | 102.03 | 101.93 | -0.10 | 8.44 | 7.87 |

### By horizon bucket

Slice VN1 (MAE + |bias| of the slice, averaged over origins) is only comparable between slices.

| Split | Scope | Bucket | bias B | bias A | MAE B | MAE A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Full | h1-3 | -3.12 | -3.02 | 42.33 | 41.90 | 48.29 | 46.75 | -1.54 |
| old validation | Full | h4-6 | -4.28 | -4.44 | 48.41 | 48.24 | 53.32 | 53.36 | +0.04 |
| old validation | Full | h7-9 | -7.33 | -7.55 | 54.25 | 53.90 | 62.61 | 62.60 | -0.01 |
| old validation | Full | h10-13 | -6.03 | -6.17 | 57.83 | 57.62 | 64.19 | 64.04 | -0.14 |
| old validation | Other 45 clients | h1-3 | -6.13 | -5.68 | 41.03 | 40.90 | 48.68 | 48.00 | -0.69 |
| old validation | Other 45 clients | h4-6 | -5.20 | -4.94 | 47.09 | 47.16 | 52.92 | 52.78 | -0.14 |
| old validation | Other 45 clients | h7-9 | -11.20 | -10.95 | 53.36 | 53.21 | 65.59 | 65.31 | -0.28 |
| old validation | Other 45 clients | h10-13 | -9.26 | -8.76 | 57.70 | 57.79 | 67.30 | 66.81 | -0.49 |
| old validation | Client 18 | h1-3 | -19.74 | -20.07 | 49.68 | 49.92 | 73.42 | 73.63 | +0.21 |
| old validation | Client 18 | h4-6 | -5.38 | -7.43 | 45.83 | 45.77 | 53.29 | 53.88 | +0.59 |
| old validation | Client 18 | h7-9 | -17.60 | -17.97 | 51.90 | 51.60 | 69.50 | 69.57 | +0.07 |
| old validation | Client 18 | h10-13 | -11.38 | -10.88 | 58.56 | 59.12 | 72.66 | 71.54 | -1.13 |
| old validation | Client 14 | h1-3 | 15.35 | 16.08 | 85.45 | 85.94 | 111.23 | 113.38 | +2.15 |
| old validation | Client 14 | h4-6 | 13.91 | 13.26 | 95.79 | 95.45 | 131.51 | 131.47 | -0.04 |
| old validation | Client 14 | h7-9 | 2.62 | 1.60 | 91.09 | 90.50 | 121.92 | 120.90 | -1.02 |
| old validation | Client 14 | h10-13 | 15.06 | 15.26 | 101.53 | 101.60 | 139.24 | 139.30 | +0.05 |
| selection | Full | h1-3 | -3.80 | -3.81 | 42.78 | 42.58 | 52.00 | 51.53 | -0.47 |
| selection | Full | h4-6 | -7.85 | -7.65 | 50.84 | 50.89 | 62.16 | 62.04 | -0.12 |
| selection | Full | h7-9 | -8.41 | -8.19 | 55.63 | 55.70 | 67.49 | 67.37 | -0.12 |
| selection | Full | h10-13 | -8.84 | -8.60 | 58.94 | 59.09 | 70.36 | 70.21 | -0.16 |
| selection | Other 45 clients | h1-3 | -5.00 | -4.94 | 41.77 | 41.64 | 51.25 | 50.97 | -0.27 |
| selection | Other 45 clients | h4-6 | -8.93 | -8.72 | 49.92 | 49.99 | 61.51 | 61.36 | -0.14 |
| selection | Other 45 clients | h7-9 | -10.12 | -9.90 | 55.00 | 55.03 | 67.92 | 67.62 | -0.30 |
| selection | Other 45 clients | h10-13 | -11.07 | -10.83 | 58.65 | 58.78 | 72.14 | 71.91 | -0.23 |
| selection | Client 18 | h1-3 | -11.04 | -11.89 | 44.97 | 44.28 | 63.70 | 62.26 | -1.44 |
| selection | Client 18 | h4-6 | -14.08 | -14.54 | 51.69 | 51.56 | 71.46 | 71.07 | -0.39 |
| selection | Client 18 | h7-9 | -13.58 | -13.55 | 55.75 | 55.46 | 76.74 | 76.02 | -0.72 |
| selection | Client 18 | h10-13 | -16.00 | -15.68 | 59.29 | 59.57 | 79.76 | 79.54 | -0.22 |
| selection | Client 14 | h1-3 | 2.51 | 2.89 | 76.15 | 76.49 | 97.78 | 99.04 | +1.26 |
| selection | Client 14 | h4-6 | 4.07 | 3.43 | 83.49 | 83.40 | 108.49 | 109.03 | +0.54 |
| selection | Client 14 | h7-9 | 8.02 | 7.40 | 90.24 | 90.02 | 121.05 | 120.67 | -0.37 |
| selection | Client 14 | h10-13 | 13.42 | 13.14 | 98.30 | 97.99 | 134.71 | 133.98 | -0.73 |

### Quarterly (selection)

Weekly errors are aggregated within origin and quarter with actual-revenue weights, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.

| Target quarter | Scope | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | Full | 6 | 6 | 63.48 | 63.27 | -18.40 | -18.46 | 102.90 | 101.95 | -0.95 |
| 2021Q4 | Client 18 | 6 | 6 | 64.57 | 63.95 | -32.69 | -32.77 | 112.89 | 110.45 | -2.44 |
| 2021Q4 | Client 14 | 6 | 6 | 77.36 | 78.52 | 8.16 | 9.74 | 99.27 | 101.67 | +2.41 |
| 2022Q1 | Full | 13 | 12 | 51.65 | 51.63 | -7.75 | -8.01 | 64.74 | 64.79 | +0.06 |
| 2022Q1 | Client 18 | 13 | 12 | 56.59 | 56.39 | -8.58 | -9.09 | 75.11 | 74.22 | -0.89 |
| 2022Q1 | Client 14 | 13 | 12 | 65.32 | 65.23 | -18.16 | -19.18 | 83.49 | 84.41 | +0.92 |
| 2022Q2 | Full | 13 | 12 | 47.54 | 47.49 | -3.21 | -3.14 | 52.04 | 51.60 | -0.44 |
| 2022Q2 | Client 18 | 13 | 12 | 49.28 | 48.15 | 2.19 | 1.06 | 57.86 | 55.22 | -2.64 |
| 2022Q2 | Client 14 | 13 | 12 | 67.64 | 67.52 | -17.61 | -17.62 | 89.20 | 89.48 | +0.28 |
| 2022Q3 | Full | 13 | 12 | 52.25 | 52.31 | -4.73 | -4.05 | 59.32 | 58.38 | -0.94 |
| 2022Q3 | Client 18 | 13 | 12 | 48.74 | 48.55 | -19.37 | -19.43 | 70.09 | 68.94 | -1.15 |
| 2022Q3 | Client 14 | 13 | 12 | 97.93 | 98.05 | 17.95 | 18.32 | 119.88 | 120.00 | +0.12 |
| 2022Q4 | Full | 8 | 7 | 56.48 | 56.40 | -7.31 | -7.52 | 63.79 | 63.93 | +0.14 |
| 2022Q4 | Client 18 | 8 | 7 | 59.25 | 59.08 | -24.78 | -25.06 | 84.32 | 84.14 | -0.18 |
| 2022Q4 | Client 14 | 8 | 7 | 128.68 | 127.51 | 52.18 | 50.60 | 180.86 | 178.11 | -2.75 |
| 2023Q1 | Full | 1 (fewer than 3 origins) | 1 | 57.17 | 56.92 | -24.55 | -27.15 | 81.72 | 84.07 | +2.35 |
| 2023Q1 | Client 18 | 1 (fewer than 3 origins) | 1 | 66.29 | 66.44 | -47.40 | -49.98 | 113.69 | 116.43 | +2.74 |
| 2023Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 101.67 | 102.95 | 14.27 | 14.10 | 115.94 | 117.05 | +1.11 |

### Quarterly (old validation)

| Target quarter | Scope | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | Full | 1 (fewer than 3 origins) | 1 | 48.92 | 49.14 | 1.61 | 1.63 | 50.53 | 50.77 | +0.24 |
| 2022Q1 | Client 18 | 1 (fewer than 3 origins) | 1 | 52.91 | 53.15 | 3.70 | 1.75 | 56.61 | 54.90 | -1.71 |
| 2022Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 64.83 | 64.82 | -24.23 | -27.38 | 89.07 | 92.20 | +3.13 |
| 2022Q2 | Full | 2 (fewer than 3 origins) | 2 | 52.03 | 52.24 | -1.83 | -1.45 | 56.50 | 55.88 | -0.62 |
| 2022Q2 | Client 18 | 2 (fewer than 3 origins) | 2 | 50.05 | 50.16 | 3.27 | 3.12 | 60.16 | 57.81 | -2.35 |
| 2022Q2 | Client 14 | 2 (fewer than 3 origins) | 2 | 70.02 | 69.42 | -20.50 | -21.45 | 90.52 | 90.87 | +0.35 |
| 2022Q3 | Full | 2 (fewer than 3 origins) | 2 | 53.66 | 53.32 | -7.74 | -7.19 | 61.40 | 60.51 | -0.90 |
| 2022Q3 | Client 18 | 2 (fewer than 3 origins) | 2 | 50.63 | 51.02 | -20.70 | -20.69 | 71.33 | 71.70 | +0.38 |
| 2022Q3 | Client 14 | 2 (fewer than 3 origins) | 2 | 87.67 | 88.21 | 3.90 | 5.48 | 117.06 | 117.29 | +0.23 |
| 2022Q4 | Full | 2 (fewer than 3 origins) | 2 | 55.76 | 55.01 | -7.97 | -9.54 | 63.73 | 64.55 | +0.83 |
| 2022Q4 | Client 18 | 2 (fewer than 3 origins) | 2 | 61.42 | 60.73 | -18.68 | -19.68 | 81.25 | 80.41 | -0.84 |
| 2022Q4 | Client 14 | 2 (fewer than 3 origins) | 2 | 123.74 | 123.17 | 45.32 | 45.16 | 169.05 | 168.32 | -0.73 |
| 2023Q1 | Full | 1 (fewer than 3 origins) | 1 | 57.17 | 56.92 | -24.55 | -27.15 | 81.72 | 84.07 | +2.35 |
| 2023Q1 | Client 18 | 1 (fewer than 3 origins) | 1 | 66.29 | 66.44 | -47.40 | -49.98 | 113.69 | 116.43 | +2.74 |
| 2023Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 101.67 | 102.95 | 14.27 | 14.10 | 115.94 | 117.05 | +1.11 |

### Origin-level paired outcomes (full VN1)

| Split | Origins improved | Origins scored | Mean delta VN1 |
| --- | ---: | ---: | ---: |
| old validation (4 origins) | 2 | 4 | -0.17 |
| selection (29 origins) | 19 | 29 | -0.31 |

### Pre-registered gate

| Check | Result |
| --- | ---: |
| G1 full VN1 improves by at least 0.10 pp on selection | pass |
| G1 full VN1 improves by at least 0.10 pp on old validation | pass |
| G2 full VN1 on selection not worse (tolerance 0.005 pp) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (selection) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (old validation) | pass |
| G4 improvement of at least 0.10 pp without the 2021 origins (66 to 76 removed) | pass |
| G4 improvement of at least 0.10 pp without the 2022 origins (78 to 118 removed) | fail |
| G5 not applicable (not a calendar factor) | pass |
| Mechanism (not gated): |bias| h1-6 falls on selection (-6.19 to -6.08) | pass |
| Mechanism (not gated): |bias| all horizons falls on selection (-8.17 to -7.99) | pass |

Deltas (After minus Before, pp): full VN1 -0.31 (selection), -0.17 (old validation); other 45 clients -0.19 / -0.42; without 2021 origins -0.40; without 2022 origins -0.00.

All gated checks pass: no. Mechanism check passes: yes.
