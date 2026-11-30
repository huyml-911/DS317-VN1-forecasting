### Control reproduction

| Split | Published | Recomputed control (same kernel) |
| --- | ---: | ---: |
| Full VN1, old validation | 58.12 | 58.1201 |
| Full VN1, selection | 64.05 | 64.0467 |

### Before and After, old validation (4 origins)

Before is the control GBM inside the final group blend, After adds the fresh partial-horizon rows (percent).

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
| Top 10 pooled VN1 | 56.56 | 55.22 | -1.33 |
| Top 10 pooled MAE | 50.70 | 50.40 | -0.30 |
| Top 10 pooled Bias | -4.57 | -4.82 | -0.25 |
| Client 18 VN1 | 71.19 | 69.18 | -2.01 |
| Client 18 MAE | 52.77 | 52.91 | +0.13 |
| Client 18 Bias | -16.24 | -16.27 | -0.04 |
| Client 22 VN1 | 63.64 | 64.64 | +1.00 |
| Client 22 MAE | 39.08 | 39.19 | +0.11 |
| Client 22 Bias | -1.04 | -1.76 | -0.72 |
| Client 30 VN1 | 91.86 | 89.45 | -2.41 |
| Client 30 MAE | 70.81 | 71.02 | +0.21 |
| Client 30 Bias | -9.67 | -8.50 | +1.17 |
| Client 14 VN1 | 125.23 | 126.02 | +0.78 |
| Client 14 MAE | 93.33 | 93.59 | +0.26 |
| Client 14 Bias | 10.39 | 11.56 | +1.17 |
| WH177 VN1 | 66.56 | 65.67 | -0.89 |
| WH177 MAE | 48.85 | 49.01 | +0.16 |
| WH177 Bias | -16.83 | -16.66 | +0.17 |

### Before and After, selection (29 origins)

Before is the control GBM inside the final group blend, After adds the fresh partial-horizon rows (percent).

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
| Top 10 pooled VN1 | 63.89 | 62.41 | -1.48 |
| Top 10 pooled MAE | 52.35 | 51.78 | -0.57 |
| Top 10 pooled Bias | -7.77 | -7.02 | +0.75 |
| Client 18 VN1 | 75.89 | 74.32 | -1.57 |
| Client 18 MAE | 54.51 | 54.12 | -0.39 |
| Client 18 Bias | -17.46 | -15.81 | +1.65 |
| Client 22 VN1 | 56.71 | 54.24 | -2.48 |
| Client 22 MAE | 36.76 | 35.86 | -0.90 |
| Client 22 Bias | -3.82 | -4.31 | -0.49 |
| Client 30 VN1 | 106.11 | 105.67 | -0.43 |
| Client 30 MAE | 75.87 | 75.63 | -0.24 |
| Client 30 Bias | -3.07 | -0.68 | +2.38 |
| Client 14 VN1 | 109.58 | 107.43 | -2.15 |
| Client 14 MAE | 85.70 | 84.92 | -0.78 |
| Client 14 Bias | 3.96 | 3.20 | -0.77 |
| WH177 VN1 | 72.40 | 71.00 | -1.40 |
| WH177 MAE | 51.05 | 50.68 | -0.38 |
| WH177 Bias | -18.04 | -15.96 | +2.08 |

### Top 10 contributors by revenue share (weeks up to 130)

| Client | Share | Old val VN1 B | A | delta | bias B | bias A | Sel VN1 B | A | delta | bias B | bias A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0 | 32.0% | 83.99 | 80.40 | -3.59 | 20.29 | 17.45 | 80.70 | 81.88 | +1.18 | 18.53 | 18.89 |
| Client 18 | 13.3% | 71.19 | 69.18 | -2.01 | -16.24 | -16.27 | 75.89 | 74.32 | -1.57 | -17.46 | -15.81 |
| Client 41 | 8.5% | 35.54 | 34.16 | -1.39 | -1.76 | -2.61 | 41.76 | 41.51 | -0.25 | -5.62 | -5.40 |
| Client 14 | 6.8% | 125.23 | 126.02 | +0.78 | 10.39 | 11.56 | 109.58 | 107.43 | -2.15 | 3.96 | 3.20 |
| Client 38 | 5.7% | 42.57 | 39.88 | -2.69 | -15.92 | -13.99 | 43.95 | 41.88 | -2.06 | -16.34 | -14.90 |
| Client 22 | 5.6% | 63.64 | 64.64 | +1.00 | -1.04 | -1.76 | 56.71 | 54.24 | -2.48 | -3.82 | -4.31 |
| Client 30 | 5.3% | 91.86 | 89.45 | -2.41 | -9.67 | -8.50 | 106.11 | 105.67 | -0.43 | -3.07 | -0.68 |
| Client 42 | 3.7% | 55.75 | 56.33 | +0.58 | -6.75 | -6.48 | 64.03 | 60.80 | -3.22 | -7.75 | -9.46 |
| Client 5 | 3.2% | 67.65 | 69.75 | +2.09 | -8.63 | -11.10 | 80.09 | 79.14 | -0.95 | -12.58 | -11.29 |
| Client 16 | 2.3% | 98.56 | 93.38 | -5.18 | 12.60 | 8.61 | 102.03 | 98.08 | -3.95 | 8.44 | 6.31 |

### By horizon bucket

Slice VN1 (MAE + |bias| of the slice, averaged over origins) is only comparable between slices.

| Split | Scope | Bucket | bias B | bias A | MAE B | MAE A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Full | h1-3 | -3.12 | -2.84 | 42.33 | 41.63 | 48.29 | 45.89 | -2.40 |
| old validation | Full | h4-6 | -4.28 | -5.03 | 48.41 | 47.98 | 53.32 | 53.01 | -0.31 |
| old validation | Full | h7-9 | -7.33 | -7.99 | 54.25 | 53.87 | 62.61 | 61.86 | -0.75 |
| old validation | Full | h10-13 | -6.03 | -6.26 | 57.83 | 57.65 | 64.19 | 63.91 | -0.28 |
| old validation | Other 45 clients | h1-3 | -6.13 | -5.58 | 41.03 | 40.56 | 48.68 | 46.72 | -1.97 |
| old validation | Other 45 clients | h4-6 | -5.20 | -5.77 | 47.09 | 46.76 | 52.92 | 52.53 | -0.39 |
| old validation | Other 45 clients | h7-9 | -11.20 | -11.68 | 53.36 | 52.98 | 65.59 | 64.65 | -0.94 |
| old validation | Other 45 clients | h10-13 | -9.26 | -9.14 | 57.70 | 57.55 | 67.30 | 66.69 | -0.61 |
| old validation | Client 18 | h1-3 | -19.74 | -18.52 | 49.68 | 49.81 | 73.42 | 70.98 | -2.43 |
| old validation | Client 18 | h4-6 | -5.38 | -6.23 | 45.83 | 45.94 | 53.29 | 52.17 | -1.11 |
| old validation | Client 18 | h7-9 | -17.60 | -17.90 | 51.90 | 52.37 | 69.50 | 70.26 | +0.77 |
| old validation | Client 18 | h10-13 | -11.38 | -11.57 | 58.56 | 58.26 | 72.66 | 70.87 | -1.79 |
| old validation | Client 14 | h1-3 | 15.35 | 18.95 | 85.45 | 86.40 | 111.23 | 113.48 | +2.25 |
| old validation | Client 14 | h4-6 | 13.91 | 14.07 | 95.79 | 95.97 | 131.51 | 132.57 | +1.06 |
| old validation | Client 14 | h7-9 | 2.62 | 0.92 | 91.09 | 89.99 | 121.92 | 119.54 | -2.38 |
| old validation | Client 14 | h10-13 | 15.06 | 17.78 | 101.53 | 102.65 | 139.24 | 142.05 | +2.81 |
| selection | Full | h1-3 | -3.80 | -3.02 | 42.78 | 41.41 | 52.00 | 49.28 | -2.72 |
| selection | Full | h4-6 | -7.85 | -6.99 | 50.84 | 50.27 | 62.16 | 61.20 | -0.96 |
| selection | Full | h7-9 | -8.41 | -8.07 | 55.63 | 55.21 | 67.49 | 66.45 | -1.04 |
| selection | Full | h10-13 | -8.84 | -8.40 | 58.94 | 58.80 | 70.36 | 69.93 | -0.43 |
| selection | Other 45 clients | h1-3 | -5.00 | -4.14 | 41.77 | 40.42 | 51.25 | 48.54 | -2.71 |
| selection | Other 45 clients | h4-6 | -8.93 | -8.08 | 49.92 | 49.30 | 61.51 | 60.47 | -1.03 |
| selection | Other 45 clients | h7-9 | -10.12 | -9.77 | 55.00 | 54.50 | 67.92 | 66.88 | -1.04 |
| selection | Other 45 clients | h10-13 | -11.07 | -10.74 | 58.65 | 58.38 | 72.14 | 71.60 | -0.54 |
| selection | Client 18 | h1-3 | -11.04 | -8.82 | 44.97 | 44.01 | 63.70 | 60.59 | -3.11 |
| selection | Client 18 | h4-6 | -14.08 | -12.09 | 51.69 | 51.18 | 71.46 | 69.19 | -2.27 |
| selection | Client 18 | h7-9 | -13.58 | -12.14 | 55.75 | 55.58 | 76.74 | 76.11 | -0.63 |
| selection | Client 18 | h10-13 | -16.00 | -15.06 | 59.29 | 59.34 | 79.76 | 79.73 | -0.04 |
| selection | Client 14 | h1-3 | 2.51 | 1.92 | 76.15 | 75.28 | 97.78 | 96.93 | -0.85 |
| selection | Client 14 | h4-6 | 4.07 | 2.82 | 83.49 | 82.39 | 108.49 | 106.11 | -2.38 |
| selection | Client 14 | h7-9 | 8.02 | 6.87 | 90.24 | 89.34 | 121.05 | 117.99 | -3.05 |
| selection | Client 14 | h10-13 | 13.42 | 12.84 | 98.30 | 97.72 | 134.71 | 132.84 | -1.87 |

### Quarterly (selection)

Weekly errors are aggregated within origin and quarter with actual-revenue weights, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.

| Target quarter | Scope | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | Full | 6 | 6 | 63.48 | 59.69 | -18.40 | -16.97 | 102.90 | 94.45 | -8.44 |
| 2021Q4 | Client 18 | 6 | 6 | 64.57 | 62.49 | -32.69 | -27.74 | 112.89 | 105.81 | -7.07 |
| 2021Q4 | Client 14 | 6 | 6 | 77.36 | 74.62 | 8.16 | 1.97 | 99.27 | 96.36 | -2.91 |
| 2022Q1 | Full | 13 | 12 | 51.65 | 51.34 | -7.75 | -7.55 | 64.74 | 64.33 | -0.40 |
| 2022Q1 | Client 18 | 13 | 12 | 56.59 | 56.07 | -8.58 | -8.37 | 75.11 | 73.79 | -1.32 |
| 2022Q1 | Client 14 | 13 | 12 | 65.32 | 65.34 | -18.16 | -17.51 | 83.49 | 82.85 | -0.64 |
| 2022Q2 | Full | 13 | 12 | 47.54 | 46.86 | -3.21 | -2.78 | 52.04 | 50.52 | -1.52 |
| 2022Q2 | Client 18 | 13 | 12 | 49.28 | 48.65 | 2.19 | 3.00 | 57.86 | 56.79 | -1.07 |
| 2022Q2 | Client 14 | 13 | 12 | 67.64 | 67.39 | -17.61 | -14.89 | 89.20 | 87.86 | -1.34 |
| 2022Q3 | Full | 13 | 12 | 52.25 | 51.89 | -4.73 | -4.38 | 59.32 | 58.92 | -0.39 |
| 2022Q3 | Client 18 | 13 | 12 | 48.74 | 48.24 | -19.37 | -17.94 | 70.09 | 67.90 | -2.19 |
| 2022Q3 | Client 14 | 13 | 12 | 97.93 | 98.33 | 17.95 | 17.77 | 119.88 | 121.95 | +2.07 |
| 2022Q4 | Full | 8 | 7 | 56.48 | 56.35 | -7.31 | -7.22 | 63.79 | 63.85 | +0.06 |
| 2022Q4 | Client 18 | 8 | 7 | 59.25 | 59.24 | -24.78 | -23.85 | 84.32 | 83.32 | -1.00 |
| 2022Q4 | Client 14 | 8 | 7 | 128.68 | 125.55 | 52.18 | 45.96 | 180.86 | 171.51 | -9.35 |
| 2023Q1 | Full | 1 (fewer than 3 origins) | 1 | 57.17 | 56.97 | -24.55 | -24.89 | 81.72 | 81.86 | +0.14 |
| 2023Q1 | Client 18 | 1 (fewer than 3 origins) | 1 | 66.29 | 64.37 | -47.40 | -47.00 | 113.69 | 111.37 | -2.31 |
| 2023Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 101.67 | 101.85 | 14.27 | 16.11 | 115.94 | 117.96 | +2.02 |

### Quarterly (old validation)

| Target quarter | Scope | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | Full | 1 (fewer than 3 origins) | 1 | 48.92 | 48.54 | 1.61 | -1.11 | 50.53 | 49.65 | -0.88 |
| 2022Q1 | Client 18 | 1 (fewer than 3 origins) | 1 | 52.91 | 53.93 | 3.70 | -1.20 | 56.61 | 55.13 | -1.48 |
| 2022Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 64.83 | 65.37 | -24.23 | -28.59 | 89.07 | 93.97 | +4.90 |
| 2022Q2 | Full | 2 (fewer than 3 origins) | 2 | 52.03 | 51.92 | -1.83 | -1.05 | 56.50 | 54.96 | -1.54 |
| 2022Q2 | Client 18 | 2 (fewer than 3 origins) | 2 | 50.05 | 50.52 | 3.27 | 3.93 | 60.16 | 56.96 | -3.20 |
| 2022Q2 | Client 14 | 2 (fewer than 3 origins) | 2 | 70.02 | 68.72 | -20.50 | -18.24 | 90.52 | 86.96 | -3.56 |
| 2022Q3 | Full | 2 (fewer than 3 origins) | 2 | 53.66 | 53.37 | -7.74 | -7.06 | 61.40 | 60.43 | -0.98 |
| 2022Q3 | Client 18 | 2 (fewer than 3 origins) | 2 | 50.63 | 50.82 | -20.70 | -18.81 | 71.33 | 69.63 | -1.69 |
| 2022Q3 | Client 14 | 2 (fewer than 3 origins) | 2 | 87.67 | 88.87 | 3.90 | 8.01 | 117.06 | 119.79 | +2.73 |
| 2022Q4 | Full | 2 (fewer than 3 origins) | 2 | 55.76 | 55.54 | -7.97 | -8.78 | 63.73 | 64.32 | +0.59 |
| 2022Q4 | Client 18 | 2 (fewer than 3 origins) | 2 | 61.42 | 61.01 | -18.68 | -18.44 | 81.25 | 80.38 | -0.87 |
| 2022Q4 | Client 14 | 2 (fewer than 3 origins) | 2 | 123.74 | 125.38 | 45.32 | 47.47 | 169.05 | 172.85 | +3.80 |
| 2023Q1 | Full | 1 (fewer than 3 origins) | 1 | 57.17 | 56.97 | -24.55 | -24.89 | 81.72 | 81.86 | +0.14 |
| 2023Q1 | Client 18 | 1 (fewer than 3 origins) | 1 | 66.29 | 64.37 | -47.40 | -47.00 | 113.69 | 111.37 | -2.31 |
| 2023Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 101.67 | 101.85 | 14.27 | 16.11 | 115.94 | 117.96 | +2.02 |

### Origin-level paired outcomes (full VN1)

| Split | Origins improved | Origins scored | Mean delta VN1 |
| --- | ---: | ---: | ---: |
| old validation (4 origins) | 3 | 4 | -0.89 |
| selection (29 origins) | 23 | 29 | -1.14 |

### Pre-registered gate

| Check | Result |
| --- | ---: |
| G1 full VN1 improves by at least 0.10 pp on selection | pass |
| G1 full VN1 improves by at least 0.10 pp on old validation | pass |
| G2 full VN1 on selection not worse (tolerance 0.005 pp) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (selection) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (old validation) | pass |
| G4 improvement of at least 0.10 pp without the 2021 origins (66 to 76 removed) | pass |
| G4 improvement of at least 0.10 pp without the 2022 origins (78 to 118 removed) | pass |
| G5 not applicable (not a calendar factor) | pass |
| Mechanism (not gated): |bias| h1-3 falls on selection (-3.80 to -3.02) | pass |
| Mechanism (not gated): |bias| h4-6 falls on selection (-7.85 to -6.99) | pass |
| Mechanism (not gated): |bias| h1-6 falls on selection (-6.19 to -5.37) | pass |

Deltas (After minus Before, pp): full VN1 -1.14 (selection), -0.89 (old validation); other 45 clients -1.32 / -1.08; without 2021 origins -0.75; without 2022 origins -2.63.

All gated checks pass: yes. Mechanism check passes: yes.
