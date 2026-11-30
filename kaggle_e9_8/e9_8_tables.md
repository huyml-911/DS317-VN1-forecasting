### Control reproduction

| Split | Published baseline (reference) | E9.1-on target | Recomputed control (same kernel) |
| --- | ---: | ---: | ---: |
| Full VN1, old validation | 58.12 | 57.23 | 57.2293 |
| Full VN1, selection | 64.05 | 62.91 | 62.9056 |

Reproduction within 0.006: yes.

### Before and After, old validation (4 origins)

Before is the E9.1-on control GBM inside the final group blend, After replaces the Client 18 GBM component by the Client 18 only GBM (percent).

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 VN1 | 57.23 | 57.73 | +0.50 |
| Full VN1 MAE | 51.24 | 51.33 | +0.09 |
| Full VN1 Bias | -5.99 | -6.40 | -0.41 |
| Client 18 VN1 | 69.18 | 73.73 | +4.55 |
| Client 18 MAE | 52.91 | 53.60 | +0.69 |
| Client 18 Bias | -16.27 | -19.05 | -2.77 |
| WH177 (Client 18) VN1 | 65.67 | 69.57 | +3.90 |
| WH177 (Client 18) MAE | 49.01 | 49.95 | +0.94 |
| WH177 (Client 18) Bias | -16.66 | -19.40 | -2.74 |
| Client 18 excluding WH177 VN1 | 93.67 | 94.58 | +0.91 |
| Client 18 excluding WH177 MAE | 72.52 | 72.03 | -0.50 |
| Client 18 excluding WH177 Bias | -14.11 | -17.05 | -2.94 |
| Other 45 clients (all except Client 0) VN1 | 59.26 | 59.91 | +0.64 |
| Other 45 clients (all except Client 0) MAE | 50.46 | 50.60 | +0.14 |
| Other 45 clients (all except Client 0) Bias | -8.80 | -9.31 | -0.51 |
| Top 10 pooled VN1 | 55.22 | 55.85 | +0.63 |
| Top 10 pooled MAE | 50.40 | 50.52 | +0.12 |
| Top 10 pooled Bias | -4.82 | -5.33 | -0.51 |
| Client 14 VN1 | 126.02 | 126.02 | +0.00 |
| Client 14 MAE | 93.59 | 93.59 | +0.00 |
| Client 14 Bias | 11.56 | 11.56 | +0.00 |
| Client 22 VN1 | 64.64 | 64.64 | +0.00 |
| Client 22 MAE | 39.19 | 39.19 | +0.00 |
| Client 22 Bias | -1.76 | -1.76 | +0.00 |
| Client 30 VN1 | 89.45 | 89.45 | +0.00 |
| Client 30 MAE | 71.02 | 71.02 | +0.00 |
| Client 30 Bias | -8.50 | -8.50 | +0.00 |

### Before and After, selection (29 origins)

Before is the E9.1-on control GBM inside the final group blend, After replaces the Client 18 GBM component by the Client 18 only GBM (percent).

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 VN1 | 62.91 | 63.75 | +0.84 |
| Full VN1 MAE | 52.48 | 52.65 | +0.17 |
| Full VN1 Bias | -7.54 | -8.14 | -0.60 |
| Client 18 VN1 | 74.32 | 79.02 | +4.70 |
| Client 18 MAE | 54.12 | 55.08 | +0.96 |
| Client 18 Bias | -15.81 | -19.57 | -3.76 |
| WH177 (Client 18) VN1 | 71.00 | 76.15 | +5.15 |
| WH177 (Client 18) MAE | 50.68 | 52.05 | +1.37 |
| WH177 (Client 18) Bias | -15.96 | -19.65 | -3.69 |
| Client 18 excluding WH177 VN1 | 92.64 | 93.35 | +0.71 |
| Client 18 excluding WH177 MAE | 71.47 | 70.34 | -1.13 |
| Client 18 excluding WH177 Bias | -14.46 | -18.61 | -4.15 |
| Other 45 clients (all except Client 0) VN1 | 63.62 | 64.57 | +0.94 |
| Other 45 clients (all except Client 0) MAE | 51.71 | 51.90 | +0.19 |
| Other 45 clients (all except Client 0) Bias | -9.32 | -9.98 | -0.66 |
| Top 10 pooled VN1 | 62.41 | 63.44 | +1.03 |
| Top 10 pooled MAE | 51.78 | 51.99 | +0.21 |
| Top 10 pooled Bias | -7.02 | -7.78 | -0.76 |
| Client 14 VN1 | 107.43 | 107.43 | +0.00 |
| Client 14 MAE | 84.92 | 84.92 | +0.00 |
| Client 14 Bias | 3.20 | 3.20 | +0.00 |
| Client 22 VN1 | 54.24 | 54.24 | +0.00 |
| Client 22 MAE | 35.86 | 35.86 | +0.00 |
| Client 22 Bias | -4.31 | -4.31 | +0.00 |
| Client 30 VN1 | 105.67 | 105.67 | +0.00 |
| Client 30 MAE | 75.63 | 75.63 | +0.00 |
| Client 30 Bias | -0.68 | -0.68 | +0.00 |

### Top 10 contributors by revenue share (weeks up to 130)

| Client | Share | Old val VN1 B | A | delta | Sel VN1 B | A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0 | 32.0% | 80.40 | 80.40 | +0.00 | 81.88 | 81.88 | +0.00 |
| Client 18 | 13.3% | 69.18 | 73.73 | +4.55 | 74.32 | 79.02 | +4.70 |
| Client 41 | 8.5% | 34.16 | 34.16 | +0.00 | 41.51 | 41.51 | +0.00 |
| Client 14 | 6.8% | 126.02 | 126.02 | +0.00 | 107.43 | 107.43 | +0.00 |
| Client 38 | 5.7% | 39.88 | 39.88 | +0.00 | 41.88 | 41.88 | +0.00 |
| Client 22 | 5.6% | 64.64 | 64.64 | +0.00 | 54.24 | 54.24 | +0.00 |
| Client 30 | 5.3% | 89.45 | 89.45 | +0.00 | 105.67 | 105.67 | +0.00 |
| Client 42 | 3.7% | 56.33 | 56.33 | +0.00 | 60.80 | 60.80 | +0.00 |
| Client 5 | 3.2% | 69.75 | 69.75 | +0.00 | 79.14 | 79.14 | +0.00 |
| Client 16 | 2.3% | 93.38 | 93.38 | +0.00 | 98.08 | 98.08 | +0.00 |

### By horizon bucket

Slice VN1 (MAE + |bias| of the slice, averaged over origins) is only comparable between slices.

| Split | Scope | Bucket | bias B | bias A | MAE B | MAE A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Client 18 | h1-3 | -18.52 | -17.42 | 49.81 | 49.54 | 70.98 | 72.34 | +1.36 |
| old validation | Client 18 | h4-6 | -6.23 | -7.68 | 45.94 | 45.46 | 52.17 | 54.60 | +2.42 |
| old validation | Client 18 | h7-9 | -17.90 | -22.12 | 52.37 | 52.73 | 70.26 | 74.85 | +4.59 |
| old validation | Client 18 | h10-13 | -11.57 | -16.11 | 58.26 | 59.80 | 70.87 | 75.90 | +5.03 |
| old validation | WH177 (Client 18) | h1-3 | -18.64 | -17.53 | 47.15 | 47.02 | 67.61 | 69.62 | +2.01 |
| old validation | WH177 (Client 18) | h4-6 | -5.54 | -6.89 | 41.05 | 40.41 | 46.58 | 48.37 | +1.79 |
| old validation | WH177 (Client 18) | h7-9 | -16.40 | -20.78 | 48.01 | 48.57 | 64.41 | 69.35 | +4.94 |
| old validation | WH177 (Client 18) | h10-13 | -13.31 | -17.55 | 53.30 | 55.38 | 66.61 | 72.93 | +6.32 |
| old validation | Client 18 excluding WH177 | h1-3 | -16.00 | -14.44 | 62.28 | 61.45 | 85.10 | 82.83 | -2.28 |
| old validation | Client 18 excluding WH177 | h4-6 | -8.86 | -10.61 | 69.06 | 69.43 | 80.67 | 83.33 | +2.66 |
| old validation | Client 18 excluding WH177 | h7-9 | -23.56 | -27.44 | 71.51 | 71.10 | 98.48 | 100.42 | +1.94 |
| old validation | Client 18 excluding WH177 | h10-13 | -2.07 | -8.27 | 85.24 | 83.76 | 104.18 | 105.49 | +1.31 |
| old validation | Full VN1 | h1-3 | -2.84 | -2.64 | 41.63 | 41.58 | 45.89 | 46.04 | +0.15 |
| old validation | Full VN1 | h4-6 | -5.03 | -5.14 | 47.98 | 47.89 | 53.01 | 53.03 | +0.02 |
| old validation | Full VN1 | h7-9 | -7.99 | -8.71 | 53.87 | 53.98 | 61.86 | 62.69 | +0.83 |
| old validation | Full VN1 | h10-13 | -6.26 | -6.95 | 57.65 | 57.88 | 63.91 | 64.84 | +0.93 |
| selection | Client 18 | h1-3 | -8.82 | -8.80 | 44.01 | 45.03 | 60.59 | 62.99 | +2.41 |
| selection | Client 18 | h4-6 | -12.09 | -14.23 | 51.18 | 52.20 | 69.19 | 72.95 | +3.76 |
| selection | Client 18 | h7-9 | -12.14 | -16.87 | 55.58 | 56.11 | 76.11 | 79.09 | +2.98 |
| selection | Client 18 | h10-13 | -15.06 | -21.91 | 59.34 | 59.52 | 79.73 | 83.44 | +3.72 |
| selection | WH177 (Client 18) | h1-3 | -8.22 | -8.14 | 40.48 | 41.73 | 56.94 | 59.94 | +3.01 |
| selection | WH177 (Client 18) | h4-6 | -11.89 | -13.82 | 47.62 | 49.01 | 65.82 | 70.33 | +4.51 |
| selection | WH177 (Client 18) | h7-9 | -12.01 | -16.70 | 51.80 | 52.86 | 72.29 | 76.07 | +3.78 |
| selection | WH177 (Client 18) | h10-13 | -15.46 | -22.29 | 55.32 | 55.94 | 75.79 | 80.25 | +4.45 |
| selection | Client 18 excluding WH177 | h1-3 | -10.29 | -10.62 | 61.23 | 61.06 | 81.06 | 80.98 | -0.08 |
| selection | Client 18 excluding WH177 | h4-6 | -11.54 | -14.67 | 68.87 | 67.87 | 88.31 | 87.63 | -0.68 |
| selection | Client 18 excluding WH177 | h7-9 | -11.43 | -16.52 | 74.09 | 71.90 | 97.39 | 94.87 | -2.52 |
| selection | Client 18 excluding WH177 | h10-13 | -12.07 | -19.14 | 79.45 | 77.37 | 102.28 | 102.28 | -0.01 |
| selection | Full VN1 | h1-3 | -3.02 | -2.98 | 41.41 | 41.62 | 49.28 | 49.92 | +0.64 |
| selection | Full VN1 | h4-6 | -6.99 | -7.35 | 50.27 | 50.46 | 61.20 | 61.80 | +0.60 |
| selection | Full VN1 | h7-9 | -8.07 | -8.82 | 55.21 | 55.34 | 66.45 | 67.09 | +0.64 |
| selection | Full VN1 | h10-13 | -8.40 | -9.49 | 58.80 | 58.85 | 69.93 | 70.87 | +0.94 |

### Quarterly (selection)

Weekly errors are aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE + |quarterly bias|, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.

| Target quarter | Scope | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | Client 18 | 6 | 6 | 62.49 | 70.78 | -27.74 | -25.34 | 105.81 | 125.75 | +19.94 |
| 2021Q4 | WH177 (Client 18) | 6 | 6 | 60.82 | 70.17 | -28.97 | -25.70 | 104.84 | 126.90 | +22.06 |
| 2021Q4 | Client 18 excluding WH177 | 6 | 6 | 72.68 | 74.81 | -20.12 | -22.92 | 112.31 | 119.73 | +7.42 |
| 2021Q4 | Full VN1 | 6 | 6 | 59.69 | 61.39 | -16.97 | -16.50 | 94.45 | 98.54 | +4.09 |
| 2022Q1 | Client 18 | 13 | 12 | 56.07 | 55.85 | -8.37 | -12.47 | 73.79 | 76.16 | +2.37 |
| 2022Q1 | WH177 (Client 18) | 13 | 12 | 52.29 | 52.63 | -9.88 | -13.36 | 71.21 | 73.74 | +2.53 |
| 2022Q1 | Client 18 excluding WH177 | 13 | 12 | 75.25 | 72.24 | -0.59 | -7.85 | 90.21 | 88.86 | -1.35 |
| 2022Q1 | Full VN1 | 13 | 12 | 51.34 | 51.30 | -7.55 | -8.24 | 64.33 | 64.77 | +0.44 |
| 2022Q2 | Client 18 | 13 | 12 | 48.65 | 47.39 | 3.00 | -0.30 | 56.79 | 55.51 | -1.29 |
| 2022Q2 | WH177 (Client 18) | 13 | 12 | 45.05 | 44.15 | 2.59 | -0.47 | 53.11 | 52.59 | -0.53 |
| 2022Q2 | Client 18 excluding WH177 | 13 | 12 | 67.67 | 64.50 | 5.31 | 0.69 | 79.16 | 75.00 | -4.16 |
| 2022Q2 | Full VN1 | 13 | 12 | 46.86 | 46.68 | -2.78 | -3.26 | 50.52 | 50.72 | +0.20 |
| 2022Q3 | Client 18 | 13 | 12 | 48.24 | 48.22 | -17.94 | -21.40 | 67.90 | 70.12 | +2.22 |
| 2022Q3 | WH177 (Client 18) | 13 | 12 | 44.23 | 44.43 | -18.40 | -22.24 | 64.18 | 67.24 | +3.06 |
| 2022Q3 | Client 18 excluding WH177 | 13 | 12 | 69.20 | 67.96 | -14.80 | -16.29 | 90.04 | 88.60 | -1.44 |
| 2022Q3 | Full VN1 | 13 | 12 | 51.89 | 51.90 | -4.38 | -4.89 | 58.92 | 59.27 | +0.35 |
| 2022Q4 | Client 18 | 8 | 7 | 59.24 | 60.94 | -23.85 | -29.52 | 83.32 | 90.46 | +7.14 |
| 2022Q4 | WH177 (Client 18) | 8 | 7 | 54.95 | 56.92 | -21.19 | -27.02 | 77.08 | 84.38 | +7.30 |
| 2022Q4 | Client 18 excluding WH177 | 8 | 7 | 76.83 | 77.41 | -34.64 | -39.60 | 111.47 | 117.02 | +5.55 |
| 2022Q4 | Full VN1 | 8 | 7 | 56.35 | 56.62 | -7.22 | -8.03 | 63.85 | 64.83 | +0.97 |
| 2023Q1 | Client 18 | 1 (fewer than 3 origins) | 1 | 64.37 | 66.51 | -47.00 | -51.69 | 111.37 | 118.20 | +6.83 |
| 2023Q1 | WH177 (Client 18) | 1 (fewer than 3 origins) | 1 | 62.24 | 65.15 | -48.33 | -53.88 | 110.57 | 119.03 | +8.46 |
| 2023Q1 | Client 18 excluding WH177 | 1 (fewer than 3 origins) | 1 | 76.98 | 74.52 | -39.15 | -38.80 | 116.13 | 113.32 | -2.82 |
| 2023Q1 | Full VN1 | 1 (fewer than 3 origins) | 1 | 56.97 | 57.26 | -24.89 | -25.52 | 81.86 | 82.78 | +0.92 |

### Quarterly (old validation)

All quarters have fewer than 3 origins; reported only.

| Target quarter | Scope | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | Client 18 | 1 (fewer than 3 origins) | 1 | 53.93 | 50.94 | -1.20 | 1.79 | 55.13 | 52.73 | -2.40 |
| 2022Q1 | WH177 (Client 18) | 1 (fewer than 3 origins) | 1 | 49.73 | 46.62 | -3.85 | 0.24 | 53.58 | 46.87 | -6.72 |
| 2022Q1 | Client 18 excluding WH177 | 1 (fewer than 3 origins) | 1 | 75.31 | 72.91 | 12.29 | 9.69 | 87.60 | 82.61 | -4.99 |
| 2022Q1 | Full VN1 | 1 (fewer than 3 origins) | 1 | 48.54 | 48.04 | -1.11 | -0.61 | 49.65 | 48.65 | -1.00 |
| 2022Q2 | Client 18 | 2 (fewer than 3 origins) | 2 | 50.52 | 48.86 | 3.93 | 1.17 | 56.96 | 54.95 | -2.01 |
| 2022Q2 | WH177 (Client 18) | 2 (fewer than 3 origins) | 2 | 45.29 | 44.22 | 1.85 | -0.16 | 48.41 | 47.49 | -0.92 |
| 2022Q2 | Client 18 excluding WH177 | 2 (fewer than 3 origins) | 2 | 79.27 | 74.46 | 15.98 | 9.00 | 104.12 | 96.04 | -8.08 |
| 2022Q2 | Full VN1 | 2 (fewer than 3 origins) | 2 | 51.92 | 51.67 | -1.05 | -1.45 | 54.96 | 54.64 | -0.31 |
| 2022Q3 | Client 18 | 2 (fewer than 3 origins) | 2 | 50.82 | 50.13 | -18.81 | -22.90 | 69.63 | 73.03 | +3.40 |
| 2022Q3 | WH177 (Client 18) | 2 (fewer than 3 origins) | 2 | 46.43 | 45.64 | -19.00 | -23.71 | 65.43 | 69.36 | +3.93 |
| 2022Q3 | Client 18 excluding WH177 | 2 (fewer than 3 origins) | 2 | 73.29 | 73.10 | -17.61 | -18.42 | 90.90 | 91.51 | +0.61 |
| 2022Q3 | Full VN1 | 2 (fewer than 3 origins) | 2 | 53.37 | 53.27 | -7.06 | -7.65 | 60.43 | 60.91 | +0.49 |
| 2022Q4 | Client 18 | 2 (fewer than 3 origins) | 2 | 61.01 | 63.50 | -18.44 | -24.02 | 80.38 | 87.52 | +7.14 |
| 2022Q4 | WH177 (Client 18) | 2 (fewer than 3 origins) | 2 | 55.45 | 58.19 | -16.36 | -22.44 | 75.57 | 82.39 | +6.83 |
| 2022Q4 | Client 18 excluding WH177 | 2 (fewer than 3 origins) | 2 | 84.63 | 85.95 | -27.24 | -30.75 | 111.87 | 116.70 | +4.83 |
| 2022Q4 | Full VN1 | 2 (fewer than 3 origins) | 2 | 55.54 | 55.91 | -8.78 | -9.61 | 64.32 | 65.52 | +1.21 |
| 2023Q1 | Client 18 | 1 (fewer than 3 origins) | 1 | 64.37 | 66.51 | -47.00 | -51.69 | 111.37 | 118.20 | +6.83 |
| 2023Q1 | WH177 (Client 18) | 1 (fewer than 3 origins) | 1 | 62.24 | 65.15 | -48.33 | -53.88 | 110.57 | 119.03 | +8.46 |
| 2023Q1 | Client 18 excluding WH177 | 1 (fewer than 3 origins) | 1 | 76.98 | 74.52 | -39.15 | -38.80 | 116.13 | 113.32 | -2.82 |
| 2023Q1 | Full VN1 | 1 (fewer than 3 origins) | 1 | 56.97 | 57.26 | -24.89 | -25.52 | 81.86 | 82.78 | +0.92 |

### Origin-level paired outcomes (Client 18 VN1)

| Split | Origins improved | Origins scored | Mean delta VN1 |
| --- | ---: | ---: | ---: |
| old validation (4 origins) | 1 | 4 | +4.55 |
| selection (29 origins) | 4 | 29 | +4.70 |

### Pre-registered gate checklist

| Check | Result |
| --- | ---: |
| G1 Client 18 VN1 improves by at least 0.10 pp on selection | fail |
| G1 Client 18 VN1 improves by at least 0.10 pp on old validation | fail |
| G2 full VN1 on selection not worse (tolerance 0.005 pp) | fail |
| G3a forecasts of the 45 other clients byte-identical to control | pass |
| G3b other 45 clients not worse by more than 0.10 pp (selection) | fail |
| G3b other 45 clients not worse by more than 0.10 pp (old validation) | fail |
| G4 Client 18 improves by at least 0.10 pp on selection without the 2021 origins (66 to 76 removed) | fail |
| G4 Client 18 improves by at least 0.10 pp on selection without the 2022 origins (78 to 118 removed) | fail |
| Quarterly sign rule: no selection quarter with at least 3 origins worsens Client 18 VN1 by more than 5 pp | fail |
| Mechanism (not gated): Client 18 |bias| falls on selection | fail |
| Mechanism (not gated): Client 18 VN1 falls in 2021Q4 | fail |
| Mechanism (not gated): Client 18 VN1 falls in 2022Q4 | fail |

Deltas (After minus Before, pp): Client 18 +4.70 (selection), +4.55 (old validation); full VN1 selection +0.842; other 45 clients +0.94 / +0.64; Client 18 without 2021 origins +3.31; without 2022 origins +10.03.

| Kill criterion | Triggered |
| --- | ---: |
| Reproduction gate missed | no |
| Any gate failure | yes |
| 2022Q2 or 2022Q3 Client 18 VN1 worsens by more than 3 pp on selection | no |
| Mechanism check fails | yes |

All gated checks pass: no. Mechanism check passes: no.

Verdict: did not help, rejected at the train-side gate (holdout deliberately not scored).
