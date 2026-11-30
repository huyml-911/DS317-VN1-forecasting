### Control reproduction

| Split | Published | Recomputed control (same kernel) |
| --- | ---: | ---: |
| Full VN1, old validation | 58.12 | 58.1201 |
| Full VN1, selection | 64.05 | 64.0467 |

### Before and After, old validation (4 origins)

Before is the control GBM (single Poisson regressor) inside the final group blend, After uses the hurdle GBM (classifier for y > 0 times Poisson regressor on y > 0). Percent.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 58.12 | 58.23 | +0.11 |
| Full MAE | 51.63 | 51.79 | +0.16 |
| Full Bias | -5.65 | -4.24 | +1.41 |
| Client 0 (labels not trusted) VN1 | 83.99 | 79.67 | -4.32 |
| Client 0 (labels not trusted) MAE | 63.70 | 61.63 | -2.07 |
| Client 0 (labels not trusted) Bias | 20.29 | 18.04 | -2.25 |
| Other 45 clients VN1 | 60.35 | 60.28 | -0.07 |
| Other 45 clients MAE | 50.79 | 51.14 | +0.35 |
| Other 45 clients Bias | -8.71 | -6.93 | +1.78 |
| Top 10 pooled VN1 | 56.56 | 56.46 | -0.10 |
| Top 10 pooled MAE | 50.70 | 50.78 | +0.08 |
| Top 10 pooled Bias | -4.57 | -3.06 | +1.51 |
| Client 14 VN1 | 125.23 | 127.41 | +2.18 |
| Client 14 MAE | 93.33 | 93.94 | +0.61 |
| Client 14 Bias | 10.39 | 10.43 | +0.04 |
| Client 18 VN1 | 71.19 | 70.16 | -1.03 |
| Client 18 MAE | 52.77 | 53.66 | +0.89 |
| Client 18 Bias | -16.24 | -12.68 | +3.56 |
| Client 18 excluding WH177 VN1 | 94.42 | 93.67 | -0.75 |
| Client 18 excluding WH177 MAE | 72.56 | 73.10 | +0.54 |
| Client 18 excluding WH177 Bias | -13.00 | -12.77 | +0.23 |
| WH177 VN1 | 66.56 | 65.43 | -1.13 |
| WH177 MAE | 48.85 | 49.80 | +0.95 |
| WH177 Bias | -16.83 | -12.60 | +4.24 |
| Client 22 VN1 | 63.64 | 64.50 | +0.86 |
| Client 22 MAE | 39.08 | 39.22 | +0.15 |
| Client 22 Bias | -1.04 | 0.64 | +1.68 |
| Client 30 VN1 | 91.86 | 91.86 | -0.00 |
| Client 30 MAE | 70.81 | 71.76 | +0.95 |
| Client 30 Bias | -9.67 | -4.39 | +5.29 |

### Before and After, selection (29 origins)

Before is the control GBM (single Poisson regressor) inside the final group blend, After uses the hurdle GBM (classifier for y > 0 times Poisson regressor on y > 0). Percent.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 64.05 | 63.89 | -0.16 |
| Full MAE | 53.10 | 53.18 | +0.07 |
| Full Bias | -8.17 | -7.37 | +0.80 |
| Client 0 (labels not trusted) VN1 | 80.70 | 82.95 | +2.24 |
| Client 0 (labels not trusted) MAE | 62.17 | 62.79 | +0.62 |
| Client 0 (labels not trusted) Bias | 18.53 | 20.16 | +1.63 |
| Other 45 clients VN1 | 64.94 | 64.82 | -0.12 |
| Other 45 clients MAE | 52.40 | 52.49 | +0.08 |
| Other 45 clients Bias | -9.92 | -9.11 | +0.81 |
| Top 10 pooled VN1 | 63.89 | 63.60 | -0.29 |
| Top 10 pooled MAE | 52.35 | 52.47 | +0.12 |
| Top 10 pooled Bias | -7.77 | -6.80 | +0.97 |
| Client 14 VN1 | 109.58 | 109.85 | +0.27 |
| Client 14 MAE | 85.70 | 85.75 | +0.05 |
| Client 14 Bias | 3.96 | 3.88 | -0.08 |
| Client 18 VN1 | 75.89 | 75.93 | +0.05 |
| Client 18 MAE | 54.51 | 54.98 | +0.47 |
| Client 18 Bias | -17.46 | -15.37 | +2.09 |
| Client 18 excluding WH177 VN1 | 94.68 | 94.03 | -0.64 |
| Client 18 excluding WH177 MAE | 71.90 | 72.20 | +0.30 |
| Client 18 excluding WH177 Bias | -13.88 | -13.53 | +0.35 |
| WH177 VN1 | 72.40 | 72.44 | +0.05 |
| WH177 MAE | 51.05 | 51.56 | +0.51 |
| WH177 Bias | -18.04 | -15.60 | +2.44 |
| Client 22 VN1 | 56.71 | 55.49 | -1.23 |
| Client 22 MAE | 36.76 | 36.38 | -0.38 |
| Client 22 Bias | -3.82 | -4.90 | -1.08 |
| Client 30 VN1 | 106.11 | 110.79 | +4.69 |
| Client 30 MAE | 75.87 | 78.06 | +2.19 |
| Client 30 Bias | -3.07 | 1.80 | +4.87 |

### Top 10 contributors by revenue share (weeks up to 130)

| Client | Share | Old val VN1 B | A | delta | bias B | bias A | Sel VN1 B | A | delta | bias B | bias A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0 | 32.0% | 83.99 | 79.67 | -4.32 | 20.29 | 18.04 | 80.70 | 82.95 | +2.24 | 18.53 | 20.16 |
| Client 18 | 13.3% | 71.19 | 70.16 | -1.03 | -16.24 | -12.68 | 75.89 | 75.93 | +0.05 | -17.46 | -15.37 |
| Client 41 | 8.5% | 35.54 | 37.19 | +1.64 | -1.76 | -0.55 | 41.76 | 42.30 | +0.54 | -5.62 | -5.11 |
| Client 14 | 6.8% | 125.23 | 127.41 | +2.18 | 10.39 | 10.43 | 109.58 | 109.85 | +0.27 | 3.96 | 3.88 |
| Client 38 | 5.7% | 42.57 | 40.03 | -2.54 | -15.92 | -14.46 | 43.95 | 42.51 | -1.43 | -16.34 | -15.51 |
| Client 22 | 5.6% | 63.64 | 64.50 | +0.86 | -1.04 | 0.64 | 56.71 | 55.49 | -1.23 | -3.82 | -4.90 |
| Client 30 | 5.3% | 91.86 | 91.86 | -0.00 | -9.67 | -4.39 | 106.11 | 110.79 | +4.69 | -3.07 | 1.80 |
| Client 42 | 3.7% | 55.75 | 56.33 | +0.58 | -6.75 | -5.35 | 64.03 | 62.33 | -1.69 | -7.75 | -9.09 |
| Client 5 | 3.2% | 67.65 | 66.82 | -0.83 | -8.63 | -7.29 | 80.09 | 80.22 | +0.13 | -12.58 | -8.28 |
| Client 16 | 2.3% | 98.56 | 98.72 | +0.16 | 12.60 | 14.56 | 102.03 | 101.70 | -0.33 | 8.44 | 8.20 |

### By horizon bucket

Slice VN1 (MAE + |bias| of the slice, averaged over origins) is only comparable between slices.

| Split | Scope | Bucket | bias B | bias A | MAE B | MAE A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Full | h1-3 | -3.12 | -2.30 | 42.33 | 42.37 | 48.29 | 48.42 | +0.13 |
| old validation | Full | h4-6 | -4.28 | -3.19 | 48.41 | 48.54 | 53.32 | 53.66 | +0.34 |
| old validation | Full | h7-9 | -7.33 | -5.55 | 54.25 | 54.34 | 62.61 | 62.45 | -0.16 |
| old validation | Full | h10-13 | -6.03 | -4.36 | 57.83 | 58.17 | 64.19 | 64.02 | -0.16 |
| old validation | Other 45 clients | h1-3 | -6.13 | -5.04 | 41.03 | 41.32 | 48.68 | 49.47 | +0.79 |
| old validation | Other 45 clients | h4-6 | -5.20 | -3.73 | 47.09 | 47.44 | 52.92 | 53.10 | +0.18 |
| old validation | Other 45 clients | h7-9 | -11.20 | -9.00 | 53.36 | 53.59 | 65.59 | 65.16 | -0.43 |
| old validation | Other 45 clients | h10-13 | -9.26 | -7.29 | 57.70 | 58.24 | 67.30 | 66.99 | -0.31 |
| old validation | Client 14 | h1-3 | 15.35 | 16.50 | 85.45 | 86.07 | 111.23 | 113.88 | +2.65 |
| old validation | Client 14 | h4-6 | 13.91 | 12.71 | 95.79 | 95.91 | 131.51 | 132.89 | +1.38 |
| old validation | Client 14 | h7-9 | 2.62 | 3.84 | 91.09 | 92.40 | 121.92 | 125.96 | +4.04 |
| old validation | Client 14 | h10-13 | 15.06 | 14.21 | 101.53 | 101.91 | 139.24 | 140.00 | +0.75 |
| old validation | Client 18 excluding WH177 | h1-3 | -16.01 | -14.96 | 62.05 | 62.14 | 85.42 | 85.43 | +0.01 |
| old validation | Client 18 excluding WH177 | h4-6 | -7.32 | -8.35 | 69.50 | 69.37 | 83.06 | 82.14 | -0.92 |
| old validation | Client 18 excluding WH177 | h7-9 | -22.19 | -22.03 | 71.48 | 72.64 | 99.38 | 99.28 | -0.09 |
| old validation | Client 18 excluding WH177 | h10-13 | -0.88 | -0.25 | 85.22 | 85.92 | 104.16 | 104.87 | +0.71 |
| old validation | Client 30 | h1-3 | -11.02 | -8.55 | 59.26 | 57.81 | 76.08 | 71.73 | -4.35 |
| old validation | Client 30 | h4-6 | -9.16 | -4.29 | 67.73 | 69.17 | 80.88 | 81.57 | +0.70 |
| old validation | Client 30 | h7-9 | 0.85 | 8.42 | 74.88 | 78.41 | 106.32 | 113.71 | +7.39 |
| old validation | Client 30 | h10-13 | 2.35 | 9.92 | 83.19 | 86.24 | 119.60 | 127.26 | +7.65 |
| selection | Full | h1-3 | -3.80 | -3.63 | 42.78 | 42.61 | 52.00 | 51.26 | -0.74 |
| selection | Full | h4-6 | -7.85 | -7.18 | 50.84 | 50.98 | 62.16 | 62.27 | +0.11 |
| selection | Full | h7-9 | -8.41 | -7.48 | 55.63 | 55.64 | 67.49 | 67.39 | -0.10 |
| selection | Full | h10-13 | -8.84 | -7.58 | 58.94 | 59.17 | 70.36 | 70.40 | +0.04 |
| selection | Other 45 clients | h1-3 | -5.00 | -4.80 | 41.77 | 41.67 | 51.25 | 50.71 | -0.54 |
| selection | Other 45 clients | h4-6 | -8.93 | -8.21 | 49.92 | 50.13 | 61.51 | 61.62 | +0.12 |
| selection | Other 45 clients | h7-9 | -10.12 | -9.15 | 55.00 | 55.01 | 67.92 | 67.56 | -0.35 |
| selection | Other 45 clients | h10-13 | -11.07 | -9.88 | 58.65 | 58.81 | 72.14 | 72.05 | -0.09 |
| selection | Client 14 | h1-3 | 2.51 | 3.84 | 76.15 | 76.91 | 97.78 | 99.49 | +1.70 |
| selection | Client 14 | h4-6 | 4.07 | 3.70 | 83.49 | 83.54 | 108.49 | 108.76 | +0.27 |
| selection | Client 14 | h7-9 | 8.02 | 7.42 | 90.24 | 90.01 | 121.05 | 120.17 | -0.87 |
| selection | Client 14 | h10-13 | 13.42 | 12.86 | 98.30 | 98.08 | 134.71 | 133.62 | -1.09 |
| selection | Client 18 excluding WH177 | h1-3 | -9.99 | -9.21 | 62.01 | 62.75 | 82.64 | 84.34 | +1.69 |
| selection | Client 18 excluding WH177 | h4-6 | -11.44 | -11.62 | 69.40 | 69.19 | 90.88 | 89.76 | -1.11 |
| selection | Client 18 excluding WH177 | h7-9 | -10.86 | -10.68 | 74.17 | 74.21 | 98.15 | 97.66 | -0.49 |
| selection | Client 18 excluding WH177 | h10-13 | -11.06 | -10.57 | 79.42 | 79.87 | 102.99 | 102.73 | -0.26 |
| selection | Client 30 | h1-3 | -6.24 | -1.50 | 57.31 | 58.40 | 79.90 | 82.55 | +2.65 |
| selection | Client 30 | h4-6 | -1.85 | 3.17 | 73.47 | 76.13 | 104.20 | 109.80 | +5.60 |
| selection | Client 30 | h7-9 | 5.64 | 10.32 | 82.16 | 85.02 | 118.65 | 124.10 | +5.45 |
| selection | Client 30 | h10-13 | 14.18 | 19.90 | 93.88 | 97.32 | 138.30 | 145.82 | +7.52 |

### Error shares by cell type (E9.0 definition)

Share of blend absolute error (mean over origins of the part in percent of actual revenue, over the mean total), then the modelled actual-zero contribution in pp of actual revenue (MAE part and signed bias part). Not-launched cells are not touched by the GBM; they are a stability check.

| Split | Scope | Actual-zero B | A | Lump B | A | Not-launched B | A | Zero MAE pp B | A | Zero bias pp B | A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Full | 11.7% | 11.8% | 29.1% | 28.8% | 10.0% | 9.9% | 6.06 | 6.14 | +6.06 | +6.14 |
| old validation | Other 45 clients | 12.9% | 13.0% | 31.3% | 30.9% | 6.7% | 6.7% | 6.54 | 6.63 | +6.54 | +6.63 |
| old validation | Client 14 | 34.9% | 34.9% | 29.3% | 29.2% | 2.4% | 2.3% | 32.61 | 32.82 | +32.61 | +32.82 |
| old validation | Client 30 | 21.1% | 21.2% | 23.2% | 21.9% | 17.2% | 17.0% | 14.98 | 15.25 | +14.98 | +15.25 |
| old validation | Client 18 excluding WH177 | 17.7% | 17.8% | 27.8% | 27.7% | 10.3% | 10.2% | 12.81 | 13.00 | +12.81 | +13.00 |
| selection | Full | 11.4% | 11.5% | 31.0% | 30.9% | 9.6% | 9.6% | 6.04 | 6.14 | +6.04 | +6.14 |
| selection | Other 45 clients | 12.2% | 12.4% | 32.5% | 32.3% | 6.3% | 6.3% | 6.38 | 6.49 | +6.38 | +6.49 |
| selection | Client 14 | 31.1% | 30.9% | 31.8% | 31.8% | 1.8% | 1.8% | 26.61 | 26.51 | +26.61 | +26.51 |
| selection | Client 30 | 21.1% | 21.2% | 25.5% | 24.5% | 12.2% | 11.9% | 15.99 | 16.56 | +15.99 | +16.56 |
| selection | Client 18 excluding WH177 | 17.2% | 17.3% | 27.4% | 27.3% | 12.0% | 12.0% | 12.37 | 12.48 | +12.37 | +12.48 |

### Error shares by horizon bucket (Full, Before / After)

| Bucket | Split | Actual-zero | Lump | Not-launched |
| --- | ---: | ---: | ---: | ---: |
| h1-3 | old validation | 11.6% / 11.8% | 26.2% / 26.0% | 3.2% / 3.2% |
| h1-3 | selection | 10.8% / 11.1% | 28.6% / 28.6% | 3.1% / 3.0% |
| h4-6 | old validation | 12.4% / 12.5% | 26.4% / 26.2% | 5.8% / 5.8% |
| h4-6 | selection | 11.4% / 11.5% | 30.7% / 30.5% | 7.3% / 7.2% |
| h7-9 | old validation | 10.9% / 11.1% | 32.5% / 32.2% | 10.9% / 10.9% |
| h7-9 | selection | 11.7% / 12.0% | 30.8% / 30.7% | 10.1% / 10.1% |
| h10-13 | old validation | 12.3% / 12.3% | 28.4% / 28.1% | 14.4% / 14.2% |
| h10-13 | selection | 12.1% / 12.3% | 29.5% / 29.3% | 13.5% / 13.5% |

### Occurrence calibration (modelled valid cells)

| Split | Cells | Mean predicted P(y > 0) | Realised share y > 0 |
| --- | ---: | ---: | ---: |
| old validation (4 origins) | 378651 | 0.5530 | 0.5434 |
| selection (29 origins) | 2620033 | 0.5533 | 0.5410 |

### Quarterly (selection)

Weekly errors are aggregated within origin and quarter with actual-revenue weights, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.

| Target quarter | Scope | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | Full | 6 | 6 | 63.48 | 63.06 | -18.40 | -19.01 | 102.90 | 101.75 | -1.14 |
| 2021Q4 | Client 14 | 6 | 6 | 77.36 | 79.84 | 8.16 | 11.72 | 99.27 | 106.53 | +7.26 |
| 2021Q4 | Client 18 excluding WH177 | 6 | 6 | 77.23 | 80.08 | -18.44 | -14.22 | 125.25 | 132.54 | +7.29 |
| 2021Q4 | Client 30 | 6 | 6 | 78.60 | 79.64 | -27.23 | -25.37 | 140.08 | 141.38 | +1.30 |
| 2022Q1 | Full | 13 | 12 | 51.65 | 51.97 | -7.75 | -6.36 | 64.74 | 65.18 | +0.44 |
| 2022Q1 | Client 14 | 13 | 12 | 65.32 | 65.18 | -18.16 | -17.69 | 83.49 | 82.87 | -0.62 |
| 2022Q1 | Client 18 excluding WH177 | 13 | 12 | 75.83 | 75.98 | 1.05 | -0.14 | 92.59 | 91.63 | -0.96 |
| 2022Q1 | Client 30 | 13 | 12 | 79.01 | 82.81 | 23.52 | 30.49 | 121.09 | 129.66 | +8.57 |
| 2022Q2 | Full | 13 | 12 | 47.54 | 47.52 | -3.21 | -2.66 | 52.04 | 51.85 | -0.19 |
| 2022Q2 | Client 14 | 13 | 12 | 67.64 | 67.52 | -17.61 | -17.77 | 89.20 | 88.90 | -0.30 |
| 2022Q2 | Client 18 excluding WH177 | 13 | 12 | 68.16 | 68.24 | 7.20 | 6.86 | 80.70 | 79.46 | -1.25 |
| 2022Q2 | Client 30 | 13 | 12 | 66.58 | 69.49 | 11.65 | 19.47 | 84.48 | 92.38 | +7.89 |
| 2022Q3 | Full | 13 | 12 | 52.25 | 52.00 | -4.73 | -4.45 | 59.32 | 58.34 | -0.97 |
| 2022Q3 | Client 14 | 13 | 12 | 97.93 | 98.11 | 17.95 | 17.50 | 119.88 | 119.65 | -0.23 |
| 2022Q3 | Client 18 excluding WH177 | 13 | 12 | 68.60 | 69.01 | -15.84 | -14.26 | 88.89 | 87.84 | -1.05 |
| 2022Q3 | Client 30 | 13 | 12 | 81.09 | 83.31 | 4.19 | 8.08 | 101.03 | 106.84 | +5.81 |
| 2022Q4 | Full | 8 | 7 | 56.48 | 56.42 | -7.31 | -6.43 | 63.79 | 62.84 | -0.95 |
| 2022Q4 | Client 14 | 8 | 7 | 128.68 | 127.86 | 52.18 | 50.49 | 180.86 | 178.35 | -2.51 |
| 2022Q4 | Client 18 excluding WH177 | 8 | 7 | 76.61 | 76.69 | -35.45 | -34.85 | 112.06 | 111.54 | -0.53 |
| 2022Q4 | Client 30 | 8 | 7 | 75.64 | 75.57 | -30.66 | -28.93 | 106.30 | 104.51 | -1.79 |
| 2023Q1 | Full | 1 (fewer than 3 origins) | 1 | 57.17 | 56.44 | -24.55 | -24.80 | 81.72 | 81.23 | -0.49 |
| 2023Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 101.67 | 101.20 | 14.27 | 9.00 | 115.94 | 110.19 | -5.75 |
| 2023Q1 | Client 18 excluding WH177 | 1 (fewer than 3 origins) | 1 | 76.81 | 76.01 | -37.90 | -32.08 | 114.71 | 108.09 | -6.62 |
| 2023Q1 | Client 30 | 1 (fewer than 3 origins) | 1 | 80.01 | 78.91 | -18.93 | -14.88 | 98.93 | 93.79 | -5.14 |

### Quarterly (old validation)

| Target quarter | Scope | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | Full | 1 (fewer than 3 origins) | 1 | 48.92 | 50.37 | 1.61 | 4.44 | 50.53 | 54.80 | +4.28 |
| 2022Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 64.83 | 64.80 | -24.23 | -27.66 | 89.07 | 92.46 | +3.39 |
| 2022Q1 | Client 18 excluding WH177 | 1 (fewer than 3 origins) | 1 | 75.58 | 76.48 | 15.95 | 14.07 | 91.53 | 90.55 | -0.98 |
| 2022Q1 | Client 30 | 1 (fewer than 3 origins) | 1 | 67.67 | 71.88 | 20.43 | 29.03 | 88.09 | 100.91 | +12.81 |
| 2022Q2 | Full | 2 (fewer than 3 origins) | 2 | 52.03 | 52.74 | -1.83 | -0.36 | 56.50 | 57.35 | +0.85 |
| 2022Q2 | Client 14 | 2 (fewer than 3 origins) | 2 | 70.02 | 69.66 | -20.50 | -22.19 | 90.52 | 91.86 | +1.33 |
| 2022Q2 | Client 18 excluding WH177 | 2 (fewer than 3 origins) | 2 | 79.41 | 79.51 | 18.10 | 16.16 | 105.63 | 101.78 | -3.85 |
| 2022Q2 | Client 30 | 2 (fewer than 3 origins) | 2 | 80.41 | 82.81 | 25.21 | 33.86 | 117.94 | 121.56 | +3.62 |
| 2022Q3 | Full | 2 (fewer than 3 origins) | 2 | 53.66 | 53.47 | -7.74 | -6.74 | 61.40 | 60.21 | -1.19 |
| 2022Q3 | Client 14 | 2 (fewer than 3 origins) | 2 | 87.67 | 88.48 | 3.90 | 4.64 | 117.06 | 118.27 | +1.22 |
| 2022Q3 | Client 18 excluding WH177 | 2 (fewer than 3 origins) | 2 | 73.23 | 73.07 | -17.33 | -15.79 | 90.56 | 88.85 | -1.71 |
| 2022Q3 | Client 30 | 2 (fewer than 3 origins) | 2 | 80.19 | 81.60 | -0.98 | 3.24 | 94.49 | 102.42 | +7.93 |
| 2022Q4 | Full | 2 (fewer than 3 origins) | 2 | 55.76 | 55.07 | -7.97 | -7.41 | 63.73 | 62.48 | -1.25 |
| 2022Q4 | Client 14 | 2 (fewer than 3 origins) | 2 | 123.74 | 123.94 | 45.32 | 45.61 | 169.05 | 169.55 | +0.50 |
| 2022Q4 | Client 18 excluding WH177 | 2 (fewer than 3 origins) | 2 | 84.69 | 84.72 | -27.63 | -27.37 | 112.31 | 112.09 | -0.22 |
| 2022Q4 | Client 30 | 2 (fewer than 3 origins) | 2 | 74.57 | 73.85 | -33.08 | -30.65 | 107.65 | 104.49 | -3.16 |
| 2023Q1 | Full | 1 (fewer than 3 origins) | 1 | 57.17 | 56.44 | -24.55 | -24.80 | 81.72 | 81.23 | -0.49 |
| 2023Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 101.67 | 101.20 | 14.27 | 9.00 | 115.94 | 110.19 | -5.75 |
| 2023Q1 | Client 18 excluding WH177 | 1 (fewer than 3 origins) | 1 | 76.81 | 76.01 | -37.90 | -32.08 | 114.71 | 108.09 | -6.62 |
| 2023Q1 | Client 30 | 1 (fewer than 3 origins) | 1 | 80.01 | 78.91 | -18.93 | -14.88 | 98.93 | 93.79 | -5.14 |

### Origin-level paired outcomes (full VN1)

| Split | Origins improved | Origins scored | Mean delta VN1 |
| --- | ---: | ---: | ---: |
| old validation (4 origins) | 3 | 4 | +0.11 |
| selection (29 origins) | 20 | 29 | -0.16 |

### Pre-registered gate

| Check | Result |
| --- | ---: |
| G1 full VN1 improves by at least 0.10 pp on selection | pass |
| G1 full VN1 improves by at least 0.10 pp on old validation | fail |
| G2 full VN1 on selection not worse (tolerance 0.005 pp) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (selection) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (old validation) | pass |
| G4 improvement of at least 0.10 pp without the 2021 origins (66 to 76 removed) | pass |
| G4 improvement of at least 0.10 pp without the 2022 origins (78 to 118 removed) | fail |
| G5 not applicable (not a calendar factor) | pass |
| G6 full MAE on selection does not worsen (tolerance 0.005 pp) | fail |
| Mechanism: modelled actual-zero share of absolute error falls on selection, Full (11.37% to 11.55%) | fail |

Deltas (After minus Before, pp): full VN1 -0.16 (selection), +0.11 (old validation); full MAE +0.07 (selection), +0.16 (old validation); other 45 clients -0.12 / -0.07; without 2021 origins -0.51; without 2022 origins +1.18.

All gated checks pass: no. Mechanism check passes: no.

Verdict: did not help (kill criterion: gate failure).
