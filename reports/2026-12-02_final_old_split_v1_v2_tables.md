### Control reproduction (V0 seed 0)

| Split | Published | Recomputed |
| --- | ---: | ---: |
| Full VN1, validation | 58.12 | 58.1201 |
| Full VN1, test | 52.14 | 52.1375 |

Reproduction within 0.01: yes.

Cross-kernel identity: the training sample hash of the V2 kernel control (E9.1 rows) equals the V1 kernel training sample hash for every seed and origin: yes.
V2 forecasts are composed as V1 forecasts with the Client 0 series replaced by the V2 kernel output, so every other series is identical to V1 by construction.

## Pair 1: V1 versus V0 (E9.1 fresh partial-horizon rows)

### validation (origins 79, 92, 105, 118): seed 0, Before = V0, After = V1 (percent)

Client 0 contributing origins: 2.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 VN1 | 58.12 | 57.23 | -0.89 |
| Full VN1 MAE | 51.63 | 51.24 | -0.39 |
| Full VN1 Bias | -5.65 | -5.99 | -0.34 |
| Client 0 (trusted labels, weeks >= 112) VN1 | 83.99 | 80.40 | -3.59 |
| Client 0 (trusted labels, weeks >= 112) MAE | 63.70 | 62.95 | -0.76 |
| Client 0 (trusted labels, weeks >= 112) Bias | 20.29 | 17.45 | -2.83 |
| Other 45 clients VN1 | 60.35 | 59.26 | -1.08 |
| Other 45 clients MAE | 50.79 | 50.46 | -0.33 |
| Other 45 clients Bias | -8.71 | -8.80 | -0.09 |
| Top 10 revenue share VN1 | 56.56 | 55.22 | -1.33 |
| Top 10 revenue share MAE | 50.70 | 50.40 | -0.30 |
| Top 10 revenue share Bias | -4.57 | -4.82 | -0.25 |
| Client 18 WH177 VN1 | 66.56 | 65.67 | -0.89 |
| Client 18 WH177 MAE | 48.85 | 49.01 | +0.16 |
| Client 18 WH177 Bias | -16.83 | -16.66 | +0.17 |
| Client 18 rest VN1 | 94.42 | 93.67 | -0.75 |
| Client 18 rest MAE | 72.56 | 72.52 | -0.03 |
| Client 18 rest Bias | -13.00 | -14.11 | -1.11 |
| Client 14 VN1 | 125.23 | 126.02 | +0.78 |
| Client 14 MAE | 93.33 | 93.59 | +0.26 |
| Client 14 Bias | 10.39 | 11.56 | +1.17 |
| Client 22 VN1 | 63.64 | 64.64 | +1.00 |
| Client 22 MAE | 39.08 | 39.19 | +0.11 |
| Client 22 Bias | -1.04 | -1.76 | -0.72 |
| Client 30 VN1 | 91.86 | 89.45 | -2.41 |
| Client 30 MAE | 70.81 | 71.02 | +0.21 |
| Client 30 Bias | -9.67 | -8.50 | +1.17 |

### validation (origins 79, 92, 105, 118): mean of seeds [0, 1, 2], per-seed deltas (After minus Before, pp) and their range

| Metric | Before (mean) | After (mean) | Delta (mean) | Delta per seed | Delta range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full VN1 VN1 | 57.98 | 57.16 | -0.82 | -0.89 / -1.19 / -0.38 | -1.19 to -0.38 |
| Full VN1 MAE | 51.56 | 51.34 | -0.22 | -0.39 / -0.29 / +0.03 | -0.39 to +0.03 |
| Full VN1 Bias | -5.61 | -5.82 | -0.21 | -0.34 / -0.09 / -0.20 | -0.34 to -0.09 |
| Client 0 (trusted labels, weeks >= 112) VN1 | 81.01 | 78.94 | -2.06 | -3.59 / +0.83 / -3.43 | -3.59 to +0.83 |
| Client 0 (trusted labels, weeks >= 112) MAE | 62.64 | 62.22 | -0.42 | -0.76 / +0.34 / -0.84 | -0.84 to +0.34 |
| Client 0 (trusted labels, weeks >= 112) Bias | 18.37 | 16.72 | -1.65 | -2.83 / +0.49 / -2.60 | -2.83 to +0.49 |
| Other 45 clients VN1 | 60.10 | 59.18 | -0.92 | -1.08 / -1.20 / -0.49 | -1.20 to -0.49 |
| Other 45 clients MAE | 50.81 | 50.63 | -0.17 | -0.33 / -0.30 / +0.11 | -0.33 to +0.11 |
| Other 45 clients Bias | -8.48 | -8.54 | -0.07 | -0.09 / -0.10 / -0.02 | -0.10 to -0.02 |
| Top 10 revenue share VN1 | 56.43 | 55.11 | -1.32 | -1.33 / -1.91 / -0.71 | -1.91 to -0.71 |
| Top 10 revenue share MAE | 50.65 | 50.51 | -0.14 | -0.30 / -0.24 / +0.12 | -0.30 to +0.12 |
| Top 10 revenue share Bias | -4.55 | -4.60 | -0.05 | -0.25 / +0.10 / +0.00 | -0.25 to +0.10 |
| Client 18 WH177 VN1 | 65.46 | 65.39 | -0.07 | -0.89 / +0.61 / +0.07 | -0.89 to +0.61 |
| Client 18 WH177 MAE | 48.82 | 49.32 | +0.50 | +0.16 / +1.18 / +0.15 | +0.15 to +1.18 |
| Client 18 WH177 Bias | -15.92 | -15.23 | +0.69 | +0.17 / +1.84 / +0.05 | +0.05 to +1.84 |
| Client 18 rest VN1 | 94.20 | 93.25 | -0.95 | -0.75 / -0.89 / -1.20 | -1.20 to -0.75 |
| Client 18 rest MAE | 72.40 | 72.51 | +0.11 | -0.03 / +0.03 / +0.35 | -0.03 to +0.35 |
| Client 18 rest Bias | -12.92 | -13.85 | -0.93 | -1.11 / -2.01 / +0.34 | -2.01 to +0.34 |
| Client 14 VN1 | 125.85 | 125.85 | -0.01 | +0.78 / -0.81 / +0.01 | -0.81 to +0.78 |
| Client 14 MAE | 93.42 | 93.51 | +0.08 | +0.26 / -0.22 / +0.22 | -0.22 to +0.26 |
| Client 14 Bias | 11.02 | 11.40 | +0.38 | +1.17 / -0.79 / +0.77 | -0.79 to +1.17 |
| Client 22 VN1 | 64.08 | 65.20 | +1.12 | +1.00 / -0.31 / +2.67 | -0.31 to +2.67 |
| Client 22 MAE | 39.34 | 39.50 | +0.16 | +0.11 / -0.73 / +1.10 | -0.73 to +1.10 |
| Client 22 Bias | -0.84 | -2.26 | -1.43 | -0.72 / -2.42 / -1.14 | -2.42 to -0.72 |
| Client 30 VN1 | 92.32 | 89.21 | -3.11 | -2.41 / -3.97 / -2.96 | -3.97 to -2.41 |
| Client 30 MAE | 70.85 | 70.40 | -0.45 | +0.21 / -0.89 / -0.67 | -0.89 to +0.21 |
| Client 30 Bias | -9.35 | -9.53 | -0.18 | +1.17 / -0.82 / -0.88 | -0.88 to +1.17 |

Full VN1 per seed: V0 58.12, 58.14, 57.69 (range 0.45); V1 57.23, 56.95, 57.31 (range 0.36).
Decision (rule of section 5 of the pre-registration, threshold 0.3 pp): mean delta -0.82 pp, verdict **helped**.

### validation (origins 79, 92, 105, 118): full VN1 per origin, seed 0

| Origin | Date | Before | After | After minus Before |
| --- | ---: | ---: | ---: | ---: |
| 79 | 2022-01-10 | 51.33 | 50.18 | -1.15 |
| 92 | 2022-04-11 | 52.76 | 50.29 | -2.47 |
| 105 | 2022-07-11 | 57.99 | 57.80 | -0.19 |
| 118 | 2022-10-10 | 70.40 | 70.65 | +0.25 |

### validation (origins 79, 92, 105, 118): top 10 revenue-share clients (shares from weeks up to 130), mean of seeds

| Client | Share | VN1 Before | VN1 After | Delta | Bias Before | Bias After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0 | 32.0% | 81.01 | 78.94 | -2.06 | 18.37 | 16.72 |
| Client 18 | 13.3% | 70.24 | 69.32 | -0.92 | -15.47 | -15.04 |
| Client 41 | 8.5% | 35.93 | 35.77 | -0.16 | -1.92 | -1.20 |
| Client 14 | 6.8% | 125.85 | 125.85 | -0.01 | 11.02 | 11.40 |
| Client 38 | 5.7% | 43.16 | 40.63 | -2.53 | -16.27 | -14.56 |
| Client 22 | 5.6% | 64.08 | 65.20 | +1.12 | -0.84 | -2.26 |
| Client 30 | 5.3% | 92.32 | 89.21 | -3.11 | -9.35 | -9.53 |
| Client 42 | 3.7% | 56.29 | 56.13 | -0.16 | -5.65 | -5.92 |
| Client 5 | 3.2% | 67.81 | 69.23 | +1.41 | -8.94 | -11.03 |
| Client 16 | 2.3% | 98.73 | 92.19 | -6.54 | 12.33 | 8.50 |

### validation (origins 79, 92, 105, 118): by horizon bucket, mean of seeds

Slice VN1 is comparable between Before and After of the same slice only.

| Scope | Bucket | bias B | bias A | MAE B | MAE A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full VN1 | h1-3 | -2.87 | -2.75 | 42.41 | 41.82 | 48.26 | 46.10 | -2.16 |
| Full VN1 | h4-6 | -4.40 | -4.95 | 48.48 | 48.11 | 53.31 | 53.06 | -0.25 |
| Full VN1 | h7-9 | -7.25 | -7.77 | 53.99 | 53.92 | 62.21 | 61.69 | -0.51 |
| Full VN1 | h10-13 | -6.06 | -6.03 | 57.74 | 57.72 | 64.21 | 63.84 | -0.37 |
| Client 0 (trusted labels, weeks >= 112) | h1-3 | 45.45 | 41.30 | 65.62 | 61.96 | 111.07 | 103.26 | -7.81 |
| Client 0 (trusted labels, weeks >= 112) | h4-6 | 4.35 | 3.79 | 67.84 | 67.59 | 72.19 | 71.39 | -0.80 |
| Client 0 (trusted labels, weeks >= 112) | h7-9 | 25.41 | 24.04 | 64.85 | 64.85 | 90.26 | 88.89 | -1.36 |
| Client 0 (trusted labels, weeks >= 112) | h10-13 | 17.02 | 15.08 | 59.21 | 58.66 | 76.22 | 73.74 | -2.49 |
| Other 45 clients | h1-3 | -5.83 | -5.50 | 41.15 | 40.74 | 48.58 | 46.93 | -1.65 |
| Other 45 clients | h4-6 | -5.18 | -5.70 | 47.26 | 46.88 | 52.86 | 52.58 | -0.28 |
| Other 45 clients | h7-9 | -10.87 | -11.30 | 53.21 | 53.14 | 65.04 | 64.44 | -0.60 |
| Other 45 clients | h10-13 | -9.06 | -8.82 | 57.70 | 57.72 | 67.18 | 66.64 | -0.54 |
| Top 10 revenue share | h1-3 | -2.46 | -2.02 | 42.66 | 42.10 | 49.82 | 46.98 | -2.85 |
| Top 10 revenue share | h4-6 | -3.18 | -3.50 | 47.80 | 47.48 | 52.03 | 51.27 | -0.76 |
| Top 10 revenue share | h7-9 | -6.10 | -6.57 | 52.62 | 52.58 | 60.71 | 60.36 | -0.35 |
| Top 10 revenue share | h10-13 | -4.74 | -4.61 | 56.20 | 56.33 | 63.33 | 62.87 | -0.46 |

### validation (origins 79, 92, 105, 118): by target calendar quarter, mean of seeds

Weeks are labelled by their Monday. Weekly errors are aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE + |quarterly bias|, averaged over contributing origins. Partial origins have a horizon that crosses a quarter boundary (counted among origins touching the quarter).

| Target quarter | Scope | Contributing origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | Full VN1 | 1 (fewer than 3 origins) | 1 | 49.19 | 48.82 | 1.55 | -0.72 | 50.74 | 49.53 | -1.21 |
| 2022Q1 | Other 45 clients | 1 (fewer than 3 origins) | 1 | 49.19 | 48.82 | 1.55 | -0.72 | 50.74 | 49.53 | -1.21 |
| 2022Q2 | Full VN1 | 2 (fewer than 3 origins) | 2 | 52.15 | 52.08 | -1.61 | -0.91 | 56.49 | 55.23 | -1.25 |
| 2022Q2 | Other 45 clients | 2 (fewer than 3 origins) | 2 | 52.15 | 52.08 | -1.61 | -0.91 | 56.49 | 55.23 | -1.25 |
| 2022Q3 | Full VN1 | 2 (fewer than 3 origins) | 2 | 53.44 | 53.17 | -7.89 | -7.33 | 61.34 | 60.50 | -0.84 |
| 2022Q3 | Client 0 (trusted labels, weeks >= 112) | 1 (fewer than 3 origins) | 2 | 65.33 | 65.67 | 22.95 | 21.87 | 88.28 | 87.54 | -0.74 |
| 2022Q3 | Other 45 clients | 2 (fewer than 3 origins) | 2 | 52.56 | 52.26 | -9.85 | -9.20 | 62.41 | 61.46 | -0.95 |
| 2022Q4 | Full VN1 | 2 (fewer than 3 origins) | 2 | 55.49 | 55.49 | -8.30 | -8.82 | 63.79 | 64.31 | +0.52 |
| 2022Q4 | Client 0 (trusted labels, weeks >= 112) | 2 (fewer than 3 origins) | 2 | 55.32 | 54.84 | 7.73 | 5.82 | 68.99 | 68.09 | -0.90 |
| 2022Q4 | Other 45 clients | 2 (fewer than 3 origins) | 2 | 56.42 | 56.53 | -12.15 | -12.21 | 68.57 | 68.74 | +0.18 |
| 2023Q1 | Full VN1 | 1 (fewer than 3 origins) | 1 | 56.84 | 56.62 | -24.76 | -24.49 | 81.60 | 81.11 | -0.49 |
| 2023Q1 | Client 0 (trusted labels, weeks >= 112) | 1 (fewer than 3 origins) | 1 | 46.32 | 46.42 | 1.79 | 1.80 | 48.11 | 48.22 | +0.11 |
| 2023Q1 | Other 45 clients | 1 (fewer than 3 origins) | 1 | 59.46 | 59.16 | -31.36 | -31.02 | 90.81 | 90.17 | -0.64 |
### test (origins 131, 144, 157, 170): seed 0, Before = V0, After = V1 (percent)

Client 0 contributing origins: 4.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 VN1 | 52.14 | 50.97 | -1.16 |
| Full VN1 MAE | 48.61 | 48.65 | +0.04 |
| Full VN1 Bias | 0.48 | 0.86 | +0.38 |
| Client 0 (trusted labels, weeks >= 112) VN1 | 51.10 | 49.17 | -1.93 |
| Client 0 (trusted labels, weeks >= 112) MAE | 45.98 | 46.57 | +0.59 |
| Client 0 (trusted labels, weeks >= 112) Bias | -2.60 | 0.28 | +2.88 |
| Other 45 clients VN1 | 52.89 | 52.60 | -0.28 |
| Other 45 clients MAE | 49.29 | 49.16 | -0.13 |
| Other 45 clients Bias | 1.29 | 0.93 | -0.35 |
| Top 10 revenue share VN1 | 50.74 | 49.63 | -1.12 |
| Top 10 revenue share MAE | 46.92 | 47.17 | +0.24 |
| Top 10 revenue share Bias | 1.70 | 2.46 | +0.76 |
| Client 18 WH177 VN1 | 126.82 | 128.27 | +1.45 |
| Client 18 WH177 MAE | 88.12 | 87.58 | -0.53 |
| Client 18 WH177 Bias | 29.77 | 27.74 | -2.04 |
| Client 18 rest VN1 | 83.27 | 82.61 | -0.66 |
| Client 18 rest MAE | 72.89 | 72.81 | -0.09 |
| Client 18 rest Bias | -10.38 | -9.80 | +0.57 |
| Client 14 VN1 | 135.04 | 139.11 | +4.08 |
| Client 14 MAE | 111.75 | 112.09 | +0.34 |
| Client 14 Bias | 9.72 | 11.89 | +2.17 |
| Client 22 VN1 | 37.41 | 39.69 | +2.28 |
| Client 22 MAE | 32.44 | 32.54 | +0.10 |
| Client 22 Bias | 4.07 | 4.40 | +0.34 |
| Client 30 VN1 | 90.74 | 89.98 | -0.76 |
| Client 30 MAE | 73.49 | 72.20 | -1.29 |
| Client 30 Bias | -3.41 | -4.88 | -1.47 |

### test (origins 131, 144, 157, 170): mean of seeds [0, 1, 2], per-seed deltas (After minus Before, pp) and their range

| Metric | Before (mean) | After (mean) | Delta (mean) | Delta per seed | Delta range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full VN1 VN1 | 52.73 | 51.33 | -1.40 | -1.16 / -1.28 / -1.76 | -1.76 to -1.16 |
| Full VN1 MAE | 48.79 | 48.78 | -0.01 | +0.04 / -0.09 / +0.02 | -0.09 to +0.04 |
| Full VN1 Bias | 0.99 | 1.33 | +0.34 | +0.38 / +0.32 / +0.30 | +0.30 to +0.38 |
| Client 0 (trusted labels, weeks >= 112) VN1 | 51.90 | 50.27 | -1.63 | -1.93 / -2.71 / -0.24 | -2.71 to -0.24 |
| Client 0 (trusted labels, weeks >= 112) MAE | 46.57 | 47.43 | +0.86 | +0.59 / +0.44 / +1.55 | +0.44 to +1.55 |
| Client 0 (trusted labels, weeks >= 112) Bias | -1.12 | 1.68 | +2.80 | +2.88 / +1.80 / +3.73 | +1.80 to +3.73 |
| Other 45 clients VN1 | 53.12 | 52.62 | -0.51 | -0.28 / +0.03 / -1.27 | -1.27 to +0.03 |
| Other 45 clients MAE | 49.38 | 49.11 | -0.27 | -0.13 / -0.25 / -0.42 | -0.42 to -0.13 |
| Other 45 clients Bias | 1.56 | 1.17 | -0.39 | -0.35 / -0.14 / -0.67 | -0.67 to -0.14 |
| Top 10 revenue share VN1 | 51.43 | 50.14 | -1.29 | -1.12 / -1.59 / -1.16 | -1.59 to -1.12 |
| Top 10 revenue share MAE | 47.12 | 47.30 | +0.18 | +0.24 / -0.04 / +0.35 | -0.04 to +0.35 |
| Top 10 revenue share Bias | 2.22 | 2.84 | +0.62 | +0.76 / +0.37 / +0.72 | +0.37 to +0.76 |
| Client 18 WH177 VN1 | 128.14 | 124.40 | -3.74 | +1.45 / -6.93 / -5.74 | -6.93 to +1.45 |
| Client 18 WH177 MAE | 88.65 | 86.51 | -2.14 | -0.53 / -3.45 / -2.44 | -3.45 to -0.53 |
| Client 18 WH177 Bias | 29.23 | 26.33 | -2.91 | -2.04 / -2.77 / -3.91 | -3.91 to -2.04 |
| Client 18 rest VN1 | 84.18 | 82.78 | -1.41 | -0.66 / +0.02 / -3.59 | -3.59 to +0.02 |
| Client 18 rest MAE | 73.09 | 73.31 | +0.22 | -0.09 / +0.49 / +0.25 | -0.09 to +0.49 |
| Client 18 rest Bias | -10.45 | -9.45 | +1.01 | +0.57 / +0.53 / +1.91 | +0.53 to +1.91 |
| Client 14 VN1 | 133.88 | 134.81 | +0.93 | +4.08 / -1.42 / +0.12 | -1.42 to +4.08 |
| Client 14 MAE | 111.15 | 110.79 | -0.37 | +0.34 / -0.70 / -0.74 | -0.74 to +0.34 |
| Client 14 Bias | 8.48 | 7.75 | -0.72 | +2.17 / -2.50 / -1.83 | -2.50 to +2.17 |
| Client 22 VN1 | 38.22 | 40.07 | +1.86 | +2.28 / +1.46 / +1.83 | +1.46 to +2.28 |
| Client 22 MAE | 32.39 | 32.82 | +0.42 | +0.10 / +0.33 / +0.83 | +0.10 to +0.83 |
| Client 22 Bias | 4.60 | 4.74 | +0.14 | +0.34 / +0.19 / -0.12 | -0.12 to +0.34 |
| Client 30 VN1 | 90.67 | 89.72 | -0.95 | -0.76 / +1.06 / -3.14 | -3.14 to +1.06 |
| Client 30 MAE | 73.75 | 72.27 | -1.48 | -1.29 / -0.79 / -2.35 | -2.35 to -0.79 |
| Client 30 Bias | -2.41 | -4.87 | -2.45 | -1.47 / -2.06 / -3.84 | -3.84 to -1.47 |

Full VN1 per seed: V0 52.14, 52.62, 53.44 (range 1.30); V1 50.97, 51.35, 51.67 (range 0.70).
Decision (rule of section 5 of the pre-registration, threshold 0.3 pp): mean delta -1.40 pp, verdict **helped**.

### test (origins 131, 144, 157, 170): full VN1 per origin, seed 0

| Origin | Date | Before | After | After minus Before |
| --- | ---: | ---: | ---: | ---: |
| 131 | 2023-01-09 | 53.15 | 52.18 | -0.97 |
| 144 | 2023-04-10 | 46.77 | 46.71 | -0.06 |
| 157 | 2023-07-10 | 51.67 | 48.83 | -2.84 |
| 170 | 2023-10-09 | 56.96 | 56.16 | -0.80 |

### test (origins 131, 144, 157, 170): top 10 revenue-share clients (shares from weeks up to 130), mean of seeds

| Client | Share | VN1 Before | VN1 After | Delta | Bias Before | Bias After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0 | 32.0% | 51.90 | 50.27 | -1.63 | -1.12 | 1.68 |
| Client 18 | 13.3% | 105.17 | 102.55 | -2.62 | 14.49 | 12.69 |
| Client 41 | 8.5% | 37.34 | 40.42 | +3.07 | 0.24 | 2.66 |
| Client 14 | 6.8% | 133.88 | 134.81 | +0.93 | 8.48 | 7.75 |
| Client 38 | 5.7% | 34.49 | 34.08 | -0.41 | 4.04 | 2.43 |
| Client 22 | 5.6% | 38.22 | 40.07 | +1.86 | 4.60 | 4.74 |
| Client 30 | 5.3% | 90.67 | 89.72 | -0.95 | -2.41 | -4.87 |
| Client 42 | 3.7% | 57.67 | 58.57 | +0.90 | 8.11 | 8.02 |
| Client 5 | 3.2% | 61.53 | 62.58 | +1.05 | -12.43 | -12.60 |
| Client 16 | 2.3% | 59.09 | 60.45 | +1.35 | -5.64 | -5.69 |

### test (origins 131, 144, 157, 170): by horizon bucket, mean of seeds

Slice VN1 is comparable between Before and After of the same slice only.

| Scope | Bucket | bias B | bias A | MAE B | MAE A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full VN1 | h1-3 | -0.30 | -0.06 | 40.49 | 40.45 | 47.76 | 47.18 | -0.58 |
| Full VN1 | h4-6 | 0.89 | 1.51 | 45.01 | 45.37 | 46.47 | 47.08 | +0.60 |
| Full VN1 | h7-9 | -0.94 | -0.56 | 50.40 | 50.23 | 55.21 | 53.17 | -2.04 |
| Full VN1 | h10-13 | 3.68 | 3.82 | 56.34 | 56.19 | 62.33 | 61.68 | -0.65 |
| Client 0 (trusted labels, weeks >= 112) | h1-3 | 4.99 | 7.76 | 50.77 | 52.60 | 70.64 | 70.63 | -0.00 |
| Client 0 (trusted labels, weeks >= 112) | h4-6 | 0.12 | 4.45 | 45.12 | 47.50 | 51.53 | 60.90 | +9.37 |
| Client 0 (trusted labels, weeks >= 112) | h7-9 | -4.14 | -1.15 | 45.87 | 45.78 | 57.77 | 54.99 | -2.78 |
| Client 0 (trusted labels, weeks >= 112) | h10-13 | 0.77 | 2.24 | 44.94 | 44.53 | 57.52 | 51.89 | -5.62 |
| Other 45 clients | h1-3 | -1.04 | -1.58 | 37.99 | 37.37 | 42.47 | 41.63 | -0.84 |
| Other 45 clients | h4-6 | 1.38 | 1.07 | 44.69 | 44.55 | 47.52 | 47.42 | -0.10 |
| Other 45 clients | h7-9 | 0.35 | -0.05 | 51.42 | 51.22 | 54.21 | 53.02 | -1.18 |
| Other 45 clients | h10-13 | 4.70 | 4.35 | 59.33 | 59.19 | 64.22 | 64.21 | -0.01 |
| Top 10 revenue share | h1-3 | 0.55 | 0.91 | 39.95 | 40.14 | 49.00 | 48.54 | -0.45 |
| Top 10 revenue share | h4-6 | 1.37 | 2.37 | 43.34 | 44.04 | 45.01 | 47.65 | +2.64 |
| Top 10 revenue share | h7-9 | -0.30 | 0.42 | 48.13 | 48.08 | 53.44 | 51.20 | -2.24 |
| Top 10 revenue share | h10-13 | 6.39 | 6.78 | 54.25 | 54.20 | 60.86 | 61.81 | +0.96 |

### test (origins 131, 144, 157, 170): by target calendar quarter, mean of seeds

Weeks are labelled by their Monday. Weekly errors are aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE + |quarterly bias|, averaged over contributing origins. Partial origins have a horizon that crosses a quarter boundary (counted among origins touching the quarter).

| Target quarter | Scope | Contributing origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023Q1 | Full VN1 | 1 (fewer than 3 origins) | 1 | 48.98 | 49.14 | 2.28 | 2.64 | 51.26 | 51.78 | +0.51 |
| 2023Q1 | Client 0 (trusted labels, weeks >= 112) | 1 (fewer than 3 origins) | 1 | 50.11 | 48.61 | 5.36 | 1.73 | 55.47 | 50.34 | -5.13 |
| 2023Q1 | Other 45 clients | 1 (fewer than 3 origins) | 1 | 48.67 | 49.28 | 1.44 | 2.89 | 50.11 | 52.17 | +2.06 |
| 2023Q2 | Full VN1 | 2 (fewer than 3 origins) | 2 | 51.89 | 51.74 | 4.04 | 3.33 | 55.93 | 55.21 | -0.72 |
| 2023Q2 | Client 0 (trusted labels, weeks >= 112) | 2 (fewer than 3 origins) | 2 | 39.07 | 39.23 | 0.31 | -0.55 | 41.51 | 45.00 | +3.50 |
| 2023Q2 | Other 45 clients | 2 (fewer than 3 origins) | 2 | 56.14 | 55.94 | 5.29 | 4.82 | 61.42 | 61.86 | +0.44 |
| 2023Q3 | Full VN1 | 2 (fewer than 3 origins) | 2 | 48.54 | 48.41 | -5.46 | -4.23 | 54.00 | 52.64 | -1.37 |
| 2023Q3 | Client 0 (trusted labels, weeks >= 112) | 2 (fewer than 3 origins) | 2 | 41.40 | 43.97 | -17.00 | -8.51 | 58.40 | 54.88 | -3.52 |
| 2023Q3 | Other 45 clients | 2 (fewer than 3 origins) | 2 | 50.94 | 49.99 | -1.72 | -2.69 | 54.14 | 52.67 | -1.47 |
| 2023Q4 | Full VN1 | 2 (fewer than 3 origins) | 2 | 51.85 | 51.70 | 4.58 | 4.74 | 56.43 | 56.45 | +0.01 |
| 2023Q4 | Client 0 (trusted labels, weeks >= 112) | 2 (fewer than 3 origins) | 2 | 44.87 | 45.26 | 5.97 | 9.22 | 52.05 | 58.07 | +6.02 |
| 2023Q4 | Other 45 clients | 2 (fewer than 3 origins) | 2 | 53.57 | 53.29 | 4.24 | 3.64 | 57.81 | 56.93 | -0.88 |
| 2024Q1 | Full VN1 | 1 (fewer than 3 origins) | 1 | 63.25 | 63.93 | 26.59 | 27.75 | 89.84 | 91.68 | +1.84 |
| 2024Q1 | Client 0 (trusted labels, weeks >= 112) | 1 (fewer than 3 origins) | 1 | 49.74 | 53.05 | 31.76 | 38.72 | 81.49 | 91.77 | +10.28 |
| 2024Q1 | Other 45 clients | 1 (fewer than 3 origins) | 1 | 66.25 | 66.34 | 25.44 | 25.32 | 91.69 | 91.66 | -0.03 |

## Pair 2: V2 versus V1 (E12 Client 0 trusted-label rows, exploratory)

### validation (origins 79, 92, 105, 118): seed 0, Before = V1, After = V2 (percent)

Client 0 contributing origins: 2.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 VN1 | 57.23 | 57.46 | +0.23 |
| Full VN1 MAE | 51.24 | 50.92 | -0.32 |
| Full VN1 Bias | -5.99 | -6.54 | -0.55 |
| Client 0 (trusted labels, weeks >= 112) VN1 | 80.40 | 69.17 | -11.23 |
| Client 0 (trusted labels, weeks >= 112) MAE | 62.95 | 58.88 | -4.07 |
| Client 0 (trusted labels, weeks >= 112) Bias | 17.45 | 10.30 | -7.16 |
| Other 45 clients VN1 | 59.26 | 59.26 | +0.00 |
| Other 45 clients MAE | 50.46 | 50.46 | +0.00 |
| Other 45 clients Bias | -8.80 | -8.80 | +0.00 |
| Top 10 revenue share VN1 | 55.22 | 55.52 | +0.30 |
| Top 10 revenue share MAE | 50.40 | 50.00 | -0.40 |
| Top 10 revenue share Bias | -4.82 | -5.51 | -0.69 |
| Client 18 WH177 VN1 | 65.67 | 65.67 | +0.00 |
| Client 18 WH177 MAE | 49.01 | 49.01 | +0.00 |
| Client 18 WH177 Bias | -16.66 | -16.66 | +0.00 |
| Client 18 rest VN1 | 93.67 | 93.67 | +0.00 |
| Client 18 rest MAE | 72.52 | 72.52 | +0.00 |
| Client 18 rest Bias | -14.11 | -14.11 | +0.00 |
| Client 14 VN1 | 126.02 | 126.02 | +0.00 |
| Client 14 MAE | 93.59 | 93.59 | +0.00 |
| Client 14 Bias | 11.56 | 11.56 | +0.00 |
| Client 22 VN1 | 64.64 | 64.64 | +0.00 |
| Client 22 MAE | 39.19 | 39.19 | +0.00 |
| Client 22 Bias | -1.76 | -1.76 | +0.00 |
| Client 30 VN1 | 89.45 | 89.45 | +0.00 |
| Client 30 MAE | 71.02 | 71.02 | +0.00 |
| Client 30 Bias | -8.50 | -8.50 | +0.00 |

### validation (origins 79, 92, 105, 118): mean of seeds [0, 1, 2], per-seed deltas (After minus Before, pp) and their range

| Metric | Before (mean) | After (mean) | Delta (mean) | Delta per seed | Delta range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full VN1 VN1 | 57.16 | 57.42 | +0.26 | +0.23 / +0.35 / +0.18 | +0.18 to +0.35 |
| Full VN1 MAE | 51.34 | 51.11 | -0.24 | -0.32 / -0.28 / -0.12 | -0.32 to -0.12 |
| Full VN1 Bias | -5.82 | -6.31 | -0.49 | -0.55 / -0.63 / -0.30 | -0.63 to -0.30 |
| Client 0 (trusted labels, weeks >= 112) VN1 | 78.94 | 69.78 | -9.16 | -11.23 / -11.68 / -4.56 | -11.68 to -4.56 |
| Client 0 (trusted labels, weeks >= 112) MAE | 62.22 | 59.24 | -2.98 | -4.07 / -3.60 / -1.25 | -4.07 to -1.25 |
| Client 0 (trusted labels, weeks >= 112) Bias | 16.72 | 10.54 | -6.18 | -7.16 / -8.08 / -3.30 | -8.08 to -3.30 |
| Other 45 clients VN1 | 59.18 | 59.18 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Other 45 clients MAE | 50.63 | 50.63 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Other 45 clients Bias | -8.54 | -8.54 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Top 10 revenue share VN1 | 55.11 | 55.43 | +0.32 | +0.30 / +0.44 / +0.23 | +0.23 to +0.44 |
| Top 10 revenue share MAE | 50.51 | 50.21 | -0.30 | -0.40 / -0.35 / -0.14 | -0.40 to -0.14 |
| Top 10 revenue share Bias | -4.60 | -5.22 | -0.62 | -0.69 / -0.80 / -0.37 | -0.80 to -0.37 |
| Client 18 WH177 VN1 | 65.39 | 65.39 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 18 WH177 MAE | 49.32 | 49.32 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 18 WH177 Bias | -15.23 | -15.23 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 18 rest VN1 | 93.25 | 93.25 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 18 rest MAE | 72.51 | 72.51 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 18 rest Bias | -13.85 | -13.85 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 14 VN1 | 125.85 | 125.85 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 14 MAE | 93.51 | 93.51 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 14 Bias | 11.40 | 11.40 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 22 VN1 | 65.20 | 65.20 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 22 MAE | 39.50 | 39.50 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 22 Bias | -2.26 | -2.26 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 30 VN1 | 89.21 | 89.21 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 30 MAE | 70.40 | 70.40 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 30 Bias | -9.53 | -9.53 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |

Full VN1 per seed: V1 57.23, 56.95, 57.31 (range 0.36); V2 57.46, 57.30, 57.49 (range 0.19).
Decision (rule of section 5 of the pre-registration, threshold 0.3 pp): mean delta +0.26 pp, verdict **no conclusion (within seed noise or mixed signs)**.

### validation (origins 79, 92, 105, 118): full VN1 per origin, seed 0

| Origin | Date | Before | After | After minus Before |
| --- | ---: | ---: | ---: | ---: |
| 79 | 2022-01-10 | 50.18 | 50.18 | +0.00 |
| 92 | 2022-04-11 | 50.29 | 50.29 | +0.00 |
| 105 | 2022-07-11 | 57.80 | 58.47 | +0.67 |
| 118 | 2022-10-10 | 70.65 | 70.92 | +0.27 |

### validation (origins 79, 92, 105, 118): top 10 revenue-share clients (shares from weeks up to 130), mean of seeds

| Client | Share | VN1 Before | VN1 After | Delta | Bias Before | Bias After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0 | 32.0% | 78.94 | 69.78 | -9.16 | 16.72 | 10.54 |
| Client 18 | 13.3% | 69.32 | 69.32 | +0.00 | -15.04 | -15.04 |
| Client 41 | 8.5% | 35.77 | 35.77 | +0.00 | -1.20 | -1.20 |
| Client 14 | 6.8% | 125.85 | 125.85 | +0.00 | 11.40 | 11.40 |
| Client 38 | 5.7% | 40.63 | 40.63 | +0.00 | -14.56 | -14.56 |
| Client 22 | 5.6% | 65.20 | 65.20 | +0.00 | -2.26 | -2.26 |
| Client 30 | 5.3% | 89.21 | 89.21 | +0.00 | -9.53 | -9.53 |
| Client 42 | 3.7% | 56.13 | 56.13 | +0.00 | -5.92 | -5.92 |
| Client 5 | 3.2% | 69.23 | 69.23 | +0.00 | -11.03 | -11.03 |
| Client 16 | 2.3% | 92.19 | 92.19 | +0.00 | 8.50 | 8.50 |

### validation (origins 79, 92, 105, 118): by horizon bucket, mean of seeds

Slice VN1 is comparable between Before and After of the same slice only.

| Scope | Bucket | bias B | bias A | MAE B | MAE A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full VN1 | h1-3 | -2.75 | -2.77 | 41.82 | 41.81 | 46.10 | 46.07 | -0.03 |
| Full VN1 | h4-6 | -4.95 | -5.53 | 48.11 | 47.83 | 53.06 | 53.37 | +0.31 |
| Full VN1 | h7-9 | -7.77 | -8.43 | 53.92 | 53.62 | 61.69 | 62.06 | +0.36 |
| Full VN1 | h10-13 | -6.03 | -6.62 | 57.72 | 57.42 | 63.84 | 64.13 | +0.28 |
| Client 0 (trusted labels, weeks >= 112) | h1-3 | 41.30 | 41.00 | 61.96 | 61.71 | 103.26 | 102.72 | -0.54 |
| Client 0 (trusted labels, weeks >= 112) | h4-6 | 3.79 | -4.42 | 67.59 | 63.73 | 71.39 | 68.15 | -3.23 |
| Client 0 (trusted labels, weeks >= 112) | h7-9 | 24.04 | 16.02 | 64.85 | 61.22 | 88.89 | 77.23 | -11.66 |
| Client 0 (trusted labels, weeks >= 112) | h10-13 | 15.08 | 10.34 | 58.66 | 56.05 | 73.74 | 67.43 | -6.31 |
| Other 45 clients | h1-3 | -5.50 | -5.50 | 40.74 | 40.74 | 46.93 | 46.93 | +0.00 |
| Other 45 clients | h4-6 | -5.70 | -5.70 | 46.88 | 46.88 | 52.58 | 52.58 | +0.00 |
| Other 45 clients | h7-9 | -11.30 | -11.30 | 53.14 | 53.14 | 64.44 | 64.44 | +0.00 |
| Other 45 clients | h10-13 | -8.82 | -8.82 | 57.72 | 57.72 | 66.64 | 66.64 | +0.00 |
| Top 10 revenue share | h1-3 | -2.02 | -2.04 | 42.10 | 42.09 | 46.98 | 46.94 | -0.04 |
| Top 10 revenue share | h4-6 | -3.50 | -4.24 | 47.48 | 47.13 | 51.27 | 51.37 | +0.10 |
| Top 10 revenue share | h7-9 | -6.57 | -7.41 | 52.58 | 52.20 | 60.36 | 59.74 | -0.62 |
| Top 10 revenue share | h10-13 | -4.61 | -5.33 | 56.33 | 55.95 | 62.87 | 62.21 | -0.66 |

### validation (origins 79, 92, 105, 118): by target calendar quarter, mean of seeds

Weeks are labelled by their Monday. Weekly errors are aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE + |quarterly bias|, averaged over contributing origins. Partial origins have a horizon that crosses a quarter boundary (counted among origins touching the quarter).

| Target quarter | Scope | Contributing origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | Full VN1 | 1 (fewer than 3 origins) | 1 | 48.82 | 48.82 | -0.72 | -0.72 | 49.53 | 49.53 | +0.00 |
| 2022Q1 | Other 45 clients | 1 (fewer than 3 origins) | 1 | 48.82 | 48.82 | -0.72 | -0.72 | 49.53 | 49.53 | +0.00 |
| 2022Q2 | Full VN1 | 2 (fewer than 3 origins) | 2 | 52.08 | 52.08 | -0.91 | -0.91 | 55.23 | 55.23 | +0.00 |
| 2022Q2 | Other 45 clients | 2 (fewer than 3 origins) | 2 | 52.08 | 52.08 | -0.91 | -0.91 | 55.23 | 55.23 | +0.00 |
| 2022Q3 | Full VN1 | 2 (fewer than 3 origins) | 2 | 53.17 | 52.88 | -7.33 | -7.85 | 60.50 | 60.74 | +0.24 |
| 2022Q3 | Client 0 (trusted labels, weeks >= 112) | 1 (fewer than 3 origins) | 2 | 65.67 | 60.96 | 21.87 | 13.21 | 87.54 | 74.18 | -13.37 |
| 2022Q3 | Other 45 clients | 2 (fewer than 3 origins) | 2 | 52.26 | 52.26 | -9.20 | -9.20 | 61.46 | 61.46 | +0.00 |
| 2022Q4 | Full VN1 | 2 (fewer than 3 origins) | 2 | 55.49 | 55.18 | -8.82 | -10.10 | 64.31 | 65.28 | +0.97 |
| 2022Q4 | Client 0 (trusted labels, weeks >= 112) | 2 (fewer than 3 origins) | 2 | 54.84 | 53.46 | 5.82 | 0.89 | 68.09 | 67.22 | -0.86 |
| 2022Q4 | Other 45 clients | 2 (fewer than 3 origins) | 2 | 56.53 | 56.53 | -12.21 | -12.21 | 68.74 | 68.74 | +0.00 |
| 2023Q1 | Full VN1 | 1 (fewer than 3 origins) | 1 | 56.62 | 56.28 | -24.49 | -25.24 | 81.11 | 81.52 | +0.41 |
| 2023Q1 | Client 0 (trusted labels, weeks >= 112) | 1 (fewer than 3 origins) | 1 | 46.42 | 44.70 | 1.80 | -1.98 | 48.22 | 46.68 | -1.55 |
| 2023Q1 | Other 45 clients | 1 (fewer than 3 origins) | 1 | 59.16 | 59.16 | -31.02 | -31.02 | 90.17 | 90.17 | +0.00 |
### test (origins 131, 144, 157, 170): seed 0, Before = V1, After = V2 (percent)

Client 0 contributing origins: 4.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 VN1 | 50.97 | 50.92 | -0.05 |
| Full VN1 MAE | 48.65 | 48.56 | -0.09 |
| Full VN1 Bias | 0.86 | 0.35 | -0.50 |
| Client 0 (trusted labels, weeks >= 112) VN1 | 49.17 | 48.58 | -0.58 |
| Client 0 (trusted labels, weeks >= 112) MAE | 46.57 | 46.14 | -0.44 |
| Client 0 (trusted labels, weeks >= 112) Bias | 0.28 | -2.05 | -2.33 |
| Other 45 clients VN1 | 52.60 | 52.60 | +0.00 |
| Other 45 clients MAE | 49.16 | 49.16 | +0.00 |
| Other 45 clients Bias | 0.93 | 0.93 | +0.00 |
| Top 10 revenue share VN1 | 49.63 | 48.92 | -0.71 |
| Top 10 revenue share MAE | 47.17 | 47.04 | -0.13 |
| Top 10 revenue share Bias | 2.46 | 1.79 | -0.67 |
| Client 18 WH177 VN1 | 128.27 | 128.27 | +0.00 |
| Client 18 WH177 MAE | 87.58 | 87.58 | +0.00 |
| Client 18 WH177 Bias | 27.74 | 27.74 | +0.00 |
| Client 18 rest VN1 | 82.61 | 82.61 | +0.00 |
| Client 18 rest MAE | 72.81 | 72.81 | +0.00 |
| Client 18 rest Bias | -9.80 | -9.80 | +0.00 |
| Client 14 VN1 | 139.11 | 139.11 | +0.00 |
| Client 14 MAE | 112.09 | 112.09 | +0.00 |
| Client 14 Bias | 11.89 | 11.89 | +0.00 |
| Client 22 VN1 | 39.69 | 39.69 | +0.00 |
| Client 22 MAE | 32.54 | 32.54 | +0.00 |
| Client 22 Bias | 4.40 | 4.40 | +0.00 |
| Client 30 VN1 | 89.98 | 89.98 | +0.00 |
| Client 30 MAE | 72.20 | 72.20 | +0.00 |
| Client 30 Bias | -4.88 | -4.88 | +0.00 |

### test (origins 131, 144, 157, 170): mean of seeds [0, 1, 2], per-seed deltas (After minus Before, pp) and their range

| Metric | Before (mean) | After (mean) | Delta (mean) | Delta per seed | Delta range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full VN1 VN1 | 51.33 | 51.31 | -0.03 | -0.05 / +0.44 / -0.46 | -0.46 to +0.44 |
| Full VN1 MAE | 48.78 | 48.68 | -0.11 | -0.09 / +0.02 / -0.25 | -0.25 to +0.02 |
| Full VN1 Bias | 1.33 | 0.85 | -0.48 | -0.50 / -0.20 / -0.74 | -0.74 to -0.20 |
| Client 0 (trusted labels, weeks >= 112) VN1 | 50.27 | 49.11 | -1.16 | -0.58 / +0.36 / -3.26 | -3.26 to +0.36 |
| Client 0 (trusted labels, weeks >= 112) MAE | 47.43 | 46.95 | -0.48 | -0.44 / +0.16 / -1.15 | -1.15 to +0.16 |
| Client 0 (trusted labels, weeks >= 112) Bias | 1.68 | -0.50 | -2.18 | -2.33 / -0.76 / -3.44 | -3.44 to -0.76 |
| Other 45 clients VN1 | 52.62 | 52.62 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Other 45 clients MAE | 49.11 | 49.11 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Other 45 clients Bias | 1.17 | 1.17 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Top 10 revenue share VN1 | 50.14 | 49.42 | -0.72 | -0.71 / -0.14 / -1.31 | -1.31 to -0.14 |
| Top 10 revenue share MAE | 47.30 | 47.16 | -0.14 | -0.13 / +0.04 / -0.33 | -0.33 to +0.04 |
| Top 10 revenue share Bias | 2.84 | 2.21 | -0.63 | -0.67 / -0.25 / -0.98 | -0.98 to -0.25 |
| Client 18 WH177 VN1 | 124.40 | 124.40 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 18 WH177 MAE | 86.51 | 86.51 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 18 WH177 Bias | 26.33 | 26.33 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 18 rest VN1 | 82.78 | 82.78 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 18 rest MAE | 73.31 | 73.31 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 18 rest Bias | -9.45 | -9.45 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 14 VN1 | 134.81 | 134.81 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 14 MAE | 110.79 | 110.79 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 14 Bias | 7.75 | 7.75 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 22 VN1 | 40.07 | 40.07 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 22 MAE | 32.82 | 32.82 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 22 Bias | 4.74 | 4.74 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 30 VN1 | 89.72 | 89.72 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 30 MAE | 72.27 | 72.27 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |
| Client 30 Bias | -4.87 | -4.87 | +0.00 | +0.00 / +0.00 / +0.00 | +0.00 to +0.00 |

Full VN1 per seed: V1 50.97, 51.35, 51.67 (range 0.70); V2 50.92, 51.78, 51.21 (range 0.86).
Decision (rule of section 5 of the pre-registration, threshold 0.3 pp): mean delta -0.03 pp, verdict **no conclusion (within seed noise or mixed signs)**.

### test (origins 131, 144, 157, 170): full VN1 per origin, seed 0

| Origin | Date | Before | After | After minus Before |
| --- | ---: | ---: | ---: | ---: |
| 131 | 2023-01-09 | 52.18 | 51.51 | -0.67 |
| 144 | 2023-04-10 | 46.71 | 47.21 | +0.50 |
| 157 | 2023-07-10 | 48.83 | 49.18 | +0.35 |
| 170 | 2023-10-09 | 56.16 | 55.78 | -0.38 |

### test (origins 131, 144, 157, 170): top 10 revenue-share clients (shares from weeks up to 130), mean of seeds

| Client | Share | VN1 Before | VN1 After | Delta | Bias Before | Bias After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0 | 32.0% | 50.27 | 49.11 | -1.16 | 1.68 | -0.50 |
| Client 18 | 13.3% | 102.55 | 102.55 | +0.00 | 12.69 | 12.69 |
| Client 41 | 8.5% | 40.42 | 40.42 | +0.00 | 2.66 | 2.66 |
| Client 14 | 6.8% | 134.81 | 134.81 | +0.00 | 7.75 | 7.75 |
| Client 38 | 5.7% | 34.08 | 34.08 | +0.00 | 2.43 | 2.43 |
| Client 22 | 5.6% | 40.07 | 40.07 | +0.00 | 4.74 | 4.74 |
| Client 30 | 5.3% | 89.72 | 89.72 | +0.00 | -4.87 | -4.87 |
| Client 42 | 3.7% | 58.57 | 58.57 | +0.00 | 8.02 | 8.02 |
| Client 5 | 3.2% | 62.58 | 62.58 | +0.00 | -12.60 | -12.60 |
| Client 16 | 2.3% | 60.45 | 60.45 | +0.00 | -5.69 | -5.69 |

### test (origins 131, 144, 157, 170): by horizon bucket, mean of seeds

Slice VN1 is comparable between Before and After of the same slice only.

| Scope | Bucket | bias B | bias A | MAE B | MAE A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full VN1 | h1-3 | -0.06 | -0.46 | 40.45 | 40.29 | 47.18 | 46.86 | -0.32 |
| Full VN1 | h4-6 | 1.51 | 0.84 | 45.37 | 45.13 | 47.08 | 46.33 | -0.74 |
| Full VN1 | h7-9 | -0.56 | -0.96 | 50.23 | 50.12 | 53.17 | 53.57 | +0.40 |
| Full VN1 | h10-13 | 3.82 | 3.33 | 56.19 | 56.22 | 61.68 | 61.94 | +0.25 |
| Client 0 (trusted labels, weeks >= 112) | h1-3 | 7.76 | 5.85 | 52.60 | 51.81 | 70.63 | 68.98 | -1.65 |
| Client 0 (trusted labels, weeks >= 112) | h4-6 | 4.45 | 1.37 | 47.50 | 46.35 | 60.90 | 58.85 | -2.05 |
| Client 0 (trusted labels, weeks >= 112) | h7-9 | -1.15 | -2.58 | 45.78 | 45.33 | 54.99 | 56.26 | +1.27 |
| Client 0 (trusted labels, weeks >= 112) | h10-13 | 2.24 | 0.31 | 44.53 | 44.75 | 51.89 | 54.90 | +3.00 |
| Other 45 clients | h1-3 | -1.58 | -1.58 | 37.37 | 37.37 | 41.63 | 41.63 | +0.00 |
| Other 45 clients | h4-6 | 1.07 | 1.07 | 44.55 | 44.55 | 47.42 | 47.42 | +0.00 |
| Other 45 clients | h7-9 | -0.05 | -0.05 | 51.22 | 51.22 | 53.02 | 53.02 | +0.00 |
| Other 45 clients | h10-13 | 4.35 | 4.35 | 59.19 | 59.19 | 64.21 | 64.21 | +0.00 |
| Top 10 revenue share | h1-3 | 0.91 | 0.38 | 40.14 | 39.92 | 48.54 | 48.12 | -0.42 |
| Top 10 revenue share | h4-6 | 2.37 | 1.47 | 44.04 | 43.71 | 47.65 | 46.69 | -0.96 |
| Top 10 revenue share | h7-9 | 0.42 | -0.09 | 48.08 | 47.94 | 51.20 | 51.58 | +0.38 |
| Top 10 revenue share | h10-13 | 6.78 | 6.13 | 54.20 | 54.25 | 61.81 | 62.04 | +0.23 |

### test (origins 131, 144, 157, 170): by target calendar quarter, mean of seeds

Weeks are labelled by their Monday. Weekly errors are aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE + |quarterly bias|, averaged over contributing origins. Partial origins have a horizon that crosses a quarter boundary (counted among origins touching the quarter).

| Target quarter | Scope | Contributing origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2023Q1 | Full VN1 | 1 (fewer than 3 origins) | 1 | 49.14 | 48.99 | 2.64 | 1.93 | 51.78 | 50.92 | -0.85 |
| 2023Q1 | Client 0 (trusted labels, weeks >= 112) | 1 (fewer than 3 origins) | 1 | 48.61 | 47.94 | 1.73 | -1.57 | 50.34 | 49.51 | -0.84 |
| 2023Q1 | Other 45 clients | 1 (fewer than 3 origins) | 1 | 49.28 | 49.28 | 2.89 | 2.89 | 52.17 | 52.17 | +0.00 |
| 2023Q2 | Full VN1 | 2 (fewer than 3 origins) | 2 | 51.74 | 51.83 | 3.33 | 2.42 | 55.21 | 54.73 | -0.48 |
| 2023Q2 | Client 0 (trusted labels, weeks >= 112) | 2 (fewer than 3 origins) | 2 | 39.23 | 39.52 | -0.55 | -4.42 | 45.00 | 45.81 | +0.81 |
| 2023Q2 | Other 45 clients | 2 (fewer than 3 origins) | 2 | 55.94 | 55.94 | 4.82 | 4.82 | 61.86 | 61.86 | +0.00 |
| 2023Q3 | Full VN1 | 2 (fewer than 3 origins) | 2 | 48.41 | 48.42 | -4.23 | -5.11 | 52.64 | 53.53 | +0.89 |
| 2023Q3 | Client 0 (trusted labels, weeks >= 112) | 2 (fewer than 3 origins) | 2 | 43.97 | 43.96 | -8.51 | -12.14 | 54.88 | 56.44 | +1.56 |
| 2023Q3 | Other 45 clients | 2 (fewer than 3 origins) | 2 | 49.99 | 49.99 | -2.69 | -2.69 | 52.67 | 52.67 | +0.00 |
| 2023Q4 | Full VN1 | 2 (fewer than 3 origins) | 2 | 51.70 | 51.75 | 4.74 | 4.85 | 56.45 | 56.59 | +0.15 |
| 2023Q4 | Client 0 (trusted labels, weeks >= 112) | 2 (fewer than 3 origins) | 2 | 45.26 | 45.47 | 9.22 | 9.76 | 58.07 | 58.44 | +0.36 |
| 2023Q4 | Other 45 clients | 2 (fewer than 3 origins) | 2 | 53.29 | 53.29 | 3.64 | 3.64 | 56.93 | 56.93 | +0.00 |
| 2024Q1 | Full VN1 | 1 (fewer than 3 origins) | 1 | 63.93 | 64.67 | 27.75 | 29.74 | 91.68 | 94.41 | +2.73 |
| 2024Q1 | Client 0 (trusted labels, weeks >= 112) | 1 (fewer than 3 origins) | 1 | 53.05 | 57.10 | 38.72 | 49.71 | 91.77 | 106.81 | +15.04 |
| 2024Q1 | Other 45 clients | 1 (fewer than 3 origins) | 1 | 66.34 | 66.34 | 25.32 | 25.32 | 91.66 | 91.66 | +0.00 |

## Scope statement

Old split only (validation 79, 92, 105, 118; test 131, 144, 157, 170). The new-split protocol (29 selection and 22 confirmation origins) was not run for lack of time, so the experiment is incomplete under AGENTS.md. Nothing was tuned after the test look.
