### Control reproduction

| Split | Published baseline (reference) | E9.1-on target | Recomputed control (same kernel) |
| --- | ---: | ---: | ---: |
| Full VN1, old validation | 58.12 | 57.23 | 57.2293 |
| Full VN1, selection | 64.05 | 62.91 | 62.9056 |

Reproduction within 0.006: yes.

### Before and After, old validation (4 origins)

Before is the E9.1-on control GBM inside the final group blend, After replaces the Client 0 GBM component by the GBM fitted without the flat-period Client 0 rows (percent).
Client 0 numbers are descriptive only: its labels are not trusted before week 112 and the scoring mask removes every flat cell.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 VN1 | 57.23 | 57.46 | +0.23 |
| Full VN1 MAE | 51.24 | 50.92 | -0.32 |
| Full VN1 Bias | -5.99 | -6.54 | -0.55 |
| Other 45 clients VN1 | 59.26 | 59.26 | +0.00 |
| Other 45 clients MAE | 50.46 | 50.46 | +0.00 |
| Other 45 clients Bias | -8.80 | -8.80 | +0.00 |
| Client 0 (descriptive, 2 origins with a scored target, weeks 112 to 130 only) VN1 | 80.40 | 69.17 | -11.23 |
| Client 0 (descriptive, 2 origins with a scored target, weeks 112 to 130 only) MAE | 62.95 | 58.88 | -4.07 |
| Client 0 (descriptive, 2 origins with a scored target, weeks 112 to 130 only) Bias | 17.45 | 10.30 | -7.16 |
| Full VN1 on the same 2 origins VN1 | 64.23 | 64.69 | +0.47 |
| Full VN1 on the same 2 origins MAE | 54.91 | 54.28 | -0.63 |
| Full VN1 on the same 2 origins Bias | -9.31 | -10.41 | -1.10 |

### Before and After, selection (29 origins)

Before is the E9.1-on control GBM inside the final group blend, After replaces the Client 0 GBM component by the GBM fitted without the flat-period Client 0 rows (percent).
Client 0 numbers are descriptive only: its labels are not trusted before week 112 and the scoring mask removes every flat cell.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 VN1 | 62.91 | 62.95 | +0.05 |
| Full VN1 MAE | 52.48 | 52.27 | -0.20 |
| Full VN1 Bias | -7.54 | -8.08 | -0.55 |
| Other 45 clients VN1 | 63.62 | 63.62 | +0.00 |
| Other 45 clients MAE | 51.71 | 51.71 | +0.00 |
| Other 45 clients Bias | -9.32 | -9.32 | +0.00 |
| Client 0 (descriptive, 11 origins with a scored target, weeks 112 to 130 only) VN1 | 81.88 | 71.41 | -10.46 |
| Client 0 (descriptive, 11 origins with a scored target, weeks 112 to 130 only) MAE | 62.99 | 60.06 | -2.93 |
| Client 0 (descriptive, 11 origins with a scored target, weeks 112 to 130 only) Bias | 18.89 | 10.48 | -8.41 |
| Full VN1 on the same 11 origins VN1 | 59.57 | 59.69 | +0.13 |
| Full VN1 on the same 11 origins MAE | 53.12 | 52.59 | -0.53 |
| Full VN1 on the same 11 origins Bias | -5.66 | -7.10 | -1.45 |

### Per-origin diagnostics (label-free columns first)

Clean target weeks are those at or above the E4.0 boundary 112. Ratio is After over Before of the Client 0 forecast total (GBM component, then final blend).

| Origin | Old val | B_o | Clean target weeks | Control fit rows | Client 0 rows in control | Dropped Client 0 rows | Client 0 share of control rows | GBM total ratio | Blend total ratio | Client 0 VN1 B | A | Full VN1 B | A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 66 |  | 66 | 0 | 691977 | 74095 | 74095 | 10.71% | 0.987 | 0.990 | n/a | n/a | 101.77 | 101.77 |
| 68 |  | 68 | 0 | 743899 | 79191 | 79191 | 10.65% | 1.042 | 1.032 | n/a | n/a | 102.90 | 102.90 |
| 70 |  | 70 | 0 | 796876 | 84292 | 84292 | 10.58% | 0.991 | 0.993 | n/a | n/a | 91.28 | 91.28 |
| 72 |  | 72 | 0 | 845318 | 88832 | 88832 | 10.51% | 1.401 | 1.291 | n/a | n/a | 81.10 | 81.10 |
| 74 |  | 73 | 0 | 901452 | 93975 | 91684 | 10.42% | 1.393 | 1.288 | n/a | n/a | 65.05 | 65.05 |
| 76 |  | 76 | 0 | 958852 | 99141 | 99141 | 10.34% | 1.572 | 1.394 | n/a | n/a | 104.90 | 104.90 |
| 78 |  | 78 | 0 | 1011334 | 103761 | 103761 | 10.26% | 1.191 | 1.143 | n/a | n/a | 53.88 | 53.88 |
| 79 | yes | 79 | 0 | 1044618 | 106664 | 106664 | 10.21% | 0.937 | 0.951 | n/a | n/a | 50.18 | 50.18 |
| 81 |  | 81 | 0 | 1098918 | 111324 | 111324 | 10.13% | 0.997 | 0.997 | n/a | n/a | 48.58 | 48.58 |
| 83 |  | 83 | 0 | 1160953 | 116599 | 116599 | 10.04% | 0.964 | 0.972 | n/a | n/a | 51.06 | 51.06 |
| 85 |  | 85 | 0 | 1200102 | 119592 | 119592 | 9.97% | 1.024 | 1.019 | n/a | n/a | 51.10 | 51.10 |
| 87 |  | 87 | 0 | 1199677 | 118697 | 118697 | 9.89% | 1.006 | 1.005 | n/a | n/a | 51.31 | 51.31 |
| 89 |  | 89 | 0 | 1199993 | 117868 | 117868 | 9.82% | 1.098 | 1.076 | n/a | n/a | 51.68 | 51.68 |
| 91 |  | 91 | 0 | 1200129 | 116819 | 116819 | 9.73% | 1.009 | 1.007 | n/a | n/a | 48.82 | 48.82 |
| 92 | yes | 92 | 0 | 1199930 | 116567 | 116567 | 9.71% | 1.046 | 1.036 | n/a | n/a | 50.29 | 50.29 |
| 94 |  | 94 | 0 | 1200378 | 116018 | 116018 | 9.67% | 0.959 | 0.968 | n/a | n/a | 56.13 | 56.13 |
| 96 |  | 96 | 0 | 1200114 | 115249 | 115249 | 9.60% | 0.909 | 0.927 | n/a | n/a | 53.68 | 53.68 |
| 98 |  | 98 | 0 | 1201091 | 114781 | 114781 | 9.56% | 0.893 | 0.914 | n/a | n/a | 55.31 | 55.31 |
| 100 |  | 100 | 1 | 1200171 | 113792 | 113792 | 9.48% | 0.886 | 0.909 | 76.17 | 65.73 | 54.78 | 54.99 |
| 102 |  | 102 | 3 | 1199616 | 113159 | 113159 | 9.43% | 0.932 | 0.946 | 99.06 | 95.21 | 57.48 | 57.82 |
| 104 |  | 104 | 5 | 1198854 | 112588 | 112588 | 9.39% | 0.916 | 0.933 | 92.24 | 80.10 | 57.95 | 58.47 |
| 105 | yes | 105 | 6 | 1199747 | 112424 | 112424 | 9.37% | 0.878 | 0.902 | 79.85 | 63.40 | 57.80 | 58.47 |
| 107 |  | 107 | 8 | 1201764 | 111754 | 111754 | 9.30% | 0.908 | 0.927 | 71.76 | 60.72 | 53.29 | 54.32 |
| 109 |  | 109 | 10 | 1200810 | 111305 | 111305 | 9.27% | 0.832 | 0.868 | 85.50 | 65.50 | 50.95 | 51.50 |
| 111 |  | 111 | 12 | 1199937 | 110838 | 110838 | 9.24% | 0.828 | 0.865 | 93.70 | 71.09 | 57.03 | 52.32 |
| 113 |  | 112 | 13 | 1199800 | 109935 | 108538 | 9.16% | 0.872 | 0.949 | 58.46 | 62.96 | 61.28 | 62.53 |
| 115 |  | 112 | 13 | 1200316 | 109734 | 105304 | 9.14% | 0.921 | 0.968 | 71.70 | 67.96 | 65.88 | 66.57 |
| 117 |  | 112 | 13 | 1200736 | 109069 | 102058 | 9.08% | 0.835 | 0.934 | 91.27 | 77.91 | 68.15 | 68.74 |
| 118 | yes | 112 | 13 | 1199765 | 108917 | 100306 | 9.08% | 0.923 | 0.969 | 80.96 | 74.95 | 70.65 | 70.92 |

### By horizon bucket

Slice VN1 (MAE + |bias| of the slice, averaged over origins) is only comparable between slices.

| Split | Scope | Bucket | bias B | bias A | MAE B | MAE A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Full VN1 | h1-3 | -2.84 | -2.88 | 41.63 | 41.59 | 45.89 | 45.81 | -0.08 |
| old validation | Full VN1 | h4-6 | -5.03 | -5.65 | 47.98 | 47.65 | 53.01 | 53.30 | +0.29 |
| old validation | Full VN1 | h7-9 | -7.99 | -8.75 | 53.87 | 53.40 | 61.86 | 62.14 | +0.28 |
| old validation | Full VN1 | h10-13 | -6.26 | -6.92 | 57.65 | 57.28 | 63.91 | 64.21 | +0.30 |
| old validation | Other 45 clients (all except Client 0) | h1-3 | -5.58 | -5.58 | 40.56 | 40.56 | 46.72 | 46.72 | +0.00 |
| old validation | Other 45 clients (all except Client 0) | h4-6 | -5.77 | -5.77 | 46.76 | 46.76 | 52.53 | 52.53 | +0.00 |
| old validation | Other 45 clients (all except Client 0) | h7-9 | -11.68 | -11.68 | 52.98 | 52.98 | 64.65 | 64.65 | +0.00 |
| old validation | Other 45 clients (all except Client 0) | h10-13 | -9.14 | -9.14 | 57.55 | 57.55 | 66.69 | 66.69 | +0.00 |
| old validation | Client 0 | h1-3 | 41.13 | 40.38 | 61.76 | 61.04 | 102.89 | 101.42 | -1.47 |
| old validation | Client 0 | h4-6 | 3.61 | -5.03 | 67.52 | 62.93 | 71.13 | 67.96 | -3.17 |
| old validation | Client 0 | h7-9 | 25.35 | 16.20 | 65.95 | 60.23 | 91.30 | 76.42 | -14.88 |
| old validation | Client 0 | h10-13 | 15.76 | 10.87 | 59.42 | 56.47 | 75.18 | 68.38 | -6.81 |
| selection | Full VN1 | h1-3 | -3.02 | -3.21 | 41.41 | 41.30 | 49.28 | 48.97 | -0.31 |
| selection | Full VN1 | h4-6 | -6.99 | -7.53 | 50.27 | 50.08 | 61.20 | 60.92 | -0.28 |
| selection | Full VN1 | h7-9 | -8.07 | -8.72 | 55.21 | 54.98 | 66.45 | 66.46 | +0.01 |
| selection | Full VN1 | h10-13 | -8.40 | -9.08 | 58.80 | 58.55 | 69.93 | 70.12 | +0.19 |
| selection | Other 45 clients (all except Client 0) | h1-3 | -4.14 | -4.14 | 40.42 | 40.42 | 48.54 | 48.54 | +0.00 |
| selection | Other 45 clients (all except Client 0) | h4-6 | -8.08 | -8.08 | 49.30 | 49.30 | 60.47 | 60.47 | +0.00 |
| selection | Other 45 clients (all except Client 0) | h7-9 | -9.77 | -9.77 | 54.50 | 54.50 | 66.88 | 66.88 | +0.00 |
| selection | Other 45 clients (all except Client 0) | h10-13 | -10.74 | -10.74 | 58.38 | 58.38 | 71.60 | 71.60 | +0.00 |
| selection | Client 0 | h1-3 | 28.55 | 22.57 | 63.35 | 59.79 | 91.90 | 83.19 | -8.72 |
| selection | Client 0 | h4-6 | 14.93 | 5.70 | 62.32 | 58.96 | 81.11 | 71.13 | -9.98 |
| selection | Client 0 | h7-9 | 17.92 | 8.18 | 63.28 | 59.39 | 82.32 | 70.37 | -11.95 |
| selection | Client 0 | h10-13 | 19.17 | 11.01 | 63.23 | 60.34 | 83.60 | 75.01 | -8.59 |

### Quarterly (selection)

Weekly errors are aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE + |quarterly bias|, then averaged over the contributing origins (origins with a positive scored actual in that quarter). Partial means the origin horizon crosses a quarter boundary.

| Target quarter | Scope | Contributing origins | Partial-horizon origins (all origins touching the quarter) | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | Full VN1 | 6 | 6 | 59.69 | 59.69 | -16.97 | -16.97 | 94.45 | 94.45 | +0.00 |
| 2021Q4 | Other 45 clients (all except Client 0) | 6 | 6 | 59.69 | 59.69 | -16.97 | -16.97 | 94.45 | 94.45 | +0.00 |
| 2022Q1 | Full VN1 | 13 | 12 | 51.34 | 51.34 | -7.55 | -7.55 | 64.33 | 64.33 | +0.00 |
| 2022Q1 | Other 45 clients (all except Client 0) | 13 | 12 | 51.34 | 51.34 | -7.55 | -7.55 | 64.33 | 64.33 | +0.00 |
| 2022Q2 | Full VN1 | 13 | 12 | 46.86 | 46.86 | -2.78 | -2.78 | 50.52 | 50.52 | +0.00 |
| 2022Q2 | Other 45 clients (all except Client 0) | 13 | 12 | 46.86 | 46.86 | -2.78 | -2.78 | 50.52 | 50.52 | +0.00 |
| 2022Q3 | Full VN1 | 13 | 12 | 51.89 | 51.53 | -4.38 | -5.38 | 58.92 | 58.33 | -0.59 |
| 2022Q3 | Other 45 clients (all except Client 0) | 13 | 12 | 49.13 | 49.13 | -6.81 | -6.81 | 56.87 | 56.87 | +0.00 |
| 2022Q3 | Client 0 | 9 | 12 | 66.07 | 62.79 | 21.87 | 12.67 | 87.93 | 75.46 | -12.48 |
| 2022Q4 | Full VN1 | 8 | 7 | 56.35 | 55.78 | -7.22 | -9.27 | 63.85 | 65.04 | +1.19 |
| 2022Q4 | Other 45 clients (all except Client 0) | 8 | 7 | 55.86 | 55.86 | -12.63 | -12.63 | 68.49 | 68.49 | +0.00 |
| 2022Q4 | Client 0 | 8 | 7 | 58.82 | 56.37 | 11.37 | 3.17 | 72.26 | 64.59 | -7.67 |
| 2023Q1 | Full VN1 | 1 (fewer than 3 origins) | 1 | 56.97 | 56.42 | -24.89 | -25.69 | 81.86 | 82.11 | +0.26 |
| 2023Q1 | Other 45 clients (all except Client 0) | 1 (fewer than 3 origins) | 1 | 59.31 | 59.31 | -31.72 | -31.72 | 91.04 | 91.04 | +0.00 |
| 2023Q1 | Client 0 | 1 (fewer than 3 origins) | 1 | 47.52 | 44.77 | 2.62 | -1.41 | 50.14 | 46.18 | -3.96 |

### Quarterly (old validation)

| Target quarter | Scope | Contributing origins | Partial-horizon origins (all origins touching the quarter) | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | Full VN1 | 1 (fewer than 3 origins) | 1 | 48.54 | 48.54 | -1.11 | -1.11 | 49.65 | 49.65 | +0.00 |
| 2022Q1 | Other 45 clients (all except Client 0) | 1 (fewer than 3 origins) | 1 | 48.54 | 48.54 | -1.11 | -1.11 | 49.65 | 49.65 | +0.00 |
| 2022Q2 | Full VN1 | 2 (fewer than 3 origins) | 2 | 51.92 | 51.92 | -1.05 | -1.05 | 54.96 | 54.96 | +0.00 |
| 2022Q2 | Other 45 clients (all except Client 0) | 2 (fewer than 3 origins) | 2 | 51.92 | 51.92 | -1.05 | -1.05 | 54.96 | 54.96 | +0.00 |
| 2022Q3 | Full VN1 | 2 (fewer than 3 origins) | 2 | 53.37 | 52.92 | -7.06 | -7.77 | 60.43 | 60.69 | +0.26 |
| 2022Q3 | Other 45 clients (all except Client 0) | 2 (fewer than 3 origins) | 2 | 52.36 | 52.36 | -9.03 | -9.03 | 61.39 | 61.39 | +0.00 |
| 2022Q3 | Client 0 | 1 (fewer than 3 origins) | 2 | 67.17 | 59.79 | 23.43 | 11.76 | 90.60 | 71.55 | -19.05 |
| 2022Q4 | Full VN1 | 2 (fewer than 3 origins) | 2 | 55.54 | 55.33 | -8.78 | -10.16 | 64.32 | 65.49 | +1.18 |
| 2022Q4 | Other 45 clients (all except Client 0) | 2 (fewer than 3 origins) | 2 | 56.52 | 56.52 | -12.20 | -12.20 | 68.71 | 68.71 | +0.00 |
| 2022Q4 | Client 0 | 2 (fewer than 3 origins) | 2 | 55.11 | 54.03 | 6.09 | 0.97 | 68.14 | 68.53 | +0.39 |
| 2023Q1 | Full VN1 | 1 (fewer than 3 origins) | 1 | 56.97 | 56.42 | -24.89 | -25.69 | 81.86 | 82.11 | +0.26 |
| 2023Q1 | Other 45 clients (all except Client 0) | 1 (fewer than 3 origins) | 1 | 59.31 | 59.31 | -31.72 | -31.72 | 91.04 | 91.04 | +0.00 |
| 2023Q1 | Client 0 | 1 (fewer than 3 origins) | 1 | 47.52 | 44.77 | 2.62 | -1.41 | 50.14 | 46.18 | -3.96 |

### Origin-level paired outcomes

| Split | Scope | Origins improved | Origins scored | Mean delta VN1 |
| --- | ---: | ---: | ---: | ---: |
| old validation (4 origins) | Full VN1 | 0 | 4 | +0.23 |
| old validation (4 origins) | Client 0 (descriptive) | 2 | 2 | -11.23 |
| selection (29 origins) | Full VN1 | 1 | 29 | +0.05 |
| selection (29 origins) | Client 0 (descriptive) | 10 | 11 | -10.46 |

### Train-side stop criteria (label-free)

| Check | Result |
| --- | ---: |
| Reproduction gate: control reproduces 57.23 and 62.91 within 0.006 | pass |
| Construction asserts and leakage tests passed (kernel reached DONE with all 29 treated origins saved, leakage files present) | pass |
| Forecasts of the 45 other clients byte-identical to control (re-checked from the saved arrays) | pass |
| Mechanism: median over selection origins 113 to 118 of the Client 0 GBM-total ratio After/Before is below 1.0 | pass |
| Stability: ratio inside [0.5, 2.0] at every selection origin from 113 on | pass |
| No worsening of the 45 other clients on either protocol (After minus Before at most 0) | pass |
| E12.0 clause (multiples-of-7 signature does not mark artifact labels) | not triggered (E12.0 verdict was inconclusive, not a rejection) |

Median GBM-total ratio at origins 113, 115, 117, 118: 0.897. Other 45 clients After minus Before full-scope VN1: +0.0000 (selection), +0.0000 (old validation).

| Origin | Client 0 GBM-total ratio | Client 0 blend-total ratio |
| --- | ---: | ---: |
| 66 | 0.987 | 0.990 |
| 68 | 1.042 | 1.032 |
| 70 | 0.991 | 0.993 |
| 72 | 1.401 | 1.291 |
| 74 | 1.393 | 1.288 |
| 76 | 1.572 | 1.394 |
| 78 | 1.191 | 1.143 |
| 79 | 0.937 | 0.951 |
| 81 | 0.997 | 0.997 |
| 83 | 0.964 | 0.972 |
| 85 | 1.024 | 1.019 |
| 87 | 1.006 | 1.005 |
| 89 | 1.098 | 1.076 |
| 91 | 1.009 | 1.007 |
| 92 | 1.046 | 1.036 |
| 94 | 0.959 | 0.968 |
| 96 | 0.909 | 0.927 |
| 98 | 0.893 | 0.914 |
| 100 | 0.886 | 0.909 |
| 102 | 0.932 | 0.946 |
| 104 | 0.916 | 0.933 |
| 105 | 0.878 | 0.902 |
| 107 | 0.908 | 0.927 |
| 109 | 0.832 | 0.868 |
| 111 | 0.828 | 0.865 |
| 113 | 0.872 | 0.949 |
| 115 | 0.921 | 0.968 |
| 117 | 0.835 | 0.934 |
| 118 | 0.923 | 0.969 |

Verdict: no label-free kill criterion fired; E12-TL may proceed to the one-time exploratory stage-F scoring (outside the headline gate).

Caveat: on selection the E9.1-on Client 0 bias and the other-45 bias have opposite signs, so lowering the Client 0 level can raise the pooled |bias| of full VN1 even when Client 0 improves.
