
### PAIR R-always N3

#### Client 18

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 81.79 | 87.66 | 54.51 | 59.23 | 52.77 | 59.01 | 81.61 | 87.03 |
| Signed bias (pp) | 16.62 | 7.23 | -17.46 | -18.55 | -16.24 | -15.03 | 14.76 | 1.26 |
| VN1 (pp) | 101.86 | 113.20 | 75.89 | 84.30 | 71.19 | 81.26 | 103.62 | 119.00 |

#### WH177

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 85.75 | 88.80 | 51.05 | 56.38 | 48.85 | 56.16 | 88.12 | 89.07 |
| Signed bias (pp) | 29.06 | 16.53 | -18.04 | -17.54 | -16.83 | -13.68 | 29.77 | 11.32 |
| VN1 (pp) | 118.79 | 117.54 | 72.40 | 80.94 | 66.56 | 78.50 | 126.82 | 122.86 |

#### Client 18 excluding WH177

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 76.49 | 84.26 | 71.90 | 73.57 | 72.56 | 73.48 | 72.89 | 82.56 |
| Signed bias (pp) | -7.80 | -14.64 | -13.88 | -23.16 | -13.00 | -21.70 | -10.38 | -19.54 |
| VN1 (pp) | 87.74 | 101.43 | 94.68 | 101.19 | 94.42 | 96.33 | 83.27 | 104.95 |

#### Client 14

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 115.15 | 99.71 | 85.70 | 84.61 | 93.33 | 91.64 | 111.75 | 97.95 |
| Signed bias (pp) | 15.45 | -24.60 | 3.96 | -11.57 | 10.39 | -7.89 | 9.72 | -30.66 |
| VN1 (pp) | 136.21 | 124.65 | 109.58 | 105.69 | 125.23 | 116.61 | 135.04 | 129.36 |

#### Target scope (Client 18 + Client 14)

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 91.39 | 90.84 | 65.31 | 68.29 | 65.29 | 69.62 | 89.92 | 89.48 |
| Signed bias (pp) | 16.09 | -2.67 | -12.01 | -18.78 | -11.10 | -16.94 | 12.82 | -9.00 |
| VN1 (pp) | 108.32 | 108.48 | 79.87 | 87.14 | 76.39 | 86.56 | 103.63 | 111.27 |

#### Effect on full VN1 and other clients

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full VN1 | 50.47 | 50.81 | 64.05 | 65.07 | 58.12 | 60.46 | 52.14 | 51.18 |
| Full MAE | 47.17 | 47.25 | 53.10 | 53.85 | 51.63 | 52.71 | 48.61 | 48.62 |
| Full signed bias | -0.71 | -2.49 | -8.17 | -9.71 | -5.65 | -6.79 | 0.48 | -1.84 |
| Other 45 clients VN1 (includes Clients 14 and 18) | 50.92 | 50.16 | 64.94 | 66.35 | 60.35 | 63.02 | 52.89 | 51.38 |
| Non-target 43 clients VN1 | 43.94 | 43.94 | 60.04 | 60.04 | 56.04 | 56.04 | 46.30 | 46.30 |
| Client 0 VN1 | 55.92 | 55.92 | n/a | n/a | n/a | n/a | 50.19 | 50.19 |

Share of series using the naive forecast (mean over origins): Client 18 1.00/1.00/1.00/1.00; WH177 1.00/1.00/1.00/1.00; Client 14 1.00/1.00/1.00/1.00 (order: confirmation/selection/old val/old test).

#### Quarterly confirmation, Client 18

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 56.92 | 75.07 | 61.58 | 93.78 |
| 2023Q2 | 13 | 12 |  | 85.05 | 104.16 | 116.82 | 150.76 |
| 2023Q3 | 13 | 12 |  | 78.59 | 83.62 | 91.52 | 101.35 |
| 2023Q4 | 8 | 7 |  | 102.51 | 88.76 | 137.67 | 111.90 |
| 2024Q1 | 1 | 1 | <3 origins | 106.88 | 88.63 | 133.19 | 111.02 |

#### Quarterly confirmation, WH177

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 55.01 | 75.93 | 63.19 | 100.42 |
| 2023Q2 | 13 | 12 |  | 87.63 | 110.44 | 130.89 | 172.67 |
| 2023Q3 | 13 | 12 |  | 77.13 | 81.53 | 93.01 | 101.48 |
| 2023Q4 | 8 | 7 |  | 118.65 | 90.88 | 184.26 | 109.40 |
| 2024Q1 | 1 | 1 | <3 origins | 130.61 | 87.85 | 226.22 | 105.06 |

#### Quarterly confirmation, Client 18 excluding WH177

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 63.83 | 71.48 | 75.92 | 77.95 |
| 2023Q2 | 13 | 12 |  | 77.93 | 86.57 | 88.27 | 95.25 |
| 2023Q3 | 13 | 12 |  | 83.43 | 90.63 | 97.98 | 109.26 |
| 2023Q4 | 8 | 7 |  | 80.86 | 85.24 | 101.34 | 119.45 |
| 2024Q1 | 1 | 1 | <3 origins | 84.93 | 89.35 | 122.71 | 148.38 |

#### Quarterly confirmation, Client 14

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 109.55 | 95.79 | 130.37 | 127.70 |
| 2023Q2 | 13 | 12 |  | 116.78 | 97.63 | 143.36 | 119.55 |
| 2023Q3 | 13 | 12 |  | 119.73 | 104.26 | 139.51 | 121.67 |
| 2023Q4 | 8 | 7 |  | 125.80 | 109.71 | 165.13 | 151.97 |
| 2024Q1 | 1 | 1 | <3 origins | 113.30 | 96.93 | 117.83 | 146.39 |

#### Quarterly confirmation, Full

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 42.34 | 43.67 | 46.41 | 47.72 |
| 2023Q2 | 13 | 12 |  | 47.05 | 47.76 | 50.47 | 50.93 |
| 2023Q3 | 13 | 12 |  | 45.20 | 45.17 | 51.26 | 52.50 |
| 2023Q4 | 8 | 7 |  | 52.18 | 51.01 | 55.33 | 53.24 |
| 2024Q1 | 1 | 1 | <3 origins | 62.17 | 60.50 | 85.84 | 79.69 |

target {'confirmation': (108.32, 108.48, 0.17), 'selection': (79.87, 87.14, 7.27), 'old_val': (76.39, 86.56, 10.17), 'old_test': (103.63, 111.27, 7.64)}
full {'confirmation': (50.47, 50.81, 0.35), 'selection': (64.05, 65.07, 1.03), 'old_val': (58.12, 60.46, 2.34), 'old_test': (52.14, 51.18, -0.96)}

### PAIR R-drift N1

#### Client 18

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 81.79 | 82.56 | 54.51 | 55.23 | 52.77 | 52.77 | 81.61 | 81.64 |
| Signed bias (pp) | 16.62 | 17.43 | -17.46 | -17.72 | -16.24 | -16.24 | 14.76 | 14.79 |
| VN1 (pp) | 101.86 | 103.12 | 75.89 | 76.54 | 71.19 | 71.19 | 103.62 | 103.62 |

#### WH177

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 85.75 | 86.56 | 51.05 | 52.02 | 48.85 | 48.85 | 88.12 | 88.12 |
| Signed bias (pp) | 29.06 | 29.80 | -18.04 | -17.92 | -16.83 | -16.83 | 29.77 | 29.77 |
| VN1 (pp) | 118.79 | 120.35 | 72.40 | 74.09 | 66.56 | 66.56 | 126.82 | 126.82 |

#### Client 18 excluding WH177

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 76.49 | 77.08 | 71.90 | 71.41 | 72.56 | 72.56 | 72.89 | 72.98 |
| Signed bias (pp) | -7.80 | -6.87 | -13.88 | -15.90 | -13.00 | -13.00 | -10.38 | -10.28 |
| VN1 (pp) | 87.74 | 87.47 | 94.68 | 93.37 | 94.42 | 94.42 | 83.27 | 83.26 |

#### Client 14

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 115.15 | 115.83 | 85.70 | 85.44 | 93.33 | 93.30 | 111.75 | 111.75 |
| Signed bias (pp) | 15.45 | 16.63 | 3.96 | 4.78 | 10.39 | 12.85 | 9.72 | 9.72 |
| VN1 (pp) | 136.21 | 138.08 | 109.58 | 107.76 | 125.23 | 122.74 | 135.04 | 135.04 |

#### Target scope (Client 18 + Client 14)

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 91.39 | 92.11 | 65.31 | 65.66 | 65.29 | 65.28 | 89.92 | 89.94 |
| Signed bias (pp) | 16.09 | 16.97 | -12.01 | -11.91 | -11.10 | -10.08 | 12.82 | 12.84 |
| VN1 (pp) | 108.32 | 109.45 | 79.87 | 80.35 | 76.39 | 75.36 | 103.63 | 103.63 |

#### Effect on full VN1 and other clients

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full VN1 | 50.47 | 50.46 | 64.05 | 64.04 | 58.12 | 58.40 | 52.14 | 52.14 |
| Full MAE | 47.17 | 47.25 | 53.10 | 53.16 | 51.63 | 51.62 | 48.61 | 48.61 |
| Full signed bias | -0.71 | -0.62 | -8.17 | -8.20 | -5.65 | -5.36 | 0.48 | 0.48 |
| Other 45 clients VN1 (includes Clients 14 and 18) | 50.92 | 50.96 | 64.94 | 64.82 | 60.35 | 60.63 | 52.89 | 52.89 |
| Non-target 43 clients VN1 | 43.94 | 43.94 | 60.04 | 60.04 | 56.04 | 56.04 | 46.30 | 46.30 |
| Client 0 VN1 | 55.92 | 55.92 | n/a | n/a | n/a | n/a | 50.19 | 50.19 |

Share of series using the naive forecast (mean over origins): Client 18 0.05/0.08/0.00/0.00; WH177 0.05/0.14/0.00/0.00; Client 14 0.05/0.14/0.25/0.00 (order: confirmation/selection/old val/old test).

#### Quarterly confirmation, Client 18

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 56.92 | 56.93 | 61.58 | 61.59 |
| 2023Q2 | 13 | 12 |  | 85.05 | 86.27 | 116.82 | 119.56 |
| 2023Q3 | 13 | 12 |  | 78.59 | 79.62 | 91.52 | 92.46 |
| 2023Q4 | 8 | 7 |  | 102.51 | 102.67 | 137.67 | 138.00 |
| 2024Q1 | 1 | 1 | <3 origins | 106.88 | 106.88 | 133.19 | 133.19 |

#### Quarterly confirmation, WH177

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 55.01 | 55.01 | 63.19 | 63.19 |
| 2023Q2 | 13 | 12 |  | 87.63 | 89.25 | 130.89 | 134.52 |
| 2023Q3 | 13 | 12 |  | 77.13 | 77.96 | 93.01 | 93.56 |
| 2023Q4 | 8 | 7 |  | 118.65 | 118.65 | 184.26 | 184.26 |
| 2024Q1 | 1 | 1 | <3 origins | 130.61 | 130.61 | 226.22 | 226.22 |

#### Quarterly confirmation, Client 18 excluding WH177

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 63.83 | 63.90 | 75.92 | 75.46 |
| 2023Q2 | 13 | 12 |  | 77.93 | 78.12 | 88.27 | 88.18 |
| 2023Q3 | 13 | 12 |  | 83.43 | 85.19 | 97.98 | 100.09 |
| 2023Q4 | 8 | 7 |  | 80.86 | 81.24 | 101.34 | 101.31 |
| 2024Q1 | 1 | 1 | <3 origins | 84.93 | 84.93 | 122.71 | 122.71 |

#### Quarterly confirmation, Client 14

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 109.55 | 109.55 | 130.37 | 130.37 |
| 2023Q2 | 13 | 12 |  | 116.78 | 118.00 | 143.36 | 146.05 |
| 2023Q3 | 13 | 12 |  | 119.73 | 120.88 | 139.51 | 142.60 |
| 2023Q4 | 8 | 7 |  | 125.80 | 125.80 | 165.13 | 165.13 |
| 2024Q1 | 1 | 1 | <3 origins | 113.30 | 113.30 | 117.83 | 117.83 |

#### Quarterly confirmation, Full

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 42.34 | 42.34 | 46.41 | 46.40 |
| 2023Q2 | 13 | 12 |  | 47.05 | 47.17 | 50.47 | 50.53 |
| 2023Q3 | 13 | 12 |  | 45.20 | 45.31 | 51.26 | 51.31 |
| 2023Q4 | 8 | 7 |  | 52.18 | 52.19 | 55.33 | 55.35 |
| 2024Q1 | 1 | 1 | <3 origins | 62.17 | 62.17 | 85.84 | 85.84 |

target {'confirmation': (108.32, 109.45, 1.13), 'selection': (79.87, 80.35, 0.48), 'old_val': (76.39, 75.36, -1.03), 'old_test': (103.63, 103.63, 0.0)}
full {'confirmation': (50.47, 50.46, -0.01), 'selection': (64.05, 64.04, -0.0), 'old_val': (58.12, 58.4, 0.28), 'old_test': (52.14, 52.14, 0.0)}
