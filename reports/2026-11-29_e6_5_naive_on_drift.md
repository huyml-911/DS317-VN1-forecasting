# E6.5 Naive forecast instead of the blend for Client 18 and Client 14 (2026-11-29)

## 1. Pre-registration (written before any run)

### Setup

Control is the saved final group blend, recomputed from the 57 saved per-origin forecast files, seed 0, scikit-learn 1.8.0.
Reproduction check (must match to 0.01 pp): full VN1 58.12 old validation, 52.14 old test, 64.05 selection, 50.47 confirmation.
No model is retrained; the experiment post-processes saved forecasts.
Compute: Kaggle CPU kernel `quyenuit24/vn1-e6-5-naive-cpu`, code in `kaggle_e6_5/`.
Code reuses the loaders, blend, scorer, no-lookahead self test and BOCPD detector of `kaggle_e6_34/dataset/e6_34_drift.py` and `e6_drift_adaptation.py` (copied unchanged).
Information at origin t comes only from target weeks before t, asserted in code and covered by a self test that poisons every week at or after t.
In the selection stage the label matrix is cut to weeks below 131 and only origin files up to 118 are read, so no holdout label is in memory.
Unit of the source table: one row is one series (client, warehouse, product) and week; one forecast file row is one series with 13 horizon columns.

### Naive forecast

For a series at origin t the naive forecast is a constant over all 13 horizons, equal to a statistic of the last k known weekly revenues of that series (weeks before t).
Weeks before a series starts are zero in the weekly matrix and are used as they are.

| Variant | Statistic | k (weeks) |
| --- | --- | ---: |
| N1 | mean | 13 |
| N2 | mean | 8 |
| N3 | median | 13 |

### Rules (which series are replaced)

| Rule | Series replaced by the naive forecast |
| --- | --- |
| R-always | Every series of Client 18 and Client 14, at every origin |
| R-drift | Every series of a group at an origin where the BOCPD detector of that group has an alarm; otherwise the blend is kept |

R-drift groups: Client 14 is one group; Client 18 is split by warehouse (WH177 separately), as in E6.
R-drift detector settings are the E6.4 settings, no new tuning, one setting per client:
Client 18 warehouses use E6.4 V3 (hazard 1/100, m 4, threshold 0.3); Client 14 uses E6.4 V2 (hazard 1/50, m 8, threshold 0.5).
Assumption: the request names V3 and V2 together; they are assigned by the client each one detected in the E6.4 holdout Stage A (V3 detected WH177, V2 detected Client 14), which keeps the design at 2 rules x 3 naive variants.
This assignment is informed by the holdout Stage A look of E6.4, so R-drift is confirmation-informed by construction.

### Pairs and single changed factor

Six paired comparisons, each its own pair: rule x naive variant (R-always N1, N2, N3; R-drift N1, N2, N3).
Single changed factor in each pair: replacing the blend forecast by the naive forecast under the stated rule.
Everything else (data, origins, scorer, seed, other series) is identical, and the series outside Client 18 and Client 14 are asserted bit-identical to control.
Control ("Before") is the blend.

### Scopes

Full VN1; Client 0 (trusted labels from origin 138, so n/a on old validation and selection); other 45 clients (everything except Client 0, as in E6, so it includes Clients 14 and 18);
non-target 43 clients (everything except Client 0, 14 and 18, unchanged by construction and asserted);
Client 18; WH177; Client 18 excluding WH177; Client 14; target scope (Client 18 and Client 14 pooled).
Metrics: MAE, signed bias, VN1 = MAE + |bias|, as percent of actual revenue, averaged over origins (series-pooled within an origin).
Quarterly: each weekly forecast is assigned to its calendar quarter, errors are aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE + |quarterly bias|, then averaged over origins; origin counts shown, quarters with fewer than 3 origins flagged, partial horizons (13-week window crossing a quarter boundary) marked.

### Protocol

1. Select stage: all six pairs scored on the 29 selection origins and the four old validation origins.
2. Per rule, a candidate variant beats control target-scope VN1 on selection and does not worsen it on old validation; among candidates (or all variants if none) the lowest-numbered variant within 0.5 pp of the best selection target-scope VN1 is chosen.
3. Final stage: the chosen variant of each rule is scored once on the 22 confirmation origins and the four old test origins (one confirmation look, covering both pairs).
4. The result is labelled confirmation-informed (R-drift detector assignment above).
5. Gate for a pair: target-scope VN1 improves on both holdouts (confirmation and old test), full VN1 not worse on either holdout (tolerance 0.01 pp for rounding), non-target clients unchanged (assert).
Client 18 and Client 14 are also reported separately as secondary rows; the gate uses the pooled target scope.
Old test is part of confirmation, so the two holdouts are not independent.
Previous confirmation looks on this repository: E6.1 and E6.2 one look each, E6.3 one, E6.4 two (see `reports/2026-11-29_e6_34_drift.md`).

## 2. Confirmation look log

Look 1 (E6.5 final stage): the chosen variant of each rule (R-always N3, R-drift N1) was scored once on the 22 confirmation origins and the four old test origins, in one kernel run.
The same run re-computed the E6.4 detector first alarms on the confirmation origins as a reproduction check (WH177 V3 first alarm at origin 146, Client 14 V2 at origin 154, both equal to E6.4 Stage A); no forecast was scored for that check and it adds no new information.
The four non-chosen pairs were scored only on selection and old validation.
Design revisions after seeing confirmation: 0.
Previous looks: E6.1 one, E6.2 one, E6.3 one, E6.4 two; with this task the cumulative count is 6.
All E6.5 results are confirmation-informed: the R-drift detector assignment (V3 for Client 18, V2 for Client 14) comes from the E6.4 holdout Stage A look, as pre-registered in section 1.

## 3. Execution

Both stages ran on the Kaggle CPU kernel `quyenuit24/vn1-e6-5-naive-cpu` (versions 1 and 2, code dataset `quyenuit24/vn1-e6-5-naive-code-20261129`); outputs are in `kaggle_e6_5/pulled-select/` and `kaggle_e6_5/pulled-final/`.
Tables are formatted from the pulled JSON and CSV by `kaggle_e6_5/make_tables.py` (no scoring).
The no-lookahead self tests passed before each stage, and the control reproduced 58.12, 52.14, 64.05 and 50.47 within 0.01 pp.
The non-target 43 clients were asserted unchanged in every pair; Client 0 is unchanged and trusted from origin 138 only (n/a on old validation and selection, 3 old test origins, 18 confirmation origins).
The saved blend already contains a naive component, so the naive forecast here is a different, shorter-memory constant (last 8 or 13 weeks).

## 4. Variant selection (selection and old validation only)

Target scope = Client 18 + Client 14 pooled.

| Rule | Variant | Selection target VN1 | Old val target VN1 | Selection Client 18 | Selection Client 14 | Selection full VN1 | Old val full VN1 | Naive share Client 18 / Client 14 (selection) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Control (blend) | - | 79.87 | 76.39 | 75.89 | 109.58 | 64.05 | 58.12 | 0 / 0 |
| R-always | N1 | 89.32 | 89.68 | 95.32 | 111.78 | 65.79 | 61.53 | 1.00 / 1.00 |
| R-always | N2 | 91.84 | 101.54 | 98.16 | 110.59 | 66.52 | 64.60 | 1.00 / 1.00 |
| R-always | N3 | 87.14 | 86.56 | 84.30 | 105.69 | 65.07 | 60.46 | 1.00 / 1.00 |
| R-drift | N1 | 80.35 | 75.36 | 76.54 | 107.76 | 64.04 | 58.40 | 0.08 / 0.14 |
| R-drift | N2 | 81.94 | 75.07 | 78.85 | 107.68 | 64.49 | 58.55 | 0.08 / 0.14 |
| R-drift | N3 | 80.95 | 77.23 | 76.83 | 109.59 | 63.74 | 57.89 | 0.08 / 0.14 |

No variant beat the control target-scope VN1 on selection, so no variant passed the selection gate in either rule.
Carried forward as pre-registered (best selection target VN1, lowest-numbered within 0.5 pp): R-always N3 and R-drift N1.

## 5. Holdout results (confirmation-informed)

Before = blend, After = naive under the rule. All values are percent of actual revenue (pp), averaged over origins.
Non-target 43 clients are identical Before and After, so the "other 45 clients" row moves only through Clients 14 and 18 (which are part of that group by the E6 definition).

### Pair 1: R-always, N3 (median of the last 13 weeks, every origin)

##### Client 18

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 81.79 | 87.66 | 54.51 | 59.23 | 52.77 | 59.01 | 81.61 | 87.03 |
| Signed bias (pp) | 16.62 | 7.23 | -17.46 | -18.55 | -16.24 | -15.03 | 14.76 | 1.26 |
| VN1 (pp) | 101.86 | 113.20 | 75.89 | 84.30 | 71.19 | 81.26 | 103.62 | 119.00 |

##### WH177

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 85.75 | 88.80 | 51.05 | 56.38 | 48.85 | 56.16 | 88.12 | 89.07 |
| Signed bias (pp) | 29.06 | 16.53 | -18.04 | -17.54 | -16.83 | -13.68 | 29.77 | 11.32 |
| VN1 (pp) | 118.79 | 117.54 | 72.40 | 80.94 | 66.56 | 78.50 | 126.82 | 122.86 |

##### Client 18 excluding WH177

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 76.49 | 84.26 | 71.90 | 73.57 | 72.56 | 73.48 | 72.89 | 82.56 |
| Signed bias (pp) | -7.80 | -14.64 | -13.88 | -23.16 | -13.00 | -21.70 | -10.38 | -19.54 |
| VN1 (pp) | 87.74 | 101.43 | 94.68 | 101.19 | 94.42 | 96.33 | 83.27 | 104.95 |

##### Client 14

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 115.15 | 99.71 | 85.70 | 84.61 | 93.33 | 91.64 | 111.75 | 97.95 |
| Signed bias (pp) | 15.45 | -24.60 | 3.96 | -11.57 | 10.39 | -7.89 | 9.72 | -30.66 |
| VN1 (pp) | 136.21 | 124.65 | 109.58 | 105.69 | 125.23 | 116.61 | 135.04 | 129.36 |

##### Target scope (Client 18 + Client 14)

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 91.39 | 90.84 | 65.31 | 68.29 | 65.29 | 69.62 | 89.92 | 89.48 |
| Signed bias (pp) | 16.09 | -2.67 | -12.01 | -18.78 | -11.10 | -16.94 | 12.82 | -9.00 |
| VN1 (pp) | 108.32 | 108.48 | 79.87 | 87.14 | 76.39 | 86.56 | 103.63 | 111.27 |

##### Effect on full VN1 and other clients

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full VN1 | 50.47 | 50.81 | 64.05 | 65.07 | 58.12 | 60.46 | 52.14 | 51.18 |
| Full MAE | 47.17 | 47.25 | 53.10 | 53.85 | 51.63 | 52.71 | 48.61 | 48.62 |
| Full signed bias | -0.71 | -2.49 | -8.17 | -9.71 | -5.65 | -6.79 | 0.48 | -1.84 |
| Other 45 clients VN1 (includes Clients 14 and 18) | 50.92 | 50.16 | 64.94 | 66.35 | 60.35 | 63.02 | 52.89 | 51.38 |
| Non-target 43 clients VN1 | 43.94 | 43.94 | 60.04 | 60.04 | 56.04 | 56.04 | 46.30 | 46.30 |
| Client 0 VN1 | 55.92 | 55.92 | n/a | n/a | n/a | n/a | 50.19 | 50.19 |

Share of series using the naive forecast (mean over origins): Client 18 1.00/1.00/1.00/1.00; WH177 1.00/1.00/1.00/1.00; Client 14 1.00/1.00/1.00/1.00 (order: confirmation/selection/old val/old test).

##### Quarterly confirmation, Client 18

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 56.92 | 75.07 | 61.58 | 93.78 |
| 2023Q2 | 13 | 12 |  | 85.05 | 104.16 | 116.82 | 150.76 |
| 2023Q3 | 13 | 12 |  | 78.59 | 83.62 | 91.52 | 101.35 |
| 2023Q4 | 8 | 7 |  | 102.51 | 88.76 | 137.67 | 111.90 |
| 2024Q1 | 1 | 1 | <3 origins | 106.88 | 88.63 | 133.19 | 111.02 |

##### Quarterly confirmation, WH177

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 55.01 | 75.93 | 63.19 | 100.42 |
| 2023Q2 | 13 | 12 |  | 87.63 | 110.44 | 130.89 | 172.67 |
| 2023Q3 | 13 | 12 |  | 77.13 | 81.53 | 93.01 | 101.48 |
| 2023Q4 | 8 | 7 |  | 118.65 | 90.88 | 184.26 | 109.40 |
| 2024Q1 | 1 | 1 | <3 origins | 130.61 | 87.85 | 226.22 | 105.06 |

##### Quarterly confirmation, Client 18 excluding WH177

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 63.83 | 71.48 | 75.92 | 77.95 |
| 2023Q2 | 13 | 12 |  | 77.93 | 86.57 | 88.27 | 95.25 |
| 2023Q3 | 13 | 12 |  | 83.43 | 90.63 | 97.98 | 109.26 |
| 2023Q4 | 8 | 7 |  | 80.86 | 85.24 | 101.34 | 119.45 |
| 2024Q1 | 1 | 1 | <3 origins | 84.93 | 89.35 | 122.71 | 148.38 |

##### Quarterly confirmation, Client 14

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 109.55 | 95.79 | 130.37 | 127.70 |
| 2023Q2 | 13 | 12 |  | 116.78 | 97.63 | 143.36 | 119.55 |
| 2023Q3 | 13 | 12 |  | 119.73 | 104.26 | 139.51 | 121.67 |
| 2023Q4 | 8 | 7 |  | 125.80 | 109.71 | 165.13 | 151.97 |
| 2024Q1 | 1 | 1 | <3 origins | 113.30 | 96.93 | 117.83 | 146.39 |

##### Quarterly confirmation, Full

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 42.34 | 43.67 | 46.41 | 47.72 |
| 2023Q2 | 13 | 12 |  | 47.05 | 47.76 | 50.47 | 50.93 |
| 2023Q3 | 13 | 12 |  | 45.20 | 45.17 | 51.26 | 52.50 |
| 2023Q4 | 8 | 7 |  | 52.18 | 51.01 | 55.33 | 53.24 |
| 2024Q1 | 1 | 1 | <3 origins | 62.17 | 60.50 | 85.84 | 79.69 |

### Pair 2: R-drift, N1 (mean of the last 13 weeks, only when the BOCPD alarm is on)

##### Client 18

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 81.79 | 82.56 | 54.51 | 55.23 | 52.77 | 52.77 | 81.61 | 81.64 |
| Signed bias (pp) | 16.62 | 17.43 | -17.46 | -17.72 | -16.24 | -16.24 | 14.76 | 14.79 |
| VN1 (pp) | 101.86 | 103.12 | 75.89 | 76.54 | 71.19 | 71.19 | 103.62 | 103.62 |

##### WH177

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 85.75 | 86.56 | 51.05 | 52.02 | 48.85 | 48.85 | 88.12 | 88.12 |
| Signed bias (pp) | 29.06 | 29.80 | -18.04 | -17.92 | -16.83 | -16.83 | 29.77 | 29.77 |
| VN1 (pp) | 118.79 | 120.35 | 72.40 | 74.09 | 66.56 | 66.56 | 126.82 | 126.82 |

##### Client 18 excluding WH177

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 76.49 | 77.08 | 71.90 | 71.41 | 72.56 | 72.56 | 72.89 | 72.98 |
| Signed bias (pp) | -7.80 | -6.87 | -13.88 | -15.90 | -13.00 | -13.00 | -10.38 | -10.28 |
| VN1 (pp) | 87.74 | 87.47 | 94.68 | 93.37 | 94.42 | 94.42 | 83.27 | 83.26 |

##### Client 14

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 115.15 | 115.83 | 85.70 | 85.44 | 93.33 | 93.30 | 111.75 | 111.75 |
| Signed bias (pp) | 15.45 | 16.63 | 3.96 | 4.78 | 10.39 | 12.85 | 9.72 | 9.72 |
| VN1 (pp) | 136.21 | 138.08 | 109.58 | 107.76 | 125.23 | 122.74 | 135.04 | 135.04 |

##### Target scope (Client 18 + Client 14)

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE (pp) | 91.39 | 92.11 | 65.31 | 65.66 | 65.29 | 65.28 | 89.92 | 89.94 |
| Signed bias (pp) | 16.09 | 16.97 | -12.01 | -11.91 | -11.10 | -10.08 | 12.82 | 12.84 |
| VN1 (pp) | 108.32 | 109.45 | 79.87 | 80.35 | 76.39 | 75.36 | 103.63 | 103.63 |

##### Effect on full VN1 and other clients

| Metric | confirmation Before | confirmation After | selection Before | selection After | old val Before | old val After | old test Before | old test After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full VN1 | 50.47 | 50.46 | 64.05 | 64.04 | 58.12 | 58.40 | 52.14 | 52.14 |
| Full MAE | 47.17 | 47.25 | 53.10 | 53.16 | 51.63 | 51.62 | 48.61 | 48.61 |
| Full signed bias | -0.71 | -0.62 | -8.17 | -8.20 | -5.65 | -5.36 | 0.48 | 0.48 |
| Other 45 clients VN1 (includes Clients 14 and 18) | 50.92 | 50.96 | 64.94 | 64.82 | 60.35 | 60.63 | 52.89 | 52.89 |
| Non-target 43 clients VN1 | 43.94 | 43.94 | 60.04 | 60.04 | 56.04 | 56.04 | 46.30 | 46.30 |
| Client 0 VN1 | 55.92 | 55.92 | n/a | n/a | n/a | n/a | 50.19 | 50.19 |

Share of series using the naive forecast (mean over origins): Client 18 0.05/0.08/0.00/0.00; WH177 0.05/0.14/0.00/0.00; Client 14 0.05/0.14/0.25/0.00 (order: confirmation/selection/old val/old test).

##### Quarterly confirmation, Client 18

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 56.92 | 56.93 | 61.58 | 61.59 |
| 2023Q2 | 13 | 12 |  | 85.05 | 86.27 | 116.82 | 119.56 |
| 2023Q3 | 13 | 12 |  | 78.59 | 79.62 | 91.52 | 92.46 |
| 2023Q4 | 8 | 7 |  | 102.51 | 102.67 | 137.67 | 138.00 |
| 2024Q1 | 1 | 1 | <3 origins | 106.88 | 106.88 | 133.19 | 133.19 |

##### Quarterly confirmation, WH177

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 55.01 | 55.01 | 63.19 | 63.19 |
| 2023Q2 | 13 | 12 |  | 87.63 | 89.25 | 130.89 | 134.52 |
| 2023Q3 | 13 | 12 |  | 77.13 | 77.96 | 93.01 | 93.56 |
| 2023Q4 | 8 | 7 |  | 118.65 | 118.65 | 184.26 | 184.26 |
| 2024Q1 | 1 | 1 | <3 origins | 130.61 | 130.61 | 226.22 | 226.22 |

##### Quarterly confirmation, Client 18 excluding WH177

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 63.83 | 63.90 | 75.92 | 75.46 |
| 2023Q2 | 13 | 12 |  | 77.93 | 78.12 | 88.27 | 88.18 |
| 2023Q3 | 13 | 12 |  | 83.43 | 85.19 | 97.98 | 100.09 |
| 2023Q4 | 8 | 7 |  | 80.86 | 81.24 | 101.34 | 101.31 |
| 2024Q1 | 1 | 1 | <3 origins | 84.93 | 84.93 | 122.71 | 122.71 |

##### Quarterly confirmation, Client 14

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 109.55 | 109.55 | 130.37 | 130.37 |
| 2023Q2 | 13 | 12 |  | 116.78 | 118.00 | 143.36 | 146.05 |
| 2023Q3 | 13 | 12 |  | 119.73 | 120.88 | 139.51 | 142.60 |
| 2023Q4 | 8 | 7 |  | 125.80 | 125.80 | 165.13 | 165.13 |
| 2024Q1 | 1 | 1 | <3 origins | 113.30 | 113.30 | 117.83 | 117.83 |

##### Quarterly confirmation, Full

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2023Q1 | 6 | 6 |  | 42.34 | 42.34 | 46.41 | 46.40 |
| 2023Q2 | 13 | 12 |  | 47.05 | 47.17 | 50.47 | 50.53 |
| 2023Q3 | 13 | 12 |  | 45.20 | 45.31 | 51.26 | 51.31 |
| 2023Q4 | 8 | 7 |  | 52.18 | 52.19 | 55.33 | 55.35 |
| 2024Q1 | 1 | 1 | <3 origins | 62.17 | 62.17 | 85.84 | 85.84 |

## 6. Verdicts

### Pair 1: R-always N3 - did not help

| Gate item | Confirmation | Old test | Result |
| --- | ---: | ---: | --- |
| Target-scope VN1 Before to After | 108.32 to 108.48 (+0.17) | 103.63 to 111.27 (+7.64) | fail on both |
| Full VN1 Before to After | 50.47 to 50.81 (+0.35) | 52.14 to 51.18 (-0.96) | fail on confirmation |
| Non-target 43 clients | unchanged | unchanged | pass |

Selection (+7.27) and old validation (+10.17) target VN1 also got worse, so no variant passed the selection gate.
Client 18 got worse on all four partitions (VN1 +8.4 selection, +10.1 old val, +11.3 confirmation, +15.4 old test), mostly outside WH177 (+13.7 confirmation, +21.7 old test).
WH177 improved on the two holdouts (confirmation 118.79 to 117.54, old test 126.82 to 122.86) but got worse on selection and old validation (+8.5, +11.9), so the WH177 gain is regime dependent: the naive forecast helps only when the level has already dropped.
Client 14 improved on all four partitions (VN1 -3.9 selection, -8.6 old val, -11.6 confirmation, -5.7 old test), mostly by flipping its bias from positive to negative (confirmation +15.45 to -24.60) while cutting MAE (115.15 to 99.71).
That Client 14 gain is a post-hoc, single-client observation and is not a gate result; a Client-14-only rule would need its own pre-registration and a new confirmation look.
Pooled VN1 is not additive, so full VN1 moves differently from the target scope (old test full -0.96 while target +7.64).

### Pair 2: R-drift N1 - did not help

| Gate item | Confirmation | Old test | Result |
| --- | ---: | ---: | --- |
| Target-scope VN1 Before to After | 108.32 to 109.45 (+1.13) | 103.63 to 103.63 (0.00) | fail on both |
| Full VN1 Before to After | 50.47 to 50.46 (-0.01) | 52.14 to 52.14 (0.00) | pass |
| Non-target 43 clients | unchanged | unchanged | pass |

On old test the detector never fired for either target group (naive share 0.00), so the result is identical to control by construction, not an improvement.
On confirmation the detector fired for about 5 percent of target series-origins; WH177 got worse (118.79 to 120.35), likely because the alarm comes 3 weeks after the drop and the 13-week mean still lags the new level (inferred, not tested), and Client 14 got worse (136.21 to 138.08).
On selection and old validation the effect is small and mixed (target +0.48 and -1.03).
The detector reproduces E6.4 (first alarms at origins 146 and 154), so detection works; replacing the blend with a trailing mean at the moment of alarm does not add accuracy, the same lesson as the E6.4 rescaling.

### Overall

Neither pair passed the gate, and neither passed the selection gate.
Result: did not help, confirmation-informed, 1 new confirmation look.

## 7. Limits

Old test is part of confirmation, so the two holdouts are not independent.
Only the variant chosen per rule was scored on the holdouts (2 of 6 pairs), as pre-registered; the other four were not looked at on confirmation.
The pooled target scope weights Client 18 and Client 14 by their revenue; the secondary per-client rows show the two clients move in opposite directions under R-always.
Quarterly rows contain partial horizons (the 13-week window crosses a quarter boundary) for almost every quarter; quarters with fewer than 3 origins are flagged.
