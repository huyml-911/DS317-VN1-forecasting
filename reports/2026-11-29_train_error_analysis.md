# Train-Side Error Analysis of the Global GBM and the Final Group Blend (2026-11-29)

Status: pre-registration written before the first run of `scripts/eda_train_error_analysis.py`.
Results and ranked insights are appended below the pre-registration.

## Scope and leakage guard

- Read-only analysis of saved forecasts. No model is trained, nothing runs on Kaggle for this task.
- Only the 29 selection origins (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117, 118) and the old-split validation origins (79, 92, 105, 118, a subset of selection) are used. Target weeks are at most week index 130 (2023-01-02).
- The script builds file names only for the 29 selection origins from `kaggle_final_baseline/pulled/baseline_tron_nhom/du_bao/`. Confirmation (22 origins) and old-test (2023) forecast files are never opened.
- The long table is read with a week filter (week <= 2023-01-02) plus identifier columns, so no later label is materialised.
- No report, log or result that quotes confirmation, old-test or E6 numbers was opened. Allowed sources: `reports/2026-11-29_train_era_client18_14_eda.md`, `reports/2026-11-29_phase1_selection_only.md`, `reports/baseline_tron_nhom_hai_cach_chia.md`, `results/goi_demo_VN1.zip`.
- Confirmation was not scored and remains untouched.

## Data units

- Source CSV: one row is one series (Client, Warehouse, Product) with weekly columns. Not opened here.
- Long table `clean/vn1_long.parquet`: one row is one series in one week. Columns used: `client`, `warehouse`, `product` (int64), `unique_id` (string), `week` (timestamp, Monday), `sales` (int64 units), `revenue` (float64, sales times price, the forecast target).
- Saved forecast file `o<origin>.npz`: arrays of shape 15,053 series by 13 horizons: `gbm`, `chronos2`, `naive`, `tsb`, `actual`, `valid` (not in the flat period), and `group` (demand class code at the origin).
- Analysis cell: one (series, target week) pair of one origin.
- One real record: series `18_177_10125`, week 2021-08-30, sales 52, price 135.18, revenue 7029.48.

## Forecasts used

- "Blend" is the final group blend, rebuilt from the saved GBM, Chronos-2, naive and TSB arrays with the published group weights in `results/goi_demo_VN1.zip`. Every breakdown table uses the blend.
- "GBM" is the plain global GBM forecast inside that blend (saved array `gbm`). It appears in the headline table, the demand-class table and the reproduction check only.
- Reproduction check (stop if it fails): blend full VN1 58.12 on old validation and 64.05 on selection, within 0.006.

## Scoring definition

Per origin: MAE is the sum of absolute errors over the sum of actual revenue in the scope, bias is the sum of signed errors (forecast minus actual) over the same actual revenue, VN1 = MAE + absolute bias, all revenue weighted.
Tables show the mean over origins of MAE, signed bias and VN1.
For a breakdown (quarter, year, event stratum, month, horizon, demand class) the errors are aggregated within each origin and stratum first, VN1 is computed for that origin-stratum, and the origin-stratum values are averaged. The number of contributing origins is shown, strata with fewer than 3 origins are flagged with a star, and for calendar periods the origins whose 13-week horizon crosses the period boundary are counted as partial.

## Scopes

Top 10 clients by revenue share computed on weeks up to 130, the rest of the clients, full VN1, and two focus scopes WH177 (Client 18, warehouse 177) and Client 18 excluding WH177.
Client 0 is shown only if it is in the top 10 and is marked with a star because its labels are not trusted at these origins (E4.0).

## Breakdowns

1. Target calendar quarter and year (quarter of the Monday that starts the target week).
2. Season: event weeks, non-event Q4 weeks and other weeks, plus month of year. An event week is a warehouse event week under the E7.1 rule (weeks up to 130 only): the week has at least 10 active series in the warehouse and at least 40 percent of them are lump cells; a lump cell has revenue above 0 and at least 2 times the series mean of the previous 13 weeks. The rule reproduces the 16 WH177 event weeks of the train-era EDA, which the script asserts. Here the flag labels the target week retrospectively for evaluation, it is not a forecast feature.
3. Horizon 1 to 13.
4. Demand class assigned by the repo at each origin (smooth, erratic, intermittent, lumpy, new, plus the three residual classes).
5. Decomposition per scope and origin:
   - zero-actual cells (share of absolute error);
   - lump cells (share of absolute error);
   - the 100 largest lump cells per origin and scope (share of absolute error and of revenue);
   - new series (no sale ever before the origin) and reactivated series (sold before, none in the 13 weeks before the origin), each as share of absolute error and of revenue; the revenue share is the cost floor of any history-only model that forecasts zero for them;
   - level versus shape: VN1 = 2 x abs bias (level) + (week-aggregate MAE minus abs bias) (weekly profile) + (MAE minus week-aggregate MAE) (series mix), plus an oracle VN1 with the scope forecast rescaled to the actual total of each origin, giving the ceiling gain of an exact level.

## Pre-registered rules for the insights

- An error source is "material" when it carries at least 10 percent of the scope absolute error or at least 5 VN1 points, on selection, and keeps the same sign and ranking on old validation.
- "Floor" means error that no history-only model can remove: the revenue share of new and reactivated series, and zero-actual cells whose forecast is the only error. "Fixable" means level or weekly-profile error that an oracle rescaling would remove, or error concentrated in a stratum that a known-in-advance feature could describe.
- Every insight states the evidence and what would falsify it.
- Checks of the train-era EDA claims (confirmed when the condition holds on selection, contradicted otherwise):
  - WH177 blend bias is at most -10 percent (EDA quoted about -18 percent);
  - new plus reactivated revenue share of Client 18 excluding WH177 is at least 5 percent (EDA quoted 10.3 percent) and of WH177 and Client 14 is below 5 percent;
  - WH177 event-week VN1 exceeds its non-event VN1 by at least 10 points (EDA: synchronised events are the source of lumps);
  - Client 14 blend VN1 in 2022Q4 exceeds its 2022Q2 value by at least 15 points (EDA: Client 14 weakness appears late in 2022);
  - the level part (2 x abs bias) is at least 25 percent of WH177 VN1 (EDA reading that headroom is timing and bias, not only level).
- Single deterministic forecast set, no uncertainty estimate: differences below about 1 VN1 point between strata with few origins should be read as noise.

## Results

Every number comes from `scripts/eda_train_error_analysis.py` (run from the project root, 29 selection origins and the 4 old validation origins, target weeks up to 130).
The reproduction check passed: the rebuilt blend scores 58.1201 on old validation and 64.0467 on selection.
The plain global GBM scores 58.08 and 64.42, so the blend gains only 0.37 points on selection and loses 0.04 on old validation: almost all of the blend error is GBM error.
All values are percent.
The tables for month of year, horizon and the old-validation variants of those two are limited to selection (29 origins) for length; the script prints the old-validation versions too.
Client 0 is marked with a star because its labels are not trusted at these origins.

Client 0 is marked with * because its labels are not trusted at these origins (E4.0); it is shown for information only.

### Reproduction check

The blend is rebuilt from the saved GBM, Chronos-2, naive and TSB arrays with the published group weights and scored with the repo definition.

| Split | Published full VN1 | Blend recomputed | Plain GBM recomputed |
| --- | ---: | ---: | ---: |
| Old validation | 58.12 | 58.1201 | 58.0833 |
| Selection | 64.05 | 64.0467 | 64.4224 |

### Headline: top 10 revenue contributors and the rest

Top 10 clients are ranked by revenue share on weeks up to 130 (share column in the next table). Blend is the final group blend, GBM is the plain global GBM used inside it. Values are percent, means over origins (VN1 = MAE + absolute bias per origin).

| Split | Scope | Target revenue share | Share of abs error (blend) | Blend MAE | Blend bias | Blend VN1 | GBM MAE | GBM bias | GBM VN1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Full | 100.0% | 100.0% | 51.63 | -5.65 | 58.12 | 53.13 | -3.93 | 58.08 |
| old validation | Client 0* | 8.4% | 9.6% | 63.70 | 20.29 | 83.99 | 65.99 | 24.16 | 90.15 |
| old validation | Client 18 | 15.0% | 15.4% | 52.77 | -16.24 | 71.19 | 52.90 | -19.08 | 71.98 |
| old validation | Client 41 | 11.5% | 6.9% | 30.81 | -1.76 | 35.54 | 32.33 | -0.28 | 38.81 |
| old validation | Client 14 | 9.5% | 15.3% | 93.33 | 10.39 | 125.23 | 95.99 | 15.94 | 130.86 |
| old validation | Client 38 | 10.0% | 5.2% | 26.65 | -15.92 | 42.57 | 26.86 | -15.10 | 41.96 |
| old validation | Client 22 | 7.0% | 5.4% | 39.08 | -1.04 | 63.64 | 38.98 | -1.81 | 62.09 |
| old validation | Client 30 | 4.5% | 6.1% | 70.81 | -9.67 | 91.86 | 71.23 | -15.80 | 95.72 |
| old validation | Client 42 | 5.5% | 4.4% | 41.42 | -6.75 | 55.75 | 42.37 | -5.43 | 55.27 |
| old validation | Client 5 | 4.4% | 5.2% | 59.02 | -8.63 | 67.65 | 62.32 | -2.61 | 69.42 |
| old validation | Client 16 | 2.6% | 3.5% | 69.39 | 12.60 | 98.56 | 75.17 | 19.51 | 105.71 |
| old validation | Rest (non-top-10 clients) | 21.6% | 23.0% | 54.91 | -9.96 | 64.87 | 57.24 | -5.88 | 64.63 |
| old validation | WH177 | 12.5% | 11.9% | 48.85 | -16.83 | 66.56 | 49.36 | -19.29 | 68.65 |
| old validation | Client 18 excl. WH177 | 2.5% | 3.5% | 72.56 | -13.00 | 94.42 | 70.67 | -17.79 | 93.12 |
| selection | Full | 100.0% | 100.0% | 53.10 | -8.17 | 64.05 | 54.17 | -8.46 | 64.42 |
| selection | Client 0* | 6.3% | 7.4% | 62.17 | 18.53 | 80.70 | 61.72 | 18.38 | 80.10 |
| selection | Client 18 | 15.7% | 16.2% | 54.51 | -17.46 | 75.89 | 55.12 | -21.24 | 78.10 |
| selection | Client 41 | 11.8% | 7.2% | 32.84 | -5.62 | 41.76 | 34.10 | -4.66 | 43.65 |
| selection | Client 14 | 9.8% | 15.0% | 85.70 | 3.96 | 109.58 | 88.40 | 9.36 | 114.86 |
| selection | Client 38 | 9.4% | 4.9% | 27.60 | -16.34 | 43.95 | 28.26 | -15.89 | 44.15 |
| selection | Client 22 | 7.3% | 5.2% | 36.76 | -3.82 | 56.71 | 37.51 | -5.45 | 57.72 |
| selection | Client 30 | 5.4% | 7.5% | 75.87 | -3.07 | 106.11 | 72.58 | -17.24 | 101.43 |
| selection | Client 42 | 5.5% | 4.6% | 45.39 | -7.75 | 64.03 | 47.19 | -5.11 | 65.52 |
| selection | Client 5 | 4.6% | 5.4% | 63.02 | -12.58 | 80.09 | 64.00 | -12.33 | 79.68 |
| selection | Client 16 | 2.9% | 4.0% | 72.55 | 8.44 | 102.03 | 74.91 | 11.14 | 104.46 |
| selection | Rest (non-top-10 clients) | 21.4% | 22.6% | 55.60 | -9.83 | 67.13 | 57.94 | -7.38 | 69.01 |
| selection | WH177 | 13.1% | 12.7% | 51.05 | -18.04 | 72.40 | 51.91 | -21.75 | 75.22 |
| selection | Client 18 excl. WH177 | 2.6% | 3.5% | 71.90 | -13.88 | 94.68 | 71.25 | -17.93 | 95.72 |

### Revenue share of the top 10 clients (weeks up to 130)

| Client | Revenue share |
| --- | ---: |
| Client 0* | 32.0% |
| Client 18 | 13.3% |
| Client 41 | 8.5% |
| Client 14 | 6.8% |
| Client 38 | 5.7% |
| Client 22 | 5.6% |
| Client 30 | 5.3% |
| Client 42 | 3.7% |
| Client 5 | 3.2% |
| Client 16 | 2.3% |
| Rest | 13.6% |

### Blend VN1 by target calendar quarter

Weekly errors are aggregated within origin and period with actual-revenue weights, VN1 = period MAE plus absolute period bias, averaged over origins. A star marks fewer than 3 contributing origins. The last row gives origin counts, with partial-horizon origins (the 13-week horizon crosses the period boundary) in brackets. 2023 holds the single week 2023-01-02.

| Split | Scope | 2021Q4 | 2022Q1 | 2022Q2 | 2022Q3 | 2022Q4 | 2023Q1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Full | - | 50.5* | 56.5* | 61.4* | 63.7* | 81.7* |
| old validation | Client 0* | - | n/a | n/a | 91.1* | 69.6* | 51.6* |
| old validation | Client 18 | - | 56.6* | 60.2* | 71.3* | 81.2* | 113.7* |
| old validation | Client 41 | - | 33.0* | 35.8* | 45.1* | 43.6* | 55.8* |
| old validation | Client 14 | - | 89.1* | 90.5* | 117.1* | 169.1* | 115.9* |
| old validation | Client 38 | - | 44.6* | 43.8* | 52.2* | 48.5* | 76.1* |
| old validation | Client 22 | - | 83.7* | 84.8* | 55.5* | 57.9* | 100.2* |
| old validation | Client 30 | - | 88.1* | 117.9* | 94.5* | 107.6* | 98.9* |
| old validation | Client 42 | - | 41.0* | 46.7* | 54.6* | 70.3* | 88.5* |
| old validation | Client 5 | - | 73.8* | 85.0* | 66.9* | 63.9* | 66.3* |
| old validation | Client 16 | - | 89.2* | 94.2* | 107.8* | 121.7* | 70.5* |
| old validation | Rest (non-top-10 clients) | - | 50.3* | 60.2* | 68.8* | 76.6* | 102.9* |
| old validation | WH177 | - | 49.8* | 52.0* | 67.5* | 76.5* | 113.5* |
| old validation | Client 18 excl. WH177 | - | 91.5* | 105.6* | 90.6* | 112.3* | 114.7* |
| old validation | Origins (partial horizon) | - | 1 (1) | 2 (2) | 2 (2) | 2 (2) | 1 (1) |
| selection | Full | 102.9 | 64.7 | 52.0 | 59.3 | 63.8 | 81.7* |
| selection | Client 0* | n/a | n/a | n/a | 86.4 | 70.7 | 51.6* |
| selection | Client 18 | 112.9 | 75.1 | 57.9 | 70.1 | 84.3 | 113.7* |
| selection | Client 41 | 74.0 | 39.5 | 34.9 | 41.7 | 42.1 | 55.8* |
| selection | Client 14 | 99.3 | 83.5 | 89.2 | 119.9 | 180.9 | 115.9* |
| selection | Client 38 | 39.4 | 53.2 | 38.0 | 42.5 | 43.7 | 76.1* |
| selection | Client 22 | 69.0 | 63.0 | 54.8 | 42.1 | 54.7 | 100.2* |
| selection | Client 30 | 140.1 | 121.1 | 84.5 | 101.0 | 106.3 | 98.9* |
| selection | Client 42 | 127.8 | 65.1 | 49.1 | 53.8 | 69.3 | 88.5* |
| selection | Client 5 | 146.4 | 93.6 | 73.2 | 57.5 | 67.9 | 66.3* |
| selection | Client 16 | 219.6 | 100.9 | 75.1 | 96.4 | 90.8 | 70.5* |
| selection | Rest (non-top-10 clients) | 91.6 | 65.5 | 59.6 | 61.2 | 78.4 | 102.9* |
| selection | WH177 | 112.2 | 72.1 | 54.7 | 66.8 | 78.2 | 113.5* |
| selection | Client 18 excl. WH177 | 125.2 | 92.6 | 80.7 | 88.9 | 112.1 | 114.7* |
| selection | Origins (partial horizon) | 6 (6) | 13 (12) | 13 (12) | 13 (12) | 8 (7) | 1 (1) |

### Blend VN1 by target calendar year

Weekly errors are aggregated within origin and period with actual-revenue weights, VN1 = period MAE plus absolute period bias, averaged over origins. A star marks fewer than 3 contributing origins. The last row gives origin counts, with partial-horizon origins (the 13-week horizon crosses the period boundary) in brackets. 2023 holds the single week 2023-01-02.

| Split | Scope | 2021 | 2022 | 2023 |
| --- | --- | ---: | ---: | ---: |
| old validation | Full | - | 57.9 | 81.7* |
| old validation | Client 0* | - | 85.6 | 51.6* |
| old validation | Client 18 | - | 70.9 | 113.7* |
| old validation | Client 41 | - | 36.0 | 55.8* |
| old validation | Client 14 | - | 127.2 | 115.9* |
| old validation | Client 38 | - | 41.5 | 76.1* |
| old validation | Client 22 | - | 62.9 | 100.2* |
| old validation | Client 30 | - | 91.9 | 98.9* |
| old validation | Client 42 | - | 55.5 | 88.5* |
| old validation | Client 5 | - | 67.9 | 66.3* |
| old validation | Client 16 | - | 98.8 | 70.5* |
| old validation | Rest (non-top-10 clients) | - | 64.5 | 102.9* |
| old validation | WH177 | - | 66.2 | 113.5* |
| old validation | Client 18 excl. WH177 | - | 94.5 | 114.7* |
| old validation | Origins (partial horizon) | - | 4 (1) | 1 (1) |
| selection | Full | 102.9 | 62.2 | 81.7* |
| selection | Client 0* | n/a | 81.0 | 51.6* |
| selection | Client 18 | 112.9 | 72.9 | 113.7* |
| selection | Client 41 | 74.0 | 39.9 | 55.8* |
| selection | Client 14 | 99.3 | 109.1 | 115.9* |
| selection | Client 38 | 39.4 | 48.0 | 76.1* |
| selection | Client 22 | 69.0 | 56.5 | 100.2* |
| selection | Client 30 | 140.1 | 107.5 | 98.9* |
| selection | Client 42 | 127.8 | 62.6 | 88.5* |
| selection | Client 5 | 146.4 | 79.6 | 66.3* |
| selection | Client 16 | 219.6 | 96.3 | 70.5* |
| selection | Rest (non-top-10 clients) | 91.6 | 67.0 | 102.9* |
| selection | WH177 | 112.2 | 69.1 | 113.5* |
| selection | Client 18 excl. WH177 | 125.2 | 93.0 | 114.7* |
| selection | Origins (partial horizon) | 6 (6) | 29 (7) | 1 (1) |

### Blend MAE and bias by target quarter, old validation (4 origins)

| Quarter | Origins | Full MAE | Full bias | Client 18 MAE | Client 18 bias | Client 14 MAE | Client 14 bias |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | 1 | 48.9 | 1.6 | 52.9 | 3.7 | 64.8 | -24.2 |
| 2022Q2 | 2 | 52.0 | -1.8 | 50.1 | 3.3 | 70.0 | -20.5 |
| 2022Q3 | 2 | 53.7 | -7.7 | 50.6 | -20.7 | 87.7 | 3.9 |
| 2022Q4 | 2 | 55.8 | -8.0 | 61.4 | -18.7 | 123.7 | 45.3 |
| 2023Q1 | 1 | 57.2 | -24.5 | 66.3 | -47.4 | 101.7 | 14.3 |

### Blend MAE and bias by target quarter, selection (29 origins)

| Quarter | Origins | Full MAE | Full bias | Client 18 MAE | Client 18 bias | Client 14 MAE | Client 14 bias |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | 6 | 63.5 | -18.4 | 64.6 | -32.7 | 77.4 | 8.2 |
| 2022Q1 | 13 | 51.7 | -7.7 | 56.6 | -8.6 | 65.3 | -18.2 |
| 2022Q2 | 13 | 47.5 | -3.2 | 49.3 | 2.2 | 67.6 | -17.6 |
| 2022Q3 | 13 | 52.2 | -4.7 | 48.7 | -19.4 | 97.9 | 18.0 |
| 2022Q4 | 8 | 56.5 | -7.3 | 59.3 | -24.8 | 128.7 | 52.2 |
| 2023Q1 | 1 | 57.2 | -24.5 | 66.3 | -47.4 | 101.7 | 14.3 |

### Season strata: event weeks, non-event Q4 weeks, other weeks

Event weeks follow the E7.1 pre-registered rule (at least 40 percent of at least 10 active series of the warehouse lump together, lump = revenue at least 2 times the previous 13-week mean), applied here as retrospective labels of the target week. Each stratum is aggregated within origin, then averaged over origins containing it.

| Split | Scope | event weeks: VN1 / bias (revenue share; abs error share) | non-event Q4 weeks: VN1 / bias (revenue share; abs error share) | non-event non-Q4 weeks: VN1 / bias (revenue share; abs error share) |
| --- | --- | ---: | ---: | ---: |
| old validation | Full | 121.8 / -41.6 (10%; 14%) | 56.7 / -0.6 (18%; 17%) | 58.9 / -7.6 (71%; 69%) |
| old validation | Client 0* | 137.2 / -61.9 (4%; 4%) | 75.3 / 14.8 (25%; 25%) | 73.7 / 17.3 (21%; 21%) |
| old validation | Client 18 | 123.5 / -32.8 (20%; 23%) | 72.4 / -12.1 (12%; 11%) | 69.1 / -14.7 (69%; 66%) |
| old validation | Client 41 | 82.5 / -24.6 (2%; 4%) | 42.9 / 6.7 (23%; 22%) | 38.9 / -6.7 (75%; 74%) |
| old validation | Client 14 | 121.5 / 14.8 (8%; 7%) | 181.2 / 52.5 (18%; 20%) | 105.4 / -3.2 (73%; 73%) |
| old validation | Client 38 | 71.7 / -21.6 (1%; 1%) | 48.5 / -19.7 (24%; 23%) | 50.8 / -20.8 (75%; 75%) |
| old validation | Client 22 | 100.9 / -27.1 (7%; 9%) | 51.0 / -17.3 (18%; 15%) | 70.7 / -5.3 (75%; 75%) |
| old validation | Client 30 | 115.3 / -33.3 (23%; 23%) | 105.1 / -27.0 (6%; 6%) | 89.4 / -5.1 (71%; 71%) |
| old validation | Client 42 | 127.4 / -60.5 (8%; 10%) | 58.0 / -12.0 (17%; 15%) | 57.9 / -8.5 (75%; 75%) |
| old validation | Client 5 | 79.1 / -21.2 (12%; 13%) | 66.1 / 8.9 (16%; 15%) | 67.8 / -5.2 (73%; 73%) |
| old validation | Client 16 | 112.7 / -26.0 (17%; 20%) | 105.9 / 30.3 (12%; 11%) | 87.2 / 20.5 (71%; 70%) |
| old validation | Rest (non-top-10 clients) | 122.7 / -37.1 (15%; 22%) | 65.3 / -12.2 (18%; 16%) | 66.7 / -10.1 (67%; 62%) |
| old validation | WH177 | 126.0 / -59.8 (18%; 22%) | 70.7 / -11.7 (12%; 12%) | 65.4 / -16.0 (70%; 66%) |
| old validation | Client 18 excl. WH177 | 122.2 / -29.1 (26%; 26%) | 103.0 / -20.1 (10%; 10%) | 89.6 / -7.5 (64%; 64%) |
| selection | Full | 123.2 / -44.0 (12%; 16%) | 70.5 / -0.7 (20%; 19%) | 58.9 / -4.4 (67%; 65%) |
| selection | Client 0* | 145.1 / -65.9 (2%; 3%) | 75.0 / 15.6 (17%; 16%) | 86.1 / 23.9 (19%; 19%) |
| selection | Client 18 | 125.7 / -42.8 (22%; 26%) | 81.1 / -14.6 (15%; 15%) | 62.6 / -6.5 (63%; 59%) |
| selection | Client 41 | 90.5 / -31.3 (2%; 3%) | 54.5 / -1.9 (27%; 28%) | 38.8 / -5.7 (71%; 69%) |
| selection | Client 14 | 121.8 / -11.9 (6%; 6%) | 153.5 / 43.0 (20%; 22%) | 96.7 / -4.3 (73%; 72%) |
| selection | Client 38 | 80.8 / -26.6 (1%; 1%) | 41.9 / -10.5 (26%; 27%) | 47.5 / -19.1 (73%; 72%) |
| selection | Client 22 | 93.3 / -31.5 (7%; 9%) | 55.2 / -19.4 (23%; 22%) | 54.5 / -0.3 (70%; 69%) |
| selection | Client 30 | 116.8 / -36.8 (29%; 29%) | 112.7 / -13.0 (5%; 5%) | 103.0 / 8.4 (66%; 66%) |
| selection | Client 42 | 137.2 / -57.2 (10%; 13%) | 85.8 / 2.2 (20%; 19%) | 58.6 / -5.2 (70%; 68%) |
| selection | Client 5 | 99.2 / -36.5 (15%; 17%) | 100.5 / 14.5 (16%; 16%) | 77.4 / -10.4 (68%; 68%) |
| selection | Client 16 | 181.8 / -0.4 (16%; 18%) | 145.6 / 18.4 (18%; 18%) | 91.9 / 18.7 (65%; 64%) |
| selection | Rest (non-top-10 clients) | 124.1 / -39.1 (16%; 23%) | 68.7 / -5.9 (21%; 18%) | 59.3 / -5.8 (64%; 58%) |
| selection | WH177 | 133.4 / -63.9 (20%; 25%) | 78.2 / -16.1 (15%; 16%) | 59.5 / -7.7 (64%; 60%) |
| selection | Client 18 excl. WH177 | 121.2 / -37.4 (28%; 28%) | 102.6 / -5.2 (12%; 12%) | 85.3 / -0.1 (60%; 59%) |

### Blend VN1 by month of year of the target week, selection (29 origins)

A star marks fewer than 3 contributing origins. Months combine the same month of different years within the split.

| Month | Origins | Full | Rest (non-top-10 clients) | Client 18 | WH177 | Client 18 excl. WH177 | Client 14 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10 | 71.1 | 71.9 | 83.5 | 81.0 | 95.5 | 84.9 |
| 2 | 8 | 60.5 | 56.8 | 67.9 | 63.9 | 94.8 | 86.1 |
| 3 | 8 | 58.0 | 59.8 | 69.8 | 65.9 | 96.3 | 89.0 |
| 4 | 9 | 50.1 | 54.7 | 56.4 | 53.6 | 86.3 | 84.3 |
| 5 | 9 | 54.4 | 57.9 | 53.1 | 48.0 | 75.8 | 92.8 |
| 6 | 8 | 51.3 | 64.0 | 59.6 | 58.4 | 73.6 | 85.9 |
| 7 | 9 | 63.2 | 61.4 | 94.0 | 92.6 | 102.5 | 122.5 |
| 8 | 9 | 54.6 | 63.7 | 52.4 | 45.9 | 85.0 | 114.0 |
| 9 | 8 | 58.2 | 59.5 | 52.3 | 46.9 | 80.9 | 140.2 |
| 10 | 10 | 53.2 | 62.1 | 71.4 | 63.9 | 103.6 | 137.1 |
| 11 | 9 | 86.1 | 89.1 | 108.9 | 106.6 | 120.8 | 172.4 |
| 12 | 9 | 99.9 | 97.7 | 110.4 | 109.2 | 121.7 | 181.7 |

### Blend VN1 and bias by selection origin

| Origin | Target weeks | Old validation | Full VN1 | Full bias | Client 18 VN1 | Client 18 bias | Client 14 VN1 | Client 14 bias |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 66 | 2021-10-11 to 2022-01-03 |  | 105.7 | -42.8 | 129.6 | -60.7 | 74.0 | -4.0 |
| 68 | 2021-10-25 to 2022-01-17 |  | 104.7 | -42.2 | 122.6 | -54.3 | 77.3 | -7.1 |
| 70 | 2021-11-08 to 2022-01-31 |  | 95.5 | -36.9 | 116.9 | -49.1 | 83.0 | -14.4 |
| 72 | 2021-11-22 to 2022-02-14 |  | 88.4 | -31.0 | 106.7 | -42.5 | 87.1 | -20.1 |
| 74 | 2021-12-06 to 2022-02-28 |  | 62.4 | 3.6 | 67.2 | 6.0 | 98.4 | 19.5 |
| 76 | 2021-12-20 to 2022-03-14 |  | 106.0 | 31.2 | 115.0 | 38.5 | 83.3 | -18.1 |
| 78 | 2022-01-03 to 2022-03-28 |  | 54.8 | 1.3 | 63.3 | 8.0 | 89.5 | -23.6 |
| 79 | 2022-01-10 to 2022-04-04 | yes | 51.3 | 1.7 | 57.4 | 4.4 | 89.8 | -24.1 |
| 81 | 2022-01-24 to 2022-04-18 |  | 50.2 | -3.4 | 52.2 | -3.2 | 91.6 | -25.2 |
| 83 | 2022-02-07 to 2022-05-02 |  | 52.1 | -4.5 | 61.9 | -11.8 | 91.0 | -24.5 |
| 85 | 2022-02-21 to 2022-05-16 |  | 52.4 | -5.0 | 57.6 | -6.4 | 90.5 | -24.6 |
| 87 | 2022-03-07 to 2022-05-30 |  | 53.0 | -7.3 | 53.8 | -6.2 | 94.2 | -27.8 |
| 89 | 2022-03-21 to 2022-06-13 |  | 52.6 | -7.4 | 57.4 | -11.4 | 87.0 | -21.5 |
| 91 | 2022-04-04 to 2022-06-27 |  | 51.0 | -4.2 | 47.0 | -0.7 | 82.2 | -17.9 |
| 92 | 2022-04-11 to 2022-07-04 | yes | 52.8 | -6.6 | 52.8 | -7.7 | 82.6 | -18.9 |
| 94 | 2022-04-25 to 2022-07-18 |  | 57.5 | -9.0 | 74.7 | -23.2 | 77.1 | -10.7 |
| 96 | 2022-05-09 to 2022-08-01 |  | 55.5 | -6.1 | 66.5 | -15.8 | 78.7 | -6.3 |
| 98 | 2022-05-23 to 2022-08-15 |  | 56.6 | -6.7 | 72.3 | -22.0 | 87.1 | 5.1 |
| 100 | 2022-06-06 to 2022-08-29 |  | 56.4 | -4.8 | 75.6 | -24.4 | 132.2 | 32.0 |
| 102 | 2022-06-20 to 2022-09-12 |  | 56.7 | -4.2 | 66.9 | -14.8 | 103.6 | 9.3 |
| 104 | 2022-07-04 to 2022-09-26 |  | 58.1 | -5.5 | 78.8 | -27.3 | 134.6 | 27.2 |
| 105 | 2022-07-11 to 2022-10-03 | yes | 58.0 | -5.1 | 75.2 | -22.5 | 144.0 | 33.4 |
| 107 | 2022-07-25 to 2022-10-17 |  | 52.9 | -3.4 | 57.4 | -12.9 | 114.1 | 13.5 |
| 109 | 2022-08-08 to 2022-10-31 |  | 51.2 | 0.8 | 53.3 | -4.8 | 110.2 | 11.8 |
| 111 | 2022-08-22 to 2022-11-14 |  | 54.1 | 1.5 | 57.1 | -8.5 | 149.2 | 35.9 |
| 113 | 2022-09-05 to 2022-11-28 |  | 62.4 | -8.4 | 84.0 | -28.7 | 180.6 | 52.7 |
| 115 | 2022-09-19 to 2022-12-12 |  | 65.4 | -9.0 | 82.5 | -27.5 | 213.3 | 70.4 |
| 117 | 2022-10-03 to 2022-12-26 |  | 69.1 | -11.2 | 95.6 | -37.6 | 167.2 | 41.8 |
| 118 | 2022-10-10 to 2023-01-02 | yes | 70.4 | -12.6 | 99.3 | -39.1 | 184.5 | 51.1 |

### Blend VN1 by horizon (weeks ahead), selection (29 origins)

| Scope | h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8 | h9 | h10 | h11 | h12 | h13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 48.7 | 54.0 | 56.8 | 60.4 | 62.2 | 65.6 | 66.6 | 70.5 | 68.4 | 71.9 | 69.4 | 73.3 | 70.4 |
| Rest (non-top-10 clients) | 47.4 | 53.3 | 56.8 | 60.4 | 63.2 | 67.3 | 69.4 | 72.6 | 73.0 | 76.3 | 75.4 | 78.0 | 78.5 |
| Client 18 | 60.3 | 61.5 | 61.9 | 69.1 | 67.0 | 73.7 | 74.9 | 81.1 | 73.5 | 79.1 | 74.8 | 83.4 | 76.8 |
| WH177 | 56.5 | 58.5 | 58.7 | 66.4 | 63.1 | 70.7 | 70.7 | 78.0 | 69.5 | 75.3 | 70.0 | 79.7 | 72.2 |
| Client 18 excl. WH177 | 81.6 | 82.9 | 87.4 | 90.1 | 89.7 | 94.5 | 99.5 | 99.4 | 102.1 | 100.9 | 106.3 | 108.5 | 105.4 |
| Client 14 | 96.4 | 106.7 | 110.7 | 111.4 | 115.5 | 120.3 | 125.1 | 125.8 | 138.3 | 145.5 | 150.9 | 146.9 | 145.4 |

### Blend bias by horizon, selection (29 origins)

| Scope | h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8 | h9 | h10 | h11 | h12 | h13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | -2.5 | -4.4 | -2.7 | -7.5 | -5.5 | -9.0 | -6.6 | -11.2 | -6.3 | -9.9 | -6.3 | -8.2 | -8.6 |
| Rest (non-top-10 clients) | -1.3 | -2.0 | -4.3 | -6.6 | -7.3 | -9.8 | -9.3 | -12.3 | -10.8 | -13.3 | -11.6 | -13.7 | -13.4 |
| Client 18 | -8.5 | -10.3 | -5.0 | -12.4 | -7.5 | -12.9 | -10.0 | -16.6 | -8.5 | -16.6 | -9.1 | -14.3 | -10.9 |
| WH177 | -8.0 | -10.6 | -4.8 | -13.0 | -6.9 | -13.5 | -9.9 | -17.1 | -8.8 | -17.4 | -10.0 | -15.2 | -11.6 |
| Client 18 excl. WH177 | -8.4 | -6.3 | -3.6 | -6.8 | -8.6 | -7.1 | -7.8 | -11.5 | -4.6 | -10.5 | -2.2 | -7.5 | -5.8 |
| Client 14 | 3.9 | 5.6 | 9.8 | 4.9 | 10.6 | 7.4 | 11.7 | 7.1 | 19.8 | 20.6 | 24.3 | 17.9 | 17.4 |

### By demand class (Syntetos-Boylan class at the origin), old validation (4 origins)

The class is the one the repo assigns at each origin (smooth, erratic, intermittent, lumpy; new = age below 26 weeks; dormant = no sale for 26 weeks; no_price; not_launched). The GBM does not forecast the dormant class.

| Class | Target revenue share | Share of abs error | Blend MAE | Blend bias | Blend VN1 | GBM VN1 | Client 18 blend VN1 | Client 0 share of class revenue | Contribution to full bias (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| smooth | 45.0% | 30.2% | 34.50 | -4.49 | 39.25 | 39.40 | 54.74 | 0% | -1.85 |
| erratic | 20.6% | 21.5% | 54.00 | -1.91 | 64.19 | 65.32 | 74.68 | 0% | -0.36 |
| intermittent | 5.4% | 7.6% | 73.18 | -9.50 | 82.68 | 83.82 | 83.86 | 0% | -0.46 |
| lumpy | 6.1% | 9.7% | 82.47 | -10.18 | 92.94 | 99.33 | 91.94 | 0% | -0.68 |
| new | 16.3% | 20.9% | 66.31 | -2.95 | 74.17 | 78.81 | 114.23 | 17% | 0.20 |
| dormant | 0.2% | 0.3% | 105.31 | -94.02 | 199.33 | 200.00 | 229.53 | 0% | -0.15 |
| no_price | 0.0% | 0.0% | 265.20 | 109.27 | 428.36 | 499.42 | n/a | 0% | -0.00 |
| not_launched | 6.5% | 9.7% | 92.54 | -76.79 | 169.33 | 169.36 | 200.00 | 20% | -2.34 |

### By demand class (Syntetos-Boylan class at the origin), selection (29 origins)

The class is the one the repo assigns at each origin (smooth, erratic, intermittent, lumpy; new = age below 26 weeks; dormant = no sale for 26 weeks; no_price; not_launched). The GBM does not forecast the dormant class.

| Class | Target revenue share | Share of abs error | Blend MAE | Blend bias | Blend VN1 | GBM VN1 | Client 18 blend VN1 | Client 0 share of class revenue | Contribution to full bias (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| smooth | 44.0% | 29.2% | 35.15 | -5.43 | 41.57 | 42.32 | 55.76 | 0% | -2.14 |
| erratic | 21.9% | 23.3% | 56.59 | -5.29 | 71.05 | 73.17 | 78.96 | 0% | -1.38 |
| intermittent | 5.2% | 7.3% | 73.34 | -10.10 | 84.02 | 85.36 | 98.54 | 0% | -0.51 |
| lumpy | 6.5% | 10.3% | 85.52 | -10.78 | 103.46 | 104.23 | 95.06 | 0% | -0.84 |
| new | 15.9% | 19.8% | 66.87 | -6.08 | 79.90 | 82.33 | 107.66 | 10% | -0.80 |
| dormant | 0.2% | 0.4% | 104.38 | -94.82 | 199.20 | 200.00 | 263.44 | 0% | -0.19 |
| no_price | 0.0% | 0.0% | 271.80 | 126.51 | 453.02 | 541.43 | n/a | 0% | -0.00 |
| not_launched | 6.4% | 9.7% | 93.11 | -78.18 | 172.19 | 171.96 | 200.00 | 19% | -2.31 |

### Error decomposition by cell type (share of absolute error; share of actual revenue in brackets where relevant)

Zero-actual cells are valid cells with no sales (all their error is over-forecast). New = no sale ever before the origin; reactivated = sold before but not in the 13 weeks before the origin. Shares are means over origins of the cell-set absolute error over the scope absolute error. Cell sets overlap (a new series can also lump), so shares do not add to 100 percent.

| Split | Scope | Zero-actual cells | Lump cells (at least 2x trailing 13-week mean) | Top-100 lump cells per origin (revenue share) | New series (revenue share) | Reactivated series (revenue share) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| old validation | Full | 12.2% | 28.8% | 7.5% (5.8%) | 5.8% (3.1%) | 1.0% (0.4%) |
| old validation | Client 0* | 6.4% | 24.7% | 22.3% (22.1%) | 2.1% (1.3%) | 0.1% (0.0%) |
| old validation | Client 18 | 9.3% | 33.4% | 24.9% (19.1%) | 4.9% (2.5%) | 1.3% (0.4%) |
| old validation | Client 41 | 3.3% | 14.8% | 10.7% (5.9%) | 2.4% (0.8%) | 0.3% (0.1%) |
| old validation | Client 14 | 30.7% | 31.5% | 15.6% (19.2%) | 1.7% (2.2%) | 0.7% (0.9%) |
| old validation | Client 38 | 3.0% | 15.8% | 15.4% (5.7%) | 4.1% (1.1%) | 2.3% (0.7%) |
| old validation | Client 22 | 5.0% | 19.0% | 14.2% (9.0%) | 4.9% (1.8%) | 0.5% (0.1%) |
| old validation | Client 30 | 20.8% | 34.8% | 21.9% (22.9%) | 15.9% (12.2%) | 0.4% (0.1%) |
| old validation | Client 42 | 2.6% | 30.5% | 24.5% (13.8%) | 19.1% (8.3%) | 0.7% (0.3%) |
| old validation | Client 5 | 8.8% | 30.6% | 13.4% (11.7%) | 1.1% (0.7%) | 1.7% (0.8%) |
| old validation | Client 16 | 13.7% | 28.6% | 22.9% (23.4%) | 1.1% (0.8%) | 1.5% (0.5%) |
| old validation | Rest (non-top-10 clients) | 12.4% | 33.7% | 11.5% (8.1%) | 10.6% (6.0%) | 1.7% (0.8%) |
| old validation | WH177 | 6.8% | 33.4% | 29.3% (21.4%) | 3.3% (1.6%) | 1.1% (0.4%) |
| old validation | Client 18 excl. WH177 | 17.7% | 33.5% | 26.8% (25.6%) | 10.0% (7.4%) | 1.9% (0.6%) |
| selection | Full | 11.8% | 30.9% | 8.4% (6.3%) | 5.7% (3.1%) | 1.2% (0.5%) |
| selection | Client 0* | 6.4% | 23.8% | 21.6% (19.9%) | 2.5% (1.5%) | 0.1% (0.1%) |
| selection | Client 18 | 8.7% | 35.9% | 26.8% (20.2%) | 6.3% (3.5%) | 1.3% (0.5%) |
| selection | Client 41 | 3.2% | 17.7% | 13.7% (7.7%) | 2.1% (0.7%) | 0.4% (0.1%) |
| selection | Client 14 | 28.0% | 32.0% | 16.1% (18.6%) | 1.4% (1.5%) | 0.6% (0.6%) |
| selection | Client 38 | 2.9% | 15.6% | 15.4% (5.8%) | 5.1% (1.4%) | 3.0% (0.8%) |
| selection | Client 22 | 5.1% | 19.4% | 14.4% (8.8%) | 5.8% (2.2%) | 0.4% (0.1%) |
| selection | Client 30 | 20.5% | 37.1% | 23.8% (24.8%) | 12.2% (9.3%) | 0.7% (0.3%) |
| selection | Client 42 | 1.9% | 30.6% | 24.5% (14.9%) | 13.1% (5.7%) | 0.6% (0.2%) |
| selection | Client 5 | 9.0% | 33.9% | 14.5% (12.6%) | 1.8% (1.2%) | 3.3% (2.1%) |
| selection | Client 16 | 12.8% | 31.4% | 25.4% (25.5%) | 1.2% (0.9%) | 1.5% (0.5%) |
| selection | Rest (non-top-10 clients) | 12.0% | 33.8% | 12.0% (8.7%) | 10.1% (5.7%) | 1.6% (0.8%) |
| selection | WH177 | 6.3% | 35.5% | 31.0% (22.4%) | 4.7% (2.4%) | 0.9% (0.3%) |
| selection | Client 18 excl. WH177 | 17.2% | 36.6% | 28.9% (26.5%) | 12.1% (8.7%) | 3.1% (1.6%) |

### VN1 decomposition into level, weekly profile and series mix

VN1 = MAE + abs bias = 2 x abs bias + (week-aggregate MAE - abs bias) + (MAE - week-aggregate MAE), where the week-aggregate MAE is the absolute error of the scope-level weekly sum over actual revenue. Exact-level VN1 rescales the scope forecast of each origin to the actual total (oracle, not achievable). Means over origins.

| Split | Scope | VN1 | Level (2 x abs bias) | Weekly profile (week-aggregate MAE minus abs bias) | Series mix (MAE minus week-aggregate MAE) | VN1 if level were exact | Ceiling gain from an exact level |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Full | 58.1 | 13.0 | 2.0 | 43.1 | 53.1 | 5.1 |
| old validation | Client 0* | 84.0 | 40.6 | 9.6 | 33.9 | 54.1 | 29.9 |
| old validation | Client 18 | 71.2 | 36.8 | 2.3 | 32.0 | 55.3 | 15.9 |
| old validation | Client 41 | 35.5 | 9.5 | 3.3 | 22.8 | 30.7 | 4.9 |
| old validation | Client 14 | 125.2 | 63.8 | 1.9 | 59.6 | 84.3 | 41.0 |
| old validation | Client 38 | 42.6 | 31.8 | 0.3 | 10.5 | 25.3 | 17.2 |
| old validation | Client 22 | 63.6 | 49.1 | 0.1 | 14.5 | 32.2 | 31.4 |
| old validation | Client 30 | 91.9 | 42.1 | 6.5 | 43.3 | 74.0 | 17.9 |
| old validation | Client 42 | 55.8 | 28.7 | 0.7 | 26.4 | 43.6 | 12.2 |
| old validation | Client 5 | 67.7 | 17.3 | 2.6 | 47.8 | 60.3 | 7.3 |
| old validation | Client 16 | 98.6 | 58.3 | 1.4 | 38.8 | 64.6 | 34.0 |
| old validation | Rest (non-top-10 clients) | 64.9 | 19.9 | 1.3 | 43.7 | 57.6 | 7.3 |
| old validation | WH177 | 66.6 | 35.4 | 3.0 | 28.1 | 51.4 | 15.2 |
| old validation | Client 18 excl. WH177 | 94.4 | 43.7 | 4.3 | 46.4 | 74.2 | 20.2 |
| selection | Full | 64.0 | 21.9 | 2.1 | 40.1 | 54.4 | 9.7 |
| selection | Client 0* | 80.7 | 37.1 | 10.0 | 33.6 | 53.4 | 27.3 |
| selection | Client 18 | 75.9 | 42.8 | 3.6 | 29.5 | 57.1 | 18.8 |
| selection | Client 41 | 41.8 | 17.8 | 1.5 | 22.4 | 32.8 | 9.0 |
| selection | Client 14 | 109.6 | 47.8 | 7.3 | 54.5 | 80.6 | 29.0 |
| selection | Client 38 | 43.9 | 32.7 | 1.2 | 10.1 | 26.1 | 17.8 |
| selection | Client 22 | 56.7 | 39.9 | 1.3 | 15.5 | 32.8 | 23.9 |
| selection | Client 30 | 106.1 | 60.5 | 5.3 | 40.3 | 72.2 | 33.9 |
| selection | Client 42 | 64.0 | 37.3 | 1.6 | 25.2 | 45.4 | 18.6 |
| selection | Client 5 | 80.1 | 34.1 | 1.7 | 44.3 | 65.1 | 15.0 |
| selection | Client 16 | 102.0 | 59.0 | 3.9 | 39.1 | 66.2 | 35.8 |
| selection | Rest (non-top-10 clients) | 67.1 | 23.1 | 1.2 | 42.8 | 58.1 | 9.1 |
| selection | WH177 | 72.4 | 42.7 | 4.1 | 25.6 | 53.3 | 19.1 |
| selection | Client 18 excl. WH177 | 94.7 | 45.6 | 5.3 | 43.9 | 74.9 | 19.8 |

### Bias sign consistency across origins (blend)

A scalar level correction can only help when the bias keeps its sign; a split between negative and positive origins means a constant factor cannot work.

| Split | Scope | Origins | Origins with negative bias | Mean bias | Min bias | Max bias |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| old validation | Full | 4 | 3 | -5.6 | -12.6 | 1.7 |
| old validation | Rest (non-top-10 clients) | 4 | 4 | -10.0 | -23.8 | -1.4 |
| old validation | Client 18 | 4 | 3 | -16.2 | -39.1 | 4.4 |
| old validation | WH177 | 4 | 3 | -16.8 | -38.0 | 1.7 |
| old validation | Client 18 excl. WH177 | 4 | 3 | -13.0 | -44.2 | 17.7 |
| old validation | Client 14 | 4 | 2 | 10.4 | -24.1 | 51.1 |
| selection | Full | 29 | 23 | -8.2 | -42.8 | 31.2 |
| selection | Rest (non-top-10 clients) | 29 | 25 | -9.8 | -36.1 | 18.4 |
| selection | Client 18 | 29 | 25 | -17.5 | -60.7 | 38.5 |
| selection | WH177 | 29 | 25 | -18.0 | -60.9 | 38.2 |
| selection | Client 18 excl. WH177 | 29 | 21 | -13.9 | -59.5 | 40.5 |
| selection | Client 14 | 29 | 16 | 4.0 | -27.8 | 70.4 |

### Cross-check inputs for the train-era EDA claims

| Split | Scope | Blend VN1 | Blend bias | New or reactivated revenue share (floor for a history-only model) | Event-week revenue share |
| --- | --- | ---: | ---: | ---: | ---: |
| old validation | WH177 | 66.56 | -16.83 | 1.9% | 18.3% |
| old validation | Client 18 excl. WH177 | 94.42 | -13.00 | 8.1% | 25.9% |
| old validation | Client 14 | 125.23 | 10.39 | 3.1% | 8.5% |
| selection | WH177 | 72.40 | -18.04 | 2.8% | 20.4% |
| selection | Client 18 excl. WH177 | 94.68 | -13.88 | 10.3% | 27.9% |
| selection | Client 14 | 109.58 | 3.96 | 2.1% | 6.4% |

## Ranked insights

Ranking is by the size of error that a change could plausibly remove, weighted by how well the evidence replicates on the 4 old validation origins.
Old validation is a subset of selection, so replication there is a consistency check, not independent evidence.

### 1. Most of the error is series-level mix, which is largely a floor for scaling-type fixes

- Evidence: full VN1 on selection (64.0) splits into level 21.9, weekly profile 2.1 and series mix 40.1 (63 percent). Old validation gives 13.0, 2.0 and 43.1 of 58.1. Lump cells carry 30.9 percent of absolute error, zero-actual cells 11.8 percent, and new plus reactivated series 6.9 percent.
- Meaning: the weekly sum of the whole panel is already forecast well (weekly profile 2 points). The error is which series sells in which week. A client-wide or global scalar can only touch the level part.
- Fixable versus floor: the exact-level oracle would lower full VN1 by 9.7 points on selection and 5.1 on old validation, which is an upper bound because the origin bias changes sign (full bias runs from -42.8 to +31.2 across origins, negative in 23 of 29). The series-mix part is mostly floor unless timing information is added.
- Falsified if: a known-in-advance timing feature (insight 2) or a per-series timing feature lowers full VN1 by at least 2 points on selection and old validation, which would show the series mix is not a floor.

### 2. Event weeks and the Q4 season drive the level error and flip its sign

- Evidence: event weeks hold 12 percent of full revenue but 16 percent of absolute error, with VN1 123.2 and bias -44.0, against 58.9 in non-event non-Q4 weeks. For Client 18 the shares are 22 percent of revenue and 26 percent of error (VN1 125.7, bias -42.8), for WH177 20 percent and 25 percent (VN1 133.4, bias -63.9). Old validation agrees (full 121.8 and -41.6, WH177 126.0 and -59.8).
- Per origin: origins 66 to 72, whose horizons contain the 2021 Q4 events, score full VN1 88 to 106 with bias -31 to -43; origin 76, just after the events, scores 106 with bias +31 (overforecast after the spike). A constant scalar cannot fit both signs; a calendar rule can.
- Fixable: yes in principle, because the event weeks repeat on the same Monday weeks. This is the E7.1 hypothesis. The potential is bounded by the event-week error share: about 16 percent of full error and 26 percent of Client 18 error.
- Caveat: 2021 Q4 targets come from the earliest origins, which also have the smallest training sets (8 training origins at origin 66), so event timing and data scarcity are confounded there.
- Falsified if: E7.1 gives no gain on Client 18, or its gain disappears when one Q4 season is removed.

### 3. Client 14 drifts into overforecast in 2022 H2, outside the event weeks

- Evidence: Client 14 is 9.8 percent of target revenue and 15.0 percent of absolute error (VN1 109.6). Its quarterly VN1 rises from 83.5 (2022Q1) and 89.2 (2022Q2) to 119.9 and 180.9, and its bias moves from -18 to +18 and +52. Non-event Q4 weeks score 153.5 with bias +43, while its event weeks hold only 6 percent of revenue and 6 percent of error. Origin bias moves from about -25 (origins 79 to 89) to +70 (origin 115). Old validation repeats it (2022Q4 VN1 169.1).
- Meaning: this is a level that the model follows too slowly after a decline, not an event effect. The train era contains only this one episode, so any fix is validated on one regime change.
- Fixable: partly (level adaptation), with a single-episode evidence base.
- Falsified if: a level-adaptation rule designed without looking at 2022 H2 does not reduce Client 14 bias in origins 100 to 118, or if Client 14 error is explained by the event calendar after all (event weeks carry only 6 percent of its error, so this is unlikely).

### 4. Cold-start revenue is a floor for a history-only model and explains part of the negative bias

- Evidence: the "not launched" class (series whose first sale falls inside the horizon) is 6.4 percent of target revenue, 9.7 percent of absolute error, scores VN1 172.2 and contributes -2.3 of the full bias of -8.2. The "new" class (age under 26 weeks) is 15.9 percent of revenue and 19.8 percent of error (VN1 79.9, Client 18 107.7). Client 0 is only 19 percent of the not-launched revenue, so this is real cold start.
- Floor: the not-launched revenue share is a lower bound on MAE (about 5 to 6 points) for any model that forecasts zero for series with no history.
- Direction: only a cold-start mechanism (for example a scope-level allowance for new series) can move it; features of existing series cannot.
- Falsified if: a trailing-share allowance for new-series revenue does not reduce selection bias or VN1, because the new-series share is too unstable across origins.

### 5. Long-horizon level error, partly fixable

- Evidence: full VN1 rises from 48.7 (h1) to 70.4 (h13); bias goes from -2.5 to -8.6. For the non-top-10 clients the bias goes from -1.3 to -13.4, Client 14 VN1 from 96 to 145, Client 18 from 60 to 77 to 83.
- Meaning: the level problem is mostly a long-horizon problem; h1 error (about 49) is near the series-mix floor.
- Direction: horizon-aware level or trend features, rather than a per-client factor.
- Falsified if: the bias profile over horizons reverses on origins not used to see it, or an h-dependent level fit on old validation does not improve the 25 other selection origins.

### 6. Not worth pursuing from this evidence

- Per-client scalar tuning: Client 41 and Client 38 hold 21 percent of revenue but only 12 percent of error (VN1 41.8 and 44.0), and for the clients with large oracle level gains (30, 16, 22) the origin biases are not stable enough to fit a constant on this data.
- Changing the blend weights: the blend adds 0.37 points over the plain GBM on selection and loses 0.04 on old validation.

## Train-era EDA claims: confirmed or contradicted

Each claim is checked against the pre-registered condition on selection, with old validation as a consistency check.

| Claim (train-era EDA report) | Selection | Old validation | Verdict |
| --- | --- | --- | --- |
| WH177 blend bias is at most -10 percent | -18.04 | -16.83 | Confirmed |
| New plus reactivated revenue is material only for Client 18 excluding WH177 (at least 5 percent; WH177 and Client 14 below 5 percent) | 10.3 percent; 2.8 percent; 2.1 percent | 8.1; 1.9; 3.1 percent | Confirmed (the EDA values 10.3, 2.8 and 2.1 are reproduced exactly) |
| WH177 event-week error exceeds non-event error by at least 10 points | 133.4 against 78.2 (non-event Q4) and 59.5 | 126.0 against 70.7 and 65.4 | Confirmed |
| Client 14 weakness appears late in 2022 (2022Q4 VN1 at least 15 points above 2022Q2) | 180.9 against 89.2 | 169.1 against 90.5 | Confirmed |
| Headroom is timing and bias, not only level (level part at least 25 percent of WH177 VN1) | 42.7 of 72.4 (59 percent) | 35.4 of 66.6 (53 percent) | Confirmed |
| Client 14 Cyber-week events are a useful calendar signal | event weeks are 6 percent of Client 14 revenue and error | 8 percent and 7 percent | Not supported: its error is in non-event Q4 weeks (VN1 153.5 on selection) |

Two further points from the EDA are consistent with this analysis.
The EDA reading that the Client 18 Q4 amplitude growth sits in the event weeks matches the strongly negative event-week bias (-42.8 for Client 18, -63.9 for WH177).
The EDA statement that a history-only model cannot recover new-series revenue in Client 18 excluding WH177 matches the 12.1 percent of its absolute error that comes from new series.

## Verification

- Level: tested. The script ran end to end on the saved forecasts; the blend reproduces 58.12 and 64.05; the saved actuals match the bounded long table for all 29 origins; the WH177 event-week list reproduces the 16 weeks of the train-era EDA.
- Not done: no uncertainty estimate (a single deterministic forecast set); confirmation and old-test were not scored and remain untouched, so none of these insights has been checked out of sample.
