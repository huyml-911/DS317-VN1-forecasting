# Phase 1 Signal EDA (E1.1, E1.2, E1.3) - 2026-11-29

Plan: [todos/2026-11-29_next_experiments_plan.md](../todos/2026-11-29_next_experiments_plan.md) and [reports/2026-11-29_next_experiments_plan_report.md](2026-11-29_next_experiments_plan_report.md) (commit b644b3d).
Script: `scripts/eda_phase1_signals.py` (read-only, run from the project root with Git Bash, about 15 s locally).
Terminal log: `phase1_signal_eda_2026-11-29.log`.
Tables: `reports/phase1_signal_eda_2026-11-29/*.csv`.

## Scope and protocol

No model was trained, and no data or saved forecast was modified.
Forecasts are the saved final group blend per origin in `kaggle_final_baseline/pulled/baseline_tron_nhom/du_bao/o*.npz`, recombined with `VN1/mo_hinh/trong_so_tron.json` from `results/goi_demo_VN1.zip`.
Labels and valid masks were checked cell by cell against `VN1/clean/vn1_long.parquet` for all 57 saved origins.
Reproduction check: full VN1 is 58.12% (old validation), 52.14% (old test), 64.05% (new selection), and 50.47% (new confirmation), which matches the published baseline exactly.
All four partitions are covered: old validation (79, 92, 105, 118), old test (131, 144, 157, 170), 29 selection origins, and 22 confirmation origins.
No split is missing.
Old validation origins are a subset of the 29 selection origins, so "replicates on old validation" is not an independent check.
Old test overlaps new confirmation, so holdout numbers are retrospective and are used only descriptively; no decision below was fitted on them.
Client 0 is not in any scope of this phase, so the trusted-label restriction does not apply.

Row units.
Source table `vn1_long.parquet`: one row is one series (client, warehouse, product) in one week, for example `0_1_367`, week 2020-07-06, revenue 76.30, `is_flat_period` True.
Saved forecast `.npz`: one row is one series with 13 weekly horizons (`gbm`, `chronos2`, `naive`, `tsb`, `actual`, `valid`, and demand class `group`).
Long table `cell_signals.csv`: one row is one partition x origin x scope x signal, with columns `cells` (int, scored cells), `coverage` (float, share of scored cells where the signal is defined), `jump_rate` (float), `auc_jump`, `cond_auc_jump`, `rho_resid`, and `tercile_spread_pp` (float).
Real record: `new_selection, 66, WH177, cycle_phase, 1313, 0.918, 0.308, 0.512, 0.031, 0.465, 18.51`.

## Definitions

Scopes: WH177 is Client 18 warehouse 177; C18 ex WH177 is Client 18 without WH177 (16.5% of Client 18 revenue on selection, 28.6% on confirmation); C14 is Client 14 (only warehouse 198).
Partition scores are per-origin VN1, MAE, and bias (actual-revenue weighted inside the origin), then averaged over origins.
Jump cell: actual revenue is positive and at least 2 x the series' 13-week mean before the origin.
History peak: a week whose revenue is positive and at least 2 x the mean of the 13 preceding weeks; a 3 x sensitivity is also reported.
Pre-origin level forecasts use history only: `median13`, `mean13`, `mean52`, and `seasonal52` (the same week one year earlier).

Signals tested at cell level.
New families (not in the GBM feature set of `VN1/scripts/07_forecast_v2.py`): `weeks_since_peak` (weeks from the last history peak to the target week), `cycle_phase` (closeness of weeks since peak to the series' median inter-peak gap), `cycle_phase_regular` (same, only series with gap CV at most 0.5), `sibling_jump4` (share of other series of the same product, all clients, with a peak in the last 4 weeks), `warehouse_breadth4` (share of same-warehouse series with a peak in the last 4 weeks).
Reference signals already in the GBM: `ref_lag1_ratio`, `ref_trend_13_52`, `ref_peak_52w_ago`.

Tests.
Raw jump ranking: per-origin AUC of the signal for jump cells.
Beyond-blend information (the meaningful test for a new GBM feature): conditional AUC inside deciles of the blend forecast (normalized by series level), plus the tercile spread, which is the signed-error contribution of the top signal tercile minus the bottom tercile in pp of scope revenue.
Pass on selection: |AUC - 0.5| at least 0.05 (raw) or 0.03 (conditional), tercile spread at least 2 pp, and at least 70% of selection origins with the same sign; replication on old validation: at least 3 of 4 origins with the same sign.
Beyond-blend pass requires both the conditional AUC and the spread criterion.
Origin-level test: Spearman correlation across selection origins between a scope-aggregate pre-origin signal and the scope's blend bias, p below 0.05, and the same sign on old validation.

Deviation from the first run, stated openly.
The first run used Spearman between the signal and the residual normalized by series level as the beyond-blend test.
It is dominated by skew (mean forecasts sit above the median outcome for active series, quiet series have residuals near zero), so it produced spurious passes, for example `weeks_since_peak` on WH177.
It was replaced by the conditional AUC and tercile spread before any decision; its values stay in `signal_test_summary.csv` as `pass_resid_rho_v1` for reference only.

## E1.1 WH177 forecastability

Hypothesis: the WH177 2023 overforecast follows a regime shift that no pre-origin signal anticipated.
Changed factor: none (read-only).

### Blend versus pre-origin level forecasts (WH177, VN1 % with mean bias % in brackets)

| Partition | Origins | Blend | median13 | mean13 | mean52 | seasonal52 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old validation | 4 | 66.56 (-16.83) | 78.50 (-13.68) | 93.44 (+1.12) | 80.72 (-4.57) | 103.78 (-11.53) |
| Old test | 4 | 126.82 (+29.77) | 122.86 (+11.32) | 148.42 (+37.74) | 196.49 (+62.28) | 244.53 (+72.31) |
| New selection | 29 | 72.40 (-18.04) | 80.94 (-17.54) | 94.05 (-0.23) | 81.74 (-5.14) | 100.41 (-11.41) |
| New confirmation | 22 | 118.79 (+29.06) | 117.54 (+16.53) | 158.03 (+47.78) | 214.34 (+73.58) | 231.47 (+65.70) |

The blend beats median13 by 8.5 to 11.9 pp on the fit partitions but loses by 1.25 pp (confirmation) and 3.96 pp (old test) on 2023.
So on 2023 the blend adds nothing over a robust pre-origin level.

### Does any pre-origin signal anticipate the bias flip?

| Aggregate signal (WH177) | Spearman with bias, selection | p | Old val | Confirmation (retrospective) | Bias predicted on confirmation from selection fit | Actual confirmation bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 13 vs 52 week level trend | +0.79 | <0.001 | +0.80 | +0.19 | -30.0% | +29.1% |
| 4 vs 13 week momentum | +0.26 | 0.18 | +0.80 | -0.27 | -22.9% | +29.1% |
| Year-over-year level | +0.18 | 0.35 | -0.40 | -0.13 | -24.5% | +29.1% |
| Active-series ratio | -0.07 | 0.72 | +0.20 | +0.41 | -17.6% | +29.1% |
| Smooth-class revenue share | -0.33 | 0.08 | -0.40 | -0.06 | -7.1% | +29.1% |

Known: inside 2022 the level trend ranks WH177 bias very well (the blend overforecasts after a rising level).
Known: at 2023 origins the WH177 level was falling (trend -0.18 versus +0.00 on selection), which under the 2022 relation implies about -30% bias, yet the realized bias was +29%.
Inferred: the sign of the bias is not anticipated by any tested pre-origin signal; the 2022 relation reverses in 2023.
The product-group mix test uses the blend's demand class (smooth, erratic, intermittent, lumpy, new) as a proxy, because the data has no product catalogue attribute.

### Cell-level signals (WH177)

| Signal | In GBM | Raw AUC sel / old val | Conditional AUC sel / old val / old test / conf | Spread pp sel / old val / old test / conf | Beyond-blend pass |
| --- | --- | --- | --- | --- | --- |
| ref_lag1_ratio | yes | 0.704 / 0.736 | 0.580 / 0.593 / 0.603 / 0.588 | +0.30 / -1.55 / -13.03 / -1.93 | no (spread) |
| ref_trend_13_52 | yes | 0.608 / 0.595 | 0.584 / 0.571 / 0.636 / 0.622 | -5.54 / -7.85 / +4.52 / +5.88 | yes on fit, sign flips on both holdouts |
| weeks_since_peak | no | 0.321 / 0.307 | 0.421 / 0.421 / 0.403 / 0.373 | -0.55 / +3.34 / -4.18 / -3.28 | no (spread) |
| cycle_phase | no | 0.630 / 0.644 | 0.545 / 0.545 / 0.547 / 0.576 | +2.58 / +0.63 / +10.54 / +8.09 | no |
| sibling_jump4 | no | 0.528 / 0.565 | 0.518 / 0.558 / 0.572 / 0.567 | +13.23 / +7.34 / -22.30 / -5.57 | no |

Several signals rank jump weeks above chance (burst persistence: the chance of a peak right after a peak is 4 to 6 times the base rate).
The only signal that also carries revenue-relevant information beyond the blend is the level trend, which the GBM already uses, and its error direction flips on both holdouts.

### Quarterly (WH177, VN1 % and MAE %, blend versus median13)

| Partition | Quarter | Origins | Partial | Flag <3 | MAE blend | VN1 blend | VN1 median13 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| Selection | 2021Q4 | 6 | 6 | no | 62.47 | 112.23 | 126.02 |
| Selection | 2022Q1 | 13 | 12 | no | 52.81 | 72.06 | 77.25 |
| Selection | 2022Q2 | 13 | 12 | no | 45.70 | 54.69 | 61.25 |
| Selection | 2022Q3 | 13 | 12 | no | 44.92 | 66.83 | 65.32 |
| Selection | 2022Q4 | 8 | 7 | no | 55.03 | 78.19 | 94.07 |
| Selection | 2023Q1 | 1 | 1 | yes | 64.51 | 113.51 | 117.07 |
| Confirmation | 2023Q1 | 6 | 6 | no | 55.01 | 63.19 | 100.42 |
| Confirmation | 2023Q2 | 13 | 12 | no | 87.63 | 130.89 | 172.67 |
| Confirmation | 2023Q3 | 13 | 12 | no | 77.13 | 93.01 | 101.48 |
| Confirmation | 2023Q4 | 8 | 7 | no | 118.65 | 184.26 | 109.40 |
| Confirmation | 2024Q1 | 1 | 1 | yes | 130.61 | 226.22 | 105.06 |
| Old test | 2023Q1 to 2024Q1 | 1 to 2 each | all | yes | 65.58 to 130.61 | 77.52 to 226.22 | 96.30 to 188.74 |

Old-split quarters all have one or two origins, so they are flagged and listed in full in `quarter_summary.csv`.
The blend's 2023 loss is concentrated in 2023Q4 (VN1 184.26 versus 109.40 for median13), while median13 is worse in 2023Q1 and 2023Q2.

### Decision E1.1

Literal rule: a pre-origin signal must rank jump weeks better than chance on selection and replicate on old validation.
This is met only trivially, by burst-persistence signals (`ref_lag1_ratio`, `weeks_since_peak`) that the blend already uses to rank jumps.
The question behind the rule (is WH177 forecastable beyond a level?) is answered no: the only beyond-blend signal is an existing GBM feature whose direction reverses on both holdouts, no aggregate signal anticipates the bias flip, and on 2023 the blend does not beat median13.
Verdict: noise beyond a level; the E2.4 robust fallback is unlocked.
This verdict interprets the rule by its intent; if the literal reading is preferred, the outcome would be "forecastable" with no actionable new signal, which also leads nowhere except E2.4.
Risk for E2.4 (inferred, not tested): median13 alone is 8.5 pp worse than the blend on selection, so a lambda fitted on selection may stay close to 1 and change little.

## E1.2 Client 18 non-WH177 leading signals

Hypothesis: the other Client 18 warehouses have lag, order-cycle, or product-group signals the GBM does not use.
Changed factor: none (read-only).

### Baseline and level forecasts (C18 ex WH177, VN1 % with mean bias %)

| Partition | Origins | Blend | median13 | mean13 | mean52 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old validation | 4 | 94.42 (-13.00) | 96.33 (-21.70) | 107.36 (-2.09) | 104.94 (-2.16) |
| Old test | 4 | 83.27 (-10.38) | 104.95 (-19.54) | 119.22 (+2.80) | 109.45 (-6.93) |
| New selection | 29 | 94.68 (-13.88) | 101.19 (-23.16) | 104.14 (-4.33) | 100.62 (-0.95) |
| New confirmation | 22 | 87.74 (-7.80) | 101.43 (-14.64) | 117.85 (+8.92) | 111.41 (+0.28) |

Unlike WH177, the blend beats every level forecast on all four partitions, and its bias stays negative in both years.

### Error by warehouse (share of C18 ex WH177 absolute error, pooled over origins)

| Warehouse | Sel revenue share | Sel error share | Sel bias | Conf revenue share | Conf error share | Conf bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 65 | 59.15 | 57.93 | -17.35 | 57.38 | 52.86 | -9.64 |
| 51 | 26.36 | 25.93 | -18.51 | 24.38 | 19.60 | -15.21 |
| 72 | 4.54 | 4.81 | -52.03 | 14.09 | 19.60 | -11.41 |
| 336 | 7.52 | 7.19 | +0.88 | 3.13 | 5.91 | +14.58 |
| 94 | 2.39 | 4.08 | -11.50 | 0.77 | 1.57 | +10.94 |

Old-split shares follow the same pattern (warehouse 65 at 55.5 to 58.9%, warehouse 51 at 20.2 to 23.3%).

### Error by horizon (pooled MAE % and bias %)

| Partition | H1 MAE / bias | H2-3 | H4-9 | H10-13 | Jump cells share of H10-13 MAE |
| --- | --- | --- | --- | --- | ---: |
| Old validation | 66.9 / -46.5 | 61.0 / +7.0 | 72.1 / -24.7 | 83.5 / -10.9 | 37.2 of 83.5 |
| Old test | 59.5 / -35.6 | 66.1 / +6.1 | 68.2 / -16.0 | 84.9 / -8.8 | 40.6 of 84.9 |
| New selection | 59.7 / -16.9 | 65.5 / -11.6 | 72.5 / -18.8 | 78.3 / -19.2 | 38.9 of 78.3 |
| New confirmation | 55.6 / -12.6 | 65.9 / -6.8 | 76.1 / -9.4 | 83.4 / -12.3 | 41.5 of 83.4 |

Almost all jump-cell error is underforecast, and jump cells hold 35 to 59% of actual revenue.

### Cell-level signals (C18 ex WH177)

| Signal | In GBM | Raw AUC sel / old val | Conditional AUC sel / old val / old test / conf | Spread pp sel / old val / old test / conf | Beyond-blend pass |
| --- | --- | --- | --- | --- | --- |
| weeks_since_peak | no | 0.329 / 0.320 | 0.430 / 0.433 / 0.452 / 0.451 | -4.27 / -4.94 / +0.93 / -1.25 | yes |
| cycle_phase | no | 0.617 / 0.631 | 0.549 / 0.543 / 0.509 / 0.524 | +0.17 / -2.21 / -2.77 / -1.70 | no (spread) |
| cycle_phase_regular | no | 0.641 / 0.651 | 0.579 / 0.574 / 0.490 / 0.545 | -7.88 / -11.68 / +3.41 / -7.36 | no (sign share 0.59) |
| sibling_jump4 | no | 0.540 / 0.551 | 0.511 / 0.509 / 0.493 / 0.498 | +6.50 / +4.02 / -7.79 / -0.69 | no |
| warehouse_breadth4 | no | 0.508 / 0.490 | 0.491 / 0.470 / 0.542 / 0.503 | +3.67 / +15.33 / -8.80 / -3.35 | no |
| ref_lag1_ratio | yes | 0.623 / 0.645 | 0.515 / 0.516 / 0.492 / 0.488 | +0.72 / +4.33 / +3.44 / +7.30 | no |
| ref_trend_13_52 | yes | 0.602 / 0.611 | 0.518 / 0.540 / 0.488 / 0.502 | +3.45 / +3.51 / +3.66 / +4.49 | no (cond AUC) |

`weeks_since_peak` passes on selection (conditional AUC 0.430 with 79% sign agreement; spread -4.27 pp with 72% agreement) and replicates on old validation (3 of 4 and 4 of 4 origins).
Its ranking information beyond the blend holds on both holdouts (conditional AUC 0.452 and 0.451), but its error spread shrinks to +0.93 and -1.25 pp, so the revenue impact on 2023 is small.
Peak history: the peak rate one week after a peak is 3.1 to 4.3 times the base rate and decays to a lift of 1.0 to 1.6 by lag 8; there is no secondary bump at a characteristic gap, and only 13 to 20% of series have regular gaps (CV at most 0.5).
So the signal is peak recency (burst persistence), not a regular order cycle.

### Origin-level signals (C18 ex WH177 bias)

Level trend (Spearman +0.69, p <0.001, old val +0.80), smooth-class share (-0.57, p 0.001), lumpy plus intermittent share (+0.79, p <0.001), and year-over-year level (-0.37, p 0.049) pass inside the fit period.
Their selection fits predict confirmation bias between -33.1% and +17.6% against an actual -7.8%, so none is a stable bias predictor; they are not used for the gate.

### Quarterly (C18 ex WH177, new split; old-split quarters have 1 to 2 origins and are flagged)

| Partition | Quarter | Origins | Partial | Flag <3 | MAE blend | VN1 blend | VN1 median13 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| Selection | 2021Q4 | 6 | 6 | no | 77.23 | 125.25 | 128.34 |
| Selection | 2022Q1 | 13 | 12 | no | 75.83 | 92.59 | 97.95 |
| Selection | 2022Q2 | 13 | 12 | no | 68.16 | 80.70 | 81.99 |
| Selection | 2022Q3 | 13 | 12 | no | 68.60 | 88.89 | 91.58 |
| Selection | 2022Q4 | 8 | 7 | no | 76.61 | 112.06 | 127.47 |
| Selection | 2023Q1 | 1 | 1 | yes | 76.81 | 114.71 | 126.91 |
| Confirmation | 2023Q1 | 6 | 6 | no | 63.83 | 75.92 | 77.95 |
| Confirmation | 2023Q2 | 13 | 12 | no | 77.93 | 88.27 | 95.25 |
| Confirmation | 2023Q3 | 13 | 12 | no | 83.43 | 97.98 | 109.26 |
| Confirmation | 2023Q4 | 8 | 7 | no | 80.86 | 101.34 | 119.45 |
| Confirmation | 2024Q1 | 1 | 1 | yes | 84.93 | 122.71 | 148.38 |

### Decision E1.2

Gate: go to E2.2 only if a signal is visible on selection and replicates on old validation.
`weeks_since_peak` meets both, and it is not in the GBM feature set.
Verdict: E2.2 is unlocked, with the predeclared feature family "weeks since the last history peak (revenue at least 2 x its trailing 13-week mean), per series, at each target week".
Expectation (inferred): small gains, because the holdout error spread is only about 1 pp of scope revenue and the scope is 17 to 29% of Client 18 revenue.
The other new families (cycle phase, product siblings, warehouse breadth) are not unlocked.

## E1.3 Client 14 (WH198) leading signals

Hypothesis: Client 14 jumps follow an order cycle or product-group co-movement that existing lag and zero-run features miss.
Changed factor: none (read-only).

### Baseline and level forecasts (C14, VN1 % with mean bias %)

| Partition | Origins | Blend | median13 | mean13 | mean52 | seasonal52 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old validation | 4 | 125.23 (+10.39) | 116.61 (-7.89) | 128.29 (+14.34) | 130.42 (+5.55) | 140.78 (-11.77) |
| Old test | 4 | 135.04 (+9.72) | 129.36 (-30.66) | 140.36 (+11.85) | 188.53 (+53.22) | 291.86 (+93.23) |
| New selection | 29 | 109.58 (+3.96) | 105.69 (-11.57) | 111.78 (+7.88) | 112.75 (-4.89) | 130.59 (-18.76) |
| New confirmation | 22 | 136.21 (+15.45) | 124.65 (-24.60) | 142.08 (+19.95) | 202.75 (+61.32) | 323.25 (+109.67) |

Known: median13 alone beats the blend for Client 14 on all four partitions, including both fit sets (by 8.62 and 3.89 pp).
Its bias is strongly negative on the holdouts (-30.66% and -24.60%), so its effect on full VN1 is not known from this table (full VN1 is not additive, F6 of the plan).

### H1 error decomposition (C14)

| Partition | H1 VN1 (origin mean) | H1 MAE pooled | From zero-actual cells | From jump cells | From other cells | Jump share of revenue |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old validation | 98.76 | 73.37 | 21.55 | 18.09 | 33.74 | 28.48 |
| Old test | 122.76 | 100.22 | 43.11 | 35.31 | 21.80 | 52.64 |
| New selection | 96.44 | 69.79 | 16.79 | 23.38 | 29.63 | 35.90 |
| New confirmation | 131.65 | 100.80 | 44.53 | 35.70 | 20.58 | 51.82 |

The H1 VN1 of about 132% on confirmation is reproduced.
In 2023 the error mass at H1 moves to cells with zero actual revenue (positive forecast, no sale: 43 to 45 pp versus 17 to 22 pp in 2022) and to underforecast jumps.
The lumpy plus intermittent share of Client 14 revenue rose from 0.39 (selection mean) to 0.55 (confirmation mean).

### Order cycle and co-movement

Peak hazard (2 x definition): the peak rate is 1.5 times the base rate one week after a peak and declines monotonically, with no bump at any gap; the 3 x definition gives the same shape (2.1 then decline).
Only 6 to 9% of Client 14 series have regular inter-peak gaps (CV at most 0.5); the median gap is 3 weeks (4.5 with the 3 x definition).
Jump autocorrelation decays to no lift by lag 8 in both eras.

| Signal | In GBM | Raw AUC sel / old val | Conditional AUC sel / old val / old test / conf | Spread pp sel / old val / old test / conf | Beyond-blend pass |
| --- | --- | --- | --- | --- | --- |
| weeks_since_peak | no | 0.462 / 0.472 | 0.482 / 0.495 / 0.485 / 0.489 | +2.55 / +3.90 / -3.33 / -7.66 | no |
| cycle_phase | no | 0.515 / 0.499 | 0.506 / 0.487 / 0.497 / 0.497 | -0.79 / -0.33 / +6.52 / +7.02 | no |
| cycle_phase_regular | no | 0.570 / 0.588 | 0.511 / 0.544 / 0.550 / 0.504 | +3.81 / +25.63 / +9.00 / +13.75 | no (coverage 4.7%) |
| ref_lag1_ratio | yes | 0.506 / 0.514 | 0.459 / 0.459 / 0.476 / 0.470 | +0.84 / -0.33 / +6.20 / +8.88 | no (spread) |
| ref_trend_13_52 | yes | 0.433 / 0.408 | 0.471 / 0.447 / 0.475 / 0.468 | +5.62 / +8.74 / +6.58 / +8.17 | no (conditional effect 0.029, below 0.03) |

`sibling_jump4` is undefined for Client 14, because none of its 292 products is sold by any other client, and `warehouse_breadth4` is constant inside the single warehouse, so co-movement is tested only at the origin level (breadth and demand-class mix).

Client-level aggregate versus series-level lags.
The series-level lag-1 ratio has no raw ranking power (AUC 0.506) and only a weak, existing-feature conditional effect.
The client-aggregate lag-1 ratio has no relation with Client 14 bias across selection origins (Spearman -0.03, p 0.89) or with H1 bias (+0.05, p 0.80).
Active-series ratio (-0.62, p <0.001) and lumpy plus intermittent share (+0.83, p <0.001) track Client 14 bias inside the fit period, but reverse or vanish on confirmation (-0.07 and -0.58), so they are not leading signals.

### Quarterly (C14, new split; old-split quarters have 1 to 2 origins and are flagged)

| Partition | Quarter | Origins | Partial | Flag <3 | MAE blend | VN1 blend | VN1 median13 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| Selection | 2021Q4 | 6 | 6 | no | 77.36 | 99.27 | 88.52 |
| Selection | 2022Q1 | 13 | 12 | no | 65.32 | 83.49 | 92.58 |
| Selection | 2022Q2 | 13 | 12 | no | 67.64 | 89.20 | 98.24 |
| Selection | 2022Q3 | 13 | 12 | no | 97.93 | 119.88 | 112.43 |
| Selection | 2022Q4 | 8 | 7 | no | 128.68 | 180.86 | 144.93 |
| Selection | 2023Q1 | 1 | 1 | yes | 101.67 | 115.94 | 115.41 |
| Confirmation | 2023Q1 | 6 | 6 | no | 109.55 | 130.37 | 127.70 |
| Confirmation | 2023Q2 | 13 | 12 | no | 116.78 | 143.36 | 119.55 |
| Confirmation | 2023Q3 | 13 | 12 | no | 119.73 | 139.51 | 121.67 |
| Confirmation | 2023Q4 | 8 | 7 | no | 125.80 | 165.13 | 151.97 |
| Confirmation | 2024Q1 | 1 | 1 | yes | 113.30 | 117.83 | 146.39 |

median13 is better than the blend in every confirmation quarter with at least three origins, but worse in selection 2022Q1 and 2022Q2.

### Decision E1.3

Gate: go to E2.1 if a signal exists, otherwise go to E2.3.
No new feature family passes the beyond-blend test on selection with old-validation replication, there is no order-cycle structure in the peak hazard, and no aggregate or co-movement signal leads Client 14 bias.
Verdict: no signal; E2.1 stays blocked and E2.3 (shrinkage toward the pre-origin median13 level) is unlocked.
Supporting evidence (descriptive, not an E2.3 result): median13 beats the blend for Client 14 on all four partitions, and the 2023 H1 error is dominated by positive forecasts on zero-sale cells, which a median level suppresses.

## Summary

| Experiment | Gate verdict | Unlocks |
| --- | --- | --- |
| E1.1 WH177 forecastability | Noise beyond a level; no signal anticipates the 2022 to 2023 bias flip | E2.4 |
| E1.2 C18 non-WH177 signals | `weeks_since_peak` passes on selection and old validation | E2.2 |
| E1.3 Client 14 signals | No signal | E2.3 (E2.1 stays blocked) |

Verification level: tested.
The script ran end to end on the real saved forecasts, labels and masks were asserted against the source table for all 57 origins, and the four baseline full VN1 scores were reproduced exactly.
The Phase 1 decisions are diagnostic only; the unlocked Phase 2 experiments must still be run under the standard paired protocol on Kaggle.
