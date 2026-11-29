# E7.1 Event-Week Flag for the Global GBM (2026-11-29)

Status: pre-registration written before the Kaggle run was started and before any E7.1 forecast was scored.
Results are appended below the pre-registration.

## Leakage guard

- Train-side only: the 29 selection origins (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117, 118) and the old-split validation origins (79, 92, 105, 118, a subset of selection). Target weeks are at most week index 130 (2023-01-02).
- Confirmation (22 origins) and old-test (2023) labels, forecasts and errors are not loaded, scored, printed or inspected.
- The Kaggle bundle holds `clean/vn1_long.parquet` filtered to week <= 2023-01-02 at read time (906,196 rows, 11,326 series, identical to the train-era EDA table).
- Only the Chronos-2 arrays of the 29 selection origins are copied from the saved final-blend forecasts. No report, log or result that quotes confirmation, old-test or E6 numbers was opened.
- Confirmation was not scored and remains untouched for one final paired run.

## Hypothesis

A known-in-advance event-week feature set lets the global GBM forecast the lumpy sales events of WH177 and of Client 18 excluding WH177 (and Client 14 where applicable), which history-only features cannot see.
Motivation (train-era EDA, weeks up to 130): WH177 has 16 weeks in which at least 40 percent of its active series lump together, 14 of them in October to December, at a 12 to 20 percent lower unit value, and the Cyber weeks recur in the same Monday weeks in 2020, 2021 and 2022.

## Single changed factor

Adding the event feature group (4 columns, defined below) to the global GBM of the final group blend.
Control and treated model share the code path `v2.fit_predict`, the same cached training rows, the same row subsampling, the same hyperparameters (Poisson loss, 250 iterations, learning rate 0.07, 63 leaves, 100 samples per leaf, L2 1, sample weight sqrt of series scale), seed 0 and scikit-learn 1.8.0.
The only difference is the list of columns passed to the GBM.
Chronos-2, naive, TSB and the per-group blend weights (`mo_hinh/trong_so_tron.json` of `results/goi_demo_VN1.zip`) are the saved or published ones and are identical in Before and After.
The GBM is retrained at every origin on training origins up to origin minus 13 (per-origin protocol of `reports/baseline_tron_nhom_hai_cach_chia.md`).
The control is recomputed in the same kernel.
The kernel stops if the recomputed control does not reproduce full VN1 58.12 (old validation) and 64.05 (selection) within 0.006.

## Event-week definition (weeks up to 130 only)

Notation: R[i, s] is the revenue of series i in week index s (week 0 is 2020-07-06).
- Lump cell: R > 0 and R at least 2 times the mean of the series over weeks s-13 to s-1 (as in the train-era EDA).
- Warehouse event week (w, s): s is at least 13, the warehouse has at least 10 series with R > 0 in week s, and at least 40 percent of those active series are lump cells.
- Lump intensity I(w, s): lump cells divided by active series, 0 when fewer than 10 active series or s below 13.
- The rule at week s uses only labels of weeks s and earlier, so every table value is causal. This is unit-tested in the kernel by recomputing the table from truncated data at origins 66, 100 and 118.
- Sanity check: the rule reproduces exactly the 16 WH177 event weeks listed in the train-era EDA report (2020-10-12 to 2022-12-12); the kernel stops otherwise.
- The recurrence in 2020, 2021 and 2022 motivates the calendar rule but is not used as a filter, because a filter needs the future year; the GBM sees prior-year values and learns recurrence by itself.

## Features (per series, per target week tau = origin + h - 1, warehouse w of the series)

All four use only calendar rules and warehouse event values at week tau - 52 or earlier, which is at most origin - 40, so the target year's own labels are never used.
Missing prior-year information (tau - 52 below 13) is NaN, which the GBM handles natively.

| Feature | Definition |
| --- | --- |
| `is_event_week` | EV(w, tau - 52): the same Monday week one year earlier was an event week of the warehouse |
| `weeks_to_next_event` | smallest k in 0 to 26 with EV(w, tau - 52 + k) = 1, 27 when none (the lookup index stays below the origin) |
| `prev_year_event_intensity` | I(w, tau - 52) |
| `target_q4` | 1 when the target week starts in October to December (pure calendar) |

Existing features already include week of year, the Black Friday weeks 47 and 48, the series Q4 share and market and client seasonal ratios, so the test is whether the warehouse event calendar adds information beyond them.

## Leave-one-season-out (mandatory)

Two extra treated runs, each with the event info of one Q4 season removed:
- No 2021 Q4: the event table is set to zero for weeks starting 2021-10-01 to 2021-12-31 (week indexes 65 to 77) as a lookup source, and all four features are NaN for target weeks in that window.
- No 2022 Q4: the same for weeks starting 2022-10-01 to 2022-12-31 (indexes 117 to 129).
So the model can neither learn from nor apply the event info of that season.
Only one season is removed per run.

## Evaluation

- Scorer: the repo scorer (per origin: MAE = sum of absolute errors over actual revenue, bias = sum of signed errors over actual revenue, VN1 = MAE + absolute bias, all revenue weighted, mean over origins) on the same 29 selection origins and the same 4 old validation origins, Before and After from the same saved arrays.
- Scopes: full VN1; Client 0 is not scored (E4.0: no trusted Client 0 labels at any selection or old validation origin); other 45 clients (all clients except Client 0); WH177; Client 18 excluding WH177; Client 18 as a whole (the target scope of the gate); Client 14 (secondary, not in the gate); the top 10 revenue contributors (revenue share on weeks up to 130), pooled and per client.
- Quarterly table: target calendar quarter, weekly errors aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE plus absolute quarterly bias, averaged over origins, origin counts shown, quarters with fewer than 3 origins flagged, partial horizons crossing a quarter boundary counted.
- Event versus non-event table: target weeks that are event weeks of the series' warehouse under the rule above (retrospective labelling, evaluation only), against the other weeks.
- Origin-level paired outcome for the target scope (number of origins improved), as a diagnostic.

## Gate (pre-registered)

All of the following must hold for a "helped" verdict:
- G1: Client 18 VN1 improves (After below Before) on selection and on old validation.
- G2: full VN1 on selection does not worsen (After minus Before at most 0.005 pp).
- G3: the other 45 clients are not worse by more than 0.10 pp, on selection and on old validation.
- G4: the gain survives leave-one-season-out: on selection, the Client 18 VN1 of each run without a season is below the control, and the improvement is at least 25 percent of the improvement of the full event run.
Old validation under leave-one-season-out is reported but not gated (only the 2022 Q4 targets of origin 118 are in a Q4 season there).
Any failure gives "did not help".
Single deterministic seed, no uncertainty estimate: differences below about 0.1 pp should be read as noise.
Passing this gate on train-side data would only justify one final paired run on the untouched confirmation data.

# Results (appended after the Kaggle run; pre-registration above is unchanged)

Kernel `quyenuit24/vn1-e7-1-event-week-flag-cpu` completed on Kaggle CPU.
Its output was pulled to `kaggle_e7_1/pulled/e7_1/` without rerunning.
The tables below are produced by `scripts/e7_1_event_flag.py report` and are stored in `kaggle_e7_1/pulled/e7_1_tables.md` and `kaggle_e7_1/pulled/e7_1_results.json`.
All values are in percent.
Client 0 is not scored as a scope because its labels are not trusted at these origins (E4.0).
Client 0 appears only as one row of the top 10 contributor table, for completeness.

## Verdict

Verdict: did not help.
The pre-registered gate failed on two checks: G1 on old validation and G4 for the run without 2021 Q4 event info.
Selection gains are small (full VN1 -0.53 pp) and old validation moves in the wrong direction for the target scope (Client 18 +2.14 pp).
Single deterministic seed, so differences below about 0.1 pp are noise.

## Control reproduction

| Split | Published | Recomputed control (same kernel) |
| --- | ---: | ---: |
| Full VN1, old validation | 58.12 | 58.1201 |
| Full VN1, selection | 64.05 | 64.0467 |

The reproduction check passed, so the control is valid.
The comparison of the recomputed control GBM against the saved baseline GBM arrays was not run, because the saved arrays were not loaded in this report step.

## Before and After, old validation (4 origins)

Before is the control GBM inside the final group blend, After adds the event group (all values in percent). Client 0 is not scored: its labels are not trusted at these origins.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 (old validation) | 58.12 | 57.95 | -0.17 |
| Full MAE (old validation) | 51.63 | 51.71 | +0.08 |
| Full Bias (old validation) | -5.65 | -4.89 | +0.76 |
| Other 45 clients VN1 (old validation) | 60.35 | 60.05 | -0.30 |
| Other 45 clients MAE (old validation) | 50.79 | 51.00 | +0.21 |
| Other 45 clients Bias (old validation) | -8.71 | -7.70 | +1.01 |
| WH177 VN1 (old validation) | 66.56 | 68.54 | +1.98 |
| WH177 MAE (old validation) | 48.85 | 49.47 | +0.62 |
| WH177 Bias (old validation) | -16.83 | -14.75 | +2.08 |
| Client 18 excl. WH177 VN1 (old validation) | 94.42 | 97.41 | +2.99 |
| Client 18 excl. WH177 MAE (old validation) | 72.56 | 73.43 | +0.87 |
| Client 18 excl. WH177 Bias (old validation) | -13.00 | -10.27 | +2.72 |
| Client 18 (target scope) VN1 (old validation) | 71.19 | 73.34 | +2.14 |
| Client 18 (target scope) MAE (old validation) | 52.77 | 53.43 | +0.66 |
| Client 18 (target scope) Bias (old validation) | -16.24 | -14.05 | +2.19 |
| Client 14 VN1 (old validation) | 125.23 | 127.15 | +1.92 |
| Client 14 MAE (old validation) | 93.33 | 93.78 | +0.44 |
| Client 14 Bias (old validation) | 10.39 | 11.74 | +1.35 |
| Top 10 contributors pooled VN1 (old validation) | 56.56 | 56.41 | -0.15 |
| Top 10 contributors pooled MAE (old validation) | 50.70 | 50.77 | +0.06 |
| Top 10 contributors pooled Bias (old validation) | -4.57 | -3.85 | +0.72 |

## Before and After, selection (29 origins)

Before is the control GBM inside the final group blend, After adds the event group (all values in percent). Client 0 is not scored: its labels are not trusted at these origins.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 (selection) | 64.05 | 63.52 | -0.53 |
| Full MAE (selection) | 53.10 | 53.14 | +0.04 |
| Full Bias (selection) | -8.17 | -7.99 | +0.18 |
| Other 45 clients VN1 (selection) | 64.94 | 64.45 | -0.49 |
| Other 45 clients MAE (selection) | 52.40 | 52.45 | +0.05 |
| Other 45 clients Bias (selection) | -9.92 | -9.70 | +0.22 |
| WH177 VN1 (selection) | 72.40 | 71.41 | -0.99 |
| WH177 MAE (selection) | 51.05 | 50.91 | -0.15 |
| WH177 Bias (selection) | -18.04 | -17.79 | +0.25 |
| Client 18 excl. WH177 VN1 (selection) | 94.68 | 95.29 | +0.62 |
| Client 18 excl. WH177 MAE (selection) | 71.90 | 72.10 | +0.20 |
| Client 18 excl. WH177 Bias (selection) | -13.88 | -12.78 | +1.10 |
| Client 18 (target scope) VN1 (selection) | 75.89 | 74.92 | -0.96 |
| Client 18 (target scope) MAE (selection) | 54.51 | 54.42 | -0.08 |
| Client 18 (target scope) Bias (selection) | -17.46 | -17.07 | +0.39 |
| Client 14 VN1 (selection) | 109.58 | 109.63 | +0.05 |
| Client 14 MAE (selection) | 85.70 | 85.50 | -0.20 |
| Client 14 Bias (selection) | 3.96 | 3.72 | -0.24 |
| Top 10 contributors pooled VN1 (selection) | 63.89 | 63.21 | -0.68 |
| Top 10 contributors pooled MAE (selection) | 52.35 | 52.33 | -0.02 |
| Top 10 contributors pooled Bias (selection) | -7.77 | -7.67 | +0.10 |

## Top 10 contributors by revenue share (weeks up to 130)

Columns per split: VN1 Before, VN1 After, delta, bias Before, bias After.

| Client | Revenue share | Old val VN1 B | A | delta | bias B | bias A | Sel VN1 B | A | delta | bias B | bias A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0 | 32.0% | 83.99 | 79.98 | -4.01 | 20.29 | 17.63 | 80.70 | 80.84 | +0.14 | 18.53 | 18.34 |
| Client 18 | 13.3% | 71.19 | 73.34 | +2.14 | -16.24 | -14.05 | 75.89 | 74.92 | -0.96 | -17.46 | -17.07 |
| Client 41 | 8.5% | 35.54 | 36.21 | +0.66 | -1.76 | -1.23 | 41.76 | 41.98 | +0.22 | -5.62 | -5.34 |
| Client 14 | 6.8% | 125.23 | 127.15 | +1.92 | 10.39 | 11.74 | 109.58 | 109.63 | +0.05 | 3.96 | 3.72 |
| Client 38 | 5.7% | 42.57 | 41.24 | -1.33 | -15.92 | -14.99 | 43.95 | 43.88 | -0.06 | -16.34 | -16.43 |
| Client 22 | 5.6% | 63.64 | 60.95 | -2.69 | -1.04 | -1.23 | 56.71 | 57.17 | +0.45 | -3.82 | -3.48 |
| Client 30 | 5.3% | 91.86 | 92.47 | +0.61 | -9.67 | -6.85 | 106.11 | 104.80 | -1.31 | -3.07 | -2.77 |
| Client 42 | 3.7% | 55.75 | 56.75 | +1.00 | -6.75 | -5.10 | 64.03 | 62.72 | -1.31 | -7.75 | -8.56 |
| Client 5 | 3.2% | 67.65 | 68.05 | +0.40 | -8.63 | -8.57 | 80.09 | 79.90 | -0.19 | -12.58 | -11.80 |
| Client 16 | 2.3% | 98.56 | 100.88 | +2.33 | 12.60 | 12.47 | 102.03 | 105.36 | +3.33 | 8.44 | 9.44 |

## Quarterly (selection, 29 origins)

Weekly errors are aggregated within origin and quarter with actual-revenue weights, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.

| Target quarter | Scope | Origins | Partial-horizon origins | MAE Before | MAE After | VN1 Before | VN1 After | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | Full | 6 | 6 | 63.48 | 62.44 | 102.90 | 101.64 | -1.26 |
| 2021Q4 | Client 18 (target scope) | 6 | 6 | 64.57 | 64.17 | 112.89 | 113.22 | +0.33 |
| 2021Q4 | WH177 | 6 | 6 | 62.47 | 62.34 | 112.23 | 112.71 | +0.48 |
| 2021Q4 | Client 14 | 6 | 6 | 77.36 | 76.42 | 99.27 | 97.20 | -2.06 |
| 2022Q1 | Full | 13 | 12 | 51.65 | 51.51 | 64.74 | 64.16 | -0.57 |
| 2022Q1 | Client 18 (target scope) | 13 | 12 | 56.59 | 56.24 | 75.11 | 73.04 | -2.06 |
| 2022Q1 | WH177 | 13 | 12 | 52.81 | 52.25 | 72.06 | 69.66 | -2.40 |
| 2022Q1 | Client 14 | 13 | 12 | 65.32 | 65.15 | 83.49 | 83.84 | +0.35 |
| 2022Q2 | Full | 13 | 12 | 47.54 | 47.82 | 52.04 | 51.98 | -0.06 |
| 2022Q2 | Client 18 (target scope) | 13 | 12 | 49.28 | 50.15 | 57.86 | 59.02 | +1.16 |
| 2022Q2 | WH177 | 13 | 12 | 45.70 | 46.61 | 54.69 | 55.73 | +1.04 |
| 2022Q2 | Client 14 | 13 | 12 | 67.64 | 67.55 | 89.20 | 88.93 | -0.27 |
| 2022Q3 | Full | 13 | 12 | 52.25 | 52.25 | 59.32 | 58.47 | -0.85 |
| 2022Q3 | Client 18 (target scope) | 13 | 12 | 48.74 | 48.11 | 70.09 | 67.91 | -2.18 |
| 2022Q3 | WH177 | 13 | 12 | 44.92 | 44.20 | 66.83 | 64.15 | -2.68 |
| 2022Q3 | Client 14 | 13 | 12 | 97.93 | 98.36 | 119.88 | 121.13 | +1.25 |
| 2022Q4 | Full | 8 | 7 | 56.48 | 56.48 | 63.79 | 64.04 | +0.25 |
| 2022Q4 | Client 18 (target scope) | 8 | 7 | 59.25 | 58.77 | 84.32 | 84.55 | +0.23 |
| 2022Q4 | WH177 | 8 | 7 | 55.03 | 54.41 | 78.19 | 77.81 | -0.38 |
| 2022Q4 | Client 14 | 8 | 7 | 128.68 | 127.14 | 180.86 | 177.19 | -3.68 |
| 2023Q1 | Full | 1 (fewer than 3 origins) | 1 | 57.17 | 56.66 | 81.72 | 81.14 | -0.58 |
| 2023Q1 | Client 18 (target scope) | 1 (fewer than 3 origins) | 1 | 66.29 | 65.93 | 113.69 | 113.66 | -0.03 |
| 2023Q1 | WH177 | 1 (fewer than 3 origins) | 1 | 64.51 | 64.07 | 113.51 | 113.51 | +0.00 |
| 2023Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 101.67 | 103.84 | 115.94 | 121.51 | +5.57 |

## Quarterly (old validation, 4 origins)

| Target quarter | Scope | Origins | Partial-horizon origins | MAE Before | MAE After | VN1 Before | VN1 After | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | Full | 1 (fewer than 3 origins) | 1 | 48.92 | 48.97 | 50.53 | 51.62 | +1.09 |
| 2022Q1 | Client 18 (target scope) | 1 (fewer than 3 origins) | 1 | 52.91 | 54.09 | 56.61 | 65.06 | +8.45 |
| 2022Q1 | WH177 | 1 (fewer than 3 origins) | 1 | 48.46 | 49.27 | 49.76 | 57.36 | +7.61 |
| 2022Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 64.83 | 64.46 | 89.07 | 89.31 | +0.24 |
| 2022Q2 | Full | 2 (fewer than 3 origins) | 2 | 52.03 | 52.36 | 56.50 | 56.16 | -0.34 |
| 2022Q2 | Client 18 (target scope) | 2 (fewer than 3 origins) | 2 | 50.05 | 52.22 | 60.16 | 64.98 | +4.82 |
| 2022Q2 | WH177 | 2 (fewer than 3 origins) | 2 | 44.72 | 47.19 | 51.96 | 56.76 | +4.80 |
| 2022Q2 | Client 14 | 2 (fewer than 3 origins) | 2 | 70.02 | 69.59 | 90.52 | 89.17 | -1.36 |
| 2022Q3 | Full | 2 (fewer than 3 origins) | 2 | 53.66 | 53.68 | 61.40 | 60.53 | -0.87 |
| 2022Q3 | Client 18 (target scope) | 2 (fewer than 3 origins) | 2 | 50.63 | 50.26 | 71.33 | 69.70 | -1.63 |
| 2022Q3 | WH177 | 2 (fewer than 3 origins) | 2 | 46.21 | 45.81 | 67.54 | 65.78 | -1.76 |
| 2022Q3 | Client 14 | 2 (fewer than 3 origins) | 2 | 87.67 | 88.28 | 117.06 | 118.92 | +1.86 |
| 2022Q4 | Full | 2 (fewer than 3 origins) | 2 | 55.76 | 55.61 | 63.73 | 64.03 | +0.30 |
| 2022Q4 | Client 18 (target scope) | 2 (fewer than 3 origins) | 2 | 61.42 | 61.10 | 81.25 | 82.11 | +0.87 |
| 2022Q4 | WH177 | 2 (fewer than 3 origins) | 2 | 55.94 | 55.49 | 76.52 | 74.89 | -1.63 |
| 2022Q4 | Client 14 | 2 (fewer than 3 origins) | 2 | 123.74 | 124.06 | 169.05 | 171.45 | +2.40 |
| 2023Q1 | Full | 1 (fewer than 3 origins) | 1 | 57.17 | 56.66 | 81.72 | 81.14 | -0.58 |
| 2023Q1 | Client 18 (target scope) | 1 (fewer than 3 origins) | 1 | 66.29 | 65.93 | 113.69 | 113.66 | -0.03 |
| 2023Q1 | WH177 | 1 (fewer than 3 origins) | 1 | 64.51 | 64.07 | 113.51 | 113.51 | +0.00 |
| 2023Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 101.67 | 103.84 | 115.94 | 121.51 | +5.57 |

## Event versus non-event target weeks

Event cells are target weeks that are event weeks of the series' warehouse under the pre-registered rule (retrospective labelling for evaluation only). Each stratum is aggregated within origin, then averaged over the origins that contain it.

| Split | Scope | Stratum | Origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Full | event weeks | 4 | 80.22 | 80.33 | -41.63 | -41.07 | 121.85 | 121.40 | -0.44 |
| old validation | Full | non-event weeks | 4 | 49.45 | 49.47 | -1.13 | -0.38 | 52.30 | 51.97 | -0.34 |
| old validation | Client 18 (target scope) | event weeks | 4 | 82.92 | 83.38 | -32.81 | -32.19 | 123.48 | 124.64 | +1.16 |
| old validation | Client 18 (target scope) | non-event weeks | 4 | 50.60 | 51.24 | -10.05 | -7.87 | 62.81 | 64.96 | +2.15 |
| old validation | WH177 | event weeks | 2 | 66.17 | 66.38 | -59.79 | -60.26 | 125.96 | 126.64 | +0.68 |
| old validation | WH177 | non-event weeks | 4 | 46.60 | 47.17 | -11.16 | -9.18 | 58.63 | 60.66 | +2.03 |
| old validation | Client 18 excl. WH177 | event weeks | 4 | 85.29 | 85.66 | -29.14 | -28.58 | 122.19 | 123.30 | +1.12 |
| old validation | Client 18 excl. WH177 | non-event weeks | 4 | 73.02 | 74.04 | -4.11 | -0.95 | 86.01 | 88.75 | +2.74 |
| old validation | Client 14 | event weeks | 1 | 106.73 | 107.35 | 14.79 | 17.30 | 121.52 | 124.65 | +3.12 |
| old validation | Client 14 | non-event weeks | 4 | 96.76 | 97.30 | 15.06 | 16.41 | 133.34 | 135.35 | +2.02 |
| selection | Full | event weeks | 29 | 78.88 | 78.84 | -44.04 | -43.26 | 123.24 | 122.67 | -0.58 |
| selection | Full | non-event weeks | 29 | 50.41 | 50.46 | -2.92 | -2.83 | 58.04 | 57.51 | -0.53 |
| selection | Client 18 (target scope) | event weeks | 29 | 76.73 | 76.59 | -42.81 | -41.38 | 125.73 | 125.30 | -0.43 |
| selection | Client 18 (target scope) | non-event weeks | 29 | 51.02 | 51.02 | -8.27 | -8.18 | 64.14 | 63.64 | -0.49 |
| selection | WH177 | event weeks | 16 | 69.54 | 68.99 | -63.85 | -63.12 | 133.40 | 132.10 | -1.30 |
| selection | WH177 | non-event weeks | 29 | 47.40 | 47.34 | -9.31 | -9.43 | 61.02 | 60.51 | -0.51 |
| selection | Client 18 excl. WH177 | event weeks | 29 | 77.70 | 77.60 | -37.35 | -36.37 | 121.24 | 121.31 | +0.06 |
| selection | Client 18 excl. WH177 | non-event weeks | 29 | 71.25 | 71.63 | -2.46 | -1.24 | 84.69 | 85.78 | +1.09 |
| selection | Client 14 | event weeks | 8 | 87.53 | 86.33 | -11.88 | -12.88 | 121.82 | 119.19 | -2.63 |
| selection | Client 14 | non-event weeks | 29 | 86.96 | 86.79 | 6.98 | 6.73 | 111.64 | 111.76 | +0.12 |

## Leave-one-season-out

Control is unchanged. Columns: VN1 with all event info, without 2021 Q4 event info, without 2022 Q4 event info, each with its delta to the control.

| Split | Scope | Control VN1 | All seasons | delta | No 2021 Q4 | delta | No 2022 Q4 | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Client 18 (target scope) | 71.19 | 73.34 | +2.14 | 70.68 | -0.51 | 73.99 | +2.80 |
| old validation | WH177 | 66.56 | 68.54 | +1.98 | 66.11 | -0.44 | 69.23 | +2.67 |
| old validation | Client 18 excl. WH177 | 94.42 | 97.41 | +2.99 | 93.52 | -0.90 | 97.90 | +3.48 |
| old validation | Client 14 | 125.23 | 127.15 | +1.92 | 125.23 | -0.00 | 127.50 | +2.27 |
| old validation | Full | 58.12 | 57.95 | -0.17 | 58.95 | +0.83 | 58.10 | -0.02 |
| old validation | Other 45 clients | 60.35 | 60.05 | -0.30 | 60.95 | +0.60 | 60.27 | -0.08 |
| selection | Client 18 (target scope) | 75.89 | 74.92 | -0.96 | 76.03 | +0.15 | 75.30 | -0.59 |
| selection | WH177 | 72.40 | 71.41 | -0.99 | 72.85 | +0.45 | 71.80 | -0.60 |
| selection | Client 18 excl. WH177 | 94.68 | 95.29 | +0.62 | 94.52 | -0.15 | 95.64 | +0.96 |
| selection | Client 14 | 109.58 | 109.63 | +0.05 | 111.37 | +1.79 | 110.26 | +0.68 |
| selection | Full | 64.05 | 63.52 | -0.53 | 63.80 | -0.24 | 63.68 | -0.36 |
| selection | Other 45 clients | 64.94 | 64.45 | -0.49 | 64.61 | -0.33 | 64.73 | -0.21 |

## Origin-level paired outcomes for the target scope (Client 18)

| Split | Origins improved | Origins scored | Mean delta VN1 |
| --- | ---: | ---: | ---: |
| old validation (4 origins) | 1 | 4 | +2.14 |
| selection (29 origins) | 18 | 29 | -0.96 |

## Pre-registered gate

| Check | Result |
| --- | ---: |
| G1 target scope VN1 improves on selection | pass |
| G1 target scope VN1 improves on old validation | fail |
| G2 full VN1 not worse on selection (tolerance 0.005 pp) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (selection) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (old validation) | pass |
| G4 gain survives without 2021 Q4 event info (delta < 0 and at least 25% of the full gain, selection) | fail |
| G4 gain survives without 2022 Q4 event info (delta < 0 and at least 25% of the full gain, selection) | pass |

Deltas are After minus Before in percentage points: target scope -0.96 (selection), +2.14 (old validation); full VN1 selection -0.53; other 45 clients -0.49 (selection), -0.30 (old validation); without 2021 Q4 +0.15; without 2022 Q4 -0.59.

All checks pass: no.

## Reading of the results

- Selection (29 origins): full VN1 improves by 0.53 pp and the other 45 clients by 0.49 pp, with MAE flat (+0.04 and +0.05) and bias moving slightly toward zero. The gain is mostly a bias effect, not an accuracy effect.
- Selection, WH177 improves by 0.99 pp (event weeks -1.30 pp), but Client 18 excluding WH177 worsens by 0.62 pp, so the target scope gain of 0.96 pp comes from WH177 alone.
- Old validation (4 origins): the target scope worsens by 2.14 pp (WH177 +1.98, Client 18 excluding WH177 +2.99) and only 1 of 4 origins improves, while full VN1 improves by 0.17 pp.
- Selection origin-level outcome for Client 18: 18 of 29 origins improve.
- Quarterly (selection): the Client 18 gain sits in 2022Q1 and 2022Q3, while 2021Q4 (+0.33) and 2022Q4 (+0.23) worsen; the Q4 event quarters do not show the hoped-for gain. Quarters with fewer than 3 origins (2023Q1, and every old-validation quarter) are flagged and are not evidence. Every quarter contains partial-horizon origins, so quarterly cells are mixed across boundaries.
- Event versus non-event weeks: on selection the target-scope gain is split evenly (event -0.43 pp, non-event -0.49 pp), so the event features do not specifically help at event weeks, which contradicts the mechanism in the hypothesis. On old validation the non-event weeks worsen most (+2.15 pp).
- Leave-one-season-out (selection, Client 18 target scope): control 75.89, all seasons 74.92 (-0.96), without 2021 Q4 76.03 (+0.15), without 2022 Q4 75.30 (-0.59). The gain disappears when the 2021 Q4 season is removed, so it depends on one season. Without 2022 Q4 the gain keeps 61 percent of the full gain. Full VN1 on selection improves in both leave-one-out runs (-0.24, -0.36), and old validation is reported but not gated.

## Gate outcome

| Check | Result |
| --- | ---: |
| G1 target scope VN1 improves on selection | pass |
| G1 target scope VN1 improves on old validation | fail |
| G2 full VN1 not worse on selection (tolerance 0.005 pp) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (selection) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (old validation) | pass |
| G4 gain survives without 2021 Q4 event info | fail |
| G4 gain survives without 2022 Q4 event info | pass |

Any failure gives "did not help", so the verdict is did not help.
No test, threshold or gate was changed after seeing the results.

## Data protection statement

Confirmation (22 origins) and old test (2023) were not scored, loaded or inspected in this experiment and remain untouched for one final paired run.
Because the gate failed, the final paired run on confirmation and old test is not justified for this design as pre-registered.
Limits: the full-scope numbers show a small selection gain, but the target-scope evidence is contradictory between the two splits and rests on one season, so the hypothesis is not supported.
