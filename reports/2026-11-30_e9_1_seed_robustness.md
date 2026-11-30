# E9.1-S Seed Robustness of E9.1 (2026-11-30)

Status: pre-registered before the dataset was uploaded or the kernel was pushed; results are appended in a later commit.
Parent experiment: `reports/2026-11-30_e9_1_fresh_partial_horizon_rows.md` (seed 0: full VN1 -1.14 pp on selection, -0.89 pp on old validation, all of G1 to G4 passed).

## 1. Question and single changed factor

- Question: is the E9.1 headline gain a property of fresh partial-horizon rows, or a lucky draw of the GBM seed 0?
- Single changed factor: the GBM seed, 0 versus 1 and 2.
  Nothing else changes: same code path (`scripts/e9_1_fresh_rows.py` functions are imported, not copied), same data bounded to week 130, same features, same hyperparameters, same blend weights, same Chronos-2, naive and TSB forecasts, same scoring, scikit-learn 1.8.0.
- The comparison inside each seed is still the E9.1 pair (published control versus fresh rows), both recomputed in the same kernel with that seed, so each seed has its own Before and After.

## 2. What the seed controls (verified in the code)

The seed is not inert: `v2.SEED` enters in two places (`scripts/07_forecast_v2.py`, `training_set` and `fit_predict`).

1. `HistGradientBoostingRegressor(random_state=SEED)`.
   The model is built with the default `early_stopping="auto"`, which switches early stopping on when there are more than 10,000 rows (always true here).
   The seed therefore selects the random 10 percent validation split used to stop boosting (so also the 90 percent of rows the trees are fitted on and the number of trees, at most 250) and the histogram bin subsample.
   Probe on synthetic Poisson data with the same hyperparameters (scikit-learn 1.9.1 locally): seeds 0, 1, 2 stopped at 56, 58 and 56 trees and gave predictions differing by up to 0.49, while a repeated seed 0 was identical (difference 0.0).
   So the seed test is not vacuous, and the same seed reproduces itself.
2. The per-origin row subsample `default_rng(SEED + o)` applies only where the 1.2 million row cap binds (origins from 85 onward, as noted in E9.1); there the seed also changes which rows are kept, and the keep fraction differs between control and treated.

Not controlled by the seed: features, targets, scale, Chronos-2, naive, TSB, blend weights (all deterministic given the data).

## 3. Design

- Seeds: 1 and 2 are run now.
  Seed 0 is taken from the existing E9.1 forecasts (pulled and scored already; selection and old validation only), so the three seeds are 0, 1, 2.
- Kernel: one CPU kernel runs seeds 1 and 2 sequentially, each over the 29 selection origins (66, 68, ..., 118), control and treated at every origin.
  The old validation origins (79, 92, 105, 118) are a subset of the selection origins, so the same forecasts score both splits, as in E9.1.
- Seed 0 reproduction (cheap, reported, not asserted): in the same kernel, at origins 66 and 79, the seed 0 control and treated GBM forecasts are recomputed and compared with the saved E9.1 forecasts (maximum absolute difference).
  The full-panel seed 0 numbers (57.23 and 62.91 treated, 58.12 and 64.05 control, tolerance 0.006) are re-scored locally from the saved E9.1 forecasts with the same report code, which must give the same values.
  Differences that are not exactly zero are reported as thread-level numerical noise of the seed 0 reference, not hidden.
- Leakage: the leakage unit test of E9.1 (treated rows unchanged when values at weeks at or after the origin are randomised) is seed independent and the row rule code is identical, so it is not repeated.
  Only weeks at most 130 are uploaded.
  Confirmation (22 origins) and old-test (2023) labels, forecasts and errors are not loaded, scored, printed or inspected.
  Under AGENTS.md this experiment is a train-side robustness check and does not replace the final holdout scoring of E9.1 at stage F.

## 4. Reporting

- For every seed and for each split (old validation, selection): Before and After tables with full VN1, MAE and bias, Client 0 (labels not trusted, never gated), other 45 clients, plus pooled bias h1-6 for full and other 45 clients, origins improved, and the quarterly table by target calendar quarter (origins per quarter, flag below 3 origins, partial-horizon count).
- A three-seed summary: gain per seed, mean, min, max, range and standard deviation of the gain (full and other 45 clients, both splits), per-seed other 45 clients result and per-seed bias h1-6.

## 5. Pre-registered decision rule (fixed now)

E9.1 is called **seed-stable** if all three hold, using the full-panel VN1 gain After minus Before in pp over seeds 0, 1 and 2:

1. On selection the gain is at most -0.10 pp for every seed, including seed 0.
2. On selection the mean gain over the three seeds is at most -0.50 pp.
3. On old validation the mean gain over the three seeds is negative.

Otherwise E9.1 is called **seed-unstable**, and the user is told that the headline gain is not trustworthy.
No threshold or test changes after seeing results.
The spread of the gain across seeds is reported whatever the verdict, but is not part of the rule.
If a kernel failure leaves fewer than three seeds, no verdict is issued and the missing seed is reported.

## 6. Execution

- Script: `scripts/e9_1_seed_robustness.py` (train mode on Kaggle, report mode local and light).
- Kernel and dataset under `kaggle_e9_1_seeds/`; results are not pulled or scored before the kernel is COMPLETE.
- Expected runtime about 1.5 hours per seed, about 3 hours in total.

## 7. Execution status (2026-11-30)

- Dataset `quyenuit24/vn1-e9-1-seeds-source-20261130` uploaded (private, weeks at most 130 only; the zip is not committed).
- Kernel `quyenuit24/vn1-e9-1-seeds-cpu` (version 1, CPU, private, seeds 1 and 2 sequentially) pushed.
  Status returned by Kaggle right after the push: `KernelWorkerStatus.RUNNING`.
- Nothing is pulled or scored until the status is COMPLETE.
  Next step: pull `/kaggle/working/e9_1_seeds/` to `kaggle_e9_1_seeds/pulled/`, run `scripts/e9_1_seed_robustness.py report --seed-dirs 0=kaggle_e9_1/pulled/e9_1 1=<seed1 dir> 2=<seed2 dir>`, and append the per-seed Before and After tables, the three-seed summary and the verdict of section 5.

## 8. Results (2026-12-01)

Scope: selection (29 origins) and old validation (4 origins) only.
Confirmation (22 origins) and old test (2023) were not scored, loaded, printed or inspected.

### 8.1 Kernel log checks

- Kernel `quyenuit24/vn1-e9-1-seeds-cpu` status COMPLETE; log prints `SEED 1 DONE`, `SEED 2 DONE`, `DONE`; both seeds have 29 of 29 origins.
- Seed 0 reproduction at origins 66 and 79: `max_abs_diff_control` 0.0 and `max_abs_diff_fresh` 0.0 (exactly equal) at both origins (informational).
  The local re-score of the saved seed 0 forecasts gives 58.12 and 64.05 (control), 57.23 and 62.91 (treated), matching the pre-registered values.
- Warnings: one pandas FutureWarning on `.fillna` in `scripts/06_forecast.py` (pre-existing, harmless) and nbconvert SyntaxWarnings after the run; no errors or tracebacks.
- Report command (no code change needed): `.venv/Scripts/python.exe -I scripts/e9_1_seed_robustness.py report --seed-dirs 0=kaggle_e9_1/pulled/e9_1 1=kaggle_e9_1_seeds/pulled/e9_1_seeds/seed1 2=kaggle_e9_1_seeds/pulled/e9_1_seeds/seed2 --tables-out kaggle_e9_1_seeds/results/tables.md --json-out kaggle_e9_1_seeds/results/summary.json`.

### 8.2 Tables (generated by the report step, unedited)

### Seed 0, old validation (4 origins)

Before is the control GBM inside the final group blend, After adds the fresh partial-horizon rows (percent).
Origins improved (full VN1): 3 of 4.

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
| Full bias h1-6 | -3.79 | -4.02 | -0.23 |
| Other 45 clients bias h1-6 | -5.69 | -5.70 | -0.00 |

#### Seed 0, selection (29 origins)

Before is the control GBM inside the final group blend, After adds the fresh partial-horizon rows (percent).
Origins improved (full VN1): 23 of 29.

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
| Full bias h1-6 | -6.19 | -5.37 | +0.82 |
| Other 45 clients bias h1-6 | -7.34 | -6.49 | +0.85 |

#### Seed 0, quarterly by target quarter, full scope, selection

| Target quarter | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | 6 | 6 | 63.48 | 59.69 | -18.40 | -16.97 | 102.90 | 94.45 | -8.44 |
| 2022Q1 | 13 | 12 | 51.65 | 51.34 | -7.75 | -7.55 | 64.74 | 64.33 | -0.40 |
| 2022Q2 | 13 | 12 | 47.54 | 46.86 | -3.21 | -2.78 | 52.04 | 50.52 | -1.52 |
| 2022Q3 | 13 | 12 | 52.25 | 51.89 | -4.73 | -4.38 | 59.32 | 58.92 | -0.39 |
| 2022Q4 | 8 | 7 | 56.48 | 56.35 | -7.31 | -7.22 | 63.79 | 63.85 | +0.06 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 57.17 | 56.97 | -24.55 | -24.89 | 81.72 | 81.86 | +0.14 |

#### Seed 0, quarterly by target quarter, full scope, old validation

| Target quarter | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | 1 (fewer than 3 origins) | 1 | 48.92 | 48.54 | 1.61 | -1.11 | 50.53 | 49.65 | -0.88 |
| 2022Q2 | 2 (fewer than 3 origins) | 2 | 52.03 | 51.92 | -1.83 | -1.05 | 56.50 | 54.96 | -1.54 |
| 2022Q3 | 2 (fewer than 3 origins) | 2 | 53.66 | 53.37 | -7.74 | -7.06 | 61.40 | 60.43 | -0.98 |
| 2022Q4 | 2 (fewer than 3 origins) | 2 | 55.76 | 55.54 | -7.97 | -8.78 | 63.73 | 64.32 | +0.59 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 57.17 | 56.97 | -24.55 | -24.89 | 81.72 | 81.86 | +0.14 |

#### Seed 1, old validation (4 origins)

Before is the control GBM inside the final group blend, After adds the fresh partial-horizon rows (percent).
Origins improved (full VN1): 3 of 4.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 58.14 | 56.95 | -1.19 |
| Full MAE | 51.67 | 51.39 | -0.29 |
| Full Bias | -5.47 | -5.56 | -0.09 |
| Client 0 (labels not trusted) VN1 | 78.64 | 79.47 | +0.83 |
| Client 0 (labels not trusted) MAE | 61.92 | 62.26 | +0.34 |
| Client 0 (labels not trusted) Bias | 16.72 | 17.20 | +0.49 |
| Other 45 clients VN1 | 60.17 | 58.97 | -1.20 |
| Other 45 clients MAE | 50.97 | 50.67 | -0.30 |
| Other 45 clients Bias | -8.20 | -8.29 | -0.10 |
| Full bias h1-6 | -3.63 | -3.74 | -0.11 |
| Other 45 clients bias h1-6 | -5.41 | -5.45 | -0.04 |

#### Seed 1, selection (29 origins)

Before is the control GBM inside the final group blend, After adds the fresh partial-horizon rows (percent).
Origins improved (full VN1): 21 of 29.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 63.57 | 62.97 | -0.61 |
| Full MAE | 53.02 | 52.55 | -0.47 |
| Full Bias | -8.36 | -7.46 | +0.90 |
| Client 0 (labels not trusted) VN1 | 81.84 | 81.90 | +0.06 |
| Client 0 (labels not trusted) MAE | 62.74 | 62.82 | +0.09 |
| Client 0 (labels not trusted) Bias | 19.11 | 19.08 | -0.03 |
| Other 45 clients VN1 | 64.54 | 63.74 | -0.80 |
| Other 45 clients MAE | 52.32 | 51.83 | -0.49 |
| Other 45 clients Bias | -10.10 | -9.18 | +0.93 |
| Full bias h1-6 | -6.46 | -5.43 | +1.02 |
| Other 45 clients bias h1-6 | -7.58 | -6.50 | +1.08 |

#### Seed 1, quarterly by target quarter, full scope, selection

| Target quarter | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | 6 | 6 | 62.74 | 60.02 | -20.41 | -16.84 | 102.68 | 95.44 | -7.25 |
| 2022Q1 | 13 | 12 | 51.45 | 51.48 | -8.44 | -7.18 | 64.35 | 64.45 | +0.10 |
| 2022Q2 | 13 | 12 | 47.56 | 46.92 | -3.14 | -2.68 | 52.10 | 50.61 | -1.50 |
| 2022Q3 | 13 | 12 | 52.18 | 51.82 | -4.67 | -4.43 | 58.92 | 58.81 | -0.11 |
| 2022Q4 | 8 | 7 | 56.49 | 56.25 | -7.10 | -7.12 | 63.60 | 63.37 | -0.23 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 56.72 | 56.48 | -25.35 | -24.63 | 82.07 | 81.11 | -0.97 |

#### Seed 1, quarterly by target quarter, full scope, old validation

| Target quarter | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | 1 (fewer than 3 origins) | 1 | 49.78 | 48.95 | 1.86 | -0.52 | 51.63 | 49.47 | -2.16 |
| 2022Q2 | 2 (fewer than 3 origins) | 2 | 52.55 | 52.10 | -1.02 | -0.84 | 57.26 | 54.99 | -2.27 |
| 2022Q3 | 2 (fewer than 3 origins) | 2 | 53.30 | 52.99 | -8.23 | -7.24 | 61.53 | 60.23 | -1.30 |
| 2022Q4 | 2 (fewer than 3 origins) | 2 | 55.58 | 55.48 | -8.42 | -8.43 | 64.00 | 63.91 | -0.09 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 56.72 | 56.48 | -25.35 | -24.63 | 82.07 | 81.11 | -0.97 |

#### Seed 2, old validation (4 origins)

Before is the control GBM inside the final group blend, After adds the fresh partial-horizon rows (percent).
Origins improved (full VN1): 2 of 4.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 57.69 | 57.31 | -0.38 |
| Full MAE | 51.37 | 51.40 | +0.03 |
| Full Bias | -5.70 | -5.91 | -0.20 |
| Client 0 (labels not trusted) VN1 | 80.39 | 76.96 | -3.43 |
| Client 0 (labels not trusted) MAE | 62.28 | 61.44 | -0.84 |
| Client 0 (labels not trusted) Bias | 18.11 | 15.51 | -2.60 |
| Other 45 clients VN1 | 59.78 | 59.30 | -0.49 |
| Other 45 clients MAE | 50.65 | 50.76 | +0.11 |
| Other 45 clients Bias | -8.52 | -8.53 | -0.02 |
| Full bias h1-6 | -3.76 | -4.03 | -0.27 |
| Other 45 clients bias h1-6 | -5.49 | -5.71 | -0.23 |

#### Seed 2, selection (29 origins)

Before is the control GBM inside the final group blend, After adds the fresh partial-horizon rows (percent).
Origins improved (full VN1): 21 of 29.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 63.61 | 62.86 | -0.75 |
| Full MAE | 52.95 | 52.61 | -0.35 |
| Full Bias | -8.51 | -7.36 | +1.14 |
| Client 0 (labels not trusted) VN1 | 81.08 | 81.71 | +0.63 |
| Client 0 (labels not trusted) MAE | 62.37 | 62.89 | +0.52 |
| Client 0 (labels not trusted) Bias | 18.71 | 18.82 | +0.11 |
| Other 45 clients VN1 | 64.62 | 63.48 | -1.14 |
| Other 45 clients MAE | 52.28 | 51.86 | -0.41 |
| Other 45 clients Bias | -10.23 | -9.09 | +1.14 |
| Full bias h1-6 | -6.69 | -5.18 | +1.51 |
| Other 45 clients bias h1-6 | -7.78 | -6.29 | +1.49 |

#### Seed 2, quarterly by target quarter, full scope, selection

| Target quarter | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | 6 | 6 | 61.74 | 59.74 | -21.45 | -16.61 | 100.00 | 94.64 | -5.36 |
| 2022Q1 | 13 | 12 | 51.43 | 51.36 | -8.24 | -7.60 | 64.39 | 64.13 | -0.27 |
| 2022Q2 | 13 | 12 | 47.39 | 47.03 | -3.56 | -2.48 | 52.15 | 50.77 | -1.37 |
| 2022Q3 | 13 | 12 | 52.19 | 52.04 | -4.85 | -4.28 | 58.90 | 59.24 | +0.33 |
| 2022Q4 | 8 | 7 | 56.28 | 56.55 | -7.26 | -6.95 | 63.53 | 64.14 | +0.61 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 56.63 | 56.42 | -24.38 | -23.94 | 81.01 | 80.36 | -0.65 |

#### Seed 2, quarterly by target quarter, full scope, old validation

| Target quarter | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | 1 (fewer than 3 origins) | 1 | 48.89 | 48.96 | 1.18 | -0.52 | 50.07 | 49.48 | -0.59 |
| 2022Q2 | 2 (fewer than 3 origins) | 2 | 51.87 | 52.22 | -2.00 | -0.83 | 55.70 | 55.75 | +0.05 |
| 2022Q3 | 2 (fewer than 3 origins) | 2 | 53.37 | 53.16 | -7.71 | -7.67 | 61.08 | 60.83 | -0.25 |
| 2022Q4 | 2 (fewer than 3 origins) | 2 | 55.13 | 55.45 | -8.52 | -9.26 | 63.65 | 64.71 | +1.06 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 56.63 | 56.42 | -24.38 | -23.94 | 81.01 | 80.36 | -0.65 |

## Three-seed summary

#### Selection (29 origins)

| Seed | Full VN1 Before (sel) | Full VN1 After (sel) | Gain full (sel) | Gain other 45 (sel) | Origins improved | Bias h1-6 full B | A | Bias h1-6 other 45 B | A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 64.05 | 62.91 | -1.14 | -1.32 | 23/29 | -6.19 | -5.37 | -7.34 | -6.49 |
| 1 | 63.57 | 62.97 | -0.61 | -0.80 | 21/29 | -6.46 | -5.43 | -7.58 | -6.50 |
| 2 | 63.61 | 62.86 | -0.75 | -1.14 | 21/29 | -6.69 | -5.18 | -7.78 | -6.29 |

#### Old validation (4 origins)

| Seed | Full VN1 Before (old val) | Full VN1 After (old val) | Gain full (old val) | Gain other 45 (old val) | Origins improved | Bias h1-6 full B | A | Bias h1-6 other 45 B | A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 58.12 | 57.23 | -0.89 | -1.08 | 3/4 | -3.79 | -4.02 | -5.69 | -5.70 |
| 1 | 58.14 | 56.95 | -1.19 | -1.20 | 3/4 | -3.63 | -3.74 | -5.41 | -5.45 |
| 2 | 57.69 | 57.31 | -0.38 | -0.49 | 2/4 | -3.76 | -4.03 | -5.49 | -5.71 |

#### Spread of the gain across seeds

| Quantity (pp, After minus Before) | Mean | Min | Max | Range | Std (n-1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full VN1 gain, selection | -0.83 | -1.14 | -0.61 | 0.54 | 0.28 |
| Full VN1 gain, old validation | -0.82 | -1.19 | -0.38 | 0.81 | 0.41 |
| Other 45 gain, selection | -1.08 | -1.32 | -0.80 | 0.52 | 0.26 |
| Other 45 gain, old validation | -0.92 | -1.20 | -0.49 | 0.72 | 0.38 |

#### Pre-registered decision rule

| Check | Result |
| --- | ---: |
| Selection full-VN1 gain at most -0.10 for every seed [(0, '-1.14'), (1, '-0.61'), (2, '-0.75')] | pass |
| Selection mean gain over seeds at most -0.50 (mean -0.83) | pass |
| Old validation mean gain negative (mean -0.82) | pass |

Verdict: **seed-stable**.


## 9. Verdict by the frozen decision rule

**E9.1 is seed-stable.**

1. Selection gain at most -0.10 pp for every seed: -1.14, -0.61, -0.75 (pass).
2. Selection mean gain at most -0.50 pp: -0.83 (pass).
3. Old validation mean gain negative: -0.82 (pass).

Reasons and caveats:

- The full-panel gain is negative for all three seeds on both splits.
  The seed spread on selection is 0.54 pp (std 0.28) and on old validation 0.81 pp (std 0.41), so seed 0 (-1.14) was the most favourable draw on selection but not an outlier that carries the result.
- Other 45 clients improve for every seed on both splits (selection -1.32, -0.80, -1.14; old validation -1.08, -1.20, -0.49).
- Bias h1-6 on selection moves toward zero for every seed (full: -6.19 to -5.37, -6.46 to -5.43, -6.69 to -5.18).
  On old validation bias h1-6 moves slightly more negative for all seeds (by 0.11 to 0.27), so the bias improvement is a selection-split property and is not claimed for old validation.
- Client 0 (labels not trusted, never gated) is mixed on selection (+1.18, +0.06, +0.63) and is not part of the verdict.
- Quarterly view: the gain is concentrated in 2021Q4 targets (-8.44, -7.25, -5.36 VN1 points, 6 origins each, all partial horizons) and 2022Q2 (about -1.4 to -1.5 for all seeds); 2022Q3 and 2022Q4 are near zero with mixed sign.
  All old validation quarters and 2023Q1 have fewer than 3 origins and are descriptive only.
- Old validation has only 4 origins (2 of 4 improved for seed 2), so its seed 2 gain (-0.38) is weak; the rule is met because it uses the mean.
- This is a train-side robustness check and does not replace the final paired holdout scoring of E9.1; confirmation and old test were not scored.
