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
