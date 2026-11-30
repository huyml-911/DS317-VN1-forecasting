# E9.3 Stronger Leaf Regularization (2026-11-30)

Status: executed on Kaggle and scored on selection and old validation only; verdict did not help (section 8).
Plan: `todos/2026-11-30_final_research_plan.md` (E9.3).
Direction report: `reports/2026-11-30_research_directions_underfit_overfit.md`.
Pattern reused from E9.1: `scripts/e9_1_fresh_rows.py` and `kaggle_e9_1/`.

## 1. Hypothesis and single changed factor

- Hypothesis: the generalization gap of Clients 14, 22, 30 and WH177 (in-sample over out-of-sample VN1 ratio 0.53 to 0.59) is partly variance; larger leaves shrink client-specific splits and lower out-of-sample error on these clients.
- Single changed factor: `min_samples_leaf` of the global `HistGradientBoostingRegressor` from 100 to 400.
  One value, fixed now, no search.
- Components that use `min_samples_leaf` (checked in `07_forecast_v2.fit_predict` and `thu_nghiem_toi_uu/b1_thanh_phan.py`): only the global GBM component of the final blend, configured by `b1.GBM["gbm"]["min_leaf"]`.
  The other blend components do not use it: Chronos-2 (saved arrays), naive, TSB.
  The Client 0 two-stage routing is not part of the published baseline blend.
  `scripts/06_forecast.py` also builds an `HistGradientBoostingRegressor` with `min_samples_leaf=100`, but it is the older single-model baseline and is not a blend component, so it is not changed.
- Everything else is identical: the 54 features, target, Poisson loss, 250 iterations, learning rate 0.07, 63 leaf nodes, L2 1, sample weight s to the power 0.5, seed 0, training rows (grid origins t at most o - 13, all 13 horizons, 1.2 million row cap with the same sampling stream), Chronos-2, naive, TSB and the blend weights.
  The kernel asserts that the two configurations differ only in `min_leaf`.
- Fresh partial-horizon rows (E9.1) are not enabled; this pair is against the published baseline and stacking happens at stage F.

## 2. Control, data and protocol

- Synchronized demo-package code and data bounded to week 130 (the E7.1 bundle with this script), scikit-learn 1.8.0, seed 0, per-origin GBM protocol of `reports/baseline_tron_nhom_hai_cach_chia.md`.
- Control (min_samples_leaf 100) is recomputed in the same kernel from the same arrays and the same training rows; the kernel stops unless it reproduces full VN1 58.12 (old validation) and 64.05 (selection) within 0.006, before any treated fit.
- Splits scored: old validation (79, 92, 105, 118) and selection (29 origins, 66 to 118); target weeks at most 130.
- Only weeks at most 130 are uploaded.
  Confirmation (22 origins) and old-test (2023) labels, forecasts and errors are not loaded, scored or inspected.
  Under AGENTS.md the experiment is not complete until the holdout is scored once at stage F, and only if this pair passes its train-side gate.
- In-sample aggregates for the mechanism check come from the same fits (the fitted model predicting its own sampled training rows, revenue units, valid cells), aggregated by (fit origin, training origin, client, WH177 flag, horizon), for control and treated.

## 3. Tests fixed before the run

- Leakage unit test (in the kernel before any fit, results saved): at origins 66, 100 and 118, every training row (features, labels, scale and row index of grid origins t at most o - 13) is unchanged when every revenue, sales and price value at weeks at or after the origin is replaced by random values; the test also asserts that labels of the non-training origins in (o - 13, o) do change, so it is sensitive.
- Control reproduction: full VN1 58.12 and 64.05 within 0.006, else the kernel stops.
- Configuration test: treated and control configurations differ only in `min_leaf` (100 against 400).
- Row identity test: the rebuilt in-sample row index has the same length as the training matrix at every fit.

## 4. Scopes and reporting

- Target scope: Clients 14, 22, 30 and WH177 (Client 18, warehouse 177) pooled; the other 45 clients and the full panel for the guard gates.
- Also shown, never gated: Client 0 (labels not trusted at these origins), top 10 clients pooled and individually, Clients 14, 18, 22, 30, WH177.
- Metrics per scope and split: VN1, MAE and signed bias (percent), per origin then averaged.
- Horizon buckets h1-3, h4-6, h7-9, h10-13 for full, other 45, target scope, Client 14, WH177.
- Quarterly table by target calendar quarter (weekly errors aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE + |quarterly bias|, averaged over origins) with origin counts, a flag below 3 origins and partial-horizon counts.
- Origin-level paired counts for the full panel and the target scope.
- Script: `scripts/e9_3_leaf_regularization.py` (train mode on Kaggle, report mode local and light).

## 5. Pre-registered gate (fixed now)

- G1: target-scope VN1 improves by at least 0.10 pp on selection and on old validation (After minus Before at most -0.10 on both).
- G2: full VN1 on selection does not worsen (After minus Before at most +0.005).
- G3: other 45 clients not worse by more than 0.10 pp on either split.
- G4: leave-one-year-of-origins on selection, on the target scope: improvement of at least 0.10 pp both without the 2021 origins (66 to 76 removed) and without the 2022 origins (78 to 118 removed), computed from the saved per-origin forecasts.
- G5: not applicable (a hyperparameter, not a calendar or seasonal factor).
- Mechanism check (not gated), on the GBM component alone, target scope, selection: the in-sample VN1 rises by less than the out-of-sample VN1 falls.
  In-sample VN1: for every fit origin and training origin, the GBM error on its own training cells (MAE + |bias|, revenue-weighted), averaged over training origins and then over fit origins.
  Out-of-sample VN1: the GBM forecasts at the origin on all valid cells, averaged over origins.
  Pass when the out-of-sample change is negative and the in-sample change (After minus Before) is smaller than the absolute out-of-sample change.
- Kill criteria: gate failure; or the in-sample VN1 rises while the out-of-sample VN1 of the GBM component does not fall (the falsifier of the regularisation reading in the underfit analysis).
- Any failure gives "did not help"; no threshold changes after seeing results.
- Expected gain: small.
  The in-sample bias is near zero, so the gap is mostly drift after the training window, not variance; a gain beyond 0.3 pp on the target scope would be a surprise.

## 6. Execution

- Kernel `quyenuit24/vn1-e9-3-leaf-regularization-cpu` (Kaggle CPU, private), dataset `quyenuit24/vn1-e9-3-source-20261130` (bounded long table, Chronos-2 arrays of the 29 selection origins, demo-package code, `scripts/e9_3_leaf_regularization.py`).
- Bundle builder: `kaggle_e9_3/make_bundle.py`; runner: `kaggle_e9_3/kernel/runner.py`.
- Results are not pulled or scored before the kernel is COMPLETE.

## 7. Execution log

- Dataset `quyenuit24/vn1-e9-3-source-20261130` uploaded (status ready); bundle holds weeks at most 130 only.
- Kernel `quyenuit24/vn1-e9-3-leaf-regularization-cpu` version 1 pushed on 2026-11-30 after the pre-registration commit 7adecc5; status RUNNING.
- Not pulled or scored until COMPLETE.

## 8. Results (appended after the kernel was COMPLETE)

Pulled files: `kaggle_e9_3/pulled/e9_3/` (forecasts, in-sample aggregates, tests) and the Kaggle log; the large feature caches were not pulled.
Scored by `.venv/Scripts/python.exe -I scripts/e9_3_leaf_regularization.py report --pulled kaggle_e9_3/pulled/e9_3 --tables-out kaggle_e9_3/pulled/report_tables.md --json-out kaggle_e9_3/pulled/report.json`.
No definition, test, threshold or gate was changed after seeing results.

### 8.1 Kernel checks

- Leakage test: passed at origins 66, 100 and 118 (525,447, 1,531,439 and 2,130,297 training rows unchanged; 126,490, 229,092 and 247,629 excluded labels changed, so the test is sensitive).
- Configuration test: passed; control and treated configurations differ only in `min_leaf` (100 against 400), scikit-learn 1.8.0, seed 0 (`fit_meta.json`).
- Row identity test: passed (the kernel assertion on the rebuilt row index did not fire and the kernel finished).
- Control reproduction: old validation 58.1201 (target 58.12) and selection 64.0467 (target 64.05), within 0.006.

### 8.2 Tables

#### Control reproduction

| Split | Published | Recomputed control (same kernel) |
| --- | ---: | ---: |
| Full VN1, old validation | 58.12 | 58.1201 |
| Full VN1, selection | 64.05 | 64.0467 |

#### Before and After, old validation (4 origins)

Before is the control GBM (min_samples_leaf 100) inside the final group blend, After uses min_samples_leaf 400 (percent).

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 58.12 | 58.15 | +0.03 |
| Full MAE | 51.63 | 51.45 | -0.18 |
| Full Bias | -5.65 | -5.71 | -0.06 |
| Client 0 (labels not trusted) VN1 | 83.99 | 80.44 | -3.55 |
| Client 0 (labels not trusted) MAE | 63.70 | 62.58 | -1.13 |
| Client 0 (labels not trusted) Bias | 20.29 | 17.87 | -2.42 |
| Other 45 clients VN1 | 60.35 | 60.27 | -0.08 |
| Other 45 clients MAE | 50.79 | 50.69 | -0.10 |
| Other 45 clients Bias | -8.71 | -8.59 | +0.12 |
| Top 10 pooled VN1 | 56.56 | 56.49 | -0.06 |
| Top 10 pooled MAE | 50.70 | 50.58 | -0.12 |
| Top 10 pooled Bias | -4.57 | -4.60 | -0.03 |
| Target pooled (14, 22, 30, WH177) VN1 | 71.18 | 71.08 | -0.10 |
| Target pooled (14, 22, 30, WH177) MAE | 59.89 | 60.01 | +0.12 |
| Target pooled (14, 22, 30, WH177) Bias | -8.57 | -7.76 | +0.82 |
| Client 14 VN1 | 125.23 | 126.28 | +1.05 |
| Client 14 MAE | 93.33 | 93.48 | +0.14 |
| Client 14 Bias | 10.39 | 10.25 | -0.14 |
| Client 18 VN1 | 71.19 | 71.54 | +0.35 |
| Client 18 MAE | 52.77 | 52.86 | +0.09 |
| Client 18 Bias | -16.24 | -15.01 | +1.23 |
| Client 22 VN1 | 63.64 | 63.54 | -0.10 |
| Client 22 MAE | 39.08 | 38.81 | -0.27 |
| Client 22 Bias | -1.04 | 0.22 | +1.26 |
| Client 30 VN1 | 91.86 | 92.70 | +0.84 |
| Client 30 MAE | 70.81 | 71.34 | +0.53 |
| Client 30 Bias | -9.67 | -8.55 | +1.12 |
| WH177 VN1 | 66.56 | 67.06 | +0.50 |
| WH177 MAE | 48.85 | 48.92 | +0.07 |
| WH177 Bias | -16.83 | -15.36 | +1.47 |

#### Before and After, selection (29 origins)

Before is the control GBM (min_samples_leaf 100) inside the final group blend, After uses min_samples_leaf 400 (percent).

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 64.05 | 63.87 | -0.18 |
| Full MAE | 53.10 | 52.97 | -0.13 |
| Full Bias | -8.17 | -8.37 | -0.20 |
| Client 0 (labels not trusted) VN1 | 80.70 | 82.57 | +1.86 |
| Client 0 (labels not trusted) MAE | 62.17 | 62.97 | +0.79 |
| Client 0 (labels not trusted) Bias | 18.53 | 19.60 | +1.07 |
| Other 45 clients VN1 | 64.94 | 64.94 | +0.00 |
| Other 45 clients MAE | 52.40 | 52.26 | -0.14 |
| Other 45 clients Bias | -9.92 | -10.17 | -0.25 |
| Top 10 pooled VN1 | 63.89 | 63.62 | -0.27 |
| Top 10 pooled MAE | 52.35 | 52.24 | -0.11 |
| Top 10 pooled Bias | -7.77 | -7.97 | -0.20 |
| Target pooled (14, 22, 30, WH177) VN1 | 74.68 | 74.93 | +0.25 |
| Target pooled (14, 22, 30, WH177) MAE | 60.49 | 60.45 | -0.04 |
| Target pooled (14, 22, 30, WH177) Bias | -9.34 | -9.42 | -0.08 |
| Client 14 VN1 | 109.58 | 108.95 | -0.63 |
| Client 14 MAE | 85.70 | 85.47 | -0.23 |
| Client 14 Bias | 3.96 | 3.75 | -0.21 |
| Client 18 VN1 | 75.89 | 75.85 | -0.03 |
| Client 18 MAE | 54.51 | 54.41 | -0.10 |
| Client 18 Bias | -17.46 | -17.48 | -0.02 |
| Client 22 VN1 | 56.71 | 56.12 | -0.60 |
| Client 22 MAE | 36.76 | 36.60 | -0.15 |
| Client 22 Bias | -3.82 | -3.84 | -0.02 |
| Client 30 VN1 | 106.11 | 107.24 | +1.13 |
| Client 30 MAE | 75.87 | 76.13 | +0.26 |
| Client 30 Bias | -3.07 | -3.17 | -0.10 |
| WH177 VN1 | 72.40 | 72.31 | -0.09 |
| WH177 MAE | 51.05 | 50.94 | -0.12 |
| WH177 Bias | -18.04 | -17.99 | +0.05 |

#### Top 10 contributors by revenue share (weeks up to 130)

| Client | Share | Old val VN1 B | A | delta | bias B | bias A | Sel VN1 B | A | delta | bias B | bias A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0 | 32.0% | 83.99 | 80.44 | -3.55 | 20.29 | 17.87 | 80.70 | 82.57 | +1.86 | 18.53 | 19.60 |
| Client 18 | 13.3% | 71.19 | 71.54 | +0.35 | -16.24 | -15.01 | 75.89 | 75.85 | -0.03 | -17.46 | -17.48 |
| Client 41 | 8.5% | 35.54 | 35.64 | +0.09 | -1.76 | -2.18 | 41.76 | 41.77 | +0.01 | -5.62 | -5.61 |
| Client 14 | 6.8% | 125.23 | 126.28 | +1.05 | 10.39 | 10.25 | 109.58 | 108.95 | -0.63 | 3.96 | 3.75 |
| Client 38 | 5.7% | 42.57 | 42.78 | +0.21 | -15.92 | -16.18 | 43.95 | 43.70 | -0.25 | -16.34 | -16.28 |
| Client 22 | 5.6% | 63.64 | 63.54 | -0.10 | -1.04 | 0.22 | 56.71 | 56.12 | -0.60 | -3.82 | -3.84 |
| Client 30 | 5.3% | 91.86 | 92.70 | +0.84 | -9.67 | -8.55 | 106.11 | 107.24 | +1.13 | -3.07 | -3.17 |
| Client 42 | 3.7% | 55.75 | 55.91 | +0.16 | -6.75 | -6.25 | 64.03 | 62.24 | -1.79 | -7.75 | -9.51 |
| Client 5 | 3.2% | 67.65 | 69.51 | +1.86 | -8.63 | -10.45 | 80.09 | 80.31 | +0.22 | -12.58 | -13.48 |
| Client 16 | 2.3% | 98.56 | 94.88 | -3.67 | 12.60 | 11.88 | 102.03 | 101.24 | -0.79 | 8.44 | 7.38 |

#### By horizon bucket

Slice VN1 (MAE + |bias| of the slice, averaged over origins) is only comparable between slices.

| Split | Scope | Bucket | bias B | bias A | MAE B | MAE A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Full | h1-3 | -3.12 | -2.85 | 42.33 | 42.24 | 48.29 | 47.81 | -0.48 |
| old validation | Full | h4-6 | -4.28 | -4.44 | 48.41 | 48.31 | 53.32 | 53.53 | +0.21 |
| old validation | Full | h7-9 | -7.33 | -7.42 | 54.25 | 54.04 | 62.61 | 62.80 | +0.19 |
| old validation | Full | h10-13 | -6.03 | -6.18 | 57.83 | 57.56 | 64.19 | 64.25 | +0.06 |
| old validation | Other 45 clients | h1-3 | -6.13 | -5.81 | 41.03 | 40.99 | 48.68 | 48.23 | -0.45 |
| old validation | Other 45 clients | h4-6 | -5.20 | -5.31 | 47.09 | 46.96 | 52.92 | 53.06 | +0.14 |
| old validation | Other 45 clients | h7-9 | -11.20 | -11.08 | 53.36 | 53.28 | 65.59 | 65.69 | +0.10 |
| old validation | Other 45 clients | h10-13 | -9.26 | -9.11 | 57.70 | 57.55 | 67.30 | 67.17 | -0.13 |
| old validation | Target pooled (14, 22, 30, WH177) | h1-3 | -9.57 | -8.10 | 53.56 | 53.72 | 64.02 | 63.20 | -0.82 |
| old validation | Target pooled (14, 22, 30, WH177) | h4-6 | -0.61 | -0.38 | 57.03 | 56.99 | 64.42 | 64.19 | -0.23 |
| old validation | Target pooled (14, 22, 30, WH177) | h7-9 | -11.23 | -10.29 | 60.92 | 61.17 | 75.56 | 75.83 | +0.28 |
| old validation | Target pooled (14, 22, 30, WH177) | h10-13 | -6.07 | -5.30 | 66.06 | 66.08 | 79.00 | 79.60 | +0.59 |
| old validation | Client 14 | h1-3 | 15.35 | 16.40 | 85.45 | 86.33 | 111.23 | 115.12 | +3.89 |
| old validation | Client 14 | h4-6 | 13.91 | 11.80 | 95.79 | 95.70 | 131.51 | 132.47 | +0.96 |
| old validation | Client 14 | h7-9 | 2.62 | 2.86 | 91.09 | 91.13 | 121.92 | 122.21 | +0.29 |
| old validation | Client 14 | h10-13 | 15.06 | 15.01 | 101.53 | 101.34 | 139.24 | 138.75 | -0.49 |
| old validation | WH177 | h1-3 | -20.07 | -17.57 | 47.06 | 47.33 | 70.44 | 71.22 | +0.78 |
| old validation | WH177 | h4-6 | -4.81 | -4.15 | 40.84 | 40.67 | 46.88 | 47.69 | +0.80 |
| old validation | WH177 | h7-9 | -16.33 | -14.98 | 47.45 | 47.55 | 63.79 | 62.90 | -0.88 |
| old validation | WH177 | h10-13 | -13.30 | -12.22 | 53.66 | 53.64 | 67.42 | 67.71 | +0.29 |
| selection | Full | h1-3 | -3.80 | -4.01 | 42.78 | 42.60 | 52.00 | 51.83 | -0.16 |
| selection | Full | h4-6 | -7.85 | -8.09 | 50.84 | 50.72 | 62.16 | 61.99 | -0.17 |
| selection | Full | h7-9 | -8.41 | -8.51 | 55.63 | 55.48 | 67.49 | 67.43 | -0.06 |
| selection | Full | h10-13 | -8.84 | -9.03 | 58.94 | 58.79 | 70.36 | 70.41 | +0.04 |
| selection | Other 45 clients | h1-3 | -5.00 | -5.21 | 41.77 | 41.62 | 51.25 | 51.17 | -0.08 |
| selection | Other 45 clients | h4-6 | -8.93 | -9.18 | 49.92 | 49.81 | 61.51 | 61.50 | -0.01 |
| selection | Other 45 clients | h7-9 | -10.12 | -10.22 | 55.00 | 54.83 | 67.92 | 67.84 | -0.07 |
| selection | Other 45 clients | h10-13 | -11.07 | -11.36 | 58.65 | 58.44 | 72.14 | 72.14 | +0.00 |
| selection | Target pooled (14, 22, 30, WH177) | h1-3 | -7.33 | -6.86 | 50.01 | 50.10 | 62.49 | 62.57 | +0.08 |
| selection | Target pooled (14, 22, 30, WH177) | h4-6 | -8.09 | -8.20 | 58.51 | 58.40 | 73.49 | 73.48 | -0.02 |
| selection | Target pooled (14, 22, 30, WH177) | h7-9 | -7.04 | -7.20 | 63.57 | 63.29 | 80.61 | 80.45 | -0.16 |
| selection | Target pooled (14, 22, 30, WH177) | h10-13 | -7.21 | -7.56 | 66.96 | 66.80 | 81.91 | 81.96 | +0.05 |
| selection | Client 14 | h1-3 | 2.51 | 3.51 | 76.15 | 76.70 | 97.78 | 99.16 | +1.37 |
| selection | Client 14 | h4-6 | 4.07 | 3.81 | 83.49 | 83.38 | 108.49 | 108.42 | -0.07 |
| selection | Client 14 | h7-9 | 8.02 | 7.44 | 90.24 | 89.67 | 121.05 | 119.34 | -1.70 |
| selection | Client 14 | h10-13 | 13.42 | 12.63 | 98.30 | 97.67 | 134.71 | 133.26 | -1.45 |
| selection | WH177 | h1-3 | -10.92 | -10.21 | 41.49 | 41.22 | 60.33 | 59.78 | -0.54 |
| selection | WH177 | h4-6 | -14.29 | -14.50 | 48.12 | 47.82 | 68.15 | 67.51 | -0.64 |
| selection | WH177 | h7-9 | -13.85 | -13.85 | 51.97 | 51.53 | 72.98 | 71.47 | -1.51 |
| selection | WH177 | h10-13 | -16.78 | -17.01 | 55.26 | 55.21 | 75.57 | 75.39 | -0.18 |

#### Quarterly (selection)

Weekly errors are aggregated within origin and quarter with actual-revenue weights, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.

| Target quarter | Scope | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | Full | 6 | 6 | 63.48 | 63.16 | -18.40 | -19.40 | 102.90 | 102.64 | -0.25 |
| 2021Q4 | Target pooled (14, 22, 30, WH177) | 6 | 6 | 62.80 | 64.30 | -26.84 | -25.58 | 101.85 | 105.07 | +3.21 |
| 2021Q4 | Client 14 | 6 | 6 | 77.36 | 79.24 | 8.16 | 12.01 | 99.27 | 102.75 | +3.49 |
| 2022Q1 | Full | 13 | 12 | 51.65 | 51.27 | -7.75 | -7.67 | 64.74 | 64.18 | -0.56 |
| 2022Q1 | Target pooled (14, 22, 30, WH177) | 13 | 12 | 57.36 | 56.92 | -5.01 | -4.64 | 74.24 | 73.30 | -0.94 |
| 2022Q1 | Client 14 | 13 | 12 | 65.32 | 65.26 | -18.16 | -17.47 | 83.49 | 82.73 | -0.76 |
| 2022Q2 | Full | 13 | 12 | 47.54 | 47.37 | -3.21 | -3.31 | 52.04 | 52.11 | +0.07 |
| 2022Q2 | Target pooled (14, 22, 30, WH177) | 13 | 12 | 54.83 | 54.64 | -1.71 | -1.63 | 62.16 | 62.31 | +0.14 |
| 2022Q2 | Client 14 | 13 | 12 | 67.64 | 67.66 | -17.61 | -17.69 | 89.20 | 89.61 | +0.42 |
| 2022Q3 | Full | 13 | 12 | 52.25 | 52.13 | -4.73 | -4.96 | 59.32 | 58.95 | -0.37 |
| 2022Q3 | Target pooled (14, 22, 30, WH177) | 13 | 12 | 61.38 | 61.37 | -5.63 | -5.83 | 69.67 | 69.29 | -0.38 |
| 2022Q3 | Client 14 | 13 | 12 | 97.93 | 97.98 | 17.95 | 17.52 | 119.88 | 119.70 | -0.18 |
| 2022Q4 | Full | 8 | 7 | 56.48 | 56.44 | -7.31 | -7.85 | 63.79 | 64.28 | +0.49 |
| 2022Q4 | Target pooled (14, 22, 30, WH177) | 8 | 7 | 67.65 | 67.57 | -9.83 | -10.66 | 79.79 | 80.56 | +0.77 |
| 2022Q4 | Client 14 | 8 | 7 | 128.68 | 126.83 | 52.18 | 49.53 | 180.86 | 176.36 | -4.50 |
| 2023Q1 | Full | 1 (fewer than 3 origins) | 1 | 57.17 | 57.04 | -24.55 | -24.94 | 81.72 | 81.98 | +0.26 |
| 2023Q1 | Target pooled (14, 22, 30, WH177) | 1 (fewer than 3 origins) | 1 | 68.28 | 68.99 | -35.40 | -36.02 | 103.68 | 105.02 | +1.33 |
| 2023Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 101.67 | 101.63 | 14.27 | 12.42 | 115.94 | 114.05 | -1.90 |

#### Quarterly (old validation)

| Target quarter | Scope | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | Full | 1 (fewer than 3 origins) | 1 | 48.92 | 48.80 | 1.61 | 1.93 | 50.53 | 50.73 | +0.20 |
| 2022Q1 | Target pooled (14, 22, 30, WH177) | 1 (fewer than 3 origins) | 1 | 55.47 | 55.55 | 4.72 | 6.00 | 60.19 | 61.54 | +1.36 |
| 2022Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 64.83 | 64.78 | -24.23 | -25.51 | 89.07 | 90.29 | +1.23 |
| 2022Q2 | Full | 2 (fewer than 3 origins) | 2 | 52.03 | 52.15 | -1.83 | -1.81 | 56.50 | 56.42 | -0.08 |
| 2022Q2 | Target pooled (14, 22, 30, WH177) | 2 (fewer than 3 origins) | 2 | 59.21 | 59.55 | 2.86 | 3.33 | 71.42 | 71.66 | +0.24 |
| 2022Q2 | Client 14 | 2 (fewer than 3 origins) | 2 | 70.02 | 69.99 | -20.50 | -21.02 | 90.52 | 91.01 | +0.49 |
| 2022Q3 | Full | 2 (fewer than 3 origins) | 2 | 53.66 | 53.16 | -7.74 | -8.04 | 61.40 | 61.20 | -0.20 |
| 2022Q3 | Target pooled (14, 22, 30, WH177) | 2 (fewer than 3 origins) | 2 | 61.13 | 61.21 | -9.79 | -8.68 | 70.92 | 69.89 | -1.02 |
| 2022Q3 | Client 14 | 2 (fewer than 3 origins) | 2 | 87.67 | 88.35 | 3.90 | 4.55 | 117.06 | 118.26 | +1.21 |
| 2022Q4 | Full | 2 (fewer than 3 origins) | 2 | 55.76 | 55.65 | -7.97 | -8.64 | 63.73 | 64.30 | +0.57 |
| 2022Q4 | Target pooled (14, 22, 30, WH177) | 2 (fewer than 3 origins) | 2 | 68.32 | 68.40 | -9.18 | -8.81 | 82.93 | 83.42 | +0.50 |
| 2022Q4 | Client 14 | 2 (fewer than 3 origins) | 2 | 123.74 | 123.49 | 45.32 | 45.86 | 169.05 | 169.36 | +0.30 |
| 2023Q1 | Full | 1 (fewer than 3 origins) | 1 | 57.17 | 57.04 | -24.55 | -24.94 | 81.72 | 81.98 | +0.26 |
| 2023Q1 | Target pooled (14, 22, 30, WH177) | 1 (fewer than 3 origins) | 1 | 68.28 | 68.99 | -35.40 | -36.02 | 103.68 | 105.02 | +1.33 |
| 2023Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 101.67 | 101.63 | 14.27 | 12.42 | 115.94 | 114.05 | -1.90 |

#### Origin-level paired outcomes (VN1)

| Split | Scope | Origins improved | Origins scored | Mean delta VN1 |
| --- | ---: | ---: | ---: | ---: |
| old validation (4 origins) | Full | 2 | 4 | +0.03 |
| old validation (4 origins) | Target pooled (14, 22, 30, WH177) | 2 | 4 | -0.10 |
| selection (29 origins) | Full | 15 | 29 | -0.18 |
| selection (29 origins) | Target pooled (14, 22, 30, WH177) | 11 | 29 | +0.25 |

#### Mechanism check: in-sample versus out-of-sample VN1 of the GBM component, target scope

In-sample is the GBM on its own training cells (per training origin, then averaged over fit origins); out-of-sample is the same GBM at the origin (all valid cells). The pre-registered check compares the selection in-sample VN1 change with the selection out-of-sample VN1 change of the GBM component.

| Split | IS VN1 B | IS VN1 A | IS delta | OOS GBM VN1 B | OOS GBM VN1 A | OOS GBM delta | IS bias B | IS bias A | OOS blend VN1 B | OOS blend VN1 A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation (4 origins) | 47.37 | 47.80 | +0.43 | 71.35 | 70.99 | -0.36 | -0.85 | -0.80 | 71.18 | 71.08 |
| selection (29 origins) | 46.52 | 46.85 | +0.33 | 75.38 | 75.58 | +0.20 | -0.80 | -0.80 | 74.68 | 74.93 |

#### Pre-registered gate

| Check | Result |
| --- | ---: |
| G1 target-scope VN1 improves by at least 0.10 pp on selection | fail |
| G1 target-scope VN1 improves by at least 0.10 pp on old validation | fail |
| G2 full VN1 on selection not worse (tolerance 0.005 pp) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (selection) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (old validation) | pass |
| G4 target-scope improvement of at least 0.10 pp without the 2021 origins (66 to 76 removed) | fail |
| G4 target-scope improvement of at least 0.10 pp without the 2022 origins (78 to 118 removed) | fail |
| G5 not applicable (not a calendar factor) | pass |
| Mechanism (not gated): IS VN1 rises by +0.33, less than OOS GBM VN1 falls (+0.20) | fail |
| Kill: IS error rises (+0.33) without an OOS gain (+0.20) | triggered |

Deltas (After minus Before, pp): target scope VN1 +0.25 (selection), -0.10 (old validation); full VN1 -0.18 (selection), +0.03 (old validation); other 45 clients +0.00 / -0.08; target scope without 2021 origins +0.16; without 2022 origins +0.61.

All gated checks pass: no. Mechanism check passes: no.

### 8.3 Verdict

- Verdict: did not help.
- G1 fails on both splits: target scope +0.25 pp on selection (worse) and -0.095 pp on old validation (short of the 0.10 pp bar).
- G2 passes (full selection -0.18 pp), G3 passes on both splits, G4 fails in both leave-one-year runs (+0.16 pp without 2021 origins, +0.61 pp without 2022 origins).
- Mechanism check fails and the kill criterion is triggered: on selection the in-sample VN1 of the GBM rose by 0.33 pp while its out-of-sample VN1 on the target scope also rose by 0.20 pp.
  Larger leaves made the GBM fit its training cells worse without an out-of-sample gain on the target scope, which contradicts the variance reading of the generalization gap.
- Per-scope effects on selection are mixed: Client 14 -0.63, Client 22 -0.60, WH177 -0.09, Client 30 +1.13; the pooled target scope is net worse.
- The full-panel change of -0.18 pp comes mostly from non-target clients (for example Client 42 -1.79); Client 0 moved +1.86 on selection (labels not trusted, not gated).
- Seed-noise caveat: seed-to-seed noise of the blend is below 0.1 pp, so shifts of 0.1 to 0.25 pp on a pooled scope are near the noise floor.
- Old validation has only 4 origins, so its horizon and quarterly rows are low-sample.

### 8.4 E10 start condition

- Question: did a fixed change of `min_samples_leaf` move a target scope by at least 0.10 pp on selection in either direction?
- Answer: yes.
  The pooled target scope moved +0.25 pp (worse) on selection, and individual scopes moved -0.63 (Client 14), -0.60 (Client 22), +1.13 (Client 30) and -0.09 (WH177).
  The pooled movement is in the harmful direction and not consistent across clients, so it shows sensitivity to the leaf setting but no reliable gain.

### 8.5 Holdout

- Confirmation (22 origins) and old test (2023) were not scored, not loaded and not inspected.
- They stay untouched for the final stacking stage.
