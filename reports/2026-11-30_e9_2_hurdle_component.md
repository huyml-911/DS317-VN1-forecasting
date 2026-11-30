# E9.2 Global Hurdle Component (2026-11-30)

Status: complete on the train side; verdict did not help (see section 9). Pre-registered before the dataset was uploaded and before the Kaggle kernel was pushed.
Plan: `todos/2026-11-30_final_research_plan.md` (E9.2).
Direction report: `reports/2026-11-30_research_directions_underfit_overfit.md`.
Diagnostic that selected this experiment: `reports/2026-11-30_e9_0_horizon_zero_diagnostic.md`.

## 1. Hypothesis and single changed factor

- Hypothesis: separating occurrence from size lets the GBM component allocate mass better between zero and selling cells.
  The E9.0 diagnostic found that modelled actual-zero cells carry 11.4 percent (selection) and 11.7 percent (old validation) of the blend absolute error, with a signed contribution of about +6 pp, and that 97 percent of that error sits in cells where the blend forecast is at least 0.25 of the series scale.
- Single changed factor: the estimator of the GBM component.
  Control: one `HistGradientBoostingRegressor(loss="poisson")` fitted on `y` clipped to [0, 30].
  Treated: forecast = p x mu, where p comes from a `HistGradientBoostingClassifier` and mu from a `HistGradientBoostingRegressor(loss="poisson")` fitted on rows with `y > 0` only.
- Everything else is identical: features (54), training rows (control row rule: grid origins t at most o - 13, all 13 horizons, 1.2 million row cap and its per-origin sampling seed rule), per-row sample weights, hyperparameters, seed 0, Chronos-2, naive, TSB and the blend weights.
- E9.1 fresh rows are not enabled: this pair is against the published baseline; stacking happens at stage F.

## 2. Exactly which GBM components exist in the group blend

- Source: `scripts/07_forecast_v2.py` (`fit_predict`), `mo_hinh/trong_so_tron.json` and `reports/baseline_tron_nhom_hai_cach_chia.md`.
- There is exactly one GBM component, named `gbm`: a single global `HistGradientBoostingRegressor` per forecast origin, shared by all clients and all five demand groups.
- Its blend weights: general `gbm` 0.8 and Chronos-2 0.2; smooth gbm 0.8 + C2 0.2; erratic gbm 0.65 + C2 0.35; intermittent gbm 0.45 + TSB(0.2) 0.55; lumpy gbm 0.65 + naive 0.2 + C2 0.15; new gbm 0.4 + naive 0.2 + C2 0.4.
- The hurdle replaces the `gbm` component in every one of these places and nowhere else.
  Chronos-2, naive and TSB are untouched.
  The hurdle applies to all clients and all groups (no routing).
- Per-origin protocol: the GBM is refitted at each origin with seed 0, as in the published baseline protocol.

## 3. Estimator definition (fixed now)

- Training matrix at origin o: the output of `training_set(o, 0)`, unchanged.
  The target is `y = revenue / s` for a modelled series (exists, `s > 0`, not dormant), where `s` is the series scale (13-week mean revenue, else the 52-week mean).
  The row weight is `w = s`, and the model weight is `s^0.5` divided by its mean over all training rows.
- Control fit (reproduced in the same kernel): `fit(X, clip(y, 0, 30), sample_weight = s^0.5 / mean)`; prediction is `clip(predict, 0)` times `s`.
  The control clips y to [0, 30] before fitting.
- Classifier label: `1[y > 0]`, which equals `1[clip(y, 0, 30) > 0]`, computed on all training rows; negative revenues count as 0, consistent with the control clip at 0.
  Classifier sample weight: the same per-row weight values as the control (`s^0.5 / mean` over all rows).
  Loss `log_loss`; `max_iter` 250, `learning_rate` 0.07, `max_leaf_nodes` 63, `min_samples_leaf` 100, `l2_regularization` 1.0, categorical features `group` and `client`, `random_state` 0.
- Size regressor: rows with `y > 0` only; target `clip(y, 0, 30)` (same clip as the control); the same per-row weight values as the control for those rows, not renormalised on the subset (a deliberate choice: identical weight per row, so only the estimator changes); loss `poisson` and the same hyperparameters as the control.
- Both models keep the sklearn defaults used by the control, in particular `early_stopping="auto"`, which is on for more than 10,000 rows (10 percent internal validation split, seeded by `random_state` 0, `n_iter_no_change` 10).
  The number of iterations actually used is logged per origin.
- Forecast: `clip(p x mu, 0) x s`, where p is `predict_proba(X)[:, 1]` and mu is `clip(predict(X), 0)`; series that the control leaves at zero stay at zero.
- No threshold, no rounding and no calibration scalar is applied; p x mu is used as a mean forecast.

## 4. Control, data and protocol

- Control: published baseline (final group blend with the control GBM), recomputed in the same kernel, same arrays, seed 0, scikit-learn 1.8.0, per-origin protocol of `reports/baseline_tron_nhom_hai_cach_chia.md`.
- The kernel stops unless the control reproduces full VN1 58.12 (old validation) and 64.05 (selection) within 0.006; the treated fits start only after this check.
- Splits scored: old validation (79, 92, 105, 118) and selection (29 origins, 66 to 118); target weeks at most 130.
- Only weeks at most 130 are uploaded (the E7.1 bounded bundle plus `scripts/e9_1_fresh_rows.py`, `scripts/e9_4_recency_weight.py` as helper modules and `scripts/e9_2_hurdle.py`).
  Confirmation (22 origins) and old-test (2023) labels, forecasts and errors are not loaded and are not scored here.
  Under AGENTS.md the experiment is not called complete until the holdout is scored once at stage F, and only if this pair passes its train-side gate.

## 5. Tests run in the kernel before any fit

- Leakage test (origins 66, 100 and 118): every training row of the control grid (features, labels, scale, row index) is unchanged when every revenue, sales and price value at weeks at or after the origin is replaced by random numbers, and labels of grid origins inside (o - 13, o) do change, so the test is sensitive.
  The hurdle trains on exactly these rows; its labels are a function of the row label only.
- Label test (origins 66 and 118): `training_set` is deterministic (two calls give identical X, y, w), has no NaN labels, and the hurdle label equals the support of the clipped control label.
  The positive share and the number of labels clipped at 30 are logged.
- Scale check: the scale used by the error-share partition equals the model scale for every modelled series at every origin.

## 6. Scopes and reporting

- Scopes: full VN1 (includes Client 0 so that the control reproduces), Client 0 (labels not trusted at these origins; shown, never gated), other 45 clients, top 10 clients pooled and individually, Clients 14, 18, 22, 30, Client 18 excluding WH177 and WH177 alone.
- Diagnostic scopes named in the plan: Clients 14, 30 and Client 18 excluding WH177 (highest zero-actual shares); they are reported, not gated.
- Metrics per scope and split: VN1, MAE and signed bias (percent), per origin then averaged; one Before/After table per split with metrics as rows.
- Horizon buckets h1-3, h4-6, h7-9, h10-13.
- Error shares by cell type with the E9.0 partition (not-launched, dormant or zero-scale, modelled actual-zero, modelled lump, modelled other), per split and scope and per horizon bucket.
  Occurrence calibration: mean predicted P(y > 0) against the realised positive share on modelled valid cells.
- Quarterly table by target calendar quarter (weekly errors aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE + |quarterly bias|, averaged over origins) with origin counts, a flag below 3 origins and partial-horizon counts.
- Origin-level paired counts (origins improved, mean delta) for the full scope.
- Scoring script: `scripts/e9_2_hurdle.py report` (local, light), run only after the kernel is COMPLETE.
  Its partition code was smoke-tested on the existing E7.1 selection forecasts with a placeholder treated column; the Before shares matched E9.0 (11.4 percent selection, 11.7 percent old validation, 12.9 percent for the other 45 clients on old validation).

## 7. Pre-registered gate (fixed now)

- G1: full VN1 improves by at least 0.10 pp on selection and on old validation (After minus Before at most -0.10 on both).
- G2: full VN1 on selection does not worsen (After minus Before at most +0.005).
- G3: other 45 clients not worse by more than 0.10 pp on either split.
- G4: leave-one-year-of-origins on selection: improvement of at least 0.10 pp both without the 2021 origins (66 to 76 removed) and without the 2022 origins (78 to 118 removed), from the saved per-origin forecasts.
- G5: not applicable (an estimator change is not a calendar or seasonal factor).
- G6: full MAE on selection does not worsen (After minus Before at most +0.005), so that a pure level lift does not pass; old-validation MAE is reported but not gated.
- Mechanism check (pre-registered, used as a kill criterion): the share of the blend absolute error carried by modelled actual-zero cells (E9.0 definition and the same partition code as `scripts/eda_e9_0_horizon_zero_diagnostic.py`, Full scope, selection, mean over origins of the part divided by the mean total) falls, After below Before.
  The contribution in pp, the old-validation share and the by-bucket shares are reported as context.
- Kill criteria: gate failure (any of G1, G2, G3, G4, G6), or the zero-actual error share does not fall on selection.
- Any failure gives "did not help"; no threshold, constant or test is changed after seeing results.
- Expected gain: the older block-protocol run gave selection -0.72 with MAE +0.25 and old validation +1.40, which is a level lift; under G6 the prior probability of passing is low to medium.

## 8. Execution

- Kernel `quyenuit24/vn1-e9-2-hurdle-component-cpu` (Kaggle CPU, private), dataset `quyenuit24/vn1-e9-2-source-20261130`.
- Files: `scripts/e9_2_hurdle.py` (train mode on Kaggle, report mode local), `kaggle_e9_2/make_bundle.py`, `kaggle_e9_2/kernel/runner.py`.
- Results are not pulled or scored before the kernel is COMPLETE.
- Kernel pushed after the pre-registration commit (a7893bc); status at push: RUNNING.

## 9. Results (appended after the kernel finished; definitions, tests and gate above are unchanged)

Kernel `quyenuit24/vn1-e9-2-hurdle-component-cpu` finished with status COMPLETE.
Raw outputs: `kaggle_e9_2/pulled/` (forecasts `e9_2/du_bao/o*.npz`, `meta.npz`, test and fit logs; the large `cache/` directory was not pulled and is not needed by the report step).
Scored by `scripts/e9_2_hurdle.py report` (tables saved as `kaggle_e9_2/e9_2_tables.md`, numbers as `kaggle_e9_2/e9_2_results.json`).

### 9.1 In-kernel checks (read from the Kaggle log before scoring)

- Leakage test passed at origins 66, 100 and 118: 525,447, 1,531,439 and 2,130,297 training rows unchanged when all later data was randomised; 126,490, 229,092 and 247,629 later-origin labels did change, so the test was sensitive.
- Label test passed at origins 66 and 118: deterministic rows, no NaN labels, minimum label 0.0, positive share 0.563 and 0.568, labels clipped at 30: 2,373 and 6,119.
- Control reproduced: old validation 58.1201 (target 58.12), selection 64.0467 (target 64.05), within the 0.006 tolerance, so the treated fits ran.
- The scale-check item of section 5 printed no separate line in the kernel log; the report-step partition reproduces the E9.0 Before shares (11.4 percent selection, 11.7 percent old validation), which is the consistent evidence for it.
- Warnings: only a pandas FutureWarning (downcasting in `06_forecast.py`) and nbconvert SyntaxWarnings; none from the classifier or regressor.
- Iterations: all 29 classifier fits and all 29 regressor fits used the full 250 iterations (early stopping never triggered).
- Occurrence calibration: mean predicted P(y > 0) 0.553 against realised 0.541 (selection) and 0.553 against 0.543 (old validation), slightly over-predicted occurrence.

### 9.2 Before and After (percent)

Before: control GBM in the final group blend, recomputed in the same kernel.
After: hurdle GBM (classifier x Poisson regressor on y > 0) in the same blend.
Client 0 labels are not trusted at these origins; shown, never gated.

#### Control reproduction

| Split | Published | Recomputed control (same kernel) |
| --- | ---: | ---: |
| Full VN1, old validation | 58.12 | 58.1201 |
| Full VN1, selection | 64.05 | 64.0467 |

#### Before and After, old validation (4 origins)

Before is the control GBM (single Poisson regressor) inside the final group blend, After uses the hurdle GBM (classifier for y > 0 times Poisson regressor on y > 0). Percent.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 58.12 | 58.23 | +0.11 |
| Full MAE | 51.63 | 51.79 | +0.16 |
| Full Bias | -5.65 | -4.24 | +1.41 |
| Client 0 (labels not trusted) VN1 | 83.99 | 79.67 | -4.32 |
| Client 0 (labels not trusted) MAE | 63.70 | 61.63 | -2.07 |
| Client 0 (labels not trusted) Bias | 20.29 | 18.04 | -2.25 |
| Other 45 clients VN1 | 60.35 | 60.28 | -0.07 |
| Other 45 clients MAE | 50.79 | 51.14 | +0.35 |
| Other 45 clients Bias | -8.71 | -6.93 | +1.78 |
| Top 10 pooled VN1 | 56.56 | 56.46 | -0.10 |
| Top 10 pooled MAE | 50.70 | 50.78 | +0.08 |
| Top 10 pooled Bias | -4.57 | -3.06 | +1.51 |
| Client 14 VN1 | 125.23 | 127.41 | +2.18 |
| Client 14 MAE | 93.33 | 93.94 | +0.61 |
| Client 14 Bias | 10.39 | 10.43 | +0.04 |
| Client 18 VN1 | 71.19 | 70.16 | -1.03 |
| Client 18 MAE | 52.77 | 53.66 | +0.89 |
| Client 18 Bias | -16.24 | -12.68 | +3.56 |
| Client 18 excluding WH177 VN1 | 94.42 | 93.67 | -0.75 |
| Client 18 excluding WH177 MAE | 72.56 | 73.10 | +0.54 |
| Client 18 excluding WH177 Bias | -13.00 | -12.77 | +0.23 |
| WH177 VN1 | 66.56 | 65.43 | -1.13 |
| WH177 MAE | 48.85 | 49.80 | +0.95 |
| WH177 Bias | -16.83 | -12.60 | +4.24 |
| Client 22 VN1 | 63.64 | 64.50 | +0.86 |
| Client 22 MAE | 39.08 | 39.22 | +0.15 |
| Client 22 Bias | -1.04 | 0.64 | +1.68 |
| Client 30 VN1 | 91.86 | 91.86 | -0.00 |
| Client 30 MAE | 70.81 | 71.76 | +0.95 |
| Client 30 Bias | -9.67 | -4.39 | +5.29 |

#### Before and After, selection (29 origins)

Before is the control GBM (single Poisson regressor) inside the final group blend, After uses the hurdle GBM (classifier for y > 0 times Poisson regressor on y > 0). Percent.

| Metric | Before | After | After minus Before |
| --- | ---: | ---: | ---: |
| Full VN1 | 64.05 | 63.89 | -0.16 |
| Full MAE | 53.10 | 53.18 | +0.07 |
| Full Bias | -8.17 | -7.37 | +0.80 |
| Client 0 (labels not trusted) VN1 | 80.70 | 82.95 | +2.24 |
| Client 0 (labels not trusted) MAE | 62.17 | 62.79 | +0.62 |
| Client 0 (labels not trusted) Bias | 18.53 | 20.16 | +1.63 |
| Other 45 clients VN1 | 64.94 | 64.82 | -0.12 |
| Other 45 clients MAE | 52.40 | 52.49 | +0.08 |
| Other 45 clients Bias | -9.92 | -9.11 | +0.81 |
| Top 10 pooled VN1 | 63.89 | 63.60 | -0.29 |
| Top 10 pooled MAE | 52.35 | 52.47 | +0.12 |
| Top 10 pooled Bias | -7.77 | -6.80 | +0.97 |
| Client 14 VN1 | 109.58 | 109.85 | +0.27 |
| Client 14 MAE | 85.70 | 85.75 | +0.05 |
| Client 14 Bias | 3.96 | 3.88 | -0.08 |
| Client 18 VN1 | 75.89 | 75.93 | +0.05 |
| Client 18 MAE | 54.51 | 54.98 | +0.47 |
| Client 18 Bias | -17.46 | -15.37 | +2.09 |
| Client 18 excluding WH177 VN1 | 94.68 | 94.03 | -0.64 |
| Client 18 excluding WH177 MAE | 71.90 | 72.20 | +0.30 |
| Client 18 excluding WH177 Bias | -13.88 | -13.53 | +0.35 |
| WH177 VN1 | 72.40 | 72.44 | +0.05 |
| WH177 MAE | 51.05 | 51.56 | +0.51 |
| WH177 Bias | -18.04 | -15.60 | +2.44 |
| Client 22 VN1 | 56.71 | 55.49 | -1.23 |
| Client 22 MAE | 36.76 | 36.38 | -0.38 |
| Client 22 Bias | -3.82 | -4.90 | -1.08 |
| Client 30 VN1 | 106.11 | 110.79 | +4.69 |
| Client 30 MAE | 75.87 | 78.06 | +2.19 |
| Client 30 Bias | -3.07 | 1.80 | +4.87 |

#### Top 10 contributors by revenue share (weeks up to 130)

| Client | Share | Old val VN1 B | A | delta | bias B | bias A | Sel VN1 B | A | delta | bias B | bias A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0 | 32.0% | 83.99 | 79.67 | -4.32 | 20.29 | 18.04 | 80.70 | 82.95 | +2.24 | 18.53 | 20.16 |
| Client 18 | 13.3% | 71.19 | 70.16 | -1.03 | -16.24 | -12.68 | 75.89 | 75.93 | +0.05 | -17.46 | -15.37 |
| Client 41 | 8.5% | 35.54 | 37.19 | +1.64 | -1.76 | -0.55 | 41.76 | 42.30 | +0.54 | -5.62 | -5.11 |
| Client 14 | 6.8% | 125.23 | 127.41 | +2.18 | 10.39 | 10.43 | 109.58 | 109.85 | +0.27 | 3.96 | 3.88 |
| Client 38 | 5.7% | 42.57 | 40.03 | -2.54 | -15.92 | -14.46 | 43.95 | 42.51 | -1.43 | -16.34 | -15.51 |
| Client 22 | 5.6% | 63.64 | 64.50 | +0.86 | -1.04 | 0.64 | 56.71 | 55.49 | -1.23 | -3.82 | -4.90 |
| Client 30 | 5.3% | 91.86 | 91.86 | -0.00 | -9.67 | -4.39 | 106.11 | 110.79 | +4.69 | -3.07 | 1.80 |
| Client 42 | 3.7% | 55.75 | 56.33 | +0.58 | -6.75 | -5.35 | 64.03 | 62.33 | -1.69 | -7.75 | -9.09 |
| Client 5 | 3.2% | 67.65 | 66.82 | -0.83 | -8.63 | -7.29 | 80.09 | 80.22 | +0.13 | -12.58 | -8.28 |
| Client 16 | 2.3% | 98.56 | 98.72 | +0.16 | 12.60 | 14.56 | 102.03 | 101.70 | -0.33 | 8.44 | 8.20 |

#### By horizon bucket

Slice VN1 (MAE + |bias| of the slice, averaged over origins) is only comparable between slices.

| Split | Scope | Bucket | bias B | bias A | MAE B | MAE A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Full | h1-3 | -3.12 | -2.30 | 42.33 | 42.37 | 48.29 | 48.42 | +0.13 |
| old validation | Full | h4-6 | -4.28 | -3.19 | 48.41 | 48.54 | 53.32 | 53.66 | +0.34 |
| old validation | Full | h7-9 | -7.33 | -5.55 | 54.25 | 54.34 | 62.61 | 62.45 | -0.16 |
| old validation | Full | h10-13 | -6.03 | -4.36 | 57.83 | 58.17 | 64.19 | 64.02 | -0.16 |
| old validation | Other 45 clients | h1-3 | -6.13 | -5.04 | 41.03 | 41.32 | 48.68 | 49.47 | +0.79 |
| old validation | Other 45 clients | h4-6 | -5.20 | -3.73 | 47.09 | 47.44 | 52.92 | 53.10 | +0.18 |
| old validation | Other 45 clients | h7-9 | -11.20 | -9.00 | 53.36 | 53.59 | 65.59 | 65.16 | -0.43 |
| old validation | Other 45 clients | h10-13 | -9.26 | -7.29 | 57.70 | 58.24 | 67.30 | 66.99 | -0.31 |
| old validation | Client 14 | h1-3 | 15.35 | 16.50 | 85.45 | 86.07 | 111.23 | 113.88 | +2.65 |
| old validation | Client 14 | h4-6 | 13.91 | 12.71 | 95.79 | 95.91 | 131.51 | 132.89 | +1.38 |
| old validation | Client 14 | h7-9 | 2.62 | 3.84 | 91.09 | 92.40 | 121.92 | 125.96 | +4.04 |
| old validation | Client 14 | h10-13 | 15.06 | 14.21 | 101.53 | 101.91 | 139.24 | 140.00 | +0.75 |
| old validation | Client 18 excluding WH177 | h1-3 | -16.01 | -14.96 | 62.05 | 62.14 | 85.42 | 85.43 | +0.01 |
| old validation | Client 18 excluding WH177 | h4-6 | -7.32 | -8.35 | 69.50 | 69.37 | 83.06 | 82.14 | -0.92 |
| old validation | Client 18 excluding WH177 | h7-9 | -22.19 | -22.03 | 71.48 | 72.64 | 99.38 | 99.28 | -0.09 |
| old validation | Client 18 excluding WH177 | h10-13 | -0.88 | -0.25 | 85.22 | 85.92 | 104.16 | 104.87 | +0.71 |
| old validation | Client 30 | h1-3 | -11.02 | -8.55 | 59.26 | 57.81 | 76.08 | 71.73 | -4.35 |
| old validation | Client 30 | h4-6 | -9.16 | -4.29 | 67.73 | 69.17 | 80.88 | 81.57 | +0.70 |
| old validation | Client 30 | h7-9 | 0.85 | 8.42 | 74.88 | 78.41 | 106.32 | 113.71 | +7.39 |
| old validation | Client 30 | h10-13 | 2.35 | 9.92 | 83.19 | 86.24 | 119.60 | 127.26 | +7.65 |
| selection | Full | h1-3 | -3.80 | -3.63 | 42.78 | 42.61 | 52.00 | 51.26 | -0.74 |
| selection | Full | h4-6 | -7.85 | -7.18 | 50.84 | 50.98 | 62.16 | 62.27 | +0.11 |
| selection | Full | h7-9 | -8.41 | -7.48 | 55.63 | 55.64 | 67.49 | 67.39 | -0.10 |
| selection | Full | h10-13 | -8.84 | -7.58 | 58.94 | 59.17 | 70.36 | 70.40 | +0.04 |
| selection | Other 45 clients | h1-3 | -5.00 | -4.80 | 41.77 | 41.67 | 51.25 | 50.71 | -0.54 |
| selection | Other 45 clients | h4-6 | -8.93 | -8.21 | 49.92 | 50.13 | 61.51 | 61.62 | +0.12 |
| selection | Other 45 clients | h7-9 | -10.12 | -9.15 | 55.00 | 55.01 | 67.92 | 67.56 | -0.35 |
| selection | Other 45 clients | h10-13 | -11.07 | -9.88 | 58.65 | 58.81 | 72.14 | 72.05 | -0.09 |
| selection | Client 14 | h1-3 | 2.51 | 3.84 | 76.15 | 76.91 | 97.78 | 99.49 | +1.70 |
| selection | Client 14 | h4-6 | 4.07 | 3.70 | 83.49 | 83.54 | 108.49 | 108.76 | +0.27 |
| selection | Client 14 | h7-9 | 8.02 | 7.42 | 90.24 | 90.01 | 121.05 | 120.17 | -0.87 |
| selection | Client 14 | h10-13 | 13.42 | 12.86 | 98.30 | 98.08 | 134.71 | 133.62 | -1.09 |
| selection | Client 18 excluding WH177 | h1-3 | -9.99 | -9.21 | 62.01 | 62.75 | 82.64 | 84.34 | +1.69 |
| selection | Client 18 excluding WH177 | h4-6 | -11.44 | -11.62 | 69.40 | 69.19 | 90.88 | 89.76 | -1.11 |
| selection | Client 18 excluding WH177 | h7-9 | -10.86 | -10.68 | 74.17 | 74.21 | 98.15 | 97.66 | -0.49 |
| selection | Client 18 excluding WH177 | h10-13 | -11.06 | -10.57 | 79.42 | 79.87 | 102.99 | 102.73 | -0.26 |
| selection | Client 30 | h1-3 | -6.24 | -1.50 | 57.31 | 58.40 | 79.90 | 82.55 | +2.65 |
| selection | Client 30 | h4-6 | -1.85 | 3.17 | 73.47 | 76.13 | 104.20 | 109.80 | +5.60 |
| selection | Client 30 | h7-9 | 5.64 | 10.32 | 82.16 | 85.02 | 118.65 | 124.10 | +5.45 |
| selection | Client 30 | h10-13 | 14.18 | 19.90 | 93.88 | 97.32 | 138.30 | 145.82 | +7.52 |

#### Error shares by cell type (E9.0 definition)

Share of blend absolute error (mean over origins of the part in percent of actual revenue, over the mean total), then the modelled actual-zero contribution in pp of actual revenue (MAE part and signed bias part). Not-launched cells are not touched by the GBM; they are a stability check.

| Split | Scope | Actual-zero B | A | Lump B | A | Not-launched B | A | Zero MAE pp B | A | Zero bias pp B | A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Full | 11.7% | 11.8% | 29.1% | 28.8% | 10.0% | 9.9% | 6.06 | 6.14 | +6.06 | +6.14 |
| old validation | Other 45 clients | 12.9% | 13.0% | 31.3% | 30.9% | 6.7% | 6.7% | 6.54 | 6.63 | +6.54 | +6.63 |
| old validation | Client 14 | 34.9% | 34.9% | 29.3% | 29.2% | 2.4% | 2.3% | 32.61 | 32.82 | +32.61 | +32.82 |
| old validation | Client 30 | 21.1% | 21.2% | 23.2% | 21.9% | 17.2% | 17.0% | 14.98 | 15.25 | +14.98 | +15.25 |
| old validation | Client 18 excluding WH177 | 17.7% | 17.8% | 27.8% | 27.7% | 10.3% | 10.2% | 12.81 | 13.00 | +12.81 | +13.00 |
| selection | Full | 11.4% | 11.5% | 31.0% | 30.9% | 9.6% | 9.6% | 6.04 | 6.14 | +6.04 | +6.14 |
| selection | Other 45 clients | 12.2% | 12.4% | 32.5% | 32.3% | 6.3% | 6.3% | 6.38 | 6.49 | +6.38 | +6.49 |
| selection | Client 14 | 31.1% | 30.9% | 31.8% | 31.8% | 1.8% | 1.8% | 26.61 | 26.51 | +26.61 | +26.51 |
| selection | Client 30 | 21.1% | 21.2% | 25.5% | 24.5% | 12.2% | 11.9% | 15.99 | 16.56 | +15.99 | +16.56 |
| selection | Client 18 excluding WH177 | 17.2% | 17.3% | 27.4% | 27.3% | 12.0% | 12.0% | 12.37 | 12.48 | +12.37 | +12.48 |

#### Error shares by horizon bucket (Full, Before / After)

| Bucket | Split | Actual-zero | Lump | Not-launched |
| --- | ---: | ---: | ---: | ---: |
| h1-3 | old validation | 11.6% / 11.8% | 26.2% / 26.0% | 3.2% / 3.2% |
| h1-3 | selection | 10.8% / 11.1% | 28.6% / 28.6% | 3.1% / 3.0% |
| h4-6 | old validation | 12.4% / 12.5% | 26.4% / 26.2% | 5.8% / 5.8% |
| h4-6 | selection | 11.4% / 11.5% | 30.7% / 30.5% | 7.3% / 7.2% |
| h7-9 | old validation | 10.9% / 11.1% | 32.5% / 32.2% | 10.9% / 10.9% |
| h7-9 | selection | 11.7% / 12.0% | 30.8% / 30.7% | 10.1% / 10.1% |
| h10-13 | old validation | 12.3% / 12.3% | 28.4% / 28.1% | 14.4% / 14.2% |
| h10-13 | selection | 12.1% / 12.3% | 29.5% / 29.3% | 13.5% / 13.5% |

#### Occurrence calibration (modelled valid cells)

| Split | Cells | Mean predicted P(y > 0) | Realised share y > 0 |
| --- | ---: | ---: | ---: |
| old validation (4 origins) | 378651 | 0.5530 | 0.5434 |
| selection (29 origins) | 2620033 | 0.5533 | 0.5410 |

#### Quarterly (selection)

Weekly errors are aggregated within origin and quarter with actual-revenue weights, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.

| Target quarter | Scope | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | Full | 6 | 6 | 63.48 | 63.06 | -18.40 | -19.01 | 102.90 | 101.75 | -1.14 |
| 2021Q4 | Client 14 | 6 | 6 | 77.36 | 79.84 | 8.16 | 11.72 | 99.27 | 106.53 | +7.26 |
| 2021Q4 | Client 18 excluding WH177 | 6 | 6 | 77.23 | 80.08 | -18.44 | -14.22 | 125.25 | 132.54 | +7.29 |
| 2021Q4 | Client 30 | 6 | 6 | 78.60 | 79.64 | -27.23 | -25.37 | 140.08 | 141.38 | +1.30 |
| 2022Q1 | Full | 13 | 12 | 51.65 | 51.97 | -7.75 | -6.36 | 64.74 | 65.18 | +0.44 |
| 2022Q1 | Client 14 | 13 | 12 | 65.32 | 65.18 | -18.16 | -17.69 | 83.49 | 82.87 | -0.62 |
| 2022Q1 | Client 18 excluding WH177 | 13 | 12 | 75.83 | 75.98 | 1.05 | -0.14 | 92.59 | 91.63 | -0.96 |
| 2022Q1 | Client 30 | 13 | 12 | 79.01 | 82.81 | 23.52 | 30.49 | 121.09 | 129.66 | +8.57 |
| 2022Q2 | Full | 13 | 12 | 47.54 | 47.52 | -3.21 | -2.66 | 52.04 | 51.85 | -0.19 |
| 2022Q2 | Client 14 | 13 | 12 | 67.64 | 67.52 | -17.61 | -17.77 | 89.20 | 88.90 | -0.30 |
| 2022Q2 | Client 18 excluding WH177 | 13 | 12 | 68.16 | 68.24 | 7.20 | 6.86 | 80.70 | 79.46 | -1.25 |
| 2022Q2 | Client 30 | 13 | 12 | 66.58 | 69.49 | 11.65 | 19.47 | 84.48 | 92.38 | +7.89 |
| 2022Q3 | Full | 13 | 12 | 52.25 | 52.00 | -4.73 | -4.45 | 59.32 | 58.34 | -0.97 |
| 2022Q3 | Client 14 | 13 | 12 | 97.93 | 98.11 | 17.95 | 17.50 | 119.88 | 119.65 | -0.23 |
| 2022Q3 | Client 18 excluding WH177 | 13 | 12 | 68.60 | 69.01 | -15.84 | -14.26 | 88.89 | 87.84 | -1.05 |
| 2022Q3 | Client 30 | 13 | 12 | 81.09 | 83.31 | 4.19 | 8.08 | 101.03 | 106.84 | +5.81 |
| 2022Q4 | Full | 8 | 7 | 56.48 | 56.42 | -7.31 | -6.43 | 63.79 | 62.84 | -0.95 |
| 2022Q4 | Client 14 | 8 | 7 | 128.68 | 127.86 | 52.18 | 50.49 | 180.86 | 178.35 | -2.51 |
| 2022Q4 | Client 18 excluding WH177 | 8 | 7 | 76.61 | 76.69 | -35.45 | -34.85 | 112.06 | 111.54 | -0.53 |
| 2022Q4 | Client 30 | 8 | 7 | 75.64 | 75.57 | -30.66 | -28.93 | 106.30 | 104.51 | -1.79 |
| 2023Q1 | Full | 1 (fewer than 3 origins) | 1 | 57.17 | 56.44 | -24.55 | -24.80 | 81.72 | 81.23 | -0.49 |
| 2023Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 101.67 | 101.20 | 14.27 | 9.00 | 115.94 | 110.19 | -5.75 |
| 2023Q1 | Client 18 excluding WH177 | 1 (fewer than 3 origins) | 1 | 76.81 | 76.01 | -37.90 | -32.08 | 114.71 | 108.09 | -6.62 |
| 2023Q1 | Client 30 | 1 (fewer than 3 origins) | 1 | 80.01 | 78.91 | -18.93 | -14.88 | 98.93 | 93.79 | -5.14 |

#### Quarterly (old validation)

| Target quarter | Scope | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | Full | 1 (fewer than 3 origins) | 1 | 48.92 | 50.37 | 1.61 | 4.44 | 50.53 | 54.80 | +4.28 |
| 2022Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 64.83 | 64.80 | -24.23 | -27.66 | 89.07 | 92.46 | +3.39 |
| 2022Q1 | Client 18 excluding WH177 | 1 (fewer than 3 origins) | 1 | 75.58 | 76.48 | 15.95 | 14.07 | 91.53 | 90.55 | -0.98 |
| 2022Q1 | Client 30 | 1 (fewer than 3 origins) | 1 | 67.67 | 71.88 | 20.43 | 29.03 | 88.09 | 100.91 | +12.81 |
| 2022Q2 | Full | 2 (fewer than 3 origins) | 2 | 52.03 | 52.74 | -1.83 | -0.36 | 56.50 | 57.35 | +0.85 |
| 2022Q2 | Client 14 | 2 (fewer than 3 origins) | 2 | 70.02 | 69.66 | -20.50 | -22.19 | 90.52 | 91.86 | +1.33 |
| 2022Q2 | Client 18 excluding WH177 | 2 (fewer than 3 origins) | 2 | 79.41 | 79.51 | 18.10 | 16.16 | 105.63 | 101.78 | -3.85 |
| 2022Q2 | Client 30 | 2 (fewer than 3 origins) | 2 | 80.41 | 82.81 | 25.21 | 33.86 | 117.94 | 121.56 | +3.62 |
| 2022Q3 | Full | 2 (fewer than 3 origins) | 2 | 53.66 | 53.47 | -7.74 | -6.74 | 61.40 | 60.21 | -1.19 |
| 2022Q3 | Client 14 | 2 (fewer than 3 origins) | 2 | 87.67 | 88.48 | 3.90 | 4.64 | 117.06 | 118.27 | +1.22 |
| 2022Q3 | Client 18 excluding WH177 | 2 (fewer than 3 origins) | 2 | 73.23 | 73.07 | -17.33 | -15.79 | 90.56 | 88.85 | -1.71 |
| 2022Q3 | Client 30 | 2 (fewer than 3 origins) | 2 | 80.19 | 81.60 | -0.98 | 3.24 | 94.49 | 102.42 | +7.93 |
| 2022Q4 | Full | 2 (fewer than 3 origins) | 2 | 55.76 | 55.07 | -7.97 | -7.41 | 63.73 | 62.48 | -1.25 |
| 2022Q4 | Client 14 | 2 (fewer than 3 origins) | 2 | 123.74 | 123.94 | 45.32 | 45.61 | 169.05 | 169.55 | +0.50 |
| 2022Q4 | Client 18 excluding WH177 | 2 (fewer than 3 origins) | 2 | 84.69 | 84.72 | -27.63 | -27.37 | 112.31 | 112.09 | -0.22 |
| 2022Q4 | Client 30 | 2 (fewer than 3 origins) | 2 | 74.57 | 73.85 | -33.08 | -30.65 | 107.65 | 104.49 | -3.16 |
| 2023Q1 | Full | 1 (fewer than 3 origins) | 1 | 57.17 | 56.44 | -24.55 | -24.80 | 81.72 | 81.23 | -0.49 |
| 2023Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 101.67 | 101.20 | 14.27 | 9.00 | 115.94 | 110.19 | -5.75 |
| 2023Q1 | Client 18 excluding WH177 | 1 (fewer than 3 origins) | 1 | 76.81 | 76.01 | -37.90 | -32.08 | 114.71 | 108.09 | -6.62 |
| 2023Q1 | Client 30 | 1 (fewer than 3 origins) | 1 | 80.01 | 78.91 | -18.93 | -14.88 | 98.93 | 93.79 | -5.14 |

#### Origin-level paired outcomes (full VN1)

| Split | Origins improved | Origins scored | Mean delta VN1 |
| --- | ---: | ---: | ---: |
| old validation (4 origins) | 3 | 4 | +0.11 |
| selection (29 origins) | 20 | 29 | -0.16 |

#### Pre-registered gate

| Check | Result |
| --- | ---: |
| G1 full VN1 improves by at least 0.10 pp on selection | pass |
| G1 full VN1 improves by at least 0.10 pp on old validation | fail |
| G2 full VN1 on selection not worse (tolerance 0.005 pp) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (selection) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (old validation) | pass |
| G4 improvement of at least 0.10 pp without the 2021 origins (66 to 76 removed) | pass |
| G4 improvement of at least 0.10 pp without the 2022 origins (78 to 118 removed) | fail |
| G5 not applicable (not a calendar factor) | pass |
| G6 full MAE on selection does not worsen (tolerance 0.005 pp) | fail |
| Mechanism: modelled actual-zero share of absolute error falls on selection, Full (11.37% to 11.55%) | fail |

Deltas (After minus Before, pp): full VN1 -0.16 (selection), +0.11 (old validation); full MAE +0.07 (selection), +0.16 (old validation); other 45 clients -0.12 / -0.07; without 2021 origins -0.51; without 2022 origins +1.18.

All gated checks pass: no. Mechanism check passes: no.

Verdict: did not help (kill criterion: gate failure).

### 9.3 Gate checklist and verdict

| Check | Value | Result |
| --- | ---: | --- |
| G1 selection, full VN1 at most -0.10 | -0.16 | pass |
| G1 old validation, full VN1 at most -0.10 | +0.11 | fail |
| G2 selection full VN1 at most +0.005 | -0.16 | pass |
| G3 other 45 clients (selection / old validation), at most +0.10 | -0.12 / -0.07 | pass |
| G4 without 2021 origins (66 to 76 removed), at most -0.10 | -0.51 | pass |
| G4 without 2022 origins (78 to 118 removed), at most -0.10 | +1.18 | fail |
| G5 | not applicable | n/a |
| G6 selection full MAE at most +0.005 | +0.07 | fail |
| Mechanism: modelled actual-zero share of absolute error falls (selection, Full) | 11.37% to 11.55% | fail |

Verdict: did not help.
Four pre-registered checks fail (G1 old validation, G4 without 2022, G6, mechanism); the kill criterion is met on gate failure and on the mechanism check.
Reasons:

- The selection gain (-0.16 pp, 20 of 29 origins improved) comes only from the 2022 origins, and it reverses on the 2021 origins (+1.18 pp when only 66 to 76 are scored).
- Old validation worsens by +0.11 pp, and MAE rises on both splits (+0.07 selection, +0.16 old validation) while bias moves toward zero (+0.80 and +1.41 pp), which is the level-lift pattern predicted in section 7.
- The mechanism did not move: modelled actual-zero cells still carry 11.5 percent of the error (before 11.4 percent), and the zero-cell contribution rose from 6.04 to 6.14 pp (selection).
  The hurdle did not reduce mass placed on cells that turn out zero; mean P(y > 0) is above the realised share.
- Client 30 is clearly worse (selection VN1 +4.69 pp, MAE +2.19, bias -3.07 to +1.80); Client 14 and Client 18 excluding WH177 are mixed and small (selection +0.27 and -0.64 pp).
  Client 22 improves (-1.23 pp selection) but worsens on old validation (+0.86).
- Seed-noise caveat: differences below about 0.1 pp are inside seed noise, so the -0.16 pp selection gain is not distinguishable from noise on its own, and the leave-out split shows it is not stable.

Scope and protocol statement:

- Confirmation (22 origins) and the 2023 old test were not loaded, scored or inspected; they stay untouched for the final stacking stage.
- Because the train-side gate failed, no holdout scoring is requested for this pair.
- Old validation has only four origins, so all its quarterly rows have fewer than three origins and carry partial horizons; the selection quarter 2023Q1 also has one origin.
