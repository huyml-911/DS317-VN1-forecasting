# E9.2 Global Hurdle Component (2026-11-30)

Status: pre-registered before the dataset was uploaded and before the Kaggle kernel was pushed; results are appended in a later commit.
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
