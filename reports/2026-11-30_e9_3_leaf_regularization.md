# E9.3 Stronger Leaf Regularization (2026-11-30)

Status: pre-registered before the Kaggle kernel was pushed; results are appended in a later commit.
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
