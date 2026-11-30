# E9.4 Recency-Decay Sample Weight (2026-11-30)

Status: pre-registered before the Kaggle kernel was pushed; results are appended in a later commit.
Plan: `todos/2026-11-30_final_research_plan.md` (E9.4).
Direction report: `reports/2026-11-30_research_directions_underfit_overfit.md`.

## 1. Hypothesis and single changed factor

- Hypothesis: older training origins describe a different level regime, so the out-of-sample bias is partly drift; down-weighting older training origins moves the forecast level toward the recent regime and reduces bias.
- Single changed factor: the sample weight of each training row of origin t, at forecast origin o, is multiplied by `exp(-(o - t) / 52)`.
  The time constant is 52 weeks, which is a half-life of 52 ln 2 = 36.0 weeks.
  It is fixed now; no search over the constant is run.
- Exact implementation: `fit_predict` uses weight `s^0.5` normalised by its mean (`s` is the series scale of the row).
  The treated weight is `s^0.5 * exp(-(o - t) / 52)`, then normalised by its mean as in the control.
  For the largest origin (118) the training origins t run from 30 to 105, so the multiplier runs from 0.18 to 0.78 (at origin 66 from 0.50 to 0.75).
- Everything else is identical: the training rows (grid t at most o - 13, all 13 horizons, the control row rule), the 1.2 million row cap and its per-origin sampling seed rule, 54 features, Poisson loss, 250 iterations, learning rate 0.07, 63 leaves, 100 samples per leaf, L2 1, seed 0, Chronos-2, naive, TSB and blend weights.
- E9.1 fresh rows are not enabled: this pair is against the published baseline; stacking happens at stage F.

## 2. Control, data and protocol

- Control: published baseline (the final group blend with the control GBM), recomputed in the same kernel, same arrays, seed 0, scikit-learn 1.8.0, per-origin protocol of `reports/baseline_tron_nhom_hai_cach_chia.md`.
- The kernel stops unless the control reproduces full VN1 58.12 (old validation) and 64.05 (selection) within 0.006; the treated fits start only after this check.
- Splits scored: old validation (79, 92, 105, 118) and selection (29 origins, 66 to 118); target weeks at most 130.
- Only weeks at most 130 are uploaded (the E7.1 bounded bundle plus `scripts/e9_1_fresh_rows.py` as a helper module and `scripts/e9_4_recency_weight.py`).
  Confirmation (22 origins) and old-test (2023) labels, forecasts and errors are not loaded and are not scored here.
  Under AGENTS.md the experiment is not called complete until the holdout is scored once at stage F, and only if this pair passes its train-side gate.

## 3. Tests run in the kernel before any fit

- Leakage test: at origins 66, 100 and 118, every training row of the control grid (features, labels, scale, row index) is unchanged when every revenue, sales and price value at weeks at or after the origin is replaced by random numbers.
  The test also asserts that labels of grid origins inside (o - 13, o) do change under the same replacement, so it is sensitive.
  The decay multiplier depends only on the integers o and t, so it cannot carry label information.
- Weight unit test at origins 66 and 118: (a) with multiplier 1 the new training-set function returns exactly the control X, y and weights; (b) with the decay, X and y are identical to the control and the final weight ratio equals `exp(-(o - t) / 52)` per training origin block (maximum error below 1e-9).

## 4. Scopes and reporting

- Scopes: full VN1 (includes Client 0, so the control reproduces), Client 0 (labels not trusted at these origins; shown, never gated), other 45 clients, top 10 clients pooled and individually, Client 14, Client 18, Client 22, Client 30, WH177.
- Metrics per scope and split: VN1, MAE and signed bias (percent), per origin then averaged; one Before/After table per split with metrics as rows.
- Horizon buckets h1-3, h4-6, h7-9, h10-13.
- Quarterly table by target calendar quarter (weekly errors aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE + |quarterly bias|, averaged over origins) with origin counts, a flag below 3 origins and partial-horizon counts.
- Origin-level paired counts (origins improved, mean delta) for the full scope.
- Scoring script: `scripts/e9_4_recency_weight.py report` (local, light), run only after the kernel is COMPLETE.

## 5. Pre-registered gate (fixed now)

- G1: full VN1 improves by at least 0.10 pp on selection and on old validation (After minus Before at most -0.10 on both).
- G2: full VN1 on selection does not worsen (After minus Before at most +0.005).
- G3: other 45 clients not worse by more than 0.10 pp on either split.
- G4: leave-one-year-of-origins on selection: improvement of at least 0.10 pp both without the 2021 origins (66 to 76 removed) and without the 2022 origins (78 to 118 removed), from the saved per-origin forecasts.
- G5: not applicable (a sample weight by training age is not a calendar or seasonal factor).
- Mechanism check (not gated): the absolute pooled full-blend bias on selection falls at h1-6 and over all horizons.
- Kill criteria: gate failure.
  A failed mechanism check with a passed gate is reported as such and does not change the verdict.
- Any failure gives "did not help"; no threshold, constant or test is changed after seeing results.
- Expected gain: 0 to 0.5 pp on full VN1; Zanotti (2025) found less frequent retraining kept accuracy for global retail models, which suggests limited recency value.
  The decay also shrinks the effective training size, which can cost variance in the early 2021 origins, so G4 matters.

## 6. Execution

- Kernel `quyenuit24/vn1-e9-4-recency-weight-cpu` (Kaggle CPU, private), dataset `quyenuit24/vn1-e9-4-source-20261130`.
- Scripts: `scripts/e9_4_recency_weight.py` (train mode on Kaggle, report mode local), `kaggle_e9_4/make_bundle.py`, `kaggle_e9_4/kernel/runner.py`.
- Results are not pulled or scored before the kernel is COMPLETE.
- Kernel pushed after the pre-registration commit (763ab23); status at push: RUNNING.
