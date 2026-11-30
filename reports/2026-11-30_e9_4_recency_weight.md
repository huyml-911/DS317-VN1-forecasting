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

## 7. Results (appended after the kernel finished)

Kernel `quyenuit24/vn1-e9-4-recency-weight-cpu` finished COMPLETE with exit status 0 and the line `DONE` in its log.
Outputs were pulled to `kaggle_e9_4/pulled/` (not committed: caches and npz forecasts).
Tables were produced by `.venv/Scripts/python.exe -I scripts/e9_4_recency_weight.py report`; no code change was needed.
Full generated tables: `kaggle_e9_4/e9_4_tables.md`; machine-readable results: `kaggle_e9_4/e9_4_results.json`.
Scope: old validation (4 origins) and selection (29 origins), target weeks at most 130.
The 22 confirmation origins and the four 2023 test origins were not loaded, scored or inspected; they stay untouched for the final stacking stage.

### 7.1 Pre-fit checks

| Check | Result |
| --- | --- |
| Leakage test (origins 66, 100, 118) | Passed: training rows unchanged under random replacement of data at weeks at or after the origin (525,447 / 1,531,439 / 2,130,297 rows checked). Sensitivity confirmed: 126,490 / 229,092 / 247,629 later-origin labels did change. |
| Weight unit test (origins 66, 118) | Passed: max abs error 1.1e-16 (limit 1e-9); factor range 0.500 to 0.749 at origin 66 and 0.184 to 0.779 at origin 118, matching the pre-registered ranges. |
| Control reproduction | Passed: full VN1 58.1201 on old validation (target 58.12) and 64.0467 on selection (target 64.05), within 0.006. |

### 7.2 Before and After, old validation (4 origins, percent)

| Metric | Before | After |
| --- | ---: | ---: |
| Full VN1 | 58.12 | 57.95 |
| Full MAE | 51.63 | 51.34 |
| Full bias | -5.65 | -5.78 |
| Client 0 VN1 (labels not trusted, not gated) | 83.99 | 75.41 |
| Client 0 MAE | 63.70 | 60.71 |
| Client 0 bias | 20.29 | 14.70 |
| Other 45 clients VN1 | 60.35 | 59.93 |
| Other 45 clients MAE | 50.79 | 50.75 |
| Other 45 clients bias | -8.71 | -8.34 |
| Top 10 pooled VN1 | 56.56 | 56.17 |
| Top 10 pooled MAE | 50.70 | 50.30 |
| Top 10 pooled bias | -4.57 | -4.89 |
| Client 14 VN1 | 125.23 | 125.41 |
| Client 18 VN1 | 71.19 | 70.47 |
| Client 22 VN1 | 63.64 | 63.82 |
| Client 30 VN1 | 91.86 | 93.19 |
| WH177 VN1 | 66.56 | 65.77 |

### 7.3 Before and After, selection (29 origins, percent)

| Metric | Before | After |
| --- | ---: | ---: |
| Full VN1 | 64.05 | 63.73 |
| Full MAE | 53.10 | 53.14 |
| Full bias | -8.17 | -7.99 |
| Client 0 VN1 (labels not trusted, not gated) | 80.70 | 81.61 |
| Client 0 MAE | 62.17 | 62.66 |
| Client 0 bias | 18.53 | 18.95 |
| Other 45 clients VN1 | 64.94 | 64.75 |
| Other 45 clients MAE | 52.40 | 52.44 |
| Other 45 clients bias | -9.92 | -9.74 |
| Top 10 pooled VN1 | 63.89 | 63.44 |
| Top 10 pooled MAE | 52.35 | 52.25 |
| Top 10 pooled bias | -7.77 | -7.75 |
| Client 14 VN1 | 109.58 | 109.82 |
| Client 18 VN1 | 75.89 | 75.48 |
| Client 22 VN1 | 56.71 | 56.30 |
| Client 30 VN1 | 106.11 | 106.46 |
| WH177 VN1 | 72.40 | 72.09 |

Per-client MAE and bias for Clients 14, 18, 22, 30 and the top 10 contributors are in `kaggle_e9_4/e9_4_tables.md`.
Origin-level paired outcome for full VN1: 2 of 4 origins improved on old validation (mean delta -0.17) and 19 of 29 on selection (mean delta -0.31).

### 7.4 Horizon buckets and mechanism check

| Selection, full scope | Bias Before | Bias After | VN1 Before | VN1 After |
| --- | ---: | ---: | ---: | ---: |
| h1-3 | -3.80 | -3.81 | 52.00 | 51.53 |
| h4-6 | -7.85 | -7.65 | 62.16 | 62.04 |
| h7-9 | -8.41 | -8.19 | 67.49 | 67.37 |
| h10-13 | -8.84 | -8.60 | 70.36 | 70.21 |

- Mechanism check (not gated): the absolute pooled bias on selection falls at h1-6 (-6.19 to -6.08) and over all horizons (-8.17 to -7.99).
- The mechanism check passed, but the shifts are small (0.1 to 0.2 pp); the negative bias is not removed.
- Old validation and Clients 14 and 18 by bucket are in `kaggle_e9_4/e9_4_tables.md`; Client 14 gets worse at h1-6 on both splits.

### 7.5 Quarterly view (selection, full scope)

| Target quarter | Origins | Partial-horizon origins | VN1 Before | VN1 After | Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | 6 | 6 | 102.90 | 101.95 | -0.95 |
| 2022Q1 | 13 | 12 | 64.74 | 64.79 | +0.06 |
| 2022Q2 | 13 | 12 | 52.04 | 51.60 | -0.44 |
| 2022Q3 | 13 | 12 | 59.32 | 58.38 | -0.94 |
| 2022Q4 | 8 | 7 | 63.79 | 63.93 | +0.14 |
| 2023Q1 | 1 (fewer than 3 origins) | 1 | 81.72 | 84.07 | +2.35 |

- Every quarter except the first has partial-horizon origins because horizons cross quarter boundaries.
- 2023Q1 has one origin and is flagged; it is not used as evidence.
- Old validation has one to two origins per quarter, all flagged as fewer than 3 origins.
- Client 14 and Client 18 quarterly rows are in `kaggle_e9_4/e9_4_tables.md`.

### 7.6 Gate checklist (pre-registered, unchanged)

| Check | Value | Result |
| --- | ---: | --- |
| G1 selection: full VN1 delta at most -0.10 | -0.31 | Pass |
| G1 old validation: full VN1 delta at most -0.10 | -0.17 | Pass |
| G2 selection not worse (at most +0.005) | -0.31 | Pass |
| G3 other 45 clients, selection (at most +0.10) | -0.19 | Pass |
| G3 other 45 clients, old validation (at most +0.10) | -0.42 | Pass |
| G4 without 2021 origins (66 to 76 removed), delta at most -0.10 | -0.40 | Pass |
| G4 without 2022 origins (78 to 118 removed), delta at most -0.10 | -0.003 | Fail |
| G5 | not applicable | Pass |
| Mechanism (not gated) | bias toward zero | Pass |

### 7.7 Verdict

Verdict: did not help (gate failure on G4).
The full VN1 gain of 0.31 pp on selection comes entirely from the 2021 origins (66 to 76): removing them leaves a delta of -0.003 pp, which is effectively zero.
With the 2021 origins only, the benefit is plausibly a variance and early-regime effect where the training history is short, not a stable recency effect.
The mechanism check passed but with tiny bias movement, so drift is not the main source of the negative bias.
Client 0 changed a lot on old validation (-8.58) and the other way on selection (+0.91); its labels are untrusted at these origins and it was never gated.
Client 30 and Client 14 are slightly worse on both splits.
Under the pre-registration, no threshold, constant or test was changed after seeing results, and no other decay constant was tried.

Seed-noise caveat: differences below 0.1 pp are within the seed noise of the GBM, so the old validation delta of -0.17 on four origins and the G4 2022 delta of -0.003 should not be over-read.

### 7.8 Protocol status

- Confirmation (22 origins) and old test (2023) were not scored, loaded or inspected.
- The pair failed its train-side gate, so it is not carried into the final holdout scoring as a standalone change.
- Any stacking decision for the final stage must be made from selection and old validation only.
