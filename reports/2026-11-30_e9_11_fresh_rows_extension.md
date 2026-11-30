# E9.11 Dense Recent Training Origins (extension of E9.1) (2026-11-30)

Status: pre-registered before any dataset upload or kernel push; results are appended in a later commit.
Plan: `todos/2026-11-30_final_research_plan.md` (E9.11).
Builds on: `reports/2026-11-30_e9_1_fresh_partial_horizon_rows.md` (E9.1 passed G1 to G4 on selection and old validation) and `reports/2026-11-30_e9_0_horizon_zero_diagnostic.md` (section 5.15, row ages).
Data scope: selection origins (66 to 118, 29 origins), old validation (79, 92, 105, 118), target weeks at most 130.
Confirmation (22 origins) and old test (2023) labels, forecasts and errors are not loaded, scored, printed or inspected.
No E6 report, no Phase 1 signal report and no confirmation-era output was read for this design.

## 1. Choice of the extension (paper evaluation, no run yet)

### 1.1 What E9.1 left on the table

- E9.1 uses training origins t on the fixed 3-week grid (30, 33, ...), all of them up to o - 1, and keeps rows with h at most o - t.
- Because the grid only has one origin in every three weeks, the newest training example for horizon h is not the freshest possible one.
  E9.0 section 5.15 (selection, mean and range over the 29 origins): E9.1 feature age is h + 1 on average (h to h + 2), target age is 2.0 on average (1 to 3).
- The freshest possible rule uses every integer origin t at most o - h for horizon h: feature age exactly h and target age exactly 1.
  This removes 1 week of staleness on average at every horizon (and 1 week at h13, where E9.1 had no fresh rows at all: control and E9.1 both have age 14 there on average).

### 1.2 Evidence from E9.1 that staleness is what mattered

E9.1 gain on selection by horizon bucket, against the feature-age reduction E9.1 delivered (control age 14, E9.1 age h + 1, so the reduction is 13 - h):

| Bucket | Mean age reduction (weeks) | VN1 gain (pp, selection) | Gain per week of age removed (pp) |
| --- | ---: | ---: | ---: |
| h1-3 | 11.0 | 2.72 | 0.25 |
| h4-6 | 8.0 | 0.96 | 0.12 |
| h7-9 | 5.0 | 1.04 | 0.21 |
| h10-13 | 1.5 | 0.43 | 0.29 |

- The gain tracks the staleness removed, at roughly 0.12 to 0.29 pp per week, and the slope does not fall off at the long horizons.
- The residual staleness is exactly the grid gap: one more week of age removal at every horizon is worth about 0.12 to 0.29 pp by this slope, so the expected gain is 0.1 to 0.3 pp on full VN1.
- This is a prior estimate from E9.1 slopes (not verified), and the lower end is at the G1 threshold, so a failure of G1 is a real possibility and will be reported as "did not help".

### 1.3 Candidates

| Candidate | Verdict | Reason |
| --- | --- | --- |
| (a) Denser training-origin spacing inside the partial window (every integer origin t in [o - 13, o - 1]) | Chosen | Removes the only staleness E9.1 left (1 week on average, at all 13 horizons), has the same mechanism as E9.1 whose gain tracks age removal, and needs no new feature or hyperparameter. |
| (b) Extend fresh rows to older partial horizons or two-sided ages | Rejected | E9.1 already keeps every grid origin at every age (full rows for t at most o - 13, partial rows for t above); the eligibility rule is not an "age h to h + 2" cap, that range is only the newest-example age created by the grid gap, which is candidate (a). A two-sided age (labels at weeks at or after o) is leakage. |
| (c) Add the most recent origin's already observed target weeks for every h | Rejected as a separate factor | For each h, E9.1 already includes the newest grid origin with t + h - 1 at most o - 1. The only uncovered part is the off-grid origins, which is candidate (a). |
| Weight fresh rows more | Rejected | A recency weight is a second factor, and E9.4 (recency decay) failed G4: its gain came from the 2021 origins only. |

### 1.4 Honest caveats

- Rows from adjacent origins overlap heavily (the same series with shifted features and targets), so the new rows add less information than their count suggests.
- From origin 85 on, the 1.2 million row cap binds; the added rows then thin the older rows (cap fraction falls).
  This is part of the factor, as it was in E9.1.

## 2. Hypothesis and single changed factor

- Hypothesis: the remaining staleness of the newest training rows (1 week on average, from the 3-week grid gap) still biases the short and middle horizons low; making the newest training example for every h exactly h weeks old moves the h1-6 bias further toward zero and improves full VN1.
- Single changed factor relative to the E9.1-on pipeline: the set of training origins inside the partial window.
  - Before (E9.1-on control): grid origins t (30, 33, ...) with t at most o - 1; for t above o - 13 only rows with h at most o - t.
  - After (E9.11): the Before set plus every off-grid integer origin t with o - 13 at most t at most o - 1; for every added t, rows with h at most o - t (target week t + h - 1 at most o - 1, so every label is observed before the origin; t = o - 13 contributes all 13 horizons).
  - Per forecast origin the window holds 8 or 9 added origins and 56 to 65 added horizon-rows per series (E9.1 adds 26 to 35 in the same window); this is about 15 percent more rows at o = 118 before the cap.
- Fixed now, not searched: window length 13 weeks (the full horizon, the longest span in which partial rows exist), spacing 1 week, no row weighting.
- Everything else is identical to E9.1: features (54 columns), target, Poisson loss, 250 iterations, learning rate 0.07, 63 leaves, 100 samples per leaf, L2 1, sample weight s to the power 0.5, seed 0, Chronos-2, naive, TSB and the blend weights, scikit-learn 1.8.0.
- Cap rule (part of the factor): the cap fraction is min(1, 1.2 million / eligible rows) computed on the eligible rows of each variant.
  Grid rows use the same per-origin random stream as E9.1 (`default_rng(seed + o)`, one uniform draw per row of each grid origin in increasing order), so with a lower fraction the kept grid rows are a subset of the E9.1 kept rows.
  Added rows use their own stream (`default_rng([seed + o, 911])`).
  Rows are concatenated in increasing order of t.

## 3. Control, data and protocol

- Synchronized demo package code and data bounded to week 130 (the E9.4 bundle logic: the E7.1 bounded bundle plus `scripts/e9_1_fresh_rows.py` as a helper module and `scripts/e9_11_fresh_rows_extension.py`), scikit-learn 1.8.0, seed 0.
- Three variants are fitted in the same kernel from the same arrays at the 29 selection origins (old validation is the 4 origins inside them):
  1. published baseline (control rule, reference only);
  2. E9.1-on control (the Before of this pair);
  3. E9.11 (the After).
- The kernel stops unless the published baseline reproduces full VN1 58.12 and 64.05 (old validation and selection) and the E9.1-on control reproduces 57.23 and 62.91, each within 0.006 (the E9.1 After values; E9.1 reported 57.2293 and 62.9056 for them).
- Only weeks at most 130 are uploaded.
  Under AGENTS.md the experiment is not called complete until the holdout is scored once at stage F of the plan, and only if this pair passes its train-side gate.

## 4. Scopes and reporting

- Scopes: full VN1 (includes Client 0, so the control reproduces), Client 0 (labels untrusted, shown, never gated), other 45 clients, top 10 clients pooled and individually, Clients 14, 18, 22, 30 and WH177.
- Metrics per scope and split: VN1, MAE and signed bias (percent), per origin then averaged.
- One Before/After table per split with metrics as rows; the published baseline is shown as a reference column only.
- Horizon buckets h1-3, h4-6, h7-9, h10-13.
- Quarterly table by target calendar quarter (weekly errors aggregated within origin and quarter with actual-revenue weights, VN1 = MAE + |bias|, averaged over origins) with origin counts, a flag below 3 origins and partial-horizon counts.
- Origin-level paired counts for the full scope.
- Script: `scripts/e9_11_fresh_rows_extension.py` (`selftest` local, `train` on Kaggle, `report` local and light).

## 5. Pre-registered gate (fixed now)

- G1: full VN1 improves by at least 0.10 pp on selection and on old validation (After minus Before at most -0.10 on both), relative to the E9.1-on control.
- G2: full VN1 on selection does not worsen (After minus Before at most +0.005).
- G3: other 45 clients not worse by more than 0.10 pp on either split.
- G4: leave-one-year-of-origins on selection: improvement of at least 0.10 pp both without the 2021 origins (66 to 76) and without the 2022 origins (78 to 118), from the saved per-origin forecasts.
- G5: not applicable (training-row eligibility is not a calendar or seasonal factor).
- Mechanism check (registered): the pooled signed bias of the full blend at h1-6 on selection moves toward zero beyond E9.1 (|bias| After below |bias| Before; E9.1-on control is about -5.37).
  The h1-3 and h4-6 buckets are shown, not gated.
- Kill criteria: any gated check fails, or the registered mechanism check fails, or a reproduction target is missed (then the run is invalid, not a verdict).
- Any failure gives "did not help"; no threshold changes after seeing results.
- Expected gain: 0.1 to 0.3 pp (prior estimate, section 1.2); noise level of the pipeline is about 0.1 pp.

## 6. Leakage tests

- Kernel test before any fit, results saved to `leakage_test.json`: at origins 66, 100 and 118, for every training origin t of the E9.11 set (grid and added), the features, series index, scale and the labels of all eligible rows (h at most o - t) are unchanged when every revenue, sales and price value at weeks at or after o is replaced by random numbers.
  The test asserts that rows were added and that the labels of excluded rows did change, so it is sensitive.
- In-kernel row-rule checks on the real cache at origins 66 and 118: the E9.1 selector equals the E9.1 training function row for row, and the E9.11 set is strictly larger.
- Local synthetic self-test (`selftest`, passed before this commit, both without and with a binding cap): the selector reproduces the E9.1 training set exactly; every row has its label week at most o - 1; the added origins are exactly the off-grid integers in [o - 13, o - 1]; kept grid rows nest inside the E9.1 kept rows; the newest example per horizon has feature age exactly h in E9.11 and between h and h + 2 in E9.1; the E9.11 row count equals the E9.1 count plus the added rows.

## 7. Execution plan

- Dataset `quyenuit24/vn1-e9-11-source-20261130` (bounded long table, Chronos-2 arrays of the 29 selection origins, demo package code, the two scripts); built by `kaggle_e9_11/make_bundle.py`.
- Kernel `quyenuit24/vn1-e9-11-fresh-rows-extension-cpu` (Kaggle CPU, private), runner `kaggle_e9_11/kernel/runner.py`.
- Expected runtime: about 100 to 120 minutes (three variants of 29 fits).
- Results are not pulled or scored before the kernel is COMPLETE.

## 8. Execution status (2026-11-30)

- Dataset `quyenuit24/vn1-e9-11-source-20261130` uploaded (weeks at most 130 only).
- Kernel `quyenuit24/vn1-e9-11-fresh-rows-extension-cpu` version 2 is RUNNING (version 1 was pushed before the dataset finished processing and failed immediately; no results came from it).
- Nothing has been pulled or scored.

## 9. Execution notes (2026-11-30, after kernel version 2 failed)

- Observed: kernel version 2 passed the leakage test at origins 66, 100 and 118 and built all 74 feature origins, then stopped at the in-kernel row-rule check with `AssertionError: 66` (`assert np.array_equal(X1, Xs)` in `train`).
  No model was fitted and no forecast was produced, so no reproduction target was reached or missed and no verdict exists.
- Cause: a bug in the check itself, not in the row rule.
  The real feature matrices contain NaN (for example lag features of young series), and `np.array_equal` returns False for NaN entries unless `equal_nan=True` is passed.
  The leakage test already used `equal_nan=True`; the row-rule check did not, and the synthetic self-test had no NaN, so it could not catch this.
  Both sides of the comparison run the same selection code (`select_rows` with the E9.1 rule against `make_training_set_fresh`), as read in the source.
- Class: code bug in a check (comparison semantics), not an infrastructure limit and not a failed pre-registered property.
- Fix (checks only): `equal_nan=True` in the in-kernel comparison and in the self-test comparison, and a NaN column in the synthetic self-test cache so the self-test now covers NaN.
  The compared quantities, the row rule, the added origins, the random streams, the gates, the control targets and all parameters are unchanged.
- The local self-test passed after the fix (no cap and binding cap).
- Version 3 of the kernel uses a new version of the same dataset (weeks at most 130 only).

## 10. Execution status after the fix (2026-11-30)

- Dataset `quyenuit24/vn1-e9-11-source-20261130` has a new version with the corrected script (weeks at most 130 only).
- Kernel `quyenuit24/vn1-e9-11-fresh-rows-extension-cpu` version 3 is RUNNING.
- Nothing has been pulled or scored.

## 11. Execution notes (2026-11-30, after kernel version 3 failed)

- Observed: kernel version 3 passed the leakage test at origins 66, 100 and 118, built all 74 feature origins and passed the NaN-safe row-for-row comparison at both check origins, then stopped at the in-kernel row-rule check with `AssertionError` at `assert len(yd) > len(y1)` in `train`.
  The last log lines before the traceback were `row rule check origin 66: E9.1 rows 691977, E9.11 rows 1031380` and `row rule check origin 118: E9.1 rows 1199765, E9.11 rows 1199498`.
  No model was fitted and no forecast was produced, so no reproduction target was reached or missed and no verdict exists.
- Cause: a bug in the check itself, not a failure of the registered property.
  The check compared the kept row counts after the 1.2 million row cap, but at origin 118 the cap binds for both variants (section 1.4 and section 2), so both kept sets hold about 1.2 million rows by design and their difference is random sampling noise.
  The registered property (the E9.11 set is strictly larger) is about the eligible set before the cap, and it holds on the real cache: the leakage test at origin 118 counted 2760426 eligible E9.11 rows, of which 451865 are added rows.
  The synthetic self-test checked the row-count relation only without a cap, so it could not catch this; with the binding cap it now reproduces the same pattern (kept rows E9.1 572, E9.11 569 at origin 100).
- Class: code bug in a check (compared quantity after the cap instead of before it), not an infrastructure limit and not a failed pre-registered property.
- Fix (checks only): the in-kernel check moved to one function, `row_rule_check`, that the self-test also calls; it keeps the NaN-safe row-for-row comparison and asserts that the eligible row count before the cap is strictly larger for E9.11, and it prints both eligible and kept counts.
  The row rule, the added origins, the cap rule, the random streams, the gates, the control targets and all parameters are unchanged.
- The local self-test passed after the fix, with the NaN feature column, without a cap and with a binding cap.
- Version 4 of the kernel uses a new version of the same dataset (weeks at most 130 only).

## 12. Execution status after the second fix (2026-11-30)

- Dataset `quyenuit24/vn1-e9-11-source-20261130` has a new version with the corrected check (weeks at most 130 only); its status was `ready` before the push.
- Kernel `quyenuit24/vn1-e9-11-fresh-rows-extension-cpu` version 4 was pushed; `kaggle kernels status` returned `KernelWorkerStatus.RUNNING`.
- Nothing has been pulled or scored.

## 13. Results (2026-11-30, kernel version 4 COMPLETE)

Scope: selection origins (29) and old validation (4 origins inside them), target weeks at most 130.
Confirmation (22 origins) and the 2023 old test were not scored, loaded, printed or inspected.
Definitions, tests, thresholds and the gate are the frozen ones from sections 2 to 6.
Raw outputs: `kaggle_e9_11/pulled/` (log, `leakage_test.json`, `repro_*.json`, forecasts); tables generated by `scripts/e9_11_fresh_rows_extension.py report` (`kaggle_e9_11/pulled/e9_11_tables.md`, `e9_11_results.json`).

### 13.1 Kernel log checks

- Leakage test passed at origins 66, 100 and 118 (1031380, 2112681 and 2760426 eligible rows unchanged under random replacement of weeks at or after the origin; 339403, 416746 and 451865 added rows; the excluded labels did change, so the test is sensitive).
- Row-rule check passed at origins 66 (E9.1 691977 vs E9.11 1031380 eligible rows, none capped) and 118 (2308561 vs 2760426 eligible; kept 1199765 vs 1199498, so the cap binds for both).
- Published baseline reproduced: old validation 58.1201 (target 58.12), selection 64.0467 (target 64.05).
- E9.1-on control reproduced: old validation 57.2293 (target 57.23), selection 62.9056 (target 62.91).
- The kernel ended with `DONE`; the only warnings were pandas FutureWarning and nbconvert SyntaxWarning (not related to the experiment).

### 13.2 Note on the 1.2 million row cap

- From origin 85 the cap binds for both variants and the kept row counts are equal (about 1.2 million), so the added off-grid rows do not enlarge the training set there.
- They replace older rows (the grid rows are thinned from the lower cap fraction), so from origin 85 on the factor is "fresher mix at constant size", not "more rows".
- Origins 66 to 83 are uncapped, so there the factor is "more fresh rows".
- Part of any gain or loss at origins 85 to 118 may therefore come from dropping old rows, not from the new rows; the pair cannot separate the two (that would be a second factor).

## 13.3 Tables (generated)

#### Control reproduction

| Split | Published baseline | Baseline recomputed | E9.1 After (published) | E9.1-on control recomputed (Before) | E9.11 (After) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full VN1, old validation | 58.12 | 58.1201 | 57.23 | 57.2293 | 56.8926 |
| Full VN1, selection | 64.05 | 64.0467 | 62.91 | 62.9056 | 62.5982 |

#### Before and After, old validation (4 origins)

Before is the E9.1-on pipeline (fresh partial-horizon rows on the 3-week grid) inside the final group blend, After adds the off-grid recent origins (percent).
The last column is the published baseline without fresh rows, for reference only.

| Metric | Before | After | After minus Before | Published baseline (reference) |
| --- | ---: | ---: | ---: | ---: |
| Full VN1 | 57.23 | 56.89 | -0.34 | 58.12 |
| Full MAE | 51.24 | 51.34 | +0.10 | 51.63 |
| Full Bias | -5.99 | -5.34 | +0.65 | -5.65 |
| Client 0 (labels not trusted) VN1 | 80.40 | 78.46 | -1.94 | 83.99 |
| Client 0 (labels not trusted) MAE | 62.95 | 62.52 | -0.43 | 63.70 |
| Client 0 (labels not trusted) Bias | 17.45 | 15.94 | -1.51 | 20.29 |
| Other 45 clients VN1 | 59.26 | 58.81 | -0.45 | 60.35 |
| Other 45 clients MAE | 50.46 | 50.59 | +0.13 | 50.79 |
| Other 45 clients Bias | -8.80 | -8.01 | +0.80 | -8.71 |
| Top 10 pooled VN1 | 55.22 | 54.77 | -0.45 | 56.56 |
| Top 10 pooled MAE | 50.40 | 50.52 | +0.11 | 50.70 |
| Top 10 pooled Bias | -4.82 | -4.10 | +0.72 | -4.57 |
| Client 14 VN1 | 126.02 | 124.53 | -1.49 | 125.23 |
| Client 14 MAE | 93.59 | 93.21 | -0.38 | 93.33 |
| Client 14 Bias | 11.56 | 11.35 | -0.21 | 10.39 |
| Client 18 VN1 | 69.18 | 68.88 | -0.30 | 71.19 |
| Client 18 MAE | 52.91 | 53.17 | +0.26 | 52.77 |
| Client 18 Bias | -16.27 | -13.66 | +2.62 | -16.24 |
| Client 22 VN1 | 64.64 | 63.83 | -0.81 | 63.64 |
| Client 22 MAE | 39.19 | 38.86 | -0.33 | 39.08 |
| Client 22 Bias | -1.76 | -3.14 | -1.38 | -1.04 |
| Client 30 VN1 | 89.45 | 88.25 | -1.20 | 91.86 |
| Client 30 MAE | 71.02 | 70.66 | -0.36 | 70.81 |
| Client 30 Bias | -8.50 | -9.58 | -1.08 | -9.67 |
| WH177 VN1 | 65.67 | 64.81 | -0.86 | 66.56 |
| WH177 MAE | 49.01 | 49.31 | +0.30 | 48.85 |
| WH177 Bias | -16.66 | -13.90 | +2.76 | -16.83 |

#### Before and After, selection (29 origins)

Before is the E9.1-on pipeline (fresh partial-horizon rows on the 3-week grid) inside the final group blend, After adds the off-grid recent origins (percent).
The last column is the published baseline without fresh rows, for reference only.

| Metric | Before | After | After minus Before | Published baseline (reference) |
| --- | ---: | ---: | ---: | ---: |
| Full VN1 | 62.91 | 62.60 | -0.31 | 64.05 |
| Full MAE | 52.48 | 52.48 | +0.01 | 53.10 |
| Full Bias | -7.54 | -7.04 | +0.50 | -8.17 |
| Client 0 (labels not trusted) VN1 | 81.88 | 81.53 | -0.34 | 80.70 |
| Client 0 (labels not trusted) MAE | 62.99 | 62.91 | -0.08 | 62.17 |
| Client 0 (labels not trusted) Bias | 18.89 | 18.43 | -0.46 | 18.53 |
| Other 45 clients VN1 | 63.62 | 63.26 | -0.36 | 64.94 |
| Other 45 clients MAE | 51.71 | 51.74 | +0.03 | 52.40 |
| Other 45 clients Bias | -9.32 | -8.72 | +0.60 | -9.92 |
| Top 10 pooled VN1 | 62.41 | 62.07 | -0.34 | 63.89 |
| Top 10 pooled MAE | 51.78 | 51.75 | -0.03 | 52.35 |
| Top 10 pooled Bias | -7.02 | -6.50 | +0.52 | -7.77 |
| Client 14 VN1 | 107.43 | 108.37 | +0.94 | 109.58 |
| Client 14 MAE | 84.92 | 85.00 | +0.09 | 85.70 |
| Client 14 Bias | 3.20 | 2.70 | -0.50 | 3.96 |
| Client 18 VN1 | 74.32 | 73.66 | -0.66 | 75.89 |
| Client 18 MAE | 54.12 | 53.87 | -0.25 | 54.51 |
| Client 18 Bias | -15.81 | -14.72 | +1.08 | -17.46 |
| Client 22 VN1 | 54.24 | 53.07 | -1.17 | 56.71 |
| Client 22 MAE | 35.86 | 35.41 | -0.44 | 36.76 |
| Client 22 Bias | -4.31 | -4.67 | -0.35 | -3.82 |
| Client 30 VN1 | 105.67 | 107.26 | +1.58 | 106.11 |
| Client 30 MAE | 75.63 | 76.51 | +0.88 | 75.87 |
| Client 30 Bias | -0.68 | 0.12 | +0.80 | -3.07 |
| WH177 VN1 | 71.00 | 70.19 | -0.81 | 72.40 |
| WH177 MAE | 50.68 | 50.42 | -0.26 | 51.05 |
| WH177 Bias | -15.96 | -14.86 | +1.10 | -18.04 |

#### Top 10 contributors by revenue share (weeks up to 130)

| Client | Share | Old val VN1 B | A | delta | bias B | bias A | Sel VN1 B | A | delta | bias B | bias A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0 | 32.0% | 80.40 | 78.46 | -1.94 | 17.45 | 15.94 | 81.88 | 81.53 | -0.34 | 18.89 | 18.43 |
| Client 18 | 13.3% | 69.18 | 68.88 | -0.30 | -16.27 | -13.66 | 74.32 | 73.66 | -0.66 | -15.81 | -14.72 |
| Client 41 | 8.5% | 34.16 | 35.44 | +1.29 | -2.61 | -0.04 | 41.51 | 40.95 | -0.56 | -5.40 | -4.42 |
| Client 14 | 6.8% | 126.02 | 124.53 | -1.49 | 11.56 | 11.35 | 107.43 | 108.37 | +0.94 | 3.20 | 2.70 |
| Client 38 | 5.7% | 39.88 | 39.25 | -0.64 | -13.99 | -13.64 | 41.88 | 40.03 | -1.85 | -14.90 | -13.40 |
| Client 22 | 5.6% | 64.64 | 63.83 | -0.81 | -1.76 | -3.14 | 54.24 | 53.07 | -1.17 | -4.31 | -4.67 |
| Client 30 | 5.3% | 89.45 | 88.25 | -1.20 | -8.50 | -9.58 | 105.67 | 107.26 | +1.58 | -0.68 | 0.12 |
| Client 42 | 3.7% | 56.33 | 57.22 | +0.89 | -6.48 | -5.97 | 60.80 | 61.55 | +0.74 | -9.46 | -9.24 |
| Client 5 | 3.2% | 69.75 | 69.29 | -0.46 | -11.10 | -11.56 | 79.14 | 79.47 | +0.32 | -11.29 | -11.16 |
| Client 16 | 2.3% | 93.38 | 94.06 | +0.68 | 8.61 | 9.91 | 98.08 | 98.96 | +0.88 | 6.31 | 7.21 |

#### By horizon bucket

Slice VN1 (MAE + |bias| of the slice, averaged over origins) is only comparable between slices.

| Split | Scope | Bucket | bias B | bias A | MAE B | MAE A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Full | h1-3 | -2.84 | -2.34 | 41.63 | 41.81 | 45.89 | 46.07 | +0.18 |
| old validation | Full | h4-6 | -5.03 | -4.25 | 47.98 | 48.08 | 53.01 | 52.33 | -0.69 |
| old validation | Full | h7-9 | -7.99 | -7.41 | 53.87 | 53.89 | 61.86 | 61.54 | -0.32 |
| old validation | Full | h10-13 | -6.26 | -5.45 | 57.65 | 57.77 | 63.91 | 63.84 | -0.07 |
| old validation | Other 45 clients | h1-3 | -5.58 | -5.14 | 40.56 | 40.64 | 46.72 | 46.59 | -0.13 |
| old validation | Other 45 clients | h4-6 | -5.77 | -5.10 | 46.76 | 46.75 | 52.53 | 51.85 | -0.68 |
| old validation | Other 45 clients | h7-9 | -11.68 | -10.82 | 52.98 | 53.13 | 64.65 | 64.19 | -0.47 |
| old validation | Other 45 clients | h10-13 | -9.14 | -8.03 | 57.55 | 57.80 | 66.69 | 66.45 | -0.24 |
| old validation | Client 18 | h1-3 | -18.52 | -17.06 | 49.81 | 49.88 | 70.98 | 71.30 | +0.32 |
| old validation | Client 18 | h4-6 | -6.23 | -3.48 | 45.94 | 46.46 | 52.17 | 50.54 | -1.64 |
| old validation | Client 18 | h7-9 | -17.90 | -15.02 | 52.37 | 52.45 | 70.26 | 67.89 | -2.37 |
| old validation | Client 18 | h10-13 | -11.57 | -8.32 | 58.26 | 58.99 | 70.87 | 71.43 | +0.56 |
| old validation | Client 14 | h1-3 | 18.95 | 18.21 | 86.40 | 86.24 | 113.48 | 113.15 | -0.33 |
| old validation | Client 14 | h4-6 | 14.07 | 13.73 | 95.97 | 95.45 | 132.57 | 130.39 | -2.18 |
| old validation | Client 14 | h7-9 | 0.92 | 0.82 | 89.99 | 89.29 | 119.54 | 117.23 | -2.31 |
| old validation | Client 14 | h10-13 | 17.78 | 18.05 | 102.65 | 102.57 | 142.05 | 140.97 | -1.08 |
| selection | Full | h1-3 | -3.02 | -3.03 | 41.41 | 41.26 | 49.28 | 49.10 | -0.18 |
| selection | Full | h4-6 | -6.99 | -6.70 | 50.27 | 50.24 | 61.20 | 60.99 | -0.21 |
| selection | Full | h7-9 | -8.07 | -7.46 | 55.21 | 55.18 | 66.45 | 66.28 | -0.17 |
| selection | Full | h10-13 | -8.40 | -7.34 | 58.80 | 58.99 | 69.93 | 69.92 | -0.01 |
| selection | Other 45 clients | h1-3 | -4.14 | -4.02 | 40.42 | 40.32 | 48.54 | 48.39 | -0.14 |
| selection | Other 45 clients | h4-6 | -8.08 | -7.71 | 49.30 | 49.29 | 60.47 | 60.34 | -0.14 |
| selection | Other 45 clients | h7-9 | -9.77 | -9.02 | 54.50 | 54.52 | 66.88 | 66.56 | -0.32 |
| selection | Other 45 clients | h10-13 | -10.74 | -9.59 | 58.38 | 58.59 | 71.60 | 71.45 | -0.16 |
| selection | Client 18 | h1-3 | -8.82 | -8.82 | 44.01 | 43.43 | 60.59 | 59.73 | -0.86 |
| selection | Client 18 | h4-6 | -12.09 | -11.14 | 51.18 | 51.08 | 69.19 | 68.67 | -0.52 |
| selection | Client 18 | h7-9 | -12.14 | -11.11 | 55.58 | 55.14 | 76.11 | 74.86 | -1.25 |
| selection | Client 18 | h10-13 | -15.06 | -12.65 | 59.34 | 59.52 | 79.73 | 79.54 | -0.18 |
| selection | Client 14 | h1-3 | 1.92 | 1.04 | 75.28 | 75.51 | 96.93 | 98.22 | +1.29 |
| selection | Client 14 | h4-6 | 2.82 | 1.79 | 82.39 | 82.32 | 106.11 | 106.16 | +0.05 |
| selection | Client 14 | h7-9 | 6.87 | 6.54 | 89.34 | 89.47 | 117.99 | 118.17 | +0.17 |
| selection | Client 14 | h10-13 | 12.84 | 12.74 | 97.72 | 97.63 | 132.84 | 132.23 | -0.61 |

#### Quarterly (selection)

Weekly errors are aggregated within origin and quarter with actual-revenue weights, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.

| Target quarter | Scope | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | Full | 6 | 6 | 59.69 | 59.44 | -16.97 | -17.74 | 94.45 | 93.72 | -0.73 |
| 2021Q4 | Client 18 | 6 | 6 | 62.49 | 60.37 | -27.74 | -31.00 | 105.81 | 101.14 | -4.68 |
| 2021Q4 | Client 14 | 6 | 6 | 74.62 | 74.69 | 1.97 | -1.37 | 96.36 | 99.29 | +2.93 |
| 2022Q1 | Full | 13 | 12 | 51.34 | 51.54 | -7.55 | -6.57 | 64.33 | 64.31 | -0.02 |
| 2022Q1 | Client 18 | 13 | 12 | 56.07 | 55.85 | -8.37 | -6.61 | 73.79 | 73.96 | +0.17 |
| 2022Q1 | Client 14 | 13 | 12 | 65.34 | 65.28 | -17.51 | -17.93 | 82.85 | 83.21 | +0.36 |
| 2022Q2 | Full | 13 | 12 | 46.86 | 46.88 | -2.78 | -1.93 | 50.52 | 50.09 | -0.43 |
| 2022Q2 | Client 18 | 13 | 12 | 48.65 | 48.31 | 3.00 | 5.04 | 56.79 | 56.00 | -0.80 |
| 2022Q2 | Client 14 | 13 | 12 | 67.39 | 67.83 | -14.89 | -14.13 | 87.86 | 88.57 | +0.71 |
| 2022Q3 | Full | 13 | 12 | 51.89 | 51.76 | -4.38 | -4.04 | 58.92 | 58.10 | -0.82 |
| 2022Q3 | Client 18 | 13 | 12 | 48.24 | 48.14 | -17.94 | -17.22 | 67.90 | 66.96 | -0.94 |
| 2022Q3 | Client 14 | 13 | 12 | 98.33 | 98.20 | 17.77 | 17.45 | 121.95 | 121.53 | -0.42 |
| 2022Q4 | Full | 8 | 7 | 56.35 | 56.34 | -7.22 | -7.31 | 63.85 | 63.87 | +0.02 |
| 2022Q4 | Client 18 | 8 | 7 | 59.24 | 59.35 | -23.85 | -23.67 | 83.32 | 83.86 | +0.53 |
| 2022Q4 | Client 14 | 8 | 7 | 125.55 | 124.76 | 45.96 | 44.79 | 171.51 | 169.55 | -1.97 |
| 2023Q1 | Full | 1 (fewer than 3 origins) | 1 | 56.97 | 56.25 | -24.89 | -24.53 | 81.86 | 80.78 | -1.08 |
| 2023Q1 | Client 18 | 1 (fewer than 3 origins) | 1 | 64.37 | 63.68 | -47.00 | -44.53 | 111.37 | 108.20 | -3.17 |
| 2023Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 101.85 | 101.01 | 16.11 | 10.22 | 117.96 | 111.23 | -6.73 |

#### Quarterly (old validation)

| Target quarter | Scope | Origins | Partial-horizon origins | MAE B | MAE A | bias B | bias A | VN1 B | VN1 A | delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | Full | 1 (fewer than 3 origins) | 1 | 48.54 | 48.73 | -1.11 | 0.21 | 49.65 | 48.94 | -0.71 |
| 2022Q1 | Client 18 | 1 (fewer than 3 origins) | 1 | 53.93 | 53.78 | -1.20 | 3.18 | 55.13 | 56.96 | +1.83 |
| 2022Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 65.37 | 65.45 | -28.59 | -27.34 | 93.97 | 92.79 | -1.18 |
| 2022Q2 | Full | 2 (fewer than 3 origins) | 2 | 51.92 | 52.00 | -1.05 | -0.04 | 54.96 | 55.22 | +0.26 |
| 2022Q2 | Client 18 | 2 (fewer than 3 origins) | 2 | 50.52 | 50.96 | 3.93 | 8.90 | 56.96 | 59.86 | +2.90 |
| 2022Q2 | Client 14 | 2 (fewer than 3 origins) | 2 | 68.72 | 69.05 | -18.24 | -17.40 | 86.96 | 86.45 | -0.51 |
| 2022Q3 | Full | 2 (fewer than 3 origins) | 2 | 53.37 | 53.34 | -7.06 | -6.36 | 60.43 | 59.69 | -0.73 |
| 2022Q3 | Client 18 | 2 (fewer than 3 origins) | 2 | 50.82 | 50.88 | -18.81 | -16.92 | 69.63 | 67.80 | -1.83 |
| 2022Q3 | Client 14 | 2 (fewer than 3 origins) | 2 | 88.87 | 88.51 | 8.01 | 8.63 | 119.79 | 118.02 | -1.76 |
| 2022Q4 | Full | 2 (fewer than 3 origins) | 2 | 55.54 | 55.89 | -8.78 | -8.72 | 64.32 | 64.61 | +0.29 |
| 2022Q4 | Client 18 | 2 (fewer than 3 origins) | 2 | 61.01 | 62.30 | -18.44 | -16.84 | 80.38 | 82.47 | +2.09 |
| 2022Q4 | Client 14 | 2 (fewer than 3 origins) | 2 | 125.38 | 124.35 | 47.47 | 46.15 | 172.85 | 170.50 | -2.35 |
| 2023Q1 | Full | 1 (fewer than 3 origins) | 1 | 56.97 | 56.25 | -24.89 | -24.53 | 81.86 | 80.78 | -1.08 |
| 2023Q1 | Client 18 | 1 (fewer than 3 origins) | 1 | 64.37 | 63.68 | -47.00 | -44.53 | 111.37 | 108.20 | -3.17 |
| 2023Q1 | Client 14 | 1 (fewer than 3 origins) | 1 | 101.85 | 101.01 | 16.11 | 10.22 | 117.96 | 111.23 | -6.73 |

#### Origin-level paired outcomes (full VN1)

| Split | Origins improved | Origins scored | Mean delta VN1 |
| --- | ---: | ---: | ---: |
| old validation (4 origins) | 4 | 4 | -0.34 |
| selection (29 origins) | 22 | 29 | -0.31 |

#### Pre-registered gate

| Check | Result |
| --- | ---: |
| G1 full VN1 improves by at least 0.10 pp on selection | pass |
| G1 full VN1 improves by at least 0.10 pp on old validation | pass |
| G2 full VN1 on selection not worse (tolerance 0.005 pp) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (selection) | pass |
| G3 other 45 clients not worse by more than 0.10 pp (old validation) | pass |
| G4 improvement of at least 0.10 pp without the 2021 origins (66 to 76 removed) | pass |
| G4 improvement of at least 0.10 pp without the 2022 origins (78 to 118 removed) | fail |
| G5 not applicable (not a calendar factor) | pass |
| Mechanism (registered): |bias| h1-6 falls on selection (-5.37 to -5.23) | pass |
| Mechanism (shown): |bias| h1-3 falls on selection (-3.02 to -3.03) | fail |
| Mechanism (shown): |bias| h4-6 falls on selection (-6.99 to -6.70) | pass |

Deltas (After minus Before, pp): full VN1 -0.31 (selection), -0.34 (old validation); other 45 clients -0.36 / -0.45; without 2021 origins -0.44; without 2022 origins +0.20.

All gated checks pass: no. Registered mechanism check passes: yes.

## 14. Verdict

Verdict: did not help (gate failed on G4, leave-out-2022).

- Observed: full VN1 improved by 0.31 pp (selection) and 0.34 pp (old validation), and other 45 clients improved by 0.36 and 0.45 pp, so G1 to G3 and the registered mechanism check pass.
- G4 failed: without the 2022 origins (only origins 66 to 76 left) the delta is +0.20 pp, i.e. worse.
  The gain comes from the 2022 origins (22 of 29 origins improved overall; origin 76 alone is +2.83 pp worse and origin 70 +0.42).
- The pre-registered rule is that any failed gated check gives "did not help"; the threshold is not changed after seeing results.
- Mechanism: pooled |bias| at h1-6 fell on selection (-5.37 to -5.23, registered check passes), driven by h4-6 (-6.99 to -6.70); h1-3 did not move (-3.02 to -3.03).
  MAE is unchanged (+0.01), so the gain is a bias reduction, not an accuracy gain.
- Per client (selection): Client 18 -0.66, Client 22 -1.17, but Client 14 +0.94 and Client 30 +1.58 worse; Client 0 (labels not trusted) -0.34, never gated.
- The size of the effect (0.3 pp) is within the expected 0.1 to 0.3 pp but only 3 times the roughly 0.1 pp seed noise of the pipeline, and it is not stable over time (G4), so it is not evidence of a robust improvement.
- Seed noise caveat: one seed (0) was run; deltas below 0.1 pp should be read as noise.
  The cap (section 13.2) means the origins from 85 on test "fresher but not more rows".
- Confirmation (22 origins) and the 2023 old test were not scored; per the plan the holdout is scored once only if a pair passes its train-side gate, and this pair did not.
