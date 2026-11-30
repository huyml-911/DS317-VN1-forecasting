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
