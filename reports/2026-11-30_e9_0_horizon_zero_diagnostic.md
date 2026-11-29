# E9.0 Horizon, Zero-Cell and Quantile Diagnostic (2026-11-30)

Status: pre-registered before any E9.0 number was computed.
Results are appended in a later commit; this section is frozen.
Plan: `todos/2026-11-30_final_research_plan.md` (E9.0), background: `reports/2026-11-30_research_directions_underfit_overfit.md`.

## 1. Scope and leakage guard

- Read-only diagnostic, no model is trained and no forecast is changed.
- Inputs are the saved control forecasts of the E7.1 kernel (`kaggle_e7_1/pulled/e7_1/du_bao/o*.npz`, `meta.npz`, `trong_so_tron.json`) and the long table bounded to week 130 (`kaggle_e7_1/pulled/e7_1_src/clean/vn1_long.parquet`).
- Origins: the 29 selection origins (66 to 118) and the 4 old validation origins (79, 92, 105, 118, a subset of selection); target weeks are at most 130 (2023-01-02).
- The bounded table is asserted to end at 2023-01-02 and the 29 origins are the only forecast files opened.
- Confirmation (22 origins) and old-test (2023) labels, forecasts and errors are never loaded; no E6 or Phase 1 output is read.
- Control reproduction check: the blend recomputed from the saved GBM, Chronos-2, naive and TSB arrays must give full VN1 58.12 (old validation) and 64.05 (selection) within 0.006, otherwise the script stops.
- Client 0 labels are not trusted at these origins (E4.0).
  Full VN1 includes Client 0 (so that the control reproduces the published numbers); Client 0 is shown only where stated and is never used for a verdict.

## 2. Definitions (fixed now)

- Cell: one (series, origin, horizon h) with target week o + h - 1 and a valid label (flat-period cells are excluded by the stored `valid` mask).
- Scale s of a series at an origin: trailing 13-week mean revenue (age-aware, weeks from the first sale), or the 52-week mean when the 13-week mean is zero.
- Metrics follow the project rule: within one origin and one slice, MAE% = sum of absolute errors over sum of actuals, bias% = signed error sum over actual sum, VN1 = MAE% + |bias%|, then the mean over the origins that contain the slice.
  A slice VN1 over one week or three weeks is not comparable with the 13-week VN1, because the bias term nets over fewer weeks; slice VN1 is used only to compare slices with each other.
- Horizon buckets: h1-3, h4-6, h7-9, h10-13 (and single horizons h1 to h13 for Full and Client 18).
- Target quarter: the calendar quarter of the target week; a bucket-quarter slice of an origin is partial when the bucket crosses a quarter boundary (fewer than all of its weeks fall in the quarter); the number of partial origins is shown.
  Cells with fewer than 3 origins are flagged.
- Scopes: Full, Other 45 clients, top 10 clients (by revenue up to week 130, pooled and individually), Client 18 split into WH177 and the rest, plus Clients 14, 22, 30, 38 for the tau* part.
- Models: the final group blend (primary) and the global GBM component alone (secondary, Full scope).
- Zero-cell partition (mutually exclusive, in this order):
  1. not-launched: blend forecast zero by construction because the series has no history at the origin (group 7);
  2. dormant: forecast zero by construction (group 5, 26 weeks without sale);
  3. modelled actual-zero: modelled series, actual revenue 0;
  4. modelled lump: actual at least 2 times s and positive;
  5. modelled other.
  An overlay counts modelled cells whose blend forecast is exactly 0 or below 5 percent of s (near-zero forecast cells).
  For each part: share of blend absolute error, and contribution to MAE and to bias in percentage points of actual revenue (parts add up to the totals).
- tau* estimate (diagnostic only, not a forecast): for a scope and horizon set, pooled over the 29 selection origins, c = total actual over total forecast; tau* = share of forecast-bearing cells with actual at most c times the forecast.
  The level of the current forecast, tau_mean = share of those cells with actual at most the forecast, is shown next to it.
  Implied VN1 = the mean over origins of VN1 after multiplying the forecasts of that scope and horizon set by c (in-sample on selection, an optimistic scalar ceiling, not an estimate of a deployable gain).
- Stale-row age: for each h, the age at the origin of the newest training example, as weeks between the origin and the example's origin (feature age) and between the origin and its target week (target age), for the control rule (training origins on the 3-week grid at most o - 13) and for the E9.1 rule (grid origins t at most o - 1 with t + h - 1 at most o - 1).
  The number of extra rows E9.1 would add per origin is computed from the series states rebuilt from the bounded table and validated against the cached E7.1 index files.

## 3. Pre-registered questions and thresholds

### Q1: horizon effect versus calendar-quarter effect (blend, Full scope, selection)

- Cells: horizon bucket by target quarter with at least 3 origins.
- G_q = slice VN1 of h10-13 minus slice VN1 of h1-3 within target quarter q, for quarters where both cells have at least 3 origins.
- S_b = range (maximum minus minimum) of the slice VN1 of bucket b across eligible quarters.
- The horizon effect is called separable when G_q is positive in at least 75 percent of eligible quarters and the median G_q is at least 3.0 pp.
- The season effect is called dominant when the median S_b is more than 2 times the absolute median G_q.
- Robustness (reported, not part of the verdict): the same G_q using only origins 78 and later, because the 2021 target quarters come from the smallest training sets and confound season with training size.

### Q2: zero cells, for E9.2, E9.6 and E9.7

- E9.2 (hurdle) looks worth running only if all hold on both splits: (a) modelled actual-zero cells carry at least 10 percent of blend absolute error; (b) at least 40 percent of that error sits in cells whose blend forecast is at least 0.25 times s, so mass moved by an occurrence model is material; (c) near-zero forecast cells (modelled, forecast below 5 percent of s) carry at least 1 percent of absolute error, otherwise the plan rule applies and the E9.2 bound is reduced.
- E9.7 (cold-start allowance) looks worth running only if all hold on both splits: (a) not-launched cells carry at least 5 percent of blend absolute error; (b) their bias contribution is at most -1.0 pp; (c) mechanism: across (origin, client) pairs on selection, the Spearman correlation between the trailing allowance a_c (revenue of series first sold in weeks o - 13 to o - 1 over the client revenue of those weeks, capped at 0.5) and the realised share of horizon revenue from not-launched series is at least 0.5, and the median ratio of the implied allowance (a_c times the client's modelled forecast total) to the realised not-launched revenue lies between 0.5 and 2.

### Q3: common-quantile decision layer (E9.6)

- E9.6 looks worth running only if all hold: (a) the Q2 condition (a) of E9.2 (zero-actual error share at least 10 percent on both splits); (b) tau* for Full on selection is at least 0.55, so the unbiased forecast lies clearly above the cell median and a quantile rule differs materially from the mean; (c) at least one modelled demand class has a zero-actual cell share (among its forecast-bearing cells) at least equal to Full tau*, and the classes that meet this carry at least 5 percent of selection absolute error.
- tau* per horizon and per scope, and the implied VN1, are reported for information; they carry no further threshold.
- If tau* is within 0.05 of 0.50 for Full, E9.6 is called redundant with a scalar and dropped.

### Q4: stale training rows (E9.1 mechanism)

- By construction the control newest feature age is 13 to 15 weeks for every h; the E9.1 rule lowers it to h to h + 2 weeks.
- E9.1 mechanism is called plausible only if the control blend bias at h1-6 on selection is negative on average and negative in at least 60 percent of origins; if not, the pre-registered E9.1 mechanism check (bias at h1-6 moves toward zero) cannot be satisfied by construction and this is stated in the E9.1 report.
- Reported for information: row counts added per origin and the fraction of the training sample they represent under the 1.2 million row cap.

## 4. Outputs

- Script: `scripts/eda_e9_0_horizon_zero_diagnostic.py` (read-only, Git Bash from the project root with `.venv/Scripts/python.exe -I`, Vietnamese terminal summary).
- Tables appended below this section after the run, followed by ranked conclusions on E9.2, E9.6 and E9.7.
- Verdicts use only the thresholds above; none is changed after seeing results.
