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

## 5. Results

### 5.1 Control reproduction

| Split | Published | Recomputed from saved forecasts |
| --- | ---: | ---: |
| Full VN1, old validation | 58.12 | 58.1201 |
| Full VN1, selection | 64.05 | 64.0467 |

GBM component alone (same cells): full VN1 58.08 (old validation), 64.42 (selection).

### 5.2 Horizon by target quarter, single horizons (blend, selection)

Cell format: slice VN1 (MAE/bias), n = origins, `*` = fewer than 3 origins, pK = K origins whose bucket crosses a quarter boundary. Slice VN1 is only comparable between slices.

| Scope | h | 2021Q4 | 2022Q1 | 2022Q2 | 2022Q3 | 2022Q4 | 2023Q1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | h1 | 71.5 (46.8/-3.2) n=6 | 38.0 (34.4/-3.6) n=7 | 39.4 (34.3/+0.2) n=7 | 49.7 (38.6/-3.5) n=7 | 46.3 (42.1/-2.9) n=2* | - |
| Full | h2 | 84.4 (55.2/-8.7) n=6 | 42.3 (38.6/-2.1) n=7 | 42.8 (38.5/-2.6) n=7 | 51.3 (42.3/-5.9) n=7 | 52.2 (46.9/-0.7) n=2* | - |
| Full | h3 | 86.1 (55.4/-22.7) n=5 | 52.9 (45.7/+2.1) n=7 | 45.1 (40.0/-1.4) n=7 | 52.6 (44.5/+1.9) n=7 | 54.5 (48.2/+5.2) n=3 | - |
| Full | h4 | 94.7 (59.3/-27.0) n=5 | 52.6 (47.1/+1.9) n=7 | 47.8 (42.2/-5.4) n=7 | 56.7 (46.9/-8.1) n=7 | 59.6 (51.0/+0.0) n=3 | - |
| Full | h5 | 101.3 (61.1/-40.1) n=4 | 58.4 (51.9/+2.7) n=7 | 49.4 (43.8/-2.7) n=7 | 59.9 (49.9/+2.0) n=7 | 55.8 (50.9/-3.1) n=4 | - |
| Full | h6 | 107.1 (63.6/-43.5) n=4 | 60.3 (53.4/+3.5) n=7 | 52.4 (45.8/-6.6) n=7 | 59.9 (51.0/-8.6) n=7 | 66.2 (58.7/-1.1) n=4 | - |
| Full | h7 | 117.3 (68.1/-49.2) n=3 | 65.3 (55.7/+0.9) n=7 | 53.9 (47.7/-4.0) n=7 | 63.5 (54.0/+0.4) n=7 | 60.0 (54.2/-5.2) n=5 | - |
| Full | h8 | 118.9 (67.6/-51.3) n=3 | 68.3 (57.6/+0.8) n=7 | 56.7 (48.8/-7.9) n=7 | 63.0 (54.0/-9.0) n=7 | 74.4 (59.8/-11.4) n=5 | - |
| Full | h9 | 121.5 (71.5/-50.0) n=2* | 72.5 (59.2/-0.7) n=7 | 56.6 (50.2/-4.8) n=7 | 63.4 (56.1/+1.1) n=7 | 65.5 (56.0/-8.5) n=6 | - |
| Full | h10 | 120.3 (68.9/-51.4) n=2* | 72.4 (60.0/-2.4) n=7 | 58.8 (51.8/-7.0) n=7 | 67.8 (57.4/-8.3) n=7 | 74.9 (61.1/-10.0) n=6 | - |
| Full | h11 | 113.9 (70.6/-43.2) n=1* | 78.7 (61.5/-4.6) n=7 | 59.1 (53.3/-5.5) n=7 | 66.0 (59.1/-0.5) n=7 | 67.6 (57.6/-9.5) n=7 | - |
| Full | h12 | 103.4 (62.3/-41.2) n=1* | 77.2 (62.1/-6.7) n=7 | 61.6 (54.5/-6.1) n=7 | 74.4 (61.0/-5.8) n=7 | 75.6 (63.3/-9.4) n=7 | - |
| Full | h13 | - | 83.2 (62.7/-9.4) n=7 | 63.2 (56.1/-6.3) n=7 | 63.4 (57.8/-5.2) n=7 | 70.3 (59.1/-11.3) n=7 | 81.7 (57.2/-24.5) n=1* |
| Client 18 WH177 | h1 | 69.5 (41.9/-14.7) n=6 | 44.6 (33.1/-8.8) n=7 | 59.4 (39.8/+8.4) n=7 | 49.1 (34.0/-12.8) n=7 | 74.0 (43.7/-25.8) n=2* | - |
| Client 18 WH177 | h2 | 87.8 (51.0/-19.9) n=6 | 47.3 (37.7/-6.2) n=7 | 44.8 (35.1/-2.1) n=7 | 52.4 (36.9/-10.9) n=7 | 79.9 (50.8/-26.7) n=2* | - |
| Client 18 WH177 | h3 | 92.8 (55.7/-35.3) n=5 | 64.5 (44.8/+3.5) n=7 | 53.3 (39.6/+1.2) n=7 | 37.0 (31.0/-3.7) n=7 | 51.6 (41.2/+10.4) n=3 | - |
| Client 18 WH177 | h4 | 103.5 (58.1/-38.6) n=5 | 64.5 (48.7/+3.4) n=7 | 49.5 (36.7/-9.2) n=7 | 57.5 (39.1/-15.4) n=7 | 69.0 (47.3/-11.9) n=3 | - |
| Client 18 WH177 | h5 | 119.4 (63.6/-55.7) n=4 | 68.6 (51.0/+4.1) n=7 | 53.2 (42.0/+2.2) n=7 | 42.9 (35.3/-6.4) n=7 | 49.6 (42.7/+6.0) n=4 | - |
| Client 18 WH177 | h6 | 124.2 (66.0/-58.2) n=4 | 70.7 (55.5/+5.3) n=7 | 49.8 (41.8/-7.1) n=7 | 59.2 (41.0/-15.5) n=7 | 73.6 (52.1/-9.4) n=4 | - |
| Client 18 WH177 | h7 | 140.4 (73.1/-67.3) n=3 | 75.8 (56.0/+1.3) n=7 | 59.5 (45.7/+0.7) n=7 | 49.2 (38.8/-9.3) n=7 | 67.7 (50.4/-6.6) n=5 | - |
| Client 18 WH177 | h8 | 141.3 (73.8/-67.5) n=3 | 79.5 (60.6/+2.3) n=7 | 53.2 (43.7/-7.8) n=7 | 65.8 (44.8/-16.8) n=7 | 89.6 (54.6/-27.7) n=5 | - |
| Client 18 WH177 | h9 | 140.7 (73.4/-67.3) n=2* | 76.6 (59.2/+0.7) n=7 | 61.9 (47.7/+2.1) n=7 | 49.9 (38.4/-11.4) n=7 | 69.2 (51.0/-10.2) n=6 | - |
| Client 18 WH177 | h10 | 138.9 (72.9/-66.0) n=2* | 75.4 (61.0/-1.7) n=7 | 56.1 (46.2/-9.8) n=7 | 67.9 (47.5/-19.5) n=7 | 85.2 (53.2/-26.1) n=6 | - |
| Client 18 WH177 | h11 | 135.4 (70.6/-64.8) n=1* | 80.7 (61.6/-3.1) n=7 | 59.7 (49.2/-1.2) n=7 | 55.7 (43.3/-12.4) n=7 | 74.4 (51.8/-15.5) n=7 | - |
| Client 18 WH177 | h12 | 125.0 (66.5/-58.5) n=1* | 80.1 (64.6/-7.9) n=7 | 67.1 (52.3/+0.8) n=7 | 70.3 (50.7/-19.1) n=7 | 94.6 (58.4/-28.4) n=7 | - |
| Client 18 WH177 | h13 | - | 88.0 (64.9/-9.1) n=7 | 60.7 (49.8/-4.2) n=7 | 55.7 (43.7/-11.9) n=7 | 78.6 (56.4/-15.8) n=7 | 113.5 (64.5/-49.0) n=1* |
| Client 18 excl. WH177 | h1 | 105.0 (67.6/-10.6) n=6 | 59.7 (50.4/-3.8) n=7 | 67.5 (53.7/+2.0) n=7 | 88.2 (57.1/-10.2) n=7 | 114.1 (67.0/-47.1) n=2* | - |
| Client 18 excl. WH177 | h2 | 104.7 (73.1/-8.5) n=6 | 70.3 (59.6/+7.3) n=7 | 68.5 (53.8/-5.4) n=7 | 81.7 (60.8/-8.5) n=7 | 116.7 (73.8/-42.9) n=2* | - |
| Client 18 excl. WH177 | h3 | 121.6 (75.2/-27.1) n=5 | 77.4 (65.7/+4.7) n=7 | 74.3 (59.2/+4.0) n=7 | 87.9 (64.7/-1.2) n=7 | 82.8 (69.9/-7.5) n=3 | - |
| Client 18 excl. WH177 | h4 | 119.0 (76.4/-26.1) n=5 | 88.8 (72.9/+15.9) n=7 | 70.4 (57.5/-4.9) n=7 | 87.2 (66.9/-8.8) n=7 | 98.0 (70.3/-27.7) n=3 | - |
| Client 18 excl. WH177 | h5 | 123.5 (73.2/-50.3) n=4 | 84.5 (75.6/+7.8) n=7 | 85.0 (64.8/-1.3) n=7 | 87.8 (69.5/-7.9) n=7 | 76.7 (66.9/-9.8) n=4 | - |
| Client 18 excl. WH177 | h6 | 118.8 (71.7/-47.1) n=4 | 104.4 (82.1/+21.7) n=7 | 72.1 (60.9/-1.5) n=7 | 89.7 (69.0/-8.4) n=7 | 100.4 (68.0/-24.8) n=4 | - |
| Client 18 excl. WH177 | h7 | 132.4 (77.6/-54.8) n=3 | 105.0 (82.9/+16.0) n=7 | 93.2 (70.8/+6.2) n=7 | 91.6 (69.5/-14.7) n=7 | 91.8 (68.8/-22.8) n=5 | - |
| Client 18 excl. WH177 | h8 | 127.8 (75.5/-52.3) n=3 | 102.3 (83.8/+15.8) n=7 | 71.7 (60.9/-4.6) n=7 | 99.7 (74.1/-11.2) n=7 | 116.5 (71.4/-35.5) n=5 | - |
| Client 18 excl. WH177 | h9 | 130.8 (77.9/-52.9) n=2* | 116.5 (89.7/+18.1) n=7 | 95.8 (72.2/+11.1) n=7 | 91.1 (71.0/-13.9) n=7 | 95.6 (73.0/-22.3) n=6 | - |
| Client 18 excl. WH177 | h10 | 130.5 (76.8/-53.7) n=2* | 104.4 (88.5/+12.7) n=7 | 79.9 (68.3/+1.7) n=7 | 101.2 (75.8/-15.0) n=7 | 111.0 (74.5/-32.0) n=6 | - |
| Client 18 excl. WH177 | h11 | 138.1 (82.2/-56.0) n=1* | 128.0 (94.7/+17.8) n=7 | 100.4 (75.5/+14.0) n=7 | 95.2 (78.6/-10.3) n=7 | 96.8 (74.2/-22.6) n=7 | - |
| Client 18 excl. WH177 | h12 | 133.4 (76.0/-57.4) n=1* | 114.8 (92.7/+11.1) n=7 | 97.6 (77.3/+13.2) n=7 | 105.1 (79.5/-14.1) n=7 | 113.1 (74.9/-33.0) n=7 | - |
| Client 18 excl. WH177 | h13 | - | 126.1 (92.3/+9.6) n=7 | 97.5 (76.6/+11.7) n=7 | 92.3 (79.5/-11.9) n=7 | 104.2 (76.1/-28.2) n=7 | 114.7 (76.8/-37.9) n=1* |

### 5.3 Horizon bucket by target quarter (blend, selection)

Cell format: slice VN1 (MAE/bias), n = origins, `*` = fewer than 3 origins, pK = K origins whose bucket crosses a quarter boundary. Slice VN1 is only comparable between slices.

| Scope | Bucket | 2021Q4 | 2022Q1 | 2022Q2 | 2022Q3 | 2022Q4 | 2023Q1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | h1-3 | 83.3 (54.3/-8.0) n=6 p1 | 47.5 (41.6/+0.5) n=8 p2 | 41.5 (37.7/-1.2) n=8 p2 | 49.7 (42.1/-3.3) n=8 p2 | 47.5 (46.0/+0.3) n=3 p1 | - |
| Full | h4-6 | 99.7 (61.4/-29.8) n=5 p1 | 56.5 (50.3/+1.4) n=8 p2 | 48.9 (43.9/-5.0) n=8 p2 | 58.8 (49.4/-6.7) n=8 p2 | 56.8 (53.4/-2.5) n=4 p1 | - |
| Full | h7-9 | 116.8 (68.1/-48.7) n=3 p1 | 69.6 (57.1/-2.6) n=8 p2 | 54.5 (49.1/-5.2) n=8 p2 | 60.6 (54.4/-3.0) n=8 p2 | 64.2 (55.8/-8.4) n=6 p1 | - |
| Full | h10-13 | 111.4 (66.1/-45.2) n=2* p2 | 77.4 (60.4/-9.4) n=9 p4 | 60.7 (54.3/-5.8) n=9 p4 | 65.2 (57.8/-6.8) n=9 p4 | 69.7 (59.4/-10.3) n=8 p3 | 81.7 (57.2/-24.5) n=1* p1 |
| Other 45 clients | h1-3 | 83.3 (54.3/-8.0) n=6 p1 | 47.5 (41.6/+0.5) n=8 p2 | 41.5 (37.7/-1.2) n=8 p2 | 45.7 (39.3/-5.4) n=8 p2 | 47.9 (41.2/-5.0) n=3 p1 | - |
| Other 45 clients | h4-6 | 99.7 (61.4/-29.8) n=5 p1 | 56.5 (50.3/+1.4) n=8 p2 | 48.9 (43.9/-5.0) n=8 p2 | 55.7 (47.9/-7.4) n=8 p2 | 56.7 (49.5/-7.2) n=4 p1 | - |
| Other 45 clients | h7-9 | 116.8 (68.1/-48.7) n=3 p1 | 69.6 (57.1/-2.6) n=8 p2 | 54.5 (49.1/-5.2) n=8 p2 | 59.4 (52.5/-6.6) n=8 p2 | 67.2 (55.2/-12.0) n=6 p1 | - |
| Other 45 clients | h10-13 | 111.4 (66.1/-45.2) n=2* p2 | 77.4 (60.4/-9.4) n=9 p4 | 60.7 (54.3/-5.8) n=9 p4 | 66.1 (57.4/-8.7) n=9 p4 | 75.5 (59.4/-16.1) n=8 p3 | 91.1 (59.5/-31.6) n=1* p1 |
| Top 10 pooled | h1-3 | 85.1 (54.5/-9.3) n=6 p1 | 47.6 (41.3/+1.1) n=8 p2 | 40.5 (36.0/-2.5) n=8 p2 | 51.0 (41.9/-2.9) n=8 p2 | 49.2 (46.5/+1.3) n=3 p1 | - |
| Top 10 pooled | h4-6 | 102.5 (62.2/-31.2) n=5 p1 | 57.8 (50.5/+2.6) n=8 p2 | 48.1 (41.4/-6.7) n=8 p2 | 59.0 (48.7/-6.6) n=8 p2 | 57.7 (53.2/+0.3) n=4 p1 | - |
| Top 10 pooled | h7-9 | 120.0 (69.3/-50.7) n=3 p1 | 70.7 (57.6/-0.9) n=8 p2 | 52.8 (46.9/-5.9) n=8 p2 | 61.2 (52.8/-2.8) n=8 p2 | 62.1 (54.8/-5.9) n=6 p1 | - |
| Top 10 pooled | h10-13 | 113.8 (66.9/-46.9) n=2* p2 | 78.9 (60.8/-7.4) n=9 p4 | 59.4 (52.1/-6.1) n=9 p4 | 65.2 (55.8/-6.9) n=9 p4 | 67.5 (58.1/-7.6) n=8 p3 | 76.2 (54.1/-22.1) n=1* p1 |
| Client 0 | h1-3 | - | - | - | 98.7 (69.1/+29.7) n=3 p1 | 87.0 (59.9/+19.6) n=3 p1 | - |
| Client 0 | h4-6 | - | - | - | 80.6 (56.9/+9.2) n=4 p1 | 77.1 (64.0/+12.1) n=4 p1 | - |
| Client 0 | h7-9 | - | - | - | 100.8 (67.7/+33.1) n=4 p1 | 67.6 (58.1/+6.1) n=6 p1 | - |
| Client 0 | h10-13 | - | - | - | 82.5 (59.5/+14.0) n=5 p2 | 79.2 (60.7/+15.8) n=8 p3 | 51.6 (47.9/+3.8) n=1* p1 |
| Client 18 | h1-3 | 90.3 (54.3/-20.4) n=6 p1 | 57.1 (43.9/-0.8) n=8 p2 | 53.1 (41.5/+2.5) n=8 p2 | 57.3 (41.0/-13.2) n=8 p2 | 78.3 (52.6/-17.4) n=3 p1 | - |
| Client 18 | h4-6 | 114.0 (64.3/-41.4) n=5 p1 | 69.8 (55.3/+3.6) n=8 p2 | 49.6 (43.0/-5.6) n=8 p2 | 65.9 (46.7/-16.7) n=8 p2 | 70.0 (53.3/-16.7) n=4 p1 | - |
| Client 18 | h7-9 | 137.5 (73.3/-64.2) n=3 p1 | 81.1 (62.6/-0.5) n=8 p2 | 57.7 (49.5/-0.9) n=8 p2 | 64.6 (47.3/-14.5) n=8 p2 | 80.8 (56.8/-18.3) n=6 p1 | - |
| Client 18 | h10-13 | 130.2 (70.4/-59.9) n=2* p2 | 85.5 (66.2/-7.9) n=9 p4 | 60.0 (52.6/-1.6) n=9 p4 | 73.4 (53.6/-18.5) n=9 p4 | 88.1 (60.2/-26.5) n=8 p3 | 113.7 (66.3/-47.4) n=1* p1 |
| Client 41 | h1-3 | 55.7 (36.0/-4.9) n=6 p1 | 28.7 (25.4/+2.5) n=8 p2 | 23.9 (19.7/-3.7) n=8 p2 | 31.3 (24.3/-4.8) n=8 p2 | 28.6 (25.0/-2.1) n=3 p1 | - |
| Client 41 | h4-6 | 69.6 (45.6/-23.9) n=5 p1 | 33.8 (29.4/+0.6) n=8 p2 | 33.6 (26.1/-7.5) n=8 p2 | 39.9 (30.2/-4.4) n=8 p2 | 33.9 (29.6/-0.7) n=4 p1 | - |
| Client 41 | h7-9 | 89.0 (54.4/-34.6) n=3 p1 | 41.3 (34.8/-4.2) n=8 p2 | 36.3 (28.4/-7.9) n=8 p2 | 42.6 (33.1/-5.1) n=8 p2 | 42.8 (34.7/+8.1) n=6 p1 | - |
| Client 41 | h10-13 | 89.0 (55.6/-33.3) n=2* p2 | 47.4 (37.7/-7.9) n=9 p4 | 44.4 (34.0/-10.4) n=9 p4 | 47.8 (37.3/-6.5) n=9 p4 | 46.1 (39.2/+6.8) n=8 p3 | 55.8 (37.7/-18.1) n=1* p1 |
| Client 14 | h1-3 | 112.3 (80.0/+12.2) n=6 p1 | 78.1 (63.5/-14.6) n=8 p2 | 82.5 (64.8/-5.7) n=8 p2 | 113.2 (89.1/+14.3) n=8 p2 | 106.7 (94.7/+12.1) n=3 p1 | - |
| Client 14 | h4-6 | 88.7 (70.4/+0.8) n=5 p1 | 87.5 (65.8/-18.3) n=8 p2 | 79.8 (63.8/-16.0) n=8 p2 | 131.1 (103.7/+23.9) n=8 p2 | 190.4 (132.6/+57.8) n=4 p1 | - |
| Client 14 | h7-9 | 105.9 (77.5/+8.9) n=3 p1 | 85.8 (66.1/-19.3) n=8 p2 | 91.9 (68.0/-18.9) n=8 p2 | 131.9 (104.8/+21.7) n=8 p2 | 183.3 (131.0/+52.2) n=6 p1 | - |
| Client 14 | h10-13 | 84.1 (67.9/+0.4) n=2* p2 | 89.1 (66.5/-22.6) n=9 p4 | 94.2 (69.6/-24.5) n=9 p4 | 140.4 (108.3/+26.5) n=9 p4 | 220.4 (148.9/+71.6) n=8 p3 | 115.9 (101.7/+14.3) n=1* p1 |
| Client 38 | h1-3 | 37.2 (24.9/+1.4) n=6 p1 | 35.8 (23.1/-11.0) n=8 p2 | 21.7 (17.5/-2.6) n=8 p2 | 21.8 (13.8/-7.7) n=8 p2 | 17.3 (13.9/-3.5) n=3 p1 | - |
| Client 38 | h4-6 | 32.7 (25.7/-7.0) n=5 p1 | 46.7 (29.0/-17.7) n=8 p2 | 30.8 (23.3/-7.5) n=8 p2 | 36.4 (20.5/-15.9) n=8 p2 | 26.9 (19.7/-7.3) n=4 p1 | - |
| Client 38 | h7-9 | 43.3 (33.4/-7.8) n=3 p1 | 64.7 (36.9/-27.8) n=8 p2 | 40.0 (28.4/-11.7) n=8 p2 | 49.2 (26.6/-22.6) n=8 p2 | 38.2 (24.5/-13.7) n=6 p1 | - |
| Client 38 | h10-13 | 59.1 (39.7/-19.4) n=2* p2 | 68.2 (39.3/-28.9) n=9 p4 | 51.4 (32.8/-18.6) n=9 p4 | 59.7 (32.0/-27.8) n=9 p4 | 50.5 (29.9/-20.6) n=8 p3 | 76.1 (41.1/-34.9) n=1* p1 |
| Client 22 | h1-3 | 43.4 (28.6/-13.6) n=6 p1 | 38.8 (27.1/+10.4) n=8 p2 | 25.5 (22.3/+1.7) n=8 p2 | 31.6 (22.7/-7.8) n=8 p2 | 32.3 (25.4/-3.3) n=3 p1 | - |
| Client 22 | h4-6 | 75.3 (42.3/-32.9) n=5 p1 | 62.0 (38.6/+20.5) n=8 p2 | 37.9 (29.6/+6.7) n=8 p2 | 41.3 (28.4/-12.9) n=8 p2 | 41.5 (31.5/-10.0) n=4 p1 | - |
| Client 22 | h7-9 | 104.5 (53.7/-50.8) n=3 p1 | 84.5 (48.8/+18.7) n=8 p2 | 53.2 (37.4/+15.7) n=8 p2 | 45.3 (32.3/-11.6) n=8 p2 | 54.7 (34.7/-19.9) n=6 p1 | - |
| Client 22 | h10-13 | 115.2 (59.2/-56.0) n=2* p2 | 86.1 (50.4/+12.0) n=9 p4 | 75.9 (48.2/+27.7) n=9 p4 | 50.1 (36.7/-10.4) n=9 p4 | 62.0 (37.0/-25.0) n=8 p3 | 100.2 (51.3/-48.9) n=1* p1 |
| Client 30 | h1-3 | 121.1 (66.3/-20.6) n=6 p1 | 89.9 (61.1/+19.8) n=8 p2 | 67.0 (51.0/-3.6) n=8 p2 | 69.8 (60.8/-3.4) n=8 p2 | 74.7 (60.2/-14.5) n=3 p1 | - |
| Client 30 | h4-6 | 160.3 (87.0/-30.8) n=5 p1 | 113.8 (75.4/+38.4) n=8 p2 | 82.2 (61.8/+1.0) n=8 p2 | 99.3 (78.3/-5.2) n=8 p2 | 88.0 (74.0/-14.0) n=4 p1 | - |
| Client 30 | h7-9 | 145.8 (81.1/-64.7) n=3 p1 | 154.8 (94.8/+59.9) n=8 p2 | 87.2 (68.2/+8.4) n=8 p2 | 109.8 (85.6/+4.0) n=8 p2 | 104.3 (76.1/-28.1) n=6 p1 | - |
| Client 30 | h10-13 | 145.0 (83.7/-61.3) n=2* p2 | 205.9 (118.0/+62.6) n=9 p4 | 102.0 (78.4/+23.5) n=9 p4 | 118.9 (94.6/+5.4) n=9 p4 | 110.7 (76.7/-34.0) n=8 p3 | 98.9 (80.0/-18.9) n=1* p1 |
| Client 42 | h1-3 | 101.8 (58.3/+11.5) n=6 p1 | 40.4 (30.9/+6.3) n=8 p2 | 33.1 (25.3/+4.9) n=8 p2 | 37.6 (28.1/-4.2) n=8 p2 | 35.4 (29.4/-6.0) n=3 p1 | - |
| Client 42 | h4-6 | 86.6 (51.8/-31.7) n=5 p1 | 54.4 (41.3/+6.6) n=8 p2 | 46.0 (34.0/+6.3) n=8 p2 | 54.5 (40.6/-8.1) n=8 p2 | 58.0 (42.7/-15.4) n=4 p1 | - |
| Client 42 | h7-9 | 117.0 (62.0/-55.1) n=3 p1 | 71.8 (49.9/-4.4) n=8 p2 | 54.0 (42.4/+9.9) n=8 p2 | 59.8 (44.5/-12.1) n=8 p2 | 70.0 (51.8/-15.8) n=6 p1 | - |
| Client 42 | h10-13 | 115.0 (61.0/-54.0) n=2* p2 | 76.1 (52.2/-14.6) n=9 p4 | 62.4 (49.0/+10.6) n=9 p4 | 61.8 (48.0/-13.9) n=9 p4 | 76.4 (55.5/-20.9) n=8 p3 | 88.5 (53.0/-35.4) n=1* p1 |
| Client 5 | h1-3 | 124.9 (79.1/+2.1) n=6 p1 | 73.9 (56.1/-2.8) n=8 p2 | 49.4 (40.3/-8.7) n=8 p2 | 47.9 (42.8/+3.9) n=8 p2 | 47.2 (42.0/+5.2) n=3 p1 | - |
| Client 5 | h4-6 | 143.9 (92.0/-20.9) n=5 p1 | 91.2 (69.8/-9.7) n=8 p2 | 67.4 (51.4/-16.0) n=8 p2 | 54.2 (51.7/+1.5) n=8 p2 | 56.0 (53.9/+0.1) n=4 p1 | - |
| Client 5 | h7-9 | 137.5 (92.6/-45.0) n=3 p1 | 99.4 (80.2/-14.6) n=8 p2 | 82.4 (59.7/-22.7) n=8 p2 | 59.6 (57.0/-0.3) n=8 p2 | 67.6 (61.7/-5.1) n=6 p1 | - |
| Client 5 | h10-13 | 128.6 (93.5/-35.1) n=2* p2 | 112.4 (83.7/-20.5) n=9 p4 | 88.9 (65.4/-23.6) n=9 p4 | 65.1 (59.3/-3.1) n=9 p4 | 75.4 (65.8/-9.0) n=8 p3 | 66.3 (57.7/+8.6) n=1* p1 |
| Client 16 | h1-3 | 192.3 (105.4/+22.8) n=6 p1 | 98.7 (68.2/+28.3) n=8 p2 | 52.0 (41.9/+7.0) n=8 p2 | 55.2 (43.2/+11.6) n=8 p2 | 54.6 (42.0/-5.0) n=3 p1 | - |
| Client 16 | h4-6 | 169.0 (92.7/-25.9) n=5 p1 | 126.0 (89.1/+34.7) n=8 p2 | 69.1 (55.6/+12.1) n=8 p2 | 87.7 (61.3/+26.4) n=8 p2 | 59.6 (51.2/-8.4) n=4 p1 | - |
| Client 16 | h7-9 | 145.5 (82.6/-62.9) n=3 p1 | 127.5 (92.8/+30.7) n=8 p2 | 80.0 (65.4/+14.2) n=8 p2 | 111.4 (74.3/+37.1) n=8 p2 | 82.1 (66.4/-3.1) n=6 p1 | - |
| Client 16 | h10-13 | 127.5 (78.1/-49.4) n=2* p2 | 124.6 (93.1/+18.6) n=9 p4 | 95.0 (76.0/+19.0) n=9 p4 | 137.2 (90.3/+46.8) n=9 p4 | 97.8 (72.9/-8.2) n=8 p3 | 70.5 (55.1/-15.4) n=1* p1 |
| Client 18 WH177 | h1-3 | 86.6 (50.6/-21.3) n=6 p1 | 55.1 (40.7/-1.5) n=8 p2 | 50.9 (38.7/+2.9) n=8 p2 | 53.3 (37.1/-12.9) n=8 p2 | 72.2 (47.7/-13.0) n=3 p1 | - |
| Client 18 WH177 | h4-6 | 111.6 (61.7/-43.1) n=5 p1 | 67.2 (51.3/+1.8) n=8 p2 | 46.6 (39.6/-5.8) n=8 p2 | 61.1 (42.4/-17.4) n=8 p2 | 63.9 (49.3/-13.2) n=4 p1 | - |
| Client 18 WH177 | h7-9 | 138.8 (72.6/-66.2) n=3 p1 | 78.0 (58.3/-2.9) n=8 p2 | 54.3 (45.7/-1.9) n=8 p2 | 58.9 (42.5/-14.2) n=8 p2 | 76.6 (52.8/-15.7) n=6 p1 | - |
| Client 18 WH177 | h10-13 | 130.8 (69.3/-61.5) n=2* p2 | 80.7 (61.7/-10.5) n=9 p4 | 55.7 (48.4/-3.7) n=9 p4 | 68.7 (49.0/-18.9) n=9 p4 | 83.7 (56.3/-24.5) n=8 p3 | 113.5 (64.5/-49.0) n=1* p1 |
| Client 18 excl. WH177 | h1-3 | 114.1 (72.8/-13.1) n=6 p1 | 67.9 (59.9/+3.2) n=8 p2 | 67.9 (55.9/+0.8) n=8 p2 | 82.5 (60.6/-11.8) n=8 p2 | 106.1 (71.4/-34.7) n=3 p1 | - |
| Client 18 excl. WH177 | h4-6 | 124.0 (76.8/-30.6) n=5 p1 | 89.5 (76.2/+13.3) n=8 p2 | 70.6 (60.8/-4.2) n=8 p2 | 90.5 (68.8/-11.2) n=8 p2 | 99.7 (69.0/-30.8) n=4 p1 | - |
| Client 18 excl. WH177 | h7-9 | 128.7 (76.9/-51.7) n=3 p1 | 105.8 (84.6/+12.0) n=8 p2 | 83.6 (69.2/+4.7) n=8 p2 | 91.9 (71.3/-14.4) n=8 p2 | 104.6 (73.3/-28.9) n=6 p1 | - |
| Client 18 excl. WH177 | h10-13 | 126.7 (76.2/-50.5) n=2* p2 | 115.0 (89.5/+6.2) n=9 p4 | 87.1 (75.0/+10.0) n=9 p4 | 99.4 (77.3/-14.9) n=9 p4 | 111.8 (77.1/-34.7) n=8 p3 | 114.7 (76.8/-37.9) n=1* p1 |

### 5.4 Horizon bucket by target quarter (blend, old validation, 4 origins)

Cell format: slice VN1 (MAE/bias), n = origins, `*` = fewer than 3 origins, pK = K origins whose bucket crosses a quarter boundary. Slice VN1 is only comparable between slices.

| Scope | Bucket | 2022Q1 | 2022Q2 | 2022Q3 | 2022Q4 | 2023Q1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | h1-3 | 42.2 (39.1/+3.0) n=1* | 39.7 (36.4/-3.3) n=1* | 61.1 (46.3/-14.9) n=1* | 50.1 (47.5/+2.6) n=1* | - |
| Full | h4-6 | 47.0 (45.7/+1.3) n=1* | 50.9 (43.5/-7.4) n=1* | 56.5 (48.5/-8.0) n=1* | 58.8 (55.9/-3.0) n=1* | - |
| Full | h7-9 | 56.2 (54.1/+2.1) n=1* | 56.8 (47.8/-8.9) n=1* | 54.8 (53.9/-0.9) n=1* | 82.7 (61.2/-21.6) n=1* | - |
| Full | h10-13 | 57.1 (57.0/+0.0) n=1* p1 | 60.4 (56.3/-1.4) n=2* p2 | 63.0 (57.4/-4.7) n=2* p2 | 67.9 (58.0/-9.9) n=2* p2 | 81.7 (57.2/-24.5) n=1* p1 |
| Top 10 pooled | h1-3 | 42.6 (39.6/+3.0) n=1* | 39.3 (35.1/-4.2) n=1* | 63.1 (47.4/-15.7) n=1* | 54.3 (48.3/+6.0) n=1* | - |
| Top 10 pooled | h4-6 | 47.9 (46.1/+1.8) n=1* | 49.9 (41.4/-8.5) n=1* | 54.2 (47.6/-6.6) n=1* | 56.9 (55.7/+1.3) n=1* | - |
| Top 10 pooled | h7-9 | 55.8 (53.6/+2.2) n=1* | 55.2 (44.8/-10.4) n=1* | 55.4 (53.0/+2.4) n=1* | 78.9 (60.0/-19.0) n=1* | - |
| Top 10 pooled | h10-13 | 58.9 (56.5/+2.3) n=1* p1 | 60.7 (54.5/-1.0) n=2* p2 | 64.8 (55.6/-4.7) n=2* p2 | 64.8 (56.6/-8.2) n=2* p2 | 76.2 (54.1/-22.1) n=1* p1 |
| Client 18 WH177 | h1-3 | 47.5 (40.9/+6.6) n=1* | 45.3 (36.7/-8.6) n=1* | 109.5 (59.0/-50.6) n=1* | 79.3 (51.6/-27.7) n=1* | - |
| Client 18 WH177 | h4-6 | 45.7 (43.3/+2.4) n=1* | 49.3 (40.6/-8.8) n=1* | 47.9 (35.5/-12.4) n=1* | 44.6 (44.0/-0.6) n=1* | - |
| Client 18 WH177 | h7-9 | 55.3 (52.6/-2.7) n=1* | 45.3 (40.0/-5.3) n=1* | 47.4 (38.6/-8.9) n=1* | 107.2 (58.7/-48.5) n=1* | - |
| Client 18 WH177 | h10-13 | 58.3 (57.1/-1.2) n=1* p1 | 54.5 (48.8/+2.2) n=2* p2 | 59.3 (47.0/-12.3) n=2* p2 | 79.9 (57.5/-18.5) n=2* p2 | 113.5 (64.5/-49.0) n=1* p1 |
| Client 18 excl. WH177 | h1-3 | 68.6 (53.9/+14.7) n=1* | 54.4 (51.5/-2.9) n=1* | 99.1 (66.9/-32.2) n=1* | 119.6 (75.9/-43.7) n=1* | - |
| Client 18 excl. WH177 | h4-6 | 83.3 (70.8/+12.5) n=1* | 80.2 (61.7/-18.5) n=1* | 81.2 (75.7/-5.6) n=1* | 87.5 (69.8/-17.7) n=1* | - |
| Client 18 excl. WH177 | h7-9 | 94.3 (82.9/+11.4) n=1* | 72.6 (58.1/-14.6) n=1* | 96.7 (67.8/-28.8) n=1* | 133.9 (77.1/-56.8) n=1* | - |
| Client 18 excl. WH177 | h10-13 | 123.6 (97.2/+26.4) n=1* p1 | 109.8 (84.6/+25.3) n=2* p2 | 98.3 (83.2/-2.5) n=2* p2 | 111.1 (85.9/-25.2) n=2* p2 | 114.7 (76.8/-37.9) n=1* p1 |

### 5.5 Horizon bucket by target quarter (global GBM component alone, selection)

Cell format: slice VN1 (MAE/bias), n = origins, `*` = fewer than 3 origins, pK = K origins whose bucket crosses a quarter boundary. Slice VN1 is only comparable between slices.

| Scope | Bucket | 2021Q4 | 2022Q1 | 2022Q2 | 2022Q3 | 2022Q4 | 2023Q1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GBM alone, Full | h1-3 | 91.4 (58.8/-9.6) n=6 p1 | 45.8 (42.2/-1.8) n=8 p2 | 43.8 (39.7/-0.3) n=8 p2 | 50.9 (43.5/-2.5) n=8 p2 | 47.4 (45.6/-0.6) n=3 p1 | - |
| GBM alone, Full | h4-6 | 104.0 (63.6/-31.9) n=5 p1 | 54.2 (49.3/-2.7) n=8 p2 | 50.6 (45.3/-4.7) n=8 p2 | 59.2 (50.6/-5.7) n=8 p2 | 58.0 (54.5/-1.5) n=4 p1 | - |
| GBM alone, Full | h7-9 | 121.5 (70.5/-51.0) n=3 p1 | 66.6 (55.5/-8.3) n=8 p2 | 56.6 (50.4/-5.1) n=8 p2 | 61.8 (56.0/-1.7) n=8 p2 | 62.2 (57.1/-5.1) n=6 p1 | - |
| GBM alone, Full | h10-13 | 116.1 (68.4/-47.7) n=2* p2 | 77.2 (59.4/-13.8) n=9 p4 | 62.0 (55.1/-6.0) n=9 p4 | 66.5 (59.2/-5.5) n=9 p4 | 67.2 (60.7/-6.4) n=8 p3 | 79.8 (57.7/-22.2) n=1* p1 |

### 5.6 Q1 statistics (Full, blend)

G_q = slice VN1 of h10-13 minus h1-3 within quarter q (cells with at least 3 origins); S_b = range of the slice VN1 of bucket b across eligible quarters.

| Origins | G_q per quarter | G_q > 0 share | Median G_q | S_b per bucket | Median S_b |
| --- | ---: | ---: | ---: | ---: | ---: |
| all selection origins | 2022Q1: +29.9, 2022Q2: +19.1, 2022Q3: +15.6, 2022Q4: +22.3 | 100% | +20.7 | h1-3: 41.8 (5 q), h4-6: 50.8 (5 q), h7-9: 62.3 (5 q), h10-13: 16.7 (4 q) | 46.3 |
| origins 78 and later (robustness) | 2022Q1: +19.5, 2022Q2: +19.1, 2022Q3: +15.6, 2022Q4: +22.3 | 100% | +19.3 | h1-3: 8.1 (4 q), h4-6: 10.0 (4 q), h7-9: 9.7 (4 q), h10-13: 9.1 (4 q) | 9.4 |

Pre-registered verdict: horizon effect separable = yes (needs positive share at least 75 percent and median G_q at least 3.0); season effect dominant = yes (median S_b more than 2 times |median G_q|).

### 5.7 Zero-cell partition: Full, selection

Share of blend absolute error, contribution to MAE and to bias in pp of actual revenue (mean over origins; the five parts add up to Total; the overlay is a subset of the modelled parts).

| Part | Share of abs error | MAE contribution (pp) | Bias contribution (pp) |
| --- | ---: | ---: | ---: |
| not-launched | 9.6% | 5.10 | -2.31 |
| dormant or zero-scale | 0.4% | 0.20 | -0.19 |
| modelled actual-zero | 11.4% | 6.04 | +6.04 |
| modelled lump | 31.0% | 16.48 | -16.12 |
| modelled other | 47.6% | 25.29 | +4.41 |
| near-zero forecast overlay | 0.0% | 0.02 | -0.01 |
| Total | 100.0% | 53.10 | -8.17 |

Share of the modelled actual-zero absolute error that sits in cells with forecast at least 0.25 s: 97.0%.

### 5.7 Zero-cell partition: Other 45 clients, selection

Share of blend absolute error, contribution to MAE and to bias in pp of actual revenue (mean over origins; the five parts add up to Total; the overlay is a subset of the modelled parts).

| Part | Share of abs error | MAE contribution (pp) | Bias contribution (pp) |
| --- | ---: | ---: | ---: |
| not-launched | 6.3% | 3.29 | -3.29 |
| dormant or zero-scale | 0.4% | 0.22 | -0.21 |
| modelled actual-zero | 12.2% | 6.38 | +6.38 |
| modelled lump | 32.5% | 17.02 | -16.62 |
| modelled other | 48.6% | 25.49 | +3.81 |
| near-zero forecast overlay | 0.0% | 0.02 | -0.01 |
| Total | 100.0% | 52.40 | -9.92 |

Share of the modelled actual-zero absolute error that sits in cells with forecast at least 0.25 s: 97.0%.

### 5.7 Zero-cell partition: Full, old validation

Share of blend absolute error, contribution to MAE and to bias in pp of actual revenue (mean over origins; the five parts add up to Total; the overlay is a subset of the modelled parts).

| Part | Share of abs error | MAE contribution (pp) | Bias contribution (pp) |
| --- | ---: | ---: | ---: |
| not-launched | 10.0% | 5.15 | -2.34 |
| dormant or zero-scale | 0.3% | 0.16 | -0.15 |
| modelled actual-zero | 11.7% | 6.06 | +6.06 |
| modelled lump | 29.1% | 15.00 | -14.56 |
| modelled other | 48.9% | 25.27 | +5.35 |
| near-zero forecast overlay | 0.0% | 0.01 | +0.00 |
| Total | 100.0% | 51.63 | -5.65 |

Share of the modelled actual-zero absolute error that sits in cells with forecast at least 0.25 s: 96.7%.

### 5.7 Zero-cell partition: Other 45 clients, old validation

Share of blend absolute error, contribution to MAE and to bias in pp of actual revenue (mean over origins; the five parts add up to Total; the overlay is a subset of the modelled parts).

| Part | Share of abs error | MAE contribution (pp) | Bias contribution (pp) |
| --- | ---: | ---: | ---: |
| not-launched | 6.7% | 3.40 | -3.40 |
| dormant or zero-scale | 0.4% | 0.19 | -0.18 |
| modelled actual-zero | 12.9% | 6.54 | +6.54 |
| modelled lump | 31.3% | 15.92 | -15.41 |
| modelled other | 48.7% | 24.75 | +3.74 |
| near-zero forecast overlay | 0.0% | 0.01 | +0.00 |
| Total | 100.0% | 50.79 | -8.71 |

Share of the modelled actual-zero absolute error that sits in cells with forecast at least 0.25 s: 96.7%.

### 5.8 Zero-cell parts by horizon bucket (Full, blend)

Cell format: share of abs error / bias contribution in pp.

| Bucket | Split | Not-launched | Modelled actual-zero | Modelled lump | Near-zero forecast overlay |
| --- | ---: | ---: | ---: | ---: | ---: |
| h1-3 | selection | 3.1% / -0.68 | 10.8% / +4.62 | 28.6% / -11.86 | 0.0% / +0.00 |
| h1-3 | old validation | 3.2% / -1.34 | 11.6% / +4.90 | 26.2% / -10.85 | 0.0% / +0.00 |
| h4-6 | selection | 7.3% / -1.88 | 11.4% / +5.77 | 30.7% / -15.40 | 0.0% / -0.01 |
| h4-6 | old validation | 5.8% / -2.79 | 12.4% / +6.01 | 26.4% / -12.44 | 0.0% / +0.01 |
| h7-9 | selection | 10.1% / -2.48 | 11.7% / +6.54 | 30.8% / -16.77 | 0.0% / -0.01 |
| h7-9 | old validation | 10.9% / -1.53 | 10.9% / +5.90 | 32.5% / -16.92 | 0.0% / +0.00 |
| h10-13 | selection | 13.5% / -3.64 | 12.1% / +7.14 | 29.5% / -17.02 | 0.0% / -0.01 |
| h10-13 | old validation | 14.4% / -3.34 | 12.3% / +7.10 | 28.4% / -16.06 | 0.0% / +0.00 |

### 5.9 Zero-cell parts by target quarter (Full, blend, selection)

Cell format: share of abs error / bias contribution in pp; quarters with fewer than 3 origins are flagged in the n column of 5.3.

| Quarter | Origins | Not-launched | Modelled actual-zero | Modelled lump | Near-zero forecast overlay |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | 6 | 4.4% / -2.80 | 6.7% / +4.24 | 47.9% / -29.22 | 0.1% / -0.04 |
| 2022Q1 | 13 | 5.5% / -2.82 | 12.1% / +6.25 | 27.1% / -13.87 | 0.1% / -0.03 |
| 2022Q2 | 13 | 3.8% / -1.80 | 12.6% / +5.99 | 26.0% / -12.19 | 0.0% / +0.00 |
| 2022Q3 | 13 | 14.8% / -1.50 | 13.5% / +7.04 | 25.0% / -12.93 | 0.0% / +0.00 |
| 2022Q4 | 8 | 21.1% / -3.50 | 10.5% / +5.95 | 29.5% / -15.85 | 0.0% / -0.00 |
| 2023Q1 | 1 | 12.2% / -6.99 | 9.5% / +5.44 | 40.5% / -23.12 | 0.0% / +0.00 |

### 5.10 Zero-cell parts by horizon bucket and target quarter (Full, blend, selection)

Cell format: share of abs error in percent for not-launched / modelled actual-zero / modelled lump.

| Bucket | 2021Q4 | 2022Q1 | 2022Q2 | 2022Q3 | 2022Q4 | 2023Q1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| h1-3 | 3/7/40 (n=6) | 1/11/20 (n=8) | 1/12/24 (n=8) | 6/13/27 (n=8) | 4/12/24 (n=3) | - |
| h4-6 | 6/7/52 (n=5) | 2/13/21 (n=8) | 3/12/28 (n=8) | 16/13/26 (n=8) | 7/12/27 (n=4) | - |
| h7-9 | 8/5/63 (n=3) | 4/13/24 (n=8) | 4/13/28 (n=8) | 19/14/21 (n=8) | 16/10/34 (n=6) | - |
| h10-13 | 12/6/53 (n=2*) | 7/13/28 (n=9) | 5/12/28 (n=9) | 22/13/23 (n=9) | 22/10/34 (n=8) | 12/10/41 (n=1*) |

### 5.11 E9.7 mechanism check (selection, Clients other than 0)

| Statistic | Value |
| --- | ---: |
| (origin, client) pairs | 1235 |
| Spearman(a_c, realised not-launched revenue share) | 0.455 |
| Pairs with realised not-launched revenue above 0 | 1065 |
| Median ratio implied allowance / realised | 0.89 |
| Pooled ratio implied allowance / realised | 0.99 |

### 5.12 Common-quantile estimate tau* by scope and horizon bucket (selection, diagnostic only)

c = total actual over total forecast, tau_mean = share of forecast-bearing cells with actual at most the forecast, tau* = the same for c times the forecast. VN1 columns are slice VN1 before and after multiplying by c (in-sample scalar ceiling, not a deployable gain). Last column: share of origins with negative bias.

| Scope | Horizons | Forecast-bearing cells | c | tau_mean | tau* | VN1 before | VN1 with c | Origins with bias < 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | all h | 2927846 | 1.098 | 0.714 | 0.741 | 64.05 | 65.37 | 79% |
| Full | h1-3 | 668718 | 1.045 | 0.713 | 0.728 | 52.00 | 52.30 | 69% |
| Full | h4-6 | 672911 | 1.103 | 0.712 | 0.740 | 62.16 | 65.64 | 72% |
| Full | h7-9 | 676280 | 1.123 | 0.712 | 0.742 | 67.49 | 72.59 | 76% |
| Full | h10-13 | 909937 | 1.113 | 0.719 | 0.745 | 70.36 | 72.50 | 83% |
| Other 45 clients | all h | 2860886 | 1.125 | 0.714 | 0.746 | 64.94 | 66.28 | 86% |
| Other 45 clients | h1-3 | 658674 | 1.062 | 0.713 | 0.733 | 51.25 | 51.52 | 79% |
| Other 45 clients | h4-6 | 659608 | 1.125 | 0.711 | 0.745 | 61.51 | 65.20 | 79% |
| Other 45 clients | h7-9 | 659769 | 1.154 | 0.712 | 0.749 | 67.92 | 73.47 | 79% |
| Other 45 clients | h10-13 | 882835 | 1.151 | 0.718 | 0.752 | 72.14 | 73.78 | 86% |
| Top 10 pooled | all h | 1089879 | 1.092 | 0.666 | 0.702 | 63.89 | 64.96 | 79% |
| Top 10 pooled | h1-3 | 245427 | 1.048 | 0.663 | 0.686 | 52.52 | 53.03 | 72% |
| Top 10 pooled | h4-6 | 249324 | 1.104 | 0.661 | 0.703 | 62.84 | 66.60 | 66% |
| Top 10 pooled | h7-9 | 252562 | 1.115 | 0.665 | 0.705 | 67.41 | 72.33 | 69% |
| Top 10 pooled | h10-13 | 342566 | 1.098 | 0.674 | 0.706 | 70.09 | 71.51 | 69% |
| Client 18 | all h | 163179 | 1.261 | 0.742 | 0.794 | 75.89 | 80.55 | 86% |
| Client 18 | h1-3 | 37513 | 1.178 | 0.737 | 0.781 | 63.70 | 69.91 | 66% |
| Client 18 | h4-6 | 37597 | 1.260 | 0.738 | 0.792 | 71.46 | 84.67 | 79% |
| Client 18 | h7-9 | 37644 | 1.306 | 0.740 | 0.796 | 76.74 | 95.46 | 69% |
| Client 18 | h10-13 | 50425 | 1.290 | 0.750 | 0.800 | 79.76 | 90.89 | 72% |
| Client 14 | all h | 84300 | 1.003 | 0.616 | 0.617 | 109.58 | 109.72 | 55% |
| Client 14 | h1-3 | 19435 | 1.025 | 0.603 | 0.611 | 97.78 | 98.42 | 62% |
| Client 14 | h4-6 | 19443 | 1.026 | 0.608 | 0.616 | 108.49 | 109.48 | 59% |
| Client 14 | h7-9 | 19463 | 1.003 | 0.619 | 0.620 | 121.05 | 121.31 | 45% |
| Client 14 | h10-13 | 25959 | 0.970 | 0.629 | 0.620 | 134.71 | 132.43 | 48% |
| Client 22 | all h | 102250 | 1.070 | 0.598 | 0.634 | 56.71 | 58.64 | 59% |
| Client 22 | h1-3 | 23559 | 1.026 | 0.603 | 0.620 | 35.24 | 35.47 | 55% |
| Client 22 | h4-6 | 23585 | 1.056 | 0.601 | 0.633 | 52.74 | 54.50 | 55% |
| Client 22 | h7-9 | 23609 | 1.095 | 0.592 | 0.636 | 64.79 | 68.81 | 55% |
| Client 22 | h10-13 | 31497 | 1.096 | 0.595 | 0.637 | 70.70 | 73.98 | 62% |
| Client 30 | all h | 55050 | 1.160 | 0.731 | 0.767 | 106.11 | 116.30 | 55% |
| Client 30 | h1-3 | 12607 | 1.173 | 0.699 | 0.747 | 79.90 | 87.34 | 66% |
| Client 30 | h4-6 | 12722 | 1.225 | 0.724 | 0.775 | 104.20 | 123.30 | 55% |
| Client 30 | h7-9 | 12688 | 1.197 | 0.738 | 0.779 | 118.65 | 137.97 | 59% |
| Client 30 | h10-13 | 17033 | 1.080 | 0.755 | 0.770 | 138.30 | 148.00 | 45% |
| Client 38 | all h | 18758 | 1.191 | 0.395 | 0.594 | 43.95 | 32.70 | 100% |
| Client 38 | h1-3 | 4328 | 1.055 | 0.485 | 0.576 | 26.86 | 25.15 | 76% |
| Client 38 | h4-6 | 4330 | 1.137 | 0.411 | 0.577 | 36.45 | 31.16 | 100% |
| Client 38 | h7-9 | 4328 | 1.223 | 0.371 | 0.571 | 48.24 | 36.60 | 97% |
| Client 38 | h10-13 | 5772 | 1.313 | 0.332 | 0.573 | 57.98 | 38.42 | 100% |
| Client 0 (labels not trusted) | all h | 66960 | 0.860 | 0.737 | 0.672 | 80.70 | 60.22 | 0% |
| Client 0 (labels not trusted) | h1-3 | 10044 | 0.787 | 0.751 | 0.656 | 94.52 | 61.52 | 0% |
| Client 0 (labels not trusted) | h4-6 | 13303 | 0.887 | 0.743 | 0.688 | 80.42 | 66.26 | 14% |
| Client 0 (labels not trusted) | h7-9 | 16511 | 0.872 | 0.727 | 0.668 | 81.91 | 65.26 | 11% |
| Client 0 (labels not trusted) | h10-13 | 27102 | 0.865 | 0.734 | 0.673 | 80.99 | 65.30 | 9% |

### 5.13 tau* per single horizon (Full, selection)

| h | c | tau_mean | tau* | Slice VN1 before | Slice VN1 with c |
| --- | ---: | ---: | ---: | ---: | ---: |
| h1 | 1.033 | 0.713 | 0.724 | 48.65 | 48.38 |
| h2 | 1.061 | 0.712 | 0.732 | 53.98 | 54.63 |
| h3 | 1.041 | 0.716 | 0.728 | 56.85 | 57.72 |
| h4 | 1.105 | 0.711 | 0.740 | 60.42 | 63.63 |
| h5 | 1.078 | 0.714 | 0.736 | 62.16 | 64.41 |
| h6 | 1.127 | 0.710 | 0.743 | 65.58 | 70.31 |
| h7 | 1.099 | 0.712 | 0.737 | 66.59 | 70.80 |
| h8 | 1.172 | 0.710 | 0.750 | 70.50 | 77.07 |
| h9 | 1.096 | 0.715 | 0.739 | 68.40 | 72.20 |
| h10 | 1.142 | 0.717 | 0.750 | 71.85 | 75.22 |
| h11 | 1.089 | 0.719 | 0.740 | 69.43 | 72.13 |
| h12 | 1.104 | 0.720 | 0.744 | 73.27 | 74.42 |
| h13 | 1.119 | 0.719 | 0.746 | 70.44 | 72.45 |

Horizon-specific scalar applied to all 13 horizons: 13-week full VN1 65.39 against the control 64.05 (in-sample on selection, an upper bound for any scalar).

### 5.14 Zero-actual share by demand class (selection, blend)

pi0 = share of forecast-bearing modelled cells with actual revenue 0.

| Class | Forecast-bearing cells | pi0 | Share of selection abs error |
| --- | ---: | ---: | ---: |
| smooth | 438074 | 0.108 | 28.1% |
| erratic | 349414 | 0.153 | 23.1% |
| intermittent | 740922 | 0.714 | 6.9% |
| lumpy | 455884 | 0.525 | 10.1% |
| new | 636008 | 0.525 | 21.3% |
| no price | 780 | 0.785 | 0.0% |

Full tau* = 0.741; classes with pi0 at least tau*: no price, carrying 0.0% of absolute error.

### 5.15 Stale training rows (selection origins)

Feature age = origin minus the origin of the newest training example; target age = origin minus its target week. Cells show the mean (min-max) over the 29 origins. Control rule: grid origins at most o - 13; E9.1 rule: grid origins t at most o - 1 with t + h - 1 at most o - 1.

| h | Control feature age | Control target age | E9.1 feature age | E9.1 target age |
| --- | ---: | ---: | ---: | ---: |
| h1 | 14.0 (13-15) | 14.0 | 2.0 (1-3) | 2.0 |
| h2 | 14.0 (13-15) | 13.0 | 3.0 (2-4) | 2.0 |
| h3 | 14.0 (13-15) | 12.0 | 4.0 (3-5) | 2.0 |
| h4 | 14.0 (13-15) | 11.0 | 5.0 (4-6) | 2.0 |
| h5 | 14.0 (13-15) | 10.0 | 6.0 (5-7) | 2.0 |
| h6 | 14.0 (13-15) | 9.0 | 7.0 (6-8) | 2.0 |
| h7 | 14.0 (13-15) | 8.0 | 8.0 (7-9) | 2.0 |
| h8 | 14.0 (13-15) | 7.0 | 9.0 (8-10) | 2.0 |
| h9 | 14.0 (13-15) | 6.0 | 10.0 (9-11) | 2.0 |
| h10 | 14.0 (13-15) | 5.0 | 11.0 (10-12) | 2.0 |
| h11 | 14.0 (13-15) | 4.0 | 12.0 (11-13) | 2.0 |
| h12 | 14.0 (13-15) | 3.0 | 13.0 (12-14) | 2.0 |
| h13 | 14.0 (13-15) | 2.0 | 14.0 (13-15) | 2.0 |

Rebuilt model row index matches the cached E7.1 index on 28 of 28 cached training origins.

| Origin | Control rows before cap | E9.1 extra rows before cap | Extra / control | Extra rows as share of the 1.2M cap after capping |
| --- | ---: | ---: | ---: | ---: |
| 66 | 525,447 | 166,530 | 31.7% | all kept |
| 68 | 595,985 | 147,914 | 24.8% | all kept |
| 70 | 667,589 | 129,287 | 19.4% | all kept |
| 72 | 667,589 | 177,729 | 26.6% | all kept |
| 74 | 741,377 | 160,075 | 21.6% | all kept |
| 76 | 818,467 | 140,385 | 17.2% | all kept |
| 78 | 818,467 | 192,867 | 23.6% | all kept |
| 79 | 898,209 | 146,409 | 16.3% | all kept |
| 81 | 898,209 | 200,709 | 22.3% | all kept |
| 83 | 982,462 | 178,491 | 18.2% | all kept |
| 85 | 1,069,354 | 154,355 | 14.4% | 12.6% |
| 87 | 1,069,354 | 210,945 | 19.7% | 16.5% |
| 89 | 1,159,600 | 184,847 | 15.9% | 13.7% |
| 91 | 1,251,159 | 157,858 | 12.6% | 11.2% |
| 92 | 1,251,159 | 186,782 | 14.9% | 13.0% |
| 94 | 1,343,563 | 159,726 | 11.9% | 10.6% |
| 96 | 1,343,563 | 218,358 | 16.3% | 14.0% |
| 98 | 1,437,189 | 191,458 | 13.3% | 11.8% |
| 100 | 1,531,439 | 164,496 | 10.7% | 9.7% |
| 102 | 1,531,439 | 225,048 | 14.7% | 12.8% |
| 104 | 1,627,171 | 198,192 | 12.2% | 10.9% |
| 105 | 1,627,171 | 228,948 | 14.1% | 12.3% |
| 107 | 1,724,671 | 201,352 | 11.7% | 10.5% |
| 109 | 1,824,095 | 172,366 | 9.4% | 8.6% |
| 111 | 1,824,095 | 235,542 | 12.9% | 11.4% |
| 113 | 1,925,027 | 206,188 | 10.7% | 9.7% |
| 115 | 2,026,999 | 176,263 | 8.7% | 8.0% |
| 117 | 2,026,999 | 240,855 | 11.9% | 10.6% |
| 118 | 2,130,297 | 178,264 | 8.4% | 7.7% |

Blend bias at h1-6 (Full, selection): -6.19 pp on average, negative at 83% of origins.

Descriptive extra (not part of the verdict): using only origins 78 and later, the h1-6 bias is -3.19 pp on average, negative at 83% of origins.

### 5.16 Pre-registered threshold checks (Full scope, blend)

| Experiment | Check | Result |
| --- | --- | ---: |
| E9.2 | a zero-actual error share at least 10% (both splits) | pass |
| E9.2 | b at least 40% of that error at forecast at least 0.25 s (both splits) | pass |
| E9.2 | c near-zero forecast cells carry at least 1% of abs error (both splits) | fail |
| E9.6 | a zero-actual error share at least 10% (both splits) | pass |
| E9.6 | b Full tau* at least 0.55 | pass |
| E9.6 | c a demand class with pi0 at least Full tau* carrying at least 5% of abs error | fail |
| E9.7 | a not-launched cells carry at least 5% of abs error (both splits) | pass |
| E9.7 | b not-launched bias contribution at most -1.0 pp (both splits) | pass |
| E9.7 | c Spearman at least 0.5 and median ratio between 0.5 and 2 | fail |
| E9.6 | tau* within 0.05 of 0.50 (redundancy rule; pass here means redundant) | fail |
| E9.1 | Q4: h1-6 bias negative on average and at 60% of origins or more | pass |

Robustness on Other 45 clients (not part of the verdict): selection: zero-actual share 12.2%, material share 97.0%, near-zero share 0.0%, not-launched share 6.3% and bias -3.29 pp; old validation: zero-actual share 12.9%, material share 96.7%, near-zero share 0.0%, not-launched share 6.7% and bias -3.40 pp.

## 6. Ranked conclusions

Verification level: tested (the script ran on the saved forecasts and reproduced the control exactly); every verdict below uses only the thresholds of sections 2 and 3.
Confirmation and old-test labels, forecasts and errors were never loaded.

### 6.1 Q1: horizon effect versus calendar-quarter effect

- Pre-registered verdict, all selection origins: the horizon effect is separable (G_q positive in 4 of 4 eligible quarters, median +20.7 pp slice VN1) and the season effect is also dominant (median S_b 46.3 pp, more than 2 times 20.7).
- The season dominance comes entirely from the 2021Q4 target quarter, which is built from the earliest origins (66 to 76, smallest training sets) and has a bias of -40 to -50 pp at h5 and beyond.
- Robustness with origins 78 and later: the quarter spread inside a bucket falls to 8 to 10 pp, while the horizon gap stays at +15.6 to +22.3 pp in every 2022 quarter.
  So once the first holiday season is removed, horizon dominates calendar quarter, which supports a data-recency lever (E9.1) rather than a season lever.
- Season and training size are confounded in 2021Q4 and cannot be separated with this selection set (stated limit).
- The signed bias grows more negative with horizon in every quarter with enough origins (for example h1-3 near zero and h10-13 about -5 to -11 pp in 2022), and Client 14 flips to a large positive bias at long horizons in 2022Q3 and 2022Q4 (+26.5 and +71.6 pp at h10-13), which is level drift after the origin, not a horizon effect.
- Client 18 (and WH177 inside it) has a negative bias that grows with horizon in 2022Q3 and 2022Q4 (-18.5 and -26.5 pp at h10-13 for Client 18), so for Client 18 horizon and holiday season act together.

### 6.2 Q2 and Q3: E9.2, E9.6 and E9.7

| Experiment | Pre-registered checks | Outcome | Reading |
| --- | --- | --- | --- |
| E9.2 hurdle | a pass (11.4% and 11.7% of abs error), b pass (97% of that error is on cells forecast at least 0.25 s), c fail (near-zero forecast cells carry 0.0% of abs error) | Check c fails | Under the literal rule "all checks hold" it does not qualify; under the plan rule written for exactly this case (bound reduced, priority kept) it stays a candidate with a reduced bound. The plan rule is used here because it is the stated consequence of check c. |
| E9.7 cold-start allowance | a pass (9.6% and 10.0% of abs error), b pass (-2.31 and -2.34 pp bias), c fail (Spearman 0.455 below 0.5, although the median ratio 0.89 and pooled ratio 0.99 are inside the band) | Check c fails narrowly | Not worth running under the pre-registered rule; the allowance is well calibrated in aggregate but the ranking of clients by trailing new-series share is only moderately predictive. |
| E9.6 common-quantile layer | a pass, b pass (tau* 0.741), c fail (no demand class has a zero-actual share at least tau*; intermittent is 0.714, lumpy and new 0.525) | Check c fails | Not worth running: no class has enough zero mass for the quantile rule to set a forecast to exactly zero, which is the only route to lower MAE at an unchanged total. |

Ranking by evidence for running (best first):
1. E9.2: the zero-actual over-forecast is real (+6.0 pp bias, 11.4% of error, 97% of it on cells with material forecast), and no other tested lever targets it; its risk is that the older hurdle gain was a level lift, and the pooled scalar ceiling below shows a level lift alone does not help (G6 guards this).
2. E9.7: mechanism is sound in aggregate (pooled ratio 0.99) and the not-launched bias is -2.3 pp, but the pre-registered mechanism check fails narrowly and the allowance would add error on the receiving series.
3. E9.6: fails the structural precondition; drop unless E9.2 shows zero mass is exploitable.

Further reading of the tables:
- tau* for Full is 0.741 against tau_mean 0.714, but both are driven by the point mass at zero (more than 70 percent of forecast-bearing cells are at or below the forecast), so the threshold b passes mechanically and carries little information on its own.
- The pooled scalar c is 1.098 (1.045 at h1-3, 1.12 at h7-9), yet applying c per horizon lifts selection full VN1 from 64.05 to 65.39, because the origin-level bias changes sign (79 percent of origins have a negative bias and the rest a positive one, so one pooled factor over-corrects the latter).
  This is a scalar ceiling that is worse than the control, which reinforces the plan decision not to add scalars.
- Client 38 is the only scope whose bias is negative at every origin (100 percent), and Client 14 is balanced (45 to 62 percent negative), consistent with the drift reading.
- Zero-cell shares are stable across horizon buckets for actual-zero cells (10.8 to 12.1 percent) and rise with horizon for not-launched cells (3.1 to 13.5 percent) and in 2022Q3 and 2022Q4 (14.8 and 21.1 percent), so E9.7 matters mainly at long horizons and in late 2022.

### 6.3 Q4: E9.1 mechanism and stale rows

- The control uses training examples whose features are 13 to 15 weeks old for every horizon; the E9.1 rule lowers this to 1 to 3 weeks at h1 and to h to h + 2 weeks in general (target age about 2 weeks for all h).
- E9.1 would add 8 to 32 percent more rows per origin before the cap (about 130 to 240 thousand rows); the 1.2 million row cap is not binding up to origin 83 and binds from origin 85 onward.
- The blend bias at h1-6 is negative on average (-6.19 pp, 83 percent of origins negative; -3.19 pp with origins 78 and later), so the pre-registered mechanism check of E9.1 can be satisfied: the Q4 check passes.
  Most of the h1-6 bias is concentrated in the 2021Q4 target quarter, so a bias reduction there would reflect small-sample early origins as much as drift; E9.1 must therefore be read on the leave-one-year-of-origins check G4.

### 6.4 Data units

- One row of a saved forecast array is one series (client, warehouse, product) and each of the 13 columns is a horizon h from the origin; the long table has one row per series and week with `revenue` as the target.
- One real record: series 18_177_10125, origin 100, h1 (week 2022-06-06): blend forecast 4546.83, GBM 4510.24, actual 4770.61.
