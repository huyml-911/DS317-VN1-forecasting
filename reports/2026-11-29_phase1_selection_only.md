# Phase 1 Signal EDA Redo: Selection Origins Only (2026-11-29)

Status: pre-registration written before the first run of `scripts/eda_phase1_selection_only.py`.
Results are appended below the pre-registration section after the run.

## Why this redo exists

The earlier Phase 1 run (`scripts/eda_phase1_signals.py`) read old test and new confirmation origins while choosing tests and gates.
Its gate decisions are therefore superseded.
This redo is blind to holdout data.
The script loads only the 29 selection origins (origins 66 to 118) and truncates the long table to weeks 0 to 130.
Week 130 is the last target week of origin 118, so no holdout label is ever loaded.
Old validation origins (79, 92, 105, 118) are a subset of selection and are not independent evidence.
Selection targets overlap in time (origin spacing is about 2 weeks, horizon 13 weeks), so origin-level counts overstate independence.
To control for this, replication is checked on the independent-target subset I5 = {66, 79, 92, 105, 118}, whose 13-week target windows do not overlap.

## Pre-registered protocol (fixed before any result was seen)

Scopes: WH177 (Client 18, warehouse 177), C18_exWH177 (Client 18 other warehouses), C14 (Client 14).
Forecast under test: saved group-blend forecast reconstructed from the synchronized package weights, 13 weekly horizons per series.
Cells: one series by one forecast week, valid only when the week is not in a flat period and the series level scale is positive.
Jump label: actual revenue greater than 0 and at least 2 times the mean of the 13 weeks before the origin.

### Signals (all computed from history before the origin)

- Lag/trend controls (already in the GBM, cannot unlock a new feature): `ref_lag1_ratio`, `ref_trend_13_52`, `ref_peak_52w_ago`.
- Order-cycle family (new): `weeks_since_peak`, `cycle_phase` (closeness of weeks since last peak to the series median inter-peak gap), `cycle_phase_regular` (same, only for series with gap CV at most 0.5).
- Co-movement family (new): `sibling_jump4` (share of other series of the same product that peaked in the last 4 weeks), `warehouse_breadth4` (share of series in the same warehouse that peaked in the last 4 weeks).
- Peak definition: revenue above 0 and at least 2 times the mean of the 13 preceding weeks.
- Origin-level aggregate signals (scope totals): `agg_trend_13_52`, `agg_mom_4_13`, `agg_lag1_ratio`, `agg_yoy_13`, `active_ratio_13_vs_prev13`, `breadth_jump4`.

### Test T1: within-blend-decile AUC (cAUC)

Per origin, cells are split into deciles of blend forecast divided by series scale.
cAUC is the pair-weighted mean of the AUC (signal ranks jump cells) inside deciles.
Pass T1 when all hold:
- at least 20 of 29 origins have a finite cAUC;
- absolute value of the mean cAUC minus 0.5 is at least 0.03;
- at least 70% of finite origins have the same sign as the mean;
- at least 4 of the finite I5 origins have the same sign as the mean (and at least 4 I5 origins are finite).

### Test T2: tercile signed-error spread

Per origin, cells are ranked by the signal and split into terciles.
Spread is (sum of signed error of the top tercile minus the bottom tercile) divided by scope revenue, in pp (signed error is forecast minus actual).
Pass T2 when all hold:
- absolute mean spread over origins is at least 2.0 pp;
- at least 70% of origins have the same sign as the mean;
- at least 4 of 5 I5 origins have the same sign as the mean.

### Cell-level signal verdict

A signal "has beyond-blend information" when T1 and T2 both pass and they are coherent.
Coherent means sign(mean cAUC - 0.5) = -sign(mean spread), because a signal that finds jumps the blend misses must coincide with under-forecast (negative signed error) in its high tercile.
Seven signals are tested in each of three scopes (21 tests), with no multiplicity correction.
A single pass in a scope is therefore weak evidence and is reported as such.

### Origin-level test (aggregate signals versus scope blend bias%)

Pass when all hold:
- absolute Spearman rho across 29 origins is at least 0.40;
- circular-shift permutation p-value is below 0.05 (all 28 nonzero shifts of the signal against the bias series, p = (1 + count of shifts with absolute rho at least observed) / 29);
- rho has the same sign in the first 14 and last 15 origins.

Origin-level passes count for E1.1 (they would anticipate bias) and are informational for E1.2 and E1.3.

### Level-forecast comparison (informational for E2.3 and E2.4)

Level forecasts: median13, mean13, mean52 (all constant over the horizon) and seasonal52 (same weeks last year).
A level forecast "beats the blend" in a scope when the mean origin VN1 gap (blend minus level) is at least 1.0 pp and the level has lower VN1 in at least 18 of 29 origins.
This comparison does not alter the gates below.

### Gates

- E1.1: WH177 is "forecastable" only if at least one signal (any family, cell-level or origin-level) passes its verdict in scope WH177.
  Otherwise the verdict is "noise beyond a level" and E2.4 is unlocked.
- E1.2: E2.2 is unlocked only if at least one new-family cell-level signal has beyond-blend information in C18_exWH177.
  The unlocked feature family is the passing signal(s).
  Otherwise E2.2 stays blocked.
- E1.3: E2.1 is unlocked only if at least one new-family cell-level signal has beyond-blend information in C14.
  Otherwise E2.3 is unlocked.
- If a test is later found flawed, it is reported as flawed and is not replaced in this run.

### Descriptive outputs (no gate)

Level forecast table, quarterly MAE and VN1 for blend, median13 and mean13 (actual-revenue weights within origin and quarter, VN1 = quarterly MAE + absolute quarterly signed bias, averaged over origins, origin counts, flag below 3 origins, partial horizons marked), error decomposition by horizon bucket, Client 18 non-WH177 warehouse error shares, inter-peak gap distribution, peak hazard by weeks since last peak, and jump autocorrelation (weeks 13 to 130 history).

## Compliance with the no-leakage rule

- The script hardcodes the 29 selection origins and opens only `o66.npz` to `o118.npz`.
- The long table is truncated to weeks 0 to 130 right after loading, so no confirmation or old-test label enters memory.
- No result from the superseded run was read: `reports/2026-11-29_phase1_signal_eda.md`, `reports/phase1_signal_eda_2026-11-29/`, its log, and the Phase 1 result sections of the plan files were not opened.
- All tests and thresholds above were written before the first run.
- One implementation bug was fixed after the first run and before any result table was seen: `tercile_spread` returned 0 instead of NaN for constant signals.
  The fix restores the intended behavior (NaN) and does not change any test or threshold.
- Old validation origins are a subset of selection, so they are not independent evidence.
  Replication was therefore judged on the non-overlapping subset I5.
- Reproducibility: `python scripts/eda_phase1_selection_only.py` from the project root with Git Bash.
  Terminal output is saved in `reports/phase1_selection_only_2026-11-29/terminal_output.txt` and all tables in the same folder as CSV.
- This is read-only EDA: nothing was trained and no forecast or data file was changed.

## Data units

- Source long table: one row is one series (client, warehouse, product) in one week, with columns `unique_id`, `client`, `warehouse`, `product`, `week` (date), `revenue` (float), `is_flat_period` (bool).
- Forecast files `oNN.npz`: one row is one series by 13 forecast weeks, with arrays `gbm`, `chronos2`, `naive`, `tsb`, `group`, `actual`, `valid`.
- Cell table `cell_signals.csv`: one row is one origin by scope by signal.
- Series counts: WH177 169, Client 18 excluding WH177 413, Client 14 277.

## Results (selection origins only, 29 origins)

### Blend versus level forecasts (VN1 %, bias % in brackets, mean over 29 origins)

| Forecast | WH177 | C18 excl. WH177 | C14 |
| --- | ---: | ---: | ---: |
| Blend | 72.40 (-18.04) | 94.68 (-13.88) | 109.58 (+3.96) |
| median13 | 80.94 (-17.54) | 101.19 (-23.16) | 105.69 (-11.57) |
| mean13 | 94.05 (-0.23) | 104.14 (-4.33) | 111.78 (+7.88) |
| mean52 | 81.74 (-5.14) | 100.62 (-0.95) | 112.75 (-4.89) |
| seasonal52 | 100.41 (-11.41) | 147.85 (+6.42) | 130.59 (-18.76) |

- No level forecast meets the pre-registered "beats the blend" rule in any scope.
- median13 comes closest for Client 14: gap +3.89 pp, but it wins in only 10 of 29 origins and has bias -11.57 versus +3.96 for the blend.
- On WH177 the blend is 8.5 pp better than median13, so a shrink toward median13 has no support on selection.
- Blend bias by half of the origin list (first 14 versus last 15): WH177 -15.5 then -20.4, C18 excluding WH177 -3.2 then -23.8, C14 -16.7 then +23.2.
  Selection covers 2021 to early 2023 targets only, so a later bias flip cannot be observed here.

### Cell-level signals (T1 and T2, coherent required)

- 21 tests were run (7 signals by 3 scopes, of which `ref_peak_52w_ago` and `warehouse_breadth4` are degenerate and carry no information).
- No signal passed both T1 and T2 coherently in any scope.
- WH177: T1 passed for `ref_lag1_ratio` and `weeks_since_peak`, T2 passed only for `ref_trend_13_52`, never both.
- C18 excluding WH177: T2 passed for `weeks_since_peak` (mean spread -4.3 pp, 5 of 5 I5 origins) but T1 failed (cAUC 0.43, only 3 of 5 I5 origins agreeing), so it is not a beyond-blend signal under the fixed rule.
- Client 14: T1 passed only for `ref_lag1_ratio` (a GBM control feature, and cAUC 0.459 is below 0.5), T2 never passed.
- Raw AUCs for `weeks_since_peak` are far below 0.5 in WH177 (0.32) and C18 excluding WH177 (0.33), which only restates that recent peaks predict peaks.
  Within blend deciles the effect shrinks to 0.42 to 0.43, so the blend already captures much of it.

### Origin-level aggregate signals versus blend bias

- One pass: WH177 `agg_trend_13_52`, rho +0.79, circular-shift p 0.034, same sign in both halves (+0.53, +0.48).
- No pass for C18 excluding WH177 (best `agg_trend_13_52`, rho +0.69, p 0.138) or Client 14 (best `active_ratio_13_vs_prev13`, rho -0.62, p 0.276, sign flips between halves).
- Caveats for this single pass: 18 origin-level tests were run without correction, the minimum possible permutation p with 28 shifts is 0.034, and origin spacing of 2 weeks with a 13-week horizon makes origins strongly dependent.
  The direction means that when the WH177 13-week level has risen relative to the 52-week level, the blend under-forecasts less.
  This is a level-tracking signal, not an order-cycle or co-movement signal.

### Quarterly MAE and VN1 by target calendar quarter (selection origins)

Weights are actual revenue within origin and quarter; VN1 is quarterly MAE plus absolute quarterly signed bias; averaged over origins.
`Partial` counts origins whose horizon covers only part of the quarter.
Quarters with fewer than 3 origins are flagged.

| Scope | Quarter | Origins | Partial | Blend MAE | Blend VN1 | median13 VN1 | mean13 VN1 | Flag |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| WH177 | 2021Q4 | 6 | 6 | 62.47 | 112.23 | 126.02 | 112.76 | |
| WH177 | 2022Q1 | 13 | 12 | 52.81 | 72.06 | 77.25 | 104.55 | |
| WH177 | 2022Q2 | 13 | 12 | 45.70 | 54.69 | 61.25 | 97.36 | |
| WH177 | 2022Q3 | 13 | 12 | 44.92 | 66.83 | 65.32 | 75.36 | |
| WH177 | 2022Q4 | 8 | 7 | 55.03 | 78.19 | 94.07 | 89.07 | |
| WH177 | 2023Q1 | 1 | 1 | 64.51 | 113.51 | 117.07 | 103.28 | fewer than 3 origins |
| C18 excl. WH177 | 2021Q4 | 6 | 6 | 77.23 | 125.25 | 128.34 | 110.29 | |
| C18 excl. WH177 | 2022Q1 | 13 | 12 | 75.83 | 92.59 | 97.95 | 114.02 | |
| C18 excl. WH177 | 2022Q2 | 13 | 12 | 68.16 | 80.70 | 81.99 | 112.73 | |
| C18 excl. WH177 | 2022Q3 | 13 | 12 | 68.60 | 88.89 | 91.58 | 87.95 | |
| C18 excl. WH177 | 2022Q4 | 8 | 7 | 76.61 | 112.06 | 127.47 | 114.16 | |
| C18 excl. WH177 | 2023Q1 | 1 | 1 | 76.81 | 114.71 | 126.91 | 107.74 | fewer than 3 origins |
| C14 | 2021Q4 | 6 | 6 | 77.36 | 99.27 | 88.52 | 88.29 | |
| C14 | 2022Q1 | 13 | 12 | 65.32 | 83.49 | 92.58 | 78.18 | |
| C14 | 2022Q2 | 13 | 12 | 67.64 | 89.20 | 98.24 | 86.68 | |
| C14 | 2022Q3 | 13 | 12 | 97.93 | 119.88 | 112.43 | 131.52 | |
| C14 | 2022Q4 | 8 | 7 | 128.68 | 180.86 | 144.93 | 194.71 | |
| C14 | 2023Q1 | 1 | 1 | 101.67 | 115.94 | 115.41 | 113.68 | fewer than 3 origins |

Almost every origin-quarter is a partial horizon because 13-week horizons rarely align with calendar quarters.
Client 14 error rises sharply in 2022Q3 and 2022Q4 (blend VN1 119.9 and 180.9), and median13 is better there than the blend (112.4 and 144.9).

### Error decomposition by horizon bucket (percent of actual revenue in the bucket)

| Scope | Bucket | MAE % | Signed % | Zero-actual part | Jump part | Other part |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| WH177 | H1 | 41.93 | -15.44 | 1.16 | 17.52 | 23.25 |
| WH177 | H10-13 | 56.50 | -23.16 | 3.72 | 28.15 | 24.63 |
| C18 excl. WH177 | H1 | 59.69 | -16.93 | 5.88 | 27.92 | 25.89 |
| C18 excl. WH177 | H10-13 | 78.30 | -19.21 | 14.02 | 38.85 | 25.43 |
| C14 | H1 | 69.79 | -3.16 | 16.79 | 23.38 | 29.63 |
| C14 | H10-13 | 90.05 | +3.08 | 28.82 | 32.43 | 28.80 |

Client 14 H1 MAE is 69.8 percent on selection, with 16.8 points coming from weeks where the actual is zero.
Client 18 excluding WH177 is concentrated in warehouses 65 (59 percent of revenue, 58 percent of absolute error) and 51 (26 percent and 26 percent), both with bias near -17 to -19 percent.

### Order cycle and jump autocorrelation (history weeks 13 to 130)

- Median inter-peak gap of a series: WH177 1 week, C18 excluding WH177 2 weeks, Client 14 3 weeks.
- Share of series with regular gaps (CV at most 0.5): WH177 12.4%, C18 excluding WH177 16.9%, Client 14 6.0%.
  Client 14 therefore shows no regular order cycle.
- Peak probability lift one week after a peak: WH177 3.96, C18 excluding WH177 3.13, Client 14 1.50, decaying to about 1 by lag 8.
  This is short-term clustering of peaks, not a periodic cycle, and no lift appears at lags 13 or 26 for any scope (0.44 to 1.04).

## Gate verdicts (pre-registered rules applied as written)

| Experiment | Rule outcome | Verdict | Phase 2 consequence |
| --- | --- | --- | --- |
| E1.1 WH177 | One origin-level signal passed (`agg_trend_13_52`), no cell-level signal passed | "Forecastable" by the written rule, weakly | E2.4 is not unlocked by the gate |
| E1.2 C18 excluding WH177 | No new-family cell-level signal passed | No signal | E2.2 stays blocked |
| E1.3 Client 14 | No new-family cell-level signal passed | No signal | E2.1 stays blocked, E2.3 is unlocked |

Notes on the verdicts:
- E1.1 is decided by the single origin-level pass.
  It is weak evidence: uncorrected for 18 tests, minimum possible p of 0.034, strongly dependent origins.
  It is reported as the rule outcome, and the test is not replaced.
- Independent of the gate, the level-forecast table gives no selection support for E2.4: median13 is 8.5 pp worse than the blend on WH177.
  Running E2.4 would need a new pre-registered justification and is not unlocked here.
- The E2.2 candidate `weeks_since_peak` failed T1 (not beyond the blend) even though its T2 spread was consistent in sign.
  This is a near miss, not a pass, and the rule was fixed in advance.
- E2.3 (shrink Client 14 toward median13) is unlocked by the absence of a signal.
  Selection numbers for its premise are mixed: median13 is 3.9 pp better on VN1 but wins in only 10 of 29 origins and flips the bias from +3.96 to -11.57.
- Flawed or weak parts of the tests, reported and not replaced: the origin-level permutation test has a coarse p floor, `ref_peak_52w_ago` and `warehouse_breadth4` are degenerate in these scopes, and the 2023Q1 quarter has a single origin.
- All findings come from selection data only and are not confirmed on any holdout.
  Any later Phase 2 run must still pass its own holdout gate G.
