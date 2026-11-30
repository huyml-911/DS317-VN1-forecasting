# E12.0 Is the Client 0 underfit a label artifact? (read-only diagnostic)

Date: 2026-11-30.
Script: `scripts/eda_e12_0_client0_label_artifact.py` (run from the project root with Git Bash and `.venv/Scripts/python.exe -I`).
The task was called E11.0 in the request and is named E12.0 here to avoid a clash with the deep learning experiment E11.
This is read-only EDA: no training, no change to data or forecasts, no Kaggle job.

## 0. Pre-registration (committed before any result of this diagnostic was computed)

### 0.1 Data scope and no-leakage rule

- Only the 29 selection origins (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117, 118) and the four old validation origins (79, 92, 105, 118, a subset of selection) are used.
- Target weeks are at most week index 130 (2023-01-02). Week index w is 2020-07-06 plus 7w days.
- The long table is filtered to weeks at most 130 at load time, through the bounded loader of `scripts/eda_train_error_analysis.py`.
- Saved forecast files are opened only for the 29 selection origins.
- Confirmation (22 origins) and old-test (2023) labels, forecasts and errors are never loaded, scored or printed.
- Reports and logs that quote confirmation, old-test or E6 numbers are not read.
- Inputs: `reports/2026-11-29_e4_0_client0_label_trust.md`, `reports/2026-11-29_underfit_top10_analysis.md`, `kaggle_underfit_top10/pulled/` (in-sample aggregates per origin o, training origin t and horizon h, produced by the existing Kaggle job), and the saved selection forecasts of the final group blend and of the plain GBM.
- Structural facts looked at before writing this section (counts of scored cells and scored actual revenue per target week, never forecast errors): the repository scoring mask `valid` already removes every cell flagged `is_flat_period`, so scored Client 0 actual revenue is exactly zero for every target week below 112 and positive from week 112.
  In flat target weeks the scored (valid) Client 0 cells are only series that are not yet active, and their actual revenue is zero.
  Consequence: flat-period error can enter a score only as forecast mass placed on zero-actual cells, and flat-period rows carry no denominator weight.
  The tests below are written with this in mind and were fixed before any error figure was computed.

### 0.2 Units

- Source file `raw/Phase 0 - Sales.csv`: one row is one series (Client, Warehouse, Product) with one float64 column per week of units sold.
- Long table `clean/vn1_long.parquet`: one row is one series-week, with columns `client`, `warehouse`, `product` (int64), `unique_id` (string), `week` (datetime, Monday), `sales` (int64 units), `price` (float64), `revenue` (float64, `sales x price`), `is_flat_period` (bool), `history_start_week` (datetime).
- Real Client 0 records (E4.0): `0_1_367`, week 2020-07-06, sales 7, revenue 76.30, `is_flat_period` True; the same series in week 2022-10-24 (index 120), sales 2, revenue 91.84, clean.
- Out-of-sample cell: one (series, target week) of one origin, 13 per series and origin.
- In-sample cell: one (series, target week t+h) of training origin t of the GBM fitted for origin o, with t+h at most o-1; the Kaggle aggregates are stored per (o, t, client, WH177 flag, h) as cell count, summed actual revenue, summed absolute error and summed signed error (forecast minus actual).
  Per-row fitted values are not saved; the aggregates are sufficient for this diagnostic because period is a function of t+h.

### 0.3 Definitions

- Flat boundary B: recomputed independently here from Client 0 sales of weeks at most 130 with the cleaner signature (week with at least 50 selling series and at least 50 percent of positive cells multiples of 7); expected B = 112 from E4.0.
- Period of a cell is decided by its target week: flat if target week < B, clean if target week >= B.
- Scoring uses the repository definitions: MAE is summed absolute error over summed actual revenue, bias is summed signed error (forecast minus actual) over the same actual revenue, VN1 is MAE plus absolute bias, all in percent, computed per origin (out-of-sample) or per (o, t) unit (in-sample) and then averaged over origins.
- Clean-only score: the same score with only cells whose target week is >= B, in numerator and denominator.
- Flat contribution (points): summed absolute (or signed) error of scored cells with target week < B divided by the origin's total scored actual revenue, times 100.
  MAE is the sum of the flat and clean contributions, and so is bias.
- Origin classes by target window o to o+12: fully flat if o+12 < B, mixed if o < B <= o+12, fully clean if o >= B.
- Quarters: calendar quarter of the target Monday, aggregated within origin, quarter and period, VN1 per origin-quarter-period, averaged over origins; origin counts shown, quarters or cells with fewer than 3 origins flagged with a star, partial horizons that cross a quarter boundary counted in brackets.
- Flagged cells: cells with `valid` False (flat-flagged).
  Their imputed actuals exist in the saved actual array, so forecast level can be compared with the imputed level there, outside the scoring mask.

### 0.4 Questions, tests and thresholds

Question 1 (is the high in-sample VN1 of Client 0 concentrated in flat-period rows).
Use the in-sample aggregates for Client 0, selection fits (29) and old validation fits (4), split by period of t+h.

- Evidence guard: the in-sample clean evidence is called sufficient only if at least 8 (o, t) units with positive clean actual revenue exist, coming from at least 3 distinct fits o.
  Otherwise the in-sample question is reported as insufficient.
- Reproduction check: the all-rows in-sample VN1 must reproduce 84.2 (selection) and 74.3 (old validation) of the underfit report within 0.1.
- Artifact signature (A_art): flat-period rows carry at least 50 percent of in-sample absolute error, and the clean-only in-sample VN1 is at most the full-panel in-sample VN1 plus 10 (full panel 44.2 selection, 44.8 old validation).
- Genuine underfit signature (A_gen): sufficient clean evidence, clean-only in-sample VN1 at least the full-panel in-sample VN1 plus 10, and clean-only in-sample bias at least +10.
- Out-of-sample counterpart: for the blend and the GBM, flat contamination of the Client 0 selection score is declared if the all-cells VN1 minus the clean-only VN1, averaged over the origins with positive scored actual revenue, is at least 5 points.

Question 2 (how many origins and clean weeks).
Pure counting, no threshold: origins per class for selection and old validation, number of clean target weeks at most 130, number of clean weeks that are history for the latest origin, number of origins with positive Client 0 scored actual revenue, number of non-overlapping 13-week blocks that fit in the clean weeks.

Question 3 (flat versus clean share of error and bias, and flat level versus forecasts).

- For the origins with positive scored Client 0 actual revenue, report the flat and clean contributions to MAE and to bias (points, and share of absolute error in revenue units pooled over origins), for the blend and for the GBM.
- Flat share rule: the selection error is called flat-period dominated if the pooled flat share of absolute error is at least 50 percent, and flat-relevant if it is at least 20 percent.
- Flat level check on flagged cells of Client 0 with target week < B: ratio of summed forecast to summed imputed actual revenue per origin, averaged over origins that have such cells, for the blend and the GBM; under-forecast if the ratio is below 0.8, over-forecast if above 1.25, otherwise close.
  Also report the share of imputed flat-period sales that are multiples of 7, from the long table filtered to weeks at most 130.
- Quarterly tables by target quarter and period with MAE, bias, VN1 (clean cells) and flat contribution, with origin counts and star flags, for both protocols.

Question 4 (verdict and protocol), decided mechanically:

- (b) label artifact: A_art holds in-sample, and the out-of-sample flat contamination is declared, or the flat share of out-of-sample absolute error is at least 50 percent.
- (a) genuine underfit by the GBM: A_gen holds in-sample, and the clean-only out-of-sample bias of the GBM (mean over the fully clean and mixed origins with clean cells) is at least +10, and flat contamination is not declared.
- (c) inconclusive otherwise, including the case where clean evidence is insufficient.
- Validatability on train: the weekly signed-error series of the blend in the 19 clean target weeks (pooled over the origins that target each week, as in the underfit report) gives a standard error; the minimum detectable level shift at 80 percent power and 5 percent two-sided level is 2.8 times that standard error, in VN1 points.
  A Client 0 branch is called validatable on train only if the detectable shift is at most 5 points and at least 2 non-overlapping 13-week clean blocks exist; otherwise it is not validatable on train and the least-bad protocol is described instead of run.
- The thresholds 50, 20, 10, 5, 8, 3, 0.8, 1.25, 2.8 and 5 are fixed here and are not changed after seeing results.

### 0.5 Verification level targeted

Tested for counts, splits and reproduction checks (the script runs end to end on selection data only).
Any statement about a Client 0 branch is inference from at most 19 clean weeks and cannot exceed partially verified.
