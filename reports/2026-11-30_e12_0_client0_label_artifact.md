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

## 1. Results (executed 2026-11-30, `scripts/eda_e12_0_client0_label_artifact.py`, selection origins and target weeks <= 130 only)

Machine-readable copy: `reports/2026-11-30_e12_0_client0_label_artifact.json`.
Thresholds and tests are exactly those of section 0 and were not changed after seeing results.
The script also runs one post-hoc descriptive table (forecast level versus the last flat level), marked as such, which changes no verdict.
Confirmation and old-test data were never loaded.

### 1.1 Answers

**Question 1: is the high in-sample VN1 of Client 0 concentrated in flat-period rows?**
No, and it cannot be, because of the scoring mask.
The all-rows in-sample VN1 reproduces the underfit report (84.17 selection, 74.30 old validation).
Scored flat-period in-sample rows number zero cells and carry 0.0 percent of absolute error, because the mask `valid` already removes every flagged cell and the other flat-week cells have zero actual revenue.
All of the 84.2 comes from clean target weeks 112 to 117, which is a window of only 4 units (o, t) from 3 fits (selection) and 2 units from 1 fit (old validation).
That is below the pre-registered sufficiency guard (8 units from 3 fits), so neither A_art nor A_gen can be declared.
Clean in-sample VN1 is 85.8 with bias +30.4 in 2022Q3 (4 units) and 62.4 with bias -12.7 in 2022Q4 (1 unit), so the sign of the in-sample bias is not even stable.
What the aggregates cannot show: how well the GBM fits the flat-labelled rows it was trained on, because those cells are dropped before aggregation.

**Question 2: how many origins and clean weeks?**

| Item | Selection (29) | Old validation (4) |
| --- | --- | --- |
| Fully flat (o + 12 < 112) | 18 | 2 (79, 92) |
| Mixed (some target weeks < 112) | 7 (100, 102, 104, 105, 107, 109, 111) | 1 (105) |
| Fully clean (all 13 target weeks >= 112) | 4 (113, 115, 117, 118) | 1 (118) |
| With positive scored Client 0 actual revenue | 11 | 2 |

- Clean target weeks available: 112 to 130 = 19 weeks, which holds exactly 1 non-overlapping 13-week block.
- Clean history before the latest origin (118): 6 weeks.
- Origins whose 13-week targets are all >= 112: 4 (selection) and 1 (old validation); their windows overlap heavily (113 to 118 share 8 to 11 target weeks).
- For the 18 fully flat selection origins and the 2 fully flat old validation origins (79, 92), Client 0 has no scored actual revenue, so its score is n/a there.

**Question 3: flat versus clean share of error and bias.**
Flat-period target weeks contribute 0.0 points to Client 0 MAE and to bias, and 0.0 percent of absolute error, for the blend and the GBM, in both protocols.
So all 11 (selection) and 2 (old validation) scored origins are measured on clean weeks only, and the all-cells and clean-only VN1 are identical (no flat contamination, difference 0.0 points).

| Protocol | Model | Scored origins | MAE | Bias | VN1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Old validation | Blend | 2 | 63.7 | +20.3 | 84.0 |
| Old validation | GBM | 2 | 66.0 | +24.2 | 90.1 |
| Selection | Blend | 11 | 62.2 | +18.5 | 80.7 |
| Selection | GBM | 11 | 61.7 | +18.4 | 80.1 |
| Selection, fully clean origins only | Blend | 4 | 63.8 | +12.7 | 76.6 |

- Bias is positive: the blend over-forecasts the clean weeks of Client 0 by 18.5 percent of revenue, which is the opposite of a classic underfit (a model that under-fits a level would be biased low).
- On the flagged flat cells (outside the scoring mask) the forecast level is close to the imputed level: forecast over imputed actual is 0.863 for the blend and 0.834 for the GBM (rule: under below 0.8, over above 1.25), with 97.5 percent of flagged cells forecast above zero.
- The flat-period level has the "multiple of 7" structure: 86.3 percent of positive flat-period sales cells are multiples of 7 against 10.2 percent in the clean period (E4.0 reports 92.7 percent on the rated artifact weeks only).
- Post-hoc (descriptive, not a test): the clean weekly revenue is 0.70 to 0.85 of the last flat level (weeks 104 to 111), while the blend forecasts 0.85 to 1.00 of that flat level in clean weeks, so the blend over-forecasts by 1.0 to 1.3 times the actual level, and still by 1.21 and 1.22 times for the fully clean origins 117 and 118.
  This pattern is consistent with the flat-period level being carried into the clean period through the history inputs, not with model capacity.

**Question 4: which hypothesis does train-side evidence support?**
Mechanical verdict by the pre-registered rule: (c) inconclusive.

| Test | Result |
| --- | --- |
| In-sample clean evidence sufficient (>= 8 units, >= 3 fits) | False (4 units, 3 fits) |
| A_art (flat rows >= 50% of IS abs error, clean IS VN1 <= panel + 10) | False (flat share 0.0%) |
| A_gen (clean IS VN1 >= panel + 10 and bias >= +10) | False (evidence insufficient) |
| Out-of-sample flat contamination (all minus clean VN1 >= 5 points) | False for blend and GBM (0.0) |
| GBM clean-only out-of-sample bias | +18.4 |
| Validatable on train (min detectable shift <= 5 points, >= 2 blocks) | False (22.1 points, 1 block) |

- Hypothesis (a), genuine underfit by the GBM, is not supported: the bias is positive (over-forecast), the in-sample evidence rests on 4 units, and the in-sample bias flips sign between 2022Q3 and 2022Q4.
- Hypothesis (b), flat rows inflating the score, is rejected for the scoring path: flat cells carry zero weight and zero forecast error in every score.
  A weaker form survives and is untested: the flat-labelled history may bias the level that the model carries into the clean weeks (post-hoc table below).
- The label-artifact question therefore moves from the scores to the inputs, and train cannot settle it.
- Least-bad protocol for any Client 0 branch (routing, level scalar, or a rule that ignores the flat history for Client 0 features):
  1. The smallest shift that 19 clean weeks can detect is 22 points (2.8 times the weekly standard error of 7.9 points, which is optimistic because adjacent weeks are correlated), against 5 points needed, with 1 independent block, so no Client 0 branch can be validated on train with power.
  2. Do not tune any threshold or scalar on train for Client 0; fix a single structural variant before the run (for example, Client 0 features computed from week 112 only, one factor), and require it not to hurt the other 45 clients on both splits as the train-side check (that part has power).
  3. Treat the Client 0 effect as a one-shot paired Before/After at the final comparison, pre-registered, scored once on both protocols, with Client 0 reported separately using labels from week 112 only.
  4. Alternative already on record: the E4.0 walk-forward (E4.1-WF) uses confirmation labels in its fits, so it is non-standard and confirmation-informed, and cannot pass the standard gate.
- What a Kaggle job would add (not run here): the in-sample fit of the GBM on the flat-labelled Client 0 rows it was trained on.
  Change `kaggle_underfit_top10/kernel/insample.py` so that, for `client == 0` only, the line `df = df[valid]` keeps flagged cells with a boolean `flat = ~valid` column, and aggregate `(o, t, h, flat)` for Client 0 (act, ae, err, n) into a new parquet.
  Keep the bundle (cut at week 130), seed 0, scikit-learn 1.8.0, the Poisson configuration and the 29 selection fits, so the refit reproduces the saved forecasts (check as in the underfit report); expect about 50 seconds per fit, about 25 minutes of CPU.
  Pre-register before the run: if the in-sample VN1 on flat-labelled Client 0 rows is at most the full-panel in-sample VN1 plus 10, the GBM fits the flat labels well and the clean-week over-forecast is a level carry-over, not capacity.
  The job uses no holdout data.

## 2. Verification level

Tested: the script ran end to end on selection data only, reproduced the in-sample VN1 of the underfit report (84.17 and 74.30), and recomputed B = 112 independently.
Partially verified: the conclusions rest on 19 clean target weeks, 4 fully clean selection origins and 4 in-sample units, so every statement about a Client 0 branch is inference.
Not verified: whether the GBM fits flat-labelled Client 0 rows (needs the Kaggle job above), and the mechanism that gives positive forecasts on flagged flat cells.
No training, no change to data or forecasts, no holdout data loaded.

## 3. Tables produced by the script

### Units

One row of the source file is one series (Client, Warehouse, Product) with one float64 column per week.
One row of `clean/vn1_long.parquet` is one series-week.

| Column | Dtype |
| --- | --- |
| unique_id | str |
| client | int64 |
| warehouse | int64 |
| product | int64 |
| week | datetime64[us] |
| sales | int64 |
| price | float64 |
| revenue | float64 |
| is_flat_period | bool |

Real Client 0 records (weeks <= 130):

| unique_id | client | warehouse | product | week | sales | price | revenue | is_flat_period |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0_1_367 | 0 | 1 | 367 | 2020-07-06 00:00:00 | 7 | 10.900001 | 76.300007 | True |
| 0_1_367 | 0 | 1 | 367 | 2022-10-24 00:00:00 | 2 | 45.92 | 91.84 | False |

#### Q2 Origins by target-window class (Client 0)

| Protocol | Class | Origins | List | With positive scored Client 0 actual |
| --- | --- | ---: | ---: | ---: |
| old validation | fully flat | 2 | 79, 92 | 0 |
| old validation | mixed | 1 | 105 | 1 |
| old validation | fully clean | 1 | 118 | 1 |
| selection | fully flat | 18 | 66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98 | 0 |
| selection | mixed | 7 | 100, 102, 104, 105, 107, 109, 111 | 7 |
| selection | fully clean | 4 | 113, 115, 117, 118 | 4 |

#### Q3 Client 0 out-of-sample, all scored cells versus clean-target cells

Scored origins are those with positive scored Client 0 actual revenue.
Flat contribution is forecast error on scored (not flagged) cells of flat target weeks, which have zero actual revenue, divided by the origin's scored actual revenue.

| Protocol | Model | Scored origins | All MAE | All bias | All VN1 | Clean MAE | Clean bias | Clean VN1 | Flat contrib MAE (pts) | Flat contrib bias (pts) | Flat share of abs error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | blend | 2 | 63.7 | 20.3 | 84.0 | 63.7 | 20.3 | 84.0 | 0.0 | 0.0 | 0.0% |
| old validation | GBM | 2 | 66.0 | 24.2 | 90.1 | 66.0 | 24.2 | 90.1 | 0.0 | 0.0 | 0.0% |
| selection | blend | 11 | 62.2 | 18.5 | 80.7 | 62.2 | 18.5 | 80.7 | 0.0 | 0.0 | 0.0% |
| selection | GBM | 11 | 61.7 | 18.4 | 80.1 | 61.7 | 18.4 | 80.1 | 0.0 | 0.0 | 0.0% |

#### Q3 Per-origin Client 0 scores (selection origins with positive scored actual)

| Origin | Class | Clean target weeks | Old val | Actual revenue (M) | Blend MAE | Blend bias | Blend VN1 | Blend clean-only VN1 | Blend flat contrib MAE | GBM VN1 | GBM flat contrib MAE |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | mixed | 1 |  | 1.99 | 52.5 | 19.8 | 72.3 | 72.3 | 0.0 | 69.8 | 0.0 |
| 102 | mixed | 3 |  | 5.51 | 63.8 | 30.7 | 94.5 | 94.5 | 0.0 | 91.7 | 0.0 |
| 104 | mixed | 5 |  | 9.52 | 67.6 | 25.5 | 93.0 | 93.0 | 0.0 | 92.8 | 0.0 |
| 105 | mixed | 6 | yes | 12.00 | 61.8 | 18.9 | 80.7 | 80.7 | 0.0 | 80.7 | 0.0 |
| 107 | mixed | 8 |  | 15.68 | 58.8 | 16.8 | 75.6 | 75.6 | 0.0 | 75.3 | 0.0 |
| 109 | mixed | 10 |  | 20.04 | 59.5 | 21.7 | 81.2 | 81.2 | 0.0 | 77.9 | 0.0 |
| 111 | mixed | 12 |  | 24.93 | 64.5 | 19.8 | 84.2 | 84.2 | 0.0 | 79.5 | 0.0 |
| 113 | fully clean | 13 |  | 28.61 | 59.0 | 0.8 | 59.8 | 59.8 | 0.0 | 59.0 | 0.0 |
| 115 | fully clean | 13 |  | 28.46 | 64.3 | 6.9 | 71.3 | 71.3 | 0.0 | 71.8 | 0.0 |
| 117 | fully clean | 13 |  | 27.85 | 66.5 | 21.4 | 87.9 | 87.9 | 0.0 | 83.0 | 0.0 |
| 118 | fully clean | 13 | yes | 27.65 | 65.6 | 21.7 | 87.3 | 87.3 | 0.0 | 99.6 | 0.0 |

#### Q3 Fully clean origins only (all 13 target weeks >= 112)

| Protocol | Model | Origins | List | MAE | Bias | VN1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| old validation | blend | 1 | 118 | 65.6 | 21.7 | 87.3 |
| old validation | GBM | 1 | 118 | 70.1 | 29.6 | 99.6 |
| selection | blend | 4 | 113, 115, 117, 118 | 63.8 | 12.7 | 76.6 |
| selection | GBM | 4 | 113, 115, 117, 118 | 63.8 | 14.5 | 78.4 |

#### Q3 Forecast versus imputed flat level on flagged cells (outside the scoring mask)

Share of flat-period positive sales cells that are multiples of 7: 0.863 (clean period 0.102).

| Model | Origins with flagged flat cells | Forecast / imputed actual (mean) | Fully flat origins | Mixed origins | Flagged cells with forecast > 0 | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| blend | 25 | 0.863 | 0.849 | 0.899 | 97.5% | close |
| GBM | 25 | 0.834 | 0.813 | 0.886 | 95.4% | close |

#### Post-hoc descriptive: weekly forecast level on clean target weeks relative to the last flat level

Flat level is the mean weekly imputed Client 0 revenue of weeks 104 to 111 (2.60 M).
This table is descriptive and post-hoc, it is not part of the pre-registered tests and changes no verdict.

| Origin | Class | Clean target weeks | Actual / flat level | Blend / flat level | GBM / flat level | Blend / actual |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 100 | mixed | 1 | 0.764 | 0.916 | 0.905 | 1.198 |
| 102 | mixed | 3 | 0.705 | 0.921 | 0.911 | 1.307 |
| 104 | mixed | 5 | 0.731 | 0.917 | 0.915 | 1.255 |
| 105 | mixed | 6 | 0.768 | 0.913 | 0.912 | 1.189 |
| 107 | mixed | 8 | 0.752 | 0.879 | 0.877 | 1.168 |
| 109 | mixed | 10 | 0.769 | 0.936 | 0.917 | 1.217 |
| 111 | mixed | 12 | 0.798 | 0.955 | 0.931 | 1.198 |
| 113 | fully clean | 13 | 0.845 | 0.852 | 0.851 | 1.008 |
| 115 | fully clean | 13 | 0.841 | 0.899 | 0.923 | 1.069 |
| 117 | fully clean | 13 | 0.822 | 0.998 | 0.970 | 1.214 |
| 118 | fully clean | 13 | 0.817 | 0.994 | 1.058 | 1.217 |

#### Q3 Client 0 out-of-sample by target quarter and period

Clean cells: MAE, bias and VN1 on the cells of that quarter and period, averaged over origins.
Flat cells carry zero scored actual revenue, so their row shows forecast mass as MAE and bias contribution in points of the origin's scored actual revenue.
A star marks fewer than 3 origins.

| Protocol | Model | Target quarter | Period | MAE / bias / VN1 | Origins (partial horizon) |
| --- | --- | ---: | --- | ---: | ---: |
| old validation | blend | 2022Q3 | clean | 66.3 / 24.8 / 91.1 | 1* (1) |
| old validation | blend | 2022Q3 | flat | contrib 0.0 / 0.0 / n/a | 1* (1) |
| old validation | blend | 2022Q4 | clean | 56.0 / 9.7 / 69.6 | 2* (2) |
| old validation | blend | 2023Q1 | clean | 47.9 / 3.8 / 51.6 | 1* (1) |
| old validation | GBM | 2022Q3 | clean | 66.3 / 24.8 / 91.0 | 1* (1) |
| old validation | GBM | 2022Q3 | flat | contrib 0.0 / 0.0 / n/a | 1* (1) |
| old validation | GBM | 2022Q4 | clean | 58.6 / 13.8 / 76.6 | 2* (2) |
| old validation | GBM | 2023Q1 | clean | 48.3 / 4.5 / 52.7 | 1* (1) |
| selection | blend | 2022Q2 | flat | contrib 0.0 / 0.0 / n/a | 2* (2) |
| selection | blend | 2022Q3 | clean | 64.8 / 21.6 / 86.4 | 9 (8) |
| selection | blend | 2022Q3 | flat | contrib 0.0 / 0.0 / n/a | 7 (6) |
| selection | blend | 2022Q4 | clean | 58.5 / 11.0 / 70.7 | 8 (7) |
| selection | blend | 2023Q1 | clean | 47.9 / 3.8 / 51.6 | 1* (1) |
| selection | GBM | 2022Q2 | flat | contrib 0.0 / 0.0 / n/a | 2* (2) |
| selection | GBM | 2022Q3 | clean | 64.0 / 21.7 / 85.7 | 9 (8) |
| selection | GBM | 2022Q3 | flat | contrib 0.0 / 0.0 / n/a | 7 (6) |
| selection | GBM | 2022Q4 | clean | 58.2 / 10.7 / 70.7 | 8 (7) |
| selection | GBM | 2023Q1 | clean | 48.3 / 4.5 / 52.7 | 1* (1) |

#### Q1 Client 0 in-sample by period of the target week t+h (GBM refit at each origin)

A unit is one (fit o, training origin t) with positive actual revenue in that period; VN1 is averaged over t then over fits.
The all-rows line reproduces the underfit report (84.2 and 74.3).

| Protocol | Rows | Fits o | Units (o, t) | MAE | Bias | VN1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| old validation | all rows | 1 | 2 | 53.2 | 21.1 | 74.3 |
| old validation | flat-period rows | n/a | n/a | n/a | n/a | n/a |
| old validation | clean-period rows | 1 | 2 | 53.2 | 21.1 | 74.3 |
| old validation | pooled share of in-sample abs error / actual / cells in flat rows |  |  | 0.0% / 0.0% / 0.0% |  |  |
| selection | all rows | 3 | 4 | 55.1 | 29.0 | 84.2 |
| selection | flat-period rows | n/a | n/a | n/a | n/a | n/a |
| selection | clean-period rows | 3 | 4 | 55.1 | 29.0 | 84.2 |
| selection | pooled share of in-sample abs error / actual / cells in flat rows |  |  | 0.0% / 0.0% / 0.0% |  |  |

#### Q1 Client 0 in-sample by target quarter and period

In-sample quarters assign the target week t+h to its calendar quarter; a star marks fewer than 3 fits.

| Protocol | Target quarter | Period | Fits o | Units | MAE | Bias | VN1 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| old validation | 2022Q3 | clean | 1* | 2 | 54.0 | 25.1 | 79.2 |
| old validation | 2022Q4 | clean | 1* | 1 | 49.7 | -12.7 | 62.4 |
| selection | 2022Q3 | clean | 3 | 4 | 55.4 | 30.4 | 85.8 |
| selection | 2022Q4 | clean | 1* | 1 | 49.7 | -12.7 | 62.4 |

#### Q4 Weekly signed error of the blend on clean target weeks (pooled over selection origins)

Weekly errors of adjacent weeks are positively correlated, so the true standard error is larger than shown (the detectable shift is optimistic).

| Weeks | Mean bias (%) | SD (%) | SE (%) | Min detectable shift (2.8 x SE, pts) | Non-overlapping 13-week blocks |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 19 | 26.1 | 34.4 | 7.9 | 22.1 | 1 |

#### Q4 Mechanical verdict from the pre-registered rules

| Test | Result |
| --- | --- |
| In-sample clean evidence sufficient (>= 8 units, >= 3 fits) | False |
| A_art (flat rows >= 50% of IS abs error and clean IS VN1 <= panel + 10) | False |
| A_gen (clean IS VN1 >= panel + 10 and clean IS bias >= +10) | False |
| OOS flat contamination (all minus clean VN1 >= 5), blend / GBM | False (0.0) / False (0.0) |
| OOS flat share of absolute error, blend / GBM | 0.0% / 0.0% |
| GBM clean-only OOS bias (selection) | 18.4 |
| Mechanical verdict | (c) inconclusive |
| Branch validatable on train (MDE <= 5 pts and >= 2 blocks) | False (MDE 22.1, blocks 1) |
