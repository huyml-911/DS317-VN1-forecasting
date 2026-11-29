# Train-Era EDA of Client 18 (WH177 and Others) and Client 14 (2026-11-29)

Status: pre-registration (first part) written before the first run of `scripts/eda_train_era_client18_14.py`.
Results and deviations are appended after the pre-registration section.

## Scope and leakage guard

This is a read-only EDA.
No model is trained and no forecast file, result file, report or log that quotes confirmation or old-test numbers was opened.
The script loads `clean/vn1_long.parquet` and drops every row after week index 130 (2023-01-02) immediately.
Week index 0 is 2020-07-06, week 130 is the last target week of selection origin 118.
The 29 selection origins (66 to 118) are hardcoded, as in `scripts/eda_phase1_selection_only.py`.
The old validation origins (79, 92, 105, 118) are a subset of selection and are not independent evidence.
Confirmation origins and 2023 test origins are never scored.
The confirmation exception was withdrawn, so no idea listed here may be justified by confirmation or test data.

## Scopes

- WH177: Client 18, warehouse 177.
- C18_exWH177: Client 18, all other warehouses.
- C14: Client 14.
- ALL: every client, used only for the cross-client question (Q6).

## Pre-registered questions and pass criteria

Thresholds below were fixed before any result was seen.
"Flag" means the pattern is reported as present; it does not mean a model change is justified.

### Q1: level and regime history

Tables: revenue per week by calendar quarter and half-year, revenue share by warehouse and by product, top-5 product share, top-10 series share, mean count of active series per week (revenue above 0), share of zero weeks among alive series, entries and exits per quarter.
Regime-change flag: a 13-week block (blocks aligned to end at week 130) whose revenue is at least 1.5 times or at most 1/1.5 of the mean of the previous 4 blocks (previous 2 blocks when fewer exist), and the next block (when it exists) stays on the same side of that reference by at least 1.25 times.
Concentration flag: top-10 series carry at least 50 percent of scope revenue in a year.
Exit definition: no revenue in the last 26 weeks of the train era after at least one earlier sale (right-censored, reported as such).
The question "did earlier regime changes exist and how did they look beforehand" is answered by listing every flagged block and the change in active-series count, in the 4-week to 13-week mean ratio and in matched unit value during the 13 weeks before the block.

### Q2: drivers of lumps

Lump cell: revenue above 0 and at least 2 times the mean of the series' previous 13 weeks (the definition used in the Phase 1 selection-only EDA).
Tables: share of scope revenue in the top 10, 30 and 100 (series, week) cells; the 15 largest cells with units, price, ratio to the trailing level and a driver class.
Driver classes (priority order): new series (first sale within the previous 13 weeks), reactivated (no sale in the previous 13 weeks but an earlier sale), price shift (unit value differs from the series median of the previous 13 sold weeks by more than 10 percent), quantity jump (otherwise).
Regularity: among series with at least 3 lumps, gap CV (std of lump gaps over their mean); a series is "regular" when CV is at most 0.5; report the share of lump revenue from regular series.
Calendar clustering: share of lump revenue falling in late-month weeks (week start on day 22 or later) and in the last 2 weeks of a calendar quarter, per year, against the share of all weeks that satisfy the same condition.
Calendar clustering is flagged only when the lump share exceeds the uniform share by at least 10 percentage points in every full year available (2021 and 2022).

### Q3: price and quantity

Decompose quarterly change of log weekly revenue into log units and log unit value (revenue over units).
Matched price index per quarter: revenue-weighted geometric mean of the unit-value ratio of series active in both consecutive quarters.
Artifact checks: count of rows with price replaced from zero (`price_was_zero`), count of cells whose unit value is more than 3 times or less than 1/3 of the series median, and their revenue share.
Verdict "quantity-driven" when the quantity term explains at least 80 percent of the absolute quarterly log revenue change in at least 75 percent of quarters; "price-driven" in the symmetric case; otherwise "mixed".

### Q4: entry and exit bound

For each selection origin, the share of next-13-week scope revenue earned by series with no revenue in the previous 13 weeks, split into never-before-sold (new) and previously sold (reactivated).
A forecast that predicts zero for inactive series pays at least this share as MAE, so it is a floor on weighted MAE for any history-only level model.
Reported as mean, min and max over the 29 origins, and for the old validation origins.
Entry/exit is called material when the mean share is at least 5 percent of scope revenue.

### Q5: predictability ceiling with simple references

References per series and origin o (history before o only): mean13, median13, mean4, last value, mean52, seasonal naive (the 13 weeks starting at o-52), same-quarter-last-year level (mean of that same 13-week window used flat), and zero.
VN1 per origin is weighted MAE plus absolute weighted bias over all cells of the scope, with revenue weights, and the mean is taken over the 29 selection origins.
Also reported on the old validation subset and by target calendar quarter with the number of contributing origins (flag fewer than 3 origins and partial quarters).
No blend forecast is used.
A reference is called informative for a scope when its mean VN1 is at least 2 points below the best of mean13 and median13, and it is lower in at least 18 of 29 origins.

### Q6: cross-client analogues

For each of the 46 clients, 13-week blocks aligned to end at week 130 are tested for the regime-change flag of Q1 with the same 1.5 and 1.25 thresholds.
Candidates are clients with a flagged block among the last 4 blocks.
Leading signals measured in the 13 weeks before a flagged block, in the direction of the change:
- L1: active-series count changes by at least 15 percent against the 13 weeks before that;
- L2: the mean of the last 4 weeks before the block over the mean of the 13 weeks before it differs by at least 15 percent in log terms;
- L3: matched unit value changes by at least 5 percent.
A signal "existed" for a candidate when it points in the direction of the change.
A signal is called useful when its hit rate on flagged blocks is at least 60 percent and its precision among all client-blocks where it fires is at least 2 times the base rate of flagged blocks.
The last block cannot be confirmed by a next block and is marked unconfirmed.

## Deviations from the pre-registration

- Week index 130 is 2023-01-02, not 2022-12-26 as first written (week 0 is 2020-07-06).
  Week 130 is the last target week of selection origin 118 and the table was cut at index 130, so no week after 130 was loaded.
  The pre-registration text above was corrected for the date only.
- Cells with sales but no usable price (revenue NaN) exist only in Client 14: 84 cells, 159 units.
  They are treated as 0 revenue and 0 units.
- Q3 "quantity-driven" was operationalised as quantity_share = |dlog units| / (|dlog units| + |dlog unit value|) per full 13-week quarter.
- Added after seeing Q1 and Q2 (exploratory, not pre-registered): the materiality filter for Q6 (clients with at least 1 percent of train-era revenue), the event-week table, the year-over-year table, the churn bookkeeping, the two last-year-ratio references in Q5, the Q4 uplift persistence test and the pooled active-series test in Q6.
  Anything built on these is hypothesis-generating only.
- The quarter 2023Q1 in the script tables is the single week 2023-01-02.
- Promotion-calendar names (Prime Day, Black Friday, Thanksgiving) are outside knowledge, not data, and are not verified here.

## Data units

- Source CSV (Phase 0 Sales and Price): one row is one series (Client, Warehouse, Product) with weekly columns.
  The script does not open it, so no later week is read.
- Long table `clean/vn1_long.parquet`: one row is one series in one week.
  Columns used: `client`, `warehouse`, `product` (int64 keys), `week` (Monday date), `sales` (int64 units), `price` (float64), `revenue` (float64, sales times price, the forecast target), `price_was_zero` (bool), `is_flat_period` (bool, no flat weeks exist in these scopes).
- One real record: `18_177_10125`, week 2021-08-30, sales 52, price 135.18, revenue 7029.48, first sale 2020-07-06.
- After the cut: 906,196 rows, 11,326 series, weeks 2020-07-06 to 2023-01-02.
- Scope sizes: WH177 169 series, C18_exWH177 413 series, C14 277 series; Q6 uses all 46 clients.

## Results

Every number below comes from `scripts/eda_train_era_client18_14.py` (run from the project root, weeks 0 to 130 only).
Revenue is in millions of currency units.

### Q1: level and regime history

| Scope | Period | Revenue M | Revenue per week M | Active series per week | Zero share of alive series | Top-10 series share | Top-5 product share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WH177 | 2020 H2 | 22.25 | 0.86 | 44.9 | 7.2% | 67.3% | 48.6% |
| WH177 | 2021 | 39.97 | 0.77 | 74.5 | 23.4% | 55.6% | 42.5% |
| WH177 | 2022 | 45.88 | 0.88 | 86.1 | 43.2% | 50.9% | 36.4% |
| C18_exWH177 | 2020 H2 | 4.37 | 0.17 | 50.6 | 39.3% | 59.6% | 43.4% |
| C18_exWH177 | 2021 | 9.00 | 0.17 | 92.7 | 55.2% | 43.7% | 35.0% |
| C18_exWH177 | 2022 | 9.36 | 0.18 | 114.5 | 66.7% | 37.2% | 28.7% |
| C14 | 2020 H2 | 11.58 | 0.45 | 92.6 | 42.3% | 18.5% | 10.2% |
| C14 | 2021 | 24.37 | 0.47 | 134.5 | 33.2% | 18.5% | 10.3% |
| C14 | 2022 | 30.90 | 0.59 | 145.3 | 38.4% | 16.7% | 10.3% |

- Client 18 revenue by warehouse in 2022: WH177 45.9, warehouse 65 5.7, 51 2.3, 336 0.6, 72 0.5, 94 0.2.
  C18_exWH177 is 60 percent warehouse 65 and 25 percent warehouse 51 in 2022; warehouse 65 was 92 percent in 2020 H2.
- Concentration flag (top-10 series at least 50 percent in a year): WH177 in all years, C18_exWH177 in 2020 H2 only, C14 never.
- The zero share of alive series grows steadily for WH177 and C18_exWH177, so more of the catalogue is sold intermittently over time.
- Regime flag by the registered 1.5 and 1.25 rule: no scope has a confirmed flagged block in 2020 to 2022.
  Only the last block (2022-10-10 to 2023-01-02) is flagged, and it cannot be confirmed.

| Scope | Last block revenue M | Ratio to mean of 4 previous blocks | Flag | Same block one year earlier | Same block two years earlier |
| --- | ---: | ---: | --- | --- | --- |
| WH177 | 17.84 | 1.66 | up? | 14.58 M, ratio 1.46 (not flagged) | 14.35 M after a 7.96 M block |
| C18_exWH177 | 3.90 | 1.90 | up? | 2.69 M, ratio 1.17 | 2.90 M after a 1.54 M block |
| C14 | 4.90 | 0.59 | down? | 7.15 M, ratio 1.21 | 6.22 M after a 5.11 M block |

- WH177 and C18_exWH177 show the same Q4 rise in each of the three years (WH177 blocks starting mid-October: 14.35, 14.58, 17.84 M against 7 to 10 M in the other blocks).
  Their "late 2022 regime change" under the registered rule is therefore the third repetition of a seasonal Q4 block with a larger amplitude, not a new regime.
- Year-over-year growth by full quarter (revenue, and active series per week):

| Quarter | WH177 revenue | WH177 active | C18_exWH177 revenue | C18_exWH177 active | C14 revenue | C14 active |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | +15.8% | +40.1% | -28.7% | +59.0% | +76.4% | +45.5% |
| 2022Q2 | -12.9% | +12.6% | -23.2% | +7.9% | +74.9% | +27.3% |
| 2022Q3 | +43.8% | +10.6% | +31.0% | +24.6% | +12.9% | -6.2% |
| 2022Q4 | +19.3% | +5.9% | +47.2% | +14.8% | -31.1% | -22.2% |

- Client 14 is the only large scope whose weakness has a visible lead.
  Revenue growth fell from +75 percent (Q2) to +13 percent (Q3) to -31 percent (Q4).
  Active-series growth fell from +27 to -6 to -22 percent.
  The zero share of alive series rose from 28.9 percent (Q2) to 40.3 percent (Q3) and 54.0 percent (Q4).
  The matched unit value index rose 6.2 percent in Q2 and 8.5 percent in Q4, and the average unit value went from 758 (2020Q3) to 1,153 (2022Q4).
  Series that stopped selling (22 series, 7.0 percent of 2022 H1 revenue) were replaced by 39 new series (7.5 percent of 2022Q4 revenue), so churn replacement does not explain the decline.
- Weekly view for Client 14: revenue matched the previous year until the week of 2022-10-17 (0.518 M against 0.520 M).
  From 2022-10-24 to 2022-11-14 it was 0.28 to 0.32 M against 0.43 to 0.55 M a year earlier, with 97 to 122 active series against 133 to 162.
- WH177 late 2022: September weeks were 19 to 45 percent above the previous year, October and early November weeks were within about 10 percent, and the Cyber weeks (2022-11-21 and 11-28) were 2.58 and 2.44 M against 1.76 and 2.05 M.
  The week of 2022-10-10 was 1.34 M against 0.57 M a year earlier.
  The 2022 Q4 amplitude growth is therefore concentrated in the event weeks.

### Q2: drivers of lumps

Lump cell: revenue above 0 and at least 2 times the previous 13-week mean of the series.
The four driver columns are shares of lump revenue.

| Scope | Top-10 / 30 / 100 cell share of revenue | Lump cells (share of sold cells) | Lump share of revenue | Price shift | Quantity jump | New | Reactivated | Lump revenue at unit value more than 10% below reference | Regular-series share of lump revenue |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WH177 | 3.1 / 7.1 / 16.4% | 22.1% | 31.2% | 52.3% | 29.3% | 18.3% | 0.1% | 52.5% | 2.9% |
| C18_exWH177 | 2.1 / 5.1 / 12.9% | 33.4% | 34.3% | 35.8% | 30.1% | 33.4% | 0.7% | 51.8% | 7.7% |
| C14 | 0.7 / 1.8 / 4.5% | 25.5% | 35.8% | 44.2% | 48.5% | 6.9% | 0.4% | 18.2% | 1.5% |

- No one-off big order explains the lumps: the top 10 cells carry at most 3.1 percent of revenue in any scope.
- Lumps are not regular per series: series with gap CV at most 0.5 carry only 1.5 to 7.7 percent of lump revenue, and their median gap is 1 to 2.5 weeks (short bursts, not a cycle).
- Calendar clustering at month end or quarter end is not supported.
  The late-month excess over the uniform share (2020, 2021, 2022) is +6.1, +4.7, -5.5 pp for WH177, +16.3, +8.1, -1.7 pp for C18_exWH177 and +15.8, +10.6, +6.7 pp for C14.
  The registered flag (at least +10 pp in 2021 and 2022) fails for all three scopes, and the quarter-end excess is negative or near zero in 2022 for all three.
- What does cluster is whole-warehouse event weeks.
  WH177 has 16 weeks in which at least 40 percent of the active series lump together (23 to 70 of 46 to 99 series), 14 of them between October and December.
  The 16 weeks are 2020-10-12, 2020-11-16/23/30, 2020-12-07/14, 2021-06-21, 2021-11-22/29, 2021-12-06/13, 2022-07-11, 2022-11-21/28 and 2022-12-05/12.
  In these weeks the revenue-weighted unit value is mostly 12 to 20 percent below the series reference (2020-10-12 -20.5%, 2022-07-11 -16.1%, 2022-11-21 -12.4%), and lump cells make up 34 to 94 percent of the week's revenue.
  November and December carry 74, 57 and 63 percent of WH177 lump revenue in 2020, 2021 and 2022; June carries 13 percent in 2021 and July 16 percent in 2022.
- C18_exWH177 has the same synchronised weeks plus 2022-10-03 and 2022-10-10 (68 of 144 and 98 of 155 active series lump, unit value 35 and 22 percent lower) and 2022-07-11 (72 of 119, 21 percent lower).
  In the Cyber weeks of 2022-11-21 and 11-28, 128 of 161 series lump at a unit value about 17 percent lower.
- C14 has Cyber-week events in November of all three years (2020-11-23/30, 2021-11-22/29, 2022-11-21) but with no consistent price signal (weighted unit value change between -5% and +11%), and only 18 percent of its lump revenue is on discount cells against 29 percent above the reference.
- Lump classes: "price shift" lumps in WH177 and C18_exWH177 are mostly discount weeks, so price and quantity jump together in event weeks.
  Lumps from new series are 18.3 percent (WH177) and 33.4 percent (C18_exWH177) of lump revenue.
- The Cyber-week events fall on the weeks of 2020-11-23/30, 2021-11-22/29 and 2022-11-21/28 (around Thanksgiving), and the mid-year and October events of WH177 and C18_exWH177 coincide in time with large online-retail promotions.
  This reading is outside knowledge and is unverified.

### Q3: price and quantity

| Scope | Full quarters with quantity_share at least 0.8 | Full quarters at most 0.2 | Weekly log units vs log revenue correlation | Price-zero cells (revenue share) | Unit value outside 1/3 to 3 times the series median (revenue share) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| WH177 | 4 of 9 | 0 of 9 | 0.978 | 6 (0.00%) | 9 (0.00%) | mixed, quantity-led |
| C18_exWH177 | 2 of 9 | 0 of 9 | 0.915 | 4 (0.01%) | 20 (0.08%) | mixed, quantity-led |
| C14 | 4 of 9 | 0 of 9 | 0.934 | 296 (0.41%) | 40 (0.04%) | mixed, quantity-led |

- The registered rule needs 75 percent of quarters at 0.8 or above for "quantity-driven", so each scope is "mixed".
  No quarter is price-led (none at 0.2 or below) and units track revenue closely.
- Unit value falls in event quarters.
  WH177 2020Q4: log units +0.755 and log unit value -0.210.
  WH177 2022Q4: log units +0.665 and log unit value -0.135.
  The Q4 revenue rise is quantity multiplied by a discount of roughly 13 to 21 percent.
- C14 average unit value rose from 758 (2020Q3) to 1,153 (2022Q4), with a matched price index of +6.2 percent (2022Q2) and +8.5 percent (2022Q4).
  Its 2022Q4 revenue fall (log -0.431) is units down 0.607 in log terms partly offset by unit value up 0.176.
- Artifacts are negligible except for Client 14: 296 price-zero cells (0.41 percent of revenue) and 84 unpriced cells (159 units).

### Q4: entry and exit bound

Share of next-13-week revenue from series with no sale in the previous 13 weeks, over the 29 selection origins.

| Scope | New (never sold before) mean | Reactivated mean | Total mean | Min to max | Old validation 4 origins | Material (at least 5%) |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| WH177 | 2.4% | 0.3% | 2.8% | 0.4% to 9.0% | 1.9% | no |
| C18_exWH177 | 8.7% | 1.6% | 10.3% | 1.3% to 33.6% | 8.1% | yes |
| C14 | 1.5% | 0.6% | 2.1% | 0.0% to 12.4% | 3.1% | no |

- This is a floor on weighted MAE (in points of revenue) for any model that forecasts zero for inactive series.
  For C18_exWH177 about 10 points of its VN1 of 95 to 104 cannot be removed by a history-only model, and 54 new series appeared in 2022Q4 alone (4.0 percent of that quarter's revenue).
- Long-dormant reactivation (no sale in 26 weeks) is negligible (0.02 to 0.64 percent).

### Q5: predictability with simple references

Selection origins 66 to 118, VN1 in percent (weighted MAE plus absolute bias, bias in brackets), mean over 29 origins.
This is not a forecasting experiment and no blend was run; the blend row is quoted from `reports/2026-11-29_phase1_selection_only.md`, which uses selection origins only.
The confirmation and 2023 test origins were not scored.

| Reference | WH177 | C18_exWH177 | C14 |
| --- | ---: | ---: | ---: |
| mean13 | 94.05 (-0.2) | 104.14 (-4.3) | 111.78 (+7.9) |
| median13 | 80.94 (-17.5) | 101.19 (-23.2) | 105.69 (-11.6) |
| mean4 | 98.70 (+1.2) | 104.73 (-4.2) | 110.99 (+7.2) |
| last value | 89.73 (-4.8) | 108.33 (-8.8) | 130.30 (+8.0) |
| mean52 | 81.74 (-5.1) | 100.62 (-1.0) | 112.75 (-4.9) |
| seasonal naive (52 weeks earlier) | 100.41 (-11.4) | 147.85 (+6.4) | 130.59 (-18.8) |
| same-quarter-last-year level | 95.86 (-11.4) | 139.48 (+6.4) | 119.05 (-18.8) |
| exploratory: mean13 times last-year scope ratio | 77.33 (-5.6) | 99.51 (-6.3) | 125.53 (+15.8) |
| exploratory: median13 times last-year scope ratio | 80.23 (-20.6) | 100.09 (-25.6) | 114.50 (-5.0) |
| zero | 200.00 (-100) | 200.00 (-100) | 200.00 (-100) |
| group blend (quoted, not recomputed) | 72.40 (-18.0) | 94.68 (-13.9) | 109.58 (+4.0) |

- Old validation origins only (79, 92, 105, 118, a subset of the 29): the lowest simple reference is last value for WH177 (76.34, median13 78.50), median13 for C18_exWH177 (96.33) and median13 for C14 (116.61).
- No registered reference is informative under the rule (at least 2 points better than the best of mean13 and median13 and better in at least 18 of 29 origins).
  Series-level seasonal naive is the worst non-trivial reference in every scope, because individual lump timing does not repeat at series level.
- The exploratory scope-level ratio is the only gain.
  For WH177 mean13 times the last-year ratio is 3.6 points better than median13 and better in 19 of 29 origins, but still 4.9 points worse than the blend.
  For C18_exWH177 the gain is 1.7 points (13 of 29 origins), and for C14 the ratio is harmful.
- By target quarter (mean over origins; almost every origin-quarter is a partial horizon): WH177 mean13 VN1 is 112.8 for 2021Q4 (6 origins), 104.6 for 2022Q1 (13), 97.4 for 2022Q2 (13), 75.4 for 2022Q3 (13), 89.1 for 2022Q4 (8) and 103.3 for 2023Q1 (1 origin, fewer than 3).
  The exploratory ratio reference gives 99.9, 69.9, 68.5, 88.7, 80.8 and 95.8 for the same quarters.
  C14 error rises sharply in the last quarters for every reference (2022Q3 112 to 156, 2022Q4 145 to 231), so no level reference tracks its decline.
- Reading: no simple reference goes below 77 for WH177 and the blend is already at 72.4, so the remaining headroom is lump timing and bias, not level.

### Q6: cross-client analogues (weeks 0 to 130 only)

- 13 of 46 clients carry at least 1 percent of train-era revenue (0, 5, 14, 16, 18, 21, 22, 24, 26, 30, 38, 41, 42).
  Without this filter 129 flagged client-blocks (blocks 2 to 8) are dominated by tiny ramping clients, so the filtered view is used.
- Q4 seasonality is persistent across clients: the Q4 block uplift in 2021 and 2022 has Spearman rho 0.78 (p 0.002, 13 clients).
  Ten clients rose at least 1.2 times in Q4 2021, eight of them did it again in 2022, and one client that did not rise in 2021 did in 2022.

| Client | Q4 2020 vs previous block | Q4 2021 vs 3 previous blocks | Q4 2022 vs 3 previous blocks |
| --- | ---: | ---: | ---: |
| 18 | 1.82 | 1.63 | 1.92 |
| 14 | 1.22 | 1.23 | 0.56 |
| 0 | 1.11 | 1.15 | 0.86 |
| 21 | 1.50 | 1.35 | 1.76 |
| 38 | 1.64 | 1.19 | 1.63 |
| 22 | 1.89 | 1.73 | 1.76 |
| 41 | 1.14 | 1.36 | 1.13 |

- Client 14 is the only large client whose Q4 uplift collapsed against two prior years (1.22 and 1.23 down to 0.56).
  Client 0 weakened (1.15 to 0.86) but its labels are handled separately in this project.
  No other large client has a flagged decline in the last block, so there is no second analogue to learn from inside the train era.
- Leading signals over client-blocks 2 to 8 (confirmed events, both directions):

| Signal | Clients | Events | Fired | Hit rate | Precision | Base rate | Lift | Useful by the registered rule |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| L1 active-series count | all 46 | 129 | 144 | 0.52 | 0.47 | 0.20 | 2.3 | no |
| L2 4-week momentum | all 46 | 129 | 126 | 0.39 | 0.40 | 0.20 | 2.0 | no |
| L3 matched unit value | all 46 | 129 | 48 | 0.10 | 0.27 | 0.20 | 1.4 | no |
| L1 active-series count | 13 large | 15 | 38 | 0.73 | 0.29 | 0.08 | 3.5 | yes (15 events only) |
| L2 4-week momentum | 13 large | 15 | 21 | 0.27 | 0.19 | 0.08 | 2.3 | no |
| L3 matched unit value | 13 large | 15 | 8 | 0.00 | 0.00 | 0.08 | 0.0 | no |

- L1 passes the registered rule only on the 15 events of the 13 large clients, with low precision (it fires 38 times for 11 hits), so it is weak evidence.
  L2 and L3 do not help.
- Exploratory pooled check over 65 (large client, quarter) pairs: when active-series growth outpaced revenue growth (year over year), revenue growth fell in the next quarter.
  Spearman rho is 0.25 (p 0.041) and the sign agrees in 60 percent of pairs.
  Client 14 and Client 18 each agree in 4 of 5 pairs.
  The pooled evidence is weak and rests on at most eight quarters.

## Ranked ideas to test on selection origins only

All ideas are hypotheses.
Each must be tested as a one-factor paired comparison on the 29 selection origins (old validation origins are a subset), and the confirmation and 2023 test data must stay untouched.

1. Known-in-advance event-week calendar feature for WH177 and C18_exWH177 (and the Cyber week for Client 14).
   - Evidence: 14 of 16 WH177 event weeks fall in October to December, with 23 to 70 series lumping together at a 12 to 20 percent lower unit value; the Cyber weeks recur in the same Monday weeks in 2020, 2021 and 2022; per-series timing is not regular (regular series carry 1.5 to 7.7 percent of lump revenue), so a warehouse-level calendar carries information that series-level history does not.
   - Falsified if: an event indicator (event or weeks-to-event inside the horizon, built only from event weeks seen before each origin) gives no selection VN1 improvement for WH177 or C18_exWH177, or the gain is confined to the Q4 target windows of 2021 and 2022.
     Only two Q4 seasons exist in selection and the Q4 2021 targets have one prior event season, so a leave-one-season-out check is required.
2. Scope-level last-year seasonal ratio as a level multiplier or a bias correction of the blend for WH177.
   - Evidence: the exploratory mean13 times last-year ratio is 3.6 points better than the best simple level and better in 19 of 29 origins; the WH177 blend bias is -18 percent in the selection report, the direction a Q4 multiplier would correct; Q4 uplift persists across clients (rho 0.78).
   - Falsified if: the multiplier does not reduce blend bias or VN1 on the independent origins {66, 79, 92, 105, 118}, or only helps origins whose target window contains Q4.
     It is harmful by construction for Client 14 (125.5 against 105.7 for median13).
3. Breadth and zero-share decline features for Client 14 (share of alive series selling in the last 4 and 13 weeks, their change over 13 weeks, and active-series year-over-year growth).
   - Evidence: the Client 14 decline was preceded by falling active-series growth (+27, -6, -22 percent) and a zero share rising from 29 to 40 to 54 percent, while revenue matched the previous year until mid-October; L1 hit rate is 0.73 among large clients; the pooled active-versus-revenue pattern is positive (rho 0.25).
   - Falsified if: the features give no VN1 improvement for Client 14 at the 2022Q3 and 2022Q4 target windows, or they hurt the other large clients (L1 precision is only 0.29, so false alarms are likely).
     The Phase 1 selection report already found no passing origin-level signal for Client 14 (`active_ratio_13_vs_prev13`, rho -0.62, p 0.276), so this is a near-duplicate and low priority.
4. Scope-level additive allowance for new and reactivated series in C18_exWH177.
   - Evidence: 10.3 percent of next-13-week revenue comes from series with no sale in the previous 13 weeks (range 1.3 to 33.6 percent), 54 new series appeared in 2022Q4 alone, and new series are 33 percent of lump revenue.
   - Falsified if: the share is too unstable across origins to predict (a constant or trailing-share allowance does not reduce selection bias or VN1 for C18_exWH177), or it only moves bias without lowering MAE.
5. Not worth testing on this evidence: month-end or quarter-end clustering (fails in 2022 in all scopes), per-series order cycles (regular series carry at most 7.7 percent of lump revenue), price-based lump features (the price of a target week is not known at the origin and price artifacts are under 0.5 percent of revenue) and series-level seasonal naive (worst reference in every scope).

Verification level: tested for all numbers above (script run end to end on weeks 0 to 130).
No model was trained, and the idea evidence is exploratory and unconfirmed on any holdout.
