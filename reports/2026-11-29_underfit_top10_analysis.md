# Underfit Analysis of the Global GBM on the Top 10 Revenue Clients (2026-11-29)

Status: the pre-registration below was written before any in-sample result, any new error table or any signal test was looked at.
Results are appended after the pre-registration section in a separate commit.

## Scope and leakage guard

- Question: which of the top 10 revenue clients does the global GBM (the main component of the final group blend) underfit, and which missing information could close the gap.
- Only the 29 selection origins (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117, 118) and the 4 old validation origins (79, 92, 105, 118, a subset of selection) are used.
- Target weeks are at most week index 130 (2023-01-02).
- Confirmation (22 origins) and old-test (2023) labels, forecasts and errors are not loaded, scored or printed.
- Saved forecast files are opened only for the 29 selection origins.
- The Kaggle bundle contains the demo-package long table cut at week 130 (906,196 rows, 11,326 series), the demo-package code of `06_forecast.py`, `07_forecast_v2.py` and `b1_thanh_phan.py`, and nothing else.
- No report, log or result that quotes confirmation, old-test or E6 numbers was opened.
- E7.1 files (`kaggle_e7_1/`, `scripts/e7_1_event_flag.py`, `reports/2026-11-29_e7_1_event_week_flag.md`) are not touched.
- The in-sample run uses the per-origin protocol of `reports/baseline_tron_nhom_hai_cach_chia.md` (GBM refit at every origin, seed 0, scikit-learn 1.8.0, Poisson, 250 iterations, learning rate 0.07, 63 leaves, 100 minimum samples, L2 of 1, sample weight equal to the square root of series scale).

## Data units

- Source CSV: one row is one series (Client, Warehouse, Product) with weekly columns. Not opened here.
- Long table `clean/vn1_long.parquet`: one row is one series in one week. Columns used: `client`, `warehouse`, `product` (int64), `unique_id` (string), `week` (timestamp, Monday), `sales` (int64 units), `revenue` (float64, sales times price, the forecast target).
- One real record: series `18_177_10125`, week 2021-08-30, sales 52, price 135.18, revenue 7029.48.
- Out-of-sample cell: one (series, target week) of one selection origin, 13 per series and origin.
- In-sample cell: one (series, target week) of one training origin t of the GBM fitted for origin o, with t at most o minus 13 and the target week t plus h minus 1 at most o minus 1.
  Training origins run from 30 in steps of 3.
  Rows above 1.2 million are subsampled at random as in the protocol, and the same subsample is scored.

## Scoring definition

- Per origin (out-of-sample) or per training origin t (in-sample): MAE is the sum of absolute errors over the sum of actual revenue in the scope, bias is the sum of signed errors (forecast minus actual) over the same actual revenue, VN1 = MAE + absolute bias, all revenue weighted and in percent.
- Reported values are means over origins.
  The in-sample VN1 of one fitted model is the mean over its training origins t of the per-t VN1, then averaged over the 29 selection origins (or the 4 old validation origins).
  This is the closest in-sample match to the out-of-sample definition.
- Only cells outside the flat period are scored, as in the repo (`valid` mask).
- Quarters assign each target week to the calendar quarter of its Monday, aggregate within origin and quarter, compute VN1 per origin-quarter, then average.
  The number of contributing origins is shown, quarters with fewer than 3 origins carry a star, and partial horizons that cross a quarter boundary are counted in brackets.
- In-sample quarters use the training origin t as the unit of origin, with the same rules.

## Scopes

- Top 10 clients by revenue share on weeks up to 130 (script computes the ranking and asserts the earlier list: 0, 18, 41, 14, 38, 22, 30, 42, 5, 16).
- Client 0 is shown with a star because its labels are not trusted at these origins (E4.0).
- Client 18 is also split into WH177 and Client 18 excluding WH177.
- The full panel is the reference for in-sample difficulty.
- "The model" below is the plain global GBM, because in-sample fitted values exist only for it.
  Final blend numbers are shown next to it in the headline table for context.

## Pre-registered operational definitions

### Quantities per client

- IS: in-sample VN1 of the GBM (definition above, all training origins).
- IS-latest: in-sample VN1 on the latest training origin of each fit only (the training window closest in time to the target).
- OOS: selection VN1 of the GBM restricted to modelled cells (cells of series the GBM forecasts at that origin: exists, positive scale, not dormant).
  The GBM does not forecast not-launched, dormant or no-price series, and in-sample cells can never contain them, so the modelled-cell restriction is the like-for-like comparison.
  Unrestricted OOS is also reported.
- Gap: OOS minus IS.
  Ratio r = IS divided by OOS.
- REF: the lower of OOS VN1 of mean13 and median13 forecasts (last 13 weeks mean or median of the series, repeated for 13 horizons) on the same modelled cells.
- FLOOR: oracle level tracker.
  For each series and target cell the forecast is the mean (or the median, whichever scores lower per client) of the same series in the 12 other weeks of the centred window of plus and minus 6 weeks, using only weeks at most 130 and only weeks on or after the first sale, at least 6 other weeks required.
  It peeks at neighbouring weeks, so it is a noise-floor proxy for any forecaster that tracks the local level, not an achievable forecast.
  It is scored on the same selection target cells and origins as OOS.

### Verdict rule (applied in this order)

1. Noise floor: OOS minus FLOOR is at most 10 VN1 points.
2. Underfit: not noise floor, r is at least 0.75, and IS is at least the in-sample VN1 of the full panel.
   The model cannot fit the client even on data it has seen, and an oracle level tracker does clearly better.
3. Overfit (generalization gap): not noise floor and r is below 0.60.
4. Mixed: all other cases (r from 0.60 to 0.75, or r at least 0.75 with IS below the panel).

- Tag "no better than naive" when REF minus OOS is below 3 points.
- Tag "level underfit" when the absolute in-sample bias is at least 10 points.
- Robustness: the verdict is called robust when the same verdict results with IS-latest in place of IS, and when the four old validation origins are used in place of the 29 selection origins.
- The thresholds 10, 0.75, 0.60, 3 and 10 were fixed here before any result was seen and are not changed after seeing the results.

## Pre-registered error analysis (every table for old validation, 4 origins, and selection, 29 origins; MAE, signed bias, VN1)

1. Horizon 1 to 13.
2. Target calendar quarter and year, with origin counts and star flags.
3. Event weeks (E7.1 rule applied retrospectively to the target week: at least 10 active series in the warehouse and at least 40 percent of them lump), non-event Q4 weeks, other weeks.
4. Demand class assigned at the origin.
5. Zero-actual cells, lump cells (revenue at least 2 times the trailing 13-week mean), the 100 largest lump cells per origin, new series, reactivated series: share of absolute error and of revenue.
6. Level versus shape: VN1 equals 2 times absolute bias plus weekly-profile part plus series-mix part, with an exact-level oracle gain.
7. Residual structure: share of absolute error carried by the top 1, 5 and 20 percent of series (by absolute error, pooled over selection origins), by the top 10 products, and by warehouse, plus the in-sample counterpart of the same concentration.
8. In-sample versus out-of-sample by horizon, quarter, event stratum, demand class, zero, lump and reactivated cells (from the Kaggle aggregates).

## Pre-registered signal tests (missing-information hypotheses)

All signals are computed from weeks at most 130 and are known at forecast time (or calendar).
Residual unit: for client c and target week w, e(c,w) is the sum of actual minus forecast over all cells of the client in that target week pooled over all selection origins that target it, divided by the sum of actual (positive means under-forecast).
That gives 65 target weeks (66 to 130).
Block unit: for client c and origin o, b(c,o) is the signed bias of the 13-week block (29 origins, or 22 for the lagged-error signal).

Weekly signals (tested against e(c,w), n = 65):

- W1 prior-year event: revenue share of the client in warehouses that were event weeks at week w minus 52.
- W2 holiday window: ISO weeks 46 to 49 indicator.
- W3 month position: Monday day-of-month at least 22 indicator, and at most 7 indicator (tested separately).

Origin signals (tested against b(c,o)):

- O1 client momentum log(mean of last 4 weeks over mean of last 13 weeks) and O2 log(mean of last 13 over mean of last 52).
- O3 lagged realised bias of the model: the bias of the block of origin o minus 13, known at o (22 origins).
- O4 warehouse lump breadth: share of the client's active series that lumped in the last 4 weeks before the origin.

Decision rule for a signal on a client:

- Association: Spearman rho at least 0.30 in absolute value for weekly signals (n = 65) or at least 0.45 for origin signals (n = 29 or 22), and the same sign with absolute rho at least 0.15 (weekly) or 0.20 (origin) in each temporal half (first and second half of the target weeks, or of the origins).
- Gain: a one-parameter multiplicative correction F times (1 + beta times x), beta fitted by revenue-weighted least squares on one temporal half and applied to the other half, then swapped (two-fold temporal cross-fit).
  The client selection VN1 gain in points (before minus after, all 29 origins, correction applied cell by cell) is "plausible" at 2 points or more and "strong" at 5 points or more.
- A signal counts as plausibly closing the gap only when both association and gain pass.
- Selection-only data are used for the fit, so the gain is an upper-bound style estimate on selection and is not out-of-sample evidence for confirmation.
- Falsification of every plausible signal: the cross-fit gain disappears when one calendar season (2021 Q4 or 2022 Q4) is removed, or the sign of beta flips between halves.

## Pre-registered rule for the ranked fixes

Fixes are ranked per client by estimated recoverable VN1 points (the cross-fit gain, or the exact-level oracle gain for a loss or weight fix) and by how well the evidence replicates on the 4 old validation origins.
Fix types and the evidence required before a fix is listed:

- Feature (calendar or event, momentum, lump timing): a plausible signal from the test above.
- Loss or weights: in-sample revenue-weighted bias of at least 10 points in absolute value with the same sign as the out-of-sample bias (the fit itself is biased because the sample weight is the square root of scale while scoring is revenue weighted).
- Per-client branch: the client verdict is underfit or mixed and the client's error structure differs from the panel (event or lump share of error at least 10 points above the panel).
- Regularisation or pooling: the client verdict is overfit.
- Accept floor: the client verdict is noise floor, or the floor shares (zero-actual, new and reactivated cells) carry at least 25 percent of its absolute error.
- Every fix states what would falsify it.

## Results (executed 2026-11-30)

Everything below was produced by `scripts/eda_underfit_top10.py` on the Kaggle in-sample output (`kaggle_underfit_top10/pulled/`, kernel `quyenuit24/vn1-underfit-top10-insample`, complete) and the saved selection forecasts.
Definitions, tests and thresholds are exactly those of the pre-registration above and were not changed after seeing results.
Two non-logic fixes were made to the script before the final run: a read-only NumPy array in the scope mask (a `.copy()`), and the signal table separator (a pipe inside a markdown cell was replaced by a semicolon).
Confirmation (22 origins) and old-test (2023) labels, forecasts and errors were never loaded, scored or printed.
The 2023 column in the period tables is the single target week 2023-01-02 of the last selection origin (week index 130) and is flagged as fewer than 3 origins.

### Reproduction checks

- The refit GBM on Kaggle reproduces the saved GBM forecasts at all 29 selection origins: sum of absolute differences 0.000% of the saved forecast sum, 100% of cells within 1%.
- The final group blend scores full VN1 58.12 on the old validation origins and 64.05 on the 29 selection origins from the saved forecasts, matching the published reproduction values.
- Full-panel in-sample VN1 of the GBM is 44.8 (old validation) and 44.2 (selection), against out-of-sample 54.3 and 61.2 on modelled cells.

### Verdicts (selection, 29 origins)

| Scope | Revenue share | IS VN1 | OOS VN1 (modelled) | Gap | Ratio | Verdict | Robust |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Client 0* | 32.0% | 84.2 | 81.4 | -2.8 | 1.03 | underfit (no better than naive, level underfit) | yes |
| Client 18 | 13.3% | 45.0 | 74.1 | 29.1 | 0.61 | mixed | no (IS-latest: overfit) |
| Client 41 | 8.5% | 34.7 | 43.1 | 8.4 | 0.80 | mixed (IS below panel) | yes |
| Client 14 | 6.8% | 65.3 | 117.6 | 52.4 | 0.55 | overfit (no better than naive) | yes |
| Client 38 | 5.7% | 28.1 | 41.8 | 13.7 | 0.67 | mixed | yes |
| Client 22 | 5.6% | 29.7 | 56.1 | 26.4 | 0.53 | overfit | yes |
| Client 30 | 5.3% | 53.5 | 95.2 | 41.8 | 0.56 | overfit (old validation: mixed) | no |
| Client 42 | 3.7% | 45.6 | 60.2 | 14.6 | 0.76 | underfit | no (IS-latest: overfit) |
| Client 5 | 3.2% | 73.1 | 78.4 | 5.3 | 0.93 | underfit | yes |
| Client 16 | 2.3% | 63.4 | 104.8 | 41.4 | 0.60 | mixed (borderline overfit) | no (IS-latest: overfit) |
| WH177 | - | 42.8 | 72.5 | 29.7 | 0.59 | overfit (old validation: mixed) | no |
| Client 18 excl. WH177 | - | 61.9 | 87.9 | 26.0 | 0.70 | mixed | yes |

- No scope is at the noise floor: OOS minus FLOOR is above 10 points everywhere, from 23 (Client 18, Client 0*) to 44 (Client 14).
- Only Client 0* and Client 14 are tagged "no better than naive" (REF is within 3 points of or better than the GBM).
- Only Client 0* has an in-sample bias of 10 points or more (29.0 selection, 21.1 old validation), so only it is tagged "level underfit".
- The full panel itself is "mixed" on selection and "underfit" on old validation, so verdicts that depend on the panel IS threshold are sensitive.

### Findings

1. The dominant pattern is a generalization gap, not underfit.
   Eight of twelve scopes have ratio IS/OOS below 0.75.
   Clients 14, 22, 30 and WH177 are overfit on selection, and Clients 18, 38, 16 and Client 18 excluding WH177 are mixed.
2. Genuine underfit (the model cannot fit even seen data) appears only for Client 5 (IS 73.1 against the panel 44.2, series-mix error 45 points) and Client 0* (labels not trusted).
   Client 42 is underfit on the pre-registered rule but is not robust to IS-latest.
3. Level, not weekly shape, carries the error.
   The weekly-profile term is at most 10 points for every client, while 2 times absolute bias is 30 to 59 points for Clients 18, 38, 22, 30, 16 and 14.
   The exact-level oracle gain (not achievable) is 33.7 for Client 14, 36.2 for Client 16, 28.7 for Client 30, 26.9 for Client 0*, 24.3 for Client 22, 20.2 for Client 18 and 17.5 for Client 38.
4. Out-of-sample bias is a drift effect, not a fitting bias.
   In-sample bias is within 3 points of zero for all clients except Client 0*, while out-of-sample bias is -18.5 (Client 18), -20.0 (WH177), -14.6 (Client 38), +12.1 (Client 14) and +12.3 (Client 16).
   Because of this, the pre-registered loss or weights fix qualifies only for Client 0*.
5. The gap opens with the horizon.
   Out-of-sample VN1 for Client 22 rises from 38.1 (h1-3) to 70.4 (h10-13) while in-sample rises from 25.3 to 43.1.
   Client 38 bias goes from -4.3 to -23.5 and Client 14 bias from +6.9 to +20.0.
6. Event weeks are costly for Client 18 and Client 30.
   Event weeks carry 22% of Client 18 revenue and 26% of its absolute error with VN1 133.3 against 65.0 in non-event non-Q4 weeks, and bias is -41.6 (WH177: -63.7).
   For Client 30 event weeks carry 29% of revenue and VN1 is 125.6.
7. Zero-actual cells are a floor-like component for Client 14 (30% of absolute error, bias contribution +30.4 points), Client 30 (22%) and Client 18 excluding WH177 (20%).
   Lump cells carry 22 to 33% of absolute error for most top clients with a bias contribution of -17 to -23 points for Clients 0*, 14, 18, 30 and 5.
   Reactivated series are negligible (3% or less).
8. Error concentration differs by client.
   Clients 0*, 41, 18, 22 and 16 have 25 to 37% of absolute error in the top 1% of series, so item-level fixes matter there.
   Clients 14, 30 and 5 are diffuse (top 20% of series carry 45%, 68% and 57%), and Clients 14 and 30 sit in a single warehouse each (WH198, WH186).
   WH177 carries 79% of the Client 18 error.
9. The first target quarter (2021Q4, 6 partial origins) is the worst for most clients (for example Client 16 VN1 225.1, Client 30 150.6, Client 5 146.2, Client 42 143.0).
   Client 14 breaks in 2022Q4 (VN1 202.1, bias +65.3).
   Quarters with fewer than 3 origins are starred in the tables, and every old validation quarter has fewer than 3 origins.

### Signal tests (96 tests)

The pre-registered rule is passed by six client-signal pairs.
With 96 tests the expected number of isolated false passes is not negligible, so single passes are weak evidence.
The W2 holiday window (ISO weeks 46 to 49) passes for Client 18, Client 22, WH177 and Client 18 excluding WH177.
These are overlapping series sets and count as roughly one finding.

| Client | Signal | Spearman rho | Cross-fit gain (selection) | Gain (old validation) | Gain excl. 2021Q4 | Gain excl. 2022Q4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Client 22 | O2 momentum 13/52 | 0.59 | 8.1 | 20.2 | 7.7 | 7.9 |
| Client 30 | O2 momentum 13/52 | 0.63 | 5.0 | 7.0 | 5.5 | 3.3 |
| Client 18 | W2 holiday ISO 46-49 | 0.38 | 3.7 | 5.9 | 2.4 | 1.3 |
| WH177 | W2 holiday ISO 46-49 | 0.36 | 3.3 | 5.9 | 1.9 | 1.5 |
| Client 18 excl. WH177 | W2 holiday ISO 46-49 | 0.42 | 3.1 | 3.1 | 1.9 | 1.3 |
| Client 22 | W2 holiday ISO 46-49 | 0.41 | 2.8 | 3.5 | 1.8 | 1.1 |

- Client 18 and WH177 show a strong association of the O2 momentum signal (rho 0.83 and 0.80) but a large negative gain (about -25), so a multiplicative correction in that direction is not usable.
- Client 14 O3 (lagged realised bias) has gain +5.8 but flips sign between halves (rho -0.84 and +0.69) and loses 4.0 when 2022Q4 is removed, so it is rejected.
- Client 16 W3a (day of month 22 or later) has gain +10.5 without association (rho -0.14), so it fails the pre-registered rule.

### Ranked fixes per client (pre-registered rules; recoverable points are selection estimates, not out-of-sample)

| Client | Rank | Fix | Evidence | Falsifier |
| --- | ---: | --- | --- | --- |
| Client 0* | 1 | Loss or weights (revenue-weighted fit) | IS bias +29.0, OOS bias +20.3, exact-level ceiling 26.9 (old validation 35.9); labels not trusted, informational only | A revenue-weighted refit does not move IS and OOS bias |
| Client 18 | 1 | Calendar feature W2 holiday window | Gain 3.7 (old validation 5.9); falls to 1.3 without 2022Q4 | Gain disappears excluding 2021Q4 or 2022Q4 on a refit |
| Client 18 | 2 | Per-client branch | Event share of error 26% (panel 16%), lump share 32% (panel 27%) | A client-specific model does not beat the global one on old validation |
| Client 22 | 1 | Momentum 13/52 feature | Gain 8.1 (old validation 20.2), rho 0.59 | Gain disappears without one season (currently 7.7 and 7.9) |
| Client 22 | 2 | W2 holiday window | Gain 2.8 (old validation 3.5) | Gain disappears without one season |
| Client 22 | 3 | Regularisation or pooling | Ratio 0.53 | Stronger regularisation raises IS error without lowering OOS error |
| Client 30 | 1 | Momentum 13/52 feature | Gain 5.0 (old validation 7.0), rho 0.63 | Gain disappears without one season (currently 5.5 and 3.3) |
| Client 30 | 2 | Regularisation or pooling | Ratio 0.56 | As for Client 22 |
| Client 30 | 3 | Accept floor for part of the error | Zero-actual 22% plus new 12% plus reactivated 1% = 35%; OOS minus FLOOR 33.5 | A model closes the gap to FLOOR on old validation |
| Client 14 | 1 | Regularisation or pooling | Ratio 0.55, REF better than the GBM (107.1 against 117.6) | Stronger regularisation raises IS error without lowering OOS error |
| Client 14 | 2 | Accept floor for part of the error | Zero-actual cells 30% of error, floor shares 32% | A model closes the gap to FLOOR on old validation |
| WH177 | 1 | W2 holiday window | Gain 3.3 (old validation 5.9) | Gain disappears without one season |
| WH177 | 2 | Regularisation or pooling | Ratio 0.59 | As for Client 14 |
| Client 18 excl. WH177 | 1 | W2 holiday window | Gain 3.1 (old validation 3.1) | Gain disappears without one season |
| Client 18 excl. WH177 | 2 | Per-client branch | Event share 29% (panel 16%), lump share 31% | As for Client 18 |
| Client 18 excl. WH177 | 3 | Accept floor for part of the error | Floor shares 36%; OOS minus FLOOR 27.2 | A model closes the gap to FLOOR on old validation |
| Clients 41, 38, 42, 5, 16 | - | No fix passes the pre-registered rules | Client 38 and Client 16 have large level errors (oracle gain 17.5 and 36.2) without a qualifying signal or in-sample bias; Client 5 is underfit with series-mix error 45 | Not applicable |

Ranking caveat: the Client 22 and Client 30 momentum gains are the largest and replicate on old validation, but each is one test out of 96.
The next step for any of these must be a paired Before/After experiment on both splits, pre-registered separately.
None of the gains above is evidence for confirmation.

### Full tables

Client 0 is marked with * because its labels are not trusted at these origins (E4.0); it is shown for information only.

#### Reproduction check: refit GBM versus saved forecasts (selection origins)

Worst origin by sum of absolute differences: 0.000% of the saved forecast sum (all 29 origins checked).

| Origin | Sum abs diff / saved forecast sum | Total forecast diff | Cells within 1% |
| ---: | ---: | ---: | ---: |
| 66 | 0.000% | 0.000% | 100.0% |
| 68 | 0.000% | 0.000% | 100.0% |
| 70 | 0.000% | 0.000% | 100.0% |
| ... |  |  |  |
| 117 | 0.000% | 0.000% | 100.0% |
| 118 | 0.000% | 0.000% | 100.0% |

#### In-sample versus out-of-sample, GBM, old validation (4 origins)

OOS and REF and FLOOR are on modelled cells only (cells of series the GBM forecasts). All values are percent means over origins. IS is the in-sample VN1 averaged over training origins, then over origins. Verdict rules are the pre-registered ones. A verdict is marked robust when it agrees with the other split and with the IS of the latest training origin.

| Scope | Blend VN1 (all cells) | GBM OOS VN1 (all cells) | GBM OOS VN1 (modelled) | OOS MAE | OOS bias | IS VN1 | IS MAE | IS bias | Gap (OOS-IS) | Ratio IS/OOS | REF (best of mean13, median13) | FLOOR (oracle level) | Verdict | Tags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Full | 58.1 | 58.1 | 54.3 | 51.6 | -0.7 | 44.8 | 43.2 | -0.7 | 9.4 | 0.83 | 66.2 | 40.0 | underfit |  |
| Client 0* | 84.0 | 90.1 | 91.3 | 65.5 | 25.8 | 74.3 | 53.2 | 21.1 | 17.0 | 0.81 | 71.3 | 58.2 | underfit (robust) | no better than naive, level underfit |
| Client 18 | 71.2 | 72.0 | 68.6 | 51.6 | -16.9 | 46.0 | 43.2 | -1.3 | 22.6 | 0.67 | 81.4 | 49.6 | mixed (robust) |  |
| Client 41 | 35.5 | 38.8 | 38.6 | 31.8 | 0.6 | 35.1 | 31.5 | -0.3 | 3.5 | 0.91 | 43.7 | 23.4 | mixed (robust) |  |
| Client 14 | 125.2 | 130.9 | 136.5 | 97.0 | 20.6 | 66.2 | 63.7 | 0.2 | 70.3 | 0.48 | 121.7 | 77.6 | overfit (robust) | no better than naive |
| Client 38 | 42.6 | 42.0 | 40.1 | 26.0 | -14.1 | 29.0 | 23.2 | 0.4 | 11.2 | 0.72 | 50.3 | 13.6 | mixed (robust) |  |
| Client 22 | 63.6 | 62.1 | 61.8 | 37.8 | 0.1 | 30.8 | 25.4 | 1.1 | 31.1 | 0.50 | 73.9 | 23.3 | overfit (robust) |  |
| Client 30 | 91.9 | 95.7 | 84.1 | 67.8 | -3.9 | 55.3 | 50.1 | -0.2 | 28.9 | 0.66 | 156.4 | 61.9 | mixed |  |
| Client 42 | 55.8 | 55.3 | 46.2 | 37.3 | 2.7 | 46.2 | 41.5 | 1.5 | 0.1 | 1.00 | 61.4 | 29.0 | underfit |  |
| Client 5 | 67.7 | 69.4 | 69.7 | 61.9 | -1.5 | 73.5 | 69.3 | -2.5 | -3.8 | 1.06 | 92.1 | 45.9 | underfit (robust) |  |
| Client 16 | 98.6 | 105.7 | 105.7 | 74.9 | 20.5 | 64.8 | 57.0 | -2.1 | 40.9 | 0.61 | 122.6 | 52.6 | mixed |  |
| WH177 | 66.6 | 68.7 | 66.5 | 48.5 | -18.0 | 43.9 | 40.2 | -2.2 | 22.6 | 0.66 | 79.6 | 48.1 | mixed |  |
| Client 18 excl. WH177 | 94.4 | 93.1 | 86.6 | 68.0 | -10.8 | 63.3 | 58.2 | 3.8 | 23.2 | 0.73 | 101.3 | 60.9 | mixed (robust) |  |
| Rest (non-top-10) | 64.9 | 64.6 | 59.5 | 54.4 | 0.4 | 46.0 | 43.8 | -1.2 | 13.6 | 0.77 | 66.7 | 38.2 | underfit |  |

#### In-sample versus out-of-sample, GBM, selection (29 origins)

OOS and REF and FLOOR are on modelled cells only (cells of series the GBM forecasts). All values are percent means over origins. IS is the in-sample VN1 averaged over training origins, then over origins. Verdict rules are the pre-registered ones. A verdict is marked robust when it agrees with the other split and with the IS of the latest training origin.

| Scope | Blend VN1 (all cells) | GBM OOS VN1 (all cells) | GBM OOS VN1 (modelled) | OOS MAE | OOS bias | IS VN1 | IS MAE | IS bias | Gap (OOS-IS) | Ratio IS/OOS | REF (best of mean13, median13) | FLOOR (oracle level) | Verdict | Tags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Full | 64.0 | 64.4 | 61.2 | 52.7 | -5.5 | 44.2 | 42.7 | -0.7 | 17.0 | 0.72 | 68.5 | 40.9 | mixed |  |
| Client 0* | 80.7 | 80.1 | 81.4 | 61.1 | 20.3 | 84.2 | 55.1 | 29.0 | -2.8 | 1.03 | 76.9 | 57.7 | underfit (robust) | no better than naive, level underfit |
| Client 18 | 75.9 | 78.1 | 74.1 | 53.5 | -18.5 | 45.0 | 42.4 | -1.2 | 29.1 | 0.61 | 80.1 | 51.1 | mixed |  |
| Client 41 | 41.8 | 43.6 | 43.1 | 33.6 | -3.9 | 34.7 | 31.3 | -0.3 | 8.4 | 0.80 | 49.1 | 24.4 | mixed (robust) |  |
| Client 14 | 109.6 | 114.9 | 117.6 | 88.8 | 12.1 | 65.3 | 63.0 | -0.0 | 52.4 | 0.55 | 107.1 | 73.6 | overfit (robust) | no better than naive |
| Client 38 | 43.9 | 44.1 | 41.8 | 27.2 | -14.6 | 28.1 | 22.9 | -0.0 | 13.7 | 0.67 | 48.7 | 13.4 | mixed (robust) |  |
| Client 22 | 56.7 | 57.7 | 56.1 | 36.1 | -3.4 | 29.7 | 24.8 | 1.2 | 26.4 | 0.53 | 70.0 | 24.9 | overfit (robust) |  |
| Client 30 | 106.1 | 101.4 | 95.2 | 69.8 | -8.6 | 53.5 | 48.9 | -0.4 | 41.8 | 0.56 | 157.4 | 61.7 | overfit |  |
| Client 42 | 64.0 | 65.5 | 60.2 | 43.8 | 0.7 | 45.6 | 41.3 | 1.3 | 14.6 | 0.76 | 67.7 | 30.5 | underfit |  |
| Client 5 | 80.1 | 79.7 | 78.4 | 63.3 | -10.4 | 73.1 | 69.3 | -2.7 | 5.3 | 0.93 | 95.4 | 48.0 | underfit (robust) |  |
| Client 16 | 102.0 | 104.5 | 104.8 | 74.7 | 12.3 | 63.4 | 56.7 | -2.0 | 41.4 | 0.60 | 115.8 | 55.8 | mixed |  |
| WH177 | 72.4 | 75.2 | 72.5 | 50.8 | -20.0 | 42.8 | 39.4 | -2.0 | 29.7 | 0.59 | 78.1 | 49.6 | overfit |  |
| Client 18 excl. WH177 | 94.7 | 95.7 | 87.9 | 68.1 | -10.0 | 61.9 | 57.2 | 3.5 | 26.0 | 0.70 | 93.3 | 60.7 | mixed (robust) |  |
| Rest (non-top-10) | 67.1 | 69.0 | 64.0 | 55.3 | -1.6 | 45.4 | 43.4 | -1.2 | 18.6 | 0.71 | 67.0 | 38.5 | mixed |  |

#### Verdict robustness (selection IS, selection IS-latest, old validation)

| Scope | Revenue share (weeks <= 130) | IS | IS-latest | OOS | Ratio | Verdict (selection) | Verdict (old validation) | Verdict (selection, IS-latest) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Full | - | 44.2 | 41.5 | 61.2 | 0.72 | mixed | underfit | mixed |
| Client 0* | 32.0% | 84.2 | 82.6 | 81.4 | 1.03 | underfit | underfit | underfit |
| Client 18 | 13.3% | 45.0 | 43.9 | 74.1 | 0.61 | mixed | mixed | overfit |
| Client 41 | 8.5% | 34.7 | 31.2 | 43.1 | 0.80 | mixed | mixed | mixed |
| Client 14 | 6.8% | 65.3 | 67.9 | 117.6 | 0.55 | overfit | overfit | overfit |
| Client 38 | 5.7% | 28.1 | 25.2 | 41.8 | 0.67 | mixed | mixed | mixed |
| Client 22 | 5.6% | 29.7 | 29.9 | 56.1 | 0.53 | overfit | overfit | overfit |
| Client 30 | 5.3% | 53.5 | 54.8 | 95.2 | 0.56 | overfit | mixed | overfit |
| Client 42 | 3.7% | 45.6 | 33.5 | 60.2 | 0.76 | underfit | underfit | overfit |
| Client 5 | 3.2% | 73.1 | 62.4 | 78.4 | 0.93 | underfit | underfit | underfit |
| Client 16 | 2.3% | 63.4 | 58.7 | 104.8 | 0.60 | mixed | mixed | overfit |
| WH177 | - | 42.8 | 41.7 | 72.5 | 0.59 | overfit | mixed | overfit |
| Client 18 excl. WH177 | - | 61.9 | 61.1 | 87.9 | 0.70 | mixed | mixed | mixed |
| Rest (non-top-10) | - | 45.4 | 43.3 | 64.0 | 0.71 | mixed | underfit | mixed |

#### Full-panel in-sample VN1 (threshold for the underfit rule)

| Split | IS VN1 | IS-latest VN1 |
| --- | ---: | ---: |
| old validation | 44.8 | 42.2 |
| selection | 44.2 | 41.5 |

#### GBM out-of-sample MAE / bias / VN1 by target calendar quarter

Each cell is MAE / signed bias / VN1 in percent, aggregated within origin and period then averaged over origins. A star marks fewer than 3 origins. The last row gives origin counts (partial-horizon origins in brackets). 2023 is the single week 2023-01-02.

| Split | Scope | 2021Q4 | 2022Q1 | 2022Q2 | 2022Q3 | 2022Q4 | 2023Q1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Client 0* | - | n/a* | n/a* | 66.3 / 24.8 / 91.0* | 58.6 / 13.8 / 76.6* | 48.3 / 4.5 / 52.7* |
| old validation | Client 18 | - | 53.8 / -2.6 / 56.4* | 50.3 / -3.2 / 59.7* | 50.7 / -25.8 / 76.5* | 58.9 / -18.6 / 77.5* | 67.4 / -48.5 / 115.9* |
| old validation | Client 41 | - | 32.8 / 4.1 / 36.9* | 31.3 / -4.8 / 36.1* | 34.7 / -10.8 / 45.5* | 39.1 / 9.2 / 48.3* | 36.2 / -13.8 / 50.0* |
| old validation | Client 14 | - | 65.0 / -22.0 / 87.0* | 70.3 / -17.7 / 88.0* | 90.5 / 9.5 / 121.7* | 128.9 / 55.0 / 183.9* | 102.4 / 23.5 / 125.9* |
| old validation | Client 38 | - | 29.0 / -16.7 / 45.7* | 30.6 / -10.1 / 40.7* | 29.0 / -22.3 / 51.4* | 28.8 / -18.6 / 47.4* | 40.2 / -32.3 / 72.5* |
| old validation | Client 22 | - | 48.4 / 40.3 / 88.8* | 51.8 / 33.0 / 84.8* | 37.2 / -8.8 / 50.6* | 36.6 / -21.0 / 57.6* | 50.4 / -47.7 / 98.1* |
| old validation | Client 30 | - | 68.3 / 15.2 / 83.5* | 77.6 / 13.3 / 118.7* | 77.4 / -16.5 / 93.8* | 76.9 / -35.4 / 112.2* | 79.3 / -30.8 / 110.1* |
| old validation | Client 42 | - | 37.0 / 8.4 / 45.4* | 42.5 / 6.2 / 48.6* | 44.1 / -12.2 / 56.3* | 51.5 / -16.3 / 67.7* | 53.3 / -29.4 / 82.7* |
| old validation | Client 5 | - | 68.8 / 0.6 / 69.3* | 67.6 / -14.6 / 82.2* | 64.3 / -0.7 / 68.7* | 64.4 / 6.7 / 71.1* | 64.4 / 13.6 / 78.0* |
| old validation | Client 16 | - | 81.6 / 23.2 / 104.9* | 81.9 / 24.8 / 106.7* | 80.7 / 40.2 / 120.9* | 86.9 / 17.4 / 126.6* | 54.7 / -12.6 / 67.3* |
| old validation | WH177 | - | 50.1 / -4.6 / 54.7* | 45.4 / -5.7 / 52.8* | 46.7 / -25.7 / 72.4* | 54.3 / -15.4 / 71.4* | 65.6 / -49.1 / 114.7* |
| old validation | Client 18 excl. WH177 | - | 72.8 / 7.8 / 80.6* | 77.0 / 10.9 / 97.7* | 70.7 / -26.5 / 97.2* | 78.4 / -32.3 / 110.6* | 77.9 / -44.7 / 122.7* |
| old validation | Origins (partial horizon) | - | 1 (1) | 2 (2) | 2 (2) | 2 (2) | 1 (1) |
| selection | Client 0* | n/a | n/a | n/a | 64.0 / 21.7 / 85.7 | 58.2 / 10.7 / 70.7 | 48.3 / 4.5 / 52.7* |
| selection | Client 18 | 67.1 / -36.9 / 119.0 | 56.2 / -15.0 / 74.8 | 51.2 / -1.9 / 62.1 | 49.7 / -22.8 / 73.9 | 58.1 / -24.7 / 82.8 | 67.4 / -48.5 / 115.9* |
| selection | Client 41 | 48.3 / -11.9 / 78.3 | 33.1 / -3.8 / 41.0 | 28.5 / -6.6 / 35.2 | 32.6 / -6.6 / 42.8 | 38.5 / 7.8 / 46.4 | 36.2 / -13.8 / 50.0* |
| selection | Client 14 | 81.5 / 16.5 / 104.3 | 65.4 / -18.3 / 83.6 | 68.5 / -14.6 / 87.4 | 101.0 / 24.8 / 129.2 | 136.8 / 65.3 / 202.1 | 102.4 / 23.5 / 125.9* |
| selection | Client 38 | 29.9 / -0.7 / 42.3 | 33.1 / -21.2 / 56.3 | 26.8 / -9.9 / 36.7 | 24.2 / -17.6 / 41.9 | 26.9 / -16.6 / 43.5 | 40.2 / -32.3 / 72.5* |
| selection | Client 22 | 44.3 / -28.7 / 77.4 | 40.9 / 2.7 / 65.5 | 36.9 / 15.5 / 53.5 | 31.9 / -11.4 / 44.5 | 34.8 / -19.2 / 54.0 | 50.4 / -47.7 / 98.1* |
| selection | Client 30 | 80.4 / -44.1 / 150.6 | 71.3 / -0.8 / 104.3 | 61.5 / -5.9 / 78.9 | 75.4 / -11.8 / 94.6 | 77.9 / -31.6 / 109.5 | 79.3 / -30.8 / 110.1* |
| selection | Client 42 | 78.6 / 2.8 / 143.0 | 45.2 / -6.3 / 67.1 | 41.5 / 10.6 / 54.2 | 41.4 / -8.4 / 54.1 | 53.6 / -12.6 / 66.2 | 53.3 / -29.4 / 82.7* |
| selection | Client 5 | 92.6 / -6.7 / 146.2 | 68.3 / -26.7 / 95.1 | 57.6 / -15.8 / 73.5 | 54.8 / 1.6 / 60.9 | 66.2 / 2.7 / 70.9 | 64.4 / 13.6 / 78.0* |
| selection | Client 16 | 122.1 / 9.0 / 225.1 | 73.7 / 10.2 / 92.8 | 65.1 / 16.4 / 81.6 | 72.7 / 34.6 / 107.3 | 77.6 / 9.1 / 97.5 | 54.7 / -12.6 / 67.3* |
| selection | WH177 | 64.3 / -40.5 / 117.1 | 53.0 / -16.7 / 72.7 | 47.9 / -3.1 / 60.0 | 46.3 / -22.7 / 70.6 | 54.2 / -21.3 / 75.9 | 65.6 / -49.1 / 114.7* |
| selection | Client 18 excl. WH177 | 83.9 / -15.3 / 143.0 | 72.5 / -5.9 / 88.3 | 68.8 / 4.4 / 80.3 | 67.5 / -22.6 / 92.2 | 74.3 / -38.3 / 112.7 | 77.9 / -44.7 / 122.7* |
| selection | Origins (partial horizon) | 6 (6) | 13 (12) | 13 (12) | 13 (12) | 8 (7) | 1 (1) |

#### GBM out-of-sample MAE / bias / VN1 by target calendar year

Each cell is MAE / signed bias / VN1 in percent, aggregated within origin and period then averaged over origins. A star marks fewer than 3 origins. The last row gives origin counts (partial-horizon origins in brackets). 2023 is the single week 2023-01-02.

| Split | Scope | 2021 | 2022 | 2023 |
| --- | --- | ---: | ---: | ---: |
| old validation | Client 0* | - | 67.0 / 25.3 / 92.3 | 48.3 / 4.5 / 52.7* |
| old validation | Client 18 | - | 52.7 / -18.8 / 71.5 | 67.4 / -48.5 / 115.9* |
| old validation | Client 41 | - | 32.3 / 0.3 / 39.4 | 36.2 / -13.8 / 50.0* |
| old validation | Client 14 | - | 97.0 / 17.0 / 133.0 | 102.4 / 23.5 / 125.9* |
| old validation | Client 38 | - | 26.4 / -14.5 / 41.0 | 40.2 / -32.3 / 72.5* |
| old validation | Client 22 | - | 38.7 / -1.3 / 61.3 | 50.4 / -47.7 / 98.1* |
| old validation | Client 30 | - | 71.2 / -15.8 / 95.6 | 79.3 / -30.8 / 110.1* |
| old validation | Client 42 | - | 42.3 / -5.3 / 55.1 | 53.3 / -29.4 / 82.7* |
| old validation | Client 5 | - | 62.3 / -2.7 / 69.3 | 64.4 / 13.6 / 78.0* |
| old validation | Client 16 | - | 75.3 / 19.4 / 105.9 | 54.7 / -12.6 / 67.3* |
| old validation | WH177 | - | 49.1 / -19.0 / 68.1 | 65.6 / -49.1 / 114.7* |
| old validation | Client 18 excl. WH177 | - | 70.6 / -17.7 / 93.0 | 77.9 / -44.7 / 122.7* |
| old validation | Origins (partial horizon) | - | 4 (1) | 1 (1) |
| selection | Client 0* | n/a | 61.9 / 18.6 / 80.5 | 48.3 / 4.5 / 52.7* |
| selection | Client 18 | 67.1 / -36.9 / 119.0 | 54.5 / -18.3 / 74.4 | 67.4 / -48.5 / 115.9* |
| selection | Client 41 | 48.3 / -11.9 / 78.3 | 33.2 / -3.8 / 41.5 | 36.2 / -13.8 / 50.0* |
| selection | Client 14 | 81.5 / 16.5 / 104.3 | 87.6 / 7.2 / 114.9 | 102.4 / 23.5 / 125.9* |
| selection | Client 38 | 29.9 / -0.7 / 42.3 | 29.4 / -18.7 / 48.2 | 40.2 / -32.3 / 72.5* |
| selection | Client 22 | 44.3 / -28.7 / 77.4 | 37.5 / -4.3 / 57.2 | 50.4 / -47.7 / 98.1* |
| selection | Client 30 | 80.4 / -44.1 / 150.6 | 72.5 / -13.4 / 99.3 | 79.3 / -30.8 / 110.1* |
| selection | Client 42 | 78.6 / 2.8 / 143.0 | 46.2 / -6.4 / 63.3 | 53.3 / -29.4 / 82.7* |
| selection | Client 5 | 92.6 / -6.7 / 146.2 | 64.0 / -14.8 / 81.3 | 64.4 / 13.6 / 78.0* |
| selection | Client 16 | 122.1 / 9.0 / 225.1 | 73.8 / 16.5 / 97.1 | 54.7 / -12.6 / 67.3* |
| selection | WH177 | 64.3 / -40.5 / 117.1 | 51.2 / -18.5 / 71.0 | 65.6 / -49.1 / 114.7* |
| selection | Client 18 excl. WH177 | 83.9 / -15.3 / 143.0 | 71.0 / -16.7 / 92.7 | 77.9 / -44.7 / 122.7* |
| selection | Origins (partial horizon) | 6 (6) | 29 (7) | 1 (1) |

#### GBM in-sample MAE / bias / VN1 by target calendar quarter (units are training origin t and fit origin o)

Units are (fit origin, training origin) pairs; a training window crossing a quarter boundary contributes to both quarters. The number of units per quarter is large (at least 3) except at the edges.

| Split | Scope | 2021Q1 | 2021Q2 | 2021Q3 | 2021Q4 | 2022Q1 | 2022Q2 | 2022Q3 | 2022Q4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| old validation | Client 0* | - | - | - | - | - | - | 54.0 / 25.1 / 79.2 | 49.7 / -12.7 / 62.4 |
| old validation | Client 18 | 40.9 / -0.7 / 42.5 | 47.8 / -3.9 / 54.3 | 41.9 / 7.2 / 49.8 | 41.7 / -3.3 / 46.2 | 44.8 / -5.7 / 50.5 | 43.5 / 4.9 / 49.2 | 41.0 / -9.5 / 50.9 | 51.7 / 26.8 / 78.5 |
| old validation | Client 41 | 30.2 / 0.4 / 34.3 | 30.6 / -2.9 / 34.9 | 32.1 / 5.4 / 37.7 | 33.2 / -1.9 / 37.4 | 29.0 / 0.2 / 33.2 | 25.8 / -3.3 / 29.4 | 31.0 / -7.4 / 38.5 | 54.3 / 17.2 / 71.5 |
| old validation | Client 14 | 65.7 / 8.0 / 73.8 | 64.7 / 2.9 / 70.0 | 63.5 / -1.7 / 67.2 | 64.1 / 2.0 / 67.6 | 62.6 / -2.2 / 67.2 | 61.3 / -4.1 / 66.2 | 83.3 / 8.5 / 91.7 | 93.4 / 16.6 / 110.1 |
| old validation | Client 38 | 24.4 / -0.9 / 30.4 | 24.9 / -1.8 / 33.3 | 20.9 / 5.7 / 29.1 | 25.4 / 1.6 / 30.2 | 23.2 / -1.9 / 29.6 | 20.3 / 0.3 / 22.8 | 19.4 / -9.2 / 28.6 | 25.5 / -14.4 / 39.9 |
| old validation | Client 22 | 20.4 / -4.8 / 26.0 | 24.4 / 7.2 / 31.9 | 29.2 / 0.1 / 39.0 | 24.6 / 2.4 / 30.2 | 25.2 / -2.5 / 32.9 | 26.9 / 8.2 / 35.6 | 28.1 / -8.1 / 36.2 | 25.4 / -7.7 / 33.1 |
| old validation | Client 30 | 62.8 / -11.8 / 74.5 | 49.3 / 3.6 / 57.3 | 46.8 / 12.7 / 63.4 | 49.0 / -2.3 / 55.1 | 59.1 / 4.2 / 65.7 | 49.7 / -3.6 / 58.2 | 72.8 / 13.4 / 86.4 | 67.0 / -26.3 / 93.3 |
| old validation | Client 42 | 68.9 / 30.8 / 99.7 | 50.2 / 5.6 / 58.9 | 41.5 / -2.7 / 44.7 | 36.9 / 2.4 / 42.3 | 30.6 / -7.9 / 39.4 | 29.8 / 5.8 / 35.8 | 34.1 / -3.7 / 38.4 | 45.3 / 7.0 / 52.3 |
| old validation | Client 5 | 68.2 / 5.4 / 73.6 | 72.4 / -2.4 / 77.1 | 75.2 / -0.2 / 78.4 | 72.1 / -5.9 / 80.9 | 56.7 / -2.6 / 61.1 | 48.9 / -5.6 / 55.3 | 54.6 / 3.0 / 57.6 | 54.4 / 4.6 / 59.0 |
| old validation | Client 16 | 57.8 / -14.6 / 72.3 | 59.6 / -1.0 / 64.1 | 58.6 / 7.6 / 67.6 | 53.7 / -11.6 / 67.6 | 52.0 / -3.0 / 57.7 | 49.5 / 2.5 / 55.1 | 61.9 / 14.9 / 76.8 | 68.8 / 18.9 / 87.8 |
| old validation | WH177 | 39.9 / 1.1 / 42.1 | 45.3 / -4.5 / 54.2 | 39.0 / 6.3 / 46.2 | 38.1 / -5.5 / 44.2 | 41.9 / -6.3 / 48.4 | 40.4 / 5.4 / 46.4 | 38.4 / -10.1 / 49.0 | 46.1 / 25.6 / 71.8 |
| old validation | Client 18 excl. WH177 | 44.4 / -6.1 / 50.5 | 58.1 / -0.2 / 64.9 | 57.0 / 11.5 / 69.1 | 64.5 / 11.0 / 75.6 | 59.9 / -2.0 / 64.6 | 59.8 / 2.7 / 66.1 | 59.7 / -4.7 / 67.0 | 102.6 / 37.3 / 139.9 |
| selection | Client 0* | - | - | - | - | - | - | 55.1 / 29.1 / 84.1 | 49.7 / -12.7 / 62.4 |
| selection | Client 18 | 39.4 / -0.6 / 41.7 | 46.0 / -3.6 / 51.9 | 42.0 / 7.1 / 49.7 | 41.7 / -3.4 / 45.9 | 44.7 / -5.0 / 49.8 | 43.0 / 4.7 / 48.2 | 45.6 / -18.0 / 63.7 | 51.7 / 26.8 / 78.5 |
| selection | Client 41 | 29.9 / 1.1 / 33.7 | 30.2 / -3.0 / 34.2 | 31.4 / 4.7 / 36.5 | 33.7 / -1.5 / 38.1 | 28.5 / -0.1 / 32.6 | 24.9 / -2.6 / 28.2 | 32.5 / -11.9 / 44.5 | 54.3 / 17.2 / 71.5 |
| selection | Client 14 | 65.2 / 6.8 / 72.0 | 63.9 / 2.2 / 69.1 | 63.2 / -2.0 / 66.3 | 64.1 / 2.8 / 67.8 | 62.8 / -1.8 / 67.0 | 61.1 / -3.1 / 65.4 | 83.2 / 10.6 / 94.9 | 93.4 / 16.6 / 110.1 |
| selection | Client 38 | 25.2 / -1.8 / 30.6 | 24.2 / -2.4 / 31.8 | 20.2 / 4.5 / 27.5 | 25.1 / 0.4 / 30.2 | 23.9 / -1.7 / 30.3 | 21.3 / -1.9 / 24.6 | 20.7 / -12.0 / 32.7 | 25.5 / -14.4 / 39.9 |
| selection | Client 22 | 20.5 / -5.4 / 26.8 | 24.1 / 7.3 / 32.0 | 29.1 / 0.8 / 38.5 | 24.7 / 3.4 / 31.2 | 24.5 / -2.5 / 31.8 | 27.3 / 7.9 / 35.7 | 31.2 / -10.6 / 41.8 | 25.4 / -7.7 / 33.1 |
| selection | Client 30 | 62.4 / -10.5 / 72.9 | 47.3 / 2.2 / 54.2 | 46.0 / 11.3 / 61.1 | 48.8 / -2.2 / 54.5 | 59.0 / 4.1 / 64.8 | 50.2 / -3.5 / 58.8 | 73.3 / 20.1 / 93.5 | 67.0 / -26.3 / 93.3 |
| selection | Client 42 | 65.4 / 25.8 / 91.1 | 48.6 / 4.9 / 56.9 | 40.5 / -2.8 / 43.8 | 36.2 / 2.7 / 41.4 | 30.4 / -7.2 / 38.8 | 30.7 / 6.1 / 37.1 | 36.4 / -6.4 / 43.0 | 45.3 / 7.0 / 52.3 |
| selection | Client 5 | 66.9 / 4.6 / 71.6 | 71.2 / -2.9 / 75.4 | 74.3 / -1.0 / 77.1 | 71.7 / -7.2 / 80.2 | 56.7 / -2.6 / 61.5 | 49.0 / -4.9 / 54.3 | 57.7 / 5.2 / 63.0 | 54.4 / 4.6 / 59.0 |
| selection | Client 16 | 58.0 / -13.5 / 71.5 | 58.2 / -1.0 / 62.8 | 58.3 / 7.5 / 66.4 | 53.3 / -11.5 / 66.7 | 52.2 / -3.4 / 58.0 | 52.2 / 2.8 / 57.5 | 62.5 / 15.1 / 77.7 | 68.8 / 18.9 / 87.8 |
| selection | WH177 | 38.0 / 1.0 / 40.5 | 43.5 / -4.0 / 51.5 | 39.0 / 6.4 / 46.2 | 38.0 / -5.6 / 43.9 | 41.6 / -5.6 / 47.4 | 39.7 / 5.2 / 45.4 | 43.9 / -19.3 / 63.2 | 46.1 / 25.6 / 71.8 |
| selection | Client 18 excl. WH177 | 44.2 / -5.4 / 49.8 | 56.7 / -0.8 / 62.7 | 56.6 / 10.5 / 67.9 | 65.2 / 11.4 / 76.8 | 60.9 / -1.6 / 64.9 | 60.7 / 2.1 / 66.5 | 58.2 / -7.7 / 68.0 | 102.6 / 37.3 / 139.9 |

#### GBM MAE / bias / VN1 by horizon bucket, old validation (out-of-sample then in-sample)

| Scope | OOS h1-3 | OOS h4-6 | OOS h7-9 | OOS h10-13 | IS h1-3 | IS h4-6 | IS h7-9 | IS h10-13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0* | 61.0 / 41.5 / 102.5 | 75.2 / 13.4 / 88.6 | 71.2 / 36.8 / 108.0 | 62.6 / 22.6 / 85.2 | - | - | 50.2 / 29.6 / 79.8 | 54.1 / 18.4 / 72.5 |
| Client 18 | 50.5 / -23.5 / 75.5 | 46.5 / -10.0 / 56.5 | 51.9 / -21.0 / 72.9 | 58.2 / -13.7 / 71.9 | 36.9 / -1.8 / 42.8 | 42.0 / -0.4 / 48.2 | 44.6 / 0.1 / 51.6 | 47.9 / 2.0 / 55.8 |
| Client 41 | 26.2 / -3.5 / 35.3 | 28.7 / 0.0 / 35.2 | 33.0 / 3.3 / 41.5 | 38.7 / -0.2 / 45.8 | 25.9 / 0.6 / 30.6 | 30.5 / 0.3 / 35.5 | 32.5 / 0.1 / 37.3 | 35.3 / -0.7 / 41.5 |
| Client 14 | 86.8 / 17.5 / 113.2 | 97.7 / 18.4 / 135.3 | 96.0 / 11.6 / 133.2 | 103.9 / 20.9 / 144.3 | 62.8 / 1.1 / 70.1 | 64.1 / 1.4 / 70.5 | 64.3 / 1.5 / 71.2 | 65.9 / -0.1 / 71.6 |
| Client 38 | 17.3 / -6.8 / 24.7 | 24.8 / -11.6 / 36.4 | 29.1 / -17.6 / 46.7 | 32.7 / -20.8 / 53.5 | 18.4 / 2.0 / 23.6 | 21.9 / 1.2 / 27.9 | 24.2 / 0.2 / 31.9 | 26.9 / 0.1 / 36.2 |
| Client 22 | 29.1 / -3.6 / 44.2 | 36.9 / 4.7 / 53.5 | 42.7 / -0.2 / 70.5 | 45.4 / -1.2 / 73.6 | 20.3 / -2.2 / 25.9 | 23.8 / -0.3 / 29.4 | 26.8 / 2.3 / 36.0 | 31.1 / 6.3 / 42.8 |
| Client 30 | 61.8 / -16.0 / 79.2 | 69.1 / -15.0 / 84.1 | 73.4 / -8.9 / 106.5 | 80.6 / -6.8 / 116.5 | 44.0 / -6.6 / 55.1 | 50.5 / -0.5 / 62.2 | 53.3 / 4.0 / 66.6 | 58.6 / 13.8 / 77.7 |
| Client 42 | 29.9 / 0.1 / 41.9 | 40.4 / -5.3 / 58.6 | 44.2 / -7.0 / 56.6 | 49.6 / -6.6 / 60.1 | 36.0 / 2.9 / 45.5 | 42.4 / 4.9 / 53.0 | 44.4 / 3.9 / 55.2 | 43.4 / 0.6 / 50.0 |
| Client 5 | 51.9 / 4.6 / 61.5 | 58.1 / -4.4 / 66.6 | 64.5 / -6.9 / 73.0 | 69.3 / -1.7 / 78.7 | 56.0 / -0.6 / 61.7 | 68.9 / -1.3 / 76.5 | 72.5 / -2.0 / 78.6 | 74.6 / -2.5 / 82.9 |
| Client 16 | 53.0 / 15.2 / 73.6 | 71.2 / 24.2 / 97.8 | 78.5 / 20.8 / 110.0 | 88.0 / 22.3 / 126.0 | 45.0 / -1.5 / 52.2 | 55.7 / -0.2 / 64.3 | 60.5 / -0.3 / 70.2 | 65.4 / 0.3 / 77.8 |
| WH177 | 47.9 / -23.6 / 72.3 | 42.3 / -9.1 / 51.4 | 47.7 / -19.5 / 67.3 | 54.0 / -14.9 / 69.0 | 34.7 / -1.3 / 41.3 | 39.3 / -0.7 / 46.6 | 41.3 / -0.7 / 49.0 | 44.2 / 0.3 / 52.3 |
| Client 18 excl. WH177 | 63.1 / -20.8 / 88.9 | 66.5 / -13.8 / 83.2 | 69.9 / -26.5 / 97.1 | 80.8 / -7.0 / 97.2 | 48.6 / -2.8 / 55.1 | 56.1 / 2.7 / 62.5 | 61.3 / 5.5 / 71.8 | 68.1 / 11.8 / 81.3 |

#### GBM MAE / bias / VN1 by horizon bucket, selection (out-of-sample then in-sample)

| Scope | OOS h1-3 | OOS h4-6 | OOS h7-9 | OOS h10-13 | IS h1-3 | IS h4-6 | IS h7-9 | IS h10-13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0* | 61.8 / 28.5 / 90.3 | 61.7 / 14.5 / 79.4 | 63.3 / 20.3 / 84.3 | 61.3 / 17.5 / 80.3 | - | - | 50.2 / 29.6 / 79.8 | 55.1 / 25.7 / 80.8 |
| Client 18 | 46.8 / -14.2 / 67.6 | 52.4 / -18.8 / 74.2 | 56.1 / -18.5 / 78.0 | 59.2 / -20.4 / 80.8 | 36.7 / -1.7 / 42.0 | 41.6 / -0.2 / 47.6 | 43.9 / -0.0 / 50.9 | 47.5 / 1.8 / 55.0 |
| Client 41 | 26.8 / -2.7 / 34.9 | 32.3 / -6.0 / 42.0 | 35.7 / -4.6 / 46.4 | 38.7 / -4.0 / 49.1 | 25.9 / 1.1 / 30.5 | 30.1 / 0.5 / 34.7 | 32.5 / -0.1 / 37.5 | 35.2 / -0.9 / 41.3 |
| Client 14 | 78.4 / 6.9 / 101.6 | 85.8 / 9.0 / 112.6 | 93.5 / 14.3 / 129.3 | 101.8 / 20.0 / 143.5 | 62.6 / 1.1 / 69.2 | 63.1 / 1.1 / 69.2 | 63.7 / 1.2 / 70.0 | 65.0 / -0.3 / 70.5 |
| Client 38 | 20.0 / -4.3 / 29.2 | 25.3 / -11.8 / 37.1 | 30.3 / -18.0 / 48.4 | 33.9 / -23.5 / 57.4 | 18.5 / 1.3 / 23.8 | 21.9 / 1.0 / 27.7 | 24.1 / -0.1 / 31.3 | 26.6 / -0.5 / 35.5 |
| Client 22 | 27.3 / -3.1 / 38.1 | 35.6 / -3.8 / 53.8 | 40.6 / -4.6 / 64.2 | 43.9 / -3.7 / 70.4 | 19.8 / -2.6 / 25.3 | 23.0 / -0.4 / 28.5 | 26.2 / 2.4 / 34.4 | 31.3 / 7.2 / 43.1 |
| Client 30 | 59.7 / -17.8 / 86.2 | 69.8 / -17.0 / 96.7 | 75.4 / -12.4 / 108.3 | 84.4 / -6.0 / 121.6 | 43.9 / -7.0 / 54.6 | 48.9 / -0.7 / 59.2 | 52.0 / 3.5 / 65.0 | 57.0 / 13.5 / 75.0 |
| Client 42 | 35.5 / 4.1 / 51.5 | 42.8 / -4.8 / 60.2 | 49.2 / -7.2 / 69.3 | 54.1 / -7.0 / 72.7 | 36.1 / 2.6 / 45.1 | 42.7 / 4.5 / 53.5 | 44.0 / 4.0 / 54.4 | 43.3 / 0.4 / 49.8 |
| Client 5 | 52.3 / -4.1 / 68.4 | 61.9 / -12.9 / 78.3 | 67.5 / -15.5 / 85.8 | 70.3 / -13.4 / 87.7 | 56.0 / -0.3 / 61.3 | 68.9 / -2.1 / 76.2 | 72.7 / -2.5 / 78.8 | 75.1 / -2.7 / 82.9 |
| Client 16 | 57.7 / 8.7 / 82.8 | 70.1 / 10.4 / 99.3 | 79.3 / 17.6 / 111.3 | 87.4 / 22.0 / 121.3 | 45.2 / -1.5 / 52.3 | 55.8 / -0.3 / 63.4 | 60.1 / -0.7 / 69.0 | 64.8 / -0.0 / 76.4 |
| WH177 | 43.3 / -14.4 / 64.1 | 49.0 / -19.0 / 70.9 | 52.7 / -18.6 / 74.8 | 55.8 / -20.8 / 77.7 | 34.3 / -1.3 / 40.3 | 38.9 / -0.4 / 46.0 | 40.7 / -0.8 / 48.3 | 43.8 / 0.3 / 51.7 |
| Client 18 excl. WH177 | 63.8 / -11.8 / 86.8 | 69.4 / -16.0 / 92.8 | 72.5 / -16.8 / 96.6 | 76.4 / -17.1 / 100.4 | 48.5 / -2.5 / 55.3 | 55.5 / 2.5 / 61.2 | 60.3 / 5.2 / 69.7 | 66.9 / 11.0 / 79.2 |

#### GBM out-of-sample MAE / bias / VN1 by season stratum (revenue share; abs error share)

Event weeks follow the pre-registered E7.1 rule applied retrospectively to the target week (evaluation label, not a feature).

| Split | Scope | event weeks | non-event Q4 weeks | non-event non-Q4 weeks |
| --- | --- | ---: | ---: | ---: |
| old validation | Client 0* | 74.5 / -57.0 / 131.5 (4%; 4%) | 59.5 / 18.7 / 82.4 (25%; 25%) | 56.6 / 17.7 / 74.3 (21%; 21%) |
| old validation | Client 18 | 87.2 / -29.6 / 130.6 (20%; 22%) | 57.4 / -12.9 / 70.7 (12%; 12%) | 53.1 / -18.9 / 72.0 (69%; 66%) |
| old validation | Client 41 | 62.1 / -25.8 / 88.0 (2%; 4%) | 38.0 / 9.5 / 47.5 (23%; 23%) | 31.4 / -5.3 / 38.7 (75%; 73%) |
| old validation | Client 14 | 111.9 / 28.0 / 139.8 (8%; 7%) | 133.5 / 61.2 / 194.7 (18%; 20%) | 82.0 / 0.9 / 108.1 (73%; 73%) |
| old validation | Client 38 | 48.9 / -15.2 / 64.1 (1%; 1%) | 28.8 / -18.6 / 47.4 (24%; 23%) | 30.0 / -19.6 / 49.7 (75%; 75%) |
| old validation | Client 22 | 67.2 / -19.6 / 105.3 (7%; 10%) | 34.0 / -16.7 / 50.7 (18%; 16%) | 41.3 / -6.6 / 69.7 (75%; 75%) |
| old validation | Client 30 | 82.3 / -32.9 / 115.2 (23%; 23%) | 78.9 / -29.9 / 108.8 (6%; 6%) | 72.4 / -15.6 / 96.7 (71%; 71%) |
| old validation | Client 42 | 65.2 / -55.5 / 120.6 (8%; 10%) | 48.1 / -7.7 / 55.8 (17%; 15%) | 42.5 / -7.3 / 57.3 (75%; 75%) |
| old validation | Client 5 | 61.5 / -14.9 / 78.1 (12%; 13%) | 60.7 / 18.3 / 79.1 (16%; 15%) | 61.8 / -0.4 / 71.0 (73%; 73%) |
| old validation | Client 16 | 85.4 / -16.3 / 120.0 (17%; 18%) | 84.7 / 42.7 / 127.4 (12%; 12%) | 69.6 / 25.2 / 94.8 (71%; 70%) |
| old validation | WH177 | 64.4 / -55.7 / 120.1 (18%; 21%) | 54.4 / -12.8 / 68.9 (12%; 12%) | 49.9 / -19.7 / 69.5 (70%; 67%) |
| old validation | Client 18 excl. WH177 | 89.9 / -28.8 / 132.6 (26%; 26%) | 83.5 / -18.7 / 102.2 (10%; 10%) | 71.2 / -14.8 / 90.6 (64%; 64%) |
| selection | Client 0* | 78.6 / -64.5 / 143.1 (2%; 3%) | 58.2 / 15.0 / 74.2 (17%; 16%) | 61.4 / 24.1 / 85.5 (19%; 19%) |
| selection | Client 18 | 80.1 / -41.6 / 133.3 (22%; 26%) | 57.6 / -17.9 / 84.8 (15%; 15%) | 50.8 / -11.7 / 65.0 (63%; 59%) |
| selection | Client 41 | 61.2 / -31.5 / 92.8 (2%; 3%) | 41.8 / 0.2 / 58.8 (27%; 28%) | 31.8 / -4.9 / 39.6 (71%; 69%) |
| selection | Client 14 | 93.6 / 0.3 / 136.5 (6%; 5%) | 116.8 / 54.2 / 171.0 (20%; 23%) | 79.9 / -1.2 / 100.3 (73%; 72%) |
| selection | Client 38 | 50.0 / -21.1 / 75.2 (1%; 1%) | 28.2 / -9.7 / 43.0 (26%; 27%) | 28.8 / -18.6 / 47.6 (73%; 72%) |
| selection | Client 22 | 61.3 / -26.5 / 94.7 (7%; 9%) | 37.0 / -19.3 / 59.0 (23%; 22%) | 36.7 / -2.7 / 55.8 (70%; 69%) |
| selection | Client 30 | 82.1 / -43.5 / 125.6 (29%; 30%) | 75.7 / -29.0 / 117.6 (5%; 5%) | 69.8 / -12.0 / 95.9 (66%; 65%) |
| selection | Client 42 | 74.2 / -53.7 / 138.7 (10%; 13%) | 63.8 / 11.0 / 95.6 (20%; 19%) | 43.2 / -3.7 / 59.9 (70%; 68%) |
| selection | Client 5 | 65.7 / -36.1 / 102.9 (15%; 16%) | 75.9 / 20.5 / 107.8 (16%; 16%) | 61.2 / -13.6 / 80.1 (68%; 67%) |
| selection | Client 16 | 87.0 / -19.6 / 135.2 (16%; 17%) | 98.1 / 27.1 / 163.1 (18%; 19%) | 69.7 / 19.4 / 93.7 (65%; 64%) |
| selection | WH177 | 70.1 / -63.7 / 133.8 (20%; 24%) | 54.5 / -19.8 / 80.9 (15%; 16%) | 47.5 / -12.6 / 62.4 (64%; 60%) |
| selection | Client 18 excl. WH177 | 81.3 / -36.7 / 129.8 (28%; 29%) | 79.0 / -5.7 / 115.2 (12%; 13%) | 69.0 / -6.9 / 84.1 (60%; 58%) |

#### Error by cell type, old validation: share of abs error / share of revenue / contribution to bias (points)

OOS is restricted to modelled cells. IS is pooled over training origins; cell types are the same definitions (lump = at least 2 times the trailing 13-week mean; event = E7.1 rule). New (never sold) and not-launched series have no in-sample cells by construction.

| Scope | Zero-actual cells | Lump cells | Event-week cells | Reactivated series |
| --- | --- | --- | --- | --- |
| Client 0* | OOS 7% / 0% / 4.3; IS 10% / 0% / 5.2 | OOS 22% / 24% / -14.2; IS 20% / 18% / -10.5 | OOS 8% / 8% / -3.5; IS 6% / 4% / -3.1 | OOS 0% / 0% / 0.0; IS 0% / 0% / 0.0 |
| Client 18 | OOS 10% / 0% / 5.1; IS 13% / 0% / 5.8 | OOS 31% / 25% / -15.8; IS 27% / 24% / -10.2 | OOS 23% / 20% / -9.7; IS 22% / 20% / -3.5 | OOS 1% / 0% / 0.1; IS 1% / 1% / -0.1 |
| Client 41 | OOS 4% / 0% / 1.2; IS 6% / 0% / 2.0 | OOS 12% / 7% / -3.6; IS 17% / 12% / -5.1 | OOS 4% / 2% / -0.2; IS 2% / 1% / -0.2 | OOS 0% / 0% / 0.0; IS 1% / 0% / 0.0 |
| Client 14 | OOS 33% / 0% / 37.3; IS 24% / 0% / 15.5 | OOS 28% / 39% / -23.9; IS 31% / 34% / -19.5 | OOS 7% / 8% / 3.7; IS 7% / 8% / -1.2 | OOS 0% / 0% / 0.1; IS 1% / 0% / -0.2 |
| Client 38 | OOS 4% / 0% / 1.1; IS 5% / 0% / 1.1 | OOS 12% / 5% / -3.1; IS 11% / 6% / -2.1 | OOS 1% / 1% / -0.1; IS 1% / 1% / -0.0 | OOS 2% / 1% / -0.5; IS 1% / 0% / -0.3 |
| Client 22 | OOS 6% / 0% / 2.1; IS 4% / 0% / 1.0 | OOS 15% / 10% / -5.5; IS 15% / 11% / -3.2 | OOS 10% / 7% / -3.2; IS 9% / 8% / -0.7 | OOS 1% / 0% / 0.0; IS 0% / 0% / -0.0 |
| Client 30 | OOS 25% / 0% / 17.6; IS 22% / 0% / 10.9 | OOS 27% / 30% / -16.9; IS 32% / 42% / -12.2 | OOS 23% / 23% / -4.1; IS 33% / 39% / -1.4 | OOS 0% / 0% / 0.2; IS 2% / 1% / 0.0 |
| Client 42 | OOS 4% / 0% / 1.5; IS 8% / 0% / 3.3 | OOS 20% / 13% / -6.9; IS 23% / 23% / -7.0 | OOS 9% / 7% / -3.1; IS 13% / 14% / -1.3 | OOS 1% / 0% / -0.2; IS 0% / 0% / -0.0 |
| Client 5 | OOS 10% / 0% / 6.7; IS 19% / 0% / 12.5 | OOS 27% / 28% / -14.8; IS 36% / 43% / -22.0 | OOS 12% / 11% / -1.9; IS 20% / 19% / -3.9 | OOS 1% / 0% / 0.3; IS 3% / 3% / 0.0 |
| Client 16 | OOS 15% / 0% / 11.2; IS 15% / 0% / 8.4 | OOS 26% / 29% / -14.3; IS 36% / 42% / -18.4 | OOS 18% / 17% / -7.0; IS 20% / 20% / -2.9 | OOS 1% / 0% / 0.5; IS 1% / 1% / -0.0 |
| WH177 | OOS 7% / 0% / 3.3; IS 10% / 0% / 4.2 | OOS 31% / 24% / -15.1; IS 28% / 25% / -9.8 | OOS 22% / 18% / -9.0; IS 24% / 21% / -3.8 | OOS 1% / 0% / -0.1; IS 1% / 1% / -0.0 |
| Client 18 excl. WH177 | OOS 21% / 0% / 14.6; IS 23% / 0% / 13.5 | OOS 29% / 28% / -19.2; IS 22% / 23% / -11.9 | OOS 27% / 27% / -12.8; IS 18% / 18% / -1.6 | OOS 2% / 0% / 1.1; IS 4% / 2% / -0.6 |
| Full | OOS 14% / 0% / 7.2; IS 15% / 0% / 6.5 | OOS 24% / 20% / -11.9; IS 27% / 24% / -10.3 | OOS 13% / 10% / -3.3; IS 16% / 14% / -1.7 | OOS 1% / 0% / -0.0; IS 1% / 1% / -0.1 |

#### Error by cell type, selection: share of abs error / share of revenue / contribution to bias (points)

OOS is restricted to modelled cells. IS is pooled over training origins; cell types are the same definitions (lump = at least 2 times the trailing 13-week mean; event = E7.1 rule). New (never sold) and not-launched series have no in-sample cells by construction.

| Scope | Zero-actual cells | Lump cells | Event-week cells | Reactivated series |
| --- | --- | --- | --- | --- |
| Client 0* | OOS 7% / 0% / 4.1; IS 9% / 0% / 5.1 | OOS 23% / 21% / -13.7; IS 17% / 16% / -9.4 | OOS 7% / 6% / -3.4; IS 6% / 4% / -3.3 | OOS 0% / 0% / -0.0; IS 0% / 0% / 0.0 |
| Client 18 | OOS 9% / 0% / 4.9; IS 14% / 0% / 5.8 | OOS 32% / 25% / -17.6; IS 26% / 24% / -9.9 | OOS 26% / 22% / -12.6; IS 21% / 19% / -3.2 | OOS 1% / 0% / -0.1; IS 1% / 1% / -0.1 |
| Client 41 | OOS 3% / 0% / 1.2; IS 7% / 0% / 2.1 | OOS 15% / 9% / -5.3; IS 17% / 12% / -5.1 | OOS 3% / 2% / -0.5; IS 2% / 1% / -0.2 | OOS 0% / 0% / 0.0; IS 1% / 0% / 0.0 |
| Client 14 | OOS 30% / 0% / 30.4; IS 24% / 0% / 15.3 | OOS 29% / 37% / -23.4; IS 31% / 34% / -19.4 | OOS 5% / 6% / -0.0; IS 7% / 8% / -1.2 | OOS 0% / 0% / -0.1; IS 1% / 0% / -0.2 |
| Client 38 | OOS 4% / 0% / 1.0; IS 5% / 0% / 1.0 | OOS 11% / 5% / -2.8; IS 11% / 6% / -2.2 | OOS 1% / 1% / -0.1; IS 1% / 1% / -0.0 | OOS 3% / 1% / -0.6; IS 2% / 0% / -0.3 |
| Client 22 | OOS 6% / 0% / 2.0; IS 4% / 0% / 1.0 | OOS 15% / 10% / -5.0; IS 14% / 11% / -3.1 | OOS 9% / 7% / -2.7; IS 9% / 8% / -0.7 | OOS 0% / 0% / -0.0; IS 0% / 0% / 0.0 |
| Client 30 | OOS 22% / 0% / 15.4; IS 22% / 0% / 10.8 | OOS 32% / 33% / -22.1; IS 32% / 40% / -12.2 | OOS 29% / 28% / -10.8; IS 32% / 37% / -1.3 | OOS 1% / 0% / 0.0; IS 2% / 1% / 0.0 |
| Client 42 | OOS 3% / 0% / 1.1; IS 9% / 0% / 3.5 | OOS 22% / 16% / -8.5; IS 23% / 24% / -7.2 | OOS 12% / 9% / -4.4; IS 12% / 14% / -1.3 | OOS 0% / 0% / -0.1; IS 0% / 0% / -0.0 |
| Client 5 | OOS 10% / 0% / 6.3; IS 19% / 0% / 12.9 | OOS 31% / 31% / -18.8; IS 37% / 44% / -22.3 | OOS 15% / 15% / -5.6; IS 19% / 19% / -3.8 | OOS 2% / 1% / -0.1; IS 3% / 2% / -0.0 |
| Client 16 | OOS 14% / 0% / 10.0; IS 15% / 0% / 8.4 | OOS 30% / 31% / -17.4; IS 36% / 41% / -17.9 | OOS 17% / 16% / -6.2; IS 19% / 19% / -2.7 | OOS 1% / 0% / 0.6; IS 1% / 1% / -0.0 |
| WH177 | OOS 7% / 0% / 3.2; IS 11% / 0% / 4.3 | OOS 33% / 25% / -17.0; IS 27% / 24% / -9.5 | OOS 25% / 21% / -12.4; IS 23% / 20% / -3.6 | OOS 1% / 0% / -0.1; IS 1% / 1% / -0.0 |
| Client 18 excl. WH177 | OOS 20% / 0% / 14.0; IS 23% / 0% / 13.4 | OOS 31% / 29% / -20.2; IS 22% / 22% / -11.5 | OOS 29% / 28% / -13.2; IS 17% / 17% / -1.4 | OOS 3% / 1% / 0.1; IS 4% / 2% / -0.5 |
| Full | OOS 13% / 0% / 6.7; IS 15% / 0% / 6.5 | OOS 27% / 21% / -13.8; IS 27% / 24% / -10.2 | OOS 15% / 12% / -5.4; IS 16% / 13% / -1.6 | OOS 1% / 0% / -0.1; IS 1% / 1% / -0.1 |

#### Demand class, old validation: share of abs error / share of revenue

Class assigned by the repo at the origin (OOS) or at the training origin (IS). Modelled cells only.

| Scope | smooth | erratic | intermittent | lumpy | new |
| --- | --- | --- | --- | --- | --- |
| Client 0* | OOS 0%/0% ; IS 65%/71% | OOS 0%/0% ; IS 33%/27% | OOS 0%/0% ; IS 0%/0% | OOS 0%/0% ; IS 0%/0% | OOS 50%/50% ; IS 2%/2% |
| Client 18 | OOS 33%/44% ; IS 32%/44% | OOS 39%/36% ; IS 31%/31% | OOS 3%/2% ; IS 3%/2% | OOS 9%/6% ; IS 7%/5% | OOS 17%/12% ; IS 26%/17% |
| Client 41 | OOS 70%/80% ; IS 71%/79% | OOS 20%/14% ; IS 13%/12% | OOS 3%/1% ; IS 3%/1% | OOS 2%/1% ; IS 2%/1% | OOS 6%/4% ; IS 11%/7% |
| Client 14 | OOS 29%/35% ; IS 26%/33% | OOS 18%/19% ; IS 17%/21% | OOS 26%/24% ; IS 30%/25% | OOS 20%/18% ; IS 18%/14% | OOS 6%/4% ; IS 8%/7% |
| Client 38 | OOS 64%/77% ; IS 52%/65% | OOS 8%/7% ; IS 13%/10% | OOS 6%/5% ; IS 1%/1% | OOS 3%/1% ; IS 1%/0% | OOS 19%/10% ; IS 33%/23% |
| Client 22 | OOS 67%/77% ; IS 54%/55% | OOS 9%/7% ; IS 4%/4% | OOS 2%/1% ; IS 1%/0% | OOS 2%/1% ; IS 1%/0% | OOS 21%/15% ; IS 40%/41% |
| Client 30 | OOS 6%/8% ; IS 1%/1% | OOS 45%/56% ; IS 31%/49% | OOS 3%/2% ; IS 4%/3% | OOS 20%/15% ; IS 20%/15% | OOS 26%/19% ; IS 44%/31% |
| Client 42 | OOS 38%/46% ; IS 30%/35% | OOS 37%/37% ; IS 37%/41% | OOS 2%/2% ; IS 1%/1% | OOS 2%/1% ; IS 7%/7% | OOS 21%/14% ; IS 25%/16% |
| Client 5 | OOS 19%/25% ; IS 25%/30% | OOS 40%/44% ; IS 36%/36% | OOS 2%/2% ; IS 4%/4% | OOS 33%/24% ; IS 26%/23% | OOS 6%/4% ; IS 9%/6% |
| Client 16 | OOS 19%/32% ; IS 18%/24% | OOS 55%/49% ; IS 47%/47% | OOS 2%/3% ; IS 4%/4% | OOS 16%/11% ; IS 12%/12% | OOS 7%/5% ; IS 19%/13% |
| WH177 | OOS 34%/44% ; IS 32%/43% | OOS 43%/39% ; IS 36%/35% | OOS 2%/2% ; IS 2%/1% | OOS 6%/4% ; IS 5%/5% | OOS 16%/11% ; IS 25%/16% |
| Client 18 excl. WH177 | OOS 30%/40% ; IS 34%/49% | OOS 23%/23% ; IS 14%/13% | OOS 6%/5% ; IS 8%/6% | OOS 19%/15% ; IS 12%/9% | OOS 22%/17% ; IS 31%/23% |

#### Demand class, selection: share of abs error / share of revenue

Class assigned by the repo at the origin (OOS) or at the training origin (IS). Modelled cells only.

| Scope | smooth | erratic | intermittent | lumpy | new |
| --- | --- | --- | --- | --- | --- |
| Client 0* | OOS 0%/0% ; IS 63%/70% | OOS 0%/0% ; IS 35%/28% | OOS 0%/0% ; IS 0%/0% | OOS 0%/0% ; IS 0%/0% | OOS 36%/36% ; IS 2%/2% |
| Client 18 | OOS 32%/42% ; IS 33%/45% | OOS 40%/38% ; IS 31%/30% | OOS 3%/2% ; IS 3%/2% | OOS 9%/6% ; IS 6%/5% | OOS 17%/12% ; IS 27%/18% |
| Client 41 | OOS 68%/78% ; IS 72%/79% | OOS 21%/15% ; IS 13%/11% | OOS 2%/1% ; IS 3%/1% | OOS 2%/1% ; IS 2%/1% | OOS 7%/5% ; IS 11%/7% |
| Client 14 | OOS 29%/36% ; IS 25%/33% | OOS 17%/19% ; IS 17%/22% | OOS 26%/23% ; IS 31%/25% | OOS 21%/18% ; IS 18%/13% | OOS 6%/4% ; IS 9%/7% |
| Client 38 | OOS 62%/75% ; IS 51%/63% | OOS 9%/8% ; IS 13%/11% | OOS 4%/4% ; IS 1%/1% | OOS 4%/1% ; IS 1%/0% | OOS 22%/12% ; IS 35%/25% |
| Client 22 | OOS 61%/71% ; IS 54%/55% | OOS 8%/7% ; IS 4%/3% | OOS 2%/1% ; IS 1%/0% | OOS 2%/1% ; IS 1%/0% | OOS 28%/22% ; IS 40%/41% |
| Client 30 | OOS 5%/8% ; IS 1%/1% | OOS 43%/52% ; IS 30%/49% | OOS 3%/2% ; IS 4%/3% | OOS 17%/13% ; IS 21%/16% | OOS 32%/25% ; IS 43%/30% |
| Client 42 | OOS 36%/44% ; IS 29%/34% | OOS 41%/39% ; IS 37%/41% | OOS 2%/2% ; IS 1%/1% | OOS 3%/2% ; IS 7%/8% | OOS 18%/14% ; IS 26%/16% |
| Client 5 | OOS 19%/25% ; IS 26%/31% | OOS 39%/42% ; IS 36%/36% | OOS 3%/3% ; IS 4%/4% | OOS 33%/25% ; IS 25%/23% | OOS 6%/4% ; IS 9%/6% |
| Client 16 | OOS 19%/30% ; IS 19%/24% | OOS 54%/49% ; IS 46%/47% | OOS 4%/4% ; IS 4%/4% | OOS 15%/11% ; IS 11%/12% | OOS 7%/6% ; IS 20%/14% |
| WH177 | OOS 32%/42% ; IS 32%/44% | OOS 44%/41% ; IS 35%/34% | OOS 2%/2% ; IS 2%/1% | OOS 6%/5% ; IS 5%/4% | OOS 15%/11% ; IS 26%/17% |
| Client 18 excl. WH177 | OOS 29%/40% ; IS 34%/49% | OOS 23%/23% ; IS 14%/12% | OOS 7%/5% ; IS 9%/6% | OOS 20%/15% ; IS 11%/8% | OOS 21%/16% ; IS 32%/24% |

#### Level versus shape (GBM, all valid cells)

VN1 = 2 x abs bias + weekly profile + series mix. The oracle gain rescales the scope forecast of each origin to its actual total (not achievable).

| Split | Scope | VN1 | Level (2 x abs bias) | Weekly profile | Series mix | Exact-level oracle gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| old validation | Client 0* | 90.1 | 48.3 | 7.5 | 34.3 | 35.9 |
| old validation | Client 18 | 72.0 | 38.2 | 2.8 | 31.0 | 16.5 |
| old validation | Client 41 | 38.8 | 13.0 | 2.7 | 23.1 | 7.2 |
| old validation | Client 14 | 130.9 | 69.7 | 2.1 | 59.0 | 46.2 |
| old validation | Client 38 | 42.0 | 30.2 | 0.5 | 11.2 | 16.7 |
| old validation | Client 22 | 62.1 | 46.2 | 0.3 | 15.5 | 29.9 |
| old validation | Client 30 | 95.7 | 49.0 | 3.5 | 43.2 | 20.1 |
| old validation | Client 42 | 55.3 | 25.8 | 1.0 | 28.4 | 11.0 |
| old validation | Client 5 | 69.4 | 14.2 | 3.1 | 52.2 | 7.4 |
| old validation | Client 16 | 105.7 | 61.1 | 1.6 | 43.0 | 37.8 |
| old validation | WH177 | 68.7 | 38.6 | 2.6 | 27.4 | 16.8 |
| old validation | Client 18 excl. WH177 | 93.1 | 44.9 | 2.9 | 45.4 | 19.6 |
| selection | Client 0* | 80.1 | 36.8 | 10.1 | 33.3 | 26.9 |
| selection | Client 18 | 78.1 | 46.0 | 3.3 | 28.8 | 20.2 |
| selection | Client 41 | 43.6 | 19.1 | 1.5 | 23.0 | 9.8 |
| selection | Client 14 | 114.9 | 52.9 | 7.8 | 54.1 | 33.7 |
| selection | Client 38 | 44.1 | 31.8 | 1.6 | 10.8 | 17.5 |
| selection | Client 22 | 57.7 | 40.4 | 1.0 | 16.3 | 24.3 |
| selection | Client 30 | 101.4 | 57.7 | 4.5 | 39.3 | 28.7 |
| selection | Client 42 | 65.5 | 36.6 | 1.7 | 27.2 | 19.2 |
| selection | Client 5 | 79.7 | 31.4 | 3.3 | 45.0 | 13.4 |
| selection | Client 16 | 104.5 | 59.1 | 3.7 | 41.6 | 36.2 |
| selection | WH177 | 75.2 | 46.6 | 3.5 | 25.1 | 20.9 |
| selection | Client 18 excl. WH177 | 95.7 | 49.0 | 4.4 | 42.4 | 20.8 |

#### Residual structure, old validation: share of GBM absolute error carried by the top series, products and warehouses

Per-series absolute error is pooled over the origins of the split (all valid cells for OOS; training cells of the fits for IS).

| Scope | Series with error | OOS top 1% series | OOS top 5% | OOS top 20% | IS top 1% | IS top 5% | IS top 20% | OOS top 10 products (of n) | OOS top 3 warehouses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Client 0* | 778 | 34% | 66% | 90% | 35% | 66% | 89% | 40% of 349 | WH3 42%, WH121 20%, WH242 17% |
| Client 18 | 543 | 25% | 53% | 86% | 23% | 52% | 83% | 40% of 306 | WH177 78%, WH65 13%, WH51 5% |
| Client 41 | 631 | 34% | 57% | 84% | 26% | 53% | 81% | 41% of 533 | WH2 13%, WH228 13%, WH206 10% |
| Client 14 | 273 | 7% | 18% | 45% | 5% | 14% | 41% | 15% of 273 | WH198 100% |
| Client 38 | 77 | 10% | 26% | 61% | 12% | 23% | 58% | 64% of 41 | WH68 38%, WH298 29%, WH63 27% |
| Client 22 | 381 | 29% | 58% | 83% | 31% | 55% | 85% | 55% of 89 | WH265 75%, WH295 7%, WH80 6% |
| Client 30 | 248 | 8% | 26% | 61% | 6% | 22% | 60% | 21% of 248 | WH186 100% |
| Client 42 | 227 | 18% | 37% | 67% | 10% | 34% | 66% | 39% of 184 | WH156 25%, WH153 20%, WH90 15% |
| Client 5 | 627 | 9% | 25% | 57% | 7% | 24% | 55% | 16% of 468 | WH58 33%, WH56 25%, WH10 19% |
| Client 16 | 386 | 22% | 56% | 88% | 22% | 52% | 87% | 47% of 326 | WH140 24%, WH99 20%, WH17 13% |
| WH177 | 160 | 14% | 38% | 71% | 15% | 40% | 70% | 44% of 160 | WH177 100% |
| Client 18 excl. WH177 | 383 | 15% | 46% | 82% | 18% | 43% | 80% | 35% of 265 | WH65 58%, WH51 24%, WH336 7% |

#### Residual structure, selection: share of GBM absolute error carried by the top series, products and warehouses

Per-series absolute error is pooled over the origins of the split (all valid cells for OOS; training cells of the fits for IS).

| Scope | Series with error | OOS top 1% series | OOS top 5% | OOS top 20% | IS top 1% | IS top 5% | IS top 20% | OOS top 10 products (of n) | OOS top 3 warehouses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Client 0* | 778 | 35% | 66% | 90% | 32% | 64% | 88% | 41% of 349 | WH3 40%, WH121 21%, WH242 17% |
| Client 18 | 557 | 25% | 52% | 86% | 23% | 52% | 83% | 38% of 315 | WH177 79%, WH65 12%, WH51 6% |
| Client 41 | 631 | 37% | 61% | 86% | 26% | 52% | 81% | 44% of 533 | WH2 15%, WH228 15%, WH206 10% |
| Client 14 | 273 | 7% | 18% | 45% | 5% | 14% | 41% | 15% of 273 | WH198 100% |
| Client 38 | 77 | 8% | 24% | 61% | 12% | 24% | 59% | 65% of 41 | WH68 40%, WH298 30%, WH63 24% |
| Client 22 | 383 | 29% | 57% | 84% | 32% | 56% | 86% | 56% of 91 | WH265 73%, WH80 8%, WH295 7% |
| Client 30 | 258 | 10% | 30% | 68% | 6% | 22% | 60% | 25% of 258 | WH186 100% |
| Client 42 | 227 | 13% | 33% | 65% | 10% | 35% | 67% | 33% of 184 | WH156 23%, WH153 23%, WH90 20% |
| Client 5 | 630 | 9% | 25% | 57% | 7% | 24% | 55% | 16% of 470 | WH58 33%, WH56 25%, WH10 19% |
| Client 16 | 404 | 25% | 57% | 88% | 21% | 52% | 87% | 47% of 341 | WH140 24%, WH99 18%, WH17 14% |
| WH177 | 164 | 15% | 40% | 70% | 15% | 40% | 70% | 42% of 164 | WH177 100% |
| Client 18 excl. WH177 | 393 | 13% | 43% | 81% | 19% | 44% | 81% | 32% of 272 | WH65 57%, WH51 27%, WH336 7% |

#### Signal tests: Spearman rho ; cross-fit VN1 gain on selection (points); PASS = pre-registered association, gain, sign and season checks all hold

Weekly signals W1 to W3 use n = 65 target weeks (rho threshold 0.30, halves 0.15); origin signals O1 to O4 use 29 origins (22 for O3; rho threshold 0.45, halves 0.20). Gain is the client selection VN1 before minus after a two-fold temporal cross-fit multiplicative correction. 96 tests are run, so isolated passes should be read with multiple-testing caution.

| Scope | W1 prior-year event | W2 holiday ISO 46-49 | W3a day>=22 | W3b day<=7 | O1 momentum 4/13 | O2 momentum 13/52 | O3 lagged bias | O4 lump breadth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0* | 0.09 ; 0.0 | -0.14 ; 0.0 | 0.35 ; 0.0 | 0.00 ; 0.0 | -0.02 ; -12.1 | 0.18 ; -11.9 | n/a ; n/a | -0.18 ; -33.4 |
| Client 18 | 0.28 ; 3.0 | 0.38 ; 3.7 PASS | -0.06 ; 2.7 | 0.04 ; 1.2 | 0.20 ; -11.6 | 0.83 ; -26.3 | -0.15 ; -5.8 | 0.10 ; -19.1 |
| Client 41 | -0.03 ; -5.9 | -0.01 ; -9.6 | -0.05 ; -0.2 | 0.05 ; -0.2 | -0.11 ; -4.4 | 0.50 ; -1.3 | -0.58 ; -3.3 | 0.05 ; -0.6 |
| Client 14 | 0.06 ; -5.6 | -0.16 ; -3.6 | 0.25 ; -12.0 | -0.11 ; -1.5 | -0.12 ; -0.7 | -0.04 ; -9.6 | 0.33 ; 5.8 | 0.12 ; 1.1 |
| Client 38 | 0.12 ; 0.0 | -0.01 ; 0.7 | 0.26 ; 5.0 | -0.07 ; 1.9 | 0.50 ; -0.2 | 0.37 ; -14.0 | -0.75 ; -0.8 | 0.21 ; -1.1 |
| Client 22 | 0.29 ; 2.8 | 0.41 ; 2.8 PASS | 0.07 ; -4.2 | -0.04 ; -1.8 | -0.04 ; -1.3 | 0.59 ; 8.1 PASS | -0.07 ; -37.6 | -0.28 ; -12.3 |
| Client 30 | 0.53 ; -27.4 | 0.33 ; -10.9 | -0.06 ; 0.2 | 0.00 ; -0.2 | -0.13 ; -1.6 | 0.63 ; 5.0 PASS | -0.45 ; -13.2 | -0.18 ; -2.4 |
| Client 42 | 0.43 ; 1.2 | 0.44 ; -0.4 | 0.07 ; 0.2 | 0.14 ; 0.4 | -0.04 ; -12.7 | 0.55 ; -3.9 | -0.30 ; 0.9 | -0.30 ; -1.6 |
| Client 5 | 0.12 ; -12.5 | 0.22 ; -5.2 | -0.03 ; -2.2 | 0.06 ; -3.2 | -0.24 ; -11.1 | 0.20 ; -0.9 | 0.17 ; -1.5 | -0.47 ; -0.7 |
| Client 16 | 0.30 ; -5.3 | 0.43 ; -18.8 | -0.14 ; 10.5 | 0.14 ; -1.5 | -0.10 ; -37.3 | -0.03 ; -27.5 | -0.23 ; -13.9 | -0.19 ; -23.3 |
| WH177 | 0.44 ; 1.7 | 0.36 ; 3.3 PASS | -0.08 ; 2.8 | 0.02 ; 1.2 | 0.24 ; -9.5 | 0.80 ; -24.4 | -0.17 ; -0.5 | 0.20 ; -15.8 |
| Client 18 excl. WH177 | 0.32 ; -2.9 | 0.42 ; 3.1 PASS | 0.02 ; -2.3 | 0.11 ; 0.7 | -0.02 ; -6.4 | 0.75 ; -6.9 | 0.03 ; -78.3 | -0.08 ; 2.8 |

#### Signal details for tests passing association or gain

| Scope | Signal | rho | rho half 1 | rho half 2 | Association | Gain selection | Gain old validation | Gain excl. 2021Q4 | Gain excl. 2022Q4 | Beta sign flips | Gain level | Verdict |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Client 18 | W1 prior-year event | 0.28 | 0.47 | 0.08 | False | 2.97 | 7.13 | 1.99 | 1.07 | False | plausible | fail |
| Client 18 | W2 holiday ISO 46-49 | 0.38 | 0.55 | 0.24 | True | 3.68 | 5.88 | 2.44 | 1.28 | False | plausible | PASS |
| Client 18 | W3a day>=22 | -0.06 | 0.06 | -0.20 | False | 2.72 | 2.60 | 2.35 | 0.95 | False | plausible | fail |
| Client 18 | O2 momentum 13/52 | 0.83 | 0.59 | 0.55 | True | -26.29 | -37.00 | -33.38 | -32.18 | False | no | fail |
| Client 41 | O3 lagged bias | -0.58 | -0.66 | -0.36 | True | -3.33 | -4.19 | -3.33 | -4.21 | False | no | fail |
| Client 14 | O3 lagged bias | 0.33 | -0.84 | 0.69 | False | 5.77 | 12.11 | 5.77 | -4.00 | False | strong | fail |
| Client 38 | W3a day>=22 | 0.26 | 0.35 | 0.17 | False | 4.96 | 4.78 | 4.50 | 4.43 | False | plausible | fail |
| Client 38 | O1 momentum 4/13 | 0.50 | 0.54 | 0.58 | True | -0.24 | -0.05 | 0.47 | 0.06 | True | no | fail |
| Client 38 | O3 lagged bias | -0.75 | -0.60 | -0.88 | True | -0.84 | 0.82 | -0.84 | -0.67 | False | no | fail |
| Client 22 | W1 prior-year event | 0.29 | 0.35 | -0.00 | False | 2.79 | 1.87 | 1.41 | -2.44 | False | plausible | fail |
| Client 22 | W2 holiday ISO 46-49 | 0.41 | 0.51 | 0.28 | True | 2.76 | 3.52 | 1.75 | 1.05 | False | plausible | PASS |
| Client 22 | O2 momentum 13/52 | 0.59 | 0.78 | 0.49 | True | 8.11 | 20.15 | 7.71 | 7.92 | False | strong | PASS |
| Client 30 | W1 prior-year event | 0.53 | 0.72 | 0.37 | True | -27.37 | -32.61 | -27.60 | -10.84 | False | no | fail |
| Client 30 | O2 momentum 13/52 | 0.63 | 0.90 | 0.57 | True | 5.01 | 6.97 | 5.52 | 3.29 | False | strong | PASS |
| Client 42 | W2 holiday ISO 46-49 | 0.44 | 0.51 | 0.30 | True | -0.44 | 1.63 | -0.14 | -0.30 | True | no | fail |
| Client 42 | O2 momentum 13/52 | 0.55 | 0.70 | 0.25 | True | -3.91 | -1.15 | -3.54 | -5.42 | True | no | fail |
| Client 5 | O4 lump breadth | -0.47 | -0.33 | -0.37 | True | -0.72 | -0.43 | -1.34 | -0.75 | True | no | fail |
| Client 16 | W2 holiday ISO 46-49 | 0.43 | 0.53 | 0.36 | True | -18.78 | -15.55 | -18.00 | -0.80 | True | no | fail |
| Client 16 | W3a day>=22 | -0.14 | 0.02 | -0.28 | False | 10.52 | 13.45 | 10.91 | 12.32 | False | strong | fail |
| WH177 | W1 prior-year event | 0.44 | 0.67 | 0.21 | True | 1.67 | 5.10 | 0.39 | 0.77 | False | no | fail |
| WH177 | W2 holiday ISO 46-49 | 0.36 | 0.55 | 0.20 | True | 3.31 | 5.93 | 1.86 | 1.50 | False | plausible | PASS |
| WH177 | W3a day>=22 | -0.08 | 0.05 | -0.22 | False | 2.76 | 3.82 | 2.22 | 0.81 | False | plausible | fail |
| WH177 | O2 momentum 13/52 | 0.80 | 0.55 | 0.60 | True | -24.38 | -34.09 | -30.26 | -29.93 | False | no | fail |
| Client 18 excl. WH177 | W1 prior-year event | 0.32 | 0.34 | 0.34 | True | -2.88 | -1.95 | -2.64 | -3.24 | False | no | fail |
| Client 18 excl. WH177 | W2 holiday ISO 46-49 | 0.42 | 0.51 | 0.33 | True | 3.11 | 3.06 | 1.90 | 1.26 | False | plausible | PASS |
| Client 18 excl. WH177 | O4 lump breadth | -0.08 | 0.35 | -0.51 | False | 2.85 | 3.76 | 0.70 | 3.22 | False | plausible | fail |

#### Fixes selected by the pre-registered rules (ordered by estimated recoverable VN1 points)

| Scope | Verdict | Fixes with evidence |
| --- | --- | --- |
| Client 0* | underfit | loss/weights (revenue-weighted fit): IS bias 29.0, OOS bias 20.3, exact-level ceiling 26.9 (old validation 35.9) |
| Client 18 | mixed | feature W2 holiday ISO 46-49: cross-fit gain 3.7 (old validation 5.9) ; per-client branch: event share of error 26% (panel 16%), lump share 32% (panel 27%) |
| Client 41 | mixed | none |
| Client 14 | overfit | regularisation or pooling: IS/OOS ratio 0.55 ; accept floor: verdict overfit, floor shares (zero-actual 30% + new 1% + reactivated 0%) = 32%; OOS minus FLOOR 44.1 |
| Client 38 | mixed | none |
| Client 22 | overfit | feature O2 momentum 13/52: cross-fit gain 8.1 (old validation 20.2) ; feature W2 holiday ISO 46-49: cross-fit gain 2.8 (old validation 3.5) ; regularisation or pooling: IS/OOS ratio 0.53 |
| Client 30 | overfit | feature O2 momentum 13/52: cross-fit gain 5.0 (old validation 7.0) ; regularisation or pooling: IS/OOS ratio 0.56 ; accept floor: verdict overfit, floor shares (zero-actual 22% + new 12% + reactivated 1%) = 35%; OOS minus FLOOR 33.5 |
| Client 42 | underfit | none |
| Client 5 | underfit | none |
| Client 16 | mixed | none |
| WH177 | overfit | feature W2 holiday ISO 46-49: cross-fit gain 3.3 (old validation 5.9) ; regularisation or pooling: IS/OOS ratio 0.59 |
| Client 18 excl. WH177 | mixed | feature W2 holiday ISO 46-49: cross-fit gain 3.1 (old validation 3.1) ; per-client branch: event share of error 29% (panel 16%), lump share 31% (panel 27%) ; accept floor: verdict mixed, floor shares (zero-actual 20% + new 12% + reactivated 3%) = 36%; OOS minus FLOOR 27.2 |
