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
