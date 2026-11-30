# Pre-registered priority feature ablations (2026-11-29)

## Shared protocol

Use the synchronized `results/goi_demo_VN1.zip` source, data, GBM configuration, group definitions, blend components, and fixed blend weights.

Run on Kaggle CPU with seed 0 and scikit-learn 1.8.0.

Fit the HistGradientBoostingRegressor independently at each forecast origin using the baseline per-origin protocol: Poisson loss, 250 iterations, learning rate 0.07, 63 leaves, minimum leaf size 100, L2 regularization 1, sample weight equal to square root of recent scale and normalized to mean 1, and at most 1,200,000 sampled training rows.

Keep Chronos-2 median, Naive, TSB alpha 0.2, all group assignments, forecast masks, scoring, and blend weights identical in every paired run.

The only paired factor is the named feature block for each experiment.

Filter source labels to weeks dated on or before 2022-12-31 before feature or score construction.

Train only on eligible historical origin targets at or before the cutoff.

Score only eligible target weeks at or before the cutoff.

Use selection origins `[66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117, 118]`.

Independently verify every selection origin is at most 118 and its origin date is no later than 2022-12-31.

Also report old 2022 validation origins 79, 92, 105, and 118 as a separate subset, truncating each target horizon at the same cutoff.

Do not access, print, download, open, score, or use any 2023, confirmation, test, or other post-cutoff target labels or forecast files.

Do not inspect existing full 57-origin NPZ outputs.

Do not report Client 0 as a trusted-label metric because all eligible origins are before the baseline's trusted-label rule at origin 138.

Report Full VN1, the tested client, and the other 45 clients where scoreable.

Report MAE and VN1 by target calendar quarter, averaging origin-level quarter scores.

Within each origin and quarter, use actual-revenue-weighted absolute error and signed bias; VN1 is quarterly MAE plus absolute quarterly bias.

Include contributing-origin counts, flag quarters with fewer than three origins, and identify partial horizons that cross a quarter boundary.

### Eligible target ranges

The source weekly calendar starts 2020-07-06.

Each origin predicts 13 weekly targets except origin 118, whose scored horizon is truncated to 12 weeks by the cutoff.

| Origin | Origin date | Eligible target-week range | Weeks |
| ---: | --- | --- | ---: |
| 66 | 2021-10-11 | 2021-10-11 to 2022-01-03 | 13 |
| 68 | 2021-10-25 | 2021-10-25 to 2022-01-17 | 13 |
| 70 | 2021-11-08 | 2021-11-08 to 2022-01-31 | 13 |
| 72 | 2021-11-22 | 2021-11-22 to 2022-02-14 | 13 |
| 74 | 2021-12-06 | 2021-12-06 to 2022-02-28 | 13 |
| 76 | 2021-12-20 | 2021-12-20 to 2022-03-14 | 13 |
| 78 | 2022-01-03 | 2022-01-03 to 2022-03-28 | 13 |
| 79 | 2022-01-10 | 2022-01-10 to 2022-04-04 | 13 |
| 81 | 2022-01-24 | 2022-01-24 to 2022-04-18 | 13 |
| 83 | 2022-02-07 | 2022-02-07 to 2022-05-02 | 13 |
| 85 | 2022-02-21 | 2022-02-21 to 2022-05-16 | 13 |
| 87 | 2022-03-07 | 2022-03-07 to 2022-05-30 | 13 |
| 89 | 2022-03-21 | 2022-03-21 to 2022-06-13 | 13 |
| 91 | 2022-04-04 | 2022-04-04 to 2022-06-27 | 13 |
| 92 | 2022-04-11 | 2022-04-11 to 2022-07-04 | 13 |
| 94 | 2022-04-25 | 2022-04-25 to 2022-07-18 | 13 |
| 96 | 2022-05-09 | 2022-05-09 to 2022-08-01 | 13 |
| 98 | 2022-05-23 | 2022-05-23 to 2022-08-15 | 13 |
| 100 | 2022-06-06 | 2022-06-06 to 2022-08-29 | 13 |
| 102 | 2022-06-20 | 2022-06-20 to 2022-09-12 | 13 |
| 104 | 2022-07-04 | 2022-07-04 to 2022-09-26 | 13 |
| 105 | 2022-07-11 | 2022-07-11 to 2022-10-03 | 13 |
| 107 | 2022-07-25 | 2022-07-25 to 2022-10-17 | 13 |
| 109 | 2022-08-08 | 2022-08-08 to 2022-10-31 | 13 |
| 111 | 2022-08-22 | 2022-08-22 to 2022-11-14 | 13 |
| 113 | 2022-09-05 | 2022-09-05 to 2022-11-28 | 13 |
| 115 | 2022-09-19 | 2022-09-19 to 2022-12-12 | 13 |
| 117 | 2022-10-03 | 2022-10-03 to 2022-12-26 | 13 |
| 118 | 2022-10-10 | 2022-10-10 to 2022-12-26 | 12 |

Origins 79, 92, 105, and 118 are the old 2022 validation subset.

Origin 118's 13th nominal target week is outside the cutoff and must not be read.

### Experiment A: Client 21 warehouse-136 by forecast lead

Hypothesis: the baseline omits a client-and-warehouse-specific lead response, and adding its lead interaction improves Client 21 selection VN1.

Before: baseline feature matrix unchanged.

After: add exactly one numeric column `client21_wh136_lead = I(raw_client == 21 and raw_warehouse == 136) * (h / 13)`.

Use raw client and warehouse identifiers from the synchronized source metadata, not factorized category codes.

The new column is zero for every other series and uses the existing forecast lead `h` in the range 1 through 13.

All baseline features remain unchanged.

Selection gate: Client 21 aggregate VN1 must improve by at least 1.00 percentage point, and Full VN1 must not regress by more than 0.25 percentage point.

Report old 2022 validation separately; do not use it to change this registered test.

### Experiment B: Client 18 target-calendar-quarter by forecast lead

Hypothesis: Client 18 has a quarter-specific forecast-lead response not captured by the baseline calendar features, and adding its quarter-by-lead interaction improves Client 18 selection VN1.

Before: baseline feature matrix unchanged.

After: add exactly four numeric columns, one for each target calendar quarter: `client18_q{1..4}_lead = I(raw_client == 18 and target_week_quarter == q) * (h / 13)`.

Derive target quarter from the target week's calendar date, including training rows; use no target labels to build it.

All baseline features remain unchanged.

Selection gate: Client 18 aggregate VN1 must improve by at least 1.00 percentage point, and Full VN1 must not regress by more than 0.25 percentage point.

Report old 2022 validation separately; do not use it to change this registered test.

## Paired method and decision rule

For each experiment, fit and score baseline and variant with the exact same selected origins, eligible target-week masks, training rows, seed, sampled training indices, environment, and blend inputs.

The baseline is recalculated inside the same run and is the Before column.

Do not tune, switch features, or choose between A and B based on either experiment's results.

Classify a run as pass only if both numeric selection gates are met.

Classify a valid run that misses either gate as no-go.

Classify a run as inconclusive if required data, target-client labels, or Kaggle execution is unavailable.

The 22 confirmation origins and four 2023 test origins are not in scope and must not be scored.

## Execution status

Pre-registration is complete before measurements.

Implementation and cutoff-only Kaggle CPU execution completed on 2026-11-30.

Experiment A selection gate: no-go because Client 21 VN1 improved by 0.617 points, below the registered 1.00-point threshold.

Experiment B selection gate: no-go because Client 18 VN1 worsened by 1.313 points.

The run covers the 29 selection origins and the four old 2022 validation origins only.

The complete split evaluation remains unfinished because confirmation and 2023 test results were not accessed or scored, as directed.



