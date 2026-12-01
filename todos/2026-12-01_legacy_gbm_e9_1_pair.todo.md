# Legacy GBM vs E9.1 Paired Experiment TODO (2026-12-01)

## Objective

Measure the effect of adding only E9.1 fresh partial-horizon training rows to the legacy per-origin GBM.

## Registered comparison

- Control uses the legacy per-origin GBM training-row rule, seed 0, Poisson loss, 250 iterations, learning rate 0.07, 63 leaves, minimum leaf size 100, and sample-weight exponent 0.5.
- Treatment uses the same source, features, model settings, seed, blend, origins, evaluation, and environment, changing only eligible GBM training rows by adding rows with `o - 13 < t <= o - 1` and target horizons `h <= o - t`.
- E9.1 code describes this rule in `scripts/e9_1_fresh_rows.py` and its Kaggle runner pins scikit-learn 1.8.0.

## Safe scope and protocol coverage

- The registered new-split selection set has 29 origins: 66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117, and 118.
- Use 28 selection origins by excluding origin 118 because its 13-week target horizon includes week index 130 dated 2023-01-02.
- The source code registers old validation origins 79, 92, 105, and 118; use only 79, 92, and 105 because origin 118 crosses the 2022-12-31 cutoff.
- This is a partial protocol: 28 of 29 selection origins and 3 of 4 old-validation origins are eligible under the 2022 target cutoff.
- Do not inspect, score, or reuse any confirmation or 2023 test forecasts, labels, errors, or result tables.
- Exclude Client 0 unless source metadata establishes that its labels are trusted for all included origins; otherwise report Full VN1 and the other 45 clients.

## Safe source-filter procedure and stop condition

- Construct a source bundle that materializes only target weeks through 2022-12-26, the last weekly target date on or before the 2022-12-31 cutoff.
- Use Parquet row-group and page metadata to prove that future-date sales pages can be skipped before any future sales values are decoded.
- Stop without filtering or scoring if a row group or data page spans the cutoff and no exact page index can exclude all later targets.
- The existing E7.1 Parquet source has one row group spanning 2020-07-06 through 2023-01-02 and no sales column or offset page index, so the current source fails this safety condition.
- If a separately prepared cutoff-safe source becomes available, run the paired CPU comparison on only the 28 selection origins and three old-validation origins registered above.
- Reuse no output unless the exact source version, runtime environment, seed, per-origin paired training, and scoring provenance are all verifiable.

## Scoring and preregistered decision rules

- For each arm and split, report Full VN1, other-45 VN1, MAE, and signed bias using paired origin-level metrics.
- Report calendar-quarter MAE and VN1 by target week, with contributing-origin and partial-horizon counts; flag quarters with fewer than three origins.
- Within each origin and quarter, aggregate weekly errors using actual-revenue weights, calculate VN1 as quarterly MAE plus the absolute quarterly signed bias, then average origin-level scores.
- The primary gate is a Full VN1 improvement of at least 0.10 percentage points on safe selection origins.
- Old-validation Full VN1 may not worsen by more than 0.10 percentage points.
- Other-45 VN1 may not worsen by more than 0.10 percentage points on either safe protocol.
- Report the paired control reproduction from the same run; missing eligible origins, labels, or forecasts makes the experiment incomplete.
- Do not score a holdout or use any holdout result to change the design.

## Execution status

- Not executed because the available E9.1 Parquet row group mixes eligible and post-cutoff dates without page indexes that can prove future labels are skipped.
- Resume only with a source bundle whose underlying data are already restricted to targets through 2022-12-26, or an independently verifiable eligible forecast bundle.
