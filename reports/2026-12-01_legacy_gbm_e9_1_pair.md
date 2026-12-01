# Legacy GBM vs E9.1 Safe Paired Experiment (2026-12-01)

## Status

The experiment was excluded before measurement because no source bundle or forecast bundle could be verified to contain only eligible 2020-2022 targets.

No Before/After metrics were calculated, and the experiment is incomplete.

## Preregistration

The hypothesis was that adding E9.1 fresh partial-horizon training rows would reduce Full VN1 while all other training and evaluation factors stayed fixed.

The control uses the legacy per-origin GBM with seed 0, Poisson loss, 250 iterations, learning rate 0.07, 63 leaves, minimum leaf size 100, and sample-weight exponent 0.5.

The treatment changes only eligible GBM training rows by adding rows from origins `o - 13 < t <= o - 1` with horizons `h <= o - t`.

The primary gate is a safe-selection Full VN1 improvement of at least 0.10 percentage points.

Old-validation Full VN1 may not worsen by more than 0.10 percentage points, and other-45 VN1 may not worsen by more than 0.10 percentage points on either safe protocol.

## Source and provenance checks

The E9.1 implementation is `scripts/e9_1_fresh_rows.py`, and its bundle builder is `kaggle_e9_1/make_bundle.py`.

The builder starts with the E7.1 source archive bounded at week index 130 and replaces the E7.1 event-flag script with E9.1.

The E9.1 training code asserts 131 weekly observations ending 2023-01-02, uses seed 0, requires scikit-learn 1.8.0, and fixes the GBM parameters listed above.

The registered selection tuple contains 29 origins and includes origin 118.

The source forecast code registers old-validation origins 79, 92, 105, and 118.

The E9.1 training code fits and writes forecasts for every registered selection origin, so its available run is not eligible for this safe protocol.

The Kaggle kernel metadata identifies `quyenuit24/vn1-e9-1-fresh-rows-cpu` as a private CPU script using source dataset `quyenuit24/vn1-e9-1-source-20261130`.

Kaggle CLI authentication and the kernel's completion status were verified from metadata only.

The E9.1 source archive SHA-256 is `A0DB831A62B74BF3E727CD052DD7B74CD9E32B975BF3E4575C72315B20176160`.

The local source parquet footer reports that both row groups span dates through 2024-01-01, so row-group selection cannot produce a safe cutoff bundle without reading mixed-date row-group data.

No existing forecast archive, confirmation result, 2023 test result, or label was opened or reused.

## Safe protocol coverage

The registered selection origins are 66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117, and 118.

Safe selection coverage would be 28 of 29 origins after excluding origin 118.

The source code confirms old-validation origins 79, 92, 105, and 118.

Safe old-validation coverage would be 3 of 4 origins after excluding origin 118.

Origin 118's 13-week target horizon reaches week index 130, dated 2023-01-02, so it exceeds the 2022-12-31 cutoff.

The final safe forecast week is week index 129, dated 2022-12-26.

The resulting partial protocol is 28 safe selection origins and three safe old-validation origins.

No selection or old-validation forecast was available in a verified cutoff-safe bundle, so the measured contributing-origin count is zero for both protocols.

Client 0 label trust was not established from the inspected source code or metadata, so Client 0 is excluded.

## Before and After metrics

| Metric | Before | After |
| --- | ---: | ---: |
| Full VN1, safe selection | Not measured | Not measured |
| Other 45 clients VN1, safe selection | Not measured | Not measured |
| Full MAE, safe selection | Not measured | Not measured |
| Full signed bias, safe selection | Not measured | Not measured |
| Other 45 clients MAE, safe selection | Not measured | Not measured |
| Other 45 clients signed bias, safe selection | Not measured | Not measured |
| Full VN1, old validation origins 79, 92, 105 | Not measured | Not measured |
| Other 45 clients VN1, old validation origins 79, 92, 105 | Not measured | Not measured |
| Full MAE, old validation origins 79, 92, 105 | Not measured | Not measured |
| Full signed bias, old validation origins 79, 92, 105 | Not measured | Not measured |
| Other 45 clients MAE, old validation origins 79, 92, 105 | Not measured | Not measured |
| Other 45 clients signed bias, old validation origins 79, 92, 105 | Not measured | Not measured |

## Quarterly reporting availability

Quarterly MAE, quarterly VN1, contributing-origin counts, and partial-horizon counts are not measured because no cutoff-safe paired forecasts and labels were available.

Each protocol therefore has zero measured contributing origins for every calendar quarter.

## Decision and blocker

The experiment was excluded before measurement, so no claim that E9.1 helped or did not help is supported.

The Kaggle CPU runner is available, but its registered input bundle contains the week-130 endpoint and its code processes origin 118.

The local parquet metadata also shows mixed-date row groups extending through 2024-01-01, and no already-filtered source bundle was available.

The blocker is a verifiably safe source bundle restricted to target weeks through 2022-12-31; the experiment can resume once such a bundle is available.
