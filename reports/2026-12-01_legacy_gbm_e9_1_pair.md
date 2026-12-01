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

The exact E7.1 Parquet bundled into E9.1 has one row group spanning 2020-07-06 through 2023-01-02 and has no sales page indexes.

Because that row group contains both eligible dates and dates after the 2022-12-31 cutoff, metadata cannot guarantee a cutoff-only rerun through 2022-12-26 without decoding post-cutoff labels.

The local E9.1 training-script SHA-256 is `6B4CE44CB62CA556A9685D1E4838396E52967D0DE8572954E2EF036163316358`.

The local Kaggle-runner SHA-256 is `2D1EEBCEA98F140C57D918F9BF26EFEE0D6AB0ADBF8C4AC3231C595E338C659A`.

## Follow-up artifact audit

Filesystem metadata confirms forecast-file paths exist for all 28 safe selection origins and all three safe old-validation origins.

No forecast arrays, labels, output tables, or quarterly metrics were opened during this audit.

The available Kaggle kernel metadata identifies the kernel and dataset slugs, CPU execution, and the runner's scikit-learn 1.8.0 install and assertion.

The inspected metadata does not pin the exact dataset version or content hash consumed by the completed kernel run, and it does not record the Python runtime version.

The per-origin file presence and current local code hashes therefore do not prove that the existing outputs used the exact source bundle and environment required for reuse.

The available forecast paths were not reused, and no scorer was run.

The exact E7.1 Parquet bundled into E9.1 has one row group spanning 2020-07-06 through 2023-01-02 and no sales page indexes. Row-group metadata therefore cannot isolate targets through 2022-12-26; a safe cutoff-only rerun cannot be guaranteed without decoding post-cutoff labels.

No confirmation result, 2023 test result, or label was opened or reused.

## Safe protocol coverage

The registered selection origins are 66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117, and 118.

Safe selection coverage would be 28 of 29 origins after excluding origin 118.

The source code confirms old-validation origins 79, 92, 105, and 118.

Safe old-validation coverage would be 3 of 4 origins after excluding origin 118.

Origin 118's 13-week target horizon reaches week index 130, dated 2023-01-02, so it exceeds the 2022-12-31 cutoff.

The final safe forecast week is week index 129, dated 2022-12-26.

The resulting partial protocol is 28 safe selection origins and three safe old-validation origins.

No selection or old-validation forecast was available in a provenance-verified cutoff-safe bundle, so the measured contributing-origin count is zero for both protocols.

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

The CPU rerun cannot safely proceed because the available source does not guarantee a cutoff-only materialization through 2022-12-26.

The experiment can resume when a source bundle restricted through 2022-12-26 and its exact runtime provenance are available.
