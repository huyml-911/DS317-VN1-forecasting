# Client 18 Kaggle Experiments (2026-11-29)

## Shared evaluation protocol

Both experiments use the synchronized final group-blend source and the saved predictions from all 57 origins.
The source bundle and saved predictions are the same artifacts used to reproduce the published 52.14% score.
The baseline reproduction gate checks every origin and requires 52.14% on the old 2023 test and 50.47% on the new confirmation, within 0.03 percentage points.
Both jobs run on Kaggle CPU with seed 0 and scikit-learn 1.8.0.
Before and After are scored from the same saved arrays, labels, masks, origins, and VN1 implementation.
Only Client 18 forecast generation changes in each pair; all other client predictions stay byte-for-byte copied from the baseline arrays.

The required old protocol uses 2022 validation origins 79, 92, 105, and 118 for fit/selection and 2023 test origins 131, 144, 157, and 170 for held-out scoring.
The required new protocol uses 29 selection origins and 22 confirmation origins.
The old 2023 origins overlap the new confirmation set, so these retrospective checks are not independent replications.
Client 0 is reported only from origin 138 onward; its earlier labels are marked unavailable.
Quarter metrics assign each target week to its calendar quarter, aggregate errors within each origin and quarter using actual-revenue weights, then average origin-level MAE and VN1.
Quarter tables include contributing-origin counts, a fewer-than-three-origin flag, and partial-horizon counts.

## Experiment 1: Warehouse-177 shrinkage residual correction

**Hypothesis.** A smooth, shrunk correction based on out-of-fold residuals, horizon, target-week seasonality, and recent history will transfer better than the previously tested horizon-bucket multipliers for Client 18 warehouse 177.

**One-factor comparison.** Compare the final group blend with the same blend after replacing only Client 18 warehouse 177 predictions with corrected predictions.

**Implementation.** Fit a fixed Ridge model with alpha 10 to the official per-origin residuals, normalize residuals by the preceding 13-week mean, clip normalized residuals to [-5, 5], and clip corrected forecasts at zero.
The old model is fit on the four old validation origins; the new model is fit on the 29 new selection origins.
Fit-origin scores are reported only as fit diagnostics.
The old test and new confirmation are scored as held-out sets.

**Leakage checks.** Every saved residual comes from a forecast issued at its own origin.
The most recent fit origin's target window ends before the corresponding held-out forecast starts.
Correction features use only the series history available before each forecast origin and target-week calendar fields known in advance.

**Kaggle job.** [VN1 Client18 WH177 Residual CPU](https://www.kaggle.com/code/quyenuit24/vn1-client18-wh177-residual-cpu-20261129), version 5, completed on CPU.
Version 5 selected the synchronized source parquet from the exact baseline-source dataset and asserted scikit-learn 1.8.0 before fitting.

## Experiment 2: Pooled direct multi-horizon Client 18 learner

**Hypothesis.** A pooled direct learner can share information across Client 18's warehouse-product series and learn horizon-specific behavior from the preceding 13 observed weeks.

**One-factor comparison.** Compare the final group blend with the same blend after replacing only Client 18 predictions with the learner's predictions.

**Implementation.** Refit a HistGradientBoostingRegressor with Poisson loss at each scored origin.
Training snapshots are taken every three weeks, with one row per series and horizon.
The fixed settings are 250 iterations, learning rate 0.07, 63 leaves, minimum leaf size 100, L2=1, and seed 0.
Weekly targets are divided by the preceding 13-week mean, capped at 30, and weighted by square-root scale.
The learner uses the prior 13 observed weekly values, recent zero and level summaries, forecast horizon, target-week calendar features, and low-cardinality warehouse identity.

**Leakage checks.** At a scored origin, every training target week is strictly earlier than that origin.
All input windows end at the pseudo-origin and do not include the target week.
The model has fixed settings and performs no confirmation-based tuning.

**Kaggle job.** [VN1 Client18 Direct Multihorizon CPU](https://www.kaggle.com/code/quyenuit24/vn1-client18-direct-multihorizon-cpu-20261129), version 5, completed on CPU.
Version 5 selected the synchronized source parquet from the exact baseline-source dataset and asserted scikit-learn 1.8.0 before fitting.

## Local pre-submission checks

The local source bundle contains the required synchronized parquet, blend weights, and model metadata.
The data and weight member hashes match the official bundle.
All 57 saved forecast files load, match source labels and validity masks, and reproduce the official per-origin scores.
The residual-correction script completed its local smoke run against the synchronized source and all 57 saved forecast files.
The direct learner completed a one-origin smoke run at origin 66, producing 154,128 training rows and finite, correctly shaped output.
Local scikit-learn 1.9.1 was used only for smoke checks.
The official cp313 wheel was copied from the baseline source artifact, SHA256 `8fdf95767f989b0cfedb85f7ed8ca215d4be728031f56ff5a519ee1e3276dc2e`.
The Kaggle runner installs that wheel offline and asserts version 1.8.0 before loading either experiment.

## Results

Both version 5 CPU kernels completed with status `complete`, seed 0, and scikit-learn 1.8.0.
The synchronized baseline reproduced 52.14% on the old 2023 test and 50.47% on the new confirmation.
The old test origins overlap the new confirmation origins, so these are two required retrospective protocols, not independent replications.

### Pooled direct multi-horizon learner

| Metric | Old test: Before | Old test: After | New confirmation: Before | New confirmation: After |
| --- | ---: | ---: | ---: | ---: |
| Full VN1 | 52.14% | 52.40% | 50.47% | 50.57% |
| Full MAE | 48.61% | 48.52% | 47.17% | 47.07% |
| Client 18 VN1 | 103.62% | 100.99% | 101.86% | 100.68% |
| Client 18 MAE | 81.61% | 80.15% | 81.79% | 80.53% |
| Trusted Client 0 VN1 | 50.19% | 50.19% | 55.92% | 55.92% |
| Other 45 clients VN1 | 52.89% | 52.97% | 50.92% | 51.01% |

Decision: promising for Client 18, but do not promote as the overall model because full VN1 rises by 0.26 pp and 0.10 pp.
Client 18 VN1 improves by 2.63 pp on the old test and 1.18 pp on new confirmation; the protocols overlap.

### Warehouse-177 shrinkage residual correction

| Metric | Old test: Before | Old test: After | New confirmation: Before | New confirmation: After |
| --- | ---: | ---: | ---: | ---: |
| Full VN1 | 52.14% | 53.63% | 50.47% | 51.13% |
| Full MAE | 48.61% | 49.43% | 47.17% | 47.73% |
| Client 18 VN1 | 103.62% | 120.21% | 101.86% | 118.67% |
| Client 18 MAE | 81.61% | 90.92% | 81.79% | 89.48% |
| Trusted Client 0 VN1 | 50.19% | 50.19% | 55.92% | 55.92% |
| Other 45 clients VN1 | 52.89% | 54.77% | 50.92% | 52.27% |

Decision: reject.
Client 18 VN1 worsens by 16.59 pp on the old test and 16.81 pp on new confirmation.
Warehouse 177 treatment-scope VN1 worsens from 126.82% to 152.48% and from 118.79% to 144.07%, respectively.

### Quarterly Client 18 diagnostic for the direct learner

| Split / target quarter | VN1 Before | VN1 After | Origin count |
| --- | ---: | ---: | ---: |
| Old test, 2023 Q1 | 74.72% | 71.17% | 1 |
| Old test, 2023 Q2 | 132.77% | 111.83% | 2 |
| Old test, 2023 Q3 | 144.88% | 121.77% | 2 |
| Old test, 2023 Q4 | 123.39% | 108.31% | 2 |
| Old test, 2024 Q1 | 133.19% | 134.90% | 1 |
| New confirmation, 2023 Q1 | 61.58% | 63.45% | 6 |
| New confirmation, 2023 Q2 | 116.82% | 100.37% | 13 |
| New confirmation, 2023 Q3 | 91.52% | 93.84% | 13 |
| New confirmation, 2023 Q4 | 137.67% | 142.12% | 8 |
| New confirmation, 2024 Q1 | 133.19% | 134.90% | 1 |

Quarter slices are diagnostics, not independent experiments.
Rows with one or two origins are especially unstable.

### Pulled artifacts

- Residual correction: `kaggle_client18_methods/pulled/final-residual/client18_method/results.json` and `quarter_metrics.csv`.
- Direct learner: `kaggle_client18_methods/pulled/final-direct/client18_method/results.json` and `quarter_metrics.csv`.
- Version 5 execution logs are in the corresponding `final-residual/` and `final-direct/` folders.
- Failed setup-version logs are preserved; versions 1-4 are excluded because they stopped before valid scoring.