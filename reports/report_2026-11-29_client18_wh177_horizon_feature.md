# Client 18 Warehouse 177 Horizon Feature Experiment (2026-11-29)

## Experiment 1: Explicit warehouse 177 by horizon feature

**Hypothesis.** One explicit warehouse 177 by forecast-lead interaction will let the pooled Client 18 direct model learn a warehouse-specific horizon response.

**One-factor comparison.** The control is the completed pooled direct multi-horizon Client 18 learner. The treatment appends exactly one feature, `is_warehouse_177 * (horizon / 13)`, to each model row. All existing features, model settings, data, weights, targets, origin sampling, fit logic, and scoring remain fixed.

**Protocol.** Use the synchronized source and saved forecasts from the final group blend, all 57 origins, seed 0, and scikit-learn 1.8.0. Evaluate old validation origins 79, 92, 105, and 118; old test origins 131, 144, 157, and 170; new selection (29 origins); and new confirmation (22 origins). The old 2023 test overlaps new confirmation and is a retrospective check, not an independent replication. Client 0 is scored only where labels are trusted, from origin 138 onward.

The baseline gate requires the paired control to reproduce 52.14% VN1 on old 2023 test and 50.47% on new confirmation within the existing 0.03 percentage-point tolerance. Report Full VN1, Client 18 VN1 and MAE, trusted Client 0 VN1, other-45-client VN1, and Client 18 quarterly MAE/VN1 with contributing-origin counts, fewer-than-three-origin flags, and partial-horizon counts.

**Execution.** Kaggle CPU kernel [`vn1-client18-wh177-horizon-feature-cpu-20261129`](https://www.kaggle.com/code/quyenuit24/vn1-client18-wh177-horizon-feature-cpu-20261129) completed with status `complete` in 709.2 seconds of model execution.
The runtime was Python 3.13.18 with scikit-learn 1.8.0 and seed 0.
The output confirms all 57 origins, 741 Client 18 series, and 238 Client 18 warehouse 177 series.
The code asserted the paired baseline reproduction checks before scoring: old 2023 test 52.14% and new confirmation 50.47%, within 0.03 percentage points.

## Results

| Split | Metric | Before | After |
| --- | --- | ---: | ---: |
| Old validation 2022 (4 origins) | Full VN1 | 58.12% | 57.84% |
| Old validation 2022 (4 origins) | Full MAE | 51.63% | 51.59% |
| Old validation 2022 (4 origins) | Client 18 VN1 | 71.19% | 69.79% |
| Old validation 2022 (4 origins) | Client 18 MAE | 52.77% | 52.68% |
| Old validation 2022 (4 origins) | Trusted Client 0 VN1 | Unavailable (0 origins) | Unavailable (0 origins) |
| Old validation 2022 (4 origins) | Other 45 clients VN1 | 60.35% | 60.01% |
| Old test 2023 (4 origins) | Full VN1 | 52.14% | 52.60% |
| Old test 2023 (4 origins) | Full MAE | 48.61% | 48.62% |
| Old test 2023 (4 origins) | Client 18 VN1 | 103.62% | 104.38% |
| Old test 2023 (4 origins) | Client 18 MAE | 81.61% | 81.27% |
| Old test 2023 (4 origins) | Trusted Client 0 VN1 (3 origins) | 50.19% | 50.19% |
| Old test 2023 (4 origins) | Other 45 clients VN1 | 52.89% | 53.23% |
| New selection (29 origins) | Full VN1 | 64.05% | 63.92% |
| New selection (29 origins) | Full MAE | 53.10% | 53.20% |
| New selection (29 origins) | Client 18 VN1 | 75.89% | 75.97% |
| New selection (29 origins) | Client 18 MAE | 54.51% | 55.19% |
| New selection (29 origins) | Trusted Client 0 VN1 | Unavailable (0 origins) | Unavailable (0 origins) |
| New selection (29 origins) | Other 45 clients VN1 | 64.94% | 64.88% |
| New confirmation (22 origins) | Full VN1 | 50.47% | 50.58% |
| New confirmation (22 origins) | Full MAE | 47.17% | 47.08% |
| New confirmation (22 origins) | Client 18 VN1 | 101.86% | 101.62% |
| New confirmation (22 origins) | Client 18 MAE | 81.79% | 80.67% |
| New confirmation (22 origins) | Trusted Client 0 VN1 (18 origins) | 55.92% | 55.92% |
| New confirmation (22 origins) | Other 45 clients VN1 | 50.92% | 51.11% |

**Decision: did not help consistently; do not promote.** Client 18 VN1 worsened by 0.76 percentage points on old test and improved by only 0.24 points on new confirmation, while full VN1 worsened by 0.46 and 0.11 points, respectively.
Selection results are mixed and do not establish a stable gain.
The required old test and new confirmation overlap and are retrospective checks, not independent replications.

## Client 18 quarterly diagnostics

Each value is the mean origin-level score after weighting weekly errors by actual revenue within each target quarter.
`MAE/VN1` values are percentages.
Partial counts show how many contributing origins cross a quarter boundary within the 13-week forecast horizon.

| Split / target quarter | Before MAE / VN1 | After MAE / VN1 | Origins | Fewer than 3 origins | Partial-horizon origins |
| --- | ---: | ---: | ---: | --- | ---: |
| Old validation / 2022Q1 | 52.91 / 56.61 | 49.51 / 51.18 | 1 | Yes | 1 |
| Old validation / 2022Q2 | 50.05 / 60.16 | 48.56 / 50.37 | 2 | Yes | 2 |
| Old validation / 2022Q3 | 50.63 / 71.33 | 49.43 / 80.08 | 2 | Yes | 2 |
| Old validation / 2022Q4 | 61.42 / 81.25 | 58.69 / 77.75 | 2 | Yes | 2 |
| Old validation / 2023Q1 | 66.29 / 113.69 | 63.44 / 100.85 | 1 | Yes | 1 |
| Old test / 2023Q1 | 65.46 / 74.72 | 68.21 / 74.41 | 1 | Yes | 1 |
| Old test / 2023Q2 | 97.09 / 132.77 | 92.92 / 118.79 | 2 | Yes | 2 |
| Old test / 2023Q3 | 100.87 / 144.88 | 89.04 / 129.34 | 2 | Yes | 2 |
| Old test / 2023Q4 | 93.94 / 123.39 | 91.80 / 112.59 | 2 | Yes | 2 |
| Old test / 2024Q1 | 106.88 / 133.19 | 109.45 / 138.02 | 1 | Yes | 1 |
| New selection / 2021Q4 | 64.57 / 112.89 | 62.49 / 102.16 | 6 | No | 6 |
| New selection / 2022Q1 | 56.59 / 75.11 | 55.97 / 73.20 | 13 | No | 12 |
| New selection / 2022Q2 | 49.28 / 57.86 | 53.46 / 66.39 | 13 | No | 12 |
| New selection / 2022Q3 | 48.74 / 70.09 | 49.76 / 78.55 | 13 | No | 12 |
| New selection / 2022Q4 | 59.25 / 84.32 | 58.35 / 79.71 | 8 | No | 7 |
| New selection / 2023Q1 | 66.29 / 113.69 | 63.44 / 100.85 | 1 | Yes | 1 |
| New confirmation / 2023Q1 | 56.92 / 61.58 | 59.04 / 65.99 | 6 | No | 6 |
| New confirmation / 2023Q2 | 85.05 / 116.82 | 79.63 / 100.24 | 13 | No | 12 |
| New confirmation / 2023Q3 | 78.59 / 91.52 | 76.50 / 95.47 | 13 | No | 12 |
| New confirmation / 2023Q4 | 102.51 / 137.67 | 104.05 / 142.32 | 8 | No | 7 |
| New confirmation / 2024Q1 | 106.88 / 133.19 | 109.45 / 138.02 | 1 | Yes | 1 |

Quarter results for Full VN1, Client 18, trusted Client 0, and other 45 clients are available in `kaggle_client18_methods/pulled/wh177_horizon_feature/client18_method/quarter_metrics.csv`.
Every quarter with fewer than three contributing origins is flagged in that file.

## Artifacts

- Experiment script: `kaggle_client18_methods/wh177_horizon_feature_code/client18_experiments.py`.
- Kaggle CPU runner and metadata: `kaggle_client18_methods/kernel_wh177_horizon_feature/`.
- Machine-readable scores and quarter table: `kaggle_client18_methods/pulled/wh177_horizon_feature/client18_method/`.
- Full Codex execution log: `task_2026-11-29_client18_wh177_horizon_feature.log`.

## Results

Pending.
