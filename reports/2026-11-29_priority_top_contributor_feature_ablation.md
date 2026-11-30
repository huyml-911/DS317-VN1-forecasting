# Priority top-contributor feature ablations (2026-11-29)

## Pre-registration and protocol

This report records two independent, one-factor feature ablations before any measurement.

Use synchronized source code, data, components, and blend weights from `results/goi_demo_VN1.zip`.

Use the baseline per-origin Poisson HistGradientBoosting protocol, seed 0, scikit-learn 1.8.0, and identical masks, inputs, weights, and scoring for each Before/After pair.

The one-factor changes are registered in the companion TODO: Client 21 warehouse 136 times normalized lead for A, and four Client 18 target-calendar-quarter times normalized lead columns for B.

The source weekly calendar starts 2020-07-06.

The only eligible origins are the 29 selection origins 66 through 118 listed in the TODO and the old 2022 validation subset 79, 92, 105, and 118.

Origin 118 is scored only for target weeks 2022-10-10 through 2022-12-26, 12 weeks; its final nominal target is excluded.

All source labels must be filtered to target dates on or before 2022-12-31 before any scorer receives data.

Selection gate for each variant: target-client aggregate VN1 improves by at least 1.00 percentage point and Full VN1 regresses by no more than 0.25 percentage point.

Quarter metrics will be calculated per origin and target calendar quarter using actual-revenue-weighted absolute error and bias, with VN1 equal to quarterly MAE plus absolute quarterly bias.

Reports will include contributing-origin counts, flag counts below three, and identify horizons crossing quarter boundaries.

Client 0 is not a trusted-label metric for these eligible origins under the baseline rule, so it will be explicitly marked unavailable.

The confirmation and 2023 test protocols are excluded because they violate the requested data cutoff.

## Experiment A: Client 21 warehouse-136 by forecast lead

Hypothesis: adding the registered warehouse-specific lead interaction improves Client 21 selection VN1.

Before uses the unchanged baseline feature matrix.

After adds only `I(raw_client == 21 and raw_warehouse == 136) * (h / 13)`.

Protocol coverage is the same 29 selection origins and four old 2022 validation origins, with each target week truncated at the cutoff.

Execution status: pre-registered; implementation and Kaggle CPU run pending.

## Experiment B: Client 18 target-calendar-quarter by forecast lead

Hypothesis: adding the registered client-specific quarter and lead interaction improves Client 18 selection VN1.

Before uses the unchanged baseline feature matrix.

After adds only the four columns `I(raw_client == 18 and target_week_quarter == q) * (h / 13)` for q 1 through 4.

Protocol coverage is the same 29 selection origins and four old 2022 validation origins, with each target week truncated at the cutoff.

Execution status: pre-registered; implementation and Kaggle CPU run pending.

## Results

No outcome has been measured at report creation.

The paired metric tables, quarter-level coverage, decision, and execution limitations will be appended only after the registered runs finish.

## Cutoff-only Kaggle run review (2026-11-30)

Kernel `quyenuit24/vn1-priority-top-contributor-feature-ablation-cpu` completed with status `KernelWorkerStatus.COMPLETE`.

The inspected artifact is `kaggle_priority_top_contributor_feature_ablation/audit_2026-11-30/priority_results/results.json`.

The runner records cutoff `2022-12-31`, seed 0, scikit-learn 1.8.0, 29 selection origins, and the four-origin old 2022 validation subset.

The 29 selection origins contribute 376 scored target-weeks; origin 118 contributes 12 eligible target-weeks through 2022-12-26.

The paired baseline was recalculated within the same run for each variant.

No Client 0 trusted-label metric is available because all eligible origins precede the registered trust rule at origin 138.

The confirmation and 2023 test labels, forecasts, and errors were not accessed or scored, as directed.

These results cover selection and old validation only and must not be treated as a completed evaluation under the full project split protocols.

### Experiment A: Client 21 warehouse-136 by forecast lead

The single changed factor is the pre-registered `client21_wh136_lead` feature.

Entries show VN1 / MAE; origin counts are in parentheses.

| Metric | Before | After |
| --- | ---: | ---: |
| Selection full | 71.321 / 54.521 (29) | 71.181 / 54.505 (29) |
| Selection Client 21 | 56.529 / 36.853 (29) | 55.912 / 36.488 (29) |
| Selection other 45 clients | 65.355 / 52.371 (29) | 65.262 / 52.349 (29) |
| Selection Client 0 trusted | unavailable | unavailable |
| Old 2022 validation full | 63.529 / 52.724 (4) | 63.643 / 52.731 (4) |
| Old 2022 validation Client 21 | 64.066 / 39.216 (4) | 64.846 / 39.644 (4) |
| Old 2022 validation other 45 clients | 59.568 / 50.548 (4) | 59.699 / 50.559 (4) |
| Old 2022 validation Client 0 trusted | unavailable | unavailable |
| Selection Q1 full | 63.734 / 50.787 (14) | 63.689 / 50.733 (14) |
| Selection Q1 Client 21 | 46.213 / 29.757 (14) | 45.101 / 29.183 (14) |
| Selection Q2 full | 52.717 / 47.541 (13) | 52.479 / 47.530 (13) |
| Selection Q2 Client 21 | 47.950 / 27.533 (13) | 47.238 / 27.198 (13) |
| Selection Q3 full | 71.187 / 54.601 (14) | 71.102 / 54.631 (14) |
| Selection Q3 Client 21 | 58.082 / 34.535 (14) | 57.746 / 34.310 (14) |
| Selection Q4 full | 97.081 / 63.963 (14) | 96.638 / 63.817 (14) |
| Selection Q4 Client 21 | 68.337 / 46.929 (14) | 69.037 / 47.029 (14) |
| Old validation Q1 full | 48.787 / 48.725 (1) | 48.781 / 48.672 (1) |
| Old validation Q1 Client 21 | 34.789 / 26.617 (1) | 36.258 / 27.526 (1) |
| Old validation Q2 full | 54.658 / 51.731 (2) | 54.736 / 51.712 (2) |
| Old validation Q2 Client 21 | 56.752 / 31.408 (2) | 58.270 / 32.194 (2) |
| Old validation Q3 full | 70.985 / 55.226 (2) | 71.223 / 55.286 (2) |
| Old validation Q3 Client 21 | 59.888 / 35.326 (2) | 60.567 / 35.670 (2) |
| Old validation Q4 full | 88.928 / 64.127 (2) | 89.134 / 64.194 (2) |
| Old validation Q4 Client 21 | 74.530 / 47.359 (2) | 75.380 / 47.641 (2) |

The selection gate is no-go: Client 21 VN1 improves by 0.617 points, below the required 1.00-point gain, while Full VN1 improves by 0.141 points.

The old validation subset is reported separately and does not change the registered selection gate.

Quarterly MAE and VN1 are available for Full and Client 21; old-validation quarter rows have fewer than three origins and are flagged by their counts.

### Experiment B: Client 18 target-calendar-quarter by forecast lead

The single changed factor is the pre-registered set of four `client18_q{1..4}_lead` features.

Entries show VN1 / MAE; origin counts are in parentheses.

| Metric | Before | After |
| --- | ---: | ---: |
| Selection full | 71.321 / 54.521 (29) | 71.319 / 54.705 (29) |
| Selection Client 18 | 77.360 / 55.079 (29) | 78.673 / 55.774 (29) |
| Selection other 45 clients | 65.355 / 52.371 (29) | 65.493 / 52.556 (29) |
| Selection Client 0 trusted | unavailable | unavailable |
| Old 2022 validation full | 63.529 / 52.724 (4) | 64.125 / 53.054 (4) |
| Old 2022 validation Client 18 | 71.604 / 53.054 (4) | 73.092 / 52.990 (4) |
| Old 2022 validation other 45 clients | 59.568 / 50.548 (4) | 60.213 / 50.794 (4) |
| Old 2022 validation Client 0 trusted | unavailable | unavailable |
| Selection Q1 full | 63.734 / 50.787 (14) | 63.605 / 50.819 (14) |
| Selection Q1 Client 18 | 73.083 / 56.047 (14) | 72.612 / 55.805 (14) |
| Selection Q2 full | 52.717 / 47.541 (13) | 52.359 / 47.722 (13) |
| Selection Q2 Client 18 | 54.665 / 48.085 (13) | 55.654 / 48.293 (13) |
| Selection Q3 full | 71.187 / 54.601 (14) | 71.698 / 55.132 (14) |
| Selection Q3 Client 18 | 72.426 / 48.923 (14) | 81.643 / 52.149 (14) |
| Selection Q4 full | 97.081 / 63.963 (14) | 97.261 / 64.085 (14) |
| Selection Q4 Client 18 | 97.537 / 62.294 (14) | 96.443 / 61.985 (14) |
| Old validation Q1 full | 48.787 / 48.725 (1) | 51.822 / 49.383 (1) |
| Old validation Q1 Client 18 | 56.868 / 54.839 (1) | 62.088 / 55.560 (1) |
| Old validation Q2 full | 54.658 / 51.731 (2) | 54.889 / 51.923 (2) |
| Old validation Q2 Client 18 | 58.588 / 50.129 (2) | 58.917 / 49.829 (2) |
| Old validation Q3 full | 70.985 / 55.226 (2) | 71.681 / 55.558 (2) |
| Old validation Q3 Client 18 | 71.079 / 49.816 (2) | 76.471 / 50.697 (2) |
| Old validation Q4 full | 88.928 / 64.127 (2) | 88.385 / 64.394 (2) |
| Old validation Q4 Client 18 | 82.304 / 61.067 (2) | 79.710 / 60.480 (2) |

The selection gate is no-go: Client 18 VN1 worsens by 1.313 points, so the required 1.00-point improvement is not met; Full VN1 changes by -0.002 points.

The old validation subset is reported separately and does not change the registered selection gate.

Quarterly MAE and VN1 are available for Full and Client 18; old-validation quarter rows have fewer than three origins and are flagged by their counts.

### Audit decision and limits

Both registered selection gates are no-go based on their pre-registered selection criteria.

No implementation fault was found that warrants a code fix or kernel resubmission.

This cutoff-only run is not a completed evaluation under the full split requirements because confirmation and 2023 test scoring remains unperformed by instruction.

