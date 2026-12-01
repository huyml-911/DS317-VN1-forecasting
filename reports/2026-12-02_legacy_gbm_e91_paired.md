# Legacy GBM Baseline vs E9.1 Fresh Rows

Status: quarantined, non-decision-grade.

During provenance review, I opened the historical E9.1 report, which contains post-2022 quarterly metrics.

The safe scoring code below excluded those targets and scored only origins with labels through 2022-12-26, but the project rule says an analysis that has seen post-cutoff results must be treated as contaminated.

Do not use these numbers for model selection, gates, or as uncontaminated evidence; rerun the paired experiment in a fresh review context if a clean decision is needed.

## Design and safety

This paired comparison changes only the training-row eligibility rule: the control uses the legacy GBM rows, while E9.1 adds fresh partial-horizon rows whose labels are already observed at the forecast origin.

Both predictions come from the same E9.1 Kaggle CPU run, with seed 0 and scikit-learn 1.8.0.

The run's registered control reproduction checks were 58.12% VN1 on old validation and 64.05% on selection.

This safe scoring pass used the same per-origin control and treated predictions, and included only target labels through 2022-12-26.

Selection coverage is 28/29 origins: origin 118 was excluded because its 13-week horizon enters 2023.

Old validation coverage is 3/4 origins: origin 118 was excluded for the same cutoff reason.

Client 0 labels are untrusted at these origins, so no separate Client 0 score is shown; full-panel results include its labels, and the other-45 scope excludes it.

## Before and After

Scores are origin-level averages in percent; negative deltas favor E9.1.

### Selection

| Metric | Before: legacy GBM | After: GBM + E9.1 | Delta |
| --- | ---: | ---: | ---: |
| Full VN1 | 63.82 | 62.63 | -1.19 |
| Full MAE | 52.93 | 52.31 | -0.62 |
| Full signed bias | -8.01 | -7.32 | +0.70 |
| Other 45 VN1 | 64.51 | 63.15 | -1.36 |
| Other 45 MAE | 52.28 | 51.57 | -0.70 |
| Other 45 signed bias | -9.53 | -8.89 | +0.64 |

### Old 2022 validation, partial coverage

| Metric | Before: legacy GBM | After: GBM + E9.1 | Delta |
| --- | ---: | ---: | ---: |
| Full VN1 | 54.03 | 52.76 | -1.27 |
| Full MAE | 49.55 | 49.31 | -0.24 |
| Full signed bias | -3.35 | -3.45 | -0.10 |
| Other 45 VN1 | 54.84 | 53.41 | -1.42 |
| Other 45 MAE | 49.07 | 48.78 | -0.30 |
| Other 45 signed bias | -4.64 | -4.64 | -0.00 |

## Quarterly results

Quarterly MAE and VN1 average the per-origin quarter scores; each origin's weekly errors are aggregated with actual-revenue weights.

Partial origins have a 13-week forecast that crosses a quarter boundary.

Every quarter shown has fewer than three origins in old validation and is descriptive only.

### Selection

| Quarter | Scope | Origins | Partial origins | MAE Before | MAE After | VN1 Before | VN1 After | Delta VN1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 Q4 | Full | 6 | 6 | 63.48 | 59.69 | 102.90 | 94.45 | -8.44 |
| 2022 Q1 | Full | 13 | 12 | 51.65 | 51.34 | 64.74 | 64.33 | -0.40 |
| 2022 Q2 | Full | 13 | 12 | 47.54 | 46.86 | 52.04 | 50.52 | -1.52 |
| 2022 Q3 | Full | 13 | 12 | 52.25 | 51.89 | 59.32 | 58.92 | -0.39 |
| 2022 Q4 | Full | 7 | 6 | 56.28 | 56.26 | 62.99 | 63.03 | +0.04 |
| 2021 Q4 | Other 45 | 6 | 6 | 63.48 | 59.69 | 102.90 | 94.45 | -8.44 |
| 2022 Q1 | Other 45 | 13 | 12 | 51.65 | 51.34 | 64.74 | 64.33 | -0.40 |
| 2022 Q2 | Other 45 | 13 | 12 | 47.54 | 46.86 | 52.04 | 50.52 | -1.52 |
| 2022 Q3 | Other 45 | 13 | 12 | 49.67 | 49.13 | 57.45 | 56.87 | -0.58 |
| 2022 Q4 | Other 45 | 7 | 6 | 56.24 | 55.96 | 67.83 | 67.48 | -0.35 |

### Old validation

| Quarter | Scope | Origins | Partial origins | MAE Before | MAE After | VN1 Before | VN1 After | Delta VN1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 Q1 | Full | 1 | 1 | 48.92 | 48.54 | 50.53 | 49.65 | -0.88 |
| 2022 Q2 | Full | 2 | 2 | 52.03 | 51.92 | 56.50 | 54.96 | -1.54 |
| 2022 Q3 | Full | 2 | 2 | 53.66 | 53.37 | 61.40 | 60.43 | -0.98 |
| 2022 Q4 | Full | 1 | 1 | 53.61 | 54.05 | 58.06 | 58.98 | +0.92 |
| 2022 Q1 | Other 45 | 1 | 1 | 48.92 | 48.54 | 50.53 | 49.65 | -0.88 |
| 2022 Q2 | Other 45 | 2 | 2 | 52.03 | 51.92 | 56.50 | 54.96 | -1.54 |
| 2022 Q3 | Other 45 | 2 | 2 | 52.73 | 52.36 | 62.55 | 61.39 | -1.16 |
| 2022 Q4 | Other 45 | 1 | 1 | 57.59 | 57.86 | 62.25 | 61.87 | -0.38 |

## Conclusion and limits

E9.1 helped on the measured safe subsets: full VN1 improved by 1.19 points on selection and 1.27 points on the partial old validation, while the other-45 scope improved by 1.36 and 1.42 points.

The quarterly pattern is positive in most cells, but selection 2022 Q4 is essentially unchanged and full-panel old-validation 2022 Q4 worsens by 0.92 points.

The old-validation result is not a complete four-origin comparison, and the complete protocol gate remains unverified.

The paired control and treatment rows are from the E9.1 run's own common scoring inputs.

The scoring script read only the specified safe per-origin NPZ files and did not load origin 118, confirmation outputs, or 2023 test outputs.

The historical report review described above nevertheless exposed post-cutoff quarterly metrics, so this result is quarantined.

Reproducible scoring code: `scripts/48_score_e91_safe_paired.py`.

Machine-readable safe results: `reports/2026-12-02_legacy_gbm_e91_paired.json`.
