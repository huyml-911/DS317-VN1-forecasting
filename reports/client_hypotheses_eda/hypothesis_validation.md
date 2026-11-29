# Validation of Client-Specific Error Hypotheses

## Scope and method

This is a read-only diagnosis using the frozen final group-blend forecasts from the synchronized baseline package.
No model was trained, tuned, or changed.
The analysis covers the old 2022 validation and 2023 test origins, plus the new 29-origin selection and 22-origin confirmation sets.
For diagnostic slices, forecasts are paired with the same valid series and target weeks within each origin.
History-based activity, age, and growth groups use information strictly before the forecast origin.
Quarter metrics assign each forecast cell by its target week, pool cells within each origin-quarter, then average origin-quarter scores.
The new origins overlap the old protocol and rolling windows overlap one another, so consistency across splits is descriptive evidence, not independent statistical replication.

## Conclusions by client

| Client | Hypothesis tested | Evidence on new confirmation | Conclusion and next direction |
|---:|---|---|---|
| 18 | Long-horizon error is real after controlling for the target week and series; warehouse 177 and dormant series explain the high score. | On 34 matched target weeks and the same series, H10-H13 VN1 is 135.12% versus 82.91% at H1-H4. In warehouse 177, H10-H13 VN1 is 161.5% with +51.8% bias; other warehouses are 105.4% with -3.1% bias. Warehouse 177 has 73.2% of absolute error versus 71.4% of revenue, while dormant series contribute only 0.7% of total error. | **Long-horizon effect supported; dormant-series explanation rejected as a material contributor.** Warehouse 177's share of total error is only mildly above its revenue share, but its late-horizon normalized error is much worse. A horizon-dependent correction targeted to warehouse 177 is a candidate for a one-factor experiment. |
| 14 | The high score is caused mostly by excessive forecasts on actual-zero cells. | Confirmation zero cells account for 47.3% of absolute error and 47.5% of forecast revenue. But positive cells account for the other 52.7% of error, and their bias is -39.3% (positive-cell forecast is only about 61.5% of actual revenue). The split appears in all protocols: zero-cell error share is 30.7% old validation, 44.5% old test, 28.0% new selection, and 47.3% new confirmation. | **A two-sided failure is supported, not a zero-only failure.** The model allocates too much to zero outcomes and too little to positive outcomes. A hurdle-style treatment is worth testing, but test zero-occurrence adjustment and positive-size adjustment as separate sequential factors. |
| 21 | Warehouse 136 causes disproportionate error; young series explain the temporal bias reversals. | Warehouse 136 is 22.7% of confirmation absolute error versus 9.1% of revenue; it remains 17.0% vs 7.8% on old test, 5.6% vs 1.8% on selection, and 5.9% vs 1.8% on old validation. Excluding products 7572 and 11751, warehouse 136 still contributes 10.1% of confirmation error versus 3.9% of revenue. Age effects are not stable: under-26-week VN1 is 58.1% on selection but 102.1% on confirmation; 52-week-plus is 47.4% then 136.6%. | **Warehouse 136 concentration is supported; a stable age-routing rule is not.** Test a warehouse-136-only correction before any age-based routing. Its error share changes considerably across periods, so assess both splits and report quarter stability. |
| 5 | Underforecast is primarily caused by recent-growth series or zero handling. | Positive target cells account for 91.7% of confirmation error and 95.7% of forecast revenue; their bias is -14.8%. Zero targets account for only 8.3% of error. In the recent-growth cohort, error share is 44.6% versus 43.7% of revenue, so rising series are not disproportionately responsible. Bias remains negative across all major warehouses: -6.8% in warehouse 58, -8.1% in warehouse 56, and -14.3% elsewhere. | **Broad underforecast on positive demand is supported; a special rising-series or zero-cell fix is not.** A client-level uplift is the most direct remaining candidate, but prior scalar calibration improved client VN1 while changing full VN1 by only -0.01 pp on confirmation and slightly worsening old-test full VN1. Do not repeat it without a different objective. |

## Matched horizon comparison

To distinguish lead-time effects from seasonal target-week composition, short and long forecasts were compared on the same target week and same series.
For each target week and horizon band, forecasts from origins in that split were averaged per series before scoring.
This paired view is descriptive and differs from the official per-origin VN1 aggregation.

| Split | Client | H1-H4 VN1 | H10-H13 VN1 | Change |
|---|---:|---:|---:|---:|
| New selection | 18 | 55.12% | 76.15% | +21.03 pp |
| New confirmation | 18 | 82.91% | 135.12% | +52.21 pp |
| New selection | 14 | 106.27% | 120.49% | +14.22 pp |
| New confirmation | 14 | 142.68% | 187.46% | +44.78 pp |
| New selection | 21 | 40.54% | 64.54% | +24.00 pp |
| New confirmation | 21 | 64.58% | 93.50% | +28.92 pp |
| New selection | 5 | 61.55% | 88.36% | +26.81 pp |
| New confirmation | 5 | 44.89% | 64.27% | +19.38 pp |

Long-horizon degradation persists for all four clients after matching target week and series.
Client 14 remains severely inaccurate even at short horizons, so its problem is not explained by horizon alone.

## Confirmation-set quarterly scores

| Client | Target quarter | MAE | VN1 | Contributing origins |
|---:|---|---:|---:|---:|
| 18 | 2023 Q1 | 56.92% | 61.58% | 6 |
| 18 | 2023 Q2 | 85.05% | 116.82% | 13 |
| 18 | 2023 Q3 | 78.59% | 91.52% | 13 |
| 18 | 2023 Q4 | 102.51% | 137.67% | 8 |
| 18 | 2024 Q1 | 106.88% | 133.19% | 1 |
| 14 | 2023 Q1 | 109.55% | 130.37% | 6 |
| 14 | 2023 Q2 | 116.78% | 143.36% | 13 |
| 14 | 2023 Q3 | 119.73% | 139.51% | 13 |
| 14 | 2023 Q4 | 125.80% | 165.13% | 8 |
| 14 | 2024 Q1 | 113.30% | 117.83% | 1 |
| 21 | 2023 Q1 | 60.18% | 74.82% | 6 |
| 21 | 2023 Q2 | 73.42% | 89.41% | 13 |
| 21 | 2023 Q3 | 52.97% | 68.05% | 13 |
| 21 | 2023 Q4 | 62.20% | 89.61% | 8 |
| 21 | 2024 Q1 | 52.13% | 79.16% | 1 |
| 5 | 2023 Q1 | 38.68% | 47.26% | 6 |
| 5 | 2023 Q2 | 46.01% | 58.44% | 13 |
| 5 | 2023 Q3 | 44.16% | 52.04% | 13 |
| 5 | 2023 Q4 | 57.69% | 71.76% | 8 |
| 5 | 2024 Q1 | 62.73% | 68.92% | 1 |

Quarter windows are partial because 13-week forecasts cross quarter boundaries.
Q1 2024 has one origin and is not a stable quarterly estimate.

## Proposed next experiments

1. **Client 14:** Compare the unchanged baseline with only an occurrence/zero-cell correction, leaving positive-size forecasts untouched.
   If that helps the target client without harming full VN1, test positive-size scaling as a separate next pair.
2. **Client 18:** Compare the unchanged baseline with a horizon-dependent correction only for Client 18 warehouse 177.
   Fit its parameters on selection origins and evaluate on confirmation, with the old split reported as a historical cross-check.
3. **Client 21:** Compare the unchanged baseline with a correction only for warehouse 136.
   Do not add age routing unless a future time split reproduces the age effect.
4. **Client 5:** Do not repeat scalar calibration as the immediate next step; prior tests found weak or negative full-score effects.
   Keep it as a control while prioritizing the more localized Client 14, 18, and 21 mechanisms.

Each experiment must change one factor and report the same baseline before/after, full VN1, client VN1, other-client VN1, both split protocols, and MAE/VN1 by target quarter.

## Reproducibility

- Read-only Git Bash script: `scripts/44_validate_client_error_hypotheses.py`.
- Frozen source and prediction integrity are inherited from `reports/baseline_tron_nhom_hai_cach_chia.md`.
- Origin-level results: `reports/client_hypotheses_eda/validation/origin_slices.csv`.
- Split summaries: `reports/client_hypotheses_eda/validation/summary_slices.csv`.
- Same-target-week horizon matching: `reports/client_hypotheses_eda/validation/matched_target_week_horizon.csv`.
