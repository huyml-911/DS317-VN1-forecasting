# Client-Specific Error Hypotheses and EDA

## Scope and safeguards

This read-only analysis studies Clients 18, 14, 21, and 5 on the 22 new confirmation origins.
It combines pre-origin history from the synchronized demo parquet with the frozen final group-blend predictions and the previously exported error diagnostics.
No model was trained, tuned, or changed.
All historical activity features use weeks strictly before each forecast origin.
The repeated rolling origins overlap, so patterns are evidence for follow-up rather than independent causal proof.

## Summary of per-client diagnoses

| Client | Main observed failure mode | EDA evidence | Leading hypothesis | Candidate direction to test later |
|---:|---|---|---|---|
| 18 | Long-horizon overforecast concentrated in warehouse 177. | VN1 rises from 65.3% at H1 to 153.7% at H13; H13 bias is +44.2%. Warehouse 177 carries 71.4% of revenue and 73.4% of absolute error. Only 11.3% of forecast revenue is allocated to actual-zero cells, despite 69.3% zero targets. | The main problem is forecast level or seasonal extrapolation on continuing sales, especially in warehouse 177, rather than broadly predicting demand on zero cells. Dormant series (38.5% of series have no sales in the latest 13 observed weeks) may also make a global client forecast unstable. | First validate the warehouse 177 and continuing-series slices. If stable, compare a warehouse-specific recent-level/seasonal correction against the unchanged blend. Do not apply a global client scalar. |
| 14 | Broad overforecast, already severe at H1, with substantial forecast assigned to zero outcomes. | VN1 is 131.6% at H1 and 170.5% at H13; 19/22 origin biases are positive. Actual zeros are 64.6% of target cells, while 47.6% of forecast revenue falls on those zero cells. Forecast/actual revenue ratio is 1.25x. Errors are diffuse across 286 products in its sole sales warehouse, 198. | Excess forecast probability on intermittent/zero cells is a plausible major contributor. A client-wide level or data mapping issue remains possible because all products and the only warehouse share the poor score. | Decompose false-positive zero-cell error by product and origin. If it persists, test occurrence calibration alone (a hurdle gate), keeping positive-size predictions fixed; then separately test conditional positive-size calibration. |
| 21 | Forecast quality deteriorates with horizon and bias changes sign across periods. | VN1 rises from 55.3% at H1 to 103.0% at H13. Quarterly signed bias changes from -10.2% in Q1 to +10.6% in Q2, -14.5% in Q3, and +17.0% in Q4. 43.8% of series are under 26 weeks old on average, and recent 13-week revenue is up 10.9% versus the prior 13 weeks. Warehouse 136 creates 22.8% of error against 9.1% of revenue. | A single multiplicative correction is unlikely to fit. Time-varying demand/assortment and warehouse 136 exposure may combine with long-horizon drift. The near-zero average bias is cancellation, not calibration. | Compare per-origin and horizon errors within warehouse 136 versus other warehouses, then stratify by series age and recent growth. If effects persist, test one time-varying/recency feature family or a warehouse-specific adjustment. |
| 5 | Persistent underforecast of positive demand, worsening at longer horizons and late in 2023. | 21/22 origin biases are negative. VN1 rises from 38.0% at H1 to 72.8% at H13. Recent 13-week revenue is up 6.6% versus the preceding 13 weeks; forecast/actual revenue is 0.91x. Only 4.3% of forecast revenue lands on actual-zero cells, versus 35.0% zero targets. Underforecast appears across multiple large warehouses. | Missing level/trend carry-forward on selling cells is more plausible than excessive zero forecasts. A small amount of recent growth may be attenuated by the current model. | Verify errors on positive target cells by warehouse and recent-growth cohort. If consistent, test a recent-level/trend feature or a modest conditional-positive uplift as separate one-factor experiments. Avoid changing zero handling at the same time. |

The zero-cell forecast share is the mean across origin-horizon slices of forecast revenue assigned to cells whose actual revenue is zero.
It is a diagnostic indicator, not a probability calibration metric, because these models emit continuous revenue forecasts.

## History and zero-demand profile

The 13-week zero rate is computed only over a series' observed history beginning at `history_start_week`.
“Active” means at least one positive-sales week in the 13 weeks before the forecast origin.
“Dormant” means the series had sold before the origin but had no positive sales in that recent 13-week window.
Values below are averages across the 22 confirmation origins.

| Client | Series | Active in last 13 weeks | Dormant | Series younger than 26 weeks | Historical zero rate, last 13 weeks | Revenue change, recent 13 vs prior 13 weeks |
|---:|---:|---:|---:|---:|---:|---:|
| 18 | 741 | 49.8% | 38.5% | 24.1% | 64.2% | -0.9% |
| 14 | 292 | 88.0% | 9.9% | 10.9% | 59.4% | -15.1% |
| 21 | 210 | 86.1% | 2.2% | 43.8% | 22.7% | +10.9% |
| 5 | 795 | 81.4% | 6.4% | 21.4% | 26.0% | +6.6% |

Clients 18 and 14 have much higher zero rates than Clients 21 and 5, but their errors differ: Client 18's blend puts relatively little forecast on zero outcomes, while Client 14 puts a large fraction there.
This supports treating them with different hypotheses rather than applying one intermittent-demand method to all four.

## Target-quarter performance

Each target week is assigned to its calendar quarter.
Within each origin and quarter, forecast and actual revenue are pooled over valid client cells, then MAE and signed bias are computed; VN1 is MAE plus the absolute signed bias.
The table averages origin-quarter scores.
Confirmation windows overlap and can cover only part of a quarter; Q1 2024 has one contributing origin and is not a stable estimate.

| Client | Target quarter | MAE | VN1 | Origins |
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

## Hypothesis tests before changing models

1. **Client 18:** Within each origin, compare warehouse 177 and other warehouses across the same H1-H13 windows; split continuing series, dormant series, and recent entrants.
   Check if positive bias emerges only at long horizons and whether the error coincides with changes in active-product count, price, or actual sales level.
2. **Client 14:** For every origin, partition absolute error into actual-zero and actual-positive target cells.
   Report false-positive forecast revenue on actual zeros by product and horizon, and compare forecast-to-actual ratios on positive cells.
   A zero-gating hypothesis is supported only if zero cells account for material aggregate error repeatedly, not just a large share of forecast dollars.
3. **Client 21:** Plot origin-level bias by quarter, horizon, warehouse, and age cohort using matched series.
   Test whether warehouse 136 or younger series explain the sign reversals and whether the same pattern repeats over several origins.
4. **Client 5:** Decompose underforecast by actual-positive versus actual-zero cells, warehouse, and recent 13-week growth cohort.
   Test whether errors are more negative for series with positive pre-origin growth and whether the pattern remains after controlling for large warehouses.

## Existing scalar-calibration evidence

Do not repeat a single client-level multiplier as the next experiment.
The prior frozen-forecast calibration improved Client 14's confirmation VN1 from 136.21% to 119.27%, but full VN1 changed by only -0.04 percentage points.
Client 5 improved from 58.17% to 54.55%, while full VN1 changed by only -0.01 points.
Client 21 selected multiplier 1.00 and did not change.
Client 18 worsened from 101.86% to 113.41% on confirmation.
Those results support investigating within-client mechanisms, especially Client 14 zero-cell forecasts, and do not establish a general scalar correction.
They are retrospective because the old test origins overlap the new confirmation origins.

## Limits and decision

These EDA results support different candidate mechanisms but do not prove causes such as stockouts, promotions, pricing decisions, or assortment policy.
The parquet has sales, price, flat-period, and spike indicators, but no inventory, promotion, or availability history.
Therefore, the next step should be targeted slice validation and operational-data checks, followed by one-factor forecast experiments on both split protocols.
Do not combine the candidate treatments before each has passed its own evidence check.

## Reproducibility

- Read-only script: `scripts/43_client_specific_hypotheses_eda.py`.
- Terminal inspection uses Git Bash from the project root.
- CSV outputs and horizon figure: `reports/client_hypotheses_eda/`.
- Prior error decomposition: `reports/top_contributor_error_diagnosis.md`.
- Baseline split protocol: `reports/baseline_tron_nhom_hai_cach_chia.md`.
