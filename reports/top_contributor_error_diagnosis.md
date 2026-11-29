# Top-Contributor Error Diagnosis

## Scope and scoring

This inspection explains where the high client-level VN1 scores come from before choosing another model change.
It uses the existing Kaggle CPU diagnostics for the 22 new confirmation origins; no model was trained or modified for this analysis.
VN1, MAE, and signed bias are means over origins, matching the baseline scoring protocol.
Warehouse and product error shares aggregate absolute error and actual revenue over the same origins.
These are descriptive associations, not causal proof.

| Client | VN1 | MAE | Signed bias | Positive / negative origin biases | Main observed pattern |
|---:|---:|---:|---:|---:|---|
| 18 | 101.86% | 81.79% | +16.62% | 18 / 4 | Error rises sharply with horizon; warehouse 177 dominates both revenue and error. |
| 14 | 136.21% | 115.15% | +15.45% | 19 / 3 | Very high error even at horizon 1; all sales are in warehouse 198 and errors are diffuse across products. |
| 21 | 77.82% | 61.61% | +0.80% | 10 / 12 | Error grows with horizon; near-zero average bias hides strong reversals between origins. |
| 5 | 58.17% | 47.16% | -10.93% | 1 / 21 | Persistent underforecast, especially at late 2023 origins and longer horizons. |

## Evidence by client

### Client 18

VN1 rises from 65.3% at horizon 1 to 153.7% at horizon 13; horizon-13 signed bias is +44.2%.
Eighteen of 22 origins have positive bias.
The worst origins are 165 (forecast starts 2023-09-04; VN1 138.2%, bias +37.7%), 141 (2023-03-20; 133.6%, +43.4%), and 169 (2023-10-02; 129.8%, +27.5%).
Warehouse 177 accounts for 71.4% of actual revenue and 73.4% of absolute error, with pooled MAE 83.0% and signed bias +26.3%.
Chronos-2 alone has mean VN1 96.4%, better than the blend at 101.9%; GBM is 109.4% and TSB is 147.4%.

**Interpretation:** warehouse 177 contributes most absolute error largely because it holds most client revenue; its confirmation error share (73.4%) is only slightly above its revenue share (71.4%).
The later matched validation found a much larger warehouse-specific problem at long horizons: H10-H13 VN1 161.5% with +51.8% bias in warehouse 177, versus 105.4% and -3.1% elsewhere.
Dormant series contributed under 1% of total error, so they are not a material explanation.
This does not establish why the late-horizon overforecast occurs; inventory, promotion, and other operational causes are unavailable.

### Client 14

VN1 is already 131.6% at horizon 1 and rises to 170.5% at horizon 13.
Nineteen of 22 origins have positive bias.
The worst origins are 159 (2023-07-24; VN1 169.4%, bias +36.4%), 152 (2023-06-05; 169.2%, +41.6%), and 157 (2023-07-10; 168.9%, +38.0%).
All actual revenue is assigned to warehouse 198, so there is no within-client warehouse contrast to explain the error.
The errors are spread across 286 products: the largest product accounts for about 2.7% of absolute error.
Chronos-2 alone has mean VN1 122.7%, below the blend at 136.2%; GBM is 144.4%, Naive 158.9%, and TSB 143.4%.

**Interpretation:** the high score is broad across the client's product assortment and is not driven by one warehouse choice or one product.
The positive bias is common across origins, while the model components still have large errors individually.

### Client 21

VN1 rises from 55.3% at horizon 1 to 103.0% at horizon 13.
The aggregate signed bias is only +0.80%, but this masks opposing errors: origin 157 has bias -29.9%, while origin 170 has +37.0%.
The worst origins are 169 (2023-10-02; VN1 111.1%, bias +41.4%), 167 (2023-09-18; 102.1%, +36.3%), and 170 (2023-10-09; 101.5%, +37.0%).
Warehouse 136 contributes 22.8% of absolute error while representing 9.1% of revenue.
Products 7572 and 11751 together account for 53.5% of absolute error and 60.8% of revenue.
Chronos-2 alone has mean VN1 74.1%, below the blend at 77.8%; GBM is 76.6%.

**Interpretation:** the near-zero mean bias is cancellation across time, not consistently calibrated forecasts.
Errors increase with horizon and are disproportionately concentrated in warehouse 136.

### Client 5

VN1 rises from 38.0% at horizon 1 to 72.8% at horizon 13.
Twenty-one of 22 origins have negative bias.
Origins 167, 169, and 170 (2023-09-18 through 2023-10-09) have VN1 75.1%, 77.8%, and 76.8%, with bias -19.3%, -20.7%, and -20.1%.
Underforecasting also appears across multiple major warehouses: warehouse 58 represents 39.6% of revenue with bias -6.8%, warehouse 56 represents 24.6% with bias -8.2%, and warehouses 10 and 33 also have negative bias.
GBM and the blend are similar (VN1 58.0% and 58.2%); Chronos-2 is 59.5%, while Naive and TSB are worse at 72.8% and 78.9%.

**Interpretation:** the error has a stable underforecast direction across origins and is not isolated to one product or warehouse.
The larger misses near the end of the horizon and in late 2023 are consistent with a changing level or demand pattern, but the current diagnostic files cannot distinguish those causes.

## Quarterly MAE and VN1 by forecast target quarter

Each forecasted week is assigned to its calendar quarter using the target week, not the forecast origin date.
Within each origin and quarter, weekly MAE and signed bias are pooled with actual revenue as weights; quarterly VN1 is MAE plus the absolute signed bias.
The reported values are averages across origins that contribute forecasts to that quarter.
Forecasts overlap between origins, and some 13-week horizons cross quarter boundaries, so these are descriptive scores for the confirmation forecast windows rather than independent quarterly test sets.
The 2024 Q1 rows have only one contributing origin and are not stable quarter estimates.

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

## Error patterns and candidate explanations

| Client | Observable error pattern | Evidence-based interpretation | Still unverified |
|---:|---|---|---|
| 18 | Error is moderate at H1, then grows sharply by H13; 2023 Q4 is especially poor. | Forecast level or trend drifts upward relative to actuals over longer horizons; warehouse 177 contributes most of both revenue and absolute error. | Whether the drift comes from real demand changes, promotions, stock availability, or an over-responsive trend feature. |
| 14 | Error is already extreme at H1 and remains extreme through the horizon and across quarters. | This is not mainly a long-horizon-only problem. Error is broad across products within its only selling warehouse, suggesting a client-wide level/calibration or input-data issue. | Price, assortment, inventory, and any client-specific preprocessing or mapping issue. |
| 21 | H1 is comparatively better, while error rises at longer horizons; mean bias is near zero. | Opposite signed errors cancel across origins. The late-horizon deterioration and warehouse 136 concentration merit time-specific review. | Whether this is a true trend/seasonality change or just a few volatile origins/products. |
| 5 | H1 is lowest, H13 is higher; forecasts are under-biased in 21 of 22 origins, with poorer scores in late 2023/Q4. | Persistent underforecasting plus horizon growth; this is consistent with a level increase the forecasts fail to carry forward. | Whether the level increase reflects demand, price, availability recovery, or another unobserved driver. |

These are diagnosed error mechanisms, not proven operational root causes.
The available exports do not include stock availability, promotions, price changes, or series-level lifecycle/zero-rate fields.

## Context and controls

On the same new confirmation origins, Client 0 has VN1 55.92% on its trusted labels, while unchanged controls Clients 38, 41, and 22 score 30.30%, 35.05%, and 40.02%.
The diagnostic decomposition shows that the four high-error clients do not share one common failure mode: Client 18 is concentrated in one warehouse, Client 14 is diffuse within a single warehouse, Client 21 has offsetting time bias, and Client 5 has persistent underforecasting.

## Limits and follow-up evidence needed

The exported diagnostics contain errors by origin, horizon, warehouse, product, and model component.
They do not contain stock availability, promotions, price changes, series age, or series-level zero-rate summaries.
Therefore, the analysis can identify where and when errors occur, but it cannot attribute them to stockouts, assortment changes, price effects, or intermittent demand.
Use series-level history and those operational covariates for a causal follow-up before selecting or tuning a method.

## Reproducible inputs

- Read-only terminal inspection: `scripts/42_inspect_top_contributor_errors.py`.
- Kaggle outputs: `kaggle_top_contributor_calibration/pulled/top_contributor_calibration/by_origin.csv`, `by_horizon.csv`, `by_warehouse_product.csv`, and `by_model_component.csv`.
- Baseline protocol and split definitions: `reports/baseline_tron_nhom_hai_cach_chia.md`.
