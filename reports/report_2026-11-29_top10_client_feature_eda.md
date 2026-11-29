# Top 10 Client Feature Engineering EDA (2026-11-29)

## Scope and integrity checks

This read-only study scores saved group-blend forecasts for the fixed Top 10 client set 0, 5, 14, 18, 21, 22, 26, 38, 41, and 42.
No model was trained or changed.
The source package is `results/goi_demo_VN1.zip`, and 57 saved origins were checked against the synchronized revenue labels and flat-period validity masks.
The old 2023 test reproduces full VN1 at 52.1375% and the new confirmation reproduces 50.4679%, within 0.03 pp of the expected 52.14% and 50.47%.
Client 0 is included only from origin 138, following the existing trusted-label cutoff.
The old 2023 test origins are also members of new confirmation, so the two scores are retrospective checks rather than independent replication.

## Current shared feature coverage

The global v2 GBM has 54 features covering recent levels and lags, 4/8/13/26/52-week summaries, trend and volatility, zero frequency and zero-run state, series age, price and price change, horizon and calendar seasonality, and client/warehouse/product aggregate context.
The feature inventory also includes product sibling level and client identity, while the final blend combines the GBM with Chronos-2, naive, and TSB forecasts.
The shared GBM feature inventory does not list categorical warehouse or product IDs, explicit client-by-warehouse-by-horizon interactions, promotion history, or inventory/availability history.
These are candidate gaps only, because a feature inventory does not measure feature importance or prove that a feature would improve forecasts.

## Baseline score verification

| Protocol | Origins | Full VN1 |
|---|---:|---:|
| old_2022_validation | 4 | 58.12% |
| old_2023_test | 4 | 52.14% |
| new_selection | 29 | 64.05% |
| new_confirmation | 22 | 50.47% |
| all_saved_origins | 57 | 58.63% |

## Client feature map

| Client | Error evidence and candidate feature | Coverage and caveat |
|---:|---|---|
| 0 | Confirmation H1→H13 VN1 falls 77.7→63.2%; quarterly scores are 51.4% in Q2, 62.3% in Q3, 58.6% in Q4, but only 1 origin reaches 2024Q1. Existing detailed EDA found December forecast 34.24% above actual. Consider month-position conditional on assortment mix only if it adds signal beyond seasonal features. | Already has week-of-year, Q4 flag/share, seasonal terms, and warehouse/product aggregate context. Trusted labels start at origin 138; there are no trusted selection labels and only two Q4 observations. No promotion or inventory covariates. |
| 5 | Confirmation bias is negative on 21/22 origins and H1→H13 VN1 worsens 38.0→72.8%; quarter scores rise to 71.8% in Q4. Broad underforecast does not isolate one missing feature. | Recent levels/lags, trend, occurrence, price, seasonality, and hierarchy context already exist. Availability and promotion history are absent; scale/conditional forecast behavior may be a model issue. |
| 14 | H1→H13 rises 131.6→170.5%; every confirmation revenue/error cell is in warehouse 198, while no product dominates. Error persists across quarters. Prior zero-vs-positive EDA suggests occurrence and positive-size decomposition, not a clear missing history feature. | Zero frequency/run, age, price, and hierarchy context already exist. Verify labels, revenue mapping, and availability; one warehouse prevents estimating a warehouse contrast. |
| 18 | H1→H13 rises 65.3→153.7%; Q4 is 137.7% over 8 origins. Warehouse 177 contributes 73.3% of absolute error vs 71.4% of revenue, with +26.3% bias. A target-quarter-by-lead conditional is a weak candidate, not a warehouse-177-by-lead feature. | Calendar, horizon, and aggregate context exist; categorical warehouse ID does not. Explicit warehouse-177×h previously failed heldout checks. No promotion/inventory covariates. |
| 21 | H1→H13 rises 55.3→103.0%, with 6 bias sign reversals. Warehouse 136 carries 22.8% of error vs 9.1% revenue; the prior EDA found excess remains after removing two largest products. Candidate: client-conditional warehouse×lead. | Aggregate warehouse context and series age exist, but no categorical warehouse ID. Warehouse effect must replicate by split; age routing reverses. |
| 22 | H1→H13 rises 30.2→58.1%, and Q4 is 62.9% vs Q1 29.8%; however old-test H1→H13 worsens only 49.5→52.2%. Warehouse/product shares are not disproportionate to revenue. Low-priority candidate: client-conditional quarter-position×lead. | Horizon/calendar features and hierarchy aggregates already exist. Confirmation trend is not replicated on old test; no operational covariates. |
| 26 | H1→H13 worsens by 22.5 pp in old test, 33.8 pp in selection, and 37.0 pp in confirmation; confirmation bias changes sign 8 times. Q4 is 62.5% (8 origins), but no warehouse/product has a clear excess share. Candidate: client-conditional lead×recent-trend. | Lead, trend, and calendar main effects exist; explicit interaction is untested. High bias instability argues for caution; no inventory/promotion data. |
| 38 | H1→H13 worsens 18.3→55.6% across protocols; leading warehouse/product error shares are only mildly above revenue shares. Candidate identity×lead is low priority; 2024Q1 score 172.8% comes from one origin. | Aggregate hierarchy features exist; no explicit IDs. Quarter endpoint is one-origin and overall error remains comparatively low. |
| 41 | H1→H13 rises 29.6→46.8%; Q4 is 47.1% over 8 origins. Leading warehouse/product error shares do not exceed revenue shares. Keep as a control. | Horizon, calendar, and hierarchy aggregate features exist; no evidence-backed addition and no operational covariates. |
| 42 | H1→H13 worsens 32.2→66.7% in confirmation, +24.2 pp old test and +28.3 pp selection; bias changes sign 10 times. Q4 is 54.9% over 8 origins. Candidate: client-conditional lead×recent-trend, low confidence because direction is unstable. | Lead, trend, and calendar main effects exist; interaction is untested. 2024Q1 has one origin; no inventory/promotion data. |

## Quantitative diagnostic summaries

The horizon table reports origin-mean client VN1 at H1 and H13 in the 22-origin confirmation set; a positive change means degradation with lead.
| Client | H1 | H13 | H13-H1 |
|---:|---:|---:|---:|
| 0 | 77.7% | 63.2% | -14.5 pp |
| 5 | 38.0% | 72.8% | +34.7 pp |
| 14 | 131.6% | 170.5% | +38.8 pp |
| 18 | 65.3% | 153.7% | +88.4 pp |
| 21 | 55.3% | 103.0% | +47.6 pp |
| 22 | 30.2% | 58.1% | +28.0 pp |
| 26 | 35.8% | 72.8% | +36.9 pp |
| 38 | 18.3% | 55.6% | +37.3 pp |
| 41 | 29.6% | 46.8% | +17.2 pp |
| 42 | 32.2% | 66.7% | +34.5 pp |

Quarter VN1 averages origin-level scores; all 13-week forecast windows intersect quarter boundaries, so the target-week count is partial. Q4 has eight contributing origins and 2024Q1 only one.
| Client | Target quarter VN1 (contributing origins) |
|---:|---|
| 0 | 2023Q1 57.0% (n=2); 2023Q2 51.4% (n=9); 2023Q3 62.3% (n=13); 2023Q4 58.6% (n=8); 2024Q1 60.9% (n=1) |
| 5 | 2023Q1 47.3% (n=6); 2023Q2 58.4% (n=13); 2023Q3 52.0% (n=13); 2023Q4 71.8% (n=8); 2024Q1 68.9% (n=1) |
| 14 | 2023Q1 130.4% (n=6); 2023Q2 143.4% (n=13); 2023Q3 139.5% (n=13); 2023Q4 165.1% (n=8); 2024Q1 117.8% (n=1) |
| 18 | 2023Q1 61.6% (n=6); 2023Q2 116.8% (n=13); 2023Q3 91.5% (n=13); 2023Q4 137.7% (n=8); 2024Q1 133.2% (n=1) |
| 21 | 2023Q1 74.8% (n=6); 2023Q2 89.4% (n=13); 2023Q3 68.1% (n=13); 2023Q4 89.6% (n=8); 2024Q1 79.2% (n=1) |
| 22 | 2023Q1 29.8% (n=6); 2023Q2 29.7% (n=13); 2023Q3 46.3% (n=13); 2023Q4 62.9% (n=8); 2024Q1 47.5% (n=1) |
| 26 | 2023Q1 56.6% (n=6); 2023Q2 61.4% (n=13); 2023Q3 48.1% (n=13); 2023Q4 62.5% (n=8); 2024Q1 79.6% (n=1) |
| 38 | 2023Q1 27.3% (n=6); 2023Q2 27.3% (n=13); 2023Q3 26.3% (n=13); 2023Q4 38.0% (n=8); 2024Q1 172.8% (n=1) |
| 41 | 2023Q1 29.9% (n=6); 2023Q2 33.6% (n=13); 2023Q3 35.1% (n=13); 2023Q4 47.1% (n=8); 2024Q1 47.5% (n=1) |
| 42 | 2023Q1 50.8% (n=6); 2023Q2 54.2% (n=13); 2023Q3 43.4% (n=13); 2023Q4 54.9% (n=8); 2024Q1 78.2% (n=1) |

The following warehouse/product codes have the largest confirmation absolute-error shares; shares are accumulated across origin×horizon cells and compared with corresponding revenue shares.
| Client | Highest warehouse and product buckets |
|---:|---|
| 0 | warehouse 3: error 42.5%, revenue 44.3%, bias -14.5%; product 1154: error 13.9%, revenue 9.1%, bias -32.5% |
| 5 | warehouse 58: error 31.6%, revenue 39.6%, bias -6.9%; product 7637: error 2.5%, revenue 3.5%, bias -12.5% |
| 14 | warehouse 198: error 100.0%, revenue 100.0%, bias +16.0%; product 3280: error 2.6%, revenue 4.8%, bias -22.2% |
| 18 | warehouse 177: error 73.3%, revenue 71.4%, bias +26.3%; product 3443: error 7.2%, revenue 8.6%, bias +30.2% |
| 21 | warehouse 113: error 25.7%, revenue 35.3%, bias +6.8%; product 7572: error 32.6%, revenue 35.0%, bias -13.4% |
| 22 | warehouse 265: error 70.0%, revenue 78.5%, bias +0.5%; product 6181: error 12.5%, revenue 13.2%, bias -2.0% |
| 26 | warehouse 74: error 28.6%, revenue 36.0%, bias -6.9%; product 4513: error 9.1%, revenue 15.9%, bias -21.3% |
| 38 | warehouse 63: error 30.0%, revenue 26.3%, bias +2.1%; product 12903: error 12.7%, revenue 10.1%, bias +13.4% |
| 41 | warehouse 2: error 12.8%, revenue 15.4%, bias +2.9%; product 2866: error 9.9%, revenue 14.4%, bias +8.2% |
| 42 | warehouse 153: error 28.1%, revenue 30.8%, bias +2.0%; product 7079: error 7.0%, revenue 11.6%, bias -17.6% |

Bias direction is not stable for all clients: confirmation origins have 8 sign reversals for Client 26 and 10 for Client 42. See `top10_bias_reversals.csv` for every client and split.

## Evidence files

`top10_horizon.csv` contains split-tagged per-origin MAE, signed bias, and VN1 for H1-H13.
`top10_target_quarter.csv` contains split-tagged target-calendar-quarter metrics, contributing-origin counts, target-week counts, and partial-horizon flags.
`top10_warehouse_product.csv` contains per-split revenue share, absolute-error share, and signed bias by warehouse and product.
`top10_origin_bias.csv` contains per-origin client bias for sign-reversal checks.
`top10_bias_reversals.csv` summarizes positive/negative origins, sign reversals, and extreme origins by split.
`top10_split_scores.csv` contains the full-panel baseline controls.

![Confirmation VN1 by horizon](client_feature_eda_2026-11-29/top10_horizon_confirmation.png)

## Recommended comparison scope

Any follow-up should add one client-conditional feature at a time to the same global GBM while holding data, origins, masks, seed, weights, and all other settings fixed.
Score the old split and the new split, report trusted Client 0 only where available, and retain full VN1 as the global guardrail.
The detailed quarter table flags quarters with fewer than three origins and horizons that cross calendar-quarter boundaries.
No experiment is completed or approved by this diagnostic report.
