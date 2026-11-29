# Client 18 Forecasting Method Research (2026-11-29)

## Scope

This is a read-only research synthesis of repository artifacts and forecasting literature.
No experiments, jobs, model edits, or data edits were performed.
All scores below are reproduced from the named repository reports and their machine-readable artifacts; they are historical diagnostics, not new measurements.

## Repository evidence

| Evidence | Verified artifact result | Source |
|---|---|---|
| Long-horizon degradation remains after matching target week and series | On 34 matched target weeks in new confirmation, Client 18 VN1 was 82.91% at H1-H4 and 135.12% at H10-H13, a 52.21 percentage-point gap. | `reports/client_hypotheses_eda/hypothesis_validation.md`, “Matched horizon comparison”; underlying validation tables under `reports/client_hypotheses_eda/validation/`. |
| Client 18 has sparse item-level histories | The client has 741 series; the mean trailing-history zero rate was 64.2% and 38.5% of series were dormant by the repository's 13-week definition. | `reports/client_hypotheses_eda/client_specific_hypotheses.md`, “History and zero-demand profile”. |
| Warehouse 177 is most affected at long leads | In new confirmation, Client 18 warehouse 177 H10-H13 had 161.5% VN1 and +51.8% signed bias; the other warehouses had 105.4% VN1 and -3.1% bias. Warehouse 177 represented 73.2% of absolute error versus 71.4% of revenue. | `reports/client_hypotheses_eda/hypothesis_validation.md`; `reports/client_hypotheses_eda/validation/terminal_vi.txt`; `summary_slices.csv`. |
| Dormant series are not a large aggregate driver | Dormant series contributed 0.7% of Client 18 confirmation error, despite their high share of series. | `reports/client_hypotheses_eda/hypothesis_validation.md`; `reports/client_hypotheses_eda/validation/terminal_vi.txt`. |
| One client-wide scalar was unstable | Scalar 1.08 was selected on both fit protocols. Client 18 VN1 rose from 103.62% to 113.88% on old test and from 101.86% to 113.41% on new confirmation. Full VN1 also rose from 52.14% to 53.00% and from 50.47% to 50.84%, respectively. | `reports/experiment_top_contributor_calibration.md`, “Client 18”; corresponding experiment results in `kaggle_top_contributor_calibration/`. |
| Warehouse-177 horizon-bucket scalars did not transfer | The old-fit scales were 1.12 for H1-H4, 1.05 for H5-H9, and 1.05 for H10-H13. Old-test full VN1 rose 52.14% to 52.64%, and whole-Client-18 VN1 rose 103.62% to 109.62%. New-fit scales were 1.06, 1.05, and 1.06 for the same buckets; confirmation full VN1 rose 50.47% to 50.68%, and whole-Client-18 VN1 rose 101.86% to 108.19%. | `reports/report_2026-11-29_top_client_followup_experiments.md`, arms `old_client18_warehouse177_horizon_buckets` and `new_client18_warehouse177_horizon_buckets`; checked against `kaggle_top_client_followup/pulled-final/top_client_followup/results.json`. |

The horizon-bucket treatment was a post-hoc output multiplier applied only to Client 18 warehouse 177, selected separately by horizon bucket on each fit set.
It changed the forecast but not the underlying model.
The observed gain in some fit-slice scores therefore did not establish held-out benefit.

The old test origins (131, 144, 157, 170) are also among the 22 new-confirmation origins.
The two protocols are required complementary retrospective checks, not independent replications.
Client 0 scores are unavailable on old validation and new selection because those labels are not trusted; report Client 0 only where the repository marks labels trusted.

## Candidate methods

### 1. Horizon-aware residual correction for Client 18 warehouse 177

**Hypothesis.** A small, regularized model of historical out-of-sample residuals, using lead time and target-calendar features, will correct the specific H10-H13 warehouse-177 error pattern better than fixed horizon-bucket multipliers.

**Rationale.** The matched-target-week analysis isolates a large late-horizon degradation, while the warehouse-level diagnostic localizes positive long-lead bias to warehouse 177.
Prior bucket scalars failed on both confirmation sets, so this should learn a smooth residual adjustment with shrinkage toward zero rather than add more hand-selected buckets.
Direct horizon-specific forecasting is an established multi-step strategy; it trades recursive bias for higher estimation variance, especially at longer leads ([Taieb et al., 2014](https://proceedings.mlr.press/v32/taieb14.pdf)).

**One-factor comparison.** Keep the frozen baseline forecast and all other clients unchanged; replace only Client 18 warehouse 177 predictions with the baseline plus a regularized residual correction.
Use a predeclared compact feature set such as horizon, target-week quarter, and recent history available at the origin.
Fit with only pre-origin rows and out-of-fold/rolling-origin predictions; do not train on in-sample fitted residuals.

**Risks.** The correction scope is sparse relative to all panel cells, and rolling origins and overlapping 13-week targets are dependent.
The 2022-to-2023 bias reversal and within-bucket variability may make a learned correction unstable.
Do not add warehouse, product, quarter, or interaction features after inspecting confirmation results.

### 2. Client-specific/global-shared direct multi-horizon model

**Hypothesis.** A direct model for Client 18 that shares statistical strength across its warehouse-product series, with client/warehouse identity and horizon features, will outperform treating Client 18 as a single final-output scalar adjustment.

**Rationale.** The repository has a large grouped forecasting setup and 741 series for Client 18, while fitting a separate model per series could leave less history per estimator.
Research on groups of time series finds global methods can be competitive with or outperform local per-series methods, including on heterogeneous collections ([Montero-Manso & Hyndman, 2021](https://doi.org/10.1016/j.ijforecast.2021.03.004)).
Direct multi-step models can target each lead explicitly, with the small-sample variance trade-off documented in the multi-step literature ([Taieb et al., 2014](https://proceedings.mlr.press/v32/taieb14.pdf)).

**One-factor comparison.** Compare a single pooled Client 18 direct learner against the frozen final blend, changing only the Client 18 forecast-generation method.
Use the existing per-origin GBM training protocol, restrict every feature to information available at that origin, and lock tuning on the fit partition.
Keep all non-Client-18 forecasts unchanged.

**Risks.** The effective sample size is origins and independent target periods, not the count of correlated series-horizon rows.
The 29 selection origins and four old validation origins are small for model and feature selection; test a deliberately low-complexity learner first.
Client 18 and warehouse IDs may encode historical patterns that drift, so report warehouse-level and quarterly errors as diagnostics rather than tune to confirmation slices.

### 3. Two-stage occurrence and positive-size model

**Hypothesis.** A pooled Client 18 model that predicts whether weekly sales are positive and then estimates the positive revenue amount will improve point forecasts for sparse series without a blanket uplift.

**Rationale.** The repository reports a 64.2% trailing-history zero rate and 69.3% zero target cells for Client 18.
Dormant series contributed only 0.7% of confirmation error, so the motivation is item-week intermittency, not blanket suppression of dormant items.
Published intermittent-demand work supports separating occurrence classification from positive-size regression and reports results on a 516-series industrial dataset ([Rožanec et al., 2022](https://www.mdpi.com/2071-1050/14/15/9295)).

**One-factor comparison.** Use sequential pairs.
First replace only the Client 18 occurrence decision while retaining baseline positive-size predictions.
Only if that pair has a held-out signal, freeze its occurrence decisions and compare baseline magnitudes with a separately trained positive-size model.
Do not fit both stages to the confirmation labels.

**Risks.** Sales zeros may represent unobserved demand or availability constraints; the repository has no inventory or promotion history to distinguish these causes.
Positive examples are fewer than all item-weeks, while the 741 series and rolling windows are correlated.
Calibrate occurrence probabilities using only fit origins and use revenue VN1 as the deployment metric; do not select a threshold on confirmation.

## Fair evaluation protocol

Evaluate every method as a paired comparison against the same synchronized baseline, data, valid masks, origins, scorer, environment, seed, and per-origin GBM procedure.
Change one factor per comparison and lock all hyperparameters before scoring its corresponding holdout.

| Protocol | Fit/selection | Held-out score |
|---|---|---|
| Old | Four 2022 validation origins: 79, 92, 105, 118 | Four 2023 test origins: 131, 144, 157, 170 |
| New | 29 selection origins | 22 confirmation origins |

For each protocol, report full VN1, Client 18 VN1, Client 0 VN1 where trusted, other-45-client VN1, treatment-scope VN1 for warehouse-only methods, and MAE/bias support.
Report calendar-quarter MAE and VN1 from target weeks, with contributing-origin counts and flags for fewer than three origins and quarter-crossing partial horizons.
For analysis of method selection, the fit sets are selection evidence only; do not present their in-sample scores as held-out gains.
Use the same scorer and baseline recomputation for Before and After.

## Prioritized next steps

1. Start with Method 1 because the strongest evidence is horizon- and warehouse-localized, while the failed bucket multiplier gives a specific reason to test a smooth, regularized residual model.
2. Test Method 3 as sequential occurrence-only then positive-size pairs; the repository's sparse-history evidence supports the hypothesis, but operational stockout data is absent.
3. Consider Method 2 only if feature and model selection can be kept compact and strictly nested inside the fit origins; it has the highest model-selection and sample-size risk.
4. Treat both protocol results as retrospective because of the overlap; reserve a later untouched chronological period for any production decision.

## References

- Taieb, S. B., et al. (2014). “Boosting multi-step autoregressive forecasts.” *Proceedings of ICML*. [Paper](https://proceedings.mlr.press/v32/taieb14.pdf).
- Montero-Manso, P., & Hyndman, R. J. (2021). “Principles and algorithms for forecasting groups of time series: Locality and globality.” *International Journal of Forecasting*. [DOI](https://doi.org/10.1016/j.ijforecast.2021.03.004).
- Rožanec, J. M., Fortuna, B., & Mladenić, D. (2022). “Reframing Demand Forecasting: A Two-Fold Approach for Lumpy and Intermittent Demand.” *Sustainability*. [Article](https://www.mdpi.com/2071-1050/14/15/9295).
- Tashman, L. J. (2000). “Out-of-sample tests of forecasting accuracy: An analysis and review.” *International Journal of Forecasting*. [Article](https://www.sciencedirect.com/science/article/pii/S0169207000000650).
- Hyndman, R. J., & Athanasopoulos, G. *Forecasting: Principles and Practice*, Section 5.10, “Time series cross-validation.” [Chapter](https://otexts.com/fpptr/tscv.html).
