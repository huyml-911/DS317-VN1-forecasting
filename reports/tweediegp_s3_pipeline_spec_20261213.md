# S3 TweedieGP pipeline specification and source audit - 2026-12-13

## Scope and provenance

S3 is the VN1 project recipe **L1 + Z1 + P1 + T2 + N1**, as defined in the project brief.
These labels describe VN1 data preparation and training selection, not stages of the authors' TweedieGP.
The upstream reference is [Damato et al., arXiv:2502.19086v4](https://arxiv.org/html/2502.19086v4) and repository commit `2567d1322c8cc65f19df4f2d1774c610b167fb66`.
The paper's M5 experiment uses daily demand with a 28-day horizon; VN1 requires a weekly adaptation and revenue evaluation, so M5 reproduction cannot establish VN1 performance ([paper, Table 1 and data description](https://arxiv.org/html/2502.19086v4); [dataloader.py:16](../third_party/TweedieGP/src/utils/dataloader.py#L16); [06_forecast.py:47](../scripts/06_forecast.py#L47)).
The prior source audit reported no local VN1-to-TweedieGP adapter; this audit did not conduct a new repository-wide scan.

## Recipe-to-code matrix

| Step | VN1 rule / provenance | Relevant upstream evidence | Implementation consequence / unresolved issue |
| --- | --- | --- | --- |
| **L1** | Keep leading zero weeks in each series; project brief. | Upstream loads a wide numeric series and drops rows that are entirely zero before the horizon, but does not trim leading zeros within retained rows ([main.py:76-84](../third_party/TweedieGP/src/tweediegp/main.py#L76)). | Preserve every observed pre-origin zero week in the weekly GP target and time axis; define a separate route for all-zero or too-short histories. |
| **Z1** | Keep an observed **zero price in a sale week** as zero; project brief. | The GP accepts timestamps and target values, with no price input ([intermittent_gp.py:129-151](../third_party/TweedieGP/src/tweediegp/intermittent_gp.py#L129); [main.py:103-115](../third_party/TweedieGP/src/tweediegp/main.py#L103)). | If the target is units, this affects external revenue conversion only; if the target is revenue, zero price makes that sale's revenue zero under the declared target policy. Do not turn zero price into missing or a model feature without a separate decision. |
| **P1** | Leave missing prices unfilled; project brief. | The author model has no price channel, while VN1 baseline code distinguishes price and raw price columns ([main.py:73-84](../third_party/TweedieGP/src/tweediegp/main.py#L73); [06_forecast.py:345-352](../scripts/06_forecast.py#L345)). | For a units target, any future units-to-revenue price must be available at the origin; the conversion rule is unspecified and cannot use future observations. For a direct revenue target, a sale with missing price has undefined revenue and needs a predeclared missing-price/target policy. |
| **T2** | Fit the GP only for intermittent/lumpy series with **ADI > 1.32**; project cutoff and training-only adaptation. | The paper's primary cohort uses ADI > 1, while ADI > 1.32 is a sensitivity analysis ([paper, experiments and ADI sensitivity](https://arxiv.org/html/2502.19086v4)). Upstream's ADI routine uses positive-demand indices ([dataloader.py:33-52](../third_party/TweedieGP/src/utils/dataloader.py#L33)); VN1 baseline grouping also uses 1.32, with separate new/dormant/no-price classes ([06_forecast.py:63-80](../scripts/06_forecast.py#L63)). | Compute membership afresh at each origin from pre-origin sales only. Excluded series still need forecasts and full-population scores; the route when no per-series GP is fitted is unspecified and must be preregistered. Do not equate the baseline's group assignment with this recipe's training rule. |
| **N1** | Divide each series by the median of positive **SALE weeks** in its pre-origin target history; project brief. | Upstream `median-demand` divides `train_y` by `median(train_y[train_y != 0])` and multiplies predictions back ([intermittent_gp.py:154-170](../third_party/TweedieGP/src/tweediegp/intermittent_gp.py#L154); [intermittent_gp.py:237-240](../third_party/TweedieGP/src/tweediegp/intermittent_gp.py#L237)); the paper describes the same positive-demand scaling ([paper, GP training](https://arxiv.org/html/2502.19086v4)). | This matches upstream only if target quantity and pre-origin history align and nonzero target weeks equal positive-sale weeks. In particular, a revenue target may have positive sales with zero or missing revenue. Define the zero/NaN/undefined-median route before fitting; N1 is training-scale handling, never evaluation normalization. |

The exact upstream ADI construction is `demand_idx = [0] + (positive-index + 1)`, followed by the mean of consecutive index differences ([dataloader.py:44-52](../third_party/TweedieGP/src/utils/dataloader.py#L44)).
For a pre-origin prefix, this is the mean interval from the start to the first positive week and between positive weeks, equivalently `(last positive index + 1) / number of positive weeks`; trailing zero weeks after the last sale do not enter that mean.
An all-zero prefix has undefined ADI and the routine sets `NaN`, while its default row filters can remove NaN rows and all-zero training rows ([dataloader.py:38-51](../third_party/TweedieGP/src/utils/dataloader.py#L38)).
The VN1 baseline's `age / n_nz` is a different calculation when trailing zeros exist, so the S3 implementation must explicitly choose the upstream formula while preserving the pre-origin-only boundary ([06_forecast.py:63-75](../scripts/06_forecast.py#L63)).

## Per-origin execution contract

1. Build a weekly VN1 view with an origin-specific target history and forecast horizon; retain original actual revenue for scoring ([06_forecast.py:340-353](../scripts/06_forecast.py#L340); [07_forecast_v2.py:175-187](../scripts/07_forecast_v2.py#L175)).
2. Apply **L1**: retain leading observed zero weeks in every eligible pre-origin series.
3. Apply **Z1**: preserve observed zero prices on sale weeks.
4. Apply **P1**: leave missing prices unfilled and enforce the predeclared target/conversion policy.
5. Apply **T2**: calculate the upstream ADI from pre-origin sale history and select only ADI > 1.32 intermittent/lumpy series for GP training; retain all other series in the forecast universe.
6. Apply **N1**: divide each selected series' declared target by its pre-origin positive-sale-week median, fit the author's per-series variational GP, predict in that target unit, and inverse scale ([intermittent_gp.py:145-202](../third_party/TweedieGP/src/tweediegp/intermittent_gp.py#L145); [intermittent_gp.py:204-240](../third_party/TweedieGP/src/tweediegp/intermittent_gp.py#L204)).
7. Produce a forecast for every series through a preregistered route for excluded series and failures, then score every series against original actual revenue and separately report the T2 subset.

Upstream uses a GP with constant mean, scaled RBF kernel by default, Tweedie likelihood, variational ELBO, Adam, and early stopping, rebuilt and fitted per series ([gp_models.py:15-47](../third_party/TweedieGP/src/tweediegp/gp_models.py#L15); [gp_models.py:73-81](../third_party/TweedieGP/src/tweediegp/gp_models.py#L73); [intermittent_gp.py:172-202](../third_party/TweedieGP/src/tweediegp/intermittent_gp.py#L172); [gp_likelihoods.py:81-139](../third_party/TweedieGP/src/tweediegp/gp_likelihoods.py#L81)).
For Tweedie, `predict` returns `softplus` of the posterior latent **mean** as `mean_pred`, plus simulated predictive samples; the code does not take the Monte Carlo average of those samples for that point output ([intermittent_gp.py:204-223](../third_party/TweedieGP/src/tweediegp/intermittent_gp.py#L204); [distributions.py:22-28](../third_party/TweedieGP/src/tweediegp/distributions.py#L22)).
The upstream runner saves that point output and sample-derived quantiles, retries failures up to 100 attempts, and can leave failed forecasts as NaN; a VN1 route for remaining failures is still required ([main.py:87-98](../third_party/TweedieGP/src/tweediegp/main.py#L87); [main.py:101-167](../third_party/TweedieGP/src/tweediegp/main.py#L101)).
The upstream CLI defaults to seed 42 and seeds Python and Torch; the project brief requires three declared seeds, with a matched seed for each paired control and S3 run ([main.py:43-55](../third_party/TweedieGP/src/tweediegp/main.py#L43)).

## Decisions and evaluation gates

Before any experiment, declare the target as units or direct revenue; the price-to-target rule; the policy for zero and missing prices; any origin-available future-price conversion; the route for T2-excluded series; and the route for all-zero, NaN, undefined median, short-history, fit, and prediction failures.
Also declare the three seeds, the matched control/comparison, and full forecast coverage before holdout scoring.
Use only the old split's four 2022 validation origins and the new split's 29 selection origins for design.
After the paired comparison is final, evaluate the old split's four 2023 test origins and the new split's 22 confirmation origins once; this audit accessed neither holdout labels, forecasts, nor results.
Report Before versus After on identical data, origins, scoring, environment, seed, and unchanged hyperparameters, with one changed factor per pair.
For **both** split protocols report full VN1, the T2 subset, Client 0 when labels are trusted, and the other 45 clients.
Report MAE and VN1 by target calendar quarter from weekly predictions using actual-revenue weights within each origin and quarter, then average origin-level quarter scores; show contributing-origin counts, flag fewer than three origins, and distinguish partial horizons crossing a quarter boundary.
No experiment was run and no performance result is claimed here.
