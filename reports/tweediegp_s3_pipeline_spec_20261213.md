# S3 TweedieGP pipeline specification and source audit - 2026-12-13

## Scope and provenance

S3 is the VN1 project recipe **L1 + Z1 + P1 + T2 + N1**, as defined in the project brief.
These labels describe VN1 data preparation and training selection, not stages of the authors' TweedieGP.
The upstream reference is [Damato et al., arXiv:2502.19086v4](https://arxiv.org/html/2502.19086v4) and repository commit `2567d1322c8cc65f19df4f2d1774c610b167fb66`.
The paper's M5 experiment uses daily demand with a 28-day horizon; VN1 requires a weekly adaptation and revenue evaluation, so M5 reproduction cannot establish VN1 performance ([paper, Table 1 and data description](https://arxiv.org/html/2502.19086v4); [dataloader.py:16](../third_party/TweedieGP/src/utils/dataloader.py#L16); [06_forecast.py:47](../scripts/06_forecast.py#L47)).
The prior source audit reported no local VN1-to-TweedieGP adapter; the isolated adapter now exists at [scripts/tweediegp_s3_adapter.py](../scripts/tweediegp_s3_adapter.py).

## Recipe-to-code matrix

| Step | VN1 rule / provenance | Relevant upstream evidence | Implementation consequence / unresolved issue |
| --- | --- | --- | --- |
| **L1** | Keep leading zero weeks in each series; project brief. | Upstream loads a wide numeric series and drops rows that are entirely zero before the horizon, but does not trim leading zeros within retained rows ([main.py:76-84](../third_party/TweedieGP/src/tweediegp/main.py#L76)). | Preserve every observed pre-origin zero week in the weekly GP target and time axis; define a separate route for all-zero or too-short histories. |
| **Z1** | Keep an observed **zero price in a sale week** as zero; project brief. | The GP accepts timestamps and target values, with no price input ([intermittent_gp.py:129-151](../third_party/TweedieGP/src/tweediegp/intermittent_gp.py#L129); [main.py:103-115](../third_party/TweedieGP/src/tweediegp/main.py#L103)). | If the target is units, this affects external revenue conversion only; if the target is revenue, zero price makes that sale's revenue zero under the declared target policy. Do not turn zero price into missing or a model feature without a separate decision. |
| **P1** | Leave missing prices unfilled; project brief. | The author model has no price channel, while VN1 preprocessing saves raw and filled prices separately ([main.py:73-84](../third_party/TweedieGP/src/tweediegp/main.py#L73); [01_clean.py:96-103](../scripts/01_clean.py#L96); [06_forecast.py:345-352](../scripts/06_forecast.py#L345)). | The adapter accepts raw prices, leaves missing observations as NaN, and uses the latest non-missing price strictly before origin for all 13 forecast weeks. An observed zero is a valid price; absent history leaves revenue NaN. This keeps the local repeated-price conversion convention without using backward-filled future prices. |
| **T2** | Fit the GP only for intermittent/lumpy series with **ADI > 1.32**; project cutoff and training-only adaptation. | The paper's primary cohort uses ADI > 1, while ADI > 1.32 is a sensitivity analysis ([paper, experiments and ADI sensitivity](https://arxiv.org/html/2502.19086v4)). Upstream's ADI routine uses positive-demand indices ([dataloader.py:33-52](../third_party/TweedieGP/src/utils/dataloader.py#L33)); VN1 baseline grouping also uses 1.32, with separate new/dormant/no-price classes ([06_forecast.py:63-80](../scripts/06_forecast.py#L63)). | The adapter recomputes ADI per origin using only pre-origin units. Excluded rows remain aligned with status `excluded_t2_no_forecast_policy` and NaN forecasts. Existing local code does not define a matched S3 fallback, so full-VN1 scoring is blocked. |
| **N1** | Divide each series by the median of positive **SALE weeks** in its pre-origin target history; project brief. | Upstream `median-demand` divides `train_y` by `median(train_y[train_y != 0])` and multiplies predictions back ([intermittent_gp.py:154-170](../third_party/TweedieGP/src/tweediegp/intermittent_gp.py#L154); [intermittent_gp.py:237-240](../third_party/TweedieGP/src/tweediegp/intermittent_gp.py#L237)); the paper describes the same positive-demand scaling ([paper, GP training](https://arxiv.org/html/2502.19086v4)). | The adapter trains on weekly sales units, computes the pre-origin positive-sale median, scales the target manually, calls upstream with `scaling=None`, and inverses the unit point predictions. This avoids double scaling. |

The exact upstream ADI construction is `demand_idx = [0] + (positive-index + 1)`, followed by the mean of consecutive index differences ([dataloader.py:44-52](../third_party/TweedieGP/src/utils/dataloader.py#L44)).
For a pre-origin prefix, this is the mean interval from the start to the first positive week and between positive weeks, equivalently `(last positive index + 1) / number of positive weeks`; trailing zero weeks after the last sale do not enter that mean.
An all-zero prefix has undefined ADI and the routine sets `NaN`, while its default row filters can remove NaN rows and all-zero training rows ([dataloader.py:38-51](../third_party/TweedieGP/src/utils/dataloader.py#L38)).
The VN1 baseline's `age / n_nz` is a different calculation when trailing zeros exist, so the S3 implementation must explicitly choose the upstream formula while preserving the pre-origin-only boundary ([06_forecast.py:63-75](../scripts/06_forecast.py#L63)).

## Existing VN1 target and price paths

The cleaning code takes `sales` as quantity `S`, keeps the observed price as `P_raw`, treats zero or missing active prices as missing, and forward-fills then backward-fills positive prices across each complete series to form `P` ([01_clean.py:60-70](../scripts/01_clean.py#L60); [01_clean.py:96-100](../scripts/01_clean.py#L96)).
It defines `revenue` as `S * P` in sale weeks and zero otherwise, and writes `sales`, `price_raw`, `price`, and `revenue` to the long table ([01_clean.py:102-103](../scripts/01_clean.py#L102); [01_clean.py:121-133](../scripts/01_clean.py#L121)).
The forecast loader maps those columns to `Q`, `Praw`, `P`, and `R`, with `Qh` and `Rh` masking weeks before `history_start_week`; `Praw` is also masked there ([06_forecast.py:337-353](../scripts/06_forecast.py#L337)).
Thus `Qh` is historical quantity and `Rh` is historical revenue, while `R` is the actual revenue used for scoring ([06_forecast.py:351-353](../scripts/06_forecast.py#L351); [07_forecast_v2.py:174-187](../scripts/07_forecast_v2.py#L174)).
The original forecaster has separate direct-revenue and unit GBM branches: it fits them on `Rh` and `Qh` respectively, then multiplies the unit branch by `nan_to_num(P[:, o-1])` for every horizon week; its smoothing unit forecasts use the same price ([06_forecast.py:185-205](../scripts/06_forecast.py#L185)).
V2's GBM instead builds targets from `Rh` and returns revenue-scale forecasts; its TSB component forecasts units and multiplies them by `nan_to_num(P[:, o-1])`, repeated across all 13 weeks ([07_forecast_v2.py:54-61](../scripts/07_forecast_v2.py#L54); [07_forecast_v2.py:127-128](../scripts/07_forecast_v2.py#L127); [07_forecast_v2.py:158-181](../scripts/07_forecast_v2.py#L158)).
The final old-split runner loads V2 through the group-blend module and blends its GBM output with C2, naive, and that TSB component; its V0/V1/V2 selector changes training rows and Client 0 treatment, not the TSB price rule ([final_old_split_run.py:96-122](../scripts/final_old_split_run.py#L96); [final_old_split_run.py:151-171](../scripts/final_old_split_run.py#L151); [final_old_split_run.py:238-288](../scripts/final_old_split_run.py#L238)).
Because `P` was backward-filled before origin slicing, `P[:, o-1]` can incorporate an observed positive price from week `o` or later when no earlier valid price exists; the existing conversion is therefore a coded rule, not proof of an origin-safe S3 price policy ([01_clean.py:96-100](../scripts/01_clean.py#L96); [06_forecast.py:337-352](../scripts/06_forecast.py#L337); [07_forecast_v2.py:174-181](../scripts/07_forecast_v2.py#L174)).
None of the inspected V1, V2, or final-old-split entry points has an S3 branch, so this code establishes their behavior but does not establish the S3 target, price handling, or conversion route ([06_forecast.py:185-205](../scripts/06_forecast.py#L185); [07_forecast_v2.py:319-374](../scripts/07_forecast_v2.py#L319); [final_old_split_run.py:34-45](../scripts/final_old_split_run.py#L34)).

## Per-origin execution contract

1. Supply aligned weekly raw sales-unit and raw-price arrays with an origin index; any later evaluator must retain original actual revenue for scoring ([06_forecast.py:340-353](../scripts/06_forecast.py#L340); [07_forecast_v2.py:175-187](../scripts/07_forecast_v2.py#L175)).
2. Apply **L1**: retain leading observed zero weeks in every eligible pre-origin series.
3. Apply **Z1**: preserve observed zero prices on sale weeks.
4. Apply **P1**: leave missing prices unfilled; convert predicted units using only the latest observed pre-origin price repeated for 13 horizons.
5. Apply **T2**: calculate the upstream ADI from pre-origin sale history and select only ADI > 1.32 intermittent/lumpy series for GP training; retain all other series in the forecast universe.
6. Apply **N1**: divide each selected unit series by its pre-origin positive-sale-week median, fit the author's per-series variational GP, predict in units, and inverse scale ([intermittent_gp.py:145-202](../third_party/TweedieGP/src/tweediegp/intermittent_gp.py#L145); [intermittent_gp.py:204-240](../third_party/TweedieGP/src/tweediegp/intermittent_gp.py#L204)).
7. Preserve aligned NaN forecasts and explicit statuses for excluded series and failures; full-population evaluation awaits a matched forecast policy for those rows.

Upstream uses a GP with constant mean, scaled RBF kernel by default, Tweedie likelihood, variational ELBO, Adam, and early stopping, rebuilt and fitted per series ([gp_models.py:15-47](../third_party/TweedieGP/src/tweediegp/gp_models.py#L15); [gp_models.py:73-81](../third_party/TweedieGP/src/tweediegp/gp_models.py#L73); [intermittent_gp.py:172-202](../third_party/TweedieGP/src/tweediegp/intermittent_gp.py#L172); [gp_likelihoods.py:81-139](../third_party/TweedieGP/src/tweediegp/gp_likelihoods.py#L81)).
For Tweedie, `predict` returns `softplus` of the posterior latent **mean** as `mean_pred`, plus simulated predictive samples; the code does not take the Monte Carlo average of those samples for that point output ([intermittent_gp.py:204-223](../third_party/TweedieGP/src/tweediegp/intermittent_gp.py#L204); [distributions.py:22-28](../third_party/TweedieGP/src/tweediegp/distributions.py#L22)).
The upstream runner saves that point output and sample-derived quantiles, retries failures up to 100 attempts, and can leave failed forecasts as NaN; a VN1 route for remaining failures is still required ([main.py:87-98](../third_party/TweedieGP/src/tweediegp/main.py#L87); [main.py:101-167](../third_party/TweedieGP/src/tweediegp/main.py#L101)).
The upstream CLI defaults to seed 42 and seeds Python and Torch; the project brief requires three declared seeds, with a matched seed for each paired control and S3 run ([main.py:43-55](../third_party/TweedieGP/src/tweediegp/main.py#L43)).

## Decisions and evaluation gates

### Implemented adapter contract and evidence

The adapter takes aligned two-dimensional `sales` and `price_raw` weekly arrays and an integer positional origin, and outputs aligned 13-week `units`, `revenue`, ADI, N1 scale, origin price, and per-series status arrays ([adapter:58-108](../scripts/tweediegp_s3_adapter.py#L58)).
The CLI reads only those arrays from a supplied NPZ, requires `--origin`, and writes a separate NPZ; it does not load VN1 data or score anything ([adapter:134-151](../scripts/tweediegp_s3_adapter.py#L134)).
The pinned upstream [environment.yml](../third_party/TweedieGP/environment.yml) specifies Python 3.11, torch 2.2.0, gpytorch 1.11, and NumPy below 2; these three packages were installed in a separate local Python 3.11 virtual environment for import and contract checks.
The command interface is `python scripts/tweediegp_s3_adapter.py INPUT.npz OUTPUT.npz --origin ORIGIN --seed SEED`, where the input NPZ has numeric `sales` and `price_raw` arrays shaped `[series, week]`, and the origin is the first forecast week's zero-based column index.
It retains every pre-origin observed sales week, including leading zeros, and requires finite nonnegative sales in that prefix.
Its authors-convention ADI is `(last positive-sale index + 1) / number of positive-sale weeks`; all-zero history is undefined and excluded.
Only finite ADI strictly above 1.32 reaches the pinned upstream per-series Tweedie likelihood, default RBF kernel, and variational training path.
It uses weekly time coordinates divided by 52.1, as in the upstream runner, and upstream point predictions, with one random seed supplied for each origin invocation and an index offset per series.
It scales weekly unit targets by the median of positive-sale weeks strictly before origin and inverses units after prediction.
The original raw price series is not filled; the latest observed non-missing, nonnegative price strictly before origin is repeated across all 13 horizons for unit-to-revenue conversion, including a legitimate zero.
When no such price exists, unit forecasts can remain available but revenue is NaN with `units_only_no_observed_price`.
T2-excluded rows retain their input order and have NaN unit and revenue forecasts with `excluded_t2_no_forecast_policy`.
Failed upstream fits and invalid predictions also produce explicit statuses and NaNs.
The adapter's supported scoring scope is therefore the T2 subset with available revenue forecasts only; a policy owner must define a matched excluded-series and failure route before any full-VN1 score.
Pure-function contract tests in [tests/test_tweediegp_s3_adapter.py:17](../tests/test_tweediegp_s3_adapter.py#L17) cover ADI cutoff, N1 scaling, price cutoff and zero semantics, and aligned exclusion/status output using synthetic arrays.
No forecast or experiment was run for this implementation.

Before any experiment, resolve the T2-excluded and failed-series forecast routes and the missing-price revenue route; the adapter currently reports these cases without imputing forecasts.
Also declare the three seeds, the matched control/comparison, and full forecast coverage before holdout scoring.
Use only the old split's four 2022 validation origins and the new split's 29 selection origins for design.
After the paired comparison is final, evaluate the old split's four 2023 test origins and the new split's 22 confirmation origins once; this audit accessed neither holdout labels, forecasts, nor results.
Report Before versus After on identical data, origins, scoring, environment, seed, and unchanged hyperparameters, with one changed factor per pair.
For **both** split protocols report full VN1, the T2 subset, Client 0 when labels are trusted, and the other 45 clients.
Report MAE and VN1 by target calendar quarter from weekly predictions using actual-revenue weights within each origin and quarter, then average origin-level quarter scores; show contributing-origin counts, flag fewer than three origins, and distinguish partial horizons crossing a quarter boundary.
No experiment was run and no performance result is claimed here.
