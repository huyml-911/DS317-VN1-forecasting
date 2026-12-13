# S3 / TweedieGP source audit and VN1 pipeline specification, 2026-12-13

## Scope and source pin

This is a source and paper audit only.
No model, dataset, forecast, result, notebook, or log was executed or inspected.
The only prior report consulted was `reports/tweediegp_s3_fairness_audit_20261212.md`, especially its final source-to-source audit.
The author source is pinned to `2567d1322c8cc65f19df4f2d1774c610b167fb66` at `third_party/TweedieGP`.
Author links below use that immutable commit.
Every abbreviated upstream `src/...` reference below resolves under `third_party/TweedieGP/`.
The requested mnemonic is `S3=L1+Z1+P1+T2+N1`, but no permitted source defines those five codes as an executable S3 algorithm.
The codes therefore remain labels for requirements, not verified transformations.

## Provenance matrix

| Step | Established transformation and unit | Provenance | Missing S3 decision |
| --- | --- | --- | --- |
| L1 | Local `load_data()` pivots `unique_id` by `week`; `R` is weekly revenue, `Q` weekly sales, `F` invalid-label flag, and `P`/`Praw` are price arrays. `Rh`/`Qh` zero positions before `history_start_week`. See `scripts/06_forecast.py:337-357`. | Local source. | The source-row schema, data types, one real record, whether every missing pivot cell is a true zero, and the precise meaning of L1 are unverified. |
| Z1 | Local `series_state(o,D)` computes existence, age, positive-sales count, ADI, CV2, dormancy and a price flag from weeks `<o`; no S3 selection is implemented. See `scripts/06_forecast.py:63-81`. | Local source and proposed project rule for an origin-specific ADI `>1.32` cohort. | The exact Z1 treatment of missing sales, all-zero histories, leading/trailing zeros, and equality at 1.32 must be frozen. |
| P1 | Local revenue forecasting can use `Rh` directly; its units-times-price alternatives use the last imputed `P`, replacing missing with zero, while `no_price` uses positive `Praw` on a sale week. See `scripts/06_forecast.py:74-76,185-205` and `scripts/07_forecast_v2.py:174-182`. | Local source. | No permitted source defines P1 for S3, its price imputation, or whether S3 predicts revenue directly or sales then multiplies by price. |
| T2 | The author model fits a separate variational GP to one nonnegative series, divides positive observations by their training median, and inverses the scale on prediction. See `third_party/TweedieGP/src/tweediegp/intermittent_gp.py:129-170,204-240`. | Author paper and code. | Whether T2 means this model, its point-extraction policy, retries and VN1 short-history rule are unverified. |
| N1 | Existing local VN1 scoring computes per-origin `sum(abs(error))/sum(actual) + abs(sum(error)/sum(actual))`, then averages valid origins. See `scripts/06_forecast.py:225-250` and `scripts/07_forecast_v2.py:190-205`. | Local source and project reporting rules. | N1 is not defined as a named S3 operation; the authoritative new-split scorer, handling of zero-revenue origins, and S3 fallback remain unresolved. |

The author [paper, Section 4](https://arxiv.org/html/2502.19086v4#S4) calls ADI `>1` its main intermittent cohort.
ADI `>1.32` appears in its [sensitivity analysis](https://arxiv.org/html/2502.19086v4#S4.SS4.SSS3), not as a universal TweedieGP gate.
The VN1 proposed `>1.32` gate is a project adaptation.
CV2 is a local classification axis with boundary `0.49`, not an author TweedieGP eligibility test (`scripts/06_forecast.py:67-76`).

## M5 reproduction versus VN1 adaptation

| Aspect | Author M5 protocol | Proposed VN1 protocol |
| --- | --- | --- |
| Row / series | One row of the author's `data.csv` is one complete daily series; the paper identifies M5 as item-store sales, with 30,490 extracted series. See [README](https://github.com/StefanoDamato/TweedieGP/blob/2567d1322c8cc65f19df4f2d1774c610b167fb66/README.md#L51-L59) and [paper, Table 1](https://arxiv.org/html/2502.19086v4#S4). | Local matrix row is a `unique_id` series on a weekly grid, and local README calls it seller x warehouse x product (`README.md:1-5`, `scripts/06_forecast.py:337-357`). The actual source-file row unit and one real record require a later authorized train-only inspection. |
| Horizon and split | 1,941 training days and one terminal 28-day horizon from 1,969 positions; `T=L-h` (`third_party/TweedieGP/src/utils/dataloader.py:11-16`, `src/tweediegp/main.py:76-84`). | Thirteen weekly steps at each rolling origin; old split has four 2022 validation origins `79,92,105,118` and four 2023 test origins `131,144,157,170` (`scripts/06_forecast.py:47-53`). Project rules additionally require 29 selection and 22 confirmation origins in the new split; their exact indices are not in the permitted source. |
| Cohort | Paper uses ADI `>1` as main and `>1.32` as sensitivity; stock CLI drops any row containing a NaN and all-zero training rows (`src/tweediegp/main.py:76-80`). | Compute a cohort separately at each origin from pre-origin sales, and preserve every excluded series in Full VN1 evaluation with a frozen fallback. No post-origin values may affect eligibility. |
| Model and output | One GP per retained series; unkeyed `mean.npy` and quantile arrays (`src/tweediegp/main.py:95-168`). | One GP per eligible series per origin per seed; output keyed by `unique_id`, `origin`, `h`, and target `week`, with explicit status, fallback and point policy. |
| Metric | [Paper, Section 4.3](https://arxiv.org/html/2502.19086v4#S4.SS3) reports scaled quantile loss, scaled RPS over eleven quantiles, RMSSE and coverage. | MAE and VN1 for Full VN1, trusted Client 0, other 45 clients, and ADI subset separately, including target-calendar-quarter diagnostics. These are new target-task scores, not M5 reproduction. |

The paper does not compare its local GP with a global GBM ([Section 4.2](https://arxiv.org/html/2502.19086v4#S4.SS2)).
The existing VN1 scripts use `HistGradientBoostingRegressor`, not TweedieGP (`scripts/06_forecast.py:164-181`, `scripts/07_forecast_v2.py:158-171`).
The author README invocation uses `--dataset` while the parser declares `--dataset_name` ([README](https://github.com/StefanoDamato/TweedieGP/blob/2567d1322c8cc65f19df4f2d1774c610b167fb66/README.md#L70-L83), `third_party/TweedieGP/src/tweediegp/main.py:26-45`).
Standard argparse permits an unambiguous long-option prefix by default, and no `allow_abbrev=False` appears here, so `--dataset` is accepted as an abbreviation; it is fragile if another `--dataset*` option is added.
The parser advertises `VN1`, but `load_raw()` asserts membership in only five dataset names and lacks VN1 metadata (`third_party/TweedieGP/src/tweediegp/main.py:27`, `src/utils/dataloader.py:11-30`).
The stock CLI therefore cannot load VN1.
The local pivot implies one long-form row per `unique_id` and `week` when keys are unique, but the permitted source does not prove uniqueness or provide real values (`scripts/06_forecast.py:339-347`).

## ADI, zeros, NaNs and price

The author's `compute_intermittent_indicators(data,h)` optionally drops any row with NaN, excludes all-zero *training* rows, but then computes ADI and CV2 over the remaining **entire supplied row** (`third_party/TweedieGP/src/utils/dataloader.py:33-52`).
Its index sequence is `[0, positive_index+1, ...]`, so ADI is the mean of distances from reference index zero to the first positive and between positives; equivalently, for at least one positive, it is `(last_positive_index+1)/number_of_positives`.
Leading zeros count, trailing zeros after the last positive do not, and a positive in the supplied future horizon can affect the indicator.
For an all-zero row that survives because `zero_rm=False`, the implementation first writes NaN and then overwrites it with means of empty arrays, still NaN with runtime warnings; default `zero_rm=True` removes a row all-zero in `[:-h]` even if the holdout is positive.
The stock `main.py` does not call this indicator, so the paper's exact M5 cohort construction is not fully proven by this CLI alone.
In particular, the paper's gloss that ADI `>1` means every series containing a zero is not universally implied by this implementation: a series with only trailing zeros after its last positive can have ADI equal to one ([paper, Section 4](https://arxiv.org/html/2502.19086v4#S4), `third_party/TweedieGP/src/utils/dataloader.py:44-52`).
The local `series_state()` instead uses `age/n_positive` for pre-origin `Qh`, with `age=o-start`; this includes trailing zero weeks, excludes pre-history weeks from the numerator, and divides by zero for all-zero histories, producing infinity or NaN (`scripts/06_forecast.py:63-76`).
Its `np.where(adi < 1.32, ..., ...)` puts equality, infinity, and NaN on the high-ADI branch before later group overrides; this is not a strict finite `ADI > 1.32` predicate.
Neither upstream nor local source establishes S3's missing-price behavior.
For a direct-revenue GP, price is not an author-model input; price only affects local grouping and units-times-price candidates (`scripts/06_forecast.py:74-76,185-205`).
Define missing sales and price explicitly before implementing a gate; never turn unknown demand into a zero silently for eligibility.

## TweedieGP model and point forecast

The paper specifies a constant learnable GP mean, scaled RBF covariance, softplus latent link, and a Tweedie likelihood with learnable dispersion `phi>0` and power `1<rho<2` ([Sections 3 and 3.2](https://arxiv.org/html/2502.19086v4#S3), `third_party/TweedieGP/src/tweediegp/gp_models.py:40-70`, `src/tweediegp/gp_likelihoods.py:81-139`).
The code uses Cholesky variational distribution, learnable inducing locations and a variational ELBO (`src/tweediegp/gp_models.py:40-47`, `src/tweediegp/intermittent_gp.py:172-201`).
The [paper Appendix A](https://arxiv.org/html/2502.19086v4#A1) describes all training points as inducing points for `T<=200`, otherwise 200 with recent-time-weighted initial sampling; the CLI default `num_inducing_points=None` instead passes all points, including 1,941 M5 training points (`src/tweediegp/main.py:38,95-98`, `src/tweediegp/gp_models.py:17-43`).
That is a material paper/code discrepancy; a faithful paper setting requires an explicit `min(T,200)` choice, while a stock-code reproduction uses the CLI default.
The CLI time coordinates are `arange(L)/365` for daily M5 and `arange(L)/52.1` for weekly series (`src/tweediegp/main.py:81-84`); a VN1 wrapper should retain one weekly calendar index across origins, exclude pre-launch positions, and fit all valid pre-origin history weeks including true zero-demand weeks.
The class divides training targets by `median(train_y[train_y!=0])` when `scaling='median-demand'`, then multiplies both returned point values and samples by the stored scale (`src/tweediegp/intermittent_gp.py:154-170,237-240`).
This assumes finite nonnegative inputs with at least one positive; all-zero and NaN series require pre-fit handling because the scaling branch is not a robust general missing-data policy.
Defaults are `max_iter=100`, `min_iter=25`, tolerance 1, delta `1e-4`, and 50,000 predictive samples (`src/tweediegp/intermittent_gp.py:83-95`); Tweedie series of length `<=500` double both maximum and minimum iteration allowances (`src/tweediegp/intermittent_gp.py:172-201`).
The optimizer is hard-coded Adam with learning rate `0.1`, although the CLI parses and records `--learning_rate` without passing it to the class (`src/tweediegp/main.py:37,95-98,149-164`, `src/tweediegp/intermittent_gp.py:175-176`).
The CLI seeds Python and Torch to 42 and requests deterministic algorithms (`src/tweediegp/main.py:43,52-55`); a VN1 wrapper must declare and reset each of three seeds at an origin-series boundary and record runtime/device, while recognizing that deterministic settings alone do not prove bitwise equality across platforms.
The CLI retries failures up to 100 attempts and leaves failed forecast cells as NaN (`src/tweediegp/main.py:88-146`); paper Section 4.1 says numerical failures are restarted.
Its retry/early-stopping implementation and S3 fallback must be frozen before a paired run; the code's `best_models` stores object references rather than copied states, so it does not itself prove restoration of earlier parameter values (`src/tweediegp/intermittent_gp.py:40-53,193-201`).

The paper says the RMSSE point forecast is the **mean of the forecast distribution** ([Section 4.3](https://arxiv.org/html/2502.19086v4#S4.SS3)).
For Tweedie, the source returns `softplus(posterior_gp_test.loc)` as `mean_pred`, while it separately draws latent samples, passes them through Tweedie, and returns observation samples (`src/tweediegp/intermittent_gp.py:216-240`).
Because the Tweedie conditional mean is `mu` (`src/tweediegp/distributions.py:22-28`), the predictive mean marginalizes the uncertain latent value, `E_f[softplus(f)]`, whereas `mean_pred` is `softplus(E_f[f])`.
They generally differ; `mean_pred` is a latent-location plug-in, not the Tweedie predictive mean.
Faithful *source* point extraction uses the returned `mean_pred`; a paper-aligned point can use the average of the 50,000 inverse-scaled predictive draws or a separately declared integration of `E_f[softplus(f)]`.
Any switch between these is a separate one-factor comparison, and MAE/VN1 is a VN1 adaptation in either case.

## Proposed data flow and function-level entrypoint

1. `load_vn1_weekly()` should reuse `scripts/06_forecast.py:337-357` only after the source-row schema, weekly zero semantics and label trust are documented in an authorized train-only inspection.
2. `origin_view(D,o)` should produce read-only `R[:, :o]`, `Q[:, :o]`, valid history starts, the fixed 13 target weeks and metadata; no model-selection or gate code should receive target labels.
3. `s3_eligibility(view, policy)` should compute a finite, positive-count ADI on pre-origin weekly sales, apply a preregistered strict `>1.32` rule, and return the full-series mask with rejection reasons; the upstream interval formula and local `age/count` formula are alternatives to resolve before coding.
4. `fit_tweedie_series(view, unique_id, origin, seed, model_policy)` should construct one GP per eligible series, train on pre-origin weekly revenue or separately specified sales units, scale by the positive training median, use matched weekly `train_x/test_x`, and return a 13-value point vector, optional quantiles, and an explicit fit status.
5. `assemble_s3_forecasts()` should retain every original series and all 13 target weeks, fill excluded/failed series by one frozen common control fallback, and write identified rows with `unique_id`, `origin`, `h`, `week`, `forecast`, `eligible`, `status`, `seed`, `point_policy`, and target unit; actuals belong only in a final scoring artifact.
6. `score_locked_pair()` should use identical label masks and scoring code for Before/After, score Full VN1 and the ADI subset separately, and audit coverage before calculating metrics.

For each origin, perform L1 weekly alignment, Z1 train-only cohort/series state, any declared P1 price/target conversion, T2 model fit/forecast/inverse scaling, then N1 complete evaluation.
This order is a proposed interface, not an established expansion of the five S3 labels.
Exclude rows from *fitting* when justified, never from Full VN1 *evaluation*; subset scores are additional diagnostics.
The old split's four validation and four test origins are in local code (`scripts/06_forecast.py:47-53`); the new split's 29 selection and 22 confirmation origins are a project rule whose exact origin map is not present in the permitted sources.
Predeclare each comparison's sole factor and keep data, origins, seed, runtime, scoring, model settings and fallback matched.
Use selection data only for hypotheses, thresholds, weights and gates; do not load or inspect either holdout's labels, forecasts or errors until the paired code and decisions are locked, then score each holdout once.
Run three declared seeds for the proposed S3 comparison; if the control is the final group blend, the project rule separately requires synchronized `results/goi_demo_VN1.zip`, seed 0, scikit-learn 1.8.0 and per-origin GBM training, with a freshly recalculated matched control.
The bundle and its report were outside this audit's permitted scope, so their contents and implementation are unverified here.

For every completed paired experiment, report Before/After in one table per factor with MAE and VN1 for Full VN1, Client 0 only if its labels are trusted, other 45 clients, and the origin-specific ADI subset on both split protocols.
Also report MAE and VN1 by target calendar quarter: assign each target week to its quarter, aggregate weekly errors within each origin-quarter using actual-revenue weights, compute quarterly VN1 as quarterly MAE plus absolute quarterly signed bias, and average origin-level quarter values.
Record contributing-origin counts, flag fewer than three, distinguish partial horizons crossing a quarter boundary, and predefine behavior for zero total actual weight and invalid weeks.
The existing `base.score()` sums valid-cell absolute errors and actual revenue, while `v2.vn1()` averages origin scores (`scripts/06_forecast.py:225-250`, `scripts/07_forecast_v2.py:190-205`); exact quarter weighting must be specified separately rather than attributed to those functions.

## Acceptance checks and unresolved blockers

- A source-only check must verify a one-to-one `unique_id`-origin-target-week output mapping, finite nonnegative 13-week forecasts or explicit failures, and the same label mask for Before/After.
- A train-only check must verify that ADI, CV2, scale, price policy, group state, seeds and model inputs are computed without future observations.
- A locked final scoring check must verify all eight old-split origins and all 51 new-split origins, Full VN1 and subset coverage, client breakdown, quarterly metrics, and no missing forecasts or labels; otherwise the experiment is incomplete.
- The exact definitions of L1/Z1/P1/T2/N1, S3 control and target unit, ADI convention, no-price handling, all-zero/NaN/short-history policy, retry/fallback policy, point extraction, and zero-denominator scoring remain unresolved.
- The source-file row schema, data types, one real source record, one real long-form record, new-split origin indices, trusted Client 0 decision, synchronized control bundle, authoritative scorer and compatible isolated Python runtime cannot be verified under this source-only permission.

No experiment result, score, or model outcome is claimed by this specification.
