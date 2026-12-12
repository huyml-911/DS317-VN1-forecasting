# TweedieGP S3 fairness audit, 2026-12-12

## Scope and provenance

This is a source-only audit, with no experiment, data load, forecast inspection, or holdout access.
The earlier audit attempt was contaminated by a broad search across disallowed local path categories; its report, results, forecasts, notebooks, data, and log were not consulted here and provide no evidence for this audit.
The primary paper is [Damato, Azzimonti, and Corani, arXiv:2502.19086v4](https://arxiv.org/html/2502.19086v4), dated 14 July 2025.
The [author repository](https://github.com/StefanoDamato/TweedieGP) identifies StefanoDamato as owner and cites the three authors and the 2025 International Journal of Forecasting article in [README.md](https://github.com/StefanoDamato/TweedieGP/blob/2567d1322c8cc65f19df4f2d1774c610b167fb66/README.md#L17-L35).
Git metadata checked on 2026-12-12 resolved `main` and `HEAD` to immutable commit `2567d1322c8cc65f19df4f2d1774c610b167fb66`.
The [commit page](https://github.com/StefanoDamato/TweedieGP/commit/2567d1322c8cc65f19df4f2d1774c610b167fb66) identifies that commit as a README citation update.
The [GitHub releases page](https://github.com/StefanoDamato/TweedieGP/releases) showed no published release; Git metadata returned no tag refs.
The source is [Apache License 2.0](https://github.com/StefanoDamato/TweedieGP/blob/2567d1322c8cc65f19df4f2d1774c610b167fb66/LICENSE#L1-L13), while the arXiv HTML marks the paper CC BY 4.0.
The immutable SHA and direct source links below suffice as a minimal reproducible reference, so no upstream code, data, or generated artifacts were added to this repository.

## What the paper and upstream code establish

- The paper's main intermittency rule is ADI > 1, and its five datasets include M5 daily item-store sales with 30,490 series, 1,941 training days, and a 28-day horizon ([paper, Section 4](https://arxiv.org/html/2502.19086v4#S4)).
- The ADI > 1.32 analysis is a sensitivity analysis over the paper datasets, reported separately in Table 6; it is not a VN1 S3 subset or a new M5 rolling-origin protocol ([paper, ADI sensitivity and Table 6](https://arxiv.org/html/2502.19086v4#S4.SS4.SSS3)).
- The paper trains one local variational GP per series with a Tweedie likelihood, Adam learning rate 0.1, up to 100 iterations with early stopping, 50,000 predictive samples, and positive-demand median scaling for TweedieGP ([paper, Section 4.1](https://arxiv.org/html/2502.19086v4#S4.SS1)).
- The model uses a latent GP with an RBF kernel and a fully parameterized Tweedie density, rather than merely a Tweedie point loss ([paper, Sections 3 and 3.2](https://arxiv.org/html/2502.19086v4#S3)).
- The published evaluation is scaled quantile loss, a scaled score across quantiles 0.5 to 0.99, RMSSE, and coverage, with empirical quantiles, WSS, conformal ADIDA, iETS, and NegBinGP as comparators; the paper explicitly omits global LightGBM comparison ([paper, Sections 4.2-4.3](https://arxiv.org/html/2502.19086v4#S4.SS2)).
- The [upstream environment](https://github.com/StefanoDamato/TweedieGP/blob/2567d1322c8cc65f19df4f2d1774c610b167fb66/environment.yml#L1-L21) specifies Python 3.11.0, torch 2.2.0, gpytorch 1.11, statsforecast 1.7.6, and NumPy < 2, with further unpinned packages and a separate R `renv` environment described in the [README](https://github.com/StefanoDamato/TweedieGP/blob/2567d1322c8cc65f19df4f2d1774c610b167fb66/README.md#L39-L49).
- The [upstream README data procedure](https://github.com/StefanoDamato/TweedieGP/blob/2567d1322c8cc65f19df4f2d1774c610b167fb66/README.md#L49-L58) downloads and preprocesses the public datasets with R and Python scripts, then uses row-wise `data.csv` files; no local M5 artifact availability was established in this audit.
- The [upstream loader](https://github.com/StefanoDamato/TweedieGP/blob/2567d1322c8cc65f19df4f2d1774c610b167fb66/src/utils/dataloader.py#L11-L30) specifies M5 length 1,969 and horizon 28 and accepts only the five published dataset names.
- The [upstream entry point](https://github.com/StefanoDamato/TweedieGP/blob/2567d1322c8cc65f19df4f2d1774c610b167fb66/src/tweediegp/main.py#L27-L44) offers `VN1` as a CLI choice, but the loader rejects it; that choice alone is not a usable VN1 implementation or evidence of VN1 evaluation.
- The [upstream entry point](https://github.com/StefanoDamato/TweedieGP/blob/2567d1322c8cc65f19df4f2d1774c610b167fb66/src/tweediegp/main.py#L76-L106) drops rows with missing values across the full matrix, excludes all-zero training rows, uses a single terminal holdout, and passes only the first `T` observations into each fit.
- The [upstream fit](https://github.com/StefanoDamato/TweedieGP/blob/2567d1322c8cc65f19df4f2d1774c610b167fb66/src/tweediegp/intermittent_gp.py#L154-L201) calculates a series-specific median over nonzero training values, scales training targets, optimizes a variational ELBO, and doubles the iteration allowance for Tweedie series of at most 500 observations.
- The [upstream prediction code](https://github.com/StefanoDamato/TweedieGP/blob/2567d1322c8cc65f19df4f2d1774c610b167fb66/src/tweediegp/intermittent_gp.py#L204-L240) returns a point forecast from `softplus` of the latent posterior location and draws predictive Tweedie samples for quantiles, then restores the original scale.
- The point-return implementation is a plug-in transformation of the posterior location, while the paper describes the point forecast as the predictive-distribution mean; their numerical equality is not established by the inspected source ([paper, Section 4.3](https://arxiv.org/html/2502.19086v4#S4.SS3), [code lines 219-222](https://github.com/StefanoDamato/TweedieGP/blob/2567d1322c8cc65f19df4f2d1774c610b167fb66/src/tweediegp/intermittent_gp.py#L219-L222)).

## Local source findings and limits

Within the allowed local scope, `src/` was absent, no Tweedie-named tracked source path was found under `scripts/`, and none of the explicitly allowed root dependency/configuration paths was present.
These are path and metadata findings only, so no local TweedieGP fit, prediction, scoring, preprocessing, or S3 implementation is verified here and there are no local TweedieGP source lines to cite.
No unrelated script was opened to infer an implementation.
The user-provided S3 design and project rules are requirements for a future comparison, not evidence that any prior local run followed them.
M5 data, model artifacts, VN1 row schema, source-row unit, long-form row unit, labels, and Client 0 trust status remain unconfirmed because the permitted inspection excludes the relevant assets.
Before implementation, Quyền must document the source and long-form column names, types, meanings, and one real record from training-only data through a separately authorized read-only inspection; this audit cannot supply one without loading data.

## Priority checklist for Quyền

1. Obtain and record the exact VN1 S3 implementation paths, source schema, label trust decision, origin calendar, horizon, and data provenance within an authorized clean workflow.
2. Freeze the upstream SHA above, dependency versions, environment, scoring code, seed set, per-origin data cutoff, failure policy, and all one-factor hypotheses before any outcome inspection.
3. Verify that source series are nonnegative and that revenue targets, time aggregation, missingness, and zero behavior are compatible with the Tweedie likelihood; record any adaptation separately from paper reproduction.
4. Build the subset and every filter per origin using only observations available before that origin, including ADI, positive-median scale, missingness, and any minimum-history rule.
5. Check the upstream CLI/loader mismatch, train-only scaling, per-series fit, point forecast versus sample mean, inverse scaling, seeded sampling, and complete prediction coverage with exact source evidence.
6. Recalculate both sides of each paired comparison on identical origins and data, and freeze all gate decisions from selection data before scoring holdout once.

## Preregistered comparison plan; no results yet

1. Reproduce the paper separately on the authors' M5 preprocessing, one terminal 28-day holdout, ADI > 1 main cohort, native probabilistic scores, and published baselines if the official data and dependencies can be obtained; label an ADI > 1.32 rerating as the paper's sensitivity analysis.
2. Treat VN1 S3 as a new target task with its own matched control, because weekly revenue, rolling origins, VN1 scoring, and its proposed ADI > 1.32 subset are outside the paper's tested protocol.
3. Use only the four 2022 validation origins in the old split and 29 selection origins in the new split to design and pre-register thresholds, data rules, hypotheses, and any gates.
4. Freeze the hypotheses and code before the final paired runs; do not load, print, inspect, or score forecasts, labels, or errors for the four 2023 test origins or 22 confirmation origins until then.
5. For each paired Before/After comparison, hold data, origins, evaluation code, environment, seed, and every hyperparameter other than its declared single factor fixed; fit each series, filter, subset, scaler, and model separately at each origin using only pre-origin data.
6. Use separate sequential pairs for each VN1 change, such as target aggregation, cohort threshold, point extraction, or model setting; never attribute a multi-factor change to TweedieGP alone.
7. Run three predeclared seeds per cell on the eight old-split origins, comprising four 2022 validation and four 2023 test origins, and on both new-split origin sets; reserve holdout scoring for the final locked comparison.
8. If comparing with the final group blend, synchronize data and code to `results/goi_demo_VN1.zip`, use seed 0, scikit-learn 1.8.0, and the prescribed per-origin GBM protocol, then recalculate its control from the same forecasts and origins; any other seed is a separate sensitivity analysis.
9. Score the final locked pair once on both complete protocols: old split 4 validation plus 4 test origins, and new split 29 selection plus 22 confirmation origins, with no missing forecasts or labels; otherwise mark the comparison incomplete and give the cause.
10. Report Before and After in one table per experiment for Full VN1, Client 0 only when its labels are trusted, the other 45 clients, and the per-origin Tweedie subset; report MAE and VN1 and state whether the change helped, did not help, or was excluded before measurement.
11. Assign each forecast week to its target calendar quarter; within each origin-quarter calculate actual-revenue-weighted MAE and signed bias, define quarterly VN1 as quarterly MAE plus absolute quarterly signed bias, and then average origin-level quarterly scores.
12. Show the contributing-origin count for each quarter, flag fewer than three origins, distinguish partial horizons crossing quarter boundaries, and predefine how zero total weight and missing weeks are handled before scoring.
13. Never use either holdout's final result to design a subsequent experiment, and mark any analysis that already viewed holdout as contaminated rather than evidence.

No local code modification was necessary; this artifact is an audit only.

## Upstream source pin, 2026-12-12

The official TweedieGP repository is now included as a Git submodule at `third_party/TweedieGP`, pinned to commit `2567d1322c8cc65f19df4f2d1774c610b167fb66`.
This source-only addition did not modify upstream files or retrieve datasets.
After cloning this repository, initialize the pinned source with `git submodule update --init third_party/TweedieGP`.
Run the same command to update an existing checkout to the commit recorded by this repository.

## 2026-12-12 source-to-source audit of local VN1 S3/Tweedie

The audit inspected tracked path names first, then only the named local source files and the clean pinned upstream files, without loading data, forecasts, holdout artifacts, prior reports, or logs.
The pinned upstream checkout is 2567d1322c8cc65f19df4f2d1774c610b167fb66, and the inspected README.md, LICENSE, environment.yml, src/utils/dataloader.py, src/tweediegp/main.py, and src/tweediegp/intermittent_gp.py have no working-tree changes.
The tracked local source inventory under scripts/ contains 03_cluster.py, 06_forecast.py, 07_forecast_v2.py, e9_2_hurdle.py, final_old_split_run.py, and other task-named Python scripts, but no Tweedie or S3 adapter path, while project/vn1_competition does not exist locally.
A scoped case-insensitive search of README.md and scripts/03_cluster.py, scripts/06_forecast.py, scripts/07_forecast_v2.py, scripts/e9_2_hurdle.py, scripts/final_old_split_run.py, scripts/hoc_sau_mo_hinh.py, and scripts/10_hoc_sau.py found no TweedieGP or intermittentGP reference and no S3 implementation.
The incidental letters s3 in scripts/final_old_split_run.py are local variable names, not an S3 method.
The local ADI rule is age divided by the positive-sales count and uses the 1.32 boundary in scripts/06_forecast.py:63-76, with the analogous classification in scripts/03_cluster.py:77-102.
The existing local forecast path uses HistGradientBoostingRegressor with Poisson loss in scripts/06_forecast.py:175 and scripts/07_forecast_v2.py:158-170, so the ADI feature in scripts/07_forecast_v2.py:48-67 does not establish a Tweedie treatment.
The local weekly source interface is scripts/06_forecast.py:337-357, which builds aligned unique_id-by-week revenue and sales matrices, weekly dates, client metadata, history starts, and invalid-label flags from clean/vn1_long.parquet.
The existing 13-week origin and seed conventions are scripts/06_forecast.py:47-53 and scripts/07_forecast_v2.py:144-170, and the existing origin-level VN1 scorer is scripts/07_forecast_v2.py:190-203.
No local source inspected implements an ADI greater than 1.32 Tweedie subset, a per-origin intermittentGP fit, a Tweedie seed and failure policy, mapped S3 forecast output, or a paired S3 scorer across both required protocols.
The path clean/vn1_long.parquet exists, while third_party/TweedieGP/data/M5/data.csv, third_party/TweedieGP/data/VN1/data.csv, third_party/TweedieGP/trained_models, and project/vn1_competition do not exist, based on path checks only.

The upstream README.md:59 states that its experimental CSV stores one time series per row, and src/utils/dataloader.py:11-22 defines M5 as 30,490 daily rows, length 1,969, horizon 28, read from data/M5/data.csv.
The upstream CLI src/tweediegp/main.py:27-28 advertises VN1 and Tweedie, but src/utils/dataloader.py:20-22 rejects VN1 and has no VN1 metadata, so the stock CLI cannot load VN1 despite the advertised choice.
The upstream CLI uses --dataset_name in src/tweediegp/main.py:27, whereas README.md:76 shows --dataset, which is another source-level entrypoint mismatch.
The upstream CLI src/tweediegp/main.py:73-84 drops rows with missing values, removes all-zero training rows, slices one fixed terminal horizon, and constructs a regular daily, weekly, or monthly time axis.
The upstream CLI src/tweediegp/main.py:95-135 builds, fits, and predicts once per retained series, while src/tweediegp/main.py:148-168 saves unkeyed forecast arrays, so it has no VN1 origin loop, unique_id alignment, eligibility mask, or VN1 score.
The reusable upstream entrypoint is intermittentGP(likelihood='tweedie', scaling='median-demand', ...) followed by build(train_x, train_y), fit(train_x, train_y), and predict(test_x), as defined in src/tweediegp/intermittent_gp.py:83-99 and 129-145 and 204-240.
The upstream fit uses VariationalELBO and Adam learning rate 0.1 in src/tweediegp/intermittent_gp.py:172-194, and the CLI seeds Python and Torch to 42 by default in src/tweediegp/main.py:43 and 52-55.
The upstream environment.yml:5-14 pins Python 3.11.0, Torch 2.2.0, GPyTorch 1.11, StatsForecast 1.7.6, and NumPy below 2, which requires a separate compatibility decision before execution.

A concrete local adapter should be added as a new VN1 source module that calls the existing load_data and series_state functions, constructs an origin-specific eligible mask using finite ADI strictly greater than 1.32 from sales observed before that origin, and preserves unique_id and target-week ordering.
For each approved origin and eligible series, the adapter should build train_y from only observed weekly revenue before the origin, map train_x and the next 13 test_x values to the same weekly calendar index, set the agreed seed, call the upstream intermittentGP build, fit, and predict methods, and record fit failures explicitly.
The adapter should place each 13-week mean forecast into an identified unique_id-by-origin-by-target-week table, define the agreed fallback for excluded and failed series, and pass the complete paired Before and After forecast arrays to the existing VN1 scorer with identical valid-label masks.
The old protocol requires four 2022 validation and four 2023 test origins, and the new protocol requires 29 selection and 22 confirmation origins, with holdout scoring only after each paired comparison is finalized.
This source audit is not an experiment, and it reports no Before or After metric because no model or scorer was run.
The request specifies ADI greater than 1.32 and an S3/Tweedie comparison, while the exact S3 population and control definition, revenue versus units target, fallback and failure policy, authoritative synchronized bundle and origin indices for the new split, scorer implementation to reuse, seed choice, and compatible local runtime remain unspecified or unverified by this permitted source-only audit.
The existing VN1 weekly field names are visible in scripts/06_forecast.py:337-357, but actual row-level schema values and dataset contents were intentionally not opened.
The preceding README flag comparison is a spelling difference rather than a proven runtime failure, because Python argparse normally accepts the unambiguous --dataset abbreviation for --dataset_name.
