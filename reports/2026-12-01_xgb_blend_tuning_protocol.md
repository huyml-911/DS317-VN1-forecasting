# E13 Protocol: XGBoost Engine, Bayesian Hyperparameter Tuning and Blend Tuning Ladder (2026-12-01)

Status: design only, pre-registered before any code for E13 exists and before any E13 run.
Nothing in this document was computed for E13; every number below is quoted from earlier train-side reports.
Plan entry: `todos/2026-11-30_final_research_plan.md` (section E13, which supersedes E10).
Inputs read: the E10 and stage F sections of the plan, `reports/2026-12-01_blend_weight_provenance.md`, `reports/2026-11-30_e9_3_leaf_regularization.md`, `reports/2026-11-30_e9_1_fresh_partial_horizon_rows.md`, `reports/2026-11-30_e9_1_seed_robustness.md`, section 3 of `reports/baseline_tron_nhom_hai_cach_chia.md`, `reports/2026-11-30_dl_v2_gpu_rerun.md` (compute facts), `reports/2026-11-30_e12_client0_tl_results.md` (design summary only), `scripts/07_forecast_v2.py`, `scripts/e9_1_fresh_rows.py` and the E9.1 kernel log.
No holdout number is quoted anywhere in this document, and no holdout label, forecast or error was loaded to write it.

## 0. Summary of the ladder

| ID | Single changed factor | Control (Before) | Decision rule (short) | Compute (estimate) |
| --- | --- | --- | --- | --- |
| P0 | none (feasibility and timing probe) | not a pair | label-free checks only; no VN1 computed | 0.3 h GPU, 0.2 h CPU |
| A | engine: sklearn HGB + E9.1 to XGBoost GPU + E9.1, settings matched | sklearn HGB + E9.1, seeds 0 to 2 (seed 0 reproduces 57.23 and 62.91) | 3-seed mean full VN1 within 0.30 pp (selection) and 0.50 pp (old validation); worse beyond: XGBoost branch closed | 0.5 h GPU, 1.6 h CPU |
| B1 | hyperparameter set of XGBoost + E9.1 (Optuna TPE, 30 trials per fold) | XGBoost matched + E9.1 (A After) | gain-real rule R1 to R4 in both time-split folds | 3 to 6 h GPU |
| B2 | hyperparameter set of sklearn HGB + E9.1 (same space, budget, sampler, folds) | sklearn HGB + E9.1 control (A Before) | same rule as B1 | 10 to 31 h CPU |
| E | choice of engine and configuration (not a pair) | candidates that passed | lowest 3-seed mean full VN1 on origins 66 to 104; tie within 0.30 pp goes to sklearn | negligible |
| C1 | blend weights re-fitted with shrinkage toward the published weights | C0: published weights on the stage E forecasts | time-split gain of at least 0.10 pp in both folds | under 1 h CPU |
| C2a | blend structure: one global weight set (3 free numbers) | C1 winner | same rule plus 0.03 pp per extra free number | under 1 h CPU |
| C2b | blend structure: GBM plus one fixed partner per group (6 free numbers) | C2a winner | same rule | under 1 h CPU |
| C2c | blend structure: group by horizon bucket weights (54 free numbers) | C2b winner | same rule | under 1 h CPU |
| X12 | E12 Client 0 trusted-label rows (exploratory, unchanged design) | frozen final pipeline | E12 label-free stop criteria re-checked on the chosen engine | 0 to 0.7 h GPU or 1.6 h CPU |
| F | one holdout scoring of the frozen pipeline and every sequential pair | recomputed sklearn + E9.1 control; reference rows without E9.1 | section 9 | 1.3 h GPU, 3.5 h CPU or more |

Base pipeline (project owner decision, 2026-12-01): E9.1 is on from the very start in every pair of this ladder.
The base is sklearn HGB + E9.1, whose recomputed control must reproduce full VN1 57.23 (old validation) and 62.91 (selection) at seed 0.
There is no E9.1-off against E9.1-on matrix; E9.1 off appears only as reference rows in the final table (section 9).

## 1. Starting facts (train side only)

- Published GBM: `HistGradientBoostingRegressor(loss="poisson", max_iter=250, learning_rate=0.07, max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=1.0, categorical_features=[group, client], random_state=SEED)` (`scripts/07_forecast_v2.py:163-165`).
- Target: revenue divided by the series scale, clipped at 30; sample weight scale to the power 0.5, divided by its mean; prediction multiplied by the scale and clipped at 0 (`07_forecast_v2.py:162-170`).
- 54 feature columns, per-origin retraining on the 3-week grid of training origins from week 30, 1.2 million row cap (binding from origin 85), row subsample `default_rng(seed + o)`.
- The default `early_stopping="auto"` is active (more than 10,000 rows), so the 250 iterations are a cap: a random 10 percent of the training rows, drawn with the seed, stops boosting after 10 rounds without improvement (`reports/2026-11-30_e9_1_seed_robustness.md`, section 2).
  scikit-learn keeps every tree built up to the stopping round; it does not roll back to the best round.
- Blend: final group blend with `mo_hinh/trong_so_tron.json` (5 demand classes plus one shared vector for the small groups; components GBM, Chronos-2 median, naive, TSB 0.2).
  The weights are the in-sample argmin on the four old-validation origins with a 0.05 grid and 18 free numbers; the refit headroom on selection is not demonstrated (time-split changes -0.02, +0.06, +0.17, -0.03 pp, no consistent sign).
- E9.1 (fresh partial-horizon rows) is the only validated change: seed-stable, mean full VN1 gain -0.83 pp on selection and -0.82 pp on old validation over seeds 0, 1, 2.
- Seed noise: the E9.1 gain has a standard deviation of 0.28 pp (selection) and 0.41 pp (old validation) over three seeds; the control alone moved 64.05, 63.57, 63.61 (selection) and 58.12, 58.14, 57.69 (old validation) between seeds.
- E9.3 (min_samples_leaf 100 to 400): no stable regularization sensitivity; target scope +0.25 pp on selection, clients moved in opposite directions, and the in-sample error rose without an out-of-sample gain.
- CPU timing (E9.1 kernel log, Kaggle CPU): one sklearn fit per origin takes 36 to 72 s (about 61 s on average for the control and 65 s with E9.1 rows), so 29 origins take about 30 minutes per configuration and seed.
- GPU facts (E11): Kaggle Tesla T4 available and working; XGBoost speed on this data is not measured yet, which is why P0 exists.

## 2. Split protocol and the time-split folds (fixed now)

- Selection: 29 origins 66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117, 118; target weeks at most 130.
- Old validation: 79, 92, 105, 118 (a subset of selection).
- Early block: origins 66, 68, 70, 72, 74, 76, 78, 79 (8 origins, target weeks 66 to 91).
- Late block: origins 105, 107, 109, 111, 113, 115, 117, 118 (8 origins, target weeks 105 to 130).
- Gap: target weeks 92 to 104 (13 weeks) separate the two blocks; the 13 middle origins 81 to 104 are used by neither tuning nor checking.
- Fold F (forward): tune on the early block, check on the late block.
- Fold R (reverse): tune on the late block, check on the early block.
- Fold F is the forecasting-valid test of the tuning procedure (past hyperparameters applied to the future).
  Fold R is a robustness check in the other direction; it is not forecasting-valid in time, but it uses only selection data.
- The configuration carried forward is the fold R winner, fixed now, because it is tuned on the regime closest to the holdout; fold F replicates the procedure forward in time.
  Both folds must pass, so the carried configuration is never accepted on a single direction.
- Honesty note: 65 weeks of selection targets give about 5 independent 13-week windows; each tuning block holds about 2.
  With 2 windows per block, the best of 30 trials will be optimistic, so a large part of any tuning-fold gain is expected to vanish on the check block.
- Old validation overlaps the tuning blocks (79 in the early block, 105 and 118 in the late block, 92 in the gap), so any old-validation number after B or C is partly in-sample and is reported but not trusted as independent evidence.

## 3. Common rules for every pair

- One changed factor per pair, stated above; every other setting identical, including data bundle (weeks at most 130), features, row rule, target clip, sample weights, Chronos-2, naive, TSB, blend weights (until stage C), scorer and seeds.
- Seeds 0, 1, 2 for Before and After in every pair after P0; within a seed, Before and After share the row subsample and the early-stopping split rule.
- Every pair runs with E9.1 rows on, Before and After alike.
- Before is recomputed in a kernel of the same Kaggle image with scikit-learn 1.8.0 and the same bundle; the seed 0 sklearn + E9.1 control must reproduce 57.23 (old validation) and 62.91 (selection) within 0.006, or the kernel stops.
  The published path without E9.1 (58.12 and 64.05) is recomputed only for the reference rows of stage F.
- The published 52.14 percent score is only a reproduction check at stage F, from the saved published forecasts.
- Reporting per pair and split: Before and After tables (metrics as rows) for full VN1, MAE and bias; Client 0 (labels not trusted on the train side, never gated); other 45 clients; top 10 clients; horizon buckets h1-3, h4-6, h7-9, h10-13; quarterly MAE and VN1 by target calendar quarter (weekly errors aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE + |quarterly bias|, averaged over origins), with origin counts, a flag below 3 origins and partial-horizon counts; origins improved; per-seed values, mean and standard deviation.
- Train-side gates G2 (full selection not worse by more than 0.005 pp), G3 (other 45 clients not worse by more than 0.10 pp on either split) and G4 (leave-one-year-of-origins, improvement in both subsets) from the plan apply to B1, B2, C1 and C2, computed on the 3-seed mean.
- Noise floor s: the larger of 0.30 pp and the standard deviation over seeds 0, 1, 2 of the paired gain on the scope and origins being judged.
  The 0.30 pp floor is the rounded E9.1-S selection value (0.28 pp).
- No threshold, test, fold, search space or trial count changes after any E13 result is seen; a failed pair is closed as "did not help" with its reason.
- Leakage tests in every training kernel: the E9.1 row-rule test at origins 66, 100, 118 (labels at weeks at or after the origin randomised, eligible rows unchanged, sensitivity asserted); an assertion that no origin above 118 and no week above 130 exists in the bundle; and an equality check that the XGBoost training matrix equals the sklearn training matrix (same rows, same order, same values) at origins 66 and 118.

## 4. P0: feasibility and timing probe (first step)

- Runs: XGBoost matched configuration (section 5) with E9.1 rows, seed 0, origins 66, 92 and 118 (smallest, middle and capped training sets), on one T4; and the sklearn control on the same origins in a CPU kernel to record `n_iter_`.
- Measured: seconds per fit (data loading, matrix build, boosting, prediction separately), number of boosting rounds used, peak GPU memory, and the same for sklearn.
- Label-free unit tests:
  1. Split reproduction: the 10 percent early-stopping rows regenerated for XGBoost with scikit-learn's own `train_test_split` and the seed that HGB derives from `random_state` give a validation loss at the constant baseline equal to the first entry of HGB `validation_score_` within 1e-9.
  2. Determinism: refitting XGBoost at origin 66 with the same seed gives a maximum absolute forecast difference of 0.
  3. Finite and non-negative forecasts at all three origins.
- No VN1, MAE or bias is computed in P0, so the matching rule cannot be adjusted after seeing scores.
- Decisions it informs: the session layout of A, B1 and B2 (how many trials fit in one 12-hour session) and whether the XGBoost matrices can be built once per origin and reused across trials.
  It does not change N, the search space or any threshold.
- Stop rule: if a unit test fails, fix the implementation and rerun P0 (these are label-free); if determinism cannot be reached on GPU, the XGBoost branch is closed and only B2 runs.

## 5. Pair A: engine (XGBoost matched against sklearn)

### 5.1 Matching table (fixed now)

| Setting | sklearn HGB (control) | XGBoost matched | Note |
| --- | --- | --- | --- |
| Objective | `loss="poisson"` | `objective="count:poisson"` | same mean target |
| Initial prediction | log of weighted mean of clipped y | `base_score` = weighted mean of clipped y (set explicitly) | avoids the automatic intercept |
| Newton step | exact Poisson hessian | `max_delta_step=0` (exact hessian) | XGBoost default 0.7 inflates the hessian; 0.7 is used only if the fit gives a non-finite value (label-free trigger) |
| Rounds | `max_iter=250` | `num_boost_round=250` | cap |
| Early stopping | random 10 percent split, 10 rounds, tol 1e-7, scoring = loss, keep all built trees | identical rows (section 4 test), custom callback that reproduces scikit-learn's stopping rule, prediction with all built rounds | XGBoost's built-in rule compares against the best round and predicts with the best iteration, so it is not used |
| Learning rate | 0.07 | `eta=0.07` | |
| Tree growth | best-first, `max_leaf_nodes=63`, no depth limit | `grow_policy="lossguide"`, `max_leaves=63`, `max_depth=0` | |
| Minimum leaf size | `min_samples_leaf=100` (row count) | `min_child_weight = 100 * mu0`, mu0 = weighted mean of clipped y of that origin's training rows | XGBoost constrains hessian mass, not rows; at the start every row has hessian w_i * mu0 with mean weight 1, so this matches on average and is looser in low-demand leaves |
| L2 on leaf values | `l2_regularization=1.0` | `reg_lambda=1.0` | same leaf formula -G / (H + lambda) |
| L1 | none | `reg_alpha=0` | no HGB equivalent |
| Minimum split gain | 0 | `gamma=0` | |
| Row and column sampling | none | `subsample=1`, `colsample_bynode=1` | |
| Histogram bins | `max_bins=255` (plus a missing bin), bin edges from a seeded subsample of 200,000 rows | `max_bin=256`, quantile sketch on all rows | unavoidable engine difference |
| Missing values | learned direction | learned direction | |
| Categorical | `group`, `client` native, partition split | `enable_categorical=True`, `max_cat_to_onehot=1` | partition split for both |
| Unseen category at prediction | routed as missing | mapped explicitly to NaN before prediction | XGBoost would route an unseen category to the "not in set" side; matters for E12 |
| Device | CPU | `device="cuda"`, `tree_method="hist"` | |
| Seed | `random_state=seed` | `seed=seed`; row subsample and split drawn as in sklearn | |

### 5.2 Identical training rows across engines (E9.1 rule and 1.2M-row cap)

- Both engines get their training rows from one function: `make_training_set_fresh(v2)` of `scripts/e9_1_fresh_rows.py`, imported, not copied.
  It returns (X, y, w) for origin o and seed; the engine-specific code starts only after it returns.
- E9.1 row rule (unchanged): grid training origins t = 30, 33, ... with t at most o - 1; for t at most o - 13 all 13 horizons, for t above o - 13 only rows with h at most o - t (target week t + h - 1 at most o - 1).
- 1.2M-row cap (unchanged): frac = min(1, 1,200,000 / number of eligible rows); `rng = default_rng(seed + o)`; one uniform draw per row of each grid origin in increasing t, including the ineligible rows, and a row is kept when the draw is below frac and it is eligible.
  The draw order is what makes the kept rows a deterministic function of (seed, o), so the XGBoost and sklearn runs of the same seed train on the same rows in the same order.
- After the shared function: target `clip(y, 0, 30)`, weight `w ** 0.5 / mean(w ** 0.5)`, the same 54 columns, `group` and `client` declared categorical.
  For XGBoost the arrays are passed to `xgboost.QuantileDMatrix` (training) without reordering or casting beyond float32, which is also the dtype of the cached features.
- Early-stopping rows: the 10 percent split is taken from these same rows with scikit-learn's `train_test_split` and the seed HGB derives from `random_state`, so both engines stop on the same rows (P0 test 1).
- Checks in every kernel: at origins 66 and 118 (118 is capped), SHA-256 of X, y and the weight vector seen by XGBoost equals that seen by sklearn; the row count equals the E9.1 count logged in the E9.1 kernel for that origin.

### 5.3 Runs and decision

- Before: sklearn HGB + E9.1 (matched control, seed 0 must reproduce 57.23 and 62.91), seeds 0, 1, 2, all 29 selection origins.
- After: XGBoost matched + E9.1, seeds 0, 1, 2, the same origins.
- Tolerance on full VN1, 3-seed mean, After minus Before: within plus or minus 0.30 pp on selection and plus or minus 0.50 pp on old validation (4 origins, seed standard deviation 0.41 pp).
- Within tolerance on both splits: engines are called equivalent; XGBoost matched becomes the Before of B1.
- Better than the lower bound on both splits (After at least 0.30 pp lower on selection and 0.50 pp lower on old validation) and G2 to G4 pass: an engine effect is accepted as a factor of its own and reported as such.
- Worse than the upper bound on either split, or better on one split and worse on the other: the XGBoost branch is closed; B1 is not run; no re-matching is attempted (only the label-free `max_delta_step` fallback of 5.1 exists); B2 still runs and the final engine is sklearn.
- Accepting XGBoost re-baselines later scores: the 57.23, 62.91 (and the reference 58.12, 64.05, 52.14) checks apply only to sklearn rows, which is why the sklearn + E9.1 control is always recomputed next to any XGBoost run.

## 6. Pairs B1 and B2: Bayesian hyperparameter tuning

### 6.1 Why two pairs

- Tuned XGBoost against untuned sklearn would mix the engine effect and the tuning effect.
- A isolates the engine at matched settings, B1 isolates tuning inside XGBoost, B2 isolates tuning inside sklearn with the same search space, budget, sampler, objective and folds.
- If B1 and B2 give similar gains, the gain is tuning, not engine; if only B1 gains, the engine contributes through hyperparameters sklearn cannot use (there are none in the common space, see 6.3), which would then point to a numerical engine difference.

### 6.2 Optimizer (fixed now)

- Library: Optuna, version recorded and asserted in the kernel; `TPESampler(seed=20261201, n_startup_trials=10, multivariate=True)`; no pruner, so every trial sees all 8 tuning origins and both engines are treated identically.
- Trials: N = 30 per fold per engine (10 random start trials plus 20 TPE trials), 120 trials in total.
  Reason for 30: the space has 5 free dimensions, so 10 random starts give 2 per dimension; with about 2 independent windows per tuning block, the expected gain of more trials is small next to the optimism they add (the best of N noisy scores drifts lower roughly with log N); 30 was also the cap of E10; and the budget fits the GPU quota with margin (section 11).
- Trial 0 of every study is the control point inside the space (learning rate 0.07, 63 leaves, minimum leaf size 100, L2 1, feature fraction 1.0), enqueued, and it counts toward N.
- Objective: full VN1 of the published-weight group blend (structure C0) with the candidate GBM component trained on the E9.1 rows of section 5.2, mean over the 8 tuning origins of the fold, seed 0.
  The blend is the shipped output, so it is the objective; GBM-alone VN1 is logged for each trial but never used.
- Storage: an Optuna journal file in the kernel output, so that a study split across sessions resumes from its saved trials; a resumed study creates its sampler with the same seed, and the split points are logged.
- Equal budget means equal trials, not equal wall clock, because the engines differ in speed.

### 6.3 Search space and mapping (fixed now)

| Parameter | Control value | Range and prior | XGBoost | sklearn HGB |
| --- | --- | --- | --- | --- |
| Learning rate | 0.07 | 0.02 to 0.20, log-uniform | `eta` | `learning_rate` |
| Number of leaves | 63 | 15 to 255, integer log-uniform | `max_leaves`, `grow_policy="lossguide"`, `max_depth=0` | `max_leaf_nodes`, `max_depth=None` |
| Minimum leaf size m | 100 | 20 to 2000, integer log-uniform | `min_child_weight = m * mu0` | `min_samples_leaf = m` |
| L2 on leaf values | 1.0 | 0.1 to 100, log-uniform | `reg_lambda` | `l2_regularization` |
| Feature fraction per split | 1.0 | 0.5 to 1.0, uniform | `colsample_bynode` | `max_features` |
| Round cap and stopping | 250 rounds, patience 10 | fixed: 1000 rounds, patience 20, same split and rule | `num_boost_round`, callback | `max_iter`, `n_iter_no_change=20` |
| Bins | 255 | fixed | `max_bin=256` | `max_bins=255` |
| L1 on leaf values | 0 | fixed 0 | `reg_alpha` | no equivalent |
| Row subsample | 1 | fixed 1 | `subsample` | no equivalent |
| Minimum split gain | 0 | fixed 0 | `gamma` | not exposed |
| Newton step limit | exact | fixed 0 | `max_delta_step` | no equivalent |

- Engine-only parameters (L1, row subsample, minimum split gain) are fixed so that B1 and B2 search the same space; they mainly reduce variance, and E9.3 showed that the generalization gap is not mainly variance.
- Fixed outside the space: loss, target clip at 30, sample-weight exponent 0.5, features, row rule (E9.1 on, cap and draw order of section 5.2), seeds.
- Early stopping inside each origin uses only training rows, whose labels are all observed before the origin (E9.1 rows have target week at most o - 1), so no future label is used.
  A time-ordered stopping set (the most recent 13 target weeks of training rows) was considered; it is not part of the ladder because it would be a second changed factor, and the random split already uses only past labels.

### 6.4 Procedure per engine

1. Fold F study: 30 trials on the early block; its best trial is the fold F configuration.
2. Fold R study: 30 trials on the late block; its best trial is the fold R configuration, the only one carried forward.
3. Re-scoring with seeds 0, 1, 2: the fold F configuration on the early and late blocks; the fold R configuration on all 29 selection origins.
   The control (matched configuration) with seeds 0, 1, 2 on all 29 origins comes from pair A.
4. No re-tuning, no second study, no change of space after step 1 starts.

### 6.5 Gain-real rule (fixed now)

Gains are After minus Before in pp on full VN1, 3-seed means, negative is better.
T is the gain on the tuning block of a fold, C the gain on its check block.

- R1 (retention): in both folds, T is negative and C is at most 0.5 * T (the check keeps at least half of the tuning gain).
- R2 (size): in both folds, C is at most -2 * s, with s the noise floor of section 3 on that check block (so at least 0.60 pp).
- R3 (no harm): G2, G3 and G4 on the 29 selection origins for the fold R configuration.
- R4 (consistency): the fold R configuration improves at least 2 of 3 seeds on the 29 selection origins.
- All four must hold; otherwise the pair is "did not help" and the matched configuration stays.
- Reported in every case: the tuning-to-check shrinkage ratio C / T per fold, the best random-start trial against the best TPE trial, the full trial table, and old validation (flagged partly in-sample).

### 6.6 Stage E: choice of engine and configuration (selection only)

- Every candidate has E9.1 on.
- Candidates: sklearn matched (always), sklearn tuned (if B2 passed), XGBoost matched (if A within tolerance or better), XGBoost tuned (if B1 passed).
- Score: 3-seed mean full VN1 on origins 66 to 104 (21 origins not used to tune the carried configuration).
- Rule: take the lowest score; if the best XGBoost candidate is within 0.30 pp of the best sklearn candidate, sklearn is chosen (keeps the published environment and the reproduction checks, and CPU-only reproducibility).
- The chosen engine and configuration are frozen before stage C starts.

## 7. Stage C: tuning the blend

### 7.1 Why and what

- The published weights were fitted with the old sklearn GBM forecasts on the four old-validation origins; a new GBM component changes their optimality.
- All blend pairs use the stage E engine and configuration with E9.1 on.
- C0 (control) applies the published weights unchanged to the stage E forecasts, so every earlier pair (A, B) is scored with a fixed blend and is not confounded with weight changes; this slightly handicaps a changed GBM, which makes A and B conservative.
- C1 re-fits the weights for the stage E forecasts, so any gain from adapting the blend to the new GBM is attributed to C1, not to the engine or the tuning.
- Diagnostic (not gated): the same C1 procedure on the sklearn + E9.1 control forecasts, which separates "re-fit gain for the new GBM" from "generic re-fit gain"; the provenance audit already found the generic re-fit gain not demonstrated.
- Headroom honestly expected: below 0.2 pp, and not demonstrated so far (time-split changes -0.02, +0.06, +0.17, -0.03 pp; in-sample upper bound 0.58 pp on selection).

### 7.2 C1: re-fitted group weights with shrinkage

- Same structure: 5 demand-class vectors plus the shared vector, components GBM, Chronos-2, naive, TSB, simplex, 0.05 grid, objective = group VN1 averaged over origins (the `blend_weights` objective of `07_forecast_v2.py`), averaged over the three seed forecast sets.
- Shrinkage: w = (1 - lambda) * w_published + lambda * w_fit, lambda in {0, 0.25, 0.5, 0.75, 1}.
- Lambda is chosen by the two folds: fit w_fit on one block, score the shrunk weights on the other block, average the two check scores, take the lowest; a tie goes to the smaller lambda.
- Final C1 weights: w_fit re-fitted on all 29 selection origins, shrunk with the chosen lambda.
- Gate: with the chosen lambda, the full VN1 check gain against C0 is at least 0.10 pp in both folds (3-seed mean), plus G2 and G3; if lambda = 0 is chosen or the gate fails, C1 is closed and C0 stays.
- Kill rule for stage C: if the C1 check gain is not negative in both directions, stage C stops and C2 is not run.

### 7.3 C2: structure variants (fixed now, at most three, run in this order)

| ID | Structure | Free numbers k | Fixed now |
| --- | --- | ---: | --- |
| C2a | one global weight vector for every series | 3 | the same fitting and shrinkage procedure as C1, shrunk toward the incumbent |
| C2b | per group, GBM plus one partner only | 6 | partners fixed from the published weights: smooth Chronos-2, erratic Chronos-2, intermittent TSB, lumpy naive, new Chronos-2, shared Chronos-2 |
| C2c | per group and horizon bucket h1-3, h4-6, h7-13 | 54 | grid 0.10 to keep the search finite; shrinkage toward the incumbent |

- Each variant is a sequential pair against the incumbent (C1 winner, then the winner so far), with the previous stage frozen.
- Penalty rule: a variant is accepted only if, in both folds, its check gain against the incumbent is at least 0.10 pp + 0.03 pp * max(0, k - k_incumbent), plus G2 and G3.
  The 0.03 pp per free number comes from the provenance audit: an 18-number in-sample fit gained 0.58 pp on selection that did not survive the time split, about 0.03 pp per number.
- A variant with fewer free numbers gets no credit for being smaller; it must still gain 0.10 pp in both folds.
- A bias-neutral stacking step with an intercept or a level multiplier was considered and excluded: constant output scalars are in the "not to try" list because the origin bias changes sign on selection.

## 8. E9.1 and E12 integration

- E9.1 is in the final pipeline as the base and is on from the start in every pair of A, B and C (project owner decision); tuning with E9.1 off would tune a pipeline that is never shipped.
- No E9.1-off variant of A, B or C is run.
- E9.1's own contribution stays visible through two reference rows at stage F: the published pipeline without E9.1 (52.14 percent check; 58.12 and 64.05 on the train side) and the recomputed sklearn control without E9.1, next to the sklearn + E9.1 control.
- Reimplementation for XGBoost: section 5.2 (one shared row function, identical rows, cap and draw order, hash check).
- E12 (Client 0 trusted-label rows) is carried unchanged as an exploratory pair X12 on top of the frozen final pipeline, outside the headline gate.
  If sklearn is chosen, E12 code runs unchanged; if XGBoost is chosen, the Client 0 code is mapped to NaN when Client 0 is absent from the training rows (matching sklearn's unseen-category routing), and the E12 label-free stop criteria (Client 0 GBM ratio below 1 at origins 113 to 118, range 0.5 to 2.0, other 45 clients byte-identical) are re-checked before stage F; a failure keeps X12 out of stage F.

## 9. Stage F: final comparison and the one holdout look

### 9.1 Freeze

- Before any holdout data is uploaded: the final pipeline specification (engine, hyperparameters, blend weights and structure, row rule, seeds), the code commit, and SHA-256 hashes of all train-side forecast files are committed in a stage F pre-registration report.
- The holdout kernel asserts the specification hash and refuses to run otherwise.

### 9.2 What is scored

- Splits: old test (origins 131, 144, 157, 170) and confirmation (22 origins), seeds 0, 1, 2.
- Old test lies inside the confirmation period, so the two splits are not independent; agreement between them is not two confirmations.
- Scopes: full VN1, Client 0 on trusted origins only (138 onward: 3 old-test and 18 confirmation origins), other 45 clients, top 10 clients; MAE, bias and VN1; quarterly MAE and VN1 by target calendar quarter with origin counts, a flag below 3 origins and partial-horizon counts; horizon buckets; per-seed values, mean and standard deviation.
- Reproduction row: the published pipeline from the saved published forecasts must give 52.14 percent; this is only a check and is not used as Before.

### 9.3 Tables

- Final table per split (metrics as rows), columns:
  1. "Reference: published pipeline without E9.1 (52.14 percent check)", from the saved published forecasts.
  2. "Reference: recomputed sklearn control without E9.1" (same code, environment, seeds 0 to 2).
  3. "Before: recomputed sklearn + E9.1 control" (the base of every E13 pair).
  4. "After: final pipeline".
  The two reference columns keep E9.1's own contribution visible; Before and After are the headline pair.
- Sequential pairs per split, one table each, so that each factor's contribution is visible:
  1. S1 (reference pair): sklearn control without E9.1 against sklearn + E9.1, which is the pending E9.1 holdout scoring.
  2. S2: + engine (only if stage E chose XGBoost).
  3. S3: + tuned hyperparameters (only if B passed for the chosen engine).
  4. S4: + blend change (only if C1 or a C2 variant passed).
  5. X12: final pipeline against final + E12 (exploratory).
- Steps that were rejected on the train side are not scored, and the reason is stated.

### 9.4 Interpretation (fixed now)

- E13 headline, "helped": the 3-seed mean full VN1 of the final pipeline is lower than the sklearn + E9.1 control on both splits, the confirmation gain is at least 2 * s (s = noise floor on confirmation), and the other 45 clients are not worse by more than 0.10 pp on either split.
- "Not demonstrated": lower on one split only, or a gain below 2 * s.
- "Did not help": higher on confirmation.
- The pipeline that was frozen is the reported result in every case; switching to another pipeline after the holdout look would be selection on the holdout and must be labelled contaminated.
- Per-factor sequential contributions are descriptive; only the final pair is the headline.
- The same rule is applied to the total against the published pipeline without E9.1 and reported separately, so the reader sees both "what E13 adds on top of E9.1" and "what the whole pipeline adds".

## 10. Leakage and optimism safeguards (summary)

1. Every design and tuning decision uses only the 29 selection origins and old validation, with targets at most week 130; the bundle holds no later week until stage F.
2. Search space, priors, N, sampler seed, folds, carried fold, objective, thresholds and blend variants are fixed in this document before the first trial.
3. Tuning and check targets are separated by a 13-week gap, and acceptance needs replication in both time directions.
4. One configuration per engine is carried forward; no re-tuning after any check.
5. Three seeds for every Before and After after P0, with a 0.30 pp minimum noise floor and a 2 * s gain requirement.
6. Engine and tuning are separated by the A, B1, B2 design; blend effects are separated by C0, C1, C2.
7. A parameter-count penalty for blend structures, derived from the measured optimism of the published fit.
8. One holdout look, after a hash-verified freeze.

## 11. Compute and schedule

### 11.1 Estimates (replaced by P0 measurements before A starts)

| Stage | Device | Fits | Estimate | Basis |
| --- | --- | ---: | --- | --- |
| P0 | T4 GPU and CPU | 3 + 3 | 0.3 h GPU, 0.2 h CPU | assumed 15 to 40 s per XGBoost fit including data load; 61 s per sklearn fit (measured) |
| A, XGBoost + E9.1 | T4 GPU | 87 (29 origins, 3 seeds) | about 0.5 h | 20 s per fit assumed |
| A, sklearn + E9.1 controls | CPU | 87 | about 1.6 h | 65 s per fit measured |
| B1 | T4 GPU | 480 study fits + 135 re-scoring fits | 3 to 6 h | 15 to 30 s per fit; up to 1000 rounds |
| B2 | CPU | 480 study fits + 135 re-scoring fits | 10 to 31 h (2 to 4 sessions per fold, resumed from the journal) | 65 s per fit times a round factor of 1 to 3 |
| Stage E and C | CPU | none (saved forecasts) | under 1 h | grid fits on stored arrays |
| X12 | GPU or CPU | 87 | 0.7 h GPU or 1.6 h CPU | |
| F | CPU and GPU | about 26 origins by 3 seeds by up to 4 configurations (sklearn without E9.1, sklearn + E9.1, final engine matched and tuned) | about 3.5 h CPU plus 1.3 h GPU; more if tuned sklearn is chosen | measured CPU rate, slightly larger training sets |

- Total GPU: about 5 to 8 hours, under the usual Kaggle weekly GPU quota of about 30 hours (assumed from Kaggle's standard policy; to be confirmed on the account page before A).
- Total CPU: about 16 to 38 session hours, which is the real bottleneck; sessions are capped at 12 hours, so B2 is split per fold and resumed from the journal.
- Quota risk: low for GPU if no other GPU job runs in the same week; the CPU wall clock (about one week of sequential sessions) is the main schedule risk.

### 11.2 Ordered run list with dependencies and stop rules

1. Commit this protocol (done with this document), then write the E13 code and its unit tests; commit the code before P0.
2. P0 (GPU and CPU in parallel). Stop: unit-test failure means fix and rerun; non-determinism closes the XGBoost branch.
3. A (GPU and CPU in parallel), needs P0. Stop: worse beyond tolerance closes B1.
4. B1 (GPU) and B2 (CPU) in parallel, need A. Each fails independently; a failure keeps the matched configuration of that engine.
5. Stage E, needs B1 (or its closure) and B2.
6. C1, then C2a, C2b, C2c, need stage E. Stop: C1 kill rule stops all of C2.
7. X12 check, needs the frozen C result.
8. Freeze commit with the specification hash.
9. Stage F holdout kernel, scored once.
- If B1, B2 and C1 all fail, the final pipeline is the sklearn + E9.1 control, and stage F still runs because E9.1 itself has not been scored on the holdout yet.

## 12. Honest expectation (subjective priors, not verified)

| Stage | Probability of a real gain | Reason |
| --- | ---: | --- |
| A within tolerance | about 65 percent | both engines are histogram Newton boosters with the same loss and growth policy; minimum leaf semantics and binning differ |
| A better beyond tolerance | about 10 percent | no mechanism for a systematic gain at matched settings |
| B1 passes R1 to R4 | about 10 percent | E9.3 found no stable regularization sensitivity; about 2 windows per tuning block; a 0.60 pp check gain in both directions is a high bar |
| B2 passes R1 to R4 | about 10 percent | same evidence; B1 and B2 outcomes are correlated |
| C1 passes | about 10 percent | refit headroom on selection not demonstrated; a changed GBM may shift the optimum slightly |
| Any C2 variant passes | about 5 percent | more parameters against about 5 windows; the penalty rule is strict by design |

- Most likely end state: the final pipeline equals the sklearn + E9.1 control, possibly with XGBoost as an equivalent faster engine only if it is at least 0.30 pp better.
- Expected train-side gain beyond E9.1: about 0 to 0.3 pp; the realistic total gain over the published pipeline is about the E9.1 gain (about 0.8 pp on the train side), and its holdout size is unknown.
- The main value of E13 is a clean answer to "does tuning or blend re-fitting help here", plus a faster engine for later work if A is within tolerance.

## 13. Decisions for the project owner

1. Re-baselining: if XGBoost is chosen, the 57.23 and 62.91 checks (and the reference 58.12, 64.05, 52.14) apply only to the sklearn rows; is that acceptable?
2. Strictness: the 2 * s rule demands at least 0.60 pp on each 8-origin check block; a looser bar (for example 1 * s) raises power and raises the risk of a false gain.
3. Carried configuration: fold R (tuned on origins 105 to 118) is fixed as the carried configuration; the alternative is fold F with fold R as the replication.
4. Objective scope: full VN1 includes Client 0 (untrusted labels are masked by the scorer); the alternative is the other 45 clients.
5. B2 cost: dropping B2 saves 10 to 31 CPU hours but re-confounds engine and tuning; keeping it is recommended.
6. X12: score E12 in the same stage F kernel as the exploratory pair, or leave it out.
