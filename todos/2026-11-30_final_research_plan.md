# TODO: Final Research Plan for Underfit, Overfit and Drift (2026-11-30)

Companion report: [reports/2026-11-30_research_directions_underfit_overfit.md](../reports/2026-11-30_research_directions_underfit_overfit.md).
Every experiment below is planned only; nothing has been run.

## Shared protocol (applies to every experiment)

- Data, code and components: synchronized `results/goi_demo_VN1.zip` (long table, `07_forecast_v2.py`, `06_forecast.py`, saved Chronos-2 arrays, `mo_hinh/trong_so_tron.json`), seed 0, scikit-learn 1.8.0, per-origin GBM protocol of `reports/baseline_tron_nhom_hai_cach_chia.md`.
- Control: the final group blend recomputed in the same kernel from the same arrays; the kernel stops unless it reproduces full VN1 58.12 (old validation) and 64.05 (selection) within 0.006.
- One changed factor per pair, stated before the run; every other setting identical.
- Each experiment's control is the published baseline; accepted factors are stacked only at stage F, as sequential pairs.
- Compute: model training and post-processing on Kaggle CPU; read-only EDA locally from the project root with Git Bash.
- Leakage: pre-register tests and gates before the run; train-side kernels hold the long table cut at week 130 and never load confirmation or old-test labels; no confirmation or 2023 number feeds any design.
- Train-side scoring: old validation (79, 92, 105, 118) and selection (29 origins, 66 to 118); scopes full VN1, other 45 clients, the target scope, and the top 10 clients; Client 0 shown as not trusted (E4.0) and never gated.
- Holdout scoring: only for pairs that pass their train-side gate, after all train-side designs in this plan are frozen, once per pair: old test (131, 144, 157, 170) and confirmation (22 origins); scopes full, Client 0 on trusted origins only (origin 138 onward: 3 old-test, 18 confirmation), other 45 clients, target scope.
- A pair that fails its train-side gate is closed as "rejected at the train-side gate"; its holdout is deliberately not scored, so it is not called complete under AGENTS.md, and that reason is stated in its report.
- Reporting: one Before/After table per split with MAE, signed bias and VN1 per scope; quarterly MAE and VN1 by target calendar quarter (weekly errors aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE + |quarterly bias|, averaged over origins), with origin counts, a flag below 3 origins and partial-horizon counts; horizon buckets h1-3, h4-6, h7-9, h10-13; origin-level paired counts.
- Common gate template (each experiment may add a mechanism check):
  - G1: target scope VN1 improves by at least 0.10 pp on selection and on old validation.
  - G2: full VN1 on selection does not worsen (After minus Before at most 0.005 pp).
  - G3: other 45 clients not worse by more than 0.10 pp on either split.
  - G4: leave-one-year-of-origins on selection: improvement of at least 0.10 pp both without the 2021 origins (66 to 76) and without the 2022 origins (78 to 118).
  - G5 (calendar or seasonal factors only): leave-one-season-out on selection (2021 Q4 and 2022 Q4 removed in turn), each run below the control and keeping at least 25 percent of the full gain.
  - Any failure gives "did not help"; thresholds are not changed after seeing results.

## Order, priority and dependencies

| Order | ID | Short name | Priority | Depends on | Effort | Kaggle |
| ---: | --- | --- | --- | --- | --- | --- |
| 0 | E8.1 | Momentum 13/52 feature (closed unscored) | closed | none | none | cancelled |
| 1 | E9.0 | Read-only zero-cell and horizon diagnostics | P1 | none | 0.5 day | none (local read-only) |
| 2 | E9.1 | Fresh partial-horizon training rows | P1 | none | 1 day + about 1.5 h CPU | CPU |
| 3 | E9.2 | Global hurdle component | P1 | E9.0 | 1.5 days + about 3 h CPU | CPU |
| 4 | E9.3 | Stronger leaf regularization | P2 | none | 1 day + about 1.5 h CPU | CPU |
| 5 | E9.4 | Recency-decay sample weight | P2 | E9.1 report | 1 day + about 1.5 h CPU | CPU |
| 6 | E9.5 | Seasonally aligned growth features | P2 | none (E8.1 closed unscored) | 1 day + about 4 h CPU (3 runs) | CPU |
| 7 | E9.6 | Common-quantile decision layer | P2 | E9.0 | 1.5 days + about 2 h CPU | CPU |
| 8 | E9.7 | Cold-start allowance | P2 | E9.0 | 1 day, post-processing | CPU |
| 9 | E9.8 | Client 18 client-specific branch | P3 | E9.1, E9.4 | 1.5 days + about 1 h CPU | CPU |
| 10 | E9.9 | Tweedie loss via LightGBM (two pairs) | P3 | none | 2 days + about 3 h CPU | CPU |
| 11 | E10 | XGBoost GPU engine and time-split hyperparameter tuning (two sequential pairs), superseded by E13 | superseded | E9.1 to E9.4 and E9.2 results, pipeline frozen | 3 days + about 6 h GPU | Kaggle T4 GPU |
| 11b | E13 | XGBoost engine, Bayesian tuning and blend tuning ladder (E9.1 on throughout) | P1 (user request) | E9.1 frozen as base | about 5 to 8 h GPU + 16 to 38 h CPU | Kaggle T4 GPU and CPU |
| 12 | F | Stack passing factors, then one holdout scoring | P1 when reached | all above | 1 day + holdout run | CPU |

## E8.1 Momentum 13/52 feature (closed unscored)

- [x] Status: stopped by the user before completion; kernel quyenuit24/vn1-e8-1-momentum-cpu cancelled; not scored. E8.1 is closed unscored (predicted redundant with `trend_13_52` and `client_mom_13_52`).
- Next action: none; the experiment is closed and is not called complete under AGENTS.md because it was never scored.
- E9.5 does not wait for an E8.1 result; it proceeds with seasonally aligned growth, which is not a monotone function of any existing column.

## E9.0 Read-only diagnostics (no model)

- Purpose: fill the gaps the report could not quantify from existing tables.
- Outputs on selection and old validation only (target weeks at most 130): share of blend absolute error and bias from cells whose blend forecast is exactly 0 and below 5 percent of the series scale; zero-actual and lump shares by horizon bucket; count of extra training rows E9.1 would add per origin; in-sample revenue-weighted Tweedie dispersion per demand class is not computed here (needs a fit, done inside E9.6).
- Rules: Vietnamese terminal output with diacritics, data units and one real record printed, read-only script, Git Bash from the project root.
- Kill criterion: none (diagnostic); if exact-zero blend cells carry under 1 percent of error, E9.2 and E9.6 keep their priority but their bound is reduced accordingly in their pre-registration.
- [x] Status: done (selection and old validation only). Ranked conclusions: E9.2 candidate with reduced bound (check c failed, plan rule), E9.7 fails the pre-registered mechanism check narrowly, E9.6 fails its structural check. Report: [reports/2026-11-30_e9_0_horizon_zero_diagnostic.md](../reports/2026-11-30_e9_0_horizon_zero_diagnostic.md).

## E9.1 Fresh partial-horizon training rows

- Hypothesis: the out-of-sample bias is drift that appears after the latest training origin (o-13); adding training examples whose target weeks are already observed (t + h - 1 at most o - 1) for the 12 most recent training origins gives short and middle horizons fresher examples and reduces bias there.
- Single changed factor: training-row eligibility; training origins continue on the 3-week grid up to o-1, keeping only horizons h at most o - t; the 1.2 million row subsample cap and its seed rule stay as they are.
- Control: published baseline.
- Target scope: full panel (global change); diagnostic scopes Client 18, WH177, Clients 22, 30, 38, 14.
- Gate: G1 on the full panel, G2, G3, G4; mechanism check (pre-registered, not gated): bias in h1-3 and h4-6 moves toward zero on selection.
- Leakage unit test: the training matrix at origins 66, 100, 118 is unchanged when every label at weeks at or after the origin is replaced by random values.
- Expected gain: 0 to 1 pp full; train-side support is indirect (the Client 18 direct learner, which has fresh rows among other differences, improved Client 18 by 1.33 on old validation and was flat on selection).
- Kill criteria: gate failure; or the mechanism check fails (no bias reduction in h1-6), in which case E9.4 is also downgraded to P3.
- [x] Status: done on Kaggle (selection and old validation only), helped: leakage test passed, control reproduced (58.12, 64.05), full VN1 -1.14 pp selection and -0.89 pp old validation, other 45 clients -1.32 / -1.08, G1 to G4 and the mechanism check all pass. Confirmation and old test not scored, kept for the final paired run. Report: [reports/2026-11-30_e9_1_fresh_partial_horizon_rows.md](../reports/2026-11-30_e9_1_fresh_partial_horizon_rows.md).

## E9.2 Global hurdle component

- Hypothesis: separating occurrence from size lets the GBM component allocate mass better between zero and selling cells.
- Single changed factor: the GBM component estimator (HGB classifier for y > 0 times HGB Poisson regressor on y > 0, same features, hyperparameters, weights, rows and seed), for all clients; Chronos-2, naive, TSB and blend weights unchanged.
- Control: published baseline.
- Target scope: full panel; diagnostic scopes Clients 14, 30 and Client 18 excluding WH177 (highest zero-actual shares).
- Gate: G1, G2, G3, G4, plus G6: full MAE on selection does not worsen, so that a pure level lift does not pass (the older-protocol two-stage gained through bias while MAE rose).
- Expected gain: the older block-protocol run gave selection -0.72 with MAE +0.25 and old validation +1.40; under G6 the prior probability of passing is low to medium.
- Kill criteria: gate failure; or the zero-actual error share does not fall on selection.
- [x] Status: done on Kaggle (selection and old validation only), did not help: control reproduced; full VN1 -0.16 pp on selection but +0.11 pp on old validation (G1 failed), G4 failed (dropping 2022 origins gives +1.18 pp), G6 failed (selection MAE +0.07 pp), and the mechanism check failed (zero-actual error share 11.37 to 11.55 percent); Client 30 worsened by +4.69 pp. The gain is a bias lift, not better zero allocation. Report: [reports/2026-11-30_e9_2_hurdle_component.md](../reports/2026-11-30_e9_2_hurdle_component.md).

## E9.3 Stronger leaf regularization

- Hypothesis: the generalization gap of Clients 14, 22, 30 and WH177 (IS/OOS 0.53 to 0.59) is partly variance; larger leaves shrink client-specific splits.
- Single changed factor: `min_samples_leaf` from 100 to 400 (one value fixed now, no search).
- Control: published baseline.
- Target scope: pooled Clients 14, 22, 30 and WH177; full panel for G2.
- Gate: G1 on the target scope, G2, G3, G4; mechanism check: the target-scope in-sample VN1 rises less than its out-of-sample VN1 falls.
- Expected gain: small; in-sample bias is near zero, so the gap is mostly drift, not variance.
- Kill criteria: gate failure; or in-sample error rises without out-of-sample gain (the falsifier in the underfit analysis).
- [x] Status: done on Kaggle (selection and old validation only), did not help: control reproduced, target scope +0.25 pp on selection and -0.095 pp on old validation (G1 failed), G4 failed, the in-sample mechanism check failed (out-of-sample VN1 rose +0.20 pp), so the kill criterion fired. The generalization gap is not mainly variance. Report: [reports/2026-11-30_e9_3_leaf_regularization.md](../reports/2026-11-30_e9_3_leaf_regularization.md).

## E9.4 Recency-decay sample weight

- Hypothesis: older training origins describe a different level regime; down-weighting them reduces drift bias.
- Single changed factor: sample weight multiplied by exp(-(o - t) / 52), with t the training origin (half-life about 36 weeks, fixed now).
- Control: published baseline if E9.1 fails; if E9.1 passes, this pair is still run against the published baseline and stacking happens at F.
- Target scope: full panel.
- Gate: G1, G2, G3, G4.
- Expected gain: 0 to 0.5 pp; Zanotti (2025) found less frequent retraining kept accuracy, which suggests limited recency value.
- Kill criteria: gate failure.
- [x] Status: done on Kaggle (selection and old validation only), did not help: control reproduced, full VN1 -0.31 pp selection and -0.17 pp old validation (G1, G2, G3 passed) but G4 failed (dropping 2022 origins leaves -0.003 pp); the gain sits in the 2021 origins with short history. Report: [reports/2026-11-30_e9_4_recency_weight.md](../reports/2026-11-30_e9_4_recency_weight.md).

## E9.5 Seasonally aligned growth features

- Hypothesis: 13/52 momentum confounds seasonal phase with growth; a year-over-year comparison of the same 13 weeks measures level drift without the seasonal confound.
- Single changed factor: one feature group of two columns, `yoy13_series = log((m13 + 0.1) / (series mean of weeks o-65 to o-53 over s + 0.1))` and `yoy13_client_same_store` (client revenue of weeks o-13 to o-1 over weeks o-65 to o-53, only series with history in both windows, clipped to [0.5, 2], log).
- Difference from the inventory: not a monotone function of `trend_13_52`, `*_mom_13_52` or `season_own`; Experiment 3 used same-store growth only as a fixed 15 percent post-hoc blend.
- Control: published baseline.
- Target scope: pooled Clients 14, 22, 30, 38 (largest level errors with drift); full panel for G2.
- Gate: G1, G2, G3, G4, G5 (the columns use last-year windows, so leave-one-season-out applies: columns set to NaN for target weeks in the removed season).
- Expected gain: 0 to 0.5 pp full; the older post-hoc version gave -0.29 full on selection with 3 of 5 blocks worse.
- Kill criteria: gate failure; or the gain is confined to one client.
- [ ] Status: planned.

## E9.6 Common-quantile decision layer

- Hypothesis: for MAE plus |bias| the optimal point forecast is a common quantile tau* of each cell's predictive distribution with an unbiased total; using it instead of the mean lowers MAE at the same total.
- Single changed factor: the point decision rule of the GBM component: Poisson mean replaced by the tau* quantile of a Tweedie (power 1.5) with that mean and an in-sample dispersion per demand class; tau* is solved per origin so that the in-sample revenue-weighted total equals the in-sample actual total (no tuning on selection).
- Control: published baseline.
- Target scope: full panel.
- Gate: G1, G2, G3, G4, plus G6 (full MAE on selection improves by at least 0.10 pp, because by construction the total is preserved in sample).
- Expected gain: low to medium; bounded by the zero-actual error share (about 12 percent of absolute error); the older direct quantile models were worse than the scaled mean.
- Kill criteria: gate failure; or the selection pooled bias moves by more than 2 pp (the layer is meant to keep the total).
- [ ] Status: planned.

## E9.7 Cold-start allowance

- Hypothesis: series launched inside the horizon carry revenue that the GBM forecasts as 0; a client-level allowance from the trailing share of revenue from recently launched series reduces the negative bias.
- Single changed factor: post-processing of the final blend: for each client, multiply its modelled forecasts by (1 + a_c), a_c = revenue of series first sold in weeks o-13 to o-1 over the client revenue of those weeks, capped at 0.5; no parameter tuned.
- Leakage guard: only series that exist at the origin receive mass; the identity of not-yet-launched series is never used.
- Control: published baseline.
- Target scope: full panel; diagnostic Client 18 excluding WH177 and Client 30 (largest new-series shares).
- Gate: G1, G2, G3, G4.
- Expected gain: bias part only, at most about 2 pp; risk that MAE rises more than |bias| falls.
- Kill criteria: gate failure.
- [ ] Status: planned.

## E9.8 Client 18 client-specific branch

- Hypothesis: Client 18 needs its own seasonal shape; a GBM with the global feature set trained only on Client 18 rows captures it without the mid-year overfit of the compact direct learner.
- Single changed factor: training population for Client 18 forecasts (Client 18 rows only, global features, global hyperparameters, baseline row eligibility); other clients unchanged.
- Control: published baseline.
- Target scope: Client 18; WH177 and Client 18 excluding WH177 as diagnostics.
- Gate: G1, G2, G3, G4, G5.
- Expected gain: uncertain; the direct learner was flat on selection overall and lost about 10 points in Q2 and Q3.
- Kill criteria: gate failure; or Q2 and Q3 worsen by more than 3 points on selection.
- Run only if E9.1 and E9.4 do not already remove most of the Client 18 Q4 and Q1 bias.
- [x] Status: done on Kaggle (selection and old validation only), did not help: controls reproduced (57.23, 62.91), all in-kernel checks passed; training only on Client 18 rows worsened Client 18 by +4.70 pp on selection and +4.55 pp on old validation (only 4 of 29 origins improved), full VN1 +0.84 pp, bias moved from -15.8 to -19.6, quarterly sign rule failed in 2021Q4 and 2022Q4; the pooled shrinkage hypothesis is rejected and no further Client 18 population variant is proposed. Report: [reports/2026-11-30_e9_8_client18_pop_results.md](../reports/2026-11-30_e9_8_client18_pop_results.md).

## E9.9 Tweedie loss via LightGBM (two sequential pairs)

- Pair A (engine, not a hypothesis): LightGBM Poisson with matched settings against the sklearn Poisson control; accepted as a new control only if full VN1 is within 0.30 pp on both splits.
- Pair B: Tweedie power 1.5 against LightGBM Poisson; single changed factor: loss.
- Target scope: full panel; gate G1, G2, G3, G4 on pair B.
- Expected gain: low; Tweedie keeps the mean target, and Poisson is already mean-unbiased in sample.
- Kill criteria: pair A outside tolerance (stop, do not run B); pair B gate failure.
- [ ] Status: planned, lowest priority.

## E10 XGBoost GPU engine and time-split hyperparameter tuning (two sequential pairs)

- Superseded on 2026-12-01 by E13 (below): the conditional start rule of E10 no longer applies, because the user requested the engine, tuning and blend ladder directly; the text below is kept unchanged for the record.

- Hypothesis: after the structural factors are frozen, (a) a GPU XGBoost engine can replace the sklearn HGB engine without changing results, and (b) a small, pre-registered, time-split search of regularization hyperparameters reduces the remaining generalization gap.
- Why conditional: the train-side evidence says the main errors are level drift, stale training rows, zero cells and event lumps, not hyperparameter misfit (in-sample bias near zero, out-of-sample bias large); the bias-loss result also showed that changing the optimization target cannot beat Poisson.
  Tuning on 29 overlapping selection origins (about 5 independent 13-week windows) risks fitting selection noise.
- Start conditions (all must hold): E9.3, E9.4 and E9.2 have final results; the stack of passing factors is frozen; E9.3 shows measurable sensitivity to regularization (a fixed-value change moved a target scope by at least 0.10 pp in either direction on selection).
  If E9.3 shows no sensitivity, skip pair B and run only pair A when a faster engine is wanted.
- Pair A (engine, not a hypothesis): XGBoost `count:poisson` with `device=cuda` (T4), settings matched as closely as the library allows (iterations, learning rate, leaves or depth, min child weight mapped from `min_samples_leaf`, L2 = 1, categorical handling, seed 0), against the sklearn control.
  Single changed factor: the engine.
  Accepted as the new control only if full VN1 is within 0.30 pp of the sklearn control on both splits; otherwise stop.
  Accepting it re-baselines every later score: the published 52.14 percent and the 58.12 and 64.05 reproduction checks no longer apply to XGBoost runs, so the project owner decides before pair B.
- Pair B (hyperparameters): tuned XGBoost against the pair A XGBoost control.
  Single changed factor: the hyperparameter set.
  Search space, number of trials (at most 30), sampler (Bayesian, seeded) and objective (full VN1) are fixed and committed before the first trial.
  Tuning uses only early selection origins (a fixed subset of about 5 independent origins, for example 66, 79, 92); the choice is checked on the later selection origins with a gap of at least 13 weeks between tuning targets and check targets.
  Only one tuned set is carried forward; no re-tuning after seeing the check.
- Control: pair A control for pair B; sklearn baseline for pair A.
- Target scope: full panel, plus Clients 14, 22, 30 and WH177 as diagnostic scopes.
- Gate: pair A tolerance above; pair B G1, G2, G3, G4 plus: the gain on the check origins must keep at least 50 percent of the gain on the tuning origins.
- Expected gain: low (prior estimate, not verified); the main value of pair A is faster experiments (59 fits currently take about 65 minutes on CPU).
- Kill criteria: pair A outside tolerance; pair B gate failure; more than 30 trials requested; any look at confirmation or old test.
- Compute: Kaggle T4 GPU; the GPU quota is weekly, so pair B runs on the fixed subset of independent origins, not all 29.
- [ ] Status: deferred. E9.3 moved the target scope in the harmful direction and unevenly across clients (+0.25 pp pooled, Client 30 +1.13, Clients 14 and 22 about -0.6), so there is no stable regularization sensitivity to tune; keep only pair A as an optional speed-up if the project owner wants faster experiments, and decide on re-baselining before running it.

## E13 XGBoost engine, tuning and blend tuning ladder (supersedes E10)

- Protocol (pre-registered, design only): [reports/2026-12-01_xgb_blend_tuning_protocol.md](../reports/2026-12-01_xgb_blend_tuning_protocol.md).
- Base: sklearn HGB + E9.1 from the start in every pair; the seed 0 control must reproduce 57.23 (old validation) and 62.91 (selection) within 0.006; no E9.1-off variant is run.
- Training rows: both engines take (X, y, w) from the same `make_training_set_fresh` (E9.1 rule, 1.2M-row cap, `default_rng(seed + o)` draw order), checked by SHA-256 equality at origins 66 and 118.
- Folds: tune on 66 to 79 and check on 105 to 118 (fold F), and the reverse (fold R); 13-week target gap; origins 81 to 104 unused by tuning; the fold R configuration is the only one carried forward.
- [ ] P0: XGBoost timing and label-free checks on origins 66, 92, 118 (split reproduction, determinism, finite forecasts); no VN1 computed.
- [ ] A: XGBoost matched + E9.1 against sklearn + E9.1, seeds 0 to 2; equivalent if the 3-seed mean full VN1 is within 0.30 pp (selection) and 0.50 pp (old validation); worse beyond closes the XGBoost branch.
- [ ] B1: Optuna TPE (seed 20261201, 10 random starts, 30 trials per fold, no pruner) on XGBoost + E9.1 against A After.
- [ ] B2: same space, budget, sampler, folds and objective on sklearn HGB + E9.1 against the sklearn + E9.1 control.
  B1 and B2 gate: check gain keeps at least 50 percent of the tuning gain and is at least 2 * s (s at least 0.30 pp) in both folds, plus G2 to G4 and 2 of 3 seeds.
- [ ] E: engine and configuration chosen on origins 66 to 104 (3-seed mean); a tie within 0.30 pp goes to sklearn.
- [ ] C1: group weights re-fitted with shrinkage lambda in {0, 0.25, 0.5, 0.75, 1} chosen by the two folds; gain of at least 0.10 pp in both folds, otherwise stage C stops.
- [ ] C2a (global, 3 numbers), C2b (GBM plus one fixed partner, 6), C2c (group by horizon bucket, 54), sequential; required gain 0.10 pp + 0.03 pp per extra free number in both folds.
- [ ] X12: E12 carried unchanged as an exploratory pair on the frozen pipeline (label-free stop criteria re-checked if XGBoost is chosen).
- [ ] F: hash-verified freeze, then one holdout look; final table columns: published without E9.1 (52.14 check), recomputed sklearn without E9.1, Before = sklearn + E9.1 control, After = final pipeline; sequential pairs S1 (E9.1), S2 (engine), S3 (tuning), S4 (blend), X12.
- Expected: most likely only E9.1 survives; prior probability of a real gain about 10 percent for each of B1, B2 and C1, about 5 percent for C2.
- Kill criteria: any look at confirmation or old test before the freeze; any change of space, N, folds or thresholds after the first trial.

## E9.11 Dense recent training origins (extension of E9.1)

- Hypothesis: the 3-week grid leaves the newest training example for each horizon h on average 1 week older than necessary; adding every off-grid origin in the last 13 weeks makes it exactly h weeks old and moves the h1-6 bias further toward zero.
- Single changed factor: training origins inside the partial window, relative to the E9.1-on pipeline (E9.1 grid rows plus every off-grid integer origin t in [o - 13, o - 1], rows with h at most o - t); window 13 weeks and spacing 1 week fixed now.
- Control: E9.1-on pipeline recomputed in the same kernel (must reproduce full VN1 57.23 and 62.91 within 0.006); the published baseline (58.12 and 64.05) is also recomputed and shown for reference.
- Target scope: full panel; other 45 clients for G3.
- Gate: G1 (at least 0.10 pp on selection and old validation), G2, G3, G4; registered mechanism check: pooled bias h1-6 on selection moves toward zero beyond E9.1.
- Expected gain: 0.1 to 0.3 pp (prior estimate from the E9.1 gain per week of staleness removed, not verified); failure of G1 is plausible.
- Kill criteria: gate failure, mechanism failure, or a missed reproduction target (invalid run).
- Enters stage F only after E9.1 and only if it passes its own gate; then it replaces the E9.1 row rule in the stack.
- [x] Status: done on Kaggle (selection and old validation only), did not help: controls reproduced (58.12, 64.05, 57.23, 62.91); full VN1 -0.34 pp old validation and -0.31 pp selection versus the E9.1-on control (G1, G2, G3 passed) but G4 failed (the 2021-origin subset gives +0.20 pp; origin 76 +2.83 pp), Clients 14 and 30 worsened on selection; the 1.2M-row cap from origin 85 means rows were swapped for fresher ones, not added. Report: [reports/2026-11-30_e9_11_fresh_rows_extension.md](../reports/2026-11-30_e9_11_fresh_rows_extension.md).

## E11 Deep learning ladder on the train side (DL v2)

- Hypothesis: the earlier DL loss (11 to 18 points behind the GBM on old validation) came from design handicaps rather than from the model family: no count loss, no scale-free target, no category or calendar input, stale training data (freshest 13 weeks held out), single seed.
- Design: sequential single-factor ladder per model (ModernTCN, TimeXer): R0 control, R1a scale-free target, R1b Poisson deviance, R2 static and calendar features, R3 train on the freshest 13 weeks; plus rung 4, LSTM direct versus recursive decoding (subset origins, 3 seeds).
- Control: R0 re-run in the same kernel; GBM and blend reference must reproduce 58.12 and 64.05 from saved forecasts.
- Scope: 29 selection origins and 4 old-validation origins only; rung 4 and the seed phase on {66, 79, 92, 105, 118}; Client 0 excluded from gates.
- Gate: pair claim needs 0.10 pp on selection and old validation, other 45 clients not worse by 0.10 pp, sign in 2 of 3 seeds; DL versus baseline claim needs R3 below the blend on full VN1 and the other 45 clients on both splits.
- Note: this overrides the "Not to try" lines on neural models and recursive strategies at the user's request; those lines described the earlier unfair design.
- Holdout is not scored by E11.
- [x] Status: done on Kaggle T4 (selection and old validation only), did not help: 335 of 335 planned fits finished in 3.56 h, references reproduced (58.12, 64.05); the best DL rung (R3) stays 10 to 18 pp above the blend on both splits; the Poisson and scaling rungs recover about one third of the gap, static and calendar features hurt TimeXer, recursive LSTM is not better than a direct final-state head; phase B (extra seeds) not run and not recommended. Report: [reports/2026-11-30_dl_v2_gpu_rerun.md](../reports/2026-11-30_dl_v2_gpu_rerun.md).

## F Stacking and final holdout scoring

- Order of stacking (fixed now): E9.1, E9.4, E9.3, E9.5, E9.2, E9.6, E9.7, E9.8, then E10 (only after pair A is accepted as a new control); only factors that passed their own gate enter.
- Each step is a sequential pair (previous stack against previous stack plus one factor) with the same train-side gate.
- After the last train-side step, score old test and confirmation once for every passing pair and for each stacking step, with the scopes and quarterly tables of the shared protocol.
- No result of this scoring changes any design in this plan.
- Update 2026-12-01: the E10 slot of the stacking order is replaced by E13 (engine, tuning, blend on top of E9.1), and the final table and sequential pairs follow section 9 of reports/2026-12-01_xgb_blend_tuning_protocol.md.
- [ ] Status: not started.

## Not to try (and why)

- Client-level or global output scalars, including horizon-bucket scalars for WH177 and the top-contributor calibration: origin bias changes sign (full -42.8 to +31.2 on selection), so a constant cannot fit.
- E6.1 to E6.6 style post-hoc drift corrections (adaptive bias correction, CUSUM fallback, selective VN1 correction, BOCPD, naive fallback, Client 14 median13): their results are contaminated and must not be reused; re-running them would also repeat an idea family already explored with holdout feedback.
- E7.1 event-week features with new thresholds: failed its gate; re-tuning thresholds after seeing results is selection on the outcome.
- More momentum columns (4/13, 13/52 variants): already present at series, client, warehouse and product level.
- Catalogue and breadth features at client x warehouse level: tested, worsened selection.
- K-means labels as the class input: tested, worsened selection.
- Client-conditional lead interactions (WH177 x h, Client 21 WH136 x h, Client 18 quarter x h, Client 5, 14, 38 families): no effect where tested, and the untested ones were motivated by holdout diagnostics.
- Bias-penalized or median or high-quantile training losses: tested on old validation, worse than Poisson; no in-sample bias to penalize.
- Self-trained neural multi-horizon models and re-weighting the Chronos-2 blend: neural models lost by 11 to 18 points on old validation; Chronos blend changes did not help.
- Recursive or DirRec strategies: no evidence, and feedback of predicted lumps on sparse series adds noise.
- Reconciliation (WLS structural): no change on selection; weekly profile error is only 2.1 points.
- WH177 residual Ridge correction, Selective Learning, keeping Client 0 flat history: rejected earlier.
- Client 0 level calibration (E4.1): blocked, no trusted selection origin.
- E2.2 to E2.4 unlocks from the contaminated Phase 1 run: superseded; the selection-only redo leaves E2.2 blocked and E2.4 not unlocked.
- Month-end or quarter-end flags, series-level seasonal naive, target-week price features: failed in the train-era EDA or not known at the origin.

## Completion

- Each experiment gets its own pre-registration section in a dated report before its Kaggle run, and results are appended in a later commit.
- An experiment is complete only when both protocols are scored; train-side rejections are recorded as such with the reason the holdout was not scored.

## Update 2026-12-01 (E9.1 seed robustness, E9.8, E12)

- E9.1-S: E9.1 is seed-stable by the frozen rule. Full VN1 gain over seeds 0, 1, 2: selection -1.14, -0.61, -0.75 (mean -0.83); old validation -0.89, -1.19, -0.38 (mean -0.82). The realistic size of the gain is about 0.8 pp, not 1.14 pp. Report: [reports/2026-11-30_e9_1_seed_robustness.md](../reports/2026-11-30_e9_1_seed_robustness.md).
- E9.8-POP: did not help (see the E9.8 section).
- E12-TL (Client 0 trusted-label training branch): train-side stop criteria all passed, so it goes to stage F as an exploratory comparison outside the headline gate. Train-side full VN1 did not improve (selection 62.91 to 62.95, old validation 57.23 to 57.46) because the lower Client 0 level makes the pooled bias more negative, while Client 0 alone fell from 81.88 to 71.41 VN1 on 11 selection origins with scorable targets (descriptive only). The other 45 clients are byte-identical. Report: [reports/2026-11-30_e12_client0_tl_results.md](../reports/2026-11-30_e12_client0_tl_results.md).
- Stage F frozen candidate list: baseline plus E9.1 (headline); E12 as an exploratory pair.
