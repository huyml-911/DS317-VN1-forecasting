# E9.8 Client 18 Branch and E12 Client 0 Routing Branch: Pre-registered Designs (2026-11-30)

Status: design only, pre-registered before any run.
No experiment was run, no Kaggle kernel was pushed, no model was trained and no data was modified.
Companion plan: `todos/2026-11-30_final_research_plan.md` (E9.8 and stage F); this report does not edit the plan.

## 0. Leakage guard and source disclosure

- Evidence used for design: the 29 selection origins (66 to 118), the 4 old validation origins (79, 92, 105, 118, a subset of selection), target weeks at most 130, in-sample fits, and code.
- Evidence not used: any confirmation (22 origins) or old-test (2023) label, forecast, error or score, and any result from an analysis that looked at the holdout.
- The files `reports/2026-11-29_e6_*.md`, `kaggle_e6_*` and `reports/2026-11-29_phase1_signal_eda.md` were not opened.
- Source documents read for this design that contain holdout numbers (old test and/or confirmation), read only for design, code, protocol and train-side facts:
  - `reports/report_2026-11-29_client18_method_research.md`
  - `reports/report_2026-11-29_client18_kaggle_experiments.md`
  - `reports/report_2026-11-29_client18_wh177_horizon_feature.md`
  - `reports/thi_nghiem_client0_routing.md`
  - `reports/thi_nghiem_tron_nhom_routing_client0.md`
  - `reports/so_sanh_routing_theo_nhom_syntetos.md`
  - `reports/thi_nghiem_client0_dedicated.md` (all its "selection" and "evaluation" origins are in blocks 131 to 170, so every number in it is holdout)
  - `TODO_RESEARCH_CLIENT0.md`
  - `todos/2026-11-30_final_research_plan.md` (only the published old-test reproduction value of the final blend)
- Documents read that contain no holdout numbers: `reports/2026-11-30_e9_1_fresh_partial_horizon_rows.md`, `reports/2026-11-30_research_directions_underfit_overfit.md`, `reports/2026-11-29_train_era_client18_14_eda.md`, `reports/2026-11-30_dl_v2_gpu_rerun.md` (searched for Client 18 rows), `reports/2026-11-29_underfit_top10_analysis.md` (searched for Client 18 rows), `reports/2026-11-29_e4_0_client0_label_trust.md` (holdout origin counts only, no labels or scores).
- Code read: `scripts/33_routing_client0_tren_tron_nhom.py`, `scripts/08_experiment_client0_flag.py` (header), `kaggle_client18_methods/wh177_horizon_feature_code/client18_experiments.py` (structure), and the demo-package copies `kaggle_e7_1/pulled/e7_1_src/scripts/07_forecast_v2.py`, `.../06_forecast.py` (`load_data`) and `.../thu_nghiem_toi_uu/b1_thanh_phan.py` (`lich_su_tu_tuan_ban_dau`).
- No holdout number is quoted below, and no design choice, threshold or parameter in this report relies on one.
  Where an earlier decision was taken on holdout numbers, that decision is treated as contaminated and is not used as a reason.

## 1. Shared protocol (both branches)

- Data and code: the synchronized demo package `results/goi_demo_VN1.zip`, seed 0, scikit-learn 1.8.0, per-origin GBM protocol of `reports/baseline_tron_nhom_hai_cach_chia.md`, Kaggle CPU.
- Control for both: the E9.1-on pipeline (final group blend whose GBM uses the E9.1 fresh partial-horizon row rule), recomputed in the same kernel from the same arrays.
- Reproduction gate (train-side kernels): the E9.1-on control must reproduce full VN1 57.23 (old validation) and 62.91 (selection) within 0.006, otherwise the run is invalid.
- Train-side kernels hold the long table cut at week 130 and never load confirmation or old-test labels.
- Reporting per split: one Before/After table with MAE, signed bias and VN1 per scope; horizon buckets h1-3, h4-6, h7-9, h10-13; origin-level paired counts; quarterly MAE and VN1 by target calendar quarter (weekly errors aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE + |quarterly bias|, averaged over origins), with origin counts, a flag below 3 origins and partial-horizon counts.
- Effects below 0.1 pp are treated as seed noise.

## 2. E9.8 Client 18 client-specific branch

### 2.1 What was already run (train-side facts only)

| Experiment | Design | Train-side result | Why it is not enough |
| --- | --- | --- | --- |
| Client-wide scalar and WH177 horizon-bucket scalars | One multiplier for Client 18, or three multipliers by horizon bucket for WH177, fitted on the fit origins | Only in-sample fit diagnostics exist on the train side; held-out scores exist only on the holdout and are not used | A post-hoc multiplier does not change the model; no train-side out-of-sample evidence |
| WH177 shrinkage residual correction | Ridge (alpha 10) on normalized out-of-sample residuals with horizon, calendar and recent-history inputs, fitted on the fit origins | Same: in-sample fit diagnostics only | Same |
| Pooled direct multi-horizon Client 18 learner | Client 18 rows only, compact raw-lag features, day-of-year encoding, fresh rows up to the origin, scale floor 1, replaces the whole blend for Client 18 | Client 18 VN1 selection 75.89 to 75.87, old validation 71.19 to 69.86; selection MAE 54.51 to 55.40, bias -17.46 to -18.40; quarters 2021Q4 112.89 to 101.24, 2022Q1 75.11 to 72.86, 2022Q2 57.86 to 68.01, 2022Q3 70.09 to 80.47, 2022Q4 84.32 to 80.73 | Five factors changed at once (rows, population, features, calendar encoding, scale floor), so no ingredient is identified; flat on selection |
| WH177 x h/13 feature in the direct learner | One interaction column | Client 18 VN1 selection 75.87 to 75.97, old validation 69.86 to 69.79 | No effect |
| E7.1 event-week calendar (global) | Warehouse event calendar features | Client 18 selection -0.96, old validation +2.14; gain lost without 2021 Q4 | Failed |
| E9.1 fresh partial-horizon rows (global, passed) | Training rows up to o - 1 for short horizons | Client 18 VN1 selection 75.89 to 74.32 (bias -17.46 to -15.81), old validation 71.19 to 69.18 (bias -16.24 to -16.27) | Took the "fresh rows" ingredient of the direct learner; Client 18 bias stays strongly negative |
| E9.3, E9.4, E9.11 (global) | Leaf size 400; recency weight; dense recent origins | All failed their gates (E9.3 G1 and mechanism; E9.4 and E9.11 G4) | No Client 18 lever left in the global row and weight space |
| E11 deep learning ladder | Scale-free and count-loss neural nets | Post-hoc observation: the R1a rungs roughly matched the blend on Client 18 warehouses | Post-hoc, not a tested hypothesis; not used as evidence |

Train-side facts that shape the design:
- With E9.1 on, Client 18 bias on selection by target quarter is -27.74 (2021Q4, 6 origins), -8.37 (2022Q1, 13), +3.00 (2022Q2, 13), -17.94 (2022Q3, 13), -23.85 (2022Q4, 8), so the under-forecast is concentrated in Q3 and Q4 ramps.
- The plan condition for running E9.8 ("only if E9.1 and E9.4 do not already remove most of the Client 18 Q4 and Q1 bias") holds: E9.4 failed and E9.1 left Q4 bias near -24 to -28.
- Client 18 Q4 uplift is 1.82, 1.63 and 1.92 times the preceding blocks in 2020, 2021 and 2022, larger than most large clients (train-era EDA, weeks up to 130).
- Client 18 in-sample VN1 is 45.0 against 74.1 out-of-sample on selection, and its in-sample bias is near zero (-1.7 to +1.8 by horizon), so the error is a generalization gap and drift, not an in-sample misfit (underfit analysis).
- The global GBM already includes `client` as a categorical input, so it can split on Client 18; the question is whether pooling shrinks Client 18's own seasonal mapping toward the panel.

### 2.2 The one variant: Client 18 population route (E9.8-POP)

- Mechanism (hypothesis): in the pooled fit, the mapping from origin features (season ratios, `woy`, level and momentum) to the target ratio is shared across 46 clients, so Client 18's larger Q3/Q4 uplift is shrunk toward the panel mapping; a GBM fitted on Client 18 rows only, with the global feature set, estimates Client 18's own mapping and lifts its Q3/Q4 forecasts.
- This is the hypothesis already registered in the plan (E9.8), so no new design freedom is introduced; only the control is updated to the E9.1-on pipeline.
- Single changed factor: the training population of the GBM that produces the Client 18 GBM component.
  - Control: one GBM per origin, fitted on the E9.1-on training sample (all clients).
  - Treated: a second GBM per origin, fitted on the rows of exactly the same E9.1-on training sample whose series belongs to Client 18 (same uniform draws, same cap fraction, then filtered by client id), so the treated fit set is a strict subset of the control fit set.
  - The treated GBM's predictions replace the control GBM component only for Client 18 series; the blend then applies the unchanged class weights.
- Fixed parameters (no search): features (the 54 global columns, `client` kept as a constant column), Poisson loss, 250 iterations, learning rate 0.07, 63 leaves, 100 samples per leaf, L2 1, sample weight s^0.5 normalized to mean 1 within the fit set (the control's rule applied to its own fit set), seed 0, E9.1 row eligibility.
- Target scope: Client 18 (all warehouses); diagnostics WH177 and Client 18 excluding WH177.
- Unchanged by construction (asserted in the kernel, the run is invalid if any assert fails):
  - final blend forecasts of every series not in Client 18 (including Client 0) are byte-identical to the control;
  - Chronos-2, naive and TSB components and the blend weights are identical for every series;
  - the treated fit-set row indices are a subset of the control fit-set row indices, and every kept row has client 18;
  - features, labels, scales, valid masks and the scorer are the same arrays.
- Leakage: the population filter uses only the static client id; the E9.1 leakage unit test is rerun on the treated matrix at origins 66, 100 and 118 (unchanged when every revenue, sales and price value at weeks at or after the origin is randomised, with the sensitivity check that excluded labels do change).

### 2.3 Gate and decision rule (fixed now)

| Check | Rule |
| --- | --- |
| G1 | Client 18 VN1 improves by at least 0.10 pp on selection and on old validation (After minus Before at most -0.10 on both) |
| G2 | Full VN1 on selection not worse (After minus Before at most +0.005) |
| G3a | The 45 clients other than Client 18 (Client 0 included) are byte-identical to the control (assert) |
| G3b | The standard "other 45 clients" scope (all clients except Client 0, which contains Client 18) is not worse by more than 0.10 pp on either split |
| G4 | Client 18 VN1 improves by at least 0.10 pp on selection both without the 2021 origins (66 to 76) and without the 2022 origins (78 to 118) |
| Quarterly sign consistency | On selection, no target calendar quarter with at least 3 origins (2021Q4, 2022Q1, 2022Q2, 2022Q3, 2022Q4) may worsen Client 18 VN1 by more than 5 pp; old validation quarters all have fewer than 3 origins and are reported only |
| Mechanism check (not gated) | Client 18 absolute bias on selection falls, and Client 18 VN1 falls in both 2021Q4 and 2022Q4 |

- Deviation from the plan, stated before the run: the plan listed G5 (leave-one-season-out) for E9.8; the factor is a training population, not a calendar input, so G5 is reported as a diagnostic and the quarterly sign rule above replaces it as the gate.
- Decision: all gated checks pass gives "helped on the train side", and E9.8 enters stage F at its plan position (after E9.7) as a sequential pair; any failure gives "did not help, rejected at the train-side gate", and its holdout is deliberately not scored.
- Thresholds are not changed after seeing results.

### 2.4 Kill criteria

- Reproduction gate missed or any construction assert fails (invalid run, not a result).
- Any gate failure.
- Either 2022Q2 or 2022Q3 Client 18 VN1 on selection worsens by more than 3 pp (the plan's kill criterion for the known mid-year failure of the direct learner).
- Mechanism check fails (then the pooled-shrinkage explanation is dropped and no other Client 18 population variant is proposed).

### 2.5 Kaggle compute estimate

- One CPU kernel, 29 selection origins (old validation is a subset): feature cache plus E9.1-on control fit plus a small Client 18 fit per origin.
- Estimate about 50 to 60 minutes, inferred from the E9.1 kernel (about 65 minutes for two full-size fits per origin); the Client 18 fit uses a few percent of the rows.
- Stage F, if it passes: about 40 minutes for 22 confirmation origins (old test is a subset), or shared with the E12 kernel (section 4).

### 2.6 Honest probability of benefit

- Probability that E9.8-POP passes the train-side gate: about 15 to 20 percent.
- Against: Client 18's in-sample bias is already near zero, so the pooled model is not visibly shrinking Client 18 in sample; the error is out-of-sample drift, which a client-only fit cannot see either.
- Against: fewer rows raise variance, and WH177 is already classed as overfit (in-sample VN1 42.8 against 72.5 out-of-sample on selection); the compact client-only learner lost about 10 pp in 2022Q2 and 2022Q3.
- Against: E9.1 already took the fresh-row ingredient, the only part of the direct learner with a clean train-side gain.
- For: Client 18's Q4 uplift is large and repeated in three years, and the selection bias is concentrated in Q3/Q4, which is the pattern a client-specific seasonal mapping would address.

## 3. E12 Client 0 routing branch

### 3.1 What was already run (train-side facts only) and why it is insufficient

| Experiment | Design | Train-side result | Why it is not enough |
| --- | --- | --- | --- |
| Global two-stage routing, older block protocol (`scripts/24_client0_routing.py`) | Hurdle (classifier times positive-size Poisson GBM) replaces Client 0 forecasts, v2 for others | Selection full VN1 unchanged (Client 0 not scorable) | Train side cannot see Client 0; decision taken on holdout, so contaminated |
| Two-stage routing on the final blend (`scripts/33_routing_client0_tren_tron_nhom.py`) | Global-fit hurdle replaces only the Client 0 GBM component; others byte-identical | Full VN1 selection 64.05 to 64.00, old validation 58.12 to 58.23; Client 0 has no trusted labels there | Uninterpretable on train side; any conclusion came from the holdout |
| Client 0 dedicated models, calibration, reconcile, age routing, losses (`scripts/25`, `26`, `29`) | Client-0-only fits, scalars, LightGBM objectives | All their scored origins are 131 to 170, so no train-side result exists | Every number is holdout; all are contaminated as design evidence |
| Catalogue features and growth split (older block protocol) | Client x warehouse features; same-store growth blend | Selection full 71.18 to 71.69 and 71.18 to 70.89 | Client 0 not scorable on train side |
| E4.0 label trust | Multiples-of-7 artifact detector on weeks up to 130 | Artifact boundary B = week 112; post-boundary level is 0.752 of the 8 weeks before; entry burst of new series in weeks 112 to 115; trusted selection origins: 4 (hindsight), 0 (real time), 0 (primary) | Confirms that Client 0 cannot be validated on the train side |

Code fact found for this design (verified by reading the demo-package code):
- The final blend loads history with `lich_su_tu_tuan_ban_dau`, which starts every series at its first sale and keeps the flat period ("giữ cả giai đoạn phẳng").
- `features(..., with_target=True)` builds labels from `D["Rh"]`, and `training_set` uses every cached row, so the GBM is trained on Client 0 flat-period labels (the multiples-of-7 artifacts).
- The scoring mask `valid = ~D["F"]` excludes flat cells only at scoring time, not at training time.
- At a holdout origin o, Client 0 rows with target weeks 30 to 111 (flat) outnumber the rows with target weeks 112 to o - 1 (clean), so the Client 0 part of the GBM is learned mostly from artifact labels.
- E9.1-on selection numbers on the valid (post-boundary) Client 0 cells, untrusted and descriptive only: bias +18.89 against -9.32 for the other 45 clients.

### 3.2 The one variant: trusted-label route for Client 0 (E12-TL)

- Mechanism (hypothesis): flat-period labels describe an artifact level (smoothed, multiples of 7) that is about 1.33 times the post-boundary level (E4.0 T2a ratio 0.752); a GBM that learns Client 0 behaviour from them over-forecasts Client 0 after week 112.
  A GBM fitted without those rows learns the Client 0 mapping only from rows whose features come from pre-origin history (still partly flat, as at forecast time) and whose labels are real sales, which is exactly the mapping needed at forecast time.
- Single changed factor: the training rows of the GBM that produces the Client 0 GBM component.
  - Control: the E9.1-on GBM fitted on the E9.1-on training sample.
  - Treated: a second GBM per origin, fitted on exactly the same sample (same uniform draws and cap fraction) minus the Client 0 rows whose target week is before the causal boundary B_o (definition in 3.4); the treated fit set is a strict subset of the control fit set, and rows of all other clients are identical.
  - The treated predictions replace the control GBM component only for Client 0 series; Chronos-2, naive, TSB and the class blend weights are unchanged.
- Fixed parameters (no search): all GBM settings, features, weights rule and seed as in 2.2; the artifact detector thresholds (at least 50 selling series, at least 50 percent of positive cells exact multiples of 7) are the repository cleaner's values used in E4.0, not tuned.
- Target scope: Client 0 on trusted origins only (primary rule P, origin 138 onward: 18 confirmation, 3 old test); full VN1 and other 45 clients reported.
- Unchanged by construction (asserted): forecasts of every series not in Client 0 are byte-identical to the control; the treated fit set is a subset of the control fit set and differs only by Client 0 rows with target week below B_o; features, labels, scales, valid masks and scorer are the same arrays.
- Known limitation, stated now: the inputs of Client 0 rows still read flat history (52-week windows, season ratios), and at origins up to 112 the treated fit holds no Client 0 rows, so the `client` code 0 is unseen and scikit-learn routes it as missing; these origins have no trusted Client 0 labels.

### 3.3 How E12 can be validated honestly

- On the train side it cannot: selection has 0 trusted Client 0 origins under the real-time and primary rules, and old validation has 0.
- Protocol:
  1. The variant, code and this pre-registration are frozen and committed before any run.
  2. A train-side kernel (weeks up to 130 only) produces the treated and control forecasts on the 29 selection origins and runs only the label-free checks and kill criteria of 3.5 plus the descriptive tables below.
  3. At stage F, after the headline stack is final, the pair is scored once on old test and confirmation, with Client 0 scored on primary trusted origins (3 old test, 18 confirmation); the real-time rule (origin 120 onward) is reported as a sensitivity table only.
  4. The result is labelled exploratory and is excluded from the headline gate and the headline stack; no result changes any design, and adoption would need a later untouched period.
- Exploratory reading rule at stage F (fixed now): "supportive" only if Client 0 VN1 on trusted origins improves by at least 1.0 pp on both confirmation and old test, at least 11 of 18 confirmation origins improve, the other 45 clients are byte-identical, and full VN1 is not worse by more than 0.10 pp on either protocol; otherwise "not supported".
  Quarterly Client 0 and full tables are reported with origin counts and flags, without a gate.
- Sanity checks on selection without trusted labels (descriptive, not gated):
  - Clean-period behaviour: Client 0 MAE, bias and VN1 Before and After on valid cells only (target weeks 112 to 130), at the selection origins whose windows reach week 112 (100 to 118, including 113, 115, 117, 118 under the hindsight rule); expected direction: bias falls; these weeks sit in the entry burst, so this is not evidence.
  - Count and share of dropped Client 0 rows per origin, and the share of Client 0 rows in the control fit set.
  - Client 0 GBM-component forecast total, After over Before, per origin.
  - Full VN1, other 45 clients and Client 0 (untrusted) Before and After on selection and old validation, to show that only Client 0 moves.
- Honest caveat on full VN1, from train-side numbers only: on selection the E9.1-on Client 0 bias (+18.89, untrusted) and the other-45 bias (-9.32) have opposite signs, so lowering Client 0's level can raise the pooled |bias| of full VN1 even when Client 0 improves.

### 3.4 Leakage-safe definitions

- Artifact week (Client 0): week w with at least 50 Client 0 series selling and at least 50 percent of their positive sales cells exact multiples of 7, computed from week w only.
- Causal boundary at origin o: B_o = 1 + the last artifact week among weeks below o (0 if none); it reads only weeks before o.
- Dropped rows at origin o: Client 0 rows (series, training origin t, horizon h) with target week t + h - 1 below B_o.
- Consistency assert on weeks up to 130: for origins 113 to 118, the dropped set equals the Client 0 rows whose target cell is flagged `is_flat_period` (E4.0 found B = 112 from weeks up to 130).
- Leakage unit tests at origins 66, 100 and 118: the treated fit matrix and B_o are unchanged when every revenue, sales and price value at weeks at or after the origin is randomised; sensitivity check: randomising week 111 values does change B_o at origin 118.

### 3.5 Kill criteria (all label-free, checked before any holdout scoring)

- Reproduction gate missed or any construction assert or leakage test fails (invalid run).
- Mechanism direction: the median over origins 113 to 118 of the Client 0 GBM-component total ratio After over Before is not below 1.0 (the mechanism predicts a lower level).
- Stability: at any selection origin from 113 on, that ratio is outside [0.5, 2.0] (a broken route).
- If the parallel Client 0 label diagnostic (E12.0) concludes that the multiples-of-7 signature does not mark artifact labels, E12-TL is closed unscored; no other E12.0 result changes this design.
- A killed E12 is reported as "closed before holdout scoring" and is not called complete.

### 3.6 Kaggle compute estimate

- Train-side sanity kernel: E9.1-on control plus a second near-full-size fit per origin on 29 selection origins, about 65 to 75 minutes CPU (inferred from the E9.1 kernel).
- Stage F: about 50 to 60 minutes for 22 confirmation origins (old test is a subset); about 70 to 80 minutes if run in one kernel with E9.8 sharing the E9.1-on control.

### 3.7 Honest probability of benefit

- Probability that E12-TL is "supportive" for Client 0 at stage F: about 30 to 35 percent; probability that it also improves full VN1 on both protocols: about 20 percent.
- For: a concrete code-level defect (artifact labels in training), a measured level break (0.752), and a positive post-boundary Client 0 bias on selection, all pointing in the direction the route corrects.
- Against: features still read flat history, so the input side keeps the artifact; the clean rows start in an entry burst (12 percent of active series start in weeks 112 to 115); dropping most Client 0 rows weakens client-specific splits; and opposite-signed biases make the full-VN1 effect ambiguous.
- Even a supportive result is exploratory, because Client 0 trusted origins are only 18 overlapping confirmation windows (about 2 independent 13-week periods) plus 3 old-test origins that overlap them.

## 4. Ordered stage-F run list for these two branches

1. Before any holdout load: commit the frozen E9.8 and E12 code, kernel metadata and this report; record the E9.8 train-side verdict and the E12 label-free kill-check verdict.
2. Run the headline stack in the plan order (E9.1, then later passing factors, E9.8 after E9.7 only if it passed its own gate), each as a sequential train-side pair.
3. Score the headline pairs once on old test (131, 144, 157, 170) and confirmation (22 origins), including the E9.8 pair against its E9.1-on control if it passed: full, Client 0 on trusted origins, other 45 clients, Client 18, WH177, Client 18 excluding WH177, quarterly tables.
4. After the headline result is written, run and score the E12-TL exploratory pair once (only if no kill criterion fired), against the E9.1-on control, on the same two protocols, with the reading rule of 3.3.
5. Write both results; no result feeds back into any design, and E12 stays outside the headline gate.

## 5. Summary

| Branch | Variant | Changed factor | Control | Gate or reading | Probability |
| --- | --- | --- | --- | --- | --- |
| E9.8 | Client 18 population route | GBM fit population for Client 18 forecasts (Client 18 rows of the control sample) | E9.1-on pipeline | G1, G2, G3a/b, G4, quarterly sign rule, Q2/Q3 kill | about 15 to 20 percent |
| E12 | Trusted-label route for Client 0 | Client 0 GBM fit rows (drop Client 0 rows with flat-period target weeks) | E9.1-on blend | Label-free kill checks now; exploratory one-time stage-F reading on trusted origins, outside the headline gate | about 30 to 35 percent for Client 0, about 20 percent for full VN1 |

Verification level: inspected (reports, results tables and code read); nothing executed.

## 6. Execution notes (E9.8-POP, appended 2026-11-30 before the run; earlier text unchanged)

Implementation: `scripts/e9_8_client18_branch.py` (modes selftest, train, report) and the bundle `kaggle_e9_8/`.
No design choice was changed.
Where the text allowed more than one reading, the most literal reading was implemented, as listed below.

1. The `client` column in the feature matrix is a factorized client code, not the raw client id.
   The Client 18 rows are identified from the series id (raw client 18), and the kernel asserts that this set carries one single feature code and that the code column marks exactly the same rows (two-way check at origins 66, 100 and 118, before any fit).
2. "`client` kept as a constant column": the column stays in the feature list and stays a categorical feature, as in the control; inside the treated fit set it takes one value.
   The 54 columns are asserted equal to the published feature list.
3. The treated fit set is built by an independent draw-for-draw copy of the E9.1 row rule and then filtered by series.
   The kernel asserts at origins 66, 100 and 118 that this copy equals the E9.1 training set array for array (features, labels, weights), and asserts at every origin that the treated row positions are a subset of the control row positions.
4. The treated GBM predicts only series that are in the origin's feature table and belong to Client 18; every other series keeps the control GBM value, so series outside Client 18 are untouched by construction and the byte-identity assert on the final blend is an additional check.
5. Reproduction gate: the control must match the E9.1-on scores 57.23 (old validation) and 62.91 (selection) within 0.006 before any treated fit; the published baseline 58.12 and 64.05 is printed as reference only.
6. G3a (byte identity of the 45 other clients) is asserted in the kernel at every origin and re-checked from the saved forecasts at report time.
   G3b uses the standard scope "other 45 clients" = every client except Client 0, which includes Client 18, with the 0.10 pp tolerance as written.
7. G1 and G4 use Client 18 VN1 as the mean over origins of the per-origin VN1 (MAE plus absolute bias on actual-revenue weights), the same scorer as the control.
   G4 "without the 2021 origins" scores selection origins 78 to 118, and "without the 2022 origins" scores origins 66 to 76 (six origins).
8. Quarterly sign rule: a quarter is counted for an origin when at least one of its 13 target weeks falls in it, so partial-horizon origins are included and their number is reported next to the origin count.
   "Worsens" means After minus Before above 5 pp on Client 18 VN1; the same quarterly statistic is used for the 3 pp kill criterion on 2022Q2 and 2022Q3 and for the 2021Q4 and 2022Q4 mechanism check.
9. Old validation scores are taken from the same saved selection forecasts (origins 79, 92, 105, 118), so both splits share one set of fits.
10. Verification level before the run: the self-test (synthetic data with NaN columns, a binding and a non-binding row cap, real scikit-learn fits and a synthetic report) passes locally; the real pipeline has not been run yet.

## 7. Execution notes (E12-TL train-side kernel, appended 2026-11-30 before the run; earlier text unchanged)

Implementation: `scripts/e12_client0_trusted_label.py` (modes selftest, train, report) and the bundle `kaggle_e12/`.
No design choice was changed.
Where the text allowed more than one reading, the most literal reading was implemented, as listed below.

### 7.1 Open point resolved from the code: which Client 0 rows enter GBM training in the control

Finding: the control keeps the Client 0 flat-period rows, so E12-TL is not vacuous.
Evidence (code read, then confirmed on the bounded bundle with weeks at most 130, no model fitted):

1. The E9.1-on control kernel (`scripts/e9_1_fresh_rows.py`, mode `train`) builds `D_cut` with `base.load_data()` and then `D = b1.lich_su_tu_tuan_ban_dau(D_cut, ids, weeks)`.
   Every training and forecasting feature and every label comes from `D`.
2. `lich_su_tu_tuan_ban_dau` sets `D["start"]` to the first-sale week of each series and rebuilds `D["Rh"]` and `D["Qh"]` from the `revenue` and `sales` columns of the long table from that week on.
   Only `D["F"]` (the scoring mask source) is left unchanged.
3. `v2.features(..., with_target=True)` takes the label from `D["Rh"][:, t:t+13]` and the row filter is `exists & scale > 0`, which does not read `F` or `is_flat_period`.
   `training_set` and the E9.1 `training_set_fresh` keep every cached row (sampling only by the uniform draw and the row cap), so no row is removed for being flat.
4. Measured on the bounded bundle: Client 0 has 815 series and 64,328 flagged flat cells (weeks 0 to 111), whose summed revenue in `D["Rh"]` is 279,228,711 in the control.
   With the default `load_data` history (the older setting that drops the flat period) the same weeks sum to 0 and every Client 0 series starts at week 112 or later.
   Under the control the Client 0 series start between week 0 and week 130 and keep the flat period.
5. The older project note (keeping Client 0 flat history hurt at the only fair validation origin) describes an earlier comparison of the two history settings.
   It does not change what the control pipeline does: the final blend and the E9.1-on control use the flat-period history.
   E12-TL therefore changes a real factor (dropping those rows from the Client 0 fit), so the run goes ahead.

### 7.2 Implementation notes and the literal readings taken

1. Artifact week: week w with at least 50 Client 0 series selling and at least half of their positive sales cells exact multiples of 7 (integer test, 2 x multiples >= selling cells), computed from week w only.
   The sales matrix is `D["Qh"]` of the Client 0 series (history sales from the first sale week, flat period included).
   The repository cleaner has an extra client-level rule (at least 26 such weeks); it is not applied, because the design defines only the weekly rule.
2. B_o is 1 plus the last artifact week below o, 0 if none.
   A local check on the bounded bundle (no fit, weeks at most 130) gives B_o equal to o for every selection origin up to 111 except origin 74 (B_o 73, because week 73 does not satisfy the weekly rule), and B_o 112 for origins 113, 115, 117 and 118.
   At origin 74 the treated fit therefore keeps the Client 0 rows whose target week is exactly 73; this is the literal rule and was not altered.
3. Dropped rows at origin o are the Client 0 rows (series, grid origin t, horizon h) of the E9.1-on sample (same draws, same cap) with target week t + h - 1 below B_o.
   The treated fit set is built from the control row positions, so it is a strict subset and the rows of all other clients are identical (asserted per origin).
4. For origins up to 112 the treated fit holds no (or almost no) Client 0 rows, so the Client 0 feature code (0) is unseen at fit time and scikit-learn routes it as missing, as stated in the known limitation of section 3.2.
   The self-test covers this case (finite, non-negative predictions).
5. The treated GBM predicts only Client 0 series; every other series keeps the control GBM array itself.
   The kernel asserts both the byte identity of the final blend outside Client 0 and the equality of the GBM component outside Client 0 at every origin.
6. Consistency assert (weeks at most 130): for origins 113, 115, 117 and 118 the dropped set must equal the Client 0 rows whose target cell is flagged `is_flat_period` (`D["F"]`), and B_o must equal 112.
   The design wrote "origins 113 to 118"; the selection set contains only 113, 115, 117 and 118.
   A local check confirmed that for active Client 0 cells the flag equals "week below 112".
7. Leakage tests at origins 66, 100 and 118: B_o and the treated row sets are unchanged when every sales value at weeks at or after o is randomised, and randomising week 111 changes B_o at origin 118 (sensitivity).
   The E9.1 control-matrix leakage test is rerun unchanged.
   The treated matrix depends only on the control rows (covered by the E9.1 test), the static client id, h, t and B_o, so the two tests together cover it.
8. Reproduction gate as in E9.8: the control must match 57.23 (old validation) and 62.91 (selection) within 0.006 before any treated fit, with 58.12 and 64.05 printed as reference only.
9. Mechanism and stability checks use the Client 0 GBM-component forecast total (sum over all Client 0 series and 13 horizons), After over Before.
   The median is taken over the selection origins 113, 115, 117 and 118 (four origins) and must be below 1.0.
   The range [0.5, 2.0] is applied at every selection origin from 113 on, as written in section 3.5; ratios at earlier origins are printed descriptively and are not gated.
   The final-blend ratio is reported descriptively.
10. "No worsening of the 45 other clients": After minus Before of the other-45 VN1 must be at most 0 on both protocols (exactly 0 if the byte-identity assert holds).
11. The E12.0 clause is recorded as not triggered, because the E12.0 mechanical verdict was inconclusive (c), not a finding that the multiples-of-7 signature fails to mark artifact labels.
12. Client 0 descriptive scores use the standard scorer, which already restricts Client 0 to cells with target week at least 112 (flat cells are masked).
    They are therefore the clean-week (112 to 130) scores, averaged over the origins with a positive scored Client 0 actual (11 selection origins and 2 old validation origins per E12.0), with no gate.
13. Old validation scores come from the same saved selection forecasts (origins 79, 92, 105, 118), so both splits share one set of fits.
14. The report mode writes, per split, one Before/After table with metrics as rows: full VN1, the other 45 clients (must be unchanged), Client 0 on the origins with a scored target, and full VN1 on those same origins.
    It also writes per-origin diagnostics (B_o, dropped rows and share, ratios, Client 0 and full VN1), horizon buckets, quarterly tables with contributing and partial-horizon origin counts and a flag below 3 origins, origin-level paired counts and the stop-criteria checklist.
15. Stage F (holdout scoring) is not implemented here and no confirmation or old-test data is loaded by any mode.
16. Verification level before the run: the self-test passes locally (boundary rule thresholds and causality, row dropping with and without a binding cap, flagged-cell assert and its sensitivity, real scikit-learn fits with NaN columns and an unseen client code, byte-identity assert and its sensitivity, synthetic report and kill logic).
    The boundary values and the flag equivalence were checked on the real bounded data.
    The real pipeline (feature cache, control fit, treated fits) has not been run yet.
