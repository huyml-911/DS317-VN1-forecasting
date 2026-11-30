# TODO: Next Experiments Plan (2026-11-29)

Companion report: [reports/2026-11-29_next_experiments_plan_report.md](../reports/2026-11-29_next_experiments_plan_report.md).

## Shared protocol (applies to every experiment below)

- [ ] Backbone: one global GBM inside the final group blend, using `results/goi_demo_VN1.zip`, seed 0, scikit-learn 1.8.0, and the per-origin GBM protocol in `reports/baseline_tron_nhom_hai_cach_chia.md`.
- [ ] Control: recompute `Before` from the same saved arrays, labels, masks, origins, environment, and scorer as `After`; 52.14% (old test) and 50.47% (new confirmation) are reproduction checks only.
- [ ] Old split: fit on 2022 validation origins 79, 92, 105, 118; hold out 2023 test origins 131, 144, 157, 170.
- [ ] New split: fit on 29 selection origins; hold out 22 confirmation origins.
- [ ] Scopes per split: full VN1, trusted Client 0 (origin 138 onward only), other 45 clients, target client, and treatment scope.
- [ ] For every Client 18 experiment, also report Client 18 excluding WH177 and WH177 alone.
- [ ] Report full signed bias next to full VN1, because full VN1 is not additive over clients (see report, Finding F6).
- [ ] Quarterly: MAE and VN1 by target calendar quarter, aggregated within origin and quarter with actual-revenue weights, then averaged over origins; show origin counts, flag quarters with fewer than three origins, and count partial-horizon origins.
- [ ] Compute: all model training and new-forecast scoring runs on Kaggle CPU; read-only EDA scripts run from the project root with Git Bash and print Vietnamese explanations.
- [ ] One changed factor per pair, stated before the run; multi-factor ideas run as sequential pairs.
- [ ] Note in every report that old test overlaps new confirmation, so results are retrospective.
- [ ] Standard go gate (G): target-scope VN1 improves on both held-out sets (old test and new confirmation); full VN1 does not rise on either held-out set; other 45 clients do not worsen by more than 0.10 pp; no quarter with at least three origins worsens by more than 5 pp for the target scope.
- [ ] Phase 3 gate (G3): G plus the target-scope VN1 must also improve on the 29 selection origins under out-of-fold fitting.

## Already done (do not repeat)

- [x] Client 18 client-wide scalar: failed on both holdouts (`reports/experiment_top_contributor_calibration.md`).
- [x] Client 18 WH177 horizon-bucket scalars: failed on both holdouts (`reports/report_2026-11-29_top_client_followup_experiments.md`).
- [x] Client 18 WH177 Ridge residual correction: failed badly (`reports/report_2026-11-29_client18_kaggle_experiments.md`).
- [x] Client 18 WH177 by horizon feature in the direct learner: no consistent gain (`reports/report_2026-11-29_client18_wh177_horizon_feature.md`).
- [x] Client 18 pooled direct learner (whole client): Client 18 gain, full VN1 loss, not promoted (`reports/report_2026-11-29_client18_kaggle_experiments.md`).
- [x] Client 14 scalar, occurrence threshold, and positive-magnitude scale: client gains on new confirmation, weak or negative full VN1, old-split threshold failed (`reports/experiment_top_contributor_calibration.md`, `reports/report_2026-11-29_top_client_followup_experiments.md`).
- [x] Client 21 WH136 scalar: helped on both holdouts; candidate awaiting promotion (`reports/report_2026-11-29_top_client_followup_experiments.md`).
- [x] Client 5 scalar: weak (`reports/experiment_top_contributor_calibration.md`).
- [x] Custom losses and fully dedicated per-client models: dropped (`reports/thi_nghiem_client0_age_loss.md`, `reports/thi_nghiem_client0_dedicated.md`).
- [x] Client 0 two-tier routing on the group blend: Client 0 gain, full VN1 +0.03 to +0.09 pp (`reports/thi_nghiem_tron_nhom_routing_client0.md`).
- [x] Dropped from `todos/todo_2026-11-29_top10_feature_ablation.md`: Experiment 2 (Client 14 warehouse history; WH198 is the only warehouse, so no contrast) and Experiment 3 (Client 18 WH177 warehouse feature; repeats failed WH177 work).

## Phase 1: Read-only EDA

> Status note (2026-11-29): the Phase 1 status lines below come from a run that peeked at holdout data when making gate decisions, so they are superseded.
> The blind redo using only the 29 selection origins is in [reports/2026-11-29_phase1_selection_only.md](../reports/2026-11-29_phase1_selection_only.md).
> Redo outcome: E2.3 unlocked; E2.1 and E2.2 blocked; E2.4 not unlocked by the gate (one weak origin-level pass for WH177).

### E1.1 WH177 forecastability (read-only)

- [ ] Hypothesis: WH177 2023 overforecast follows a regime shift that no pre-origin signal anticipated, so WH177 is near-unforecastable beyond a level.
- [ ] Changed factor: none (read-only).
- [ ] Questions: does the 2022 underforecast to 2023 overforecast flip show in pre-origin signals (lags, 13/26/52-week level trend, active-series count, inter-peak gaps, product-group mix)?
- [ ] Forecastability test: compare saved blend error with pre-origin level forecasts (median13, mean13, last-52 seasonal level) computed from history only, on all four partitions.
- [ ] Decision rule: "forecastable" only if a pre-origin signal ranks jump weeks better than chance on selection origins and the same direction replicates on old validation; otherwise "noise, use fallback (E2.4)".
- [ ] Protocol coverage: all four partitions, quarterly table, WH177 scope.
- [ ] Gate: decision written before any WH177 run.
- [x] Status: done (read-only, tested): noise beyond a level, because no pre-origin signal anticipates the 2022 to 2023 bias flip and on 2023 the blend does not beat median13, so E2.4 is unlocked ([reports/2026-11-29_phase1_signal_eda.md](../reports/2026-11-29_phase1_signal_eda.md)).

### E1.2 Client 18 non-WH177 warehouses leading signals (read-only)

- [ ] Hypothesis: the other Client 18 warehouses (about 29% of revenue, near-zero long-lead bias) have lag, order-cycle, or product-group signals the GBM does not use.
- [ ] Changed factor: none (read-only).
- [ ] Checks: lag autocorrelation of jumps, weeks since last peak, inter-peak gap regularity, product-group co-movement, share of error by warehouse and horizon.
- [ ] Protocol coverage: all four partitions, quarterly table, Client 18 excluding WH177.
- [ ] Gate: go to E2.2 only if a signal is visible on selection and replicates on old validation.
- [x] Status: done (read-only, tested): `weeks_since_peak` passes the beyond-blend test on selection and replicates on old validation, so E2.2 is unlocked with that one feature family, with a small expected gain ([reports/2026-11-29_phase1_signal_eda.md](../reports/2026-11-29_phase1_signal_eda.md)).

### E1.3 Client 14 (WH198) leading signals (read-only)

- [ ] Hypothesis: Client 14 revenue jumps follow an order cycle (regular inter-peak gaps) or product-group co-movement that existing lag and zero-run features miss.
- [ ] Changed factor: none (read-only).
- [ ] Checks: inter-peak gap distribution, weeks since last peak versus next-week jump probability, client-level aggregate lags versus series-level lags, product-group co-movement, H1 error decomposition (H1 VN1 is already about 132%).
- [ ] Protocol coverage: all four partitions, quarterly table, Client 14 scope.
- [ ] Gate: go to E2.1 if a signal exists; otherwise go to E2.3.
- [x] Status: done (read-only, tested): no order-cycle or co-movement signal, so E2.1 stays blocked and E2.3 is unlocked ([reports/2026-11-29_phase1_signal_eda.md](../reports/2026-11-29_phase1_signal_eda.md)).

## Phase 2: Targeted change in the global model or fallback

### E2.1 Client 14 order-cycle feature in the global GBM (conditional on E1.3)

- [ ] Hypothesis: one predeclared order-cycle feature family from E1.3 (for example weeks since last peak) reduces Client 14 error without hurting the other clients.
- [ ] Changed factor: add exactly that one feature family to the global GBM; everything else fixed.
- [ ] Control: final group blend with the unchanged GBM, retrained per origin in the same Kaggle run.
- [ ] Protocol coverage: old split (4 + 4), new split (29 + 22), full, trusted Client 0, other 45, Client 14, quarterly.
- [ ] Gate: G.
- [ ] Status: blocked; E1.3 found no signal, so E2.1 does not run.

### E2.2 Client 18 non-WH177 signal feature in the global GBM (conditional on E1.2)

- [ ] Hypothesis: one predeclared feature family from E1.2 reduces error in Client 18 non-WH177 warehouses.
- [ ] Changed factor: add exactly that one feature family to the global GBM.
- [ ] Control: same-run final group blend with the unchanged GBM.
- [ ] Protocol coverage: both splits, all scopes, Client 18 excluding WH177 as treatment scope, quarterly.
- [ ] Gate: G on Client 18 excluding WH177, and WH177 scope must not worsen by more than 2 pp.
- [ ] Status: planned, unlocked by E1.2 (feature family: weeks since last history peak).

### E2.3 Client 14 shrinkage toward pre-origin level (conditional on E1.3 showing no signal)

- [ ] Hypothesis: blending the Client 14 forecast with its pre-origin series level (median13) beats the scalar shrink already tested, because it shrinks toward history rather than toward zero and keeps full signed bias closer to the baseline.
- [ ] Changed factor: Client 14 final forecast replaced by `lambda * blend + (1 - lambda) * median13`; lambda grid 0.00 to 1.00 step 0.05, fit on the split's fit origins, ties toward 1.
- [ ] Control: unchanged final group blend.
- [ ] Protocol coverage: both splits, all scopes, quarterly.
- [ ] Gate: G, plus full VN1 must not worsen on the fit set (the scalar shrink worsened selection full VN1 by +0.75 pp).
- [ ] Status: planned, unlocked by E1.3 (no signal).

### E2.4 WH177 robust fallback: shrinkage toward pre-origin median (conditional on E1.1 = noise)

- [ ] Hypothesis: if WH177 is not forecastable, a forecast pulled toward a robust pre-origin median removes the largest overforecast cells without learning a direction from 2022 residuals.
- [ ] Changed factor: WH177 final forecast replaced by `lambda * blend + (1 - lambda) * median13`; lambda grid 0.00 to 1.00 step 0.05, fit on fit origins; other Client 18 warehouses unchanged.
- [ ] Control: unchanged final group blend.
- [ ] Protocol coverage: both splits, all scopes, Client 18 including and excluding WH177, WH177 scope, quarterly.
- [ ] Gate: G on WH177 scope and full VN1; also stop if the selected lambda flips direction between old and new fits.
- [ ] Status: planned, unlocked by E1.1 (noise beyond a level).

## Phase 3: Light per-client branch (only if it wins on selection and holds on confirmation)

### E3.1 Client 14 client-specific blend weights

- [ ] Hypothesis: Chronos-2 alone beat the blend for Client 14 on confirmation (122.7% versus 136.2%), so client-specific blend weights fit on fit origins will transfer.
- [ ] Changed factor: blend weights for Client 14 only, fit on fit origins (simplex grid step 0.05, ties toward the group weights); components unchanged.
- [ ] Control: unchanged group weights.
- [ ] Protocol coverage: both splits, all scopes, quarterly.
- [ ] Gate: G3.
- [ ] Status: planned.

### E3.2 Client 18 non-WH177 client-specific blend weights

- [ ] Hypothesis: Chronos-2 alone beat the blend for Client 18 on confirmation (96.4% versus 101.9%); weights fit on non-WH177 warehouses avoid the WH177 regime flip.
- [ ] Changed factor: blend weights for Client 18 non-WH177 series only, fit on fit origins; WH177 unchanged.
- [ ] Control: unchanged group weights.
- [ ] Protocol coverage: both splits, all scopes, Client 18 including and excluding WH177, quarterly.
- [ ] Gate: G3 on Client 18 excluding WH177.
- [ ] Status: planned.

### E3.3 Client 18 direct learner restricted to non-WH177 warehouses (two sequential pairs)

- [ ] Hypothesis: the pooled direct learner's Client 18 gain comes from non-WH177 warehouses, and isolating WH177 keeps the gain while avoiding the full VN1 loss.
- [ ] Pair A changed factor: apply the existing direct learner output only to non-WH177 series; WH177 stays baseline; learner unchanged.
- [ ] Pair B changed factor (only if Pair A passes G3): train the direct learner without WH177 rows; scope as in Pair A.
- [ ] Control: Pair A versus unchanged blend; Pair B versus Pair A.
- [ ] Protocol coverage: both splits, all scopes, Client 18 including and excluding WH177, quarterly.
- [ ] Gate: G3 per pair.
- [ ] Status: planned.

## Phase 4: Client 0

### E4.0 Client 0 label-trust audit (read-only)

- [ ] Hypothesis: labels are trustworthy from origin 138 onward and the flat period ends on 2022-08-22, so trusted history is long enough for a level calibration.
- [ ] Changed factor: none (read-only).
- [ ] Checks: flat-period boundary, revenue continuity across the boundary, warehouse 3 and product 1154 behaviour, origins with a full trusted 13-week window.
- [ ] Gate: E4.1 runs only if trust is confirmed and at least eight trusted fit origins exist before the evaluated origins.
- [x] Status: done (read-only, 2026-11-29). Boundary B = week 112 (2022-08-29) confirmed from weeks <= 130; 138 = 112 + 26 is a forecast-input maturity rule and not holdout-derived. Pre-registered trust not confirmed (T1 literal contiguity and T4 series-entry burst failed). Trusted origins under the primary rule (o >= 138): selection 0, old validation 0, confirmation 18, old test 3. Gate failed. Report: [reports/2026-11-29_e4_0_client0_label_trust.md](../reports/2026-11-29_e4_0_client0_label_trust.md).

### E4.1 Client 0 level calibration (blocked)

- [ ] Hypothesis: a level adjustment for Client 0 reduces its bias-type error.
- [ ] Changed factor: one Client 0 level scalar, fit only on strictly earlier trusted origins (expanding window inside the trusted period).
- [ ] Control: unchanged final group blend.
- [ ] Protocol coverage: old split and new selection have no trusted Client 0 labels, so the fit cannot follow the standard split; report this coverage gap explicitly and do not call the experiment complete under the standard protocol.
- [ ] Gate: G on trusted Client 0 and full VN1; also stop if confirmation bias keeps reversing sign.
- [ ] Status: stays blocked after E4.0 (0 trusted selection fit origins under the primary rule, at most 4 under the most lenient; 8 required). Least-bad alternative is a non-standard confirmation-informed walk-forward (E4.1-WF, 14 evaluated origins from origin 146); it cannot pass G and is not scheduled.

## Phase 5: Error-contribution check

### E5.1 Clients 21, 8, 46 contribution check (read-only)

- [ ] Hypothesis: only Client 21 contributes enough absolute error and signed bias to justify an experiment.
- [ ] Changed factor: none (read-only).
- [ ] Checks: absolute-error share, signed-bias contribution to full bias, and full VN1 if the client were perfect, on all four partitions.
- [ ] Gate: open an experiment only for a client with at least 1% of full absolute error on both holdouts.
- [ ] Status: planned.

## Phase 6: Drift adaptation (post-processing of saved forecasts)

Full pre-registration, tables, and verdicts: [reports/2026-11-29_e6_drift_adaptation.md](../reports/2026-11-29_e6_drift_adaptation.md).

### E6.1 Adaptive bias correction

- [x] Hypothesis: a per-group (client, Client 18 by warehouse) multiplicative correction from recently realised bias reduces VN1 under drift.
- [x] Changed factor: applying the correction (EWMA-style recency weights, clip 0.7 to 1.4, shrink toward 1); three variants pre-registered.
- [x] Protocol coverage: both splits, all scopes, quarterly, per-client; selection stage on selection and old validation only, then one confirmation look.
- [x] Status: done on Kaggle, did not help. Full VN1 worse on all four partitions (+2.39 selection, +3.36 old validation, +1.86 confirmation, +3.55 old test); no variant passed the selection gate. One confirmation look, no design revision.

### E6.2 Drift detection and fallback

- [x] Hypothesis: when a CUSUM on recent signed bias fires for a group, replacing the blend with the median of the last 8 known weeks reduces VN1.
- [x] Changed factor: the fallback switch (CUSUM k and h, three variants pre-registered); compared against control only.
- [x] Protocol coverage: same as E6.1.
- [x] Status: done on Kaggle, did not help. Full VN1 worse on all four partitions (+1.06, +2.30, +0.15, +0.38 pp); no variant passed the selection gate. One confirmation look, no design revision.

### E6.3 Selective VN1-optimal correction

- [x] Hypothesis: correcting only groups with a consistent recent error sign, with a factor minimizing VN1 on the recent known window (default 1), reduces VN1 without the E6.1 MAE increase.
- [x] Changed factor: applying this correction; three variants pre-registered (window and consistency share), chosen on selection only.
- [x] Protocol coverage: both splits, all scopes, quarterly, per-client; one confirmation look.
- [x] Status: done on Kaggle, did not help. Full VN1 worse on all four partitions (+4.38 selection, +4.65 old validation, +0.44 confirmation, +1.23 old test); other 45 clients +1.01 and +1.57 pp on holdouts. Report: [reports/2026-11-29_e6_34_drift.md](../reports/2026-11-29_e6_34_drift.md).

### E6.4 BOCPD on the actual level

- [x] Hypothesis: BOCPD on the actual revenue level detects WH177 and Client 14 regime changes earlier than the E6.2 bias CUSUM.
- [x] Changed factor: Stage A diagnostic; Stage B (scale blend to the post-change level on alarm) only if Stage A detects WH177 or Client 14 in time.
- [x] Protocol coverage: Stage A on selection then holdout; Stage B both splits, all scopes, quarterly.
- [x] Status: done on Kaggle, did not help. Stage A failed on selection (Client 14 has no change, WH177 change at the last origin, untestable); on the holdout V3 detects WH177 in 3 weeks and V2 detects Client 14 in 2 weeks. Stage B (one confirmation-informed design revision, V3): full VN1 -0.01 confirmation, +0.05 old test, +1.34 selection; other 45 +0.13 on confirmation; gate failed. Three confirmation looks in total across E6.3 and E6.4. Report: [reports/2026-11-29_e6_34_drift.md](../reports/2026-11-29_e6_34_drift.md).

### E6.5 Naive forecast instead of the blend for Client 18 and Client 14

- [x] Hypothesis: a trailing mean or median of the last 8 or 13 known weeks beats the blend for Client 18 and Client 14, always or only when the E6.4 BOCPD detector alarms.
- [x] Changed factor: replacing the blend with the naive forecast under the stated rule; 2 rules x 3 naive variants, each pair against the unchanged blend.
- [x] Protocol coverage: both splits, all scopes, quarterly on confirmation; selection and old validation first, then one confirmation look for the chosen variant per rule.
- [x] Status: done on Kaggle, did not help, confirmation-informed. No variant passed the selection gate. R-always N3: target VN1 +0.17 confirmation, +7.64 old test, full VN1 +0.35 confirmation. R-drift N1: target +1.13 confirmation, 0.00 old test (no alarm). Client 14 alone improved under R-always on all four partitions (post-hoc, would need its own pre-registration). One new confirmation look. Report: [reports/2026-11-29_e6_5_naive_on_drift.md](../reports/2026-11-29_e6_5_naive_on_drift.md).

### E6.6 Client 14 dedicated median13

- [x] Hypothesis: for Client 14 only, the median of the last 13 known weekly revenues per series (constant over 13 horizons) lowers VN1 versus the blend.
- [x] Changed factor: forecast source for Client 14 only (blend versus median13); single variant, no tuning; all other series asserted unchanged.
- [x] Protocol coverage: both splits (selection, old validation, confirmation, old test), Client 14 and full VN1, quarterly on selection and confirmation.
- [x] Status: done on Kaggle, did not help, confirmation-informed (idea from the E6.5 confirmation look). Client 14 VN1 improved on all four partitions, but full VN1 worsened on selection (+0.87) and old validation (+0.96), so the pre-registered gate failed. Look 7. Report: [reports/2026-11-29_e6_6_client14_median13.md](../reports/2026-11-29_e6_6_client14_median13.md).

### E7.1 Event-week flag for the global GBM

- [x] Hypothesis: a causal warehouse event-week feature group (4 columns) lets the global GBM forecast the lumpy WH177 and Client 18 events.
- [x] Changed factor: the GBM column list only; control recomputed in the same kernel and reproduced 58.12 (old validation) and 64.05 (selection).
- [x] Protocol coverage: selection (29 origins) and old validation (4 origins) only, plus two leave-one-season-out runs; confirmation and old test were not scored and stay untouched.
- [x] Status: done on Kaggle, did not help. Selection: full VN1 -0.53 pp, Client 18 -0.96 pp, other 45 clients -0.49 pp. Old validation: Client 18 +2.14 pp. Gate failed on G1 (old validation) and G4 (no 2021 Q4: +0.15 pp). Report: [reports/2026-11-29_e7_1_event_week_flag.md](../reports/2026-11-29_e7_1_event_week_flag.md).

### E8.1 Momentum 13/52 feature for the global GBM (Client 22 and Client 30)

- [x] Hypothesis: the global GBM misses level drift that a 13-week versus 52-week level ratio can signal (source: selection-era signal test O2 in `reports/2026-11-29_underfit_top10_analysis.md`).
- [x] Changed factor: one added column `momentum_13_52` in the GBM column list; control recomputed in the same kernel and must reproduce 58.12 (old validation) and 64.05 (selection).
- [x] Protocol coverage: selection (29 origins) and old validation (4 origins) only, plus two leave-one-season-out runs and a leave-one-year-of-origins check; confirmation and old test are not scored and stay untouched.
- [ ] Status: stopped by the user before completion; kernel quyenuit24/vn1-e8-1-momentum-cpu cancelled; not scored. Report: [reports/2026-11-29_e8_1_momentum_feature.md](../reports/2026-11-29_e8_1_momentum_feature.md).

### E9.1 Fresh partial-horizon training rows (final research plan)

- [x] Status: done on Kaggle (selection and old validation only), helped. Leakage test passed, control reproduced (58.12, 64.05). Full VN1 -1.14 pp selection and -0.89 pp old validation, other 45 clients -1.32 / -1.08; G1 to G4 and the mechanism check pass. Confirmation and old test not scored. Report: [reports/2026-11-30_e9_1_fresh_partial_horizon_rows.md](../reports/2026-11-30_e9_1_fresh_partial_horizon_rows.md).

## Completion

- [ ] Each experiment gets its own dated report section with Before and After tables per split, a quarterly table, and a verdict.
- [ ] Commit each completed experiment separately, staging only its files.

## Contamination notice (2026-11-29)

The project owner withdrew the confirmation exception and asked to discard every finding that came from looking at confirmation.
E6.1, E6.2, E6.3, E6.4 Stage B, E6.5 and E6.6 all scored confirmation, and the ideas behind E6.5 and E6.6 came from confirmation looks.
Treat all of them as contaminated: do not use their numbers as evidence and do not design new experiments from them.
E4.1-WF was stopped before completion and its draft files were deleted, because it needed confirmation labels to fit.
Only selection-era evidence (weeks 0 to 130) may drive new designs.
