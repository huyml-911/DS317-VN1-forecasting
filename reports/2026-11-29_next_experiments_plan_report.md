# Next Experiments Plan (2026-11-29)

Companion checklist: [todos/2026-11-29_next_experiments_plan.md](../todos/2026-11-29_next_experiments_plan.md).

## Scope

This is a planning document.
No experiment, training job, or data change was made while writing it.
Phase 1 (E1.1 to E1.3) was later completed read-only; its statuses below point to the Phase 1 report.

## Strategy

Keep one global GBM backbone inside the final group blend (`results/goi_demo_VN1.zip`, seed 0, scikit-learn 1.8.0, per-origin GBM protocol in `reports/baseline_tron_nhom_hai_cach_chia.md`).
Do not pursue custom losses, because earlier work showed a loss change only shifts bias, cannot beat Poisson, and the bias flips sign on test (`reports/thi_nghiem_client0_age_loss.md`).
Do not build fully independent per-client models, because they overfit (`reports/thi_nghiem_client0_dedicated.md`, Selective Learning and flat-history results).
Treat Client 18 warehouse 177 (WH177) as a separate sub-problem and prioritise Client 14 and the other Client 18 warehouses, where gains are more plausible.

## Baseline reference

| Partition | Origins | Full VN1 | Full signed bias | Client 0 | Other 45 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old validation 2022 | 4 | 58.12% | -5.65% | Not trusted | 60.35% |
| Old test 2023 | 4 | 52.14% | +0.48% | 50.19% (3 origins) | 52.89% |
| New selection | 29 | 64.05% | -8.17% | Not trusted | 64.94% |
| New confirmation | 22 | 50.47% | -0.71% | 55.92% (18 origins) | 50.92% |

Sources: `reports/baseline_tron_nhom_hai_cach_chia.md` and `reports/report_2026-11-29_top_client_followup_experiments.md`.

## Findings from earlier work that reshape the plan

### F1. Every WH177 correction failed, for the same reason

| Approach | Held-out result | Source |
| --- | --- | --- |
| Client 18 client-wide scalar (1.08 on both fits) | Client 18 VN1 +10.26 pp old test, +11.55 pp confirmation | `reports/experiment_top_contributor_calibration.md` |
| WH177 horizon-bucket scalars (1.05 to 1.12) | Client 18 VN1 +7.24 pp old test, +6.33 pp confirmation | `reports/report_2026-11-29_top_client_followup_experiments.md` |
| WH177 Ridge residual correction | Client 18 VN1 +16.59 pp old test, +16.81 pp confirmation | `reports/report_2026-11-29_client18_kaggle_experiments.md` |
| WH177 by horizon feature in the direct learner | Client 18 VN1 +0.76 pp old test, -0.24 pp confirmation; full VN1 worse on both | `reports/report_2026-11-29_client18_wh177_horizon_feature.md` |

Known: Client 18 signed bias is -16.24% on old validation and -17.46% on new selection, but +14.76% on old test and +16.62% on new confirmation (`reports/experiment_top_contributor_calibration.md`).
Known: WH177 H10-H13 confirmation bias is +51.8%, while the other warehouses are at -3.1% (`reports/client_hypotheses_eda/hypothesis_validation.md`).
Inferred: every method that learns a correction from 2022 fit origins learns "push up", while 2023 needs "push down", so WH177 appears to have a regime shift between the fit and holdout years.
Consequence: no new WH177 scalar, residual, or WH177 feature variant is planned; E1.1 first decides whether WH177 is forecastable, and E2.4 is a direction-free fallback.

### F2. The pooled direct learner helps Client 18 but not full VN1

It lowered Client 18 VN1 by 2.63 pp (old test) and 1.18 pp (confirmation), but full VN1 rose by 0.26 pp and 0.10 pp (`reports/report_2026-11-29_client18_kaggle_experiments.md`).
Its effect was never split by WH177 versus the other warehouses, which motivates E3.3.

### F3. Client 14 scalar shrinkage is already done

The scalar 0.75 (old) and 0.84 (new) lowered Client 14 VN1 by 12.34 pp and 16.94 pp on the holdouts, but full VN1 gained only 0.34 pp and 0.04 pp and worsened by 0.75 pp on the selection fit set (`reports/experiment_top_contributor_calibration.md`).
The new-split occurrence threshold and positive-magnitude scale helped Client 14 on confirmation, but the old-split threshold failed (+22.99 pp Client 14 VN1) (`reports/report_2026-11-29_top_client_followup_experiments.md`).
Consequence: E2.3 shrinks toward a pre-origin level instead of toward zero, and gates on fit-set full VN1.

### F4. Chronos-2 alone beats the blend for Clients 14 and 18

On confirmation, Chronos-2 alone scored 122.7% versus the blend's 136.2% for Client 14, and 96.4% versus 101.9% for Client 18 (`reports/top_contributor_error_diagnosis.md`).
This was observed on confirmation, so it is a hypothesis only; E3.1 and E3.2 fit weights on fit origins.

### F5. Client 14 has a single warehouse

All Client 14 revenue and error is in WH198, and the largest product holds about 2.7% of absolute error (`reports/report_2026-11-29_top10_frozen_error_diagnostics.md`, `reports/top_contributor_error_diagnosis.md`).
Consequence: the planned "Client 14 warehouse history" ablation in `todos/todo_2026-11-29_top10_feature_ablation.md` is dropped, because a warehouse feature has no contrast inside Client 14.

### F6. Full VN1 is not additive over clients

Full VN1 adds the absolute value of the pooled signed bias, so a client change that removes its own bias can raise full VN1 when that bias was offsetting other clients.
Example: the direct learner improved Client 18 but raised full VN1 on both holdouts (F2), and the Client 14 scalar pushed selection full bias from -8.17% to -9.68% (F3).
Consequence: every report shows full signed bias next to full VN1, and every gate checks full VN1 directly.

### F7. Client 21 WH136 scalar already passed both holdouts

Full VN1 fell 0.15 pp (old test) and 0.10 pp (confirmation), and Client 21 VN1 fell 1.19 pp and 2.86 pp (`reports/report_2026-11-29_top_client_followup_experiments.md`).
It is a promotion candidate, so Phase 5 does not re-run it.

### F8. Client 0 cannot follow the standard fit protocol

Client 0 labels are trusted only from origin 138, after a flat period from 2020-07-06 to 2022-08-22 (`reports/eda_client0_chia_moi/bao_cao_client0.md`).
Old validation and new selection have no trusted Client 0 labels (`reports/baseline_tron_nhom_hai_cach_chia.md`).
Client 0 confirmation bias reverses sign several times (`reports/report_2026-11-29_top10_frozen_error_diagnostics.md`), which argues against one constant level.
Two-tier routing on the blend already lowered Client 0 VN1 by 0.59 pp but raised full VN1 by 0.03 pp (`reports/thi_nghiem_tron_nhom_routing_client0.md`).

### F9. Client 8 is negligible on prior evidence

Client 8 holds about 0.04% of confirmation revenue, Client 46 about 0.74%, and Client 21 about 3.19% (`reports/ty_trong_doanh_thu_theo_client.md`).
Inferred from revenue share times client MAE over full MAE (`reports/sota_mae_vn1_theo_client.md`): about 0.05% of absolute error for Client 8, about 1.1% for Client 46, and about 4.2% for Client 21.
These are approximations from origin-mean metrics; E5.1 measures them directly.

## Shared evaluation protocol

Old split: fit on 2022 validation origins 79, 92, 105, 118 and hold out 2023 test origins 131, 144, 157, 170.
New split: fit on 29 selection origins and hold out 22 confirmation origins.
Each split reports full VN1, trusted Client 0, the other 45 clients, the target client, and the treatment scope.
Client 18 experiments also report Client 18 excluding WH177 and WH177 alone.
Quarterly MAE and VN1 are computed by target calendar quarter, aggregated within origin and quarter with actual-revenue weights, then averaged over origins, with origin counts, a fewer-than-three flag, and partial-horizon counts.
`Before` is recomputed in the same Kaggle CPU run, environment, and seed as `After`.
Old test overlaps new confirmation, so both are retrospective checks.

Gate G: target-scope VN1 improves on both holdouts, full VN1 does not rise on either holdout, the other 45 clients do not worsen by more than 0.10 pp, and no target quarter with at least three origins worsens by more than 5 pp.
Gate G3 (Phase 3): G plus improvement of target-scope VN1 on the 29 selection origins under out-of-fold fitting.

## Experiments

### E1.1 WH177 forecastability (Phase 1, read-only)

**Hypothesis.** The WH177 2023 overforecast follows a regime shift that no pre-origin signal anticipated.
**Rationale.** F1 shows that all fitted corrections point the wrong way on holdouts.
**Changed factor.** None; read-only analysis.
**Method.** Test whether lags, level trend, active-series count, inter-peak gaps, or product-group mix anticipate the 2022 to 2023 bias flip, and compare saved blend error with pre-origin level forecasts (median13, mean13, seasonal level) on all four partitions.
**Decision.** "Forecastable" only if a signal beats chance on selection and replicates on old validation; otherwise use the E2.4 fallback.
**Status.** Done (read-only, tested): noise beyond a level, unlocks E2.4 ([2026-11-29_phase1_signal_eda.md](2026-11-29_phase1_signal_eda.md)).

### E1.2 Client 18 non-WH177 leading signals (Phase 1, read-only)

**Hypothesis.** The other Client 18 warehouses have lag, order-cycle, or product-group signals the GBM does not use.
**Rationale.** They carry about 29% of Client 18 revenue with near-zero long-lead bias, so they look more forecastable than WH177.
**Changed factor.** None; read-only analysis.
**Decision.** Go to E2.2 only if a signal shows on selection and replicates on old validation.
**Status.** Done (read-only, tested): `weeks_since_peak` passes, unlocks E2.2 ([2026-11-29_phase1_signal_eda.md](2026-11-29_phase1_signal_eda.md)).

### E1.3 Client 14 leading signals (Phase 1, read-only)

**Hypothesis.** Client 14 jumps follow an order cycle or product-group co-movement that existing lag and zero-run features miss.
**Rationale.** Client 14 error is already about 132% at H1 and spread across 286 products, so a missing timing signal is more plausible than a level problem (F5).
**Changed factor.** None; read-only analysis.
**Decision.** Go to E2.1 if a signal exists, otherwise go to E2.3.
**Status.** Done (read-only, tested): no signal, unlocks E2.3; E2.1 stays blocked ([2026-11-29_phase1_signal_eda.md](2026-11-29_phase1_signal_eda.md)).

### E2.1 Client 14 order-cycle feature in the global GBM (Phase 2)

**Hypothesis.** One predeclared feature family from E1.3 reduces Client 14 error without harming other clients.
**Changed factor.** Add exactly that feature family to the global GBM.
**Control.** Same-run final group blend with the unchanged GBM.
**Gate.** G.
**Status.** Blocked: E1.3 found no signal.

### E2.2 Client 18 non-WH177 feature in the global GBM (Phase 2)

**Hypothesis.** One predeclared feature family from E1.2 reduces error in the non-WH177 warehouses.
**Changed factor.** Add exactly that feature family to the global GBM.
**Control.** Same-run final group blend with the unchanged GBM.
**Gate.** G on Client 18 excluding WH177, with WH177 not worse by more than 2 pp.
**Status.** Planned, unlocked by E1.2 (feature family: weeks since last history peak).

### E2.3 Client 14 shrinkage toward a pre-origin level (Phase 2 fallback)

**Hypothesis.** Blending toward the pre-origin median13 level beats the scalar shrink of F3, because it shrinks toward history rather than toward zero.
**Changed factor.** Client 14 forecast becomes `lambda * blend + (1 - lambda) * median13`, with lambda fit on fit origins over 0.00 to 1.00 in steps of 0.05.
**Control.** Unchanged final group blend.
**Gate.** G, plus full VN1 must not worsen on the fit set.
**Status.** Planned, unlocked by E1.3.

### E2.4 WH177 robust fallback (Phase 2 fallback)

**Hypothesis.** If WH177 is not forecastable, pulling it toward a robust pre-origin median removes the worst overforecast cells without learning a direction from 2022 residuals.
**Changed factor.** WH177 forecast becomes `lambda * blend + (1 - lambda) * median13`, with lambda fit on fit origins; other warehouses unchanged.
**Control.** Unchanged final group blend.
**Gate.** G on WH177 scope and full VN1; stop if old and new fits pick lambda on opposite sides of 1.
**Status.** Planned, unlocked by E1.1.

### E3.1 Client 14 client-specific blend weights (Phase 3)

**Hypothesis.** Client-specific blend weights fit on fit origins transfer to holdouts (F4).
**Changed factor.** Blend weights for Client 14 only, simplex grid step 0.05, ties toward group weights.
**Control.** Unchanged group weights.
**Gate.** G3.
**Status.** Planned.

### E3.2 Client 18 non-WH177 client-specific blend weights (Phase 3)

**Hypothesis.** Weights fit only on non-WH177 series avoid the WH177 regime flip and transfer (F1, F4).
**Changed factor.** Blend weights for Client 18 non-WH177 series only; WH177 unchanged.
**Control.** Unchanged group weights.
**Gate.** G3 on Client 18 excluding WH177.
**Status.** Planned.

### E3.3 Client 18 direct learner restricted to non-WH177 warehouses (Phase 3)

**Hypothesis.** The direct learner's Client 18 gain (F2) comes from non-WH177 warehouses, and isolating WH177 keeps the gain without the full VN1 loss.
**Changed factor.** Pair A applies the existing learner only to non-WH177 series; Pair B, run only if Pair A passes, also removes WH177 rows from its training set.
**Control.** Pair A against the unchanged blend; Pair B against Pair A.
**Gate.** G3 per pair.
**Status.** Planned.

### E4.0 Client 0 label-trust audit (Phase 4, read-only)

**Hypothesis.** Labels are trustworthy from origin 138 and enough trusted origins exist for a level calibration.
**Changed factor.** None; read-only analysis.
**Decision.** E4.1 runs only if trust is confirmed and at least eight trusted fit origins exist.
**Status.** Done (read-only), see `reports/2026-11-29_e4_0_client0_label_trust.md`.
**Result.** The flat period ends at week 112 (2022-08-29) and 138 equals 112 + 26 (not holdout-derived).
Pre-registered trust was not confirmed (T1 literal contiguity and T4 series-entry burst failed).
Trusted origins under the primary rule: selection 0, old validation 0, confirmation 18, old test 3; gate failed.

### E4.1 Client 0 level calibration (Phase 4)

**Hypothesis.** A level adjustment reduces Client 0 bias-type error.
**Changed factor.** One Client 0 level scalar, fit only on strictly earlier trusted origins.
**Control.** Unchanged final group blend.
**Coverage gap.** Old validation and new selection have no trusted Client 0 labels (F8), so this cannot follow the standard fit protocol and must not be called complete under it.
**Status.** Stays blocked after E4.0: 0 trusted selection fit origins under the primary rule (at most 4 under the most lenient), 8 required.
**Alternative.** A non-standard, confirmation-informed walk-forward (E4.1-WF, evaluated from origin 146, 14 origins) is possible but cannot pass G and is not scheduled.

### E5.1 Clients 21, 8, 46 contribution check (Phase 5, read-only)

**Hypothesis.** Only Client 21 contributes enough error to justify a new experiment (F7, F9).
**Changed factor.** None; read-only analysis of absolute-error share, signed-bias contribution, and full VN1 if the client were perfect, on all four partitions.
**Decision.** Open an experiment only for a client with at least 1% of full absolute error on both holdouts.
**Status.** Planned.

### E6.1 Adaptive bias correction (Phase 6)

**Hypothesis.** A per-group multiplicative correction from recently realised bias reduces VN1 under drift.
**Changed factor.** Applying the correction; three pre-registered variants, chosen on selection only.
**Control.** Unchanged final group blend.
**Status.** Done on Kaggle, did not help: full VN1 worse on all four partitions and no variant passed the selection gate.
**Details.** [2026-11-29_e6_drift_adaptation.md](2026-11-29_e6_drift_adaptation.md).

### E6.2 Drift detection and fallback (Phase 6)

**Hypothesis.** A CUSUM alarm on recent signed bias, followed by a median-of-last-8-weeks fallback, reduces VN1.
**Changed factor.** The fallback switch; three pre-registered variants; compared against the control blend only.
**Control.** Unchanged final group blend.
**Status.** Done on Kaggle, did not help: full VN1 worse on all four partitions and no variant passed the selection gate.
**Details.** [2026-11-29_e6_drift_adaptation.md](2026-11-29_e6_drift_adaptation.md).

### E6.3 Selective VN1-optimal correction (Phase 6)

**Hypothesis.** Correcting only groups whose recent errors share a sign, with a factor that minimizes VN1 on the recent known window, reduces VN1 without the E6.1 MAE increase.
**Changed factor.** Applying this correction; three pre-registered variants, chosen on selection only.
**Control.** Unchanged final group blend.
**Status.** Done on Kaggle, did not help: full VN1 worse on all four partitions and no variant passed the selection gate.
**Details.** [2026-11-29_e6_34_drift.md](2026-11-29_e6_34_drift.md).

### E6.4 BOCPD on the actual level (Phase 6)

**Hypothesis.** Bayesian online changepoint detection on the actual level detects WH177 and Client 14 regime changes earlier than the E6.2 CUSUM.
**Changed factor.** Stage A diagnostic, then (conditional) the fallback switch that scales the blend to the post-change level.
**Control.** Unchanged final group blend.
**Status.** Done on Kaggle, did not help: Stage A failed on selection, detected on the holdout (WH177 in 3 weeks, Client 14 in 2 weeks), and the confirmation-informed Stage B revision did not improve full VN1 or the target scopes.
**Details.** [2026-11-29_e6_34_drift.md](2026-11-29_e6_34_drift.md).

### E6.5 Naive forecast instead of the blend for Client 18 and Client 14 (Phase 6)

**Hypothesis.** Replacing the blend by a trailing mean or median of the last 8 or 13 known weeks for Client 18 and Client 14 (always, or only when the E6.4 BOCPD detector alarms) lowers MAE and VN1 on the confirmation origins.
**Changed factor.** Replacing the blend forecast by the naive forecast under the stated rule; two rules and three naive variants, each pair compared against the unchanged blend.
**Control.** Unchanged final group blend.
**Status.** Done on Kaggle, did not help, confirmation-informed: no variant passed the selection gate; R-always N3 left target VN1 flat on confirmation (+0.17) and worse on old test (+7.64) with full VN1 +0.35 on confirmation; R-drift N1 was worse on confirmation (+1.13) and unchanged on old test because the detector never fired. Client 14 alone improved under R-always on all four partitions (post-hoc observation, not a gate result).
**Details.** [2026-11-29_e6_5_naive_on_drift.md](2026-11-29_e6_5_naive_on_drift.md).

### E6.6 Client 14 dedicated median13 (Phase 6)

**Hypothesis.** For Client 14 only, the median of the last 13 known weekly revenues per series (constant over 13 horizons) lowers VN1 versus the blend.
**Changed factor.** Forecast source for Client 14 only; single variant, no tuning; all other series asserted unchanged.
**Control.** Unchanged final group blend.
**Status.** Done on Kaggle, did not help, confirmation-informed (idea from the E6.5 confirmation look, so confirmation and old test are not independent evidence). Client 14 VN1 improved on all four partitions, but full VN1 worsened on selection (+0.87) and old validation (+0.96) because the shift of Client 14 bias to negative adds to an already negative full bias; the pre-registered gate failed. Confirmation look 7.
**Details.** [2026-11-29_e6_6_client14_median13.md](2026-11-29_e6_6_client14_median13.md).

### E7.1 Event-week flag for the global GBM (Phase 7)

**Changed factor.** Adding four causal warehouse event-week features to the global GBM column list; control recomputed in the same kernel.
**Control.** Final group blend with the unchanged GBM; reproduced 58.12 (old validation) and 64.05 (selection).
**Status.** Done on Kaggle, did not help. Selection: full VN1 -0.53 pp, Client 18 -0.96 pp, other 45 clients -0.49 pp. Old validation: Client 18 +2.14 pp, full VN1 -0.17 pp. Gate failed on G1 (old validation) and on G4 (without 2021 Q4 the Client 18 delta is +0.15 pp). Confirmation and old test were not scored and remain untouched.
**Details.** [2026-11-29_e7_1_event_week_flag.md](2026-11-29_e7_1_event_week_flag.md).

### E8.1 Momentum 13/52 feature for the global GBM (Phase 8)

**Changed factor.** Adding one column, `momentum_13_52` (log1p of the clipped ratio of the 13-week to the 52-week mean revenue), to the global GBM column list; target scope Client 22 and Client 30.
**Control.** Final group blend with the unchanged GBM, recomputed in the same kernel; must reproduce 58.12 (old validation) and 64.05 (selection).
**Status.** stopped by the user before completion; kernel quyenuit24/vn1-e8-1-momentum-cpu cancelled; not scored. The pre-registration had predicted a near-zero effect (redundant with `m52`, `trend_13_52` and `client_mom_13_52`). Confirmation and old test were not scored and remain untouched.
**Details.** [2026-11-29_e8_1_momentum_feature.md](2026-11-29_e8_1_momentum_feature.md).

### E9.1 Fresh partial-horizon training rows (final research plan)

**Changed factor.** Training-row eligibility: origins extended to o - 1 with only the horizons whose labels are observed before the origin.
**Control.** Final group blend recomputed in the same kernel; reproduced 58.12 (old validation) and 64.05 (selection).
**Status.** Done on Kaggle (selection and old validation only), helped. Leakage test passed. Full VN1 -1.14 pp on selection and -0.89 pp on old validation; other 45 clients -1.32 / -1.08; G1 to G4 and the mechanism check pass. Confirmation and old test not scored.
**Details.** [2026-11-30_e9_1_fresh_partial_horizon_rows.md](2026-11-30_e9_1_fresh_partial_horizon_rows.md).

## Execution order

1. E1.1, E1.2, E1.3, E4.0, and E5.1 (read-only, independent).
2. E3.1 and E3.2 (no dependency on Phase 1).
3. E2.1 or E2.3, E2.2, and E2.4, according to the Phase 1 decisions.
4. E3.3 Pair A, then Pair B.
5. E4.1 only if unblocked.

Clients 38, 41, 22, 42, 5, and 26 are near their ceiling and stay as unchanged guardrails.

## Contamination notice (2026-11-29)

The project owner withdrew the confirmation exception.
E6.1 to E6.6 and the first Phase 1 run looked at confirmation and are marked contaminated.
Their reports stay in the repository as a record of what was run, not as evidence.
E4.1-WF was stopped and its drafts deleted.

## E9 series status (2026-11-30)

E9.0 is done as a read-only diagnostic.
E9.1 (fresh partial-horizon rows) helped on selection and old validation and passed G1 to G4; confirmation and old test are not scored yet.
E9.3 (min_samples_leaf 400) did not help and failed its mechanism check.
E9.4 (recency-decay weight) did not help because G4 failed; its gain comes from the 2021 origins only.
E10 (XGBoost GPU engine and time-split tuning) is added to the final plan as conditional and is deferred after E9.3.
Details are in todos/2026-11-30_final_research_plan.md and the per-experiment reports.
E9.2 (global hurdle component) did not help: G1 failed on old validation, G4, G6 and the zero-cell mechanism check also failed.
E9.11 (dense recent training origins, an extension of E9.1) is pre-registered and running on Kaggle; see reports/2026-11-30_e9_11_fresh_rows_extension.md.
E11 (deep learning ladder on the train side with a fair design, plus a direct versus recursive LSTM rung) is pre-registered; see reports/2026-11-30_dl_v2_gpu_rerun.md.
E9.11 (dense recent training origins) did not help: G4 failed on the 2021-origin subset.
E11 (deep learning v2 ladder on GPU) did not help: the best DL rung stays 10 to 18 pp above the blend; phase B is not recommended.
E9.8-POP (Client 18 population-restricted branch) did not help: Client 18 VN1 rose by about 4.6 pp on both train protocols and nearly every quarterly and gate check failed.
E9.1 seed robustness: seed-stable by the frozen rule, mean full VN1 gain about 0.8 pp on selection and on old validation.
E12-TL (Client 0 trusted-label branch): train-side stop criteria passed; full VN1 unchanged on train, Client 0 improved descriptively; goes to stage F as an exploratory pair.
E13 (XGBoost engine, Bayesian tuning and blend tuning ladder, E9.1 on throughout) is pre-registered and supersedes E10; see reports/2026-12-01_xgb_blend_tuning_protocol.md.
