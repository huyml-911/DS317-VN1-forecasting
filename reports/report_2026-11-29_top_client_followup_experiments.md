# Top-Client Follow-Up Experiment Plan and Readiness Report (2026-11-29)

## Scope and execution status

This report converts the existing diagnosis evidence into independent follow-up plans for Clients 18, 14, 21, and 5.

No model was trained, tuned, or changed, and no forecasts were scored during this task.

No experiment was requested for execution, so no Kaggle job was created or submitted.

## Evidence reviewed

The review used `reports/client_hypotheses_eda/client_specific_hypotheses.md`, `reports/client_hypotheses_eda/hypothesis_validation.md`, `reports/top_contributor_error_diagnosis.md`, `reports/experiment_top_contributor_calibration.md`, `reports/baseline_tron_nhom_hai_cach_chia.md`, `scripts/42_inspect_top_contributor_errors.py`, `scripts/39_top_contributor_calibration.py`, `scripts/31_baseline_tron_nhom.py`, and the synchronized baseline bundle and archived forecasts.

The baseline report defines 4 old 2022 validation origins, 4 old 2023 test origins, 29 new selection origins, and 22 new confirmation origins.

The local baseline archive contains 57 forecast files, and its completed metadata records seed 0, scikit-learn 1.8.0, both old split groups, and both new split groups.

The baseline report states that each archived origin file contains component forecasts, actuals, a valid-cell mask, and Client 0 trust flags, so the available local evidence supports scoring both protocols when running an authorized experiment.

The prescribed comparison baseline is the synchronized `results/goi_demo_VN1.zip` source, seed 0, scikit-learn 1.8.0, and the per-origin GBM training protocol documented in `reports/baseline_tron_nhom_hai_cach_chia.md`.

The published 52.14% score is only a reproduction check; every future paired comparison must recompute its baseline from the same forecasts, labels, origins, scorer, and environment as its variant.

## Independent client decisions

### Client 18

The matched-target diagnosis found Client 18 VN1 of 82.91% at H1-H4 and 135.12% at H10-H13.

Warehouse 177 has H10-H13 VN1 of 161.5% with +51.8% bias, compared with 105.4% and -3.1% bias in other warehouses.

Dormant series contributed less than 1% of absolute error, so the follow-up must not special-handle dormant series.

Plan a single horizon-aware calibration restricted to Client 18 warehouse 177 and compare it with the unchanged blend.

Choose the calibration parameterization using only the relevant selection partition, freeze it before confirmation, and report the old protocol as a separate historical paired evaluation.

### Client 14

Actual-zero cells account for 47.3% of confirmation absolute error, while underforecasting on positive actual cells has -39.3% signed bias.

The zero-cell error share is 30.7% on old validation, 44.5% on old test, 28.0% on new selection, and 47.3% on new confirmation, so both error mechanisms matter across protocols.

First compare an occurrence-stage correction with the unchanged baseline while keeping positive-size forecasts fixed.

Only after reporting that stage, run a separate sequential pair for positive-magnitude calibration, holding the occurrence-stage decision fixed and changing only the magnitude factor.

Report the stages separately and do not describe a combined result as evidence for either factor alone.

### Client 21

Warehouse 136 accounts for 22.7% of confirmation absolute error against 9.1% of revenue and remains disproportionate after excluding the two largest products.

The apparent age effect shifts between selection and confirmation, so age-based routing is not supported.

Plan one calibration restricted to warehouse 136 and compare it with the unchanged blend.

Do not add age routing to this follow-up.

### Client 5

Positive actual cells account for 91.7% of confirmation error, and underforecasting appears across growth, stable, and declining series and across warehouses.

The growth group is not disproportionately responsible for error, and prior scalar calibration barely changed full VN1 while worsening old-test full VN1 slightly.

Keep Client 5 unchanged as a negative/control case, with no zero-cell or growth-targeted intervention and no repeated scalar calibration.

Reconsider only if later local evidence identifies a distinct, pre-stated one-factor intervention.

## Required protocol and reporting for any later experiment

For the old protocol, report 4 origins in 2022 validation and 4 origins in 2023 test.

For the new protocol, report 29 selection origins and 22 confirmation origins.

Use each validation or selection partition only for fitting or selecting its corresponding treatment, and report confirmation/test as held-out results; identify fit-set metrics as in-sample.

For every split, report full VN1, the target client VN1, Client 0 when trusted, and the other 45 clients.

Client 0 must be marked unavailable where labels are untrusted; the baseline metadata indicates 3 trusted old-test origins and 18 trusted new-confirmation origins.

Recompute both `Before` and `After` from the same data, forecast archive, origins, scorer, environment, seed, and protocol.

Each paired comparison may change exactly one factor, stated before execution; Client 14 occurrence and positive-magnitude stages are separate sequential pairs.

For weekly forecasts that map to dates, assign each target week to its calendar quarter, aggregate errors within each origin-quarter using actual-revenue weights, calculate quarterly VN1 as MAE plus the absolute signed bias, then average origin-quarter scores.

Report MAE, VN1, and contributing-origin counts by target quarter, flag quarters with fewer than three origins, and identify partial horizons that cross quarter boundaries.

If forecasts or labels are missing for either protocol, state the exact missing input and do not call the experiment complete.

For final-group-blend comparisons, follow the synchronized bundle and per-origin GBM requirements stated above, and treat 52.14% only as a reproduction check.

## Kaggle readiness

The Kaggle CLI is installed locally as version 2.2.5, and an authenticated read-only kernel listing succeeded; the access token was not displayed.

Existing private kernel metadata shows the repository's prior source and forecast inputs.

No job was submitted because this task requests plans and a report only, and the Client 14 occurrence-stage rule still needs a pre-registered executable specification.

The local archived data, labels, valid masks, and forecasts cover the required 57 origins, but the Client 14 occurrence-stage implementation remains a plan rather than an executable, pre-registered treatment specification.

Accordingly, no experiment is reported as run or complete, and no Kaggle job ID exists.

## Conclusion

The evidence supports distinct follow-ups for Clients 18, 14, and 21, while Client 5 remains an unchanged negative/control case.

The old and new scoring protocols are represented in the local frozen forecast archive, but this planning task does not authorize execution.

The Client 14 occurrence-stage method must be specified before any later job is prepared, and all results must retain the split, client, and quarter reporting requirements above.
