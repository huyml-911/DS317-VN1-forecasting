# Top 10 Client Feature Follow-Up TODO (2026-11-29)

This TODO records candidate one-factor comparisons from the read-only Top 10 client EDA.
No model experiment has been run.
Every experiment must use the frozen synchronized final-blend source, seed 0, scikit-learn 1.8.0, and per-origin GBM training protocol.
Every experiment must score old 2022 validation and 2023 test plus new selection and confirmation, with unchanged baselines recomputed on the same origins.
Every experiment must report full VN1, trusted Client 0, the target client, other clients, target-quarter MAE/VN1, origin counts, partial-quarter flags, and the warehouse/product diagnostic slices.
The old 2023 test overlaps new confirmation and must be described as a retrospective cross-check.

## Experiment 1: Client 0 quarter-position by assortment context

Hypothesis: target month-in-quarter conditioned on recent warehouse/product revenue mix will help capture the observed December forecast-shape error.
One-factor comparison: add one client-0-conditional target-month-position feature to the global GBM while keeping every existing feature and model setting fixed.
Protocol coverage: old validation, old test, new selection, and new confirmation, with Client 0 scored only where labels are trusted.
Status: hypothesis only; two Q4 observations and the lack of Client 0 selection labels limit confirmation.

## Experiment 2: Client 18 target quarter by lead conditional

Hypothesis: an explicit target-quarter-by-lead feature conditioned on Client 18 warehouse/product context may reflect the matched late-horizon and quarter pattern.
One-factor comparison: add one Client-18-conditional target-quarter-by-lead feature to the global GBM; do not repeat the previously failed warehouse-177-by-lead indicator.
Protocol coverage: old validation, old test, new selection, and new confirmation, with Client 0 and other clients reported as controls.
Status: hypothesis only; quarter and warehouse effects are descriptive and the confirmation windows overlap.

## Experiment 3: Client 21 warehouse identity by lead

Hypothesis: a categorical warehouse identity by lead can represent the stable warehouse-136 error excess that remains after removing the two largest products.
One-factor comparison: add one Client-21-conditional warehouse-by-lead feature to the global GBM.
Protocol coverage: old validation, old test, new selection, and new confirmation, with the same scorer and baseline recomputation.
Status: hypothesis only; warehouse contribution varies substantially by split and must reproduce on both protocols.

## Experiment 4: Client 26 lead by recent trend

Hypothesis: the repeated H1-to-H13 degradation may depend on recent trend differently at longer leads.
One-factor comparison: add one Client-26-conditional horizon-by-existing-trend interaction to the global GBM.
Protocol coverage: old validation, old test, new selection, and new confirmation.
Status: hypothesis only; confirmation bias changes sign eight times, and no warehouse/product concentration supports identity-specific features.

## Experiment 5: Client 42 lead by recent trend

Hypothesis: repeated lead degradation may be reduced by conditioning lead on recent trend for Client 42.
One-factor comparison: add one Client-42-conditional horizon-by-existing-trend interaction to the global GBM.
Protocol coverage: old validation, old test, new selection, and new confirmation.
Status: low-confidence hypothesis because confirmation bias changes sign ten times and 2024Q1 has one origin.

## Clients without an evidence-backed feature addition

Clients 5 and 14 already have broad level, trend, occurrence, price, and hierarchy inputs; current evidence supports investigating conditional forecast behavior or missing operational covariates before adding more history features.
Clients 22 and 41 have no disproportionate warehouse/product contribution in confirmation; keep them as controls unless quarter×lead signal replicates on old test.
Client 38's slight lead degradation and mild dimension concentration are lower priority than candidates for clients 18, 21, 26, and 42.
