# Legacy GBM vs E9.1 Paired Comparison

Status: paired safe-subset scoring completed, then quarantined as contaminated/non-decision-grade because historical E9.1 report review exposed post-cutoff quarterly metrics.

Hypothesis: adding E9.1 fresh partial-horizon training rows improves the legacy GBM group blend on target weeks through 2022 only.

Single changed factor: training-row eligibility, using the already paired E9.1 control and treated predictions from the same seed-0 Kaggle run.

Protocol: score selection origins 66-117 excluding origin 118 (28/29) and old validation origins 79, 92, and 105 (3/4), with target weeks capped at 2022-12-31.

Environment and provenance: Kaggle CPU kernel `quyenuit24/vn1-e9-1-fresh-rows-cpu`, scikit-learn 1.8.0, seed 0; the E9.1 run records matching control reproduction checks for the registered selection and old-validation aggregates.

Client 0 labels are untrusted at these early origins and are not reported separately; full-panel metrics include Client 0, while other-45 metrics exclude it.

Quarterly reporting uses weekly target dates, actual-revenue-weighted error aggregation within each origin and quarter, and origin-level averaging; quarter coverage under three origins is flagged.

Scored result for reference only: E9.1 reduced full-panel VN1 by 1.19 percentage points on safe selection origins and 1.27 points on the three eligible old-validation origins; other-45 VN1 fell by 1.36 and 1.42 points, respectively.

The old-validation result is partial and cannot satisfy the complete four-origin protocol.

Do not use these scores for gates or model selection; a clean paired rerun is required for decision-grade evidence.
