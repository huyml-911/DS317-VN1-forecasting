# E13 B1 Safe Scoring TODO

## Scope and cutoff

Score only allowlisted per-origin E13 B1 outputs whose target dates end by 2022-12-26.

Never open origin 118 or later, aggregate output, 2023 target, confirmation, or holdout artifacts.

The registered 29-origin selection split has 28 safe origins after excluding origin 118.

The registered four-origin old validation split has three safe origins: 79, 92, and 105.

## Paired comparisons

1. Compare `before` against B1 variant `R` with seeds 0, 1, and 2 on the same safe origins.

   Hypothesis: B1 routing R can improve full VN1 while preserving performance on the other 45 clients.

   One changed factor: the B1 R forecast replaces the before GBM forecast; blend weights, shared forecasts, scoring, seed, and origin remain paired.

   Coverage: 28/29 selection origins and 3/4 old-validation origins.

2. Report the preregistered R1-R4 quantities only as partial diagnostics.

   Do not call a gate passed because origin 118 is unavailable under the cutoff.

3. Report other-45-client metrics separately.

   Do not publish a standalone Client 0 score because its labels are untrusted for this experiment.

4. Report quarterly MAE, bias, and VN1 with contributing-origin counts and partial-horizon flags.

## Execution status

- [x] Build and verify a bundle containing only origins 66-117 and target dates through 2022-12-26.
- [x] Submit the scorer as Kaggle CPU kernel `quyenuit24/vn1-e13-b1-safe-score-cpu` version 1.
- [x] Retrieve only `safe_results.json` and `safe_results.md` with a file-pattern filter.
- [x] Validate coverage, paired metrics, quarterly metrics, and partial R1-R4 diagnostics.
- [x] Update the report with the safe results and cutoff caveat.
- [x] Commit only task-scoped source, TODO, and report files after final diff review.

Versions 1-7 exposed and fixed mount discovery, scorer import, shape, and group-code checks.

Version 8 completed the bounded scoring job.

The scoring output is intentionally incomplete by protocol because origin 118 was excluded.
