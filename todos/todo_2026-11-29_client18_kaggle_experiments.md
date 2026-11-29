# Client 18 Kaggle Experiments (2026-11-29)

## Shared protocol

- Use the synchronized source bundle `quyenuit24/vn1-final-baseline-source-20261128` and saved per-origin predictions from `quyenuit24/vn1-final-group-baseline-both-splits`.
- Require seed 0, scikit-learn 1.8.0, the official blend weights, saved prediction arrays, valid-label masks, and the same scoring implementation for Before and After.
- Evaluate the old split (2022 validation origins 79, 92, 105, 118; 2023 test origins 131, 144, 157, 170) and the new split (29 selection origins; 22 confirmation origins).
- Report full VN1, Client 18 VN1, trusted Client 0 VN1, other-45-client VN1, and treatment-scope VN1 when applicable.
- Report quarterly MAE/VN1, contributing origins, low-count flags, and partial-horizon counts.
- Keep Client 0 unavailable before origin 138 because those labels are not trusted.
- The old 2023 test origins overlap new confirmation; describe both as retrospective checks, not independent replications.

## Experiment 1: Shrunk horizon-aware residual correction for warehouse 177

- **Hypothesis:** A regularized model of out-of-fold baseline residuals can correct Client 18 warehouse 177's long-horizon bias better than fixed horizon multipliers.
- **One-factor pair:** Official group blend versus the same blend with only Client 18 warehouse 177 forecasts adjusted.
- **Correction:** Ridge residual correction with fixed alpha 10, horizon, target-week seasonality, baseline-to-history scale, recent zero rate, and recent level features; residuals are normalized by the preceding 13-week scale and clipped to [-5, 5].
- **Fit protocol:** Fit separately using old 2022 validation origins and new 29 selection origins; score the corresponding old 2023 test and new 22 confirmation. Fit-origin scores are selection diagnostics, not independent estimates.
- **Leakage control:** Baseline forecast residuals are generated at their own historical origins. For each held-out protocol, the latest fit origin's 13-week target window ends before the first held-out origin.
- **Status:** Implemented and locally dry-run against the synchronized bundle and all 57 official forecast files. Kaggle submission and result status are recorded in the report.

## Experiment 2: Pooled direct multi-horizon Client 18 learner

- **Hypothesis:** A low-complexity pooled Client 18 learner, conditioned on horizon and a 13-week observed window, can improve Client 18 predictions while sharing information across its warehouse-product series.
- **One-factor pair:** Official group blend versus the same blend with only Client 18 forecasts replaced by the direct learner.
- **Learner:** HistGradientBoostingRegressor with Poisson loss, 250 iterations, learning rate 0.07, 63 leaves, minimum leaf size 100, L2=1, and seed 0. Train on origin-safe historical series windows sampled every three weeks with one row per series and horizon; normalize targets by the preceding 13-week mean, cap the target ratio at 30, and weight rows by square-root scale.
- **Fit protocol:** Refit at each scored origin using only historical targets available before that origin. Score the same old and new origins as Experiment 1.
- **Leakage control:** Every feature uses only the 13 observed weeks before its pseudo-origin; training rows are excluded if their target week is not earlier than the scored origin. No confirmation labels are used for fitting or tuning.
- **Status:** Implemented and locally smoke-tested at origin 66 against the synchronized bundle and all 57 official forecast files. Kaggle submission and result status are recorded in the report.

## Run status

- [x] Verify Python and scikit-learn environment expectations from the official baseline metadata.
- [x] Verify local source bundle contents, official data-member hashes, all 57 baseline forecasts, and baseline score reproduction.
- [x] Build and validate two separate CPU-only kernel bundles.
- [x] Submit both Kaggle kernels and record slugs, URLs, and status.
- [ ] Pull completed outputs and write before/after and quarterly results.

Current execution: version 1 of both kernels stopped before measurement because the default Kaggle CPU image had scikit-learn 1.6.1.
Version 2 installed the official scikit-learn 1.8.0 cp313 manylinux wheel offline, then stopped before measurement because Kaggle mounted the source as extracted files instead of `bundle.zip`.
Version 5 selects only the synchronized source dataset parquet and repacks only the synchronized parquet, blend weights, and model metadata before hash checks.
Both version 5 kernels use code dataset version 5 and were submitted successfully.
Both are currently RUNNING; no scores are available yet. Versions 3 and 4 logs were pulled and showed that the previous loader still selected both source and baseline-notebook parquet files. The upload was corrected by running the Kaggle CLI from the dataset directory; version 5 contains the verified source-only selection.





## Final status

- [x] Pull and validate both completed Kaggle CPU outputs.
- [x] Confirm status `complete`, seed 0, scikit-learn 1.8.0, and baseline reproduction on both split protocols.
- [x] Report paired before/after metrics for full VN1, Client 18, trusted Client 0, and other 45 clients.
- [x] Report quarterly Client 18 VN1 and contributing-origin counts.
- [x] Record the direct learner as a Client 18 candidate only; reject the residual correction.

Results and decisions are in `reports/report_2026-11-29_client18_kaggle_experiments.md`.
