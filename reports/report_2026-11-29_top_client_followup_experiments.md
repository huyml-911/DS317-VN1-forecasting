# Top-Client Independent Follow-Up Experiments (2026-11-29)

## Execution and verification

Kaggle kernel `quyenuit24/vn1-top-client-independent-follow-up-20261129` completed successfully.
The final output was downloaded to `kaggle_top_client_followup/pulled-complete/`.
The machine-readable results are in `top_client_followup/results.json` and quarterly metrics are in `top_client_followup/quarter_metrics.csv`.
The kernel log is `vn1-top-client-independent-follow-up-20261129.log`.
The first three kernel versions failed during input discovery or pandas column access; version 4 completed after the corrections.
The result JSON reports 10 arms: five independent treatments under each split protocol.
The job verified 57 forecast origins, 15,053 series, a 13-week horizon, seed 0, and scikit-learn 1.8.0.
Baseline reproduction was 52.14% on the old 2023 test set and 50.47% on the new confirmation set.
Both scores were recomputed from the same saved forecasts for each Before/After pair.

## Evaluation protocol

The old protocol fits on four 2022 validation origins and evaluates on four 2023 test origins.
The new protocol fits on 29 selection origins and evaluates on 22 confirmation origins.
Fit-set metrics are not held-out evidence.
The old test and new confirmation periods overlap, so these results are retrospective rather than independent future holdouts.
Client 0 metrics are reported only on trusted origins; the runner uses origins 138 onward.
All treatments are isolated by client and do not change any other client forecasts.

## Fitted treatment settings

Client 18 uses warehouse 177 horizon-bucket scales H1-H4/H5-H9/H10-H13 of 1.12/1.05/1.05 when fit on the old validation set and 1.06/1.05/1.06 when fit on the new selection set.
Client 14 occurrence thresholds are 2,688.55 for the old fit and 469.23 for the new fit.
The subsequent Client 14 positive-magnitude scales are 0.65 and 0.82, respectively, with occurrence decisions frozen.
Client 21 warehouse 136 scales are 0.16 for the old fit and 0.14 for the new fit.
Client 5 uses the identity treatment as a negative control.

## Held-out results

Each table compares the matched baseline and treatment fitted under the corresponding split protocol.
A positive VN1 change means the treatment worsened the score.

### Client 18 - warehouse 177 horizon buckets

| Metric | Before | After |
| --- | ---: | ---: |
| Old test 2023 - Full VN1 | 52.14% | 52.75% |
| Old test 2023 - Target-client VN1 | 126.82% | 137.43% |
| Old test 2023 - Trusted Client 0 VN1 | 50.19% | 50.19% |
| Old test 2023 - Other 45 clients VN1 | 52.89% | 53.66% |
| New confirmation - Full VN1 | 50.47% | 50.68% |
| New confirmation - Target-client VN1 | 118.79% | 127.97% |
| New confirmation - Trusted Client 0 VN1 | 55.92% | 55.92% |
| New confirmation - Other 45 clients VN1 | 50.92% | 51.33% |

### Client 14 - occurrence threshold only

| Metric | Before | After |
| --- | ---: | ---: |
| Old test 2023 - Full VN1 | 52.14% | 51.72% |
| Old test 2023 - Target-client VN1 | 135.04% | 158.02% |
| Old test 2023 - Trusted Client 0 VN1 | 50.19% | 50.19% |
| Old test 2023 - Other 45 clients VN1 | 52.89% | 52.37% |
| New confirmation - Full VN1 | 50.47% | 50.39% |
| New confirmation - Target-client VN1 | 136.21% | 128.27% |
| New confirmation - Trusted Client 0 VN1 | 55.92% | 55.92% |
| New confirmation - Other 45 clients VN1 | 50.92% | 50.69% |

### Client 14 - positive magnitude after frozen occurrence

| Metric | Before | After |
| --- | ---: | ---: |
| Old test 2023 - Full VN1 | 52.14% | 51.68% |
| Old test 2023 - Target-client VN1 | 135.04% | 168.58% |
| Old test 2023 - Trusted Client 0 VN1 | 50.19% | 50.19% |
| Old test 2023 - Other 45 clients VN1 | 52.89% | 52.77% |
| New confirmation - Full VN1 | 50.47% | 50.41% |
| New confirmation - Target-client VN1 | 136.21% | 118.53% |
| New confirmation - Trusted Client 0 VN1 | 55.92% | 55.92% |
| New confirmation - Other 45 clients VN1 | 50.92% | 50.38% |

### Client 21 - warehouse 136 scalar

| Metric | Before | After |
| --- | ---: | ---: |
| Old test 2023 - Full VN1 | 52.14% | 51.99% |
| Old test 2023 - Target-client VN1 | 306.47% | 189.44% |
| Old test 2023 - Trusted Client 0 VN1 | 50.19% | 50.19% |
| Old test 2023 - Other 45 clients VN1 | 52.89% | 52.69% |
| New confirmation - Full VN1 | 50.47% | 50.37% |
| New confirmation - Target-client VN1 | 380.41% | 192.87% |
| New confirmation - Trusted Client 0 VN1 | 55.92% | 55.92% |
| New confirmation - Other 45 clients VN1 | 50.92% | 50.64% |

### Client 5 - identity negative control

| Metric | Before | After |
| --- | ---: | ---: |
| Old test 2023 - Full VN1 | 52.14% | 52.14% |
| Old test 2023 - Target-client VN1 | 61.43% | 61.43% |
| Old test 2023 - Trusted Client 0 VN1 | 50.19% | 50.19% |
| Old test 2023 - Other 45 clients VN1 | 52.89% | 52.89% |
| New confirmation - Full VN1 | 50.47% | 50.47% |
| New confirmation - Target-client VN1 | 58.17% | 58.17% |
| New confirmation - Trusted Client 0 VN1 | 55.92% | 55.92% |
| New confirmation - Other 45 clients VN1 | 50.92% | 50.92% |

## Conclusions

Client 18 horizon-bucket scaling did not generalize: target-client VN1 worsened by 10.61 pp on old test and 9.18 pp on new confirmation.
Client 14 occurrence thresholding alone was split-sensitive: it worsened target VN1 by 22.99 pp on old test, but improved it by 7.94 pp on new confirmation.
Client 14 positive-magnitude scaling after frozen occurrence decisions also disagreed across protocols: it worsened target VN1 by 33.55 pp on old test and improved it by 17.68 pp on new confirmation.
Neither Client 14 arm is robust across both protocols; treat them as exploratory signals only.
Client 21 warehouse 136 scaling was the most consistent positive result: target VN1 improved by 117.03 pp on old test and 187.53 pp on new confirmation.
The full VN1 score improved by 0.15 pp on old test and 0.10 pp on new confirmation for Client 21, while the other 45 clients also improved slightly.
Client 5 identity control was unchanged, as expected, and confirms no accidental cross-client modification.
Do not combine treatments from different clients based on these separate results.

## Quarter metrics and limitations

Per-quarter MAE and VN1, origin counts, fewer-than-three-origin flags, and partial-horizon counts are in `top_client_followup/quarter_metrics.csv`.
Q1 2024 has one contributing origin and is unstable.
The downloaded quarter CSV omits split and client-group columns, so duplicate quarter rows cannot be assigned unambiguously to the old/new split or to individual client groups from that file alone.
The headline before/after scores above retain explicit split and group labels in `results.json`.
This output does not establish a distinct occurrence-probability model for Client 14; Pair 1 is a thresholded point-forecast rule.
Client 21 uses only eight warehouse-136 series, so its large client-level VN1 movement should be interpreted together with full VN1 impact and the small sample size.
No forecast model retraining was performed; these are output-level calibration and gating tests.
