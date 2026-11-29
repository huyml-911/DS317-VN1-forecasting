# Top-Client Independent Follow-Up Experiments (2026-11-29)

## Execution status

The requested runnable experiment and Kaggle submission are complete.
Kernel `quyenuit24/vn1-top-client-independent-follow-up-20261129` completed successfully on version 6.
The output is stored in `kaggle_top_client_followup/pulled-final/top_client_followup/`.
The result records 57 verified origins and 10 independent protocol-arm runs.
The detailed target-quarter table is `kaggle_top_client_followup/pulled-final/top_client_followup/quarter_metrics.csv`.
The machine-readable full score output is `kaggle_top_client_followup/pulled-final/top_client_followup/results.json`.

## Data and baseline protocol

The job used the synchronized `results/goi_demo_VN1.zip` package through the Kaggle baseline-source dataset and the completed final-group baseline kernel.
The comparison uses seed 0, scikit-learn 1.8.0 baseline metadata, and the per-origin GBM protocol in `reports/baseline_tron_nhom_hai_cach_chia.md`.
Both Before and After were recomputed from the same frozen GBM, Chronos-2, Naive, and TSB forecast arrays, actuals, valid masks, origins, and scorer.
The control reproduced 52.1375% old-test VN1 and 50.4679% new-confirmation VN1.
The 52.14% reference was used only as a reproduction check.
The old protocol has 4 validation origins from 2022 and 4 test origins from 2023.
The new protocol has 29 selection origins and 22 confirmation origins.
Old-protocol treatment parameters were fitted on old validation origins, and new-protocol parameters were fitted on new selection origins.
Each fitted treatment is also scored on the other named partitions as a retrospective cross-protocol diagnostic.
Old test and new confirmation contain the same four old-test origins and are not independent future holdouts.
Client 0 is reported only on trusted labels: 3 old-test origins and 18 new-confirmation origins.
Client 0 is unavailable on old validation and new selection because those origins precede trusted labels.

## Executable treatment specifications

Client 18 is calibrated only in warehouse 177 using independent H1-H4, H5-H9, and H10-H13 scales selected by mean per-origin warehouse-scope VN1.
The scale grid is 0.00 through 3.00 in 0.01 steps, with ties resolved toward 1.00; dormant-series handling is unchanged.
Client 14 Pair 1 changes occurrence decisions only by zeroing forecasts below a fitted threshold chosen from zero and the union of 101 empirical positive-forecast quantiles per fit origin.
Among equal objective values, the threshold closest to zero is selected.
Retained positive forecast magnitudes remain unchanged in Pair 1.
Client 14 Pair 2 freezes Pair 1 occurrence decisions and fits a positive-cell scale over 0.00 through 3.00 in 0.01 steps by mean per-origin Client 14 VN1.
Client 21 is calibrated only in warehouse 136 using a scalar fit by mean per-origin warehouse-scope VN1; no age routing is used.
Client 5 is an identity baseline-to-baseline negative control.
The occurrence stage is an explicit threshold rule on the available point forecasts and does not claim a separate occurrence probability model.

## Paired results

Each table has one independent arm and reports every required partition.
Client-level rows score the entire target client; warehouse-limited arms additionally report their narrower treatment scope.
Fit partitions are in-sample; old test and new confirmation are the corresponding protocol holdouts.

### `old_client18_warehouse177_horizon_buckets`

Treatment selection details: `{"buckets": {"H10_H13": {"horizons": [10, 13], "scale": 1.05, "selection_vn1": 66.30135959725058}, "H1_H4": {"horizons": [1, 4], "scale": 1.12, "selection_vn1": 64.6200642944632}, "H5_H9": {"horizons": [5, 9], "scale": 1.05, "selection_vn1": 57.700570903047975}}, "objective": "mean per-origin Client 18 warehouse 177 VN1; grid 0.00..3.00 step .01, ties nearest 1"}`.

| Metric | Before | After |
|---|---:|---:|
| Old validation 2022 - Full VN1 | 58.12% | 57.97% |
| Old validation 2022 - Full MAE | 51.63% | 51.70% |
| Old validation 2022 - Full signed bias | -5.65% | -4.91% |
| Old validation 2022 - Target-client VN1 | 71.19% | 69.84% |
| Old validation 2022 - Target-client MAE | 52.77% | 53.25% |
| Old validation 2022 - Treatment-scope VN1 | 66.56% | 64.93% |
| Old validation 2022 - Client 0 VN1 | N/A | N/A |
| Old validation 2022 - Other 45 clients VN1 | 60.35% | 60.13% |
| Old test 2023 - Full VN1 | 52.14% | 52.75% |
| Old test 2023 - Full MAE | 48.61% | 48.88% |
| Old test 2023 - Full signed bias | 0.48% | 0.98% |
| Old test 2023 - Target-client VN1 | 103.62% | 110.85% |
| Old test 2023 - Target-client MAE | 81.61% | 84.87% |
| Old test 2023 - Treatment-scope VN1 | 126.82% | 137.43% |
| Old test 2023 - Client 0 VN1 | 50.19% | 50.19% |
| Old test 2023 - Other 45 clients VN1 | 52.89% | 53.66% |
| New selection - Full VN1 | 64.05% | 63.79% |
| New selection - Full MAE | 53.10% | 53.19% |
| New selection - Full signed bias | -8.17% | -7.41% |
| New selection - Target-client VN1 | 75.89% | 74.10% |
| New selection - Target-client MAE | 54.51% | 55.10% |
| New selection - Treatment-scope VN1 | 72.40% | 70.51% |
| New selection - Client 0 VN1 | N/A | N/A |
| New selection - Other 45 clients VN1 | 64.94% | 64.56% |
| New confirmation - Full VN1 | 50.47% | 50.71% |
| New confirmation - Full MAE | 47.17% | 47.40% |
| New confirmation - Full signed bias | -0.71% | -0.23% |
| New confirmation - Target-client VN1 | 101.86% | 109.46% |
| New confirmation - Target-client MAE | 81.79% | 84.83% |
| New confirmation - Treatment-scope VN1 | 118.79% | 129.87% |
| New confirmation - Client 0 VN1 | 55.92% | 55.92% |
| New confirmation - Other 45 clients VN1 | 50.92% | 51.41% |
Conclusion: Did not help overall on this retrospective holdout: at least one of full VN1 or target-client VN1 rose. Full delta +0.61 pp, target-client delta +7.24 pp, and treatment-scope delta +10.61 pp.
Cross-protocol partition rows are descriptive and do not replace the protocol-matched holdout conclusion.

### `old_client14_occurrence_threshold`

Treatment selection details: `{"objective": "minimize mean per-origin Client 14 VN1 on fit origins; candidate thresholds are 101 empirical positive-prediction quantiles plus zero; positive values remain unchanged", "threshold": 2688.545515625}`.

| Metric | Before | After |
|---|---:|---:|
| Old validation 2022 - Full VN1 | 58.12% | 60.23% |
| Old validation 2022 - Full MAE | 51.63% | 51.96% |
| Old validation 2022 - Full signed bias | -5.65% | -8.28% |
| Old validation 2022 - Target-client VN1 | 125.23% | 118.97% |
| Old validation 2022 - Target-client MAE | 93.33% | 93.74% |
| Old validation 2022 - Treatment-scope VN1 | 125.23% | 118.97% |
| Old validation 2022 - Client 0 VN1 | N/A | N/A |
| Old validation 2022 - Other 45 clients VN1 | 60.35% | 62.63% |
| Old test 2023 - Full VN1 | 52.14% | 51.72% |
| Old test 2023 - Full MAE | 48.61% | 48.13% |
| Old test 2023 - Full signed bias | 0.48% | -1.78% |
| Old test 2023 - Target-client VN1 | 135.04% | 158.02% |
| Old test 2023 - Target-client MAE | 111.75% | 95.78% |
| Old test 2023 - Treatment-scope VN1 | 135.04% | 158.02% |
| Old test 2023 - Client 0 VN1 | 50.19% | 50.19% |
| Old test 2023 - Other 45 clients VN1 | 52.89% | 52.37% |
| New selection - Full VN1 | 64.05% | 66.31% |
| New selection - Full MAE | 53.10% | 53.46% |
| New selection - Full signed bias | -8.17% | -10.84% |
| New selection - Target-client VN1 | 109.58% | 117.47% |
| New selection - Target-client MAE | 85.70% | 87.68% |
| New selection - Treatment-scope VN1 | 109.58% | 117.47% |
| New selection - Client 0 VN1 | N/A | N/A |
| New selection - Other 45 clients VN1 | 64.94% | 67.50% |
| New confirmation - Full VN1 | 50.47% | 50.82% |
| New confirmation - Full MAE | 47.17% | 46.61% |
| New confirmation - Full signed bias | -0.71% | -2.99% |
| New confirmation - Target-client VN1 | 136.21% | 156.31% |
| New confirmation - Target-client MAE | 115.15% | 96.29% |
| New confirmation - Treatment-scope VN1 | 136.21% | 156.31% |
| New confirmation - Client 0 VN1 | 55.92% | 55.92% |
| New confirmation - Other 45 clients VN1 | 50.92% | 50.38% |
Conclusion: Did not help overall on this retrospective holdout: at least one of full VN1 or target-client VN1 rose. Full delta -0.42 pp, target-client delta +22.99 pp, and treatment-scope delta +22.99 pp.
Cross-protocol partition rows are descriptive and do not replace the protocol-matched holdout conclusion.

### `old_client14_positive_magnitude_after_occurrence`

Treatment selection details: `{"fixed_occurrence_threshold": 2688.545515625, "objective": "minimize mean per-origin Client 14 VN1 over cells selected positive by Pair 1; scale grid 0.00..3.00 step .01, ties nearest 1", "positive_scale": 0.65}`.

| Metric | Before | After |
|---|---:|---:|
| Old validation 2022 - Full VN1 | 58.12% | 62.37% |
| Old validation 2022 - Full MAE | 51.63% | 51.76% |
| Old validation 2022 - Full signed bias | -5.65% | -10.61% |
| Old validation 2022 - Target-client VN1 | 125.23% | 136.33% |
| Old validation 2022 - Target-client MAE | 93.33% | 87.29% |
| Old validation 2022 - Treatment-scope VN1 | 125.23% | 136.33% |
| Old validation 2022 - Client 0 VN1 | N/A | N/A |
| Old validation 2022 - Other 45 clients VN1 | 60.35% | 64.87% |
| Old test 2023 - Full VN1 | 52.14% | 51.68% |
| Old test 2023 - Full MAE | 48.61% | 48.05% |
| Old test 2023 - Full signed bias | 0.48% | -2.23% |
| Old test 2023 - Target-client VN1 | 135.04% | 168.58% |
| Old test 2023 - Target-client MAE | 111.75% | 93.13% |
| Old test 2023 - Treatment-scope VN1 | 135.04% | 168.58% |
| Old test 2023 - Client 0 VN1 | 50.19% | 50.19% |
| Old test 2023 - Other 45 clients VN1 | 52.89% | 52.77% |
| New selection - Full VN1 | 64.05% | 68.30% |
| New selection - Full MAE | 53.10% | 53.28% |
| New selection - Full signed bias | -8.17% | -13.21% |
| New selection - Target-client VN1 | 109.58% | 135.12% |
| New selection - Target-client MAE | 85.70% | 83.47% |
| New selection - Treatment-scope VN1 | 109.58% | 135.12% |
| New selection - Client 0 VN1 | N/A | N/A |
| New selection - Other 45 clients VN1 | 64.94% | 69.59% |
| New confirmation - Full VN1 | 50.47% | 51.02% |
| New confirmation - Full MAE | 47.17% | 46.52% |
| New confirmation - Full signed bias | -0.71% | -3.46% |
| New confirmation - Target-client VN1 | 136.21% | 167.25% |
| New confirmation - Target-client MAE | 115.15% | 93.24% |
| New confirmation - Treatment-scope VN1 | 136.21% | 167.25% |
| New confirmation - Client 0 VN1 | 55.92% | 55.92% |
| New confirmation - Other 45 clients VN1 | 50.92% | 50.55% |
Conclusion: Did not help overall on this retrospective holdout: at least one of full VN1 or target-client VN1 rose. Full delta -0.46 pp, target-client delta +33.55 pp, and treatment-scope delta +33.55 pp.
Cross-protocol partition rows are descriptive and do not replace the protocol-matched holdout conclusion.

### `old_client21_warehouse136_scalar`

Treatment selection details: `{"objective": "mean per-origin Client 21 warehouse 136 VN1; grid 0.00..3.00 step .01, ties nearest 1", "scale": 0.16, "selection_vn1": 184.2591443659231}`.

| Metric | Before | After |
|---|---:|---:|
| Old validation 2022 - Full VN1 | 58.12% | 58.12% |
| Old validation 2022 - Full MAE | 51.63% | 51.62% |
| Old validation 2022 - Full signed bias | -5.65% | -5.67% |
| Old validation 2022 - Target-client VN1 | 64.96% | 64.46% |
| Old validation 2022 - Target-client MAE | 39.38% | 39.07% |
| Old validation 2022 - Treatment-scope VN1 | 392.35% | 184.26% |
| Old validation 2022 - Client 0 VN1 | N/A | N/A |
| Old validation 2022 - Other 45 clients VN1 | 60.35% | 60.35% |
| Old test 2023 - Full VN1 | 52.14% | 51.99% |
| Old test 2023 - Full MAE | 48.61% | 48.54% |
| Old test 2023 - Full signed bias | 0.48% | 0.34% |
| Old test 2023 - Target-client VN1 | 82.95% | 81.76% |
| Old test 2023 - Target-client MAE | 62.74% | 60.40% |
| Old test 2023 - Treatment-scope VN1 | 306.47% | 189.44% |
| Old test 2023 - Client 0 VN1 | 50.19% | 50.19% |
| Old test 2023 - Other 45 clients VN1 | 52.89% | 52.69% |
| New selection - Full VN1 | 64.05% | 64.05% |
| New selection - Full MAE | 53.10% | 53.09% |
| New selection - Full signed bias | -8.17% | -8.19% |
| New selection - Target-client VN1 | 56.96% | 56.50% |
| New selection - Target-client MAE | 36.46% | 36.12% |
| New selection - Treatment-scope VN1 | 333.64% | 189.27% |
| New selection - Client 0 VN1 | N/A | N/A |
| New selection - Other 45 clients VN1 | 64.94% | 64.95% |
| New confirmation - Full VN1 | 50.47% | 50.37% |
| New confirmation - Full MAE | 47.17% | 47.04% |
| New confirmation - Full signed bias | -0.71% | -0.94% |
| New confirmation - Target-client VN1 | 77.82% | 74.96% |
| New confirmation - Target-client MAE | 61.61% | 57.21% |
| New confirmation - Treatment-scope VN1 | 380.41% | 193.84% |
| New confirmation - Client 0 VN1 | 55.92% | 55.92% |
| New confirmation - Other 45 clients VN1 | 50.92% | 50.65% |
Conclusion: Helped on this retrospective holdout: both full VN1 and target-client VN1 fell. Full delta -0.15 pp, target-client delta -1.19 pp, and treatment-scope delta -117.03 pp.
Cross-protocol partition rows are descriptive and do not replace the protocol-matched holdout conclusion.

### `old_client5_baseline_negative_control`

Treatment selection details: `{"treatment": "identity; no forecast value changes"}`.

| Metric | Before | After |
|---|---:|---:|
| Old validation 2022 - Full VN1 | 58.12% | 58.12% |
| Old validation 2022 - Full MAE | 51.63% | 51.63% |
| Old validation 2022 - Full signed bias | -5.65% | -5.65% |
| Old validation 2022 - Target-client VN1 | 67.65% | 67.65% |
| Old validation 2022 - Target-client MAE | 59.02% | 59.02% |
| Old validation 2022 - Treatment-scope VN1 | 67.65% | 67.65% |
| Old validation 2022 - Client 0 VN1 | N/A | N/A |
| Old validation 2022 - Other 45 clients VN1 | 60.35% | 60.35% |
| Old test 2023 - Full VN1 | 52.14% | 52.14% |
| Old test 2023 - Full MAE | 48.61% | 48.61% |
| Old test 2023 - Full signed bias | 0.48% | 0.48% |
| Old test 2023 - Target-client VN1 | 61.43% | 61.43% |
| Old test 2023 - Target-client MAE | 48.97% | 48.97% |
| Old test 2023 - Treatment-scope VN1 | 61.43% | 61.43% |
| Old test 2023 - Client 0 VN1 | 50.19% | 50.19% |
| Old test 2023 - Other 45 clients VN1 | 52.89% | 52.89% |
| New selection - Full VN1 | 64.05% | 64.05% |
| New selection - Full MAE | 53.10% | 53.10% |
| New selection - Full signed bias | -8.17% | -8.17% |
| New selection - Target-client VN1 | 80.09% | 80.09% |
| New selection - Target-client MAE | 63.02% | 63.02% |
| New selection - Treatment-scope VN1 | 80.09% | 80.09% |
| New selection - Client 0 VN1 | N/A | N/A |
| New selection - Other 45 clients VN1 | 64.94% | 64.94% |
| New confirmation - Full VN1 | 50.47% | 50.47% |
| New confirmation - Full MAE | 47.17% | 47.17% |
| New confirmation - Full signed bias | -0.71% | -0.71% |
| New confirmation - Target-client VN1 | 58.17% | 58.17% |
| New confirmation - Target-client MAE | 47.16% | 47.16% |
| New confirmation - Treatment-scope VN1 | 58.17% | 58.17% |
| New confirmation - Client 0 VN1 | 55.92% | 55.92% |
| New confirmation - Other 45 clients VN1 | 50.92% | 50.92% |
Conclusion: No change on this retrospective holdout. Full delta +0.00 pp, target-client delta +0.00 pp, and treatment-scope delta +0.00 pp.
Cross-protocol partition rows are descriptive and do not replace the protocol-matched holdout conclusion.

### `new_client18_warehouse177_horizon_buckets`

Treatment selection details: `{"buckets": {"H10_H13": {"horizons": [10, 13], "scale": 1.06, "selection_vn1": 74.61012251133913}, "H1_H4": {"horizons": [1, 4], "scale": 1.06, "selection_vn1": 60.10130108748993}, "H5_H9": {"horizons": [5, 9], "scale": 1.05, "selection_vn1": 71.8167217580795}}, "objective": "mean per-origin Client 18 warehouse 177 VN1; grid 0.00..3.00 step .01, ties nearest 1"}`.

| Metric | Before | After |
|---|---:|---:|
| Old validation 2022 - Full VN1 | 58.12% | 57.97% |
| Old validation 2022 - Full MAE | 51.63% | 51.67% |
| Old validation 2022 - Full signed bias | -5.65% | -5.06% |
| Old validation 2022 - Target-client VN1 | 71.19% | 69.99% |
| Old validation 2022 - Target-client MAE | 52.77% | 53.08% |
| Old validation 2022 - Treatment-scope VN1 | 66.56% | 65.11% |
| Old validation 2022 - Client 0 VN1 | N/A | N/A |
| Old validation 2022 - Other 45 clients VN1 | 60.35% | 60.15% |
| Old test 2023 - Full VN1 | 52.14% | 52.64% |
| Old test 2023 - Full MAE | 48.61% | 48.83% |
| Old test 2023 - Full signed bias | 0.48% | 0.88% |
| Old test 2023 - Target-client VN1 | 103.62% | 109.62% |
| Old test 2023 - Target-client MAE | 81.61% | 84.32% |
| Old test 2023 - Treatment-scope VN1 | 126.82% | 135.71% |
| Old test 2023 - Client 0 VN1 | 50.19% | 50.19% |
| Old test 2023 - Other 45 clients VN1 | 52.89% | 53.52% |
| New selection - Full VN1 | 64.05% | 63.82% |
| New selection - Full MAE | 53.10% | 53.15% |
| New selection - Full signed bias | -8.17% | -7.58% |
| New selection - Target-client VN1 | 75.89% | 74.22% |
| New selection - Target-client MAE | 54.51% | 54.87% |
| New selection - Treatment-scope VN1 | 72.40% | 70.60% |
| New selection - Client 0 VN1 | N/A | N/A |
| New selection - Other 45 clients VN1 | 64.94% | 64.61% |
| New confirmation - Full VN1 | 50.47% | 50.68% |
| New confirmation - Full MAE | 47.17% | 47.37% |
| New confirmation - Full signed bias | -0.71% | -0.33% |
| New confirmation - Target-client VN1 | 101.86% | 108.19% |
| New confirmation - Target-client MAE | 81.79% | 84.39% |
| New confirmation - Treatment-scope VN1 | 118.79% | 127.97% |
| New confirmation - Client 0 VN1 | 55.92% | 55.92% |
| New confirmation - Other 45 clients VN1 | 50.92% | 51.33% |
Conclusion: Did not help overall on this retrospective holdout: at least one of full VN1 or target-client VN1 rose. Full delta +0.21 pp, target-client delta +6.33 pp, and treatment-scope delta +9.18 pp.
Cross-protocol partition rows are descriptive and do not replace the protocol-matched holdout conclusion.

### `new_client14_occurrence_threshold`

Treatment selection details: `{"objective": "minimize mean per-origin Client 14 VN1 on fit origins; candidate thresholds are 101 empirical positive-prediction quantiles plus zero; positive values remain unchanged", "threshold": 469.2345621337891}`.

| Metric | Before | After |
|---|---:|---:|
| Old validation 2022 - Full VN1 | 58.12% | 58.12% |
| Old validation 2022 - Full MAE | 51.63% | 51.62% |
| Old validation 2022 - Full signed bias | -5.65% | -5.74% |
| Old validation 2022 - Target-client VN1 | 125.23% | 124.72% |
| Old validation 2022 - Target-client MAE | 93.33% | 93.06% |
| Old validation 2022 - Treatment-scope VN1 | 125.23% | 124.72% |
| Old validation 2022 - Client 0 VN1 | N/A | N/A |
| Old validation 2022 - Other 45 clients VN1 | 60.35% | 60.35% |
| Old test 2023 - Full VN1 | 52.14% | 51.94% |
| Old test 2023 - Full MAE | 48.61% | 48.49% |
| Old test 2023 - Full signed bias | 0.48% | 0.26% |
| Old test 2023 - Target-client VN1 | 135.04% | 128.26% |
| Old test 2023 - Target-client MAE | 111.75% | 107.61% |
| Old test 2023 - Treatment-scope VN1 | 135.04% | 128.26% |
| Old test 2023 - Client 0 VN1 | 50.19% | 50.19% |
| Old test 2023 - Other 45 clients VN1 | 52.89% | 52.64% |
| New selection - Full VN1 | 64.05% | 64.07% |
| New selection - Full MAE | 53.10% | 53.08% |
| New selection - Full signed bias | -8.17% | -8.26% |
| New selection - Target-client VN1 | 109.58% | 109.25% |
| New selection - Target-client MAE | 85.70% | 85.42% |
| New selection - Treatment-scope VN1 | 109.58% | 109.25% |
| New selection - Client 0 VN1 | N/A | N/A |
| New selection - Other 45 clients VN1 | 64.94% | 64.98% |
| New confirmation - Full VN1 | 50.47% | 50.39% |
| New confirmation - Full MAE | 47.17% | 47.05% |
| New confirmation - Full signed bias | -0.71% | -0.93% |
| New confirmation - Target-client VN1 | 136.21% | 128.27% |
| New confirmation - Target-client MAE | 115.15% | 110.82% |
| New confirmation - Treatment-scope VN1 | 136.21% | 128.27% |
| New confirmation - Client 0 VN1 | 55.92% | 55.92% |
| New confirmation - Other 45 clients VN1 | 50.92% | 50.69% |
Conclusion: Helped on this retrospective holdout: both full VN1 and target-client VN1 fell. Full delta -0.07 pp, target-client delta -7.94 pp, and treatment-scope delta -7.94 pp.
Cross-protocol partition rows are descriptive and do not replace the protocol-matched holdout conclusion.

### `new_client14_positive_magnitude_after_occurrence`

Treatment selection details: `{"fixed_occurrence_threshold": 469.2345621337891, "objective": "minimize mean per-origin Client 14 VN1 over cells selected positive by Pair 1; scale grid 0.00..3.00 step .01, ties nearest 1", "positive_scale": 0.82}`.

| Metric | Before | After |
|---|---:|---:|
| Old validation 2022 - Full VN1 | 58.12% | 58.77% |
| Old validation 2022 - Full MAE | 51.63% | 51.38% |
| Old validation 2022 - Full signed bias | -5.65% | -7.40% |
| Old validation 2022 - Target-client VN1 | 125.23% | 113.55% |
| Old validation 2022 - Target-client MAE | 93.33% | 87.58% |
| Old validation 2022 - Treatment-scope VN1 | 125.23% | 113.55% |
| Old validation 2022 - Client 0 VN1 | N/A | N/A |
| Old validation 2022 - Other 45 clients VN1 | 60.35% | 61.08% |
| Old test 2023 - Full VN1 | 52.14% | 51.77% |
| Old test 2023 - Full MAE | 48.61% | 48.31% |
| Old test 2023 - Full signed bias | 0.48% | -0.34% |
| Old test 2023 - Target-client VN1 | 135.04% | 119.80% |
| Old test 2023 - Target-client MAE | 111.75% | 101.89% |
| Old test 2023 - Treatment-scope VN1 | 135.04% | 119.80% |
| Old test 2023 - Client 0 VN1 | 50.19% | 50.19% |
| Old test 2023 - Other 45 clients VN1 | 52.89% | 52.18% |
| New selection - Full VN1 | 64.05% | 64.96% |
| New selection - Full MAE | 53.10% | 52.86% |
| New selection - Full signed bias | -8.17% | -9.94% |
| New selection - Target-client VN1 | 109.58% | 105.95% |
| New selection - Target-client MAE | 85.70% | 81.43% |
| New selection - Treatment-scope VN1 | 109.58% | 105.95% |
| New selection - Client 0 VN1 | N/A | N/A |
| New selection - Other 45 clients VN1 | 64.94% | 66.08% |
| New confirmation - Full VN1 | 50.47% | 50.41% |
| New confirmation - Full MAE | 47.17% | 46.85% |
| New confirmation - Full signed bias | -0.71% | -1.54% |
| New confirmation - Target-client VN1 | 136.21% | 118.53% |
| New confirmation - Target-client MAE | 115.15% | 104.30% |
| New confirmation - Treatment-scope VN1 | 136.21% | 118.53% |
| New confirmation - Client 0 VN1 | 55.92% | 55.92% |
| New confirmation - Other 45 clients VN1 | 50.92% | 50.38% |
Conclusion: Helped on this retrospective holdout: both full VN1 and target-client VN1 fell. Full delta -0.06 pp, target-client delta -17.68 pp, and treatment-scope delta -17.68 pp.
Cross-protocol partition rows are descriptive and do not replace the protocol-matched holdout conclusion.

### `new_client21_warehouse136_scalar`

Treatment selection details: `{"objective": "mean per-origin Client 21 warehouse 136 VN1; grid 0.00..3.00 step .01, ties nearest 1", "scale": 0.14, "selection_vn1": 188.90191111614075}`.

| Metric | Before | After |
|---|---:|---:|
| Old validation 2022 - Full VN1 | 58.12% | 58.12% |
| Old validation 2022 - Full MAE | 51.63% | 51.62% |
| Old validation 2022 - Full signed bias | -5.65% | -5.67% |
| Old validation 2022 - Target-client VN1 | 64.96% | 64.45% |
| Old validation 2022 - Target-client MAE | 39.38% | 39.06% |
| Old validation 2022 - Treatment-scope VN1 | 392.35% | 186.18% |
| Old validation 2022 - Client 0 VN1 | N/A | N/A |
| Old validation 2022 - Other 45 clients VN1 | 60.35% | 60.35% |
| Old test 2023 - Full VN1 | 52.14% | 51.99% |
| Old test 2023 - Full MAE | 48.61% | 48.54% |
| Old test 2023 - Full signed bias | 0.48% | 0.33% |
| Old test 2023 - Target-client VN1 | 82.95% | 81.74% |
| Old test 2023 - Target-client MAE | 62.74% | 60.36% |
| Old test 2023 - Treatment-scope VN1 | 306.47% | 190.72% |
| Old test 2023 - Client 0 VN1 | 50.19% | 50.19% |
| Old test 2023 - Other 45 clients VN1 | 52.89% | 52.68% |
| New selection - Full VN1 | 64.05% | 64.05% |
| New selection - Full MAE | 53.10% | 53.09% |
| New selection - Full signed bias | -8.17% | -8.19% |
| New selection - Target-client VN1 | 56.96% | 56.49% |
| New selection - Target-client MAE | 36.46% | 36.12% |
| New selection - Treatment-scope VN1 | 333.64% | 188.90% |
| New selection - Client 0 VN1 | N/A | N/A |
| New selection - Other 45 clients VN1 | 64.94% | 64.95% |
| New confirmation - Full VN1 | 50.47% | 50.37% |
| New confirmation - Full MAE | 47.17% | 47.04% |
| New confirmation - Full signed bias | -0.71% | -0.94% |
| New confirmation - Target-client VN1 | 77.82% | 74.96% |
| New confirmation - Target-client MAE | 61.61% | 57.12% |
| New confirmation - Treatment-scope VN1 | 380.41% | 192.87% |
| New confirmation - Client 0 VN1 | 55.92% | 55.92% |
| New confirmation - Other 45 clients VN1 | 50.92% | 50.64% |
Conclusion: Helped on this retrospective holdout: both full VN1 and target-client VN1 fell. Full delta -0.10 pp, target-client delta -2.86 pp, and treatment-scope delta -187.53 pp.
Cross-protocol partition rows are descriptive and do not replace the protocol-matched holdout conclusion.

### `new_client5_baseline_negative_control`

Treatment selection details: `{"treatment": "identity; no forecast value changes"}`.

| Metric | Before | After |
|---|---:|---:|
| Old validation 2022 - Full VN1 | 58.12% | 58.12% |
| Old validation 2022 - Full MAE | 51.63% | 51.63% |
| Old validation 2022 - Full signed bias | -5.65% | -5.65% |
| Old validation 2022 - Target-client VN1 | 67.65% | 67.65% |
| Old validation 2022 - Target-client MAE | 59.02% | 59.02% |
| Old validation 2022 - Treatment-scope VN1 | 67.65% | 67.65% |
| Old validation 2022 - Client 0 VN1 | N/A | N/A |
| Old validation 2022 - Other 45 clients VN1 | 60.35% | 60.35% |
| Old test 2023 - Full VN1 | 52.14% | 52.14% |
| Old test 2023 - Full MAE | 48.61% | 48.61% |
| Old test 2023 - Full signed bias | 0.48% | 0.48% |
| Old test 2023 - Target-client VN1 | 61.43% | 61.43% |
| Old test 2023 - Target-client MAE | 48.97% | 48.97% |
| Old test 2023 - Treatment-scope VN1 | 61.43% | 61.43% |
| Old test 2023 - Client 0 VN1 | 50.19% | 50.19% |
| Old test 2023 - Other 45 clients VN1 | 52.89% | 52.89% |
| New selection - Full VN1 | 64.05% | 64.05% |
| New selection - Full MAE | 53.10% | 53.10% |
| New selection - Full signed bias | -8.17% | -8.17% |
| New selection - Target-client VN1 | 80.09% | 80.09% |
| New selection - Target-client MAE | 63.02% | 63.02% |
| New selection - Treatment-scope VN1 | 80.09% | 80.09% |
| New selection - Client 0 VN1 | N/A | N/A |
| New selection - Other 45 clients VN1 | 64.94% | 64.94% |
| New confirmation - Full VN1 | 50.47% | 50.47% |
| New confirmation - Full MAE | 47.17% | 47.17% |
| New confirmation - Full signed bias | -0.71% | -0.71% |
| New confirmation - Target-client VN1 | 58.17% | 58.17% |
| New confirmation - Target-client MAE | 47.16% | 47.16% |
| New confirmation - Treatment-scope VN1 | 58.17% | 58.17% |
| New confirmation - Client 0 VN1 | 55.92% | 55.92% |
| New confirmation - Other 45 clients VN1 | 50.92% | 50.92% |
Conclusion: No change on this retrospective holdout. Full delta +0.00 pp, target-client delta +0.00 pp, and treatment-scope delta +0.00 pp.
Cross-protocol partition rows are descriptive and do not replace the protocol-matched holdout conclusion.

## Target-calendar-quarter metrics

The quarter CSV reports Before and After MAE/VN1 for full VN1, target client, treatment scope, Client 0 where trusted, and the other 45 clients.
Each weekly forecast is assigned by target-week calendar quarter, and errors within an origin-quarter are aggregated using actual-revenue weights.
Quarter VN1 is the mean of origin-level quarterly MAE plus absolute signed bias.
Each CSV row includes split, quarter, group, contributing-origin count, a fewer-than-three flag, and the number of contributing origins with partial horizons crossing the quarter boundary.
The CSV contains 1852 rows, including 1072 rows flagged below three origins.

## Verification and interpretation

The completed output passed origin-count, baseline reproduction, trusted Client 0, all-arm partition, and identity-control checks.
Both warehouse-limited interventions report the full target-client score separately from the treated warehouse scope.
All evaluations are retrospective because old test overlaps new confirmation and the source period has already been analyzed.
