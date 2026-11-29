# TODO: Top-Client Follow-Up Experiments (2026-11-29)

## Submission and verification

- [x] Build a runnable Kaggle source bundle with kernel runner, metadata, source scripts, and declared inputs.
- [x] Create/update private code dataset `quyenuit24/vn1-top-client-followup-code-20261129`.
- [x] Submit kernel `quyenuit24/vn1-top-client-independent-follow-up-20261129`.
- [x] Run kernel version 6 to `COMPLETE` and download its outputs.
- [x] Verify all 57 forecast archives, actuals, valid masks, blend baseline scores, and required split counts.
- [x] Verify 10 independent runs, with all four split partitions represented in each run.
- [x] Verify full VN1, target-client VN1, treatment-scope VN1, trusted Client 0 VN1, and other-45-client VN1 for every pair.
- [x] Verify quarter MAE/VN1 output includes split, quarter, group, origin count, fewer-than-three flag, and partial-horizon count.
- [x] Update the dated report and preserve detailed `results.json` and `quarter_metrics.csv` outputs.
- [x] Commit only task files after final diff review.

## Executed arms

- **Client 18:** Warehouse 177 only; protocol-fit scales for H1-H4, H5-H9, and H10-H13; dormant-series handling unchanged.
- **Client 14 Pair 1:** Protocol-fit occurrence threshold; forecasts below threshold are zeroed, retained positive magnitudes stay fixed.
- **Client 14 Pair 2:** Pair 1 occurrence choices are frozen; protocol-fit positive-magnitude scale is the only changed factor.
- **Client 21:** Warehouse 136 only; protocol-fit scalar; no age routing.
- **Client 5:** Identity baseline-to-baseline negative control.

Every treatment was independently fit under the old protocol and the new protocol.

Old partitions contain 4 validation and 4 test origins; new partitions contain 29 selection and 22 confirmation origins.

## Held-out conclusions

- **Old Client 18:** Did not help; old-test full VN1 rose from 52.14% to 52.75%, and Client 18 VN1 rose from 103.62% to 110.85%.
- **Old Client 14 Pair 1:** Mixed; old-test full VN1 fell from 52.14% to 51.72%, while Client 14 VN1 rose from 135.04% to 158.02%.
- **Old Client 14 Pair 2:** Mixed/no target benefit; old-test full VN1 fell from 52.14% to 51.68%, while Client 14 VN1 rose from 135.04% to 168.58%.
- **Old Client 21:** Helped modestly; old-test full VN1 fell from 52.14% to 51.99%, and Client 21 VN1 fell from 82.95% to 81.76%.
- **Old Client 5:** No change, as expected for the identity control.
- **New Client 18:** Did not help; new-confirmation full VN1 rose from 50.47% to 50.68%, and Client 18 VN1 rose from 101.86% to 108.19%.
- **New Client 14 Pair 1:** Helped modestly; new-confirmation full VN1 fell from 50.47% to 50.39%, and Client 14 VN1 fell from 136.21% to 128.27%.
- **New Client 14 Pair 2:** Helped target and full scores slightly; new-confirmation full VN1 fell from 50.47% to 50.41%, and Client 14 VN1 fell from 136.21% to 118.53%.
- **New Client 21:** Helped modestly; new-confirmation full VN1 fell from 50.47% to 50.37%, and Client 21 VN1 fell from 77.82% to 74.96%.
- **New Client 5:** No change, as expected for the identity control.

All scores are retrospective, and old test and new confirmation use the same four origins.

## Output files

- Full Before/After scores and fit parameters: `kaggle_top_client_followup/pulled-final/top_client_followup/results.json`.
- Target-quarter MAE/VN1 and coverage flags: `kaggle_top_client_followup/pulled-final/top_client_followup/quarter_metrics.csv`.
- Kaggle runner and kernel metadata: `kaggle_top_client_followup/kernel/`.
- Kaggle experiment scripts and dataset metadata: `kaggle_top_client_followup/dataset/`.
- Human-readable report: `reports/report_2026-11-29_top_client_followup_experiments.md`.
