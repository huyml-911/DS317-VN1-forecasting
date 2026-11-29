# TODO: Top-Client Follow-Up Experiments (2026-11-29)

## Status

- [x] Create and submit the independent Kaggle job.
- [x] Pull and validate the completed output.
- [x] Verify 57 forecast origins, 15,053 series, 13 horizons, seed 0, and scikit-learn 1.8.0.
- [x] Verify both old and new split protocols and report held-out results.
- [x] Record per-quarter MAE/VN1 output and arm-level conclusions.
- [x] Commit task files after verification.

## Job and outputs

- Kaggle kernel: `quyenuit24/vn1-top-client-independent-follow-up-20261129`, completed successfully.
- Results JSON: `kaggle_top_client_followup/pulled-complete/top_client_followup/results.json`.
- Quarterly MAE/VN1: `kaggle_top_client_followup/pulled-complete/top_client_followup/quarter_metrics.csv`.
- Kernel log: `kaggle_top_client_followup/pulled-complete/vn1-top-client-independent-follow-up-20261129.log`.
- Full report: `reports/report_2026-11-29_top_client_followup_experiments.md`.

## Independent arms

- Client 18: warehouse 177 horizon buckets; did not generalize to held-out origins.
- Client 14: occurrence threshold and positive magnitude tested as sequential separate pairs; results disagree across protocols, so no robust treatment selected.
- Client 21: warehouse 136 scalar; target VN1 and full VN1 improved slightly on both held-out protocols.
- Client 5: unchanged identity negative control.

No treatments were combined across clients.

## Reporting limitation

The downloaded quarterly CSV contains MAE/VN1, origin counts, and partial-horizon flags, but omits split and client-group columns.
The report flags that duplicate quarterly rows cannot be unambiguously assigned to a split or client group from this CSV alone.
Headline before/after VN1 results remain verifiable from the results JSON.
