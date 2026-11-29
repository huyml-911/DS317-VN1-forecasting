# TODO: Top-Client Follow-Up Experiments (2026-11-29)

## Scope

Prepare independent follow-up plans for Clients 18, 14, 21, and 5 using the diagnosis evidence already in the repository.

Create and maintain this task-specific TODO separately from `reports/report_2026-11-29_top_client_followup_experiments.md`.

Do not run, train, score, or submit an experiment for this planning task.

## Independent follow-ups

- **Client 18:** Plan one horizon-aware calibration limited to warehouse 177, comparing it with the unchanged blend; do not special-handle dormant series.
- **Client 14:** Plan an occurrence-stage correction with positive-size forecasts frozen, then measure positive-magnitude calibration as a separate sequential comparison; report each stage separately.
- **Client 21:** Plan one warehouse-136-only calibration; do not route by series age because the age effect changes between selection and confirmation.
- **Client 5:** Keep the unchanged model as a negative/control case; do not target zero cells or growth cohorts, and do not repeat scalar calibration unless local evidence supports a distinct one-factor intervention.

## Requirements for any later run

- Evaluate the old protocol on four 2022 validation origins and four 2023 test origins, and the new protocol on 29 selection origins and 22 confirmation origins.
- Recompute the paired baseline and variant with the same synchronized data, forecasts, scorer, environment, seed, and protocol, changing exactly one factor per pair.
- For final-group-blend comparisons, use `results/goi_demo_VN1.zip`, seed 0, scikit-learn 1.8.0, and the per-origin GBM protocol in `reports/baseline_tron_nhom_hai_cach_chia.md`.
- Report full VN1, Client 0 where labels are trusted, the other 45 clients, and each target client for every split.
- Report target-calendar-quarter MAE and VN1 from origin-quarter scores, with contributing-origin counts, flags for fewer than three origins, and notes for partial horizons crossing quarter boundaries.
- Do not call a comparison complete if forecasts or labels are unavailable for either split; state the exact missing inputs.
- Before execution, confirm Kaggle credentials and all required kernel inputs are available without printing secret values.
