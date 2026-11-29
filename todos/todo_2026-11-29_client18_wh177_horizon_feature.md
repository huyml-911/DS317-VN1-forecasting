# TODO: Client 18 Warehouse 177 Horizon Feature (2026-11-29)

## Experiment 1: Explicit warehouse 177 by horizon feature

- **Hypothesis:** One explicit warehouse 177 by forecast-lead interaction will let the pooled Client 18 direct model learn a warehouse-specific horizon response.
- **One-factor comparison:** Keep the completed pooled direct multi-horizon model fixed and append only `is_warehouse_177 * (horizon / 13)` to every training and inference row.
- **Protocol coverage:** Use the synchronized final group-blend source and saved predictions, seed 0, scikit-learn 1.8.0, and all 57 origins. Score old 2022 validation and 2023 test origins, plus new 29 selection and 22 confirmation origins. Report Full VN1, Client 18 VN1 and MAE, trusted Client 0, other 45 clients, and target-quarter MAE/VN1 with origin and partial-horizon counts.
- **Execution status:** Complete on Kaggle CPU with seed 0 and scikit-learn 1.8.0. The synchronized baseline passed both reproduction checks, and all four split outputs and quarter metrics were pulled and verified.
- **Conclusion:** Did not help consistently. Client 18 VN1 improved only 0.24 pp on new confirmation and worsened 0.76 pp on old test; full VN1 worsened 0.11 pp and 0.46 pp, respectively. Do not promote.
- **Results:** `reports/report_2026-11-29_client18_wh177_horizon_feature.md`.
