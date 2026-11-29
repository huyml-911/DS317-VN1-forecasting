# Client 18 Method Research and Next-Step TODO (2026-11-29)

## Research status

- [x] Read project `AGENTS.md` and inspect Client 18 reports and available result artifacts.
- [x] Verify repository-reported Client 18 scalar and warehouse-177 horizon-bucket figures against their reports and machine-readable result artifacts.
- [x] Research three candidate forecasting methods using primary or authoritative forecasting literature.
- [x] Define paired evaluation coverage for both required split protocols.
- [x] Record sample-size, overlap, and leakage risks.
- [x] Create the English research report at `reports/report_2026-11-29_client18_method_research.md`.
- [x] Run no experiments or jobs and change no model or data during this research task.

## Prioritized test plan

### 1. Regularized residual correction for Client 18 warehouse 177

- **Hypothesis:** A smooth, shrunk correction using lead time and target-calendar features improves the long-lead warehouse-177 forecasts beyond fixed horizon-bucket multipliers.
- **One-factor comparison:** Frozen synchronized blend versus that blend with only Client 18 warehouse-177 values replaced by corrected values.
- **Fit/holdout coverage:** Fit on old 2022 validation origins and score old 2023 test; separately fit on 29 new selection origins and score 22 new confirmation origins.
- **Leakage/sample risks:** Use only pre-origin data and rolling-origin residual predictions; account for overlapping targets and avoid adding features based on confirmation outcomes.
- **Evidence/status:** Long-horizon warehouse-177 error is localized in the repository diagnostics; prior horizon-bucket scalar treatment did not help on either holdout. Proposed only; not run.

### 2. Pooled Client 18 direct multi-horizon model

- **Hypothesis:** A low-complexity learner shared across Client 18 series and conditioned on warehouse/product identity and lead time generalizes better than a final-output scalar.
- **One-factor comparison:** Frozen blend versus a direct Client 18 learner, leaving all other clients and protocol settings unchanged.
- **Fit/holdout coverage:** Score both old and new split protocols with the identical origins, labels, scorer, seed, environment, and model-training protocol.
- **Leakage/sample risks:** Features must be origin-safe; the number of independent origins is small despite many series-horizon rows; freeze complexity and tuning within each fit set.
- **Evidence/status:** Global/local forecasting research supports pooling as a candidate; repository includes grouped series and horizon evidence. Proposed only; not run.

### 3. Two-stage occurrence and positive-size model

- **Hypothesis:** A pooled Client 18 occurrence classifier followed by a positive-revenue model improves sparse item-week forecasts without a blanket uplift.
- **One-factor comparison:** First change only occurrence decisions while retaining baseline magnitudes; only in a later pair, freeze occurrence decisions and change positive magnitudes.
- **Fit/holdout coverage:** Fit each pair separately on old validation and new selection, then score the corresponding old test and new confirmation sets.
- **Leakage/sample risks:** Historical and target zeros do not distinguish lost demand from stockouts; the repository lacks inventory data. Fit probability thresholds only within fit origins and account for correlated series/windows.
- **Evidence/status:** Repository reports a 64.2% trailing-history zero rate, but dormant series account for only 0.7% of confirmation error. Published intermittent-demand literature supports two-stage occurrence/size forecasts. Proposed only; not run.

## Required reporting if experiments are authorized later

- Report Before versus After for full VN1, Client 18 VN1, trusted Client 0 VN1, other-45-client VN1, and treatment-scope VN1 where applicable.
- Include MAE and VN1 by target calendar quarter, number of contributing origins, flags for fewer than three origins, and partial horizons that cross quarter boundaries.
- Mark missing forecasts or labels and do not call an experiment complete if either split cannot be scored.
- State that old test origins overlap new confirmation origins; these retrospective protocol scores are not independent holdouts.
