# Blend weight provenance audit (pre-registration)

Date: 2026-12-01.
Status: PRE-REGISTERED, no result has been inspected yet.
Scope: read-only audit of `mo_hinh/trong_so_tron.json` inside `results/goi_demo_VN1.zip`.
No experiment, no Kaggle push, no training.
Holdout (22 confirmation origins, old-test origins 131 and later) is not loaded, printed or computed on.

## Pre-registered questions

1. What is in `trong_so_tron.json` (structure, groups, components GBM, Chronos-2, Naive, TSB, weight values), and which script wrote or reads it?
2. On which origins and target weeks was the fitting objective evaluated: old validation 79, 92, 105, 118 only, or also test origins 131 to 170, or something else?
3. Did the fit use the group labels, and how many free parameters exist versus independent targets (about 5 independent 13-week windows in 29 selection origins, 4 in old validation)?
4. Are the weights compatible with the train-side protocol (selection origins 66..118 and old validation 79, 92, 105, 118)?
5. Which recommendation follows for the next experiment, and what is the leakage risk of each option?

## Pre-registered decision rule for the classification

- A (clean): the fitting code or an accompanying doc shows that the objective used only origins up to 118 (old validation 2022 and earlier), and no test or confirmation-era origin (131 and later) enters the fit.
- B (contaminated): the code, log or doc shows the fit used any origin 131 or later, or the weights were selected by looking at scores on those origins.
- C (undetermined): neither can be shown from code and docs, for example the weights are only a constant with no fitting code or log.
- If both a clean fit statement and a contradicting contamination statement exist, the classification is B.
- Evidence is accepted only as file and line references. A claim from memory or from a report summary without a code or log reference does not count as A.

## Pre-registered headroom diagnostic

- Data: saved forecasts in `kaggle_final_baseline/pulled/baseline_tron_nhom/du_bao`, only files o66..o118 (29 selection origins).
- Variants: (a) published weights, (b) equal weights over the four components, (c) GBM alone, (d) best single component per group, (e) in-sample per-group optimum on a coarse grid (optimistic upper bound).
- Time-split check for (e): fit on origins 66-92 and score on 94-118, then the reverse.
- Metrics: MAE, bias, VN1 on selection and on old validation (79, 92, 105, 118).
- Decision rule for "headroom is real": the out-of-sample VN1 gain of (e) over (a) must be positive in both time-split directions.
  Otherwise the headroom is judged not demonstrated.
