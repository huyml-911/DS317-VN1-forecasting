# Blend weight provenance audit (pre-registration)

Date: 2026-12-01.
Status: pre-registered in commit 7282ffc before any weight or forecast result was inspected; results appended below.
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

## Disclosure of incidental exposure

While listing files I displayed the first 3000 characters of `thu_nghiem_toi_uu/so_sanh_cong_bang.json`, which included the first values of a block named `bootstrap_test`.
I also read the first 60 lines of `reports/thi_nghiem_tron_theo_nhom_chronos.md`, which contains old-test and confirmation scores of another experiment.
Neither was used as evidence, as design input or for any decision in this audit, and none of those numbers is quoted here.
The evaluation set of `bootstrap_test` is undetermined from the file (see Q2).

## Q1. What is in `trong_so_tron.json` and who writes and reads it

Source file: `results/goi_demo_VN1.zip`, member `VN1/mo_hinh/trong_so_tron.json` (31 lines).
Structure: keys `theo_nhom`, `chung`, `nguon`.
Components: `gbm` (global HistGradientBoosting, Poisson, per-origin retrain), `C2` (Chronos-2 median), `naive`, `tsb_a0.2`.
The npz array names of the same components are `gbm`, `chronos2`, `naive`, `tsb`.

| Group | gbm | C2 | naive | tsb_a0.2 |
| --- | ---: | ---: | ---: | ---: |
| smooth | 0.80 | 0.20 | 0 | 0 |
| erratic | 0.65 | 0.35 | 0 | 0 |
| intermittent | 0.45 | 0 | 0 | 0.55 |
| lumpy | 0.65 | 0.15 | 0.20 | 0 |
| new | 0.40 | 0.40 | 0.20 | 0 |
| chung (groups dormant, no_price, chua_ra_mat) | 0.80 | 0.20 | 0 | 0 |

Weights sum to 1 in every row and every weight is a multiple of 0.05.
Field `nguon` (line 30) says: `thu_nghiem_toi_uu/so_sanh_cong_bang.json, tu_tuan_ban_dau (chọn trên 4 mốc xác thực 2022)`.

Writer: `VN1/scripts/14_luu_mo_hinh.py` lines 168-171 in the zip (function `chuan_bi_chronos2`).
It copies `tron_theo_nhom` and `tron_toan_cuc` of the `tu_tuan_ban_dau` block of `so_sanh_cong_bang.json` into `trong_so_tron.json`.
So `14_luu_mo_hinh.py` does not fit anything; it only copies.
Readers: zip `VN1/scripts/15_du_bao_demo.py:120`, repo `scripts/31_baseline_tron_nhom.py:47` (blend function at line 68), and later scripts that load the zip member.

Fitting code for the 0.05-step weights: not found.
The zip contains only `thu_nghiem_toi_uu/b1_thanh_phan.py` (computes GBM, median GBM, naive, mean13, TSB components) and the result file `so_sanh_cong_bang.json`.
`HUONG_DAN_CHAY_DEMO.md:78` lists exactly these two files.
`git log --all -- 'thu_nghiem_toi_uu/*'` returns nothing, so the generator was never committed to this repository.
The only fitting function present is `blend_weights` in `scripts/07_forecast_v2.py:208-233`, called at line 354 with `VAL_ORIGINS` only, but it uses `BLEND_STEP = 0.25` (line 45).
Weights 0.8, 0.65, 0.55, 0.45, 0.35, 0.15 are not multiples of 0.25, so `blend_weights` is the same objective at a coarser step, not the generator of this file.
The saved weights come from a separate search with step 0.05 whose code is missing.

## Q2. On which origins was the objective evaluated

Code evidence (file and line):

- `scripts/07_forecast_v2.py:354` and `:208-211` (zip and repo): the in-repo blend search sees `val` only, which is `VAL_ORIGINS = [79, 92, 105, 118]` (`06_forecast.py:48`).
  Test forecasts are created after the weights exist (`:366-372`).
- `14_luu_mo_hinh.py:170` and `trong_so_tron.json:30`: the author's own statement that the weights were chosen on the four 2022 validation origins.
- `so_sanh_cong_bang.json`: every score stored next to a choice is named `vn1_val`.
  A block `bootstrap_test` also exists, its evaluation set cannot be determined from the file, and it is not used here.
- `thu_nghiem_toi_uu/b1_thanh_phan.py:25`: components are computed for `VAL_ORIGINS + TEST_ORIGINS` (8 origins).
  This means the data needed to fit on test existed, which is a risk factor but not evidence of use.
- Secondary doc claim: `reports/2026-11-30_research_directions_underfit_overfit.md:42` says "weights fitted on old validation".

Supplementary reproduction test (not pre-registered, and it does not change the decision rule; it is run only on origins 79, 92, 105, 118):

| Weight set | Published objective (old val) | Grid minimum, step 0.05, 4 components | Ties | Published is the argmin |
| --- | ---: | ---: | ---: | --- |
| smooth | 39.252 | 39.252 | 1 | yes |
| erratic | 64.189 | 64.189 | 1 | yes |
| intermittent | 82.677 | 82.677 | 1 | yes |
| lumpy | 92.943 | 92.943 | 1 | yes |
| new | 74.167 | 74.167 | 1 | yes |
| chung (all series) | 57.769 | 57.769 | 1 | yes |

All six published weight vectors are the unique argmin of the `07_forecast_v2.py` objective (group VN1, mean over origins) on the four old validation origins alone.
The stored `vn1_val` values in `so_sanh_cong_bang.json` for the global blend (57.77) and for GBM alone (58.08) also match what the saved forecasts give on those origins (57.769 above; 58.08 in the table below).
An argmin over 15 weight numbers that matches exactly on 4 origins would almost surely differ if test origins had entered the objective.

Answer: the objective was evaluated on the four old validation origins (79, 92, 105, 118), 13 weekly targets each.
The original generator script is missing, so "no test origin was used" is supported by consistent evidence but not shown by its own code.

## Q3. Group labels and number of free parameters

Yes, the group labels are used: one weight vector per demand class (smooth, erratic, intermittent, lumpy, new), plus one general vector for the three small groups.
Free numbers: 5 groups x 3 (four components, weights sum to 1) = 15, plus 3 for the general vector, so 18.
Independent targets: old validation has 4 independent 13-week windows (origins 79, 92, 105, 118 do not overlap).
The 29 selection origins form 5 blocks (66, 79, 92, 105, 118), so about 5 independent windows, because the origins inside a block overlap by design.
Every group vector is therefore estimated from about 4 windows, which is a very small effective sample for 3 free numbers per group.
The grid has 1771 candidate points per group at step 0.05, so the selection effect of an argmin on this few windows is not negligible.

## Q4. Classification for the train-side protocol

Classification: **A (clean), with the caveat that the generator code is missing.**
By the pre-registered rule: the stated source (`trong_so_tron.json:30`, `14_luu_mo_hinh.py:170`), the in-repo search restricted to `VAL_ORIGINS` (`07_forecast_v2.py:354`), the secondary doc line, and the exact reproduction above all point to old validation 2022 only, and no document or code shows any use of origin 131 or later.
No contradicting contamination statement exists, so B is not triggered.
It is not C because an exact unique-argmin reproduction on origins 79..118 for six independent vectors cannot be a coincidence.
What is still missing to upgrade A from "supported" to "proved": the script that wrote `so_sanh_cong_bang.json`, the log of its run, and the evaluation set of its `bootstrap_test` block.

Consequences of A for the protocol:

- The weights are compatible with selection origins 66..118 and old validation 79, 92, 105, 118: they never saw origin 131 or later.
- They are in-sample on the old validation origins (79, 92, 105, 118), so any old-validation score of the blend is optimistically biased against its components.
  The 25 other selection origins are the only partly unseen data, and they overlap in time with the four fitted windows.
- The weights were fitted on the old GBM components (`tu_tuan_ban_dau`).
  A new GBM component is blended with weights that were not re-fitted for it, which handicaps it slightly.

## Headroom diagnostic (selection only, forecasts o66..o118)

Source: `kaggle_final_baseline/pulled/baseline_tron_nhom/du_bao/o{66..118}.npz`, 29 files; no file o119 or later is opened (the script asserts this).
Unit of one row in a forecast npz: one series (client x warehouse x product, 15053 series) at one forecast origin, with 13 weekly horizon columns.
Arrays: `gbm`, `chronos2`, `naive`, `tsb` and `actual` have shape (15053, 13) float32; `valid` has shape (15053, 13) bool; `group` (15053,) uint8; `client0` (15053,) bool.
Real record (`o66.npz`, row 11270, group smooth, not Client 0): `gbm` starts 81520.6, 83421.2, 83103.2; `chronos2` 87643.5, 89389.3, 90807.8; `naive` 81907.2 constant; `tsb` 83921.1 constant; `actual` 104612.0, 97612.7, 95483.1, then rises to 282822.3 in week 8.
Scores are the mean over origins of per-origin MAE (sum of absolute error over sum of actual), signed bias, and VN1 (MAE plus absolute bias), all in percent, as in `base.score`.
Old validation origins are part of the 29 selection origins, so (d) and (e), which are fitted on all 29, are in-sample in both column groups.
The three small groups (dormant, no_price, chua_ra_mat) keep the published general weights in (d) and (e).

| Variant | Selection MAE | Selection bias | Selection VN1 | Old val MAE | Old val bias | Old val VN1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) published weights | 53.10 | -8.17 | 64.05 | 51.63 | -5.65 | 58.12 |
| (b) equal weights, four components | 54.72 | -5.32 | 67.00 | 53.35 | -4.05 | 63.04 |
| (c) GBM alone | 54.17 | -8.46 | 64.42 | 53.13 | -3.93 | 58.08 |
| (d) best single component per group (in-sample) | 54.16 | -8.58 | 64.62 | 53.10 | -4.11 | 58.32 |
| (e) in-sample optimum, step 0.1 (optimistic upper bound) | 52.88 | -8.19 | 63.47 | 51.80 | -5.29 | 58.09 |

Best single component per group: GBM for smooth, erratic, lumpy and new; TSB for intermittent.
Verdict on (d): a one-hot choice is worse than the published blend, so mixing helps.
Verdict on (b): equal weights are clearly worse because naive and TSB are poor in most groups.
Verdict on (c): the published blend improves 0.37 VN1 on selection and does not improve on old validation, where it is fitted (58.12 versus 58.08).

Per group VN1 on the 29 selection origins:

| Group | (a) | (b) | (c) | (d) | (e) |
| --- | ---: | ---: | ---: | ---: | ---: |
| smooth | 41.57 | 42.77 | 42.32 | 42.32 | 41.18 |
| erratic | 71.05 | 83.04 | 73.17 | 73.17 | 71.01 |
| intermittent | 84.02 | 89.31 | 85.36 | 85.29 | 84.02 |
| lumpy | 103.46 | 106.19 | 104.23 | 104.23 | 103.00 |
| new | 79.90 | 80.66 | 82.33 | 82.33 | 79.17 |

Published weights on the 25 selection origins outside old validation (the part they were not fitted on, with the time overlap caveat):

| Variant | MAE | Bias | VN1 |
| --- | ---: | ---: | ---: |
| (a) published weights | 53.34 | -8.57 | 65.00 |
| (b) equal weights | 54.93 | -5.52 | 67.64 |
| (c) GBM alone | 54.34 | -9.19 | 65.44 |

So the published blend keeps a gain of 0.44 over GBM alone on the unseen part, about the same as the 0.37 on all of selection.

Time-split check of how much of the in-sample headroom survives (VN1, lower is better).
Split A is the requested one (fit 66-92, score 94-118, and the reverse); the halves have overlapping 13-week windows at the boundary.
Split B inserts a 13-week gap (fit origins up to 92, score origins from 105, and the reverse).

| Split | Fit/score origins | (a) published | (c) GBM | (d) single | (e) refit | (e) minus (a) | (e) minus (c) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A: fit 66-92, score 94-118 | 15/14 | 58.88 | 58.53 | 59.73 | 58.86 | -0.02 | +0.34 |
| A: fit 94-118, score 66-92 | 14/15 | 68.87 | 69.93 | 69.93 | 68.93 | +0.06 | -1.00 |
| B: fit <=92, score >=105 | 15/8 | 60.44 | 59.36 | 61.55 | 60.61 | +0.17 | +1.25 |
| B: fit >=105, score <=92 | 8/15 | 68.87 | 69.93 | 69.93 | 68.84 | -0.03 | -1.09 |

Verdict against the pre-registered rule: the out-of-sample change of (e) relative to (a) is -0.02 and +0.06 (split A), and +0.17 and -0.03 (split B), where negative means the refit is better.
The refit beats the published weights in no consistent direction and by at most 0.03, and loses by up to 0.17 in one direction.
The pre-registered requirement (positive gain in both directions) fails, so the headroom is judged **not demonstrated**.
Against GBM alone, the refit is better in two directions and worse in two, so the sign depends on which half is scored.
Caveat: the published weights saw old validation origins 79, 92, 105, 118 in both halves, so (a) is not fully out-of-sample and this comparison slightly favours (a).
The in-sample headroom of (e) over (a) is 0.58 VN1 on selection and 0.03 on old validation, which is the size of the selection effect, not a gain to expect.

## Q5. Consequences and recommendation

| Option | What it buys | Leakage risk |
| --- | --- | --- |
| Leave the weights as they are | Keeps the control identical to the published score check; paired Before and After share weights, so component experiments are unaffected | None for holdout (class A). Old-validation blend scores are mildly optimistic because the weights are fitted there. |
| Tune weights on selection with a time split | At best a few tenths of VN1 in-sample (0.58 upper bound); out-of-sample gain not shown here | Low if only origins up to 118 and pre-registered, but it reuses old validation that already shaped the published weights, and 4 to 5 independent windows against 15 free numbers invites overfitting |
| Re-learn from scratch | No expected benefit over the previous option | Highest: many degrees of freedom, the same few windows, and a changed control that breaks comparability with the published score |

Recommendation: leave the published weights as they are for the control and for every paired experiment, which is what the project already does.
Do not run a new weight search inside a component experiment, because it would add a second changed factor.
If a weight experiment is wanted, run it as its own one-factor pair with pre-registered gates, a purged time split on selection origins up to 118, and shrinkage toward the published weights; the evidence above says to expect a gain below 0.2 VN1 at best.
When an old-validation score of the blend is used as a gate, remember the weights are in-sample there; compare components inside the same fixed blend, as the experiments already do.

## Verification level

- Q1 and Q2 code and doc evidence: inspected (file and line references above).
- Reproduction of the six weight vectors: tested, executed on origins 79, 92, 105, 118 only.
- Headroom table and time splits: tested, executed on the 29 selection origins only (files o66..o118).
- Not verified: the missing generator script and the evaluation set of `bootstrap_test`.
- Script: `scripts/eda_blend_weight_provenance.py`, terminal output in Vietnamese.
