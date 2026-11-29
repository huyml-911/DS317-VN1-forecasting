# E8.1 Momentum 13/52 Feature for the Global GBM (2026-11-30)

Status: pre-registration written and committed before the Kaggle kernel was started and before any E8.1 forecast was scored.
Results are appended below the pre-registration in a later commit.

## Leakage guard

- Train-side only: the 29 selection origins (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117, 118) and the old-split validation origins (79, 92, 105, 118, a subset of selection).
- Target weeks are at most week index 130 (2023-01-02).
- Confirmation (22 origins) and old-test (2023) labels, forecasts and errors are not loaded, scored, printed or inspected.
- The Kaggle bundle is the E7.1 bundle (long table cut at week 130, demo-package code, Chronos-2 arrays of the 29 selection origins) plus the E8.1 script.
- No report, log or result that quotes confirmation, old-test or E6 numbers was opened.
- Confirmation and old test were not scored and stay untouched for one final paired run.
- Source of the idea: `reports/2026-11-29_underfit_top10_analysis.md` (selection-era signal test O2, Client 22 and Client 30 rows).

## Hypothesis

The global GBM misses level drift that a 13-week versus 52-week level ratio can signal.
The underfit analysis found that the client-level 13/52 momentum correlates with the realised block bias of Client 22 (rho 0.59) and Client 30 (rho 0.63) and that a one-parameter correction would recover 8.1 and 5.0 VN1 points on selection (20.2 and 7.0 on old validation).
Those numbers came from a post-hoc multiplicative correction fitted on selection, so they are upper-bound style estimates and one test out of 96.
E8.1 tests whether giving the GBM the ratio as an input column recovers part of it.

## Known redundancy risk (stated before the run)

The existing 54 GBM features already contain the series-level ratio in three forms.
- `m13` and `m52` are the 13-week and 52-week means divided by the series scale, and the scale equals the 13-week mean whenever it is positive, so `m52` equals the inverse of the ratio for every row with a positive 13-week mean.
- `trend_13_52` is `log((m13 + 0.1) / (m52 + 0.1))`.
- `client_mom_13_52` is the client-level `log((client 13-week mean + 1) / (client 52-week mean + 1))`, which is the very signal behind the idea.
The new column is therefore a monotone function of an existing column for nearly all rows.
Tree splits depend only on the order of values, so the expected effect is close to zero (only tie-breaking among duplicate columns and the clip at ratio 10 differ).
Prediction registered before the run: absolute differences below 0.10 pp (the noise level) for every scope on both splits.
A feature-only Spearman check of the new column against `m52`, `m13`, `trend_13_52` and `client_mom_13_52` (origins 66 and 118, 200,000 sampled rows, no labels) is printed by the kernel and reported.
If the prediction holds, the verdict is "did not help" by the gate below and the residual client-level signal needs a post-model correction or a client-level model, not a further input column.

## Single changed factor

Adding one column, `momentum_13_52`, to the global GBM column list of the final group blend.
Control and treated model share the code path `v2.fit_predict`, the same cached training rows, the same row subsampling and the same hyperparameters (Poisson loss, 250 iterations, learning rate 0.07, 63 leaves, 100 samples per leaf, L2 1, sample weight sqrt of series scale), seed 0 and scikit-learn 1.8.0.
The only difference is the list of columns passed to the GBM.
Chronos-2, naive, TSB and the per-group blend weights (`mo_hinh/trong_so_tron.json` of `results/goi_demo_VN1.zip`) are the saved or published ones and are identical in Before and After.
The GBM is retrained at every origin on training origins up to origin minus 13 (per-origin protocol of `reports/baseline_tron_nhom_hai_cach_chia.md`).
The control is recomputed in the same kernel.
The kernel stops if the recomputed control does not reproduce full VN1 58.12 (old validation) and 64.05 (selection) within 0.006.

## Feature definition (weeks strictly before the origin only)

For a series at origin o (training origin t uses the same rule with o = t):
- `R` is the weekly revenue history aligned to the first sale (the repo history matrix `Rh`), `age` is the number of known weeks since the first sale.
- `m13` = sum of R over weeks o-13 to o-1 divided by min(13, age), `m52` = sum over weeks o-52 to o-1 divided by min(52, age), computed by the repo function `wmean`, so only known weeks count.
- `ratio` = m13 / m52 when m52 > 0, otherwise NaN (such rows have scale 0 and are not modelled anyway).
- `momentum_13_52` = log1p(clip(ratio, 0, 10)).
  The clip at 10 bounds ratios of series that were nearly dormant for most of the year, and log1p compresses the rest.
- The column is constant over the 13 horizons of a series and origin.
- Causality is unit-tested in the kernel: the column is recomputed at origins 66, 100 and 118 after replacing every label at weeks at or after the origin with random values, and must be identical.

## Leave-one-season-out (mandatory, defined here)

A season is the Q4 of one calendar year (October to December).
The momentum feature has no calendar dependence, so a season is removed through the target weeks, as in E7.1.
Two extra treated runs, each hiding the column for one season:
- No 2021 Q4: the column is NaN in every training or scoring row whose target week starts in 2021-10-01 to 2021-12-31 (week indexes 65 to 77).
- No 2022 Q4: the same for target weeks starting 2022-10-01 to 2022-12-31 (week indexes 117 to 129).
So the model can neither learn the effect of the column from that season nor apply it there.
Only one season is removed per run.

## Leave-one-year-of-origins (mandatory, evaluation side)

Selection origins are split by the calendar year of the origin week.
- 2021 origins: 66 to 76 (6 origins).
- 2022 origins: 78 to 118 (23 origins).
The full-feature run is scored on the origins that remain after dropping one year (23 origins without 2021, 6 origins without 2022), against the control on the same origins.
No refit is needed because the forecasts of each origin do not depend on the other origins.
Old validation has only 2022 origins, so this check is selection only.

## Evaluation

- Scorer: the repo scorer (per origin: MAE = sum of absolute errors over actual revenue, bias = sum of signed errors over actual revenue, VN1 = MAE + absolute bias, all revenue weighted, mean over origins), on the same 29 selection origins and the same 4 old validation origins, Before and After from the same saved arrays.
- Scopes: full VN1; Client 0 (labels not trusted at these origins, E4.0, informational row only); other 45 clients (all clients except Client 0); target scope (Client 22 and Client 30 pooled); Client 22; Client 30; non-target 43 clients (informational); top 10 revenue contributors pooled and per client.
- MAE, signed bias and VN1 for every scope.
- By horizon bucket: h1-3, h4-6, h7-9, h10-13.
- Quarterly table: target calendar quarter, weekly errors aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE plus absolute quarterly bias, averaged over origins, origin counts shown, quarters with fewer than 3 origins flagged, partial horizons crossing a quarter boundary counted.
- Origin-level paired outcome (number of origins improved) for the target scope and each client, as a diagnostic.

## Gate (pre-registered)

All of the following must hold for a "helped" verdict.
Differences below 0.10 pp are noise (single deterministic seed), so an improvement counts only when it is at least 0.10 pp.
- G1: target scope VN1 (Client 22 and Client 30 pooled) improves by at least 0.10 pp on selection and on old validation.
- G2: full VN1 on selection does not worsen (After minus Before at most 0.005 pp).
- G3: the other 45 clients are not worse by more than 0.10 pp, on selection and on old validation.
- G4: the gain survives leave-one-season-out: on selection, the target scope VN1 of each run without a season is below the control, and the improvement is at least 25 percent of the improvement of the full run.
  Old validation under leave-one-season-out is reported but not gated.
- G5: the gain survives leave-one-year-of-origins: on selection, the target scope improvement is at least 0.10 pp both without 2021 origins and without 2022 origins.
- Informational, not gated: both Client 22 and Client 30 improve on selection, so a single-client gain is visible in the per-client rows.
Any failure gives "did not help".
Passing this gate on train-side data would only justify one final paired run on the untouched confirmation and old-test data.

## Fixed run settings

- Kernel `quyenuit24/vn1-e8-1-momentum-cpu`, Kaggle CPU, dataset `quyenuit24/vn1-e8-1-source-20261130`, code in `kaggle_e8_1/` and `scripts/e8_1_momentum.py`.
- Seed 0, scikit-learn 1.8.0, same hyperparameters as the control.
- Scoring script: `scripts/e8_1_momentum.py report`, smoke-tested before the run on the saved E7.1 arrays only to check that the code path executes (those numbers are not E8.1 evidence and are not recorded).
