# E6 Drift adaptation on the final group blend (2026-11-29)

## 1. Pre-registration (written before any run)

### Shared setup

Control is the saved final group blend, recomputed from the 57 saved per-origin forecast files, seed 0, scikit-learn 1.8.0.
Reproduction check (must match to 0.01 pp): 58.12 old validation, 52.14 old test, 64.05 selection, 50.47 confirmation.
No model is retrained; both experiments post-process saved forecasts.
Compute: Kaggle CPU kernel `quyenuit24/vn1-e6-drift-adaptation-cpu`, code in `kaggle_e6_drift/`.
Groups used by both experiments: one group per client, except Client 18 which is split by warehouse.
Scopes: full VN1, Client 0 (trusted labels only, origins 138 onward, so old validation and selection have none), other 45 clients, Client 18, WH177, Client 14.
Target scope for both experiments: full VN1 (both are global rules); Client 18, WH177 and Client 14 are secondary rows.
No-lookahead guard: every value used at origin t comes from target weeks before t.
This is asserted inside the functions and covered by a self test that poisons all cells at or after t and checks that outputs do not change.

### E6.1 Adaptive bias correction

Hypothesis: a multiplicative per-group correction from recently realised bias reduces VN1 under drift.
At origin t, take every earlier origin o with known cells (target week o+h < t), weight each cell by 0.5^(age/halflife) with age = t-1-(o+h) weeks, ratio = weighted sum of valid actuals / weighted sum of valid forecasts per group.
Clip the ratio, then shrink toward 1: c = 1 + shrink * (clip(ratio) - 1).
Multiply the blend forecast of every series in the group by c for all 13 horizons.
Single changed factor: applying the correction.
Variants (at most three, fixed now):

| Variant | Half-life (weeks) | Clip | Shrink |
| --- | ---: | --- | ---: |
| V1 | 8 | 0.7 to 1.4 | 0.5 |
| V2 | 4 | 0.7 to 1.4 | 0.5 |
| V3 | 8 | 0.7 to 1.4 | 1.0 |

### E6.2 Drift detection and fallback

Hypothesis: when a CUSUM on recent signed bias fires for a group, replacing the blend with the median of the last 8 known weeks reduces VN1.
Weekly signal: for each of the last 26 known target weeks, group relative signed bias b = (forecast - actual) / mean weekly actual of the group in the window, using the forecast of the latest origin not after that week.
Two-sided CUSUM: S+ = max(0, S+ + b - k), S- = max(0, S- - b - k); alarm if max(S+, S-) at the last known week exceeds h; at least 8 known weeks are required.
On alarm, every series of the group gets the median of its last 8 known weekly revenues as a flat forecast for all 13 horizons.
Single changed factor: the fallback switch.
Compared against the control blend only, not against E6.1.
Variants (fixed now; k and h are in units of mean weekly group revenue):

| Variant | k | h |
| --- | ---: | ---: |
| V1 | 0.2 | 3.0 |
| V2 | 0.2 | 1.5 |
| V3 | 0.1 | 3.0 |

### Selection rule and gate (fixed now)

Stage 1 opens only origins up to 118, so confirmation and old test files are not read.
Candidates are variants whose full VN1 beats control on the 29 selection origins and does not worsen on the four old-validation origins.
The chosen variant is the lowest-numbered candidate within 0.5 pp of the best candidate on selection (simplest first).
If no candidate exists, the variant with the best selection VN1 is carried forward and the experiment is marked as failing the selection gate.
Stage 2 scores the chosen variant once on confirmation and old test (one confirmation look per experiment, logged below).
At most one design revision is allowed after seeing confirmation; any such result is labelled confirmation-informed.
Final gate: target-scope (full) VN1 improves on both holdouts, full VN1 not worse, other 45 clients not worse by more than 0.10 pp.
Old test is part of confirmation, so the two holdouts are not independent.

## 2. Confirmation look log
Look 1 (E6.1): stage 2 scored the chosen variant V1 on the 22 confirmation origins and the four old test origins once.
Look 2 (E6.2): stage 2 scored the chosen variant V1 on the same holdouts once.
Total confirmation looks: 2 (one per experiment).
Design revisions after seeing confirmation: 0.
No result below is confirmation-informed, because nothing was changed after the looks.

## 3. Execution
Both stages ran on the Kaggle CPU kernel `quyenuit24/vn1-e6-drift-adaptation-cpu` (stage 1 version 1, stage 2 version 2).
Outputs are pulled into `kaggle_e6_drift/pulled-select/` and `kaggle_e6_drift/pulled-final/`.
The no-lookahead self test passed before both stages.
The control reproduced the published full VN1 within 0.01 pp on every partition scored (58.12, 52.14, 64.05, 50.47).
Stage 1 read only origin files up to 118.
One row of every source table is one series (client, warehouse, product) and week; one forecast file row is one series with 13 horizon columns.
Client 0 labels are trusted only from origin 138 onward, so Client 0 is n/a on old validation and selection, and has 3 old test origins and 18 confirmation origins.
Quarterly rows are origin-quarter scores (actual-revenue weights inside each origin and quarter, VN1 = quarterly MAE + absolute quarterly bias) averaged over origins; every quarter has partial horizons, because the 13-week window crosses quarter boundaries, and quarters with fewer than 3 origins are flagged.

## 4. E6.1 Adaptive bias correction

### Variant selection (selection and old validation only)

| Variant | Selection full VN1 | Old validation full VN1 | Selection bias | Selection other 45 |
| --- | ---: | ---: | ---: | ---: |
| Control | 64.05 | 58.12 | -8.17 | 64.94 |
| V1 | 66.44 | 61.48 | -2.05 | 66.46 |
| V2 | 66.48 | 61.89 | -2.69 | 66.48 |
| V3 | 73.13 | 67.64 | +4.08 | 72.47 |

No variant beat the control on selection, so none passed the selection gate.
V1 was carried forward as the best selection score within 0.5 pp of the best, preferring the simplest, and scored once on the holdouts as pre-registered.

### Holdout results (V1)

#### Before and After, old split

| Metric | validation Before | validation After | test Before | test After |
| --- | ---: | ---: | ---: | ---: |
| Full VN1 | 58.12 | 61.48 | 52.14 | 55.69 |
| Client 0 VN1 | n/a | n/a | 50.19 | 50.69 |
| Other 45 clients VN1 | 60.35 | 63.34 | 52.89 | 57.71 |
| Client 18 VN1 | 71.19 | 74.92 | 103.62 | 115.37 |
| WH177 VN1 | 66.56 | 69.79 | 126.82 | 138.58 |
| Client 14 VN1 | 125.23 | 126.73 | 135.04 | 125.00 |
| Full signed bias (pp) | -5.65 | 0.12 | 0.48 | 3.37 |
| Full MAE (pp) | 51.63 | 53.33 | 48.61 | 49.91 |

#### Before and After, new split

| Metric | selection Before | selection After | confirmation Before | confirmation After |
| --- | ---: | ---: | ---: | ---: |
| Full VN1 | 64.05 | 66.44 | 50.47 | 52.33 |
| Client 0 VN1 | n/a | n/a | 55.92 | 56.26 |
| Other 45 clients VN1 | 64.94 | 66.46 | 50.92 | 54.56 |
| Client 18 VN1 | 75.89 | 77.64 | 101.86 | 110.40 |
| WH177 VN1 | 72.40 | 73.88 | 118.79 | 126.17 |
| Client 14 VN1 | 109.58 | 112.89 | 136.21 | 125.63 |
| Full signed bias (pp) | -8.17 | -2.05 | -0.71 | 1.83 |
| Full MAE (pp) | 53.10 | 54.91 | 47.17 | 48.20 |

#### Quarterly, old split (full scope; each row pools origin-quarter scores of both partitions of that split)

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2022Q1 | 1 | 1 | <3 origins | 48.92 | 55.62 | 50.53 | 72.10 |
| 2022Q2 | 2 | 2 | <3 origins | 52.03 | 55.82 | 56.50 | 65.46 |
| 2022Q3 | 2 | 2 | <3 origins | 53.66 | 53.99 | 61.40 | 58.03 |
| 2022Q4 | 2 | 2 | <3 origins | 55.76 | 55.71 | 63.73 | 62.03 |
| 2023Q1 | 2 | 2 | <3 origins | 53.17 | 53.80 | 66.98 | 69.89 |
| 2023Q2 | 2 | 2 | <3 origins | 51.86 | 54.52 | 55.71 | 62.48 |
| 2023Q3 | 2 | 2 | <3 origins | 48.19 | 49.21 | 54.39 | 53.31 |
| 2023Q4 | 2 | 2 | <3 origins | 51.83 | 52.45 | 55.49 | 57.75 |
| 2024Q1 | 1 | 1 | <3 origins | 62.17 | 62.77 | 85.84 | 88.49 |

#### Quarterly, new split (full scope; each row pools origin-quarter scores of both partitions of that split)

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2021Q4 | 6 | 6 |  | 63.48 | 67.26 | 102.90 | 111.51 |
| 2022Q1 | 13 | 12 |  | 51.65 | 55.66 | 64.74 | 72.80 |
| 2022Q2 | 13 | 12 |  | 47.54 | 49.63 | 52.04 | 54.77 |
| 2022Q3 | 13 | 12 |  | 52.25 | 52.85 | 59.32 | 58.15 |
| 2022Q4 | 8 | 7 |  | 56.48 | 56.39 | 63.79 | 62.79 |
| 2023Q1 | 7 | 7 |  | 44.46 | 45.44 | 51.45 | 51.60 |
| 2023Q2 | 13 | 12 |  | 47.05 | 48.58 | 50.47 | 54.44 |
| 2023Q3 | 13 | 12 |  | 45.20 | 45.76 | 51.26 | 50.78 |
| 2023Q4 | 8 | 7 |  | 52.18 | 52.95 | 55.33 | 57.75 |
| 2024Q1 | 1 | 1 | <3 origins | 62.17 | 62.77 | 85.84 | 88.49 |

#### Per-client effects

Confirmation, After minus Before, mean over origins (3 largest gains and 3 largest losses).

| Client | Before | After | Delta |
| ---: | ---: | ---: | ---: |
| 14 | 136.21 | 125.63 | -10.58 |
| 3 | 56.66 | 47.30 | -9.36 |
| 46 | 91.67 | 87.39 | -4.28 |
| 25 | 204.26 | 222.46 | +18.20 |
| 39 | 192.67 | 213.66 | +21.00 |
| 9 | 742.08 | 826.67 | +84.59 |

Clients improved: 16 of 46.
fired group-origin mean (confirmation): 53.0

### Verdict: did not help

Full VN1 got worse on all four partitions (selection +2.39, old validation +3.36, confirmation +1.86, old test +3.55 pp).
Other 45 clients got worse by 3.6 pp on confirmation and 4.8 pp on old test, far beyond the 0.10 pp limit.
The correction removes bias (selection bias -8.17 to -2.05) but raises MAE (53.10 to 54.91), and VN1 adds the two, so the gain in the bias term is smaller than the MAE loss.
Reason: group ratios from past origins are noisy for lumpy series, and scaling the whole group multiplies forecast errors on series that were not biased.
V3 (no shrink) overshoots to positive bias and is much worse (73.13 on selection).
Client 14 improved on both holdouts (125.63 vs 136.21 on confirmation, 125.00 vs 135.04 on old test), but this scope-level observation was not a gate target and the full VN1 and Client 18 results are worse.
Gate: failed (full VN1 not improved, full VN1 worse, other 45 worse).

## 5. E6.2 Drift detection and fallback

### Variant selection (selection and old validation only)

| Variant | Selection full VN1 | Old validation full VN1 | Selection bias | Selection other 45 |
| --- | ---: | ---: | ---: | ---: |
| Control | 64.05 | 58.12 | -8.17 | 64.94 |
| V1 | 65.11 | 60.42 | -7.91 | 65.87 |
| V2 | 66.00 | 63.70 | -8.61 | 66.70 |
| V3 | 65.07 | 60.58 | -8.19 | 65.91 |

No variant beat the control on selection, so none passed the selection gate.
V1 was carried forward by the same pre-registered rule and scored once on the holdouts.

### Holdout results (V1)

#### Before and After, old split

| Metric | validation Before | validation After | test Before | test After |
| --- | ---: | ---: | ---: | ---: |
| Full VN1 | 58.12 | 60.42 | 52.14 | 52.52 |
| Client 0 VN1 | n/a | n/a | 50.19 | 50.19 |
| Other 45 clients VN1 | 60.35 | 62.67 | 52.89 | 53.38 |
| Client 18 VN1 | 71.19 | 71.26 | 103.62 | 103.40 |
| WH177 VN1 | 66.56 | 66.56 | 126.82 | 126.82 |
| Client 14 VN1 | 125.23 | 125.23 | 135.04 | 135.04 |
| Full signed bias (pp) | -5.65 | -4.84 | 0.48 | 0.54 |
| Full MAE (pp) | 51.63 | 52.69 | 48.61 | 48.78 |

#### Before and After, new split

| Metric | selection Before | selection After | confirmation Before | confirmation After |
| --- | ---: | ---: | ---: | ---: |
| Full VN1 | 64.05 | 65.11 | 50.47 | 50.62 |
| Client 0 VN1 | n/a | n/a | 55.92 | 55.92 |
| Other 45 clients VN1 | 64.94 | 65.87 | 50.92 | 51.06 |
| Client 18 VN1 | 75.89 | 76.04 | 101.86 | 101.63 |
| WH177 VN1 | 72.40 | 72.40 | 118.79 | 118.79 |
| Client 14 VN1 | 109.58 | 109.58 | 136.21 | 136.21 |
| Full signed bias (pp) | -8.17 | -7.91 | -0.71 | -0.77 |
| Full MAE (pp) | 53.10 | 53.83 | 47.17 | 47.24 |

#### Quarterly, old split (full scope; each row pools origin-quarter scores of both partitions of that split)

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2022Q1 | 1 | 1 | <3 origins | 48.92 | 53.24 | 50.53 | 58.93 |
| 2022Q2 | 2 | 2 | <3 origins | 52.03 | 53.96 | 56.50 | 60.80 |
| 2022Q3 | 2 | 2 | <3 origins | 53.66 | 53.31 | 61.40 | 61.56 |
| 2022Q4 | 2 | 2 | <3 origins | 55.76 | 55.74 | 63.73 | 63.97 |
| 2023Q1 | 2 | 2 | <3 origins | 53.17 | 53.38 | 66.98 | 67.56 |
| 2023Q2 | 2 | 2 | <3 origins | 51.86 | 52.11 | 55.71 | 56.29 |
| 2023Q3 | 2 | 2 | <3 origins | 48.19 | 48.29 | 54.39 | 54.68 |
| 2023Q4 | 2 | 2 | <3 origins | 51.83 | 51.92 | 55.49 | 55.43 |
| 2024Q1 | 1 | 1 | <3 origins | 62.17 | 62.17 | 85.84 | 85.81 |

#### Quarterly, new split (full scope; each row pools origin-quarter scores of both partitions of that split)

| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2021Q4 | 6 | 6 |  | 63.48 | 63.33 | 102.90 | 102.61 |
| 2022Q1 | 13 | 12 |  | 51.65 | 52.67 | 64.74 | 66.49 |
| 2022Q2 | 13 | 12 |  | 47.54 | 47.98 | 52.04 | 52.92 |
| 2022Q3 | 13 | 12 |  | 52.25 | 53.29 | 59.32 | 61.82 |
| 2022Q4 | 8 | 7 |  | 56.48 | 57.48 | 63.79 | 64.87 |
| 2023Q1 | 7 | 7 |  | 44.46 | 44.53 | 51.45 | 51.66 |
| 2023Q2 | 13 | 12 |  | 47.05 | 47.14 | 50.47 | 50.67 |
| 2023Q3 | 13 | 12 |  | 45.20 | 45.27 | 51.26 | 51.46 |
| 2023Q4 | 8 | 7 |  | 52.18 | 52.20 | 55.33 | 55.37 |
| 2024Q1 | 1 | 1 | <3 origins | 62.17 | 62.17 | 85.84 | 85.81 |

#### Per-client effects

Confirmation, After minus Before, mean over origins (3 largest gains and 3 largest losses).

| Client | Before | After | Delta |
| ---: | ---: | ---: | ---: |
| 9 | 742.08 | 199.94 | -542.14 |
| 18 | 101.86 | 101.63 | -0.23 |
| 3 | 56.66 | 56.66 | +0.00 |
| 10 | 132.01 | 143.52 | +11.52 |
| 25 | 204.26 | 219.59 | +15.33 |
| 35 | 172.21 | 194.89 | +22.68 |

Clients improved: 2 of 46.
fired group-origin mean (confirmation): 7.545454545454546

### Verdict: did not help

Full VN1 got worse on all four partitions (selection +1.06, old validation +2.30, confirmation +0.15, old test +0.38 pp).
Other 45 clients got worse by 0.14 pp on confirmation and 0.49 pp on old test, beyond the 0.10 pp limit.
The detector fired for about 9 groups per origin on selection and 7.5 on confirmation; it never fired for WH177 or Client 14, so those scopes are unchanged.
The median-of-8-weeks fallback loses information that the blend uses (trend and seasonal components), so each firing costs MAE (53.10 to 53.83 on selection) and only slightly moves bias.
One client (Client 9) improved sharply on confirmation (742 to 200 VN1) because its blend overforecast, but it is a tiny-revenue client and this post-hoc observation does not change the verdict.
Gate: failed.

## 6. Limits
Old test is part of confirmation, so the two holdouts are not independent.
The saved forecasts exist only for 57 origins spaced about two weeks apart, so the correction history is thinner than a weekly rolling origin would give.
Both experiments failed on selection first, so no confirmation-informed revision was attempted.
