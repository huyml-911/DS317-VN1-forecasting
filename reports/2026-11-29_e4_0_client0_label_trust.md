# E4.0 Client 0 label-trust check (read-only)

Date: 2026-11-29.
Script: `scripts/eda_e4_0_client0_label_trust.py` (run from the project root with Git Bash).
Companion plan: `reports/2026-11-29_next_experiments_plan_report.md` and `todos/2026-11-29_next_experiments_plan.md`.
This is read-only EDA: no training, no change to data or forecasts.

## 0. Pre-registration (written before any result of this experiment was computed)

### 0.1 Data scope and no-leakage rule

All trust tests use only weekly data with week index at most 130 (2023-01-02), which is the last target week of the last selection origin (118).
Week index 0 is 2020-07-06 and week index w is 2020-07-06 plus 7w days.
The script filters rows at load time, so holdout weeks (index 131 and later, covering the 22 confirmation origins and the four 2023 test origins) are never read.
Origin counts use only the list of origin numbers (file names of the 57 saved forecasts), never forecast or label values.
Partitions: selection = 29 origins 66 to 118; old validation = 79, 92, 105, 118; buffer = 120 to 130 (6 origins); confirmation = 22 origins 131 to 170; old test = 131, 144, 157, 170.
An origin o forecasts target weeks o to o+12 using history before week o.

### 0.2 Definition of a trusted label

A label (a Client 0 weekly sales cell) is trusted if it is not an artifact of the flat or inferred-from-coarse-data period and is not part of an unexplained level break.
Artifact signature used by the repository cleaner (`scripts/01_clean.py`): in a week with at least 50 selling series, at least 50% of positive sales cells are exact multiples of 7.
The detector is re-run here independently, on weeks 0 to 130 only.

Let B be the first week after the last artifact week.
Label-trust definitions, all computed from history available at the origin:

- L_hind (hindsight): origin o is trusted if o >= B, so all 13 target weeks are after the boundary.
- L_real (real time): origin o is trusted if o - B >= K, with K = 8 clean weeks already observed, so the end of the flat period is confirmed before the origin.
- P (primary, plan rule): L_real and also o - B >= 26 weeks of clean history (the repository constant `MIN_TRAIN_WEEKS`), so the forecast itself is made from adequate clean history.
  P equals the plan rule "origin 138 onward" if B = 112.

The primary definition for the gate is P, because E4.1 fits a scalar that compares forecasts with labels.
L_hind and L_real are reported as sensitivity.

### 0.3 Tests and thresholds

Tests are evaluated on Client 0 only; the other 45 clients are shown as a control and are never mixed into Client 0 statistics.

| Test | Quantity | Pass criterion |
| --- | --- | --- |
| T1 flat boundary | Weekly share of positive cells that are multiples of 7 | Artifact weeks form one contiguous block starting at week 0; B is defined; at least K = 8 clean weeks follow B within weeks <= 130; maximum clean-week share < 0.35 |
| T2a boundary continuity (informational) | Mean weekly revenue of weeks B to B+7 divided by weeks B-8 to B-1 | Reported only; a ratio outside 0.75 to 1.25 is read as a level break that supports excluding flat weeks |
| T2b stability inside trusted weeks | Mean weekly revenue, first half over second half of weeks B to 130 | Ratio within 0.80 to 1.25 |
| T3 zero-filled history | Share of zero-sale cells among active cells, first half versus second half of trusted weeks | Absolute difference at most 0.10 |
| T4 sudden start of real sales | Series whose first positive sale falls in weeks B to B+3, divided by series active at week B+3 | At most 10% |
| T5 warehouse 3 and product 1154 | Weekly revenue share of warehouse 3 and of product 1154, first half versus second half of trusted weeks; share of multiples of 7 inside those slices in trusted weeks | Share difference at most 0.10 and multiples-of-7 share below 0.35 |
| T6 origin coverage | Number of trusted origins per partition under L_hind, L_real, P | Reported; used by the gate |

### 0.4 Gate (fixed before results)

Trust is confirmed only if T1, T2b, T3, T4, and T5 all pass.
E4.1 is unblocked under the standard protocol only if trust is confirmed and at least 8 trusted fit origins exist inside the selection partition, so that the scalar is fit on selection and scored on old test and confirmation.
If E4.1 is blocked, the alternative is a walk-forward design in which an evaluated origin o may use only fit origins p with p + 13 <= o (their 13 target weeks are fully observed before o), at least 8 such origins are required, and the experiment is labeled non-standard and confirmation-informed.
No threshold above may be changed after results are seen.

### 0.5 Provenance of the plan value 138

The value 138 equals 112 + 26.
112 is the first clean week (2022-08-29) found by the repository cleaner from data up to 2022-08-22, and 26 is the repository constant `MIN_TRAIN_WEEKS`.
Both come from calendar and data-availability rules, not from any holdout score, so the cutoff is not contaminated by holdout results.
However, the reports that cite 138 also display confirmation scores, so they are not used here as evidence about trust; this report recomputes the boundary from weeks <= 130 only.

## 1. Units of the data

Source file `raw/Phase 0 - Sales.csv` (and `Phase 1 - Sales.csv`): one row is one series, a client x warehouse x product combination, with weekly sales quantities in the date columns.
Columns: `Client` (int64, client id), `Warehouse` (int64, warehouse id), `Product` (int64, product id), then one float64 column per week holding units sold.
Real record: `Client 0, Warehouse 1, Product 367` has 7.0 units in each of the first weeks starting 2020-07-06 (a multiple of 7, the flat-period signature).

Long table `clean/vn1_long.parquet`: one row is one series-week, built by `scripts/01_clean.py`.
Key columns: `client`, `warehouse`, `product` (int64), `unique_id` (string "client_warehouse_product"), `week` (datetime, Monday), `sales` (int64 units), `price` (float64), `revenue` (float64, `sales x price`), `first_sale_week` (datetime), `is_flat_period` (bool), `history_start_week` (datetime).
Real Client 0 records: `0_1_367`, week 2020-07-06, `sales` 7, `revenue` 76.30, `is_flat_period` True; and the same series on week 2022-10-24 (index 120), `sales` 2, `revenue` 91.84, a trusted week.

## 2. Results (all numbers from `scripts/eda_e4_0_client0_label_trust.py`, weeks <= 130 only)

Machine-readable copy: `reports/2026-11-29_e4_0_client0_label_trust.json`.

| Test | Quantity | Result | Verdict |
| --- | --- | --- | --- |
| T1 flat boundary | B = week 112 (2022-08-29); 99 rated artifact weeks, mean multiples-of-7 share 0.927 before B versus 0.103 after B; maximum share after B 0.130; 19 clean weeks | Boundary is sharp, but the rated artifact weeks are not one contiguous block | Fail (literal criterion) |
| T2a continuity (informational) | Weekly revenue after / before B = 1.96M / 2.60M = 0.752 | Inside the band by 0.002 | Informational |
| T2b stability in trusted weeks | First half / second half = 0.844 | Inside 0.80 to 1.25 | Pass |
| T3 zero-filled history | Zero-cell share 0.317 versus 0.371, difference 0.054 | Below 0.10 | Pass |
| T4 sudden start of real sales | 90 of 747 active series (12.05%) first sell in weeks 112 to 115 | Above 10% | Fail |
| T5 warehouse 3 / product 1154 | Revenue share difference 0.045 / 0.007; multiples-of-7 share 0.137 / 0.105 | Both inside limits | Pass |

Control, 45 other clients: 0 artifact weeks, maximum multiples-of-7 share 0.101.
Client 0 and the other 45 clients are kept separate; no Client 0 statistic mixes in the others.

Why T1 fails on its literal criterion: 13 of the 112 flat-period weeks are not rated as artifacts (weeks 3, 21, 32, 33, 38, 40, 41, 42, 44, 45, 46, 64, 73).
Weeks 33, 41, 45 have no positive cells at all, and weeks 32, 40, 42, 44, 46, 64 have multiples-of-7 shares of only 0.04 to 0.10, so the flat period also contains missing or zero-filled weeks.
This does not move B: no week from 112 to 130 is an artifact week, and 99 of the 112 earlier weeks are.
The criterion was fixed before the results, so the verdict stays Fail; this paragraph is a post-hoc diagnostic and does not change any verdict.

Why T4 fails: new series appear mostly from week 112.
New series per week in weeks 100 to 111 are 0, 0, 0, 5, 0, 0, 0, 0, 9, 0, 0, 0, and then 36, 27, 17, 10, 19 in weeks 112 to 116, falling to 0 to 10 per week afterwards.
The first trusted weeks therefore contain a series-entry burst, so labels in weeks 112 to about 121 describe a catalogue still being filled, not a settled level.
This is a post-hoc diagnostic and does not change any verdict.

Trust confirmation (T1, T2b, T3, T4, T5 all pass): not confirmed under the pre-registered thresholds.

### Answer 1. From which week or origin are Client 0 labels trustworthy

- Label week: from week index 112 (2022-08-29), the sharp end of the flat period; the first about 10 weeks carry a series-entry burst (T4).
- Origin, hindsight (L_hind): o >= 112; origins 100 to 111 have partial flat windows and are never trusted.
- Origin, real time (L_real, 8 clean weeks observed): o >= 120.
- Origin, primary (P, 26 clean weeks of history): o >= 138, which reproduces the plan value.
- The 138 cutoff is a forecast-input maturity rule (112 + 26), not a label-quality rule; label quality alone would start at 112 or 120.
- Contamination check: 138 is derived from the cleaner boundary (data up to 2022-08-22) plus the repository constant `MIN_TRAIN_WEEKS` = 26; no holdout score was used, so it is not contaminated.
  This report recomputed B from weeks <= 130 only and obtained the same B = 112.

### Answer 2. Trusted origins per partition

| Partition | Origins | L_hind (o >= 112) | L_real (o >= 120) | P (o >= 138, primary) |
| --- | ---: | ---: | ---: | ---: |
| Selection | 29 | 4 | 0 | 0 |
| Old validation | 4 | 1 | 0 | 0 |
| Buffer | 6 | 6 | 6 | 0 |
| Confirmation | 22 | 22 | 22 | 18 |
| Old test | 4 | 4 | 4 | 3 |

The four L_hind selection origins are 113, 115, 117, 118; the old-validation one is 118.
Seven origins (100, 102, 104, 105, 107, 109, 111) have 13-week windows that cross the boundary and mix flat and clean weeks.
Old test overlaps confirmation, so these counts are not independent.

### Answer 3. Is E4.1 unblocked under the standard protocol

No, it stays blocked.

| Definition | Trusted fit origins in selection | Required | Gate |
| --- | ---: | ---: | --- |
| L_hind | 4 | 8 | Blocked |
| L_real | 0 | 8 | Blocked |
| P (primary) | 0 | 8 | Blocked |

It is blocked for two independent reasons: trust is not confirmed (T1 literal and T4), and fewer than 8 trusted selection origins exist under every definition.
Even the most lenient definition gives 4, and its 13-week windows lie in the series-entry burst.
The 6 buffer origins cannot be added to the fit, because their windows reach into the holdout weeks.

### Answer 4. Least-bad alternative that respects no-leakage

Keep E4.1 blocked under the standard protocol, and do not call any run complete under it.
If a Client 0 level scalar must still be tried, the least-bad design is a non-standard, confirmation-informed walk-forward, called E4.1-WF here:

- One variant only: an expanding-window ratio of summed actuals to summed forecasts over matured fit origins, with no tuned parameter.
- An evaluated origin o may use only fit origins p with p + 13 <= o, so every label in the fit is fully observed before o.
- Fit origins use L_real (p >= 120), which gives at least 8 matured fits from origin 146; P gives them only from origin 165.
- Evaluate only origins with at least 8 matured fit origins, and report Client 0 on selection and old validation as n/a.
- Log every confirmation look, use at most one design revision, and label the result confirmation-informed (AGENTS.md exception of 2026-11-29).

| Fit definition | First evaluated origin | Evaluated origins (confirmation) | Of which old test |
| --- | ---: | ---: | ---: |
| L_hind | 139 | 18 | 3 |
| L_real (recommended) | 146 | 14 | 2 |
| P | 165 | 4 | 1 |

Limits: only origin 131 has a fit made purely from selection-era labels (4 fit origins, below 8), so every evaluated origin of E4.1-WF uses confirmation labels in its fit; the 14 origins overlap heavily and are about 2 independent windows; the earliest fit forecasts come from 8 to 25 weeks of clean history, so the scalar partly measures cold-start error.
Because of these limits, the walk-forward result can inform a decision but cannot pass the standard gate G.

## 3. Verification level

Tested: the script ran end to end on weeks <= 130 only, with Vietnamese terminal output and a JSON copy.
Partially verified: the trust verdict rests on 19 clean weeks, so T2b to T5 have little power; no holdout week was read.
No training, no change to data or forecasts.
