# V2-row rescore on the ADI>1.32 subset (Quyen task item 5)

## Scope and verdict
Goal: rescore the V2 cell of every model column on the ADI>1.32 subset so it can be compared with the TweedieGP S3 row.
Five of seven columns are scorable from local files and all five reproduce the team sheet on the full series set within 0.02 points.
Moirai FT and TiRex have no local forecasts and are not scored.

## Naming caveat
The team sheet "V2 row" is the published group-blend control of the old-split run (variant `V0` inside `scripts/final_old_split_run.py`, forecast key `gbm_v0`).
It is not the E12 variant that the same script calls `V2`.
The sheet numbers were reproduced with `gbm_v0`, not with `gbm_v1` or `gbm_v2` (those give different scores, for example GBM test 55.18 and 54.26).

## Inventory
Source for every scorable column: `kaggle_final_old_split/pulled/final_old_split/du_bao/` (15053 series in `meta.npz` order, 13 weeks, revenue units, float32, 8 origins).
Static file `o<origin>_static.npz` holds `naive`, `tsb`, `c2`, `group`, `actual`, `valid`; seed files `o<origin>_s<0,1,2>.npz` hold `gbm_v0/v1/v2`.

| Column | Local V2 forecast | Seeds | Note |
| --- | --- | --- | --- |
| Naive | `naive` in static file | 1 (deterministic) | exact |
| TSB | `tsb` (alpha 0.2) in static file | 1 (deterministic) | exact |
| GBM | `gbm_v0` in seed files | 0, 1, 2 | scores averaged over seeds |
| Chronos-2 | `c2` in static file | 1 | zero-shot, exact |
| Trộn | group blend (`trong_so_tron.json`) of `gbm_v0`, `c2`, `naive`, `tsb` | GBM averaged over 3 seeds first | see below |
| Moirai FT | none | - | not found |
| TiRex | none | - | not found |

Search for Moirai FT and TiRex covered all repo folders, the `ket_qua/Quyen` parquet files (Chronos-2, ModernTCN, TiDE, TimeXer, xLSTM only), `results/goi_demo_VN1.zip` names, the Kaggle `pulled` folders and `origin/Huy` (git).
They only appear in planning text (`ket_qua/Quyen/bao_cao.md`, audit logs, Huy's `danh_sach.md`) and never as forecast files.
The team plan says Moirai FT is one fine-tune per origin on GPU and TiRex needs a GPU with compute capability 8.0 or higher, so both must be run on Kaggle (or by their owners) before they can be rescored.

## Reproduction check (full series set, old split)
The scorer is `scripts/quyen_score_subset.py --no-subset` (revenue-weighted MAE% + |Bias%| per origin, flat-period cells excluded, averaged over four origins, then over seeds), reading team-format CSVs exported by `scripts/quyen_v2_export_forecasts.py`.
Tolerance: 0.02 points on both numbers.

| Column | Sheet test (val) | Recomputed test (val) | Diff test / val | Verdict |
| --- | ---: | ---: | ---: | --- |
| Naive | 65.38 (68.62) | 65.378 (68.615) | -0.002 / -0.005 | PASS |
| TSB | 70.32 (77.52) | 70.318 (77.522) | -0.002 / +0.002 | PASS |
| GBM | 57.58 (57.85) | 57.580 (57.855) | -0.000 / +0.005 | PASS |
| Chronos-2 | 55.16 (63.22) | 55.158 (63.219) | -0.002 / -0.001 | PASS |
| Trộn | 52.54 (57.85) | 52.552 (57.852) | +0.012 / +0.002 | PASS |


Trộn needs a note.
Scoring the 3-seed average of the blend scores gives 52.73 (57.98), which does not match the sheet.
Applying the blend to the seed-averaged GBM forecast gives 52.55 (57.85), which matches (sheet 52.54 and 57.85).
So the sheet Trộn cell is the blend of the 3-seed mean GBM forecast, and that is what is scored here.
Seed 0 alone gives 52.13 (58.12), which is the published 52.14 reproduction check.
The GBM and Trộn val values are genuinely both 57.85 (57.855 and 57.852 unrounded), so the sheet is not a copy error.
GBM per-seed full-set scores: test 56.62, 57.28, 58.84 (mean 57.58); val 58.08, 58.07, 57.42 (mean 57.86 by script, 57.855 by scorer).

## Subset scores (VN1, lower is better)
Same subset manifest (`results/quyen_tweediegp_subset/t2_eligible_by_origin.csv`), same scorer and same cell mask as `results/quyen_tweediegp_paper_scope/score_*_s3_seed0*.json`.
Per-origin columns are the team quarters of the cutoff (o79 = 2022Q1 ... o170 = 2023Q4); horizons can cross a quarter boundary, so these are origin scores, not calendar-quarter scores.
Calendar target-quarter MAE and VN1 with origin counts and partial flags are in `results/quyen_v2_subset_rescore/V2_<COLUMN>.json` (`calendar_quarters`).
The TweedieGP row is a single seed 0 and the GBM row averages three seeds, so GBM seed 0 alone is also given below.


Subset, test (2023 holdout):

| Column | Full subset | Client 0 | Other 45 | o131 | o144 | o157 | o170 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive | 70.30 | 91.09 | 70.50 | 93.20 | 53.92 | 59.71 | 74.37 |
| TSB | 77.36 | 93.09 | 77.85 | 109.37 | 70.42 | 57.62 | 72.01 |
| GBM | 65.06 | 76.91 | 64.66 | 59.38 | 68.12 | 54.09 | 78.64 |
| Chronos-2 | 62.40 | 67.66 | 62.72 | 61.24 | 53.78 | 63.84 | 70.73 |
| Trộn | 58.91 | 69.11 | 58.65 | 58.87 | 60.15 | 55.14 | 61.47 |
| TweedieGP S3 (seed 0) | 82.35 | 75.31 | 82.63 | 74.84 | 69.14 | 87.68 | 97.75 |

Subset, val (2022 validation):

| Column | Full subset | Client 0 | Other 45 | o79 | o92 | o105 | o118 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive | 79.32 | 137.81 | 78.56 | 87.15 | 60.21 | 67.74 | 102.18 |
| TSB | 87.86 | 121.63 | 87.47 | 120.95 | 63.37 | 66.68 | 100.43 |
| GBM | 66.89 | 117.37 | 67.07 | 64.71 | 61.23 | 62.43 | 79.17 |
| Chronos-2 | 75.42 | 138.38 | 75.83 | 66.54 | 65.05 | 70.71 | 99.40 |
| Trộn | 67.34 | 114.27 | 67.53 | 63.41 | 59.01 | 62.43 | 84.50 |
| TweedieGP S3 (seed 0) | 94.36 | 96.98 | 94.64 | 81.43 | 84.49 | 92.45 | 119.05 |

Label trust: Client 0 labels are trusted only at validation origin 118, so the validation Client 0 column above (origins 105 and 118 only) is weak evidence.
Client 0 at origin 118 alone: Naive 95.82, TSB 78.72, GBM 85.60, Chronos-2 73.32, Trộn 69.22, TweedieGP S3 99.68.
Test Client 0 uses all four origins.
Origins 79 and 92 have no Client 0 series in the subset, so val Client 0 averages two origins.
GBM seed 0 alone on the subset: test 64.66, val 67.54 (seeds 0,1,2 val 67.54, 66.84, 66.28; test 64.66, 65.10, 65.41).

Reading: on this subset every scored V2 column beats TweedieGP S3 (82.35 test, 94.36 val), the best being Trộn (58.91 test, 67.34 val).
The only cells where S3 is competitive are Client 0 on test (75.31) against Naive, TSB and GBM.
The subset is harder than the full set for every column (for example Trộn 52.55 to 58.91 on test), which is expected for ADI>1.32 series.

## Missing columns
| Column | Reason |
| --- | --- |
| Moirai FT | No forecast file exists locally or on `origin/Huy`; needs GPU fine-tuning per origin (8 origins, seed 0). |
| TiRex | No forecast file exists locally; needs a GPU with compute capability 8.0 or higher (Kaggle T4 is 7.5). |

## Ghi chú cho Sheet
- Naive: V2 chấm trên tập con †: 70,30 (79,32). Theo quý (mốc cắt) test: 2023Q1: 93,20; 2023Q2: 53,92; 2023Q3: 59,71; 2023Q4: 74,37. Theo quý (mốc cắt) val: 2022Q1: 87,15; 2022Q2: 60,21; 2022Q3: 67,74; 2022Q4: 102,18.
- TSB: V2 chấm trên tập con †: 77,36 (87,86). Theo quý (mốc cắt) test: 2023Q1: 109,37; 2023Q2: 70,42; 2023Q3: 57,62; 2023Q4: 72,01. Theo quý (mốc cắt) val: 2022Q1: 120,95; 2022Q2: 63,37; 2022Q3: 66,68; 2022Q4: 100,43.
- GBM: V2 chấm trên tập con †: 65,06 (66,89). Theo quý (mốc cắt) test: 2023Q1: 59,38; 2023Q2: 68,12; 2023Q3: 54,09; 2023Q4: 78,64. Theo quý (mốc cắt) val: 2022Q1: 64,71; 2022Q2: 61,23; 2022Q3: 62,43; 2022Q4: 79,17.
- Chronos-2: V2 chấm trên tập con †: 62,40 (75,42). Theo quý (mốc cắt) test: 2023Q1: 61,24; 2023Q2: 53,78; 2023Q3: 63,84; 2023Q4: 70,73. Theo quý (mốc cắt) val: 2022Q1: 66,54; 2022Q2: 65,05; 2022Q3: 70,71; 2022Q4: 99,40.
- Trộn: V2 chấm trên tập con †: 58,91 (67,34). Theo quý (mốc cắt) test: 2023Q1: 58,87; 2023Q2: 60,15; 2023Q3: 55,14; 2023Q4: 61,47. Theo quý (mốc cắt) val: 2022Q1: 63,41; 2022Q2: 59,01; 2022Q3: 62,43; 2022Q4: 84,50.

## Files
- `scripts/quyen_v2_export_forecasts.py` exports the V2-row forecasts to team-format CSVs (not committed, regenerated in seconds).
- `scripts/quyen_score_subset.py` gained `--no-subset`, `--model` and `--per-origin-out`; test in `tests/test_quyen_score_subset.py`.
- `scripts/quyen_v2_build_report.py` builds the per-column JSONs and tables.
- `results/quyen_v2_subset_rescore/`: `full_*.json` (reproduction), `subset_*.json`, `V2_<COLUMN>.json`, `S3_reference.json`, `tables.md`.

## Update 2026-12-16: team forecasts for Chronos-2 (Vi), TiRex (Vi) and Moirai FT (Dang)
Three teammate zips were extracted as untrusted data into `external/team_forecasts/{vi_chronos2,vi_tirex,dang_moirai}/` (local only, excluded via `.git/info/exclude`, not committed).
Extraction used `scripts/quyen_safe_unzip.py` (rejects `..`, absolute paths and symlinks); no entry was unsafe, and no file from the zips was executed or imported.
Only CSV and JSON files were read as data, with `python -I`.

### Inventory
| Zip | Entries | Format | Rows present | V2 files |
| --- | ---: | --- | --- | --- |
| Vi Chronos-2 | 146 | wide: `unique_id` + 13 date columns, revenue units, 15053 series | F1, F2, L1, O1-O5, P1-P5, S1-S3, V2, Z1 (8 quarters each, seed 0) plus `scores.json`, `log_chronos2.txt` | `V2_Chronos-2_<YYYYQn>_0.csv`, 8 origins |
| Vi TiRex | 156 | wide, same layout | same 19 rows as Chronos-2 plus 5 score JSONs, `star_S2.json`, 5 logs | `V2_TiRex_<YYYYQn>_0.csv`, 8 origins |
| Dang Moirai FT | 16 | long: `id, origin (date), week, yhat`, revenue units | S1 and V2 only | `V2_MoiraiFT_<YYYYQn>_0.csv`, 8 origins |

Other rows (F*, L1, O*, P*, S*, Z1) were noted but not scored here.
`scripts/quyen_v2_convert_team.py` validates and converts each V2 file to the scorer format (integer origin index) and checks, per origin: series set equals `meta.npz` (15053), the 13 dates equal origin..origin+12, yhat is finite and non-negative.
All 24 files (3 sources x 8 origins) passed every check (15053 series, minimum yhat 0, no negatives, no missing or extra ids).

### Reproduction check (full series set, old split)
| Column | Sheet test (val) | Recomputed test (val) | Diff test / val | Verdict |
| --- | ---: | ---: | ---: | --- |
| Chronos-2 (Vi file) | 55.16 (63.22) | 55.190 (63.178) | +0.030 / -0.042 | FAIL (tolerance 0.02) |
| TiRex | 55.86 (64.15) | 55.863 (64.155) | +0.003 / +0.005 | PASS |
| Moirai FT | 58.96 (67.24) | 58.963 (67.239) | +0.003 / -0.001 | PASS |

Vi's Chronos-2 V2 file reproduces Vi's own `scores.json` (55.19 and 63.18) but not the team sheet.
It is not identical to the `c2` forecast already used for the Chronos-2 column (which reproduces the sheet at 55.158 and 63.219): per-origin relative L1 difference is 0.03% to 1.5%, up to 69% of cells differ by more than 0.01 at late origins, and the largest absolute difference is 38620 revenue units (origin 118).
This looks like a re-run with different numerics rather than a units or alignment problem, since ids, dates and scale all match.
The Vi Chronos-2 file is therefore not used for any subset score, and the Chronos-2 column keeps the existing `c2` result.

### Subset scores (VN1, lower is better)
Same manifest, scorer and cell mask as the earlier columns.
The Moirai FT and TiRex cells are single seed 0 runs.

Subset, test (2023 holdout):

| Column | Full subset | Client 0 | Other 45 | o131 | o144 | o157 | o170 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive | 70.30 | 91.09 | 70.50 | 93.20 | 53.92 | 59.71 | 74.37 |
| TSB | 77.36 | 93.09 | 77.85 | 109.37 | 70.42 | 57.62 | 72.01 |
| GBM | 65.06 | 76.91 | 64.66 | 59.38 | 68.12 | 54.09 | 78.64 |
| Chronos-2 | 62.40 | 67.66 | 62.72 | 61.24 | 53.78 | 63.84 | 70.73 |
| TiRex | 63.46 | 65.56 | 64.02 | 63.29 | 55.09 | 63.79 | 71.65 |
| Moirai FT | 64.39 | 67.34 | 64.83 | 66.44 | 52.83 | 63.60 | 74.67 |
| Trộn | 58.91 | 69.11 | 58.65 | 58.87 | 60.15 | 55.14 | 61.47 |
| TweedieGP S3 (seed 0) | 82.35 | 75.31 | 82.63 | 74.84 | 69.14 | 87.68 | 97.75 |

Subset, val (2022 validation):

| Column | Full subset | Client 0 | Other 45 | o79 | o92 | o105 | o118 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive | 79.32 | 137.81 | 78.56 | 87.15 | 60.21 | 67.74 | 102.18 |
| TSB | 87.86 | 121.63 | 87.47 | 120.95 | 63.37 | 66.68 | 100.43 |
| GBM | 66.89 | 117.37 | 67.07 | 64.71 | 61.23 | 62.43 | 79.17 |
| Chronos-2 | 75.42 | 138.38 | 75.83 | 66.54 | 65.05 | 70.71 | 99.40 |
| TiRex | 76.26 | 115.43 | 76.47 | 65.83 | 67.66 | 69.76 | 101.79 |
| Moirai FT | 78.52 | 116.35 | 78.71 | 74.44 | 68.42 | 67.03 | 104.20 |
| Trộn | 67.34 | 114.27 | 67.53 | 63.41 | 59.01 | 62.43 | 84.50 |
| TweedieGP S3 (seed 0) | 94.36 | 96.98 | 94.64 | 81.43 | 84.49 | 92.45 | 119.05 |

Val Client 0 is weak evidence (origins 105 and 118 only); at the trusted origin 118 alone TiRex scores 86.35 and Moirai FT 90.08 (Chronos-2 73.32, Trộn 69.22, TweedieGP S3 99.68).
Calendar target-quarter MAE and VN1 are in `results/quyen_v2_subset_rescore/V2_TIREX.json` and `V2_MOIRAI.json`.
No `V2_C2_vi.json` was written because that column failed the reproduction check.

Reading: all seven columns beat TweedieGP S3 on the full subset in both splits (test 58.91 to 77.36 against 82.35, val 66.89 to 87.86 against 94.36).
TiRex and Moirai FT sit between Chronos-2 and the baselines on the subset, and neither beats the group blend Trộn.
Only Client 0 on test has S3 (75.31) competitive with the weaker columns, and TiRex (65.56) and Moirai FT (67.34) beat it there.

## Ghi chú cho Sheet (cột mới)
- TiRex: V2 chấm trên tập con †: 63,46 (76,26). Theo quý (mốc cắt) test: 2023Q1: 63,29; 2023Q2: 55,09; 2023Q3: 63,79; 2023Q4: 71,65. Theo quý (mốc cắt) val: 2022Q1: 65,83; 2022Q2: 67,66; 2022Q3: 69,76; 2022Q4: 101,79.
- Moirai FT: V2 chấm trên tập con †: 64,39 (78,52). Theo quý (mốc cắt) test: 2023Q1: 66,44; 2023Q2: 52,83; 2023Q3: 63,60; 2023Q4: 74,67. Theo quý (mốc cắt) val: 2022Q1: 74,44; 2022Q2: 68,42; 2022Q3: 67,03; 2022Q4: 104,20.

The "Missing columns" section above is superseded: TiRex and Moirai FT are now scored.
