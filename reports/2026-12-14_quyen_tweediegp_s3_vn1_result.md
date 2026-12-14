# Reproduce following the paper [3] Damato, Azzimonti & Corani (2025): TweedieGP on VN1, row S3, seed 0

## Scope and deviations

- Reproduction of the author pipeline: VN1 row S3 only, author per-series code, one run (seed 0), scored on the origin-specific ADI > 1.32 subset (73,183 series-origin pairs, 13 forecast weeks each).
- Eight old-split origins: validation 79, 92, 105, 118 (labelled 2022Q1..2022Q4) and test 131, 144, 157, 170 (labelled 2023Q1..2023Q4).
- The configuration was locked before running; nothing was tuned and there was no selection.
- Validation was scored and saved first; test was scored exactly once afterwards.
- Deviation: one seed instead of the team's three.
- Deviation: only row S3 (no V2, S1, S2, price-reuse rows).
- Deviation: Kaggle torch 2.11 (Python 3.13) instead of the pinned torch 2.2.0; gpytorch 1.11 and linear_operator 0.6.1 are pinned.
- Deviation: per-fit seed is seed * 1,000,003 + global series index.
- n_samples=1 instead of 50,000 was shown to give point-identical forecasts (max absolute difference 0 on 20 fits).
- Price conversion and the revenue target were added by the team, they are not in the author code.
- The author code trains all series and uses ADI only for evaluation (main cohort ADI > 1); the team subset uses ADI > 1.32, so the numbers are not directly comparable with the paper.

## Coverage and status

- Eight shards (s0..s4 of the original kernels, s5..s7 of the seed-0 kernels), 297 seed-0 checkpoints.
- 73,183 series-origin fits, all status `ok`; no deadline stops; no kernel tracebacks.
- Assembled 8 files, 951,379 rows, no duplicate (id, origin, week), all yhat finite (`coverage_seed0.json`).
- Scorer checks that every manifest series is present and that week dates match the origin.

## Validation (old split, origins 79, 92, 105, 118)

| Group | MAE% | Bias% | VN1 |
| --- | ---: | ---: | ---: |
| Full subset | 69.59 | -21.72 | 94.36 |
| Client 0 | 84.23 | -11.39 | 96.98 |
| Other 45 clients | 69.37 | -22.22 | 94.64 |

Client 0 trust: only origin 118 has trusted Client 0 labels (reports/2026-11-29_e4_0_client0_label_trust.md).
The scorer excludes flat-period cells, so Client 0 here has cells at origins 105 and 118 only; read it with that caveat.

| Origin (team quarter) | MAE% | Bias% | VN1 |
| --- | ---: | ---: | ---: |
| 79 (2022Q1) | 75.34 | 6.10 | 81.43 |
| 92 (2022Q2) | 61.46 | -23.03 | 84.49 |
| 105 (2022Q3) | 68.67 | -23.78 | 92.45 |
| 118 (2022Q4) | 72.88 | -46.18 | 119.05 |

Target calendar quarter (all quarters have fewer than 3 origins; every listed quarter is a partial horizon crossing a boundary):

| Quarter | Origins | MAE% | VN1 |
| --- | ---: | ---: | ---: |
| 2022Q1 | 1 | 75.00 | 82.69 |
| 2022Q2 | 2 | 70.09 | 87.73 |
| 2022Q3 | 2 | 68.84 | 97.61 |
| 2022Q4 | 2 | 74.16 | 111.77 |
| 2023Q1 | 1 | 76.61 | 130.16 |

## Test (old split, origins 131, 144, 157, 170; scored once)

| Group | MAE% | Bias% | VN1 |
| --- | ---: | ---: | ---: |
| Full subset | 64.37 | -17.98 | 82.35 |
| Client 0 | 60.62 | -14.69 | 75.31 |
| Other 45 clients | 64.57 | -18.06 | 82.63 |

| Origin (team quarter) | MAE% | Bias% | VN1 |
| --- | ---: | ---: | ---: |
| 131 (2023Q1) | 73.88 | -0.95 | 74.84 |
| 144 (2023Q2) | 60.91 | -8.23 | 69.14 |
| 157 (2023Q3) | 59.98 | -27.70 | 87.68 |
| 170 (2023Q4) | 62.73 | -35.02 | 97.75 |

| Quarter | Origins | MAE% | VN1 |
| --- | ---: | ---: | ---: |
| 2023Q1 | 1 | 72.74 | 74.02 |
| 2023Q2 | 2 | 75.01 | 80.43 |
| 2023Q3 | 2 | 61.56 | 84.58 |
| 2023Q4 | 2 | 64.47 | 97.15 |
| 2024Q1 | 1 | 66.55 | 102.24 |

## Matched control

- No V2-row or other-model forecasts in the team CSV format exist locally, so no matched Before/After control could be computed.
- The team files are not yet shared; no new model was run.
- Verdict: this is a single reproduction run, not a paired experiment.

## Ghi chú cho Sheet

- Kiểm tra (trung bình 4 mốc test) / Xác thực (trung bình 4 mốc val): 82,35 (94,36)
- Điểm theo quý: 2022Q1 81,43; 2022Q2 84,49; 2022Q3 92,45; 2022Q4 119,05; 2023Q1 74,84; 2023Q2 69,14; 2023Q3 87,68; 2023Q4 97,75
- Reproduce theo bài báo [3]: mã gốc, pipeline S3, 1 lần chạy (seed 0), chấm trên tập con ADI>1,32 (†)

## Reproducibility

```bash
for i in 5 6 7; do kaggle kernels output quyenuit24/vn1-tweediegp-s3-s${i}of8-seed0 -p kaggle_tweediegp/pulled_paper_scope/s3-s${i}of8-seed0 -o; done
.venv/Scripts/python.exe kaggle_tweediegp/assemble_seed0.py --pulled kaggle_tweediegp/pulled_paper_scope --out results/quyen_tweediegp_paper_scope/vn1_s3_seed0
D=results/quyen_tweediegp_paper_scope/vn1_s3_seed0/du_bao
.venv/Scripts/python.exe scripts/quyen_score_subset.py $D --split val --json-out results/quyen_tweediegp_paper_scope/score_val_s3_seed0.json
.venv/Scripts/python.exe scripts/quyen_score_subset.py $D --split test --i-understand-holdout --json-out results/quyen_tweediegp_paper_scope/score_test_s3_seed0.json
.venv/Scripts/python.exe scripts/quyen_score_subset_per_origin.py $D --split {val|test} [--i-understand-holdout] --json-out results/quyen_tweediegp_paper_scope/score_{val|test}_s3_seed0_per_origin.json
```
