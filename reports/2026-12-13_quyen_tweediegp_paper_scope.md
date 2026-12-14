# Quyền TweedieGP: paper-scope run, 2026-12-13

## Scope decision

The user decided to reproduce following the paper [3] Damato, Azzimonti & Corani (2025): author code, S3 pipeline, single run.
This replaces the full team assignment for Quyền's TweedieGP work.
No results exist yet; this report records the plan, deviations and execution status only.

## What is run

- VN1 row S3 only, seed 0 only.
- Author per-series code (existing `kaggle_tweediegp` runner) with n_samples=1.
- Eight old-split origins: 79, 92, 105, 118, 131, 144, 157, 170.
- Series: the ADI > 1.32 subset, 73,183 series-origin pairs in total, 13 forecast weeks each (951,379 forecast rows).
- Full M5 reproduction: 30,490 series, `kaggle_m5_tweediegp` pipeline, seed scheme as already built.

## What differs from the team assignment

- One seed instead of three.
- Only row S3; rows V2, S1, S2 and the price-reuse rows are not run.
- Reason: the full assignment costs about 225 kernel-hours.
- The batched-GPU speed-up idea is cancelled.

## Known deviations from the paper setup

- Kaggle provides torch 2.11 (Python 3.13) instead of the pinned torch 2.2.0; gpytorch 1.11 and linear_operator 0.6.1 are pinned.
- The per-fit seed is seed * 1,000,003 + global series index, so seeds do not collide across series.
- n_samples=1 instead of 50,000 was shown not to change point forecasts (max absolute difference exactly 0 on 20 fits).
- M5 uses 200 inducing points, following the paper Appendix A.
- M5 per-series seed is 42 + series index.

## Execution layout

- Shard i of 8 handles chunks (250 series) with chunk_index % 8 == i, per origin.
- Shards 0-4 are the already running kernels `quyenuit24/vn1-tweediegp-s3-s{0..4}of8` (seeds 0, 1, 2; seed 0 chunks run first; started about 21:18 on 2026-12-13; expected end 05:30-06:30).
- Shards 5, 6, 7 are new kernels `quyenuit24/vn1-tweediegp-s3-s{5,6,7}of8-seed0` (seed 0 only).
- Local coverage check of the shard function: shards hold 10,002 / 9,750 / 9,413 / 9,250 / 9,166 / 8,794 / 8,500 / 8,308 series-origin pairs; total 73,183, each pair covered exactly once.
- Kaggle allows five concurrent CPU sessions, so the launcher `kaggle_tweediegp/paper_scope_launch.py --watch` pushes the queue in strict order: S3 s5, s6, s7, then M5 k0..k7.
- A refused push is retried every 10 minutes; state is in `kaggle_tweediegp/paper_scope_state.json`.

## Pull and assemble commands

```bash
for i in 0 1 2 3 4; do kaggle kernels output quyenuit24/vn1-tweediegp-s3-s${i}of8 -p kaggle_tweediegp/pulled_paper_scope/s3-s${i}of8 -o; done
for i in 5 6 7; do kaggle kernels output quyenuit24/vn1-tweediegp-s3-s${i}of8-seed0 -p kaggle_tweediegp/pulled_paper_scope/s3-s${i}of8-seed0 -o; done
.venv/Scripts/python.exe kaggle_tweediegp/assemble_seed0.py --pulled kaggle_tweediegp/pulled_paper_scope --out results/quyen_tweediegp_paper_scope/vn1_s3_seed0
```

- The assemble step keeps only `S3_o*_s0_c*.npz` checkpoints and writes `S3_TweedieGP_{2022Q1..2023Q4}_0.csv`.
- It exits non-zero unless there are 8 files, 951,379 rows, no duplicate (id, origin, week) and no non-finite yhat.
- M5: pull with `python kaggle_m5_tweediegp/launch.py --pull`, then `python kaggle_m5_tweediegp/assemble.py <pulled> <out>`, then `scripts/m5_tweediegp_score.py`.
- M5 real Kaggle slugs are `quyenuit24/m5-tweediegp-m5-tweediegp-k{K}of8` (double prefix, because Kaggle derives the slug from the title "M5 TweedieGP <name>"); `launch.py --status/--pull` use `plan.remote_slug`. The launcher state file keeps the single-prefix names.
- Do not run `kaggle_m5_tweediegp/launch.py --watch` or `kaggle_tweediegp/launch.py --watch`; they were deliberately stopped and are replaced by the new launcher.

## Execution status

- 2026-12-13 22:38: launcher started; the first push was refused because five CPU sessions are running, retry every 10 minutes.
- No forecasts have been pulled and nothing has been scored.
