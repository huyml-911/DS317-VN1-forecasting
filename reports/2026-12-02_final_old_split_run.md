# Final run on the old split: report GBM with the best findings (pre-registration, 2026-12-02)

Status: pre-registered and committed before any implementation, dataset upload or kernel push.
Decision of the project owner: there is no time for further tuning.
The GBM component of the final group blend is run once with the best validated finding and scored on the old-split test origins.
The owner explicitly authorizes the single holdout look of the old split (the four 2023 test origins) for this run.

## 1. Scope

- Old split only. Training weeks 0 to 130 (131 weeks, to 2023-01-02) define the validation period.
- Validation origins (week index): 79, 92, 105, 118 (2022-01-10, 2022-04-11, 2022-07-11, 2022-10-10). They selected the model, the hyperparameters and the blend weights before this run.
- Test origins: 131, 144, 157, 170 (2023-01-09, 2023-04-10, 2023-07-10, 2023-10-09), scored only after the configuration is frozen here.
- At each origin the model sees only weeks before the origin. One GBM per origin. Group labels, flags and features are recomputed from data before the origin.
- Every variant is scored on the same series x week cells.
- Not run: the new-split protocol (29 selection origins and 22 confirmation origins) was not run for lack of time.
  The 22 confirmation origins are not scored, printed, loaded or inspected.
  Under AGENTS.md this experiment is therefore incomplete.
- The runner loads labels only for the eight listed origins and fails if any other origin is requested.

## 2. Frozen variants (no search, no tuning)

Engine: scikit-learn 1.8.0 HistGradientBoostingRegressor (not XGBoost, no tuned hyperparameters).
Configuration: Poisson loss, 250 iterations, learning rate 0.07, 63 leaves, minimum 100 samples per leaf, L2 1.0, sample weight (series scale)^0.5, 54 published features.
Blend weights: the published ones, `mo_hinh/trong_so_tron.json` of `results/goi_demo_VN1.zip`, for every variant.
Chronos-2 (median), naive and TSB 0.2 are the saved final-baseline inputs, identical for every variant.

| Variant | Definition | Seeds |
| --- | --- | --- |
| V0 | Published control: original row rule (grid origins t <= o - 13), no E9.1 | 0 (headline Before and reproduction gate), 1, 2 (same-seed controls) |
| V1 | V0 + E9.1 fresh partial-horizon rows (the only validated change; headline) | 0, 1, 2 |
| V2 | V1 + E12 Client 0 trusted-label training rows (exploratory); only the GBM forecasts of Client 0 change, all other series byte-identical to V1 | 0, 1, 2 |

Note on V0 seeds 1 and 2: the brief names V0 with seed 0.
AGENTS.md requires Before and After to share the seed, so the pairs of seeds 1 and 2 need same-seed controls.
These two extra control runs are added and do not change any frozen setting.

One factor per pair: V1 versus V0 (E9.1), V2 versus V1 (E12).
E12 uses the causal boundary B_o of `scripts/e12_client0_trusted_label.py` unchanged (computed from Client 0 sales at weeks below o).

## 3. Gates built into the kernel

1. Data fingerprint of the revenue matrix equals the published model fingerprint.
2. V0 seed 0 must reproduce full VN1 58.12 on validation and 52.14 on test within 0.01. The validation gate runs before any test fit; the test gate runs right after the V0 test forecasts. If either fails the kernel stops and nothing is interpreted.
3. Leakage tests (E9.1 style, origins 118, 131, 170): eligible training rows and features are unchanged when all values at weeks at or after the origin are replaced by random numbers, with a sensitivity check.
4. Boundary leakage test for E12 (B_o unchanged by randomising weeks at or after the origin, sensitive to an artifact week).
5. Byte-identical assertion: V2 blend forecasts equal V1 outside Client 0.
6. Origin guard: any origin outside the eight listed fails the run.

## 4. Scoring definitions

- VN1 of one origin = MAE% + |Bias%| on actual-revenue weights, averaged over origins. Percent units.
- Valid cells exclude the Client 0 flat period (scoring mask of the project).
- Client 0 (trusted labels only): cells with target week index at least 112 (2022-08-29), which is exactly the complement of the flat mask; an origin counts only if Client 0 has positive scored actual revenue.
- Other 45 clients: all clients except Client 0.
- Top 10 revenue-share clients: shares from weeks 0 to 130.
- Client 18 split into warehouse 177 and the rest; Client 14, 22, 30.
- Horizon buckets h1-3, h4-6, h7-9, h10-13.
- Quarterly: each forecast week (labelled by its Monday) goes to its calendar quarter; weekly errors are aggregated within origin and quarter with actual-revenue weights; VN1 = quarterly MAE + |quarterly signed bias|; averaged over origin-level scores; contributing origins shown, quarters with fewer than three origins flagged, partial horizons crossing a quarter boundary marked.
- One table per pair with metrics as rows and Before and After as columns, for validation and for test. V1 and V2 also report the 3-seed mean and the seed spread (min to max of the per-seed deltas).

## 5. Decision language (fixed now)

Evaluated on full VN1, separately on validation and on test, headline on test.
Delta is After minus Before, using the mean over seeds 0, 1, 2 of the same-seed pairs.

- helped: mean delta <= -0.30 pp and the delta is negative for every seed.
- did not help: mean delta >= +0.30 pp and positive for every seed.
- otherwise: no conclusion. Differences below about 0.3 pp are within seed noise and no conclusion is drawn from a gain below seed noise.
- V2 is exploratory and never headline.
- Nothing is tuned after the test look. No threshold, variant or weight changes after results exist.

## 6. Frozen pipeline hashes (sha256)

| File | sha256 |
| --- | --- |
| scripts/e9_1_fresh_rows.py | 6b4ce44cb62ca556a9685d1e4838396e52967d0de8572954e2ef036163316358 |
| scripts/e12_client0_trusted_label.py | 20dc1bf079e832866754be8bb317552991e6e3f9ced877942a763d68fee884d6 |
| scripts/e9_8_client18_branch.py | 292105e0cc8d9ee55efa08253893a40fe349df01fccc239dc62244eefa116620 |
| kaggle_final_baseline/dataset/bundle.zip (demo package members) | a4a21ee31ef1cc964adb64e4452c0074b2bf35c77349cac22886db0b52b22472 |
| bundle scripts/06_forecast.py | acfe0c42485aa0eaf4def8f6e43161b1fab2bd52e0e2a292a2f2de4212cf186b |
| bundle scripts/07_forecast_v2.py (demo version; the workspace file differs and is not used) | 0605fd7b41183d6ed9734abfc74341a437d6ed87b40d7858262235d079d41dc6 |
| bundle thu_nghiem_toi_uu/b1_thanh_phan.py | 23bf3fcdf02bb7dfde22b35d4aff08d85b51d951c374d2f8c982e511eac61099 |
| bundle mo_hinh/trong_so_tron.json | 7c3d69dd4b8f2ebebce43a8eae2cf6d00c8823a75a6fe27bb9e0bdaed3445c4b |
| bundle mo_hinh/thong_tin_mo_hinh.json | 683fdade3c1c6ffa73fe589951dafab874afe02103983f565a2ad7628bb547f6 |
| bundle clean/vn1_long.parquet | f7a328f23d183f5bb32e951bb16dbeda2e72247b592177af3ee46b0618cc5ded |

The hashes of the new files (`scripts/final_old_split_run.py`, the kernel runner, the final dataset zip) do not exist yet.
They are appended in section 8 in the implementation commit, before the dataset is uploaded or the kernel pushed.

## 7. Expected compute

Features for about 50 grid origins, then 72 GBM fits (V0, V1, V2 times 3 seeds times 8 origins) at about one minute each on a Kaggle CPU kernel, roughly 1.5 to 2.5 hours in total.

## 8. Freeze addendum and execution status

### 8.1 Freeze addendum (implementation commit, before upload and push)

| File | sha256 |
| --- | --- |
| scripts/final_old_split_run.py | 4f34695b9f24dba39f52219457da9913334661263f5e464395f556a17a850747 |
| kaggle_final_old_split/kernel/runner.py | deb4633484ac77c911d5bc235a3364968a57995af75f5c072e6bc5ff8f3e1d0b |
| kaggle_final_old_split/kernel/kernel-metadata.json | cde58cab104fcec573516cdcb7c0f6592322740658c4fdf30dd28a0ac5496233 |
| kaggle_final_old_split/make_bundle.py | 3e869ae10d2788a4bd83b4182544b3f1e5cc47a9f096f32644e7ef6e6362d978 |
| dataset zip final_old_split_source.zip (not committed) | 0afc90cea0f72753b4ef4e06154377fe2117f4c9defc8afdfbfbf8bb9ef59fb2 |

The dataset holds data through 2024-01-01 and the saved Chronos-2 median arrays of the eight allowed origins only (only the `chronos2` array of those eight files was opened).
Local selftest on synthetic data passed (guards, gates, leakage tests, end-to-end train with 3 seeds and 8 origins, V2 byte-identical to V1 outside Client 0, report tables and decision rule).
The gate-failure path is covered by a unit check of the gate function; the kernel raises SystemExit when a gate fails.

### 8.2 Execution status

- Dataset `quyenuit24/vn1-final-old-split-source-20261202` uploaded (private) and reported ready.
- Kernel `quyenuit24/vn1-final-old-split-cpu` (version 1, CPU, private) pushed.
- Status returned by Kaggle about 20 seconds after the push: `KernelWorkerStatus.RUNNING`.
- Nothing is pulled, scored or interpreted until the status is COMPLETE.
- Next step: pull `/kaggle/working/final_old_split/` and run `scripts/final_old_split_run.py report`, then append the tables and the decision to this file.
