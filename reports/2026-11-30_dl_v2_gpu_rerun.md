# E11: Deep Learning Re-run on the Train Side with a Fair Design (Pre-registration, 2026-11-30)

Status: PRE-REGISTERED (sections 1 to 11 frozen); kernel A run and scored on the train side on 2026-11-30 (section 15); phase B not run; holdout not scored.
This file is committed before any E11 forecast exists.
Nothing in it was chosen after looking at an E11 result.
Report tables are produced later by `scripts/e11_dl_v2.py report`.

## 1. Scope and leakage guard

- Origins: the 29 selection origins (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117, 118).
- Old validation origins: 79, 92, 105, 118 (a subset of selection).
- Target weeks are at most 130 (origin 118 plus 12).
  The Kaggle bundle uses the long table bounded to week index 130 (the same bounded table as the E9.1 bundle), so confirmation and old-test labels are not in the bundle at all.
- Never loaded, scored, printed or inspected: the 22 confirmation origins, the four 2023 test origins (131 and later), and any DL report, log or result that holds old-test numbers (`ket_qua/Quyen/` results, `reports/forecast_sl_deep/`, `reports/2026-11-29_e6_*.md`, `kaggle_e6_*`).
- Model choice below uses only the old-validation numbers quoted in `reports/2026-11-30_research_directions_underfit_overfit.md` section 6.3 (train side).
- Runtime of earlier DL fits was read only from the old-validation (`val__*`) cache entries, not from any test entry.
- Client 0 labels are not trusted at any selection or old-validation origin (E4.0), so Client 0 is reported as a separate row and excluded from every gate.
  The gate scope "other 45 clients" excludes Client 0.

## 2. Facts about the current DL design (verified in code, `scripts/10_hoc_sau.py`, `scripts/hoc_sau_mo_hinh.py`)

| Question | Fact |
| --- | --- |
| Direct or recursive | Direct multi-output: `RECURRENT = False`, one head emits 13 values, no feedback of forecasts. |
| Loss | `MAE` or `MSE` (chosen once as `mae_p1` by TiDE on old validation). No Poisson or Tweedie. Validation loss is MAE. |
| Sample weight | (revenue level 13 to 26 weeks before the window)^p with p = 1, normalized to mean 1. |
| Inputs | Only the univariate 52-week window of the series (plus price in the `*_gia` variants). No static category, no calendar feature. |
| Scaling | Local per-series standard scaling (mean and std over the whole history before the origin), `scaler_type` identity inside the model. |
| Retraining | Every origin retrains from scratch. |
| Early stopping | `nf.fit(..., val_size=13)`: the last 13 weeks before the origin are validation only, the net is not refit, so the freshest 13 weeks are never trained on. |
| Seeds | One seed (0). |
| Evaluation so far | Old split only. |
| Training recipe | 2000 max steps, learning rate 1e-3, 3 LR decays, patience 5 checks, check every 100 steps, batch 256, 1024 windows per batch, input 52, series with fewer than 27 weeks are only forecast. |
| Postprocess | Not-launched, dormant and no-price groups (codes 5, 6, 7) forecast 0; negative values clipped to 0. |

Comparison fact for context: the GBM is also direct (one model, `h` as a feature), Poisson loss, scale-free target (revenue over the 13-week mean, clipped to [0, 30]), static client and calendar features, training origins up to o - 13.

## 3. Model families and the architecture choice

DL is treated as a model family and compared with the GBM and the final group blend.
The reference forecasts are the saved `gbm_control`, `c2`, `naive`, `tsb` and `group` arrays of the E9.1 run (`kaggle_e9_1/pulled/e9_1/du_bao/o*.npz`), blended with `trong_so_tron.json` exactly as E9.1 does.
The kernel must reproduce full VN1 58.12 (old validation) and 64.05 (selection) from them within 0.006, otherwise the kernel stops before any DL fit.

Architecture choice (old-validation single-model VN1 quoted in the research report: ModernTCN 75.4, TimeXer 76.9, TiDE 78.8, xLSTM 82.4; GBM single model 64.0):

| Choice | Decision | Reason |
| --- | --- | --- |
| Ladder model A | ModernTCN | Best DL architecture on old validation. |
| Ladder model B | TimeXer | Second best on old validation, and a different family (Transformer), so the ladder is not one architecture's quirk. |
| Dropped | TiDE, xLSTM | Worse on old validation. xLSTM also needs the `xlstm` package and costs 5 to 10 times more GPU time per fit. |
| Rung 4 only | LSTM (stock `neuralforecast.models.LSTM`) | The user asked for a recurrent backbone in the direct versus recursive test. It is not part of the ladder choice. |

At most two architectures are chosen for the ladder, as required.
Rung 4 adds a third architecture for its own pair only.

## 4. Ladder design

One pair changes exactly one factor relative to the previous rung.
Every rung keeps: input window 52, sample weight p = 1 (revenue level 13 to 26 weeks before the window), 2000 max steps, learning rate 1e-3, batch settings of section 2, architecture hyper-parameters of `scripts/10_hoc_sau.py` (ModernTCN: patch 8, stride 4, d_model 64, 2 blocks, large kernel 13, small 5, ffn ratio 2, dropout 0.2, head dropout 0.1; TimeXer: patch 4, d_model 128, 4 heads, 2 layers, d_ff 256, dropout 0.1), the same origins, the same data, the same postprocess, seed 0.

| Rung | Name | Factor changed relative to the previous rung | Exact definition |
| --- | --- | --- | --- |
| R0 | control | none | The current recipe re-run as is: MAE, local standard scaler, val_size 13, early stopping. |
| R1a | scale | Target parameterization | Local scaler off. For each series the target and the whole input history are divided by one scalar s fixed at the origin: s = weighted mean of the last 13 weeks, else the 52-week mean (`base.wmean`, the GBM scale), clipped to [0, 30] after division. The model head ends in softplus (init bias 0.5413, so the start forecast is "equal to the level"). Loss stays MAE (weighted). Series with s = 0 are not modelled and forecast 0. The forecast is the head output times s. |
| R1b | loss | Training loss | MAE is replaced by Poisson deviance on the scaled target (the same objective as the GBM `poisson` loss), `2 (y log(y / mu) - (y - mu))` with mu the softplus output, weighted by the same sample weight. Validation loss stays MAE. |
| R2 | features | Input features | Static categorical embeddings (client, warehouse, product) and four calendar future covariates (sin and cos of ISO week of year over 52, sin and cos of month over 12) are added through the framework (`stat_exog_list` with `cat_exog_list`, `futr_exog_list`). The extra vectors are concatenated to the flattened encoder output before the output head. Products with fewer than 5 series in the training panel share one bucket (no label is used). Embedding size: the framework strategy `fastai`. |
| R3 | staleness | Training data freshness | `val_size = 0`, early stopping off, so the net trains on every week up to origin - 1 (the freshest 13 weeks are now trained on). The step count is fixed from old validation only: the median of `steps_done` of R2 at the four old-validation origins (per model, seed 0), rounded up to a multiple of 100, capped at 2000. The same count is used at every origin. |
| R4 | decoding | Decoding scheme (LSTM only, section 5) | direct versus recursive. |

Why R1a exists: Poisson deviance needs a non-negative, scale-free target, so the loss cannot be changed without changing the target scaling.
R1a isolates the scaling and the positive head, and R1b then changes only the loss.
The pair R0 to R1a changes two coupled things (scaling and positive head); this is stated here and it is the smallest decomposition that keeps R1b a pure loss change.

Chosen defaults stated as assumptions: the framework `PoissonDeviance` is not available, so a point loss class implementing the deviance above is written in `scripts/e11_dl_v2.py`; the `DistributionLoss("Poisson")` was rejected because its point forecast is a 500-draw sample mean (noisy).

Single-seed noise: a change below 0.10 pp of full VN1 is treated as noise.
NN seed noise is probably larger than 0.10 pp, so the seed phase below is part of the gate for any pair claim.

## 5. Rung 4: direct versus recursive decoding

What neuralforecast 3.3.0 supports (checked in the installed package):

| Item | Finding |
| --- | --- |
| `LSTM(recurrent=True)` | Autoregressive: trained with teacher forcing, rolled out one step at a time at inference, feeding its own point output back. Hidden state projected to 1 dimension (`proj_size`), so the recurrence state is small. |
| `LSTM(recurrent=False)` | Not a single-state multi-output head: the MLP decoder reads the last 13 hidden states of the encoder, one per horizon step, so short horizons read older states. This is a framework quirk. |
| `DeepAR` | Stochastic autoregressive with sample paths and a distribution loss. It exists but was not selected (see below). |
| Autoregressive Transformer | None in the package. Only `LSTM`, `GRU`, `DilatedRNN` and `DeepAR` are recurrent. A custom autoregressive TimeXer decoder would be a new architecture, so a Transformer recursive variant is NOT tested. |

Arms (same LSTM backbone settings: 2 layers, 128 hidden, dropout 0.1, decoder 128 by 2; same inputs, R1b scaling and Poisson deviance loss, softplus output, sample weight, val_size 13, early stopping, origins and seeds):

| Arm | Definition |
| --- | --- |
| LSTM-D | stock `LSTM(recurrent=False)`. |
| LSTM-R | stock `LSTM(recurrent=True)`. The single changed factor relative to LSTM-D is `recurrent`. |
| LSTM-F | diagnostic: direct LSTM with a final-state multi-output head (own code, 13 outputs from the last hidden state). Separates the framework quirk of LSTM-D from recursion. |

Point forecast definition (pre-registered): deterministic rollout of the Poisson mean (each step feeds back the softplus mean output), not the mean of sample paths.
DeepAR sample-path means were not run because they need a different distribution loss and sampling, which would change more than one factor.
Reported for LSTM-R, LSTM-D and LSTM-F: error by horizon h1 to h13 (to see compounding), and the share of near-zero outputs at h1 versus h13, where near-zero means forecast below 5 percent of the series scale s (model groups 5, 6, 7 excluded).

## 6. GPU budget (estimate, stated before running)

Earlier fits on a GTX 1660 Ti (old-validation cache entries only): ModernTCN 25 to 81 s, TimeXer 46 to 118 s per origin (about 50 s and 80 s mean).
Per (origin, rung) with both models and the in-sample prediction: about 150 s on a Kaggle T4 (assumed comparable or faster).

| Job | Fits | Estimated hours |
| --- | ---: | ---: |
| Phase A: R0, R1a, R1b, R2, R3 for both models, 29 origins, seed 0 | 290 | 6.0 |
| Rung 4: 3 arms on the subset {66, 79, 92, 105, 118}, seeds 0, 1, 2 | 45 | 1.0 |
| Kernel A total | 335 | 7.0 |
| Phase B (second kernel, later): seeds 1 and 2 for R0 to R3 on the subset | 100 | 2.1 |

Everything fits in the "29 origins by every rung by 2 models" design, so the subset fallback is used only for rung 4 (recursive LSTM) and phase B seeds.
Kernel A has a wall-clock guard: no new fit starts after 10.5 hours.
Phase B is a separate kernel so that no single session exceeds the session cap; total about 9.1 GPU hours of the weekly quota.
If the quota is short, phase B is the first thing dropped and the single-seed noise is flagged.

## 7. Seeds

- Kernel A: seed 0 for the ladder on 29 origins, seeds 0, 1, 2 for rung 4 on the subset.
- Phase B: seeds 1, 2 for R0 to R3 on the subset.
- A pair claim needs the sign of the full-VN1 difference to hold in at least 2 of 3 seeds on the subset, in addition to the 29-origin seed-0 gate.

## 8. Controls and reproduction

- Every rung is its own control for the next one (paired, same kernel, same data, origins, scoring, seed).
- R0 is the control of the ladder.
- The GBM and blend reference reproduces 58.12 and 64.05 in the same kernel from the saved forecasts (hard stop otherwise).
- The kernel also asserts that its own `group`, `actual` and `valid` arrays equal the saved E9.1 arrays at every origin.

## 9. Error analysis (train side only; produced by the report step)

For each rung and model, for the GBM control, the final blend reference, and a fixed 50/50 average of DL and the blend (diagnostic only, no weight tuning), on:

- the top 10 clients by revenue share (weeks up to 130, E9.1 convention), Client 18 split WH177 versus the rest of Client 18, the top-10 pool, all other clients, and full VN1; Client 0 is a separate row (labels not trusted).

Metrics (VN1 = MAE + |bias|, revenue-weighted, per origin then averaged over origins, as in the repo scorer):

- MAE, signed bias, VN1 by split (old validation, selection).
- By horizon bucket h1-3, h4-6, h7-9, h10-13.
- By target calendar quarter (origin counts, flag fewer than 3 origins, partial horizons that cross a quarter boundary) and by calendar year.
- Zero-actual, lumpy (group 3) and cold-start (groups 4 and 5) shares of absolute error.
- In-sample versus out-of-sample gap for DL: the in-sample forecast is made from cutoff o - 26 (targets at weeks o - 26 to o - 14, which every rung trains on), scored against the actuals of those weeks; the GBM in-sample is not recomputed here.
- Ranked insight list: where DL beats or loses to the GBM per client, and why.

## 10. Gates (pre-registered)

DL versus baseline claim, DL final rung (R3) alone against the blend reference, all four must hold:

1. Full VN1 lower than the blend reference by at least 0.10 pp on selection.
2. Full VN1 lower by at least 0.10 pp on old validation.
3. The other 45 clients not worse by more than 0.10 pp on selection.
4. The other 45 clients not worse by more than 0.10 pp on old validation.

Ladder pair claim "helped": full VN1 improves by at least 0.10 pp on selection and on old validation (seed 0, 29 origins), the other 45 clients are not worse by more than 0.10 pp on both, and the sign holds in at least 2 of 3 seeds on the subset.
The 50/50 average is a diagnostic and carries no claim.
Holdout (confirmation and old-test) is not scored in E11.

## 11. Leakage and implementation checks built into the kernel

- Data are cut at week o - 1 before any feature, scale, weight or static code is built; the scale s uses weeks before o only.
- Sample weights use revenue lagged by 13 weeks relative to each window.
- A shuffle test: replacing every value at weeks of o or later with random numbers must leave the training frame of R0 to R3 unchanged (asserted at origins 66, 100, 118 on a 300-series subset).
- The long table in the bundle ends at week 130, asserted at start.

## 12. Execution record

- Local checks before the push (no GPU, 300-series subset, 30 steps, shape and syntax only): every rung, both models and the three LSTM arms ran; the report step ran on the smoke output.
- Full-data checks run locally without any fit: the blend reference reproduces 58.1201 (old validation) and 64.0467 (selection), and the shuffle test passed at origins 66, 100, 118.
- Dataset: `quyenuit24/vn1-e11-source-20261130` (bounded long table, weeks up to 130, plus saved E9.1 reference forecasts).
- Kernel A (phase A, GPU, internet on for `pip`): `quyenuit24/vn1-e11-dl-v2-gpu`, pushed 2026-11-30.
- Phase B (seeds 1 and 2 on the subset) is not pushed yet.
- Results are not pulled or scored until the kernel is COMPLETE.

## 13. Execution notes (2026-11-30, after kernel A version 1 failed)

- Observed: kernel A version 1 ended in status ERROR about 2 seconds after start, at `/kaggle/src/script.py` line 13, `assert len(zips) == 1, zips`, with `AssertionError: []`.
  No package was installed, no model was fitted and no forecast was produced, so no result and no verdict exists.
- Cause: the runner only looked for `e11_source.zip` under `/kaggle/input`, but Kaggle extracted the zip on upload.
  `kaggle datasets files quyenuit24/vn1-e11-source-20261130` lists the extracted files (`clean/vn1_long.parquet`, `scripts/e11_dl_v2.py`, `scripts/e11_models.py`, `e9_1_ref/du_bao/o*.npz`, ...) and no zip.
- Class: runner bug (input discovery), not an infrastructure limit and not a failed pre-registered check.
- Fix (runner only): the runner prints the mounted input layout, accepts either the zip or an extracted folder that holds `scripts/e11_dl_v2.py` (the same pattern as the E9 runners), and asserts that the script, the model module and the long table are present after unpacking.
  It also asserts right after importing the preinstalled torch that the GPU is visible, before any `pip` step.
- Checked locally on three simulated layouts (zip, extracted under `/kaggle/input/<slug>/`, extracted under `/kaggle/input/datasets/<owner>/<slug>/`): the bundle was found and the required files were present in each.
- Unchanged: the dataset (same version, weeks at most 130 only), `scripts/e11_dl_v2.py`, the models, the rungs, the seeds, the gates, the GPU settings (`enable_gpu` true, `enable_internet` true for `pip`) and the package pins (`neuralforecast==3.3.0` and its listed companions installed with `--no-deps`, preinstalled torch kept).

## 14. Execution status after the runner fix (2026-11-30)

- Kernel A `quyenuit24/vn1-e11-dl-v2-gpu` version 3 was pushed with the fixed runner and the same dataset version; `kaggle kernels status` returned `KernelWorkerStatus.RUNNING`.
- The GPU check in the log has not been read yet; the runner stops at once if `torch.cuda.is_available()` is false.
- Nothing has been pulled or scored.

## 15. Results of kernel A (phase A and rung 4, train side only, scored 2026-11-30)

Holdout was not scored: no confirmation origin and no 2023 old-test origin was loaded, scored, printed or inspected.
The Kaggle bundle holds weeks up to 130 only, so those labels were never available to the kernel or to the report step.
Per AGENTS.md the experiment is therefore not complete on both protocols; it is complete on the train side (29 selection origins and the four 2022 old-validation origins).
Phase B (seeds 1 and 2 for R0 to R3) was not run, so every ladder pair verdict below is a seed-0 verdict only.

### 15.1 Execution checks (from the kernel log)

| Check | Result |
| --- | --- |
| Kernel | `quyenuit24/vn1-e11-dl-v2-gpu`, version after the runner fix (commit 5ff35b3), status COMPLETE |
| GPU | `torch.cuda.is_available()` True, Tesla T4, torch 2.11.0+cu130, neuralforecast 3.3.0, device `gpu` |
| Bundle | Extracted folder found (`/kaggle/input/datasets/quyenuit24/vn1-e11-source-20261130`), 11326 series, 131 weeks (week index 130 is the last) |
| Blend reference reproduction | 58.1201 (old validation, target 58.12) and 64.0467 (selection, target 64.05), within 0.006, check passed |
| Shuffle leakage test | Passed at origins 66, 100, 118 |
| Runtime | 12822 s wall clock (3.56 h); `DONE.json` reports 3.53 h of training loop |
| Wall-clock guard | Not reached (guard is 10.5 h); no `STOPPED EARLY` line; the run ended with `DONE` |
| Completed fits | 335 of 335 planned: 29 origins for each of R0, R1a, R1b, R2, R3 for ModernTCN and TimeXer (290), plus 15 fits for each of LSTM-D, LSTM-R, LSTM-F (5 subset origins by 3 seeds) |
| NaN or divergence | None: every forecast and in-sample array is finite; no exception or traceback in the log; per-fit VN1 printed for all 335 fits |
| R3 step count | 700 for both models (median R2 `steps_done` at the four old-validation origins, rounded up) |
| Pulled files | 335 forecast files, 29 reference files, JSON outputs and the log; every file loads, shapes are 11326 by 13; the report scorer reproduces the per-fit VN1 printed in the log (spot-checked on 4 fits) |

Why the run took 3.6 h instead of the estimated 7 h (inferred from the per-fit `info` records, sum of fit times 3.39 h):

- The estimate assumed about 150 s per origin and rung for both models; the measured mean fit time on the T4 was 18 to 34 s for ModernTCN and 33 to 63 s for TimeXer.
- Early stopping ended most fits well before 2000 steps (median `steps_done` 700 to 1700 depending on rung), and R3 used a fixed 700 steps.
- So the shorter runtime comes from faster fits, not from missing work: every planned rung, model and origin is present.

### 15.2 Ladder tables (seed 0; percent of actual revenue; VN1 = MAE + |bias|, per origin then averaged)

GBM is the single GBM control and Blend is the final group blend reference, both recomputed from the saved E9.1 forecasts on the same origins.
Client 0 labels are not trusted at any of these origins and Client 0 is excluded from every gate.
Top 10 clients are ranked by revenue share of weeks up to 130.

#### moderntcn, old validation (4 origins)

Percent of actual revenue, per origin then averaged. VN1 = MAE + |bias|.

| Metric | GBM | Blend | R0 | R1a | R1b | R2 | R3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full VN1 | 58.08 | 58.12 | 76.90 | 73.29 | 72.91 | 75.89 | 75.21 |
| Full MAE | 53.13 | 51.63 | 60.95 | 55.98 | 59.48 | 61.16 | 62.40 |
| Full bias | -3.93 | -5.65 | -15.44 | -16.85 | -5.97 | -4.00 | -0.73 |
| Other 45 clients VN1 | 60.29 | 60.35 | 74.25 | 69.90 | 70.94 | 72.36 | 75.31 |
| Other 45 clients MAE | 52.19 | 50.79 | 59.88 | 54.84 | 58.33 | 59.79 | 60.80 |
| Other 45 clients bias | -7.08 | -8.71 | -13.86 | -14.60 | -3.58 | -1.84 | 1.46 |
| Top 10 pooled VN1 | 56.82 | 56.56 | 76.89 | 74.17 | 74.48 | 77.20 | 76.98 |
| Top 10 pooled MAE | 51.98 | 50.70 | 60.71 | 56.07 | 59.70 | 61.07 | 62.59 |
| Top 10 pooled bias | -3.53 | -4.57 | -13.37 | -16.12 | -5.09 | -4.41 | -0.80 |
| Rest (not top 10, not Client 0) VN1 | 64.63 | 64.87 | 84.83 | 75.06 | 70.70 | 71.23 | 71.34 |
| Client 0 (32.0%) VN1 | 90.15 | 83.99 | 130.16 | 136.37 | 131.78 | 137.45 | 146.25 |
| Client 18 (13.3%) VN1 | 71.98 | 71.19 | 89.19 | 79.54 | 87.63 | 79.38 | 84.61 |
| Client 41 (8.5%) VN1 | 38.81 | 35.54 | 54.94 | 45.82 | 44.84 | 51.33 | 56.18 |
| Client 14 (6.8%) VN1 | 130.86 | 125.23 | 109.28 | 122.10 | 132.10 | 155.92 | 162.71 |
| Client 38 (5.7%) VN1 | 41.96 | 42.57 | 65.89 | 56.05 | 49.86 | 55.66 | 52.18 |
| Client 22 (5.6%) VN1 | 62.09 | 63.64 | 89.48 | 76.37 | 77.40 | 87.69 | 76.48 |
| Client 30 (5.3%) VN1 | 95.72 | 91.86 | 176.73 | 119.68 | 156.56 | 130.19 | 143.37 |
| Client 42 (3.7%) VN1 | 55.27 | 55.75 | 69.67 | 67.75 | 71.79 | 62.33 | 62.70 |
| Client 5 (3.2%) VN1 | 69.42 | 67.65 | 93.14 | 83.17 | 91.82 | 95.09 | 94.98 |
| Client 16 (2.3%) VN1 | 105.71 | 98.56 | 92.08 | 110.11 | 152.41 | 140.68 | 143.35 |
| Client 18 WH177 VN1 | 68.65 | 66.56 | 83.98 | 76.89 | 84.40 | 74.08 | 79.30 |
| Client 18 WH177 MAE | 49.36 | 48.85 | 61.50 | 54.23 | 59.98 | 58.58 | 61.27 |
| Client 18 WH177 bias | -19.29 | -16.83 | -1.09 | -12.56 | -1.19 | -0.29 | 5.94 |
| Client 18 other warehouses VN1 | 93.12 | 94.42 | 122.03 | 92.83 | 107.72 | 106.31 | 111.60 |
| Client 18 other warehouses MAE | 70.67 | 72.56 | 88.65 | 74.50 | 81.62 | 82.19 | 85.30 |
| Client 18 other warehouses bias | -17.79 | -13.00 | 9.81 | -14.93 | 2.90 | 9.10 | 13.89 |
| Client 0 (labels not trusted) VN1 | 90.15 | 83.99 | 130.16 | 136.37 | 131.78 | 137.45 | 146.25 |
#### moderntcn, selection (29 origins)

Percent of actual revenue, per origin then averaged. VN1 = MAE + |bias|.

| Metric | GBM | Blend | R0 | R1a | R1b | R2 | R3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full VN1 | 64.42 | 64.05 | 77.88 | 76.84 | 75.51 | 75.09 | 74.54 |
| Full MAE | 54.17 | 53.10 | 62.40 | 56.49 | 60.31 | 62.15 | 62.14 |
| Full bias | -8.46 | -8.17 | -14.62 | -19.60 | -7.72 | -2.62 | -2.71 |
| Other 45 clients VN1 | 65.19 | 64.94 | 74.09 | 72.20 | 71.79 | 72.38 | 73.65 |
| Other 45 clients MAE | 53.60 | 52.40 | 61.02 | 54.89 | 58.85 | 60.80 | 60.79 |
| Other 45 clients bias | -10.02 | -9.92 | -12.16 | -16.56 | -4.34 | 0.85 | 0.91 |
| Top 10 pooled VN1 | 64.29 | 63.89 | 77.01 | 77.49 | 77.52 | 77.09 | 76.76 |
| Top 10 pooled MAE | 53.06 | 52.35 | 62.37 | 56.79 | 60.83 | 62.21 | 62.46 |
| Top 10 pooled bias | -8.82 | -7.77 | -12.46 | -19.23 | -7.37 | -3.17 | -3.09 |
| Rest (not top 10, not Client 0) VN1 | 69.01 | 67.13 | 84.95 | 75.85 | 70.62 | 70.39 | 69.81 |
| Client 0 (32.0%) VN1 | 80.10 | 80.70 | 152.32 | 160.20 | 156.33 | 154.43 | 156.52 |
| Client 18 (13.3%) VN1 | 78.10 | 75.89 | 86.20 | 78.76 | 87.41 | 83.79 | 86.36 |
| Client 41 (8.5%) VN1 | 43.65 | 41.76 | 57.12 | 50.66 | 49.53 | 55.06 | 56.29 |
| Client 14 (6.8%) VN1 | 114.86 | 109.58 | 103.15 | 108.82 | 116.88 | 131.31 | 132.41 |
| Client 38 (5.7%) VN1 | 44.15 | 43.95 | 63.95 | 56.15 | 49.46 | 60.45 | 55.06 |
| Client 22 (5.6%) VN1 | 57.72 | 56.71 | 84.89 | 62.52 | 67.57 | 72.14 | 65.97 |
| Client 30 (5.3%) VN1 | 101.43 | 106.11 | 193.64 | 127.59 | 163.69 | 136.77 | 150.01 |
| Client 42 (3.7%) VN1 | 65.52 | 64.03 | 71.29 | 67.01 | 69.69 | 61.37 | 64.15 |
| Client 5 (3.2%) VN1 | 79.68 | 80.09 | 96.64 | 90.74 | 95.89 | 99.79 | 98.42 |
| Client 16 (2.3%) VN1 | 104.46 | 102.03 | 93.85 | 106.58 | 144.82 | 134.76 | 134.35 |
| Client 18 WH177 VN1 | 75.22 | 72.40 | 81.15 | 76.34 | 84.57 | 80.10 | 82.92 |
| Client 18 WH177 MAE | 51.91 | 51.05 | 62.14 | 54.48 | 60.42 | 60.25 | 61.49 |
| Client 18 WH177 bias | -21.75 | -18.04 | 1.33 | -15.81 | -2.65 | 3.75 | 5.39 |
| Client 18 other warehouses VN1 | 95.72 | 94.68 | 116.87 | 92.57 | 103.86 | 107.78 | 105.75 |
| Client 18 other warehouses MAE | 71.25 | 71.90 | 90.51 | 73.79 | 81.40 | 85.66 | 85.38 |
| Client 18 other warehouses bias | -17.93 | -13.88 | 15.42 | -16.23 | 0.90 | 12.44 | 11.50 |
| Client 0 (labels not trusted) VN1 | 80.10 | 80.70 | 152.32 | 160.20 | 156.33 | 154.43 | 156.52 |
#### timexer, old validation (4 origins)

Percent of actual revenue, per origin then averaged. VN1 = MAE + |bias|.

| Metric | GBM | Blend | R0 | R1a | R1b | R2 | R3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full VN1 | 58.08 | 58.12 | 76.07 | 70.10 | 72.21 | 82.70 | 75.73 |
| Full MAE | 53.13 | 51.63 | 62.59 | 54.89 | 60.22 | 67.17 | 61.24 |
| Full bias | -3.93 | -5.65 | -13.49 | -15.22 | 0.40 | 11.19 | -1.96 |
| Other 45 clients VN1 | 60.29 | 60.35 | 73.62 | 66.07 | 76.60 | 82.68 | 77.37 |
| Other 45 clients MAE | 52.19 | 50.79 | 61.64 | 53.77 | 59.16 | 65.51 | 60.07 |
| Other 45 clients bias | -7.08 | -8.71 | -11.97 | -12.30 | 3.54 | 13.88 | 0.94 |
| Top 10 pooled VN1 | 56.82 | 56.56 | 76.38 | 69.63 | 72.08 | 84.11 | 77.55 |
| Top 10 pooled MAE | 51.98 | 50.70 | 62.32 | 54.91 | 60.24 | 66.86 | 61.35 |
| Top 10 pooled bias | -3.53 | -4.57 | -11.22 | -14.72 | 0.63 | 10.61 | -2.04 |
| Rest (not top 10, not Client 0) VN1 | 64.63 | 64.87 | 85.38 | 71.75 | 72.87 | 83.50 | 73.07 |
| Client 0 (32.0%) VN1 | 90.15 | 83.99 | 129.52 | 137.30 | 131.14 | 160.62 | 131.37 |
| Client 18 (13.3%) VN1 | 71.98 | 71.19 | 94.36 | 73.61 | 89.77 | 89.51 | 84.39 |
| Client 41 (8.5%) VN1 | 38.81 | 35.54 | 57.26 | 41.80 | 47.38 | 68.85 | 56.18 |
| Client 14 (6.8%) VN1 | 130.86 | 125.23 | 109.06 | 124.09 | 144.06 | 189.66 | 155.76 |
| Client 38 (5.7%) VN1 | 41.96 | 42.57 | 68.09 | 52.33 | 43.82 | 49.49 | 52.43 |
| Client 22 (5.6%) VN1 | 62.09 | 63.64 | 94.44 | 68.60 | 86.33 | 91.57 | 78.60 |
| Client 30 (5.3%) VN1 | 95.72 | 91.86 | 187.58 | 124.54 | 161.60 | 155.19 | 144.93 |
| Client 42 (3.7%) VN1 | 55.27 | 55.75 | 71.59 | 60.89 | 68.71 | 70.42 | 68.41 |
| Client 5 (3.2%) VN1 | 69.42 | 67.65 | 95.06 | 85.30 | 95.92 | 89.46 | 91.58 |
| Client 16 (2.3%) VN1 | 105.71 | 98.56 | 100.21 | 108.92 | 150.20 | 161.45 | 146.17 |
| Client 18 WH177 VN1 | 68.65 | 66.56 | 89.19 | 70.48 | 84.49 | 84.83 | 80.57 |
| Client 18 WH177 MAE | 49.36 | 48.85 | 63.96 | 52.97 | 59.67 | 64.27 | 59.50 |
| Client 18 WH177 bias | -19.29 | -16.83 | 3.34 | -10.72 | 3.77 | 16.07 | 2.92 |
| Client 18 other warehouses VN1 | 93.12 | 94.42 | 128.21 | 89.27 | 116.70 | 113.19 | 106.37 |
| Client 18 other warehouses MAE | 70.67 | 72.56 | 91.63 | 73.91 | 83.48 | 86.23 | 81.21 |
| Client 18 other warehouses bias | -17.79 | -13.00 | 14.79 | -12.49 | 10.56 | 19.83 | 7.12 |
| Client 0 (labels not trusted) VN1 | 90.15 | 83.99 | 129.52 | 137.30 | 131.14 | 160.62 | 131.37 |
#### timexer, selection (29 origins)

Percent of actual revenue, per origin then averaged. VN1 = MAE + |bias|.

| Metric | GBM | Blend | R0 | R1a | R1b | R2 | R3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full VN1 | 64.42 | 64.05 | 78.70 | 74.32 | 73.85 | 78.41 | 76.52 |
| Full MAE | 54.17 | 53.10 | 62.69 | 56.08 | 59.62 | 63.15 | 61.82 |
| Full bias | -8.46 | -8.17 | -15.78 | -17.48 | -7.32 | -1.22 | -3.11 |
| Other 45 clients VN1 | 65.19 | 64.94 | 74.83 | 69.91 | 71.95 | 76.68 | 76.46 |
| Other 45 clients MAE | 53.60 | 52.40 | 61.37 | 54.46 | 58.10 | 61.77 | 60.59 |
| Other 45 clients bias | -10.02 | -9.92 | -13.23 | -13.98 | -3.36 | 2.77 | 1.12 |
| Top 10 pooled VN1 | 64.29 | 63.89 | 77.43 | 74.78 | 75.22 | 80.29 | 78.53 |
| Top 10 pooled MAE | 53.06 | 52.35 | 62.43 | 56.31 | 59.97 | 63.25 | 62.18 |
| Top 10 pooled bias | -8.82 | -7.77 | -13.79 | -17.46 | -7.37 | -1.79 | -3.35 |
| Rest (not top 10, not Client 0) VN1 | 69.01 | 67.13 | 86.59 | 72.82 | 70.68 | 75.35 | 72.36 |
| Client 0 (32.0%) VN1 | 80.10 | 80.70 | 152.32 | 162.55 | 161.69 | 165.05 | 156.89 |
| Client 18 (13.3%) VN1 | 78.10 | 75.89 | 86.39 | 75.27 | 84.14 | 85.49 | 88.37 |
| Client 41 (8.5%) VN1 | 43.65 | 41.76 | 59.22 | 49.91 | 49.56 | 61.61 | 58.21 |
| Client 14 (6.8%) VN1 | 114.86 | 109.58 | 104.34 | 110.91 | 118.98 | 134.34 | 128.49 |
| Client 38 (5.7%) VN1 | 44.15 | 43.95 | 63.14 | 52.81 | 51.44 | 61.23 | 53.91 |
| Client 22 (5.6%) VN1 | 57.72 | 56.71 | 85.57 | 61.29 | 61.82 | 74.78 | 65.78 |
| Client 30 (5.3%) VN1 | 101.43 | 106.11 | 189.06 | 131.30 | 163.30 | 148.19 | 157.57 |
| Client 42 (3.7%) VN1 | 65.52 | 64.03 | 75.88 | 63.34 | 63.71 | 66.41 | 67.89 |
| Client 5 (3.2%) VN1 | 79.68 | 80.09 | 99.16 | 91.09 | 96.58 | 98.70 | 98.55 |
| Client 16 (2.3%) VN1 | 104.46 | 102.03 | 98.83 | 107.84 | 135.18 | 136.94 | 140.09 |
| Client 18 WH177 VN1 | 75.22 | 72.40 | 81.23 | 72.74 | 80.76 | 81.86 | 85.72 |
| Client 18 WH177 MAE | 51.91 | 51.05 | 62.29 | 53.69 | 58.34 | 59.97 | 60.91 |
| Client 18 WH177 bias | -21.75 | -18.04 | 0.73 | -13.23 | -1.71 | 4.70 | 4.72 |
| Client 18 other warehouses VN1 | 95.72 | 94.68 | 115.47 | 90.10 | 105.03 | 110.21 | 105.23 |
| Client 18 other warehouses MAE | 71.25 | 71.90 | 90.01 | 72.63 | 81.76 | 85.95 | 83.60 |
| Client 18 other warehouses bias | -17.93 | -13.88 | 14.17 | -14.17 | 4.93 | 12.31 | 8.64 |
| Client 0 (labels not trusted) VN1 | 80.10 | 80.70 | 152.32 | 162.55 | 161.69 | 165.05 | 156.89 |

### 15.3 Pair verdicts (pre-registered gate)

The gate needs full VN1 better by at least 0.10 pp on selection and on old validation, other 45 clients not worse by more than 0.10 pp on both, and the sign holding in at least 2 of 3 seeds on the subset.
Only seed 0 exists, so the seed condition could not be evaluated: a pair that passes the seed-0 part is reported as "helped (seed-0 only, seed rule not evaluated)", which is not a confirmed claim.

| Model | Pair (one factor) | Full sel | Full old val | Other 45 sel | Other 45 old val | Subset seed-0 delta | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| ModernTCN | R0 to R1a (scale-free target, positive head) | -1.03 | -3.62 | -1.89 | -4.35 | +1.16 | helped (seed-0 only, seed rule not evaluated); the subset sign is opposite |
| ModernTCN | R1a to R1b (Poisson loss) | -1.33 | -0.38 | -0.41 | +1.04 | -1.89 | did not help (other 45 worse on old validation) |
| ModernTCN | R1b to R2 (static and calendar features) | -0.42 | +2.98 | +0.59 | +1.43 | -3.27 | did not help |
| ModernTCN | R2 to R3 (train on the fresh 13 weeks) | -0.56 | -0.68 | +1.27 | +2.95 | +1.26 | did not help (other 45 worse) |
| TimeXer | R0 to R1a (scale-free target, positive head) | -4.38 | -5.97 | -4.93 | -7.55 | -4.19 | helped (seed-0 only, seed rule not evaluated) |
| TimeXer | R1a to R1b (Poisson loss) | -0.47 | +2.11 | +2.05 | +10.53 | -0.85 | did not help |
| TimeXer | R1b to R2 (static and calendar features) | +4.55 | +10.49 | +4.73 | +6.08 | +6.58 | did not help (clearly worse) |
| TimeXer | R2 to R3 (train on the fresh 13 weeks) | -1.89 | -6.97 | -0.22 | -5.31 | -4.81 | helped (seed-0 only, seed rule not evaluated); it recovers part of the R2 loss, R3 is still worse than R1b |
| LSTM (rung 4) | LSTM-D to LSTM-R (recursive decoding) | not run on 29 origins | not run | not run | not run | see 15.8 | not gated (subset only, by design) |

Seed noise warning: the only seed spread measured in this run is rung 4 on the subset, where the full-VN1 standard deviation across 3 seeds is 1.6 pp (LSTM-D), 2.0 pp (LSTM-F) and 5.0 pp (LSTM-R).
Single-seed differences under about 0.5 pp cannot be trusted, and given these spreads even 1 to 2 pp single-seed differences on 5 origins are weak evidence until phase B seeds exist.

### 15.4 DL against the blend reference (pre-registered DL gate, rung R3)

| Metric | Before (blend reference) | After (ModernTCN R3) | After (TimeXer R3) |
| --- | ---: | ---: | ---: |
| Full VN1, selection | 64.05 | 74.54 | 76.52 |
| Full VN1, old validation | 58.12 | 75.21 | 75.73 |
| Other 45 clients VN1, selection | 64.94 | 73.65 | 76.46 |
| Other 45 clients VN1, old validation | 60.35 | 75.31 | 77.37 |
| Client 0 VN1, selection (untrusted) | 80.70 | 156.52 | 156.89 |
| Client 0 VN1, old validation (untrusted) | 83.99 | 146.25 | 131.37 |

Verdict: did not help; both models fail all four gate conditions, by +10.5 to +17.6 pp.
The best DL variant on selection (TimeXer R1b, 73.85) is still 9.8 pp worse than the blend, and the best on old validation (TimeXer R1a, 70.10) is 12.0 pp worse.
These gaps are 2 to 6 times the largest seed standard deviation measured here, so they are not seed noise.

### 15.5 By horizon bucket (full VN1)

#### Full VN1 by horizon bucket, old validation

| Bucket | GBM | Blend | MTCN R0 | MTCN R1a | MTCN R1b | MTCN R2 | MTCN R3 | TX R0 | TX R1a | TX R1b | TX R2 | TX R3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| h1-3 | 49.92 | 48.29 | 52.15 | 52.15 | 50.01 | 59.55 | 57.63 | 53.03 | 48.48 | 57.34 | 83.53 | 56.18 |
| h4-6 | 54.45 | 53.32 | 64.83 | 62.76 | 66.59 | 67.55 | 72.43 | 64.76 | 57.31 | 64.71 | 92.26 | 69.74 |
| h7-9 | 61.67 | 62.61 | 87.13 | 82.47 | 80.04 | 86.16 | 84.88 | 87.32 | 80.14 | 78.47 | 82.38 | 85.73 |
| h10-13 | 64.08 | 64.19 | 91.80 | 86.35 | 83.93 | 87.22 | 86.55 | 92.64 | 84.20 | 84.82 | 95.81 | 86.16 |
#### Full VN1 by horizon bucket, selection

| Bucket | GBM | Blend | MTCN R0 | MTCN R1a | MTCN R1b | MTCN R2 | MTCN R3 | TX R0 | TX R1a | TX R1b | TX R2 | TX R3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| h1-3 | 54.72 | 52.00 | 55.26 | 55.26 | 56.01 | 59.86 | 59.88 | 55.12 | 55.23 | 60.25 | 64.66 | 59.91 |
| h4-6 | 62.36 | 62.16 | 71.99 | 72.08 | 71.56 | 77.20 | 77.06 | 72.89 | 70.12 | 71.43 | 80.94 | 75.79 |
| h7-9 | 67.18 | 67.49 | 83.26 | 81.02 | 80.93 | 83.29 | 82.06 | 84.22 | 78.26 | 80.09 | 86.95 | 83.94 |
| h10-13 | 70.26 | 70.36 | 90.89 | 87.57 | 85.36 | 87.29 | 84.48 | 92.20 | 84.66 | 83.93 | 91.47 | 88.17 |

MAE and bias per bucket for GBM, blend, R0 and R3 are in `reports/e11_dl_v2/e11_tables.md` ("By horizon bucket").

### 15.6 By target calendar quarter and year

Weekly errors are aggregated within origin and period with actual-revenue weights; VN1 is the period MAE plus the absolute period bias; origin scores are then averaged.
Origins is the number of contributing origins, "(<3)" flags fewer than three, and Partial counts origins whose 13-week horizon only partly falls in the period.
Client 0 has zero actual revenue at every valid cell before 2022Q3, so Full and Other 45 coincide for those periods.

#### By target calendar quarter, old validation

Cell: VN1 / MAE / bias. Partial counts origins whose 13-week horizon only partly falls in the period.

| Period | Scope | Origins | Partial | GBM | BLEND | MTCN R0 | MTCN R1b | MTCN R3 | TX R0 | TX R1b | TX R3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022Q1 | Full | 1 (<3) | 1 | 52.4 / 50.5 / +1.9 | 50.5 / 48.9 / +1.6 | 60.1 / 58.9 / +1.1 | 67.3 / 59.8 / +7.6 | 89.7 / 65.3 / +24.4 | 59.0 / 58.0 / -1.0 | 71.0 / 57.6 / +13.4 | 88.6 / 63.5 / +25.1 |
| 2022Q1 | Other 45 clients | 1 (<3) | 1 | 52.4 / 50.5 / +1.9 | 50.5 / 48.9 / +1.6 | 60.1 / 58.9 / +1.1 | 67.3 / 59.8 / +7.6 | 89.7 / 65.3 / +24.4 | 59.0 / 58.0 / -1.0 | 71.0 / 57.6 / +13.4 | 88.6 / 63.5 / +25.1 |
| 2022Q2 | Full | 2 (<3) | 2 | 58.3 / 52.9 / -1.2 | 56.5 / 52.0 / -1.8 | 70.8 / 65.5 / -5.3 | 66.1 / 60.5 / +2.6 | 80.7 / 62.6 / +2.5 | 68.7 / 65.9 / -2.6 | 72.2 / 61.0 / +11.2 | 82.1 / 62.2 / +4.2 |
| 2022Q2 | Other 45 clients | 2 (<3) | 2 | 58.3 / 52.9 / -1.2 | 56.5 / 52.0 / -1.8 | 70.8 / 65.5 / -5.3 | 66.1 / 60.5 / +2.6 | 80.7 / 62.6 / +2.5 | 68.7 / 65.9 / -2.6 | 72.2 / 61.0 / +11.2 | 82.1 / 62.2 / +4.2 |
| 2022Q3 | Full | 2 (<3) | 2 | 62.1 / 55.0 / -7.1 | 61.4 / 53.7 / -7.7 | 84.1 / 68.5 / -15.5 | 70.5 / 61.5 / -1.1 | 77.5 / 61.3 / -16.3 | 86.1 / 72.8 / -13.3 | 76.6 / 66.3 / +10.3 | 72.9 / 62.3 / -10.6 |
| 2022Q3 | Other 45 clients | 2 (<3) | 2 | 63.2 / 54.1 / -9.1 | 62.5 / 52.7 / -9.8 | 76.1 / 66.0 / -10.1 | 63.9 / 58.8 / +5.1 | 75.1 / 58.7 / -9.8 | 78.3 / 70.4 / -7.9 | 81.9 / 64.1 / +17.8 | 73.9 / 59.8 / -3.9 |
| 2022Q4 | Full | 2 (<3) | 2 | 61.6 / 57.4 / -4.2 | 63.7 / 55.8 / -8.0 | 102.9 / 71.4 / -31.5 | 93.5 / 69.1 / -24.4 | 83.7 / 74.3 / -9.4 | 103.7 / 71.6 / -32.2 | 88.0 / 71.3 / -16.7 | 85.5 / 72.7 / -12.8 |
| 2022Q4 | Other 45 clients | 2 (<3) | 2 | 66.6 / 58.1 / -8.5 | 68.9 / 56.6 / -12.3 | 87.6 / 67.9 / -19.7 | 87.3 / 64.5 / -9.2 | 86.4 / 69.5 / +6.6 | 88.9 / 67.9 / -21.0 | 95.3 / 67.4 / +0.9 | 90.8 / 69.0 / +4.9 |
| 2023Q1 | Full | 1 (<3) | 1 | 79.8 / 57.7 / -22.2 | 81.7 / 57.2 / -24.5 | 97.7 / 63.8 / -33.9 | 93.2 / 61.0 / -32.2 | 65.8 / 65.0 / +0.8 | 99.4 / 65.5 / -33.9 | 96.8 / 61.6 / -35.2 | 73.8 / 61.2 / -12.7 |
| 2023Q1 | Other 45 clients | 1 (<3) | 1 | 88.8 / 60.0 / -28.8 | 91.1 / 59.5 / -31.6 | 106.9 / 68.4 / -38.5 | 101.2 / 64.9 / -36.3 | 70.4 / 66.7 / -3.6 | 109.5 / 70.7 / -38.8 | 103.2 / 65.3 / -37.9 | 79.1 / 64.5 / -14.7 |
#### By target calendar year, old validation

Cell: VN1 / MAE / bias. Partial counts origins whose 13-week horizon only partly falls in the period.

| Period | Scope | Origins | Partial | GBM | BLEND | MTCN R0 | MTCN R1b | MTCN R3 | TX R0 | TX R1b | TX R3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | Full | 4 | 1 | 57.8 / 53.2 / -3.6 | 57.9 / 51.6 / -5.4 | 76.8 / 60.9 / -15.3 | 72.8 / 59.5 / -5.9 | 75.4 / 62.4 / -0.8 | 75.9 / 62.5 / -13.4 | 71.9 / 60.2 / +0.7 | 75.8 / 61.3 / -2.0 |
| 2022 | Other 45 clients | 4 | 1 | 59.9 / 52.1 / -6.8 | 60.0 / 50.7 / -8.5 | 74.1 / 59.8 / -13.8 | 70.8 / 58.3 / -3.5 | 75.4 / 60.8 / +1.3 | 73.4 / 61.5 / -11.9 | 76.3 / 59.1 / +3.8 | 77.4 / 60.1 / +0.9 |
| 2023 | Full | 1 (<3) | 1 | 79.8 / 57.7 / -22.2 | 81.7 / 57.2 / -24.5 | 97.7 / 63.8 / -33.9 | 93.2 / 61.0 / -32.2 | 65.8 / 65.0 / +0.8 | 99.4 / 65.5 / -33.9 | 96.8 / 61.6 / -35.2 | 73.8 / 61.2 / -12.7 |
| 2023 | Other 45 clients | 1 (<3) | 1 | 88.8 / 60.0 / -28.8 | 91.1 / 59.5 / -31.6 | 106.9 / 68.4 / -38.5 | 101.2 / 64.9 / -36.3 | 70.4 / 66.7 / -3.6 | 109.5 / 70.7 / -38.8 | 103.2 / 65.3 / -37.9 | 79.1 / 64.5 / -14.7 |
#### By target calendar quarter, selection

Cell: VN1 / MAE / bias. Partial counts origins whose 13-week horizon only partly falls in the period.

| Period | Scope | Origins | Partial | GBM | BLEND | MTCN R0 | MTCN R1b | MTCN R3 | TX R0 | TX R1b | TX R3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021Q4 | Full | 6 | 6 | 109.5 / 67.0 / -19.5 | 102.9 / 63.5 / -18.4 | 88.9 / 60.0 / -24.9 | 96.2 / 61.7 / -25.9 | 84.7 / 62.3 / -11.2 | 92.7 / 61.0 / -28.4 | 89.4 / 60.8 / -16.9 | 83.5 / 60.4 / -11.6 |
| 2021Q4 | Other 45 clients | 6 | 6 | 109.5 / 67.0 / -19.5 | 102.9 / 63.5 / -18.4 | 88.9 / 60.0 / -24.9 | 96.2 / 61.7 / -25.9 | 84.7 / 62.3 / -11.2 | 92.7 / 61.0 / -28.4 | 89.4 / 60.8 / -16.9 | 83.5 / 60.4 / -11.6 |
| 2022Q1 | Full | 13 | 12 | 64.7 / 51.6 / -11.3 | 64.7 / 51.7 / -7.7 | 66.7 / 60.0 / -4.5 | 71.0 / 58.3 / -3.9 | 75.2 / 61.4 / +11.8 | 68.2 / 58.3 / -9.9 | 69.6 / 56.5 / -1.4 | 77.6 / 60.6 / +14.5 |
| 2022Q1 | Other 45 clients | 13 | 12 | 64.7 / 51.6 / -11.3 | 64.7 / 51.7 / -7.7 | 66.7 / 60.0 / -4.5 | 71.0 / 58.3 / -3.9 | 75.2 / 61.4 / +11.8 | 68.2 / 58.3 / -9.9 | 69.6 / 56.5 / -1.4 | 77.6 / 60.6 / +14.5 |
| 2022Q2 | Full | 13 | 12 | 53.8 / 48.9 / -2.8 | 52.0 / 47.5 / -3.2 | 65.6 / 59.4 / -5.7 | 65.0 / 56.7 / +7.2 | 66.3 / 56.2 / -1.5 | 66.9 / 60.2 / -5.8 | 62.5 / 54.4 / +2.6 | 71.8 / 56.5 / -1.9 |
| 2022Q2 | Other 45 clients | 13 | 12 | 53.8 / 48.9 / -2.8 | 52.0 / 47.5 / -3.2 | 65.6 / 59.4 / -5.7 | 65.0 / 56.7 / +7.2 | 66.3 / 56.2 / -1.5 | 66.9 / 60.2 / -5.8 | 62.5 / 54.4 / +2.6 | 71.8 / 56.5 / -1.9 |
| 2022Q3 | Full | 13 | 12 | 60.1 / 53.6 / -3.7 | 59.3 / 52.2 / -4.7 | 78.5 / 63.8 / -14.7 | 68.0 / 59.6 / -3.0 | 73.1 / 60.1 / -9.8 | 78.0 / 65.1 / -12.9 | 70.2 / 60.6 / -4.6 | 72.6 / 61.3 / -8.5 |
| 2022Q3 | Other 45 clients | 13 | 12 | 58.1 / 51.3 / -6.1 | 57.4 / 49.7 / -7.1 | 67.9 / 59.3 / -8.6 | 61.1 / 55.4 / +5.4 | 70.1 / 56.2 / -1.3 | 67.6 / 60.7 / -6.6 | 65.3 / 56.3 / +4.8 | 73.6 / 57.5 / +1.2 |
| 2022Q4 | Full | 8 | 7 | 62.3 / 57.6 / -4.6 | 63.8 / 56.5 / -7.3 | 100.6 / 70.1 / -30.5 | 93.6 / 67.5 / -26.1 | 81.0 / 73.2 / -7.5 | 100.5 / 70.3 / -30.2 | 92.1 / 68.4 / -23.8 | 83.8 / 72.1 / -11.8 |
| 2022Q4 | Other 45 clients | 8 | 7 | 66.8 / 57.8 / -9.0 | 68.8 / 56.2 / -12.6 | 86.8 / 66.6 / -20.2 | 79.5 / 62.9 / -12.6 | 81.6 / 69.5 / +8.1 | 86.5 / 66.8 / -19.8 | 81.0 / 63.7 / -7.9 | 84.8 / 68.8 / +5.8 |
| 2023Q1 | Full | 1 (<3) | 1 | 79.8 / 57.7 / -22.2 | 81.7 / 57.2 / -24.5 | 97.7 / 63.8 / -33.9 | 93.2 / 61.0 / -32.2 | 65.8 / 65.0 / +0.8 | 99.4 / 65.5 / -33.9 | 96.8 / 61.6 / -35.2 | 73.8 / 61.2 / -12.7 |
| 2023Q1 | Other 45 clients | 1 (<3) | 1 | 88.8 / 60.0 / -28.8 | 91.1 / 59.5 / -31.6 | 106.9 / 68.4 / -38.5 | 101.2 / 64.9 / -36.3 | 70.4 / 66.7 / -3.6 | 109.5 / 70.7 / -38.8 | 103.2 / 65.3 / -37.9 | 79.1 / 64.5 / -14.7 |
#### By target calendar year, selection

Cell: VN1 / MAE / bias. Partial counts origins whose 13-week horizon only partly falls in the period.

| Period | Scope | Origins | Partial | GBM | BLEND | MTCN R0 | MTCN R1b | MTCN R3 | TX R0 | TX R1b | TX R3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | Full | 6 | 6 | 109.5 / 67.0 / -19.5 | 102.9 / 63.5 / -18.4 | 88.9 / 60.0 / -24.9 | 96.2 / 61.7 / -25.9 | 84.7 / 62.3 / -11.2 | 92.7 / 61.0 / -28.4 | 89.4 / 60.8 / -16.9 | 83.5 / 60.4 / -11.6 |
| 2021 | Other 45 clients | 6 | 6 | 109.5 / 67.0 / -19.5 | 102.9 / 63.5 / -18.4 | 88.9 / 60.0 / -24.9 | 96.2 / 61.7 / -25.9 | 84.7 / 62.3 / -11.2 | 92.7 / 61.0 / -28.4 | 89.4 / 60.8 / -16.9 | 83.5 / 60.4 / -11.6 |
| 2022 | Full | 29 | 7 | 62.1 / 53.4 / -7.6 | 62.2 / 52.8 / -6.8 | 76.3 / 63.5 / -11.7 | 74.1 / 60.4 / -6.0 | 73.5 / 62.5 / +0.1 | 77.1 / 63.2 / -13.8 | 72.4 / 59.6 / -5.4 | 76.5 / 62.3 / +0.0 |
| 2022 | Other 45 clients | 29 | 7 | 62.9 / 52.9 / -9.2 | 63.1 / 52.1 / -8.6 | 72.5 / 62.2 / -9.2 | 70.4 / 58.9 / -2.6 | 72.6 / 61.1 / +3.7 | 73.2 / 61.8 / -11.2 | 70.5 / 58.1 / -1.5 | 76.4 / 61.1 / +4.2 |
| 2023 | Full | 1 (<3) | 1 | 79.8 / 57.7 / -22.2 | 81.7 / 57.2 / -24.5 | 97.7 / 63.8 / -33.9 | 93.2 / 61.0 / -32.2 | 65.8 / 65.0 / +0.8 | 99.4 / 65.5 / -33.9 | 96.8 / 61.6 / -35.2 | 73.8 / 61.2 / -12.7 |
| 2023 | Other 45 clients | 1 (<3) | 1 | 88.8 / 60.0 / -28.8 | 91.1 / 59.5 / -31.6 | 106.9 / 68.4 / -38.5 | 101.2 / 64.9 / -36.3 | 70.4 / 66.7 / -3.6 | 109.5 / 70.7 / -38.8 | 103.2 / 65.3 / -37.9 | 79.1 / 64.5 / -14.7 |

### 15.7 Clients and error composition

#### Per client, selection (29 origins): DL minus GBM VN1, DL bias in brackets

Clients with at least 0.5 percent of revenue up to week 130, sorted by share.

| Client | Share | GBM VN1 (bias) | Blend VN1 (bias) | MTCN R0 | MTCN R1b | MTCN R3 | TX R0 | TX R1b | TX R3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Client 0 (untrusted) | 32.0% | 80.1 (+18.4) | 80.7 (+18.5) | +72.2 (-67.2) | +76.2 (-71.3) | +76.4 (-62.2) | +72.2 (-67.3) | +81.6 (-75.4) | +76.8 (-70.7) |
| Client 18 | 13.3% | 78.1 (-21.2) | 75.9 (-17.5) | +8.1 (+3.5) | +9.3 (-2.2) | +8.3 (+6.3) | +8.3 (+2.8) | +6.0 (-0.7) | +10.3 (+5.2) |
| Client 41 | 8.5% | 43.6 (-4.7) | 41.8 (-5.6) | +13.5 (-16.7) | +5.9 (-6.5) | +12.6 (+0.8) | +15.6 (-17.9) | +5.9 (-7.2) | +14.6 (+0.8) |
| Client 14 | 6.8% | 114.9 (+9.4) | 109.6 (+4.0) | -11.7 (-20.3) | +2.0 (+8.1) | +17.5 (+19.4) | -10.5 (-20.6) | +4.1 (+9.5) | +13.6 (+17.7) |
| Client 38 | 5.7% | 44.1 (-15.9) | 43.9 (-16.3) | +19.8 (-28.0) | +5.3 (-19.5) | +10.9 (-17.0) | +19.0 (-27.2) | +7.3 (-19.8) | +9.8 (-17.2) |
| Client 22 | 5.6% | 57.7 (-5.4) | 56.7 (-3.8) | +27.2 (+20.3) | +9.8 (+1.9) | +8.3 (+16.3) | +27.8 (+20.8) | +4.1 (+6.7) | +8.1 (+13.2) |
| Client 30 | 5.3% | 101.4 (-17.2) | 106.1 (-3.1) | +92.2 (+58.8) | +62.3 (+34.6) | +48.6 (+30.5) | +87.6 (+54.5) | +61.9 (+37.7) | +56.1 (+38.6) |
| Client 42 | 3.7% | 65.5 (-5.1) | 64.0 (-7.8) | +5.8 (-21.0) | +4.2 (-6.9) | -1.4 (-2.2) | +10.4 (-23.7) | -1.8 (-7.3) | +2.4 (-0.8) |
| Client 5 | 3.2% | 79.7 (-12.3) | 80.1 (-12.6) | +17.0 (-27.1) | +16.2 (-1.0) | +18.7 (-11.6) | +19.5 (-30.2) | +16.9 (+0.5) | +18.9 (-7.9) |
| Client 16 | 2.3% | 104.5 (+11.1) | 102.0 (+8.4) | -10.6 (-11.0) | +40.4 (+24.7) | +29.9 (+20.2) | -5.6 (-12.4) | +30.7 (+21.4) | +35.6 (+25.6) |
| Client 21 | 2.1% | 58.2 (-13.2) | 57.0 (-12.1) | +23.0 (-17.8) | +2.8 (-8.8) | -4.6 (+1.0) | +27.2 (-19.4) | -1.9 (-7.6) | -4.9 (-1.3) |
| Client 26 | 2.1% | 66.1 (-6.8) | 64.6 (-8.6) | +7.1 (-23.6) | -2.8 (-8.5) | -3.4 (+1.5) | +11.5 (-25.7) | -5.1 (-5.0) | -0.3 (+0.8) |
| Client 24 | 1.7% | 51.4 (-1.7) | 50.9 (-2.5) | +22.9 (+1.3) | +6.5 (-0.5) | +29.1 (+16.4) | +26.2 (+3.1) | +8.9 (+1.2) | +28.4 (+13.9) |
| Client 3 | 1.0% | 56.7 (+8.0) | 53.1 (+5.1) | +12.0 (-26.4) | -0.1 (-3.7) | -0.5 (+2.7) | +16.7 (-28.2) | +2.1 (-3.5) | +2.6 (+4.6) |
| Client 28 | 0.9% | 71.9 (-12.8) | 71.6 (-14.7) | +16.3 (-26.6) | -0.2 (-10.0) | +13.1 (-5.3) | +16.9 (-27.8) | +2.0 (-8.9) | +8.9 (-3.5) |
| Client 44 | 0.8% | 63.8 (-10.0) | 59.6 (-8.6) | -6.6 (-10.0) | +1.9 (-6.0) | +5.0 (+3.2) | -6.8 (-8.5) | +5.0 (-1.0) | +7.6 (+4.0) |
| Client 6 | 0.6% | 64.9 (-2.2) | 63.7 (-10.5) | +46.2 (-47.1) | +2.1 (-16.3) | -0.8 (-9.5) | +48.5 (-48.2) | +5.3 (-18.4) | +1.5 (-12.1) |
| Client 27 | 0.6% | 125.4 (+25.4) | 114.7 (+18.2) | +10.4 (+18.2) | +98.5 (+65.3) | +108.1 (+65.1) | +5.1 (+12.6) | +67.2 (+49.6) | +89.4 (+57.7) |
| Client 40 | 0.6% | 92.0 (+11.7) | 85.8 (+6.0) | +5.6 (-24.3) | +3.8 (+4.7) | +27.4 (+17.3) | +6.5 (-23.8) | +5.3 (+5.2) | +22.7 (+15.1) |
| Client 46 | 0.5% | 169.4 (+3.0) | 142.9 (-13.5) | -46.1 (-47.8) | -35.0 (-21.3) | -27.2 (-17.2) | -47.2 (-46.4) | -30.2 (-18.6) | -27.5 (-19.2) |

#### Share of absolute revenue error by cell type (selection, categories exclusive in the listed order)

| Variant | Zero-actual cells | Cold start | Lumpy series | Other |
| --- | ---: | ---: | ---: | ---: |
| GBM | 11.8% | 18.6% | 7.7% | 61.9% |
| BLEND | 11.5% | 18.8% | 7.8% | 61.9% |
| moderntcn|R0 | 10.8% | 16.0% | 7.2% | 66.0% |
| moderntcn|R3 | 12.2% | 16.5% | 7.2% | 64.1% |
| AVG50|moderntcn|R3 | 12.7% | 17.5% | 7.6% | 62.2% |
| timexer|R0 | 10.6% | 15.8% | 7.3% | 66.3% |
| timexer|R3 | 12.3% | 16.1% | 7.3% | 64.3% |
| AVG50|timexer|R3 | 12.7% | 17.2% | 7.6% | 62.4% |

#### In-sample against out-of-sample gap (selection, DL only)

In-sample forecast comes from cutoff o - 26 (targets o - 26 to o - 14, trained on by every rung); the GBM in-sample is not recomputed here. The two windows differ in calendar position, so the ratio is indicative only.

| Variant | In-sample VN1 | Out-of-sample VN1 | Ratio | In-sample bias | Out-of-sample bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| moderntcn R0 | 75.02 | 77.88 | 0.96 | -11.48 | -14.62 |
| moderntcn R1a | 67.13 | 76.84 | 0.87 | -17.37 | -19.60 |
| moderntcn R1b | 63.13 | 75.51 | 0.84 | -1.53 | -7.72 |
| moderntcn R2 | 64.87 | 75.09 | 0.86 | -2.53 | -2.62 |
| moderntcn R3 | 64.83 | 74.54 | 0.87 | -3.26 | -2.71 |
| timexer R0 | 73.92 | 78.70 | 0.94 | -11.09 | -15.78 |
| timexer R1a | 68.23 | 74.32 | 0.92 | -16.79 | -17.48 |
| timexer R1b | 66.83 | 73.85 | 0.90 | -2.48 | -7.32 |
| timexer R2 | 64.76 | 78.41 | 0.83 | -1.58 | -1.22 |
| timexer R3 | 65.79 | 76.52 | 0.86 | -4.17 | -3.11 |

The 50/50 average uses the GBM control, as coded in the frozen report step (section 9 says "DL and the blend"; the frozen code averages with the GBM, and the user asked for the DL-GBM average); it is a diagnostic only and carries no claim.

| Metric | GBM | Blend | 50/50 ModernTCN R3 and GBM | 50/50 TimeXer R3 and GBM |
| --- | ---: | ---: | ---: | ---: |
| Full VN1, selection | 64.42 | 64.05 | 65.85 | 66.84 |
| Full VN1, old validation | 58.08 | 58.12 | 64.05 | 64.32 |
| Other 45 VN1, selection | 65.19 | 64.94 | 65.71 | 67.22 |
| Other 45 VN1, old validation | 60.29 | 60.35 | 63.98 | 65.06 |

### 15.8 Rung 4: direct against recursive LSTM (subset origins 66, 79, 92, 105, 118; seeds 0, 1, 2)

#### Rung 4: direct against recursive LSTM (subset origins, all available seeds)

Point forecast: deterministic rollout of the Poisson mean for LSTM-R. LSTM-D is the stock direct LSTM, LSTM-F is the final-state direct diagnostic.

| Arm | Seeds | Mean full VN1 | Per-seed full VN1 | Mean MAE | Mean bias | Mean other 45 VN1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM-D | 3 | 84.42 | 83.44, 83.55, 86.26 | 68.88 | 0.43 | 86.79 |
| LSTM-R | 3 | 81.68 | 76.02, 83.45, 85.57 | 60.63 | -15.66 | 79.99 |
| LSTM-F | 3 | 79.84 | 78.08, 79.44, 82.00 | 61.82 | -5.31 | 79.24 |

#### Rung 4 seed spread (subset origins 66, 79, 92, 105, 118; full VN1)

| Arm | Seeds | Per seed | Range (pp) | SD (pp) |
| --- | ---: | ---: | ---: | ---: |
| LSTM-D | 3 | 83.44, 83.55, 86.26 | 2.82 | 1.60 |
| LSTM-R | 3 | 76.02, 83.45, 85.57 | 9.55 | 5.01 |
| LSTM-F | 3 | 78.08, 79.44, 82.00 | 3.92 | 1.99 |

Per-horizon error (mean over seeds):

#### Error by horizon (subset, mean over seeds)

| Arm | Horizon | MAE | Bias | VN1 |
| --- | ---: | ---: | ---: | ---: |
| LSTM-D | h1 | 60.81 | 11.99 | 80.09 |
| LSTM-D | h2 | 63.63 | 25.27 | 88.90 |
| LSTM-D | h3 | 64.21 | 20.69 | 84.90 |
| LSTM-D | h4 | 61.92 | 12.19 | 74.11 |
| LSTM-D | h5 | 65.98 | 10.08 | 77.74 |
| LSTM-D | h6 | 66.37 | 9.04 | 80.27 |
| LSTM-D | h7 | 67.18 | -5.33 | 90.99 |
| LSTM-D | h8 | 70.46 | -11.47 | 98.41 |
| LSTM-D | h9 | 75.62 | -5.07 | 101.86 |
| LSTM-D | h10 | 77.50 | -9.01 | 110.57 |
| LSTM-D | h11 | 75.11 | 2.55 | 92.79 |
| LSTM-D | h12 | 72.80 | -6.39 | 91.42 |
| LSTM-D | h13 | 69.69 | -4.00 | 89.18 |
| LSTM-R | h1 | 44.78 | -5.18 | 57.77 |
| LSTM-R | h2 | 46.30 | 6.63 | 55.78 |
| LSTM-R | h3 | 49.30 | 2.82 | 57.91 |
| LSTM-R | h4 | 51.39 | -4.55 | 62.21 |
| LSTM-R | h5 | 55.62 | -6.48 | 69.44 |
| LSTM-R | h6 | 57.21 | -7.38 | 73.61 |
| LSTM-R | h7 | 61.45 | -20.34 | 87.06 |
| LSTM-R | h8 | 65.58 | -26.81 | 97.21 |
| LSTM-R | h9 | 68.04 | -22.12 | 96.08 |
| LSTM-R | h10 | 70.41 | -26.27 | 102.56 |
| LSTM-R | h11 | 67.78 | -15.40 | 87.17 |
| LSTM-R | h12 | 67.71 | -22.95 | 91.66 |
| LSTM-R | h13 | 65.93 | -20.58 | 89.14 |
| LSTM-F | h1 | 44.67 | -0.65 | 57.46 |
| LSTM-F | h2 | 47.38 | 13.89 | 61.27 |
| LSTM-F | h3 | 51.12 | 12.10 | 63.51 |
| LSTM-F | h4 | 52.97 | 5.51 | 61.73 |
| LSTM-F | h5 | 57.88 | 4.30 | 69.15 |
| LSTM-F | h6 | 59.30 | 3.82 | 72.76 |
| LSTM-F | h7 | 62.10 | -10.20 | 86.01 |
| LSTM-F | h8 | 65.92 | -16.73 | 95.20 |
| LSTM-F | h9 | 69.60 | -10.75 | 96.53 |
| LSTM-F | h10 | 71.80 | -14.98 | 103.85 |
| LSTM-F | h11 | 70.91 | -1.16 | 87.70 |
| LSTM-F | h12 | 69.24 | -9.60 | 88.28 |
| LSTM-F | h13 | 67.56 | -6.71 | 87.51 |

#### Share of near-zero forecasts (below 5 percent of the series scale, launched series only)

| Arm | h1 | h13 |
| --- | ---: | ---: |
| LSTM-D | 0.0% | 0.0% |
| LSTM-R | 0.0% | 0.0% |
| LSTM-F | 0.0% | 0.0% |

Near-zero forecasts never occur: a direct check of forecast divided by the series scale gives minimum ratios of 0.73 (LSTM-D), 0.45 (LSTM-R) and 0.32 (LSTM-F) at h1, and 0.73, 0.80 and 0.60 at h13 (origins 66 and 118, seed 0).
The recursive rollout does not collapse to zero; it converges to a narrow band around the series level (h13 1st to 50th percentile of the ratio 0.80 to 1.01).

Ladder variants on the same subset for comparison (seed 0):

#### Subset origins (66, 79, 92, 105, 118), seed 0

| Variant | Full VN1 | Full MAE | Full bias | Other 45 VN1 |
| --- | ---: | ---: | ---: | ---: |
| GBM | 68.87 | 55.75 | -12.30 | 70.63 |
| BLEND | 67.63 | 53.87 | -13.09 | 69.41 |
| moderntcn|R0 | 80.14 | 62.05 | -17.68 | 78.02 |
| moderntcn|R1a | 81.30 | 57.98 | -22.95 | 78.59 |
| moderntcn|R1b | 79.41 | 60.82 | -12.62 | 77.83 |
| moderntcn|R2 | 76.14 | 64.11 | -3.44 | 73.32 |
| moderntcn|R3 | 77.40 | 63.89 | -3.84 | 77.48 |
| timexer|R0 | 81.12 | 63.38 | -17.74 | 79.15 |
| timexer|R1a | 76.93 | 56.43 | -20.50 | 73.70 |
| timexer|R1b | 76.08 | 61.29 | -4.87 | 79.59 |
| timexer|R2 | 82.66 | 67.42 | 6.13 | 82.65 |
| timexer|R3 | 77.86 | 62.09 | -5.74 | 79.17 |
| LSTM-D|R4|s0 | 83.44 | 70.37 | 2.39 | 88.05 |
| LSTM-R|R4|s0 | 76.02 | 60.17 | -13.67 | 75.71 |
| LSTM-F|R4|s0 | 78.08 | 62.77 | -2.20 | 80.51 |

### 15.9 Ranked insights (train side, seed 0 unless stated)

1. DL is far behind the GBM family on both splits.
   The best ladder variant is 9.8 pp (selection) and 12.0 pp (old validation) worse than the blend reference, and R3 fails the DL gate on all four conditions.
   This gap is far above the measured seed noise, so it is the main and most reliable result of E11.
2. The gap comes from long horizons.
   At h1-3 DL is close to the GBM (selection: ModernTCN R0 55.3, TimeXer R0 55.1, GBM 54.7, blend 52.0), while at h10-13 DL is 14 to 22 pp worse (R0 about 91 against 70.3).
   R0 under-forecasts more and more with the horizon (bias -8.8 at h1-3, -15.7 at h10-13 for ModernTCN on selection), so the original nets mostly fail to hold the level 2 to 3 months ahead.
3. The original design was handicapped, but the handicap explains only about a third of the gap.
   The scale-free target (R1a) is the rung that mattered: it cut MAE by about 6 pp for both models and full VN1 by 1.0 (ModernTCN) and 4.4 pp (TimeXer) on selection.
   Its bias got worse (-19.6 and -17.5), and the Poisson loss (R1b) removed most of that bias (to -7.7 and -7.3) at the cost of about 4 pp more MAE, so the net R1b gain is small and fails the gate on the other 45 clients.
   Best ladder improvement over R0 is 3.3 pp (ModernTCN R3) and 4.9 pp (TimeXer R1b) on selection, against a 10 to 15 pp gap to the blend.
4. Static and calendar features (R2) did not help and hurt TimeXer clearly (+4.6 pp selection, +10.5 pp old validation, h1-3 bias +23 on old validation).
   TimeXer R2 has the largest in-sample against out-of-sample gap of the ladder (64.8 against 78.4), consistent with fitting the client, warehouse and product codes on short history.
5. Training on the freshest 13 weeks (R3, fixed 700 steps) recovered most of TimeXer's R2 loss but did not beat R1b; for ModernTCN the full-VN1 gain (-0.56) came with the other 45 clients worse (+1.27).
6. Per client (selection), DL beats the GBM only where the GBM over-forecasts and the net under-forecasts: ModernTCN R0 on Client 14 (-11.7 pp, GBM bias +9.4, DL bias -20.3), Client 16 (-10.6) and the small Client 46 (-46).
   Once Poisson removes the DL under-forecast, these wins turn into losses (R3: Client 14 +17.5, Client 16 +29.9), which shows they came from opposite biases, not from better shape.
   R3 wins are small and only on small clients (Clients 21, 26, 42, 3, 6, 46).
7. Client 18: the GBM under-forecasts strongly (bias -21.8 on WH177, -17.9 on the other warehouses); every DL rung except R1a removes most of that bias, but on WH177 its MAE is 6 to 10 pp higher (R1a: bias about -14 to -16, MAE only 2 to 3 pp higher).
   The only DL variants that match or beat the reference on Client 18 are the R1a variants: TimeXer R1a on WH177 72.7 (GBM 75.2, blend 72.4) and both R1a variants on the other warehouses (92.6 and 90.1 against GBM 95.7 and blend 94.7).
   This is a post-hoc observation on selection, not a tested hypothesis.
8. DL loses most on Client 30 (+49 to +92 pp against the GBM, DL bias +30 to +59), then on Clients 41, 38, 22, 5, 24 and the small Client 27; on all of them DL over-forecasts or carries much higher MAE.
   Client 0 (untrusted) is under-forecast by 62 to 75 percent by every DL rung.
9. By time, DL beats the GBM only on the earliest targets: 2021Q4 (six origins, 66 to 76) R3 84.7 and 83.5 against GBM 109.5 and blend 102.9, where the GBM has the fewest training origins.
   The 2023Q1 cell (ModernTCN R3 65.8 against GBM 79.8) has one origin and cannot be trusted.
   In every 2022 quarter with 13 origins the GBM is better.
10. The error composition does not change: DL error shares by cell type are close to the GBM (zero-actual 10.6 to 12.3 percent against 11.8, cold start 15.8 to 16.5 against 18.6); the extra DL error is in regular cells.
11. Recursive decoding does not help.
    LSTM-R is 2.7 pp better than the stock direct LSTM-D on mean full VN1, but LSTM-D is handicapped by the framework quirk (h1 VN1 80.1 against 57.8 for LSTM-R and 57.5 for LSTM-F).
    Against the final-state direct head LSTM-F, LSTM-R is 1.8 pp worse on mean (LSTM-F better in 2 of 3 seeds), its bias drifts from -5 at h1 to -21 at h13 (LSTM-F -0.7 to -6.7), and its seed spread is the largest (9.6 pp range).
    All LSTM arms are worse than the ladder models and far worse than the GBM on the same subset (best LSTM mean 79.8 against GBM 68.9).
12. The fixed 50/50 DL-GBM average is worse than the GBM alone on both splits (selection 65.85 against 64.42, old validation 64.05 against 58.08), so at the full level DL adds no useful diversity to the GBM in this design.

### 15.10 Conclusion and recommendation

- DL against blend: did not help (gate failed by more than 10 pp on both splits).
- Ladder: the scale-free target is the only factor with a consistent seed-0 gain on both models; Poisson loss, features and fresh weeks did not pass the gate (TimeXer R2 to R3 passes only as a recovery from R2).
- Rung 4: recursive decoding did not help against a fair direct head.
- Phase B is not worth running for the decision: it can only confirm or reject ladder pair claims, and none of them can close a 10 pp gap that is several times the seed noise.
  It would be worth about 1 GPU hour (measured speed) only if a confirmed statement about the scale-free target is needed for the write-up.
- Holdout scoring is not recommended: DL failed the train-side gate, so there is no candidate to confirm.
- Possible leads (post-hoc, need a new pre-registration before any test): DL as a component only for the earliest-history regime, and the R1a variant on Client 18.

Verification level: the kernel log, the 335 forecasts and the reproduction of the reference were checked (tested); all tables come from the frozen report step and a read-only supplementary script (`scripts/e11_extra_tables.py`) that reuses the same loader and scorer; holdout is not scored and phase B is not run, so the experiment is partially verified, not complete.

Artifacts: `kaggle_e11_dl_v2/pulled/vn1-e11-dl-v2-gpu.log`, `kaggle_e11_dl_v2/pulled/e11/*.json`, `reports/e11_dl_v2/e11_tables.md`, `reports/e11_dl_v2/e11_results.json`, `reports/e11_dl_v2/e11_extra_tables.md`, `reports/e11_dl_v2/e11_extra_results.json`.
The forecast arrays (`kaggle_e11_dl_v2/pulled/e11/du_bao/`, `ref/`) are kept locally and not committed; they can be pulled again from the kernel output.
