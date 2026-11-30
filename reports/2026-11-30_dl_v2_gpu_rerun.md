# E11: Deep Learning Re-run on the Train Side with a Fair Design (Pre-registration, 2026-11-30)

Status: PRE-REGISTERED, not run.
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
