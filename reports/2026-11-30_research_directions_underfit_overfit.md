# Research Directions for the Underfit, Overfit and Drift Findings (2026-11-30)

Status: research only.
No experiment was run, no model was trained and no data was modified.
Every number below is quoted from an existing repo report or from the train-side split of an existing results file.
The companion plan is `todos/2026-11-30_final_research_plan.md`.

## 1. Scope and leakage guard

- Evidence used: the 29 selection origins (66 to 118), the 4 old validation origins (79, 92, 105, 118, a subset of selection), in-sample fits of the global GBM, and code.
- Evidence not used: any confirmation (22 origins) or old-test (2023) label, forecast, error or score, and any E6 result.
- The contaminated files `reports/2026-11-29_e6_*.md`, `kaggle_e6_*` and `reports/2026-11-29_phase1_signal_eda.md` were not opened.
- Disclosure: some files the task asked me to read also print holdout numbers (`reports/baseline_tron_nhom_hai_cach_chia.md`, the three Client 18 method reports, the Client 0 routing reports, `reports/thi_nghiem_client0_1_2.md`, `reports/thi_nghiem_client0_3_4.md`, `reports/thi_nghiem_kmeans_feature.md`, `ket_qua/Quyen/bao_cao.md`), and a heading scan of `todos/2026-11-29_next_experiments_plan.md` displayed E6 status lines.
  Those holdout and E6 numbers were seen but are not quoted, used as evidence or used for design here.
- From results files that hold several splits, only the `old_validation_2022` and `new_selection` entries were printed (Client 18 direct learner) or only the selection rows (`reports/forecast_hai_tang/results.json`, `reports/forecast_bias_loss/results.json`).
- Client 0 labels are not trusted at any selection or old validation origin (E4.0), so no train-side Client 0 number is evidence.

## 2. Data units (for reference)

- Source CSV: one row is one series (Client, Warehouse, Product) with one column per week.
- Long table `clean/vn1_long.parquet`: one row is one series in one week, with `client`, `warehouse`, `product` (int64), `unique_id` (string), `week` (Monday timestamp), `sales` (int64 units), `price` (float64), `revenue` (float64, the forecast target).
- One real record: `18_177_10125`, week 2021-08-30, sales 52, price 135.18, revenue 7029.48.
- GBM design matrix: one row is one (series, origin, horizon h) triple with 54 float32 columns.

## 3. Facts about the current model (verified in code)

Code read: the synchronized demo-package copies `kaggle_e7_1/pulled/e7_1_src/scripts/07_forecast_v2.py`, `.../06_forecast.py`, `.../thu_nghiem_toi_uu/b1_thanh_phan.py` and `.../mo_hinh/thong_tin_mo_hinh.json`.
The workspace file `scripts/07_forecast_v2.py` differs from the demo package and was left untouched.

| Question | Fact | Where |
| --- | --- | --- |
| How many models over horizons | One global `HistGradientBoostingRegressor` for all clients and all 13 horizons, refit at every origin | `fit_predict` |
| Direct or recursive | Direct: each (series, h) row is predicted independently from features computed at the origin; no forecast is fed back as an input | `features`, `fit_predict` |
| How h enters | `h` is a feature; per-h columns are `h`, `woy`, `is_bf`, `season_global`, `season_client`, `season_own`, `season_global_2y`; all other columns are repeated over the 13 rows of a series | `features` (`per_h`) |
| Target | Revenue of week o+h-1 divided by the series scale s (13-week mean, else 52-week mean), clipped to [0, 30] | `features`, `fit_predict` |
| Loss | Poisson deviance | `thong_tin_mo_hinh.json`: `loss: poisson` |
| Hyperparameters | 250 iterations, learning rate 0.07, 63 leaves, 100 samples per leaf, L2 1, seed 0, scikit-learn 1.8.0 | same |
| Sample weight | s to the power 0.5 (chosen on old validation among 0, 0.5, 1), normalized to mean 1 | `fit_predict`, `p: 0.5` |
| Training rows | Training origins t = 30, 33, ..., o-13, all 13 horizons per t, so every training target is observed before o; random subsample to 1.2 million rows | `training_set` |
| Freshest training example | For every h, the latest training origin is o-13, so no training example uses features newer than 13 weeks before the origin | same |
| Series not modelled | Not launched, dormant (26 weeks without sale) and zero-scale series get 0 from the GBM | `idx` mask, `series_state` |
| Blend | Per demand class linear weights of GBM, Chronos-2, naive and TSB (alpha 0.2), weights fitted on old validation | `trong_so_tron.json` |

## 4. Q1: feature engineering

### 4.1 Inventory of features that exist or were already tested

The 54 current columns are documented in `reports/inspect_features_hien_tai.md` and defined in `features` of `07_forecast_v2.py` (with `series_state` and `season_ratios` of `06_forecast.py`).

| Name | Definition (all from weeks before the origin) | Where defined | Tested result on train side |
| --- | --- | --- | --- |
| `last`, `lag2` to `lag4` | Revenue 1 to 4 weeks before the origin over s | `07_forecast_v2.features` | In the model |
| `m4`, `m8`, `m13`, `m26`, `m52`, `log_scale` | Window means over s; log(1+s) | same | In the model |
| `max13`, `max52`, `std13`, `cv2` | Peaks, dispersion, squared CV (cap 20) | same | In the model |
| `trend_4_13`, `trend_13_52` | log((m4+0.1)/(m13+0.1)), log((m13+0.1)/(m52+0.1)) | same | In the model |
| `nz4`, `nz13`, `nz26`, `nz52`, `adi`, `zero_run`, `group` | Selling-week shares, mean inter-demand interval (cap 60), current zero run, Syntetos-Boylan class | same, `06.series_state` | In the model |
| `age` | Weeks since first sale (cap 156) | same | In the model |
| `log_price`, `price_rel`, `price_chg` | Last price, last over median price, last over 13-week mean price | same | In the model |
| `h`, `woy`, `is_bf` | Horizon, ISO week of the target week, ISO weeks 47 and 48 flag | same (`per_h`) | In the model |
| `q4_share`, `flag_q4` | Q4 share of the last 52 weeks; flag when share at least 0.40 | `06.series_state` | In the model |
| `season_global`, `season_client`, `season_global_2y` | Same-week-last-year ratio of a fixed cohort (week o-52+h over the mean of o-65 to o-52), global and client (shrunk to global), two-year average | `06.season_ratios` | In the model |
| `season_own`, `season_own_h13` | Series revenue in the 3 weeks around target-52 over the series mean of o-65 to o-52; same for the next-13-week window | `07.features` | In the model |
| `client_*`, `wh_*`, `prod_*` (`_log13`, `_mom_4_13`, `_mom_13_52`, `_n`, `_share`) | Level, momentum, count of existing series, share of the series at client, warehouse and product level | same | In the model |
| `prod_sibling_level`, `client` | Same product in other warehouses; client id (categorical) | same | In the model |
| Event-week group (`is_event_week`, `weeks_to_next_event`, `prev_year_event_intensity`, `target_q4`) | Warehouse event calendar of the prior year (at least 40 percent of at least 10 active series lump) | E7.1, `scripts/e7_1_event_flag.py` | Did not help: selection full -0.53, Client 18 -0.96, old validation Client 18 +2.14, gain lost without 2021 Q4 |
| `momentum_13_52` | log1p(clip(m13/m52, 0, 10)) | E8.1, `scripts/e8_1_momentum.py` | Running; pre-registered as nearly redundant with `m52`, `trend_13_52`, `client_mom_13_52` |
| K-means cluster label instead of `group` | K = 4 label as the GBM class input | `scripts/35_so_sanh_feature_kmeans_tron_nhom.py` | Did not help on selection: full 64.05 to 64.08, other 45 64.94 to 65.02 |
| Client x warehouse catalogue group (`cw_log13`, `cw_mom4_13`, `cw_mom13_52`, `cw_active13`, `cw_zero_share13`, `cw_new_share13`, `cw_share13`) | Client-warehouse level, momentum, active-series share, zero share, new-series share, series share | `reports/thi_nghiem_client0_1_2.md` (Experiment 1, older block protocol) | Did not help on selection: full 71.18 to 71.69, other 45 66.27 to 66.91 |
| Same-store YoY growth and warehouse seasonal shrinkage (post-processing) | 15 percent blend of last-year 3-week level times client same-store growth; warehouse seasonal profile for series under 52 weeks | `scripts/22_client0_tang_truong.py` (Experiment 3, block protocol) | Selection full 71.18 to 70.89, but 3 of 5 selection blocks worse |
| WH177 x h/13 (in the Client 18 direct learner) | `is_warehouse_177 * h/13` | `kaggle_client18_methods/wh177_horizon_feature_code/` | Selection Client 18 75.87 (direct learner) to 75.97, old validation 69.86 to 69.79: no effect |
| Client 21 WH136 x h/13; Client 18 target quarter x h/13 (4 columns) | Client-conditional lead interactions | `reports/2026-11-29_priority_top_contributor_feature_ablation.md` | Pre-registered, never run |
| Client 5 level x h, Client 14 WH198 level, Client 18 warehouse level, Client 38 trend x h | Client-conditional feature families | `todos/todo_2026-11-29_top10_feature_ablation.md` | Planned only; motivated by holdout diagnostics, so the motivation is contaminated |
| Holiday window ISO 46 to 49 (W2), month position (W3), O1 4/13 and O2 13/52 client momentum, O3 lagged bias, O4 lump breadth | Signal tests, not model features | `reports/2026-11-29_underfit_top10_analysis.md` | W2 passed for Client 18, 22, WH177 but falls to 1.3 points without one season; O2 passed for Clients 22 and 30, with gain -25 for Client 18; others failed |
| `weeks_since_peak`, `ref_lag1_ratio`, `ref_trend_13_52`, `agg_trend_13_52`, `active_ratio_13_vs_prev13` | Signal tests | `reports/2026-11-29_phase1_selection_only.md` | No cell-level signal passed; one weak origin-level pass (WH177 `agg_trend_13_52`) |

### 4.2 What the inventory says about room left

- Every standard family named in the question is already in the model or was tested: calendar (week of year, Black Friday, Q4), same-week-last-year ratios at series, client and global level, momentum and level change (4/13, 13/52 at series, client, warehouse and product level), intermittency descriptors (ADI, CV2, selling shares, zero run, class), hierarchy aggregates, price, and age.
- Cyclical sin/cos encodings add nothing for trees, because a tree split is invariant to monotone transforms and `woy` already separates weeks; sin/cos only joins week 52 to week 1, which matters little with 13-week horizons.
- Month and quarter of the target week are deterministic functions of `woy`, so a tree can already form them.
- Breadth and catalogue dynamics (active share, zero share, new share at client x warehouse) were tested as one group and worsened selection, so they are not proposed again.
- Lump recency (weeks since peak) failed the selection-only signal test, and `max13`, `max52`, `zero_run` cover it.
- Event and holiday calendars failed E7.1, and the W2 window overlaps `is_bf`.
- Horizon interactions (`h` times an indicator) failed in the Client 18 direct learner, and trees can split on `h` jointly with any column.
- Train-side ceiling for any feature fix: on selection the full VN1 of 64.0 splits into level 21.9, weekly profile 2.1 and series mix 40.1 (`reports/2026-11-29_train_error_analysis.md`), and the exact-level oracle gain is 9.7 points with a bias that changes sign across origins (-42.8 to +31.2).
- Conclusion: the feature space of history-only, origin-known columns is close to exhausted; the remaining error is mostly series-level timing (a floor for history-only inputs) and level drift that appears after the origin.

### 4.3 New feature proposals (each checked against the inventory)

| Proposal | How it differs from the inventory | Mechanism | Expected gain bound (train-side) | Falsifier | Verdict |
| --- | --- | --- | --- | --- | --- |
| F1 Seasonally aligned growth group: `yoy13_series = log((m13+0.1)/(m13 at o-65 to o-52 + 0.1))` and `yoy13_client_same_store` (client revenue of the last 13 weeks over the same 13 weeks one year earlier, only series alive in both windows) | `trend_13_52` and `*_mom_13_52` compare the last 13 weeks with the trailing year, so they mix seasonal phase with growth; `season_own` uses the last-year base but never compares it with the current level; Experiment 3 used same-store growth only as a fixed 15 percent post-hoc blend, not as a learned input | Separates "the level grew" from "we are in a high season"; the O2 13/52 signal had rho 0.83 for Client 18 but a gain of -25, consistent with seasonal confounding (inference, not tested); Client 14 YoY growth fell from +75 to +13 to -31 percent before its decline (train-era EDA) | Small: Experiment 3 gave -0.29 full on selection under the older protocol with mixed blocks; the level part it can touch is the drift of Clients 14, 22, 30, 38; expected 0 to 0.5 pp full | No improvement of at least 0.10 pp on both splits, or the gain disappears without 2021 Q4 or without 2022 Q4 targets | Testable on selection (E9.5 in the plan) |
| F2 Scope-level cold-start allowance (not a feature): add to each client the trailing share of revenue earned by series first sold in the last 13 weeks, spread over the client's modelled series in proportion to their forecasts | No inventory column can carry it, because not-launched series have no rows; `cw_new_share13` was an input of the GBM, not an allowance on the output | Not-launched series are 6.4 percent of selection revenue, 9.7 percent of absolute error and -2.3 pp of full bias; the GBM gives them 0 by construction | Bias part only, at most about 2 pp full; MAE rises on the series that receive the mass | Selection full VN1 or bias does not improve, or the share is too unstable (Client 18 excluding WH177 ranges 1.3 to 33.6 percent) | Testable (E9.7) |
| Warehouse same-week-last-year ratio | Overlaps E7.1 (`prev_year_event_intensity` is warehouse level at target-52), `wh_*` and the warehouse seasonal shrinkage of Experiment 3 | - | - | - | Dropped as redundant |
| Active-series breadth for Client 14 | Tested as `cw_active13`, `cw_zero_share13` | - | - | - | Dropped as redundant |
| Lump-recency descriptors | Covered by `max13`, `max52`, `zero_run`; `weeks_since_peak` failed | - | - | - | Dropped |
| Holiday window, month-end, quarter-end, sin/cos calendar | Covered by `woy`, `is_bf`; month-end failed in the train-era EDA | - | - | - | Dropped |
| Target-week price | Unknown at the origin | - | - | - | Not possible |

Note on leakage for F2: the panel lists series before their first sale, so using the identity of a not-yet-launched series would leak the future catalogue; the allowance must be spread over series that already exist at the origin.

## 5. Q2: zero cells and two-stage models

### 5.1 How much error sits in zero cells (train side)

| Cell set | Selection (29 origins) | Old validation (4) | Source |
| --- | --- | --- | --- |
| Zero-actual cells, share of full blend absolute error | 11.8% | 12.2% | train error analysis, cell-type table |
| Zero-actual cells, contribution to full GBM bias (modelled cells) | +6.7 pp | +7.2 pp | underfit analysis, cell-type table |
| Zero-actual share of error, Client 14 / Client 30 / Client 18 excl. WH177 | 28.0% / 20.5% / 17.2% | 30.7% / 20.8% / 17.7% | train error analysis |
| Lump cells (at least 2 times the trailing 13-week mean), share of error / bias contribution | 30.9% / -13.8 pp | 28.8% / -11.9 pp | both reports |
| Zero-forecast by construction: not-launched class, revenue share / error share / bias contribution | 6.4% / 9.7% / -2.3 pp | 6.5% / 9.7% / -2.3 pp | train error analysis, demand-class table |
| Zero-forecast by construction: dormant class | 0.2% / 0.4% / -0.2 pp | 0.2% / 0.3% / -0.2 pp | same |

- Known: about 12 percent of absolute error is over-forecast on cells that sold nothing, and about 10 percent comes from cells the GBM forecasts as exactly zero because the series has no usable history.
- Not quantified in the repo: the share of error on modelled cells whose blend forecast is exactly zero or near zero; the plan adds a read-only diagnostic (E9.0).
- Zero-actual over-forecast (+6.7 pp) and lump under-forecast (-13.8 pp) offset each other in the bias, so a model that only sharpens zeros without lifting lumps pushes the full bias further negative.

### 5.2 What the repo's two-stage evidence shows (train side only)

| Experiment | Design | Selection result | Old validation result | Reading |
| --- | --- | --- | --- | --- |
| Global two-stage, older block protocol (`reports/forecast_hai_tang/results.json`, sklearn 1.6.1) | Classifier P(y>0) times Poisson regressor on y>0 replaces the GBM component for all clients | Full 71.18 to 70.46 (23 of 29 origins better); MAE 54.74 to 54.99; bias -15.27 to -13.92; other 45: 66.27 to 65.63 | Full 64.27 to 65.67 (3 of 4 origins better); MAE 53.17 to 54.66; bias -10.43 to -7.20 | The gain is a level lift (bias toward zero), with MAE slightly worse; it is not better discrimination of selling weeks |
| Client 0 routing on the final blend (`reports/thi_nghiem_tron_nhom_routing_client0.md`) | Two-stage replaces only the Client 0 GBM component; other clients byte-identical | Full 64.05 to 64.00 | Full 58.12 to 58.23 | Uninterpretable train-side: Client 0 labels are flat-period artifacts at these origins, and other clients cannot change by construction |

- The earlier decision to drop the global two-stage model and route only Client 0 was taken on confirmation numbers, so it is contaminated reasoning; on train-side evidence alone the global hurdle is an open question, but its signature is a level shift, which a scalar can also produce.
- Why a hurdle lifts the level: p times z is fitted as two separate models, so the product is not mean-calibrated like the single Poisson model (whose in-sample bias is near zero), and the size model trained only on positive cells is pulled up by lumps.

### 5.3 Methods for intermittent demand and fit to a revenue MAE plus |bias| metric

| Method | What it estimates | Fit to this data and metric | Repo status |
| --- | --- | --- | --- |
| Croston, SBA | Mean demand rate (SBA removes Croston's positive bias) | Flat per-series mean; no season or events; only for the intermittent and lumpy classes (11.7 percent of selection revenue, 17.6 percent of error) | Computed in `06.smoothing_family`, not in the blend |
| TSB | Mean rate with a decaying occurrence probability (handles obsolescence) | Same limits; decays after zero runs, which helps dormant drift | In the blend (0.55 of the intermittent class) |
| ADIDA, IMAPA | Temporal aggregation then disaggregation of a flat level | Reduces variance of the rate; flat; small revenue scope | Not tried |
| Hurdle or zero-inflated GBM | Mean as P(y>0) times E[y given y>0] | Same target as Poisson; helps only if occurrence and size have different drivers; watch calibration | Tested (5.2) |
| Tweedie loss | Mean under a compound Poisson-gamma variance (point mass at zero plus a continuous right tail) | Natural for revenue, which is continuous when positive; same mean target as Poisson, only the variance weighting differs | Not available in scikit-learn HGB; needs LightGBM |
| Quantile (pinball) loss | A chosen quantile | Median loss gave the lowest MAE but a large negative bias (5.4) | Tested on old validation |

### 5.4 The metric-optimal point forecast for MAE plus |bias|

Write the scope error as e_i = f_i - Y_i over cells i, with VN1 proportional to J(f) = E[sum_i |e_i|] + E[|sum_i e_i|].
The derivative with respect to one forecast is (2 F_i(f_i) - 1) + (2 P(S > 0) - 1), where F_i is the predictive distribution of cell i and S = sum_i e_i.
Setting it to zero gives F_i(f_i) = P(S <= 0) for every cell, so the optimum forecasts every cell at one common quantile level tau*.
tau* solves sum_i q_i(tau*) = the (1 - tau*) quantile of the scope total, which is close to the expected scope total when the total is concentrated.
Implications:
- MAE alone (no bias term) gives the cell median (tau = 0.5); the bias term alone asks for an unbiased total; together they ask for one shared quantile whose sum is unbiased.
- For right-skewed, zero-heavy cells the median is below the mean, so tau* is above 0.5.
- A cell whose probability of zero exceeds tau* should be forecast as exactly 0, and the mass is moved to cells where it is cheaper; this is the only route by which a hurdle can lower MAE without hurting the bias.
- Cell-wise means are not optimal either, because the mean sits at different quantile levels in different cells; but means give an unbiased total, which matters as much per cell as the MAE term.
- Repo evidence on old validation (older protocol, `reports/forecast_bias_loss/results.json`): Poisson mean VN1 64.05 (MAE 54.6, bias -11.5); quantile 0.5 VN1 71.24 (MAE 52.6, bias -21.3); quantile 0.65 VN1 67.74 (bias -1.1, MAE 58.1); Poisson times 1.10 VN1 63.48 (bias -2.6, MAE 56.6).
  At similar pooled bias the separately trained quantile model has a worse MAE than the scaled mean, so direct quantile regression on sparse normalized targets is too noisy to reach the theoretical gain.
- Practical rule: keep a mean-type training loss (Poisson or Tweedie), and if a common-quantile rule is tried, derive the quantiles from the fitted mean plus a parametric distribution, with tau* fixed by in-sample balance rather than tuned (E9.6).

## 6. Q3: horizon error growth, model families and losses

### 6.1 (a) How horizons are handled now

The model is direct, not recursive and not DirRec: one global model with `h` as a feature predicts all 13 horizons from origin features (section 3).
Errors therefore do not accumulate through fed-back forecasts; the growth with h comes from staler information (the features are 1 to 13 weeks older than the target week) and from drift between training and target periods.
One structural detail matters: training origins stop at o-13, so even h = 1 is learned only from examples whose features are at least 13 weeks older than the forecast origin.

### 6.2 Evidence that the gap is out-of-sample and grows with horizon

| Scope (selection) | OOS VN1 h1-3 to h10-13 | IS VN1 h1-3 to h10-13 | OOS bias h1-3 to h10-13 | IS bias h1-3 to h10-13 |
| --- | --- | --- | --- | --- |
| Client 18 | 67.6 to 80.8 | 42.0 to 55.0 | -14.2 to -20.4 | -1.7 to +1.8 |
| Client 22 | 38.1 to 70.4 | 25.3 to 43.1 | -3.1 to -3.7 | -2.6 to +7.2 |
| Client 38 | 29.2 to 57.4 | 23.8 to 35.5 | -4.3 to -23.5 | +1.3 to -0.5 |
| Client 14 | 101.6 to 143.5 | 69.2 to 70.5 | +6.9 to +20.0 | +1.1 to -0.3 |
| Full blend (by h) | 48.7 (h1) to 70.4 (h13) | - | -2.5 to -8.6 | - |

Source: `reports/2026-11-29_underfit_top10_analysis.md` and `reports/2026-11-29_train_error_analysis.md`.
In-sample bias stays within about 3 points of zero for every client except Client 0, while out-of-sample bias is large, so the bias is drift after the training window, not a fitting bias.
Eight of twelve scopes have an IS/OOS ratio below 0.75 (generalization gap); genuine underfit is limited to Client 5 and the untrusted Client 0.

### 6.3 (b) Model families against horizon growth

| Family | Pros for this data | Cons for this data | Repo evidence | Worth testing |
| --- | --- | --- | --- | --- |
| Direct, one model with h feature (current) | Pools all horizons; no error feedback | Freshest example 13 weeks old; long h has weaker features | Baseline | Keep; test fresher training rows (E9.1) and recency weights (E9.2) |
| Recursive | One-step model, uses the newest data | Feeds predicted values back; on sparse lumpy series a mispredicted lump propagates; zero-heavy inputs make feedback noisy | None | No |
| DirRec | Per-horizon model with predicted lags | 13 models, more variance, plus the recursion noise | None | No |
| Per-horizon separate GBMs | Horizon-specific fit | Less data per model; the shared model already splits on h | None | Low priority, not planned |
| Self-trained multi-horizon neural nets (N-HiTS, TFT, PatchTST, TimeMixer++ class) | Native multi-horizon outputs | Short history (183 weeks), many new series; repo nets lost clearly | Old validation (2022, earlier protocol): GBM single model 64.0; ModernTCN 75.4, TimeXer 76.9, TiDE 78.8, xLSTM 82.4 (`ket_qua/Quyen/bao_cao.md`) | No |
| Foundation models (Chronos-2, Sundial class) | Zero-shot, no training drift | Chronos-2 alone was worse than the GBM on old validation (70.0 against 64.0) and is already in the blend | Same report | No new run |
| Hierarchical reconciliation | Forces coherent totals | Weekly profile error is only 2.1 points; the top level has the same drift; WLS reconciliation gave no change on selection (71.18 to 71.18, older protocol) | `reports/thi_nghiem_client0_1_2.md` | No |
| Horizon-dependent shrinkage or horizon-bucket blend weights | Cheap post-processing | The blend adds only 0.37 over the GBM on selection; horizon-bucket scalars for WH177 were rejected | Train error analysis | Low priority, not planned |
| Scale-free client-specific direct learner (Client 18 design) | Client-specific shape, fresh rows | See 6.5 | See 6.5 | Decomposed into single factors (E9.1, E9.8) |

### 6.4 (c) Losses

Current loss: Poisson deviance on the normalized target, sample weight s^0.5 (section 3).
Prior repo evidence on loss changes (old validation, older protocol, `reports/forecast_bias_loss/results.json`):

| Variant | VN1 | Pooled MAE | Pooled bias |
| --- | ---: | ---: | ---: |
| Poisson (control) | 64.05 | 54.57 | -11.45 |
| Poisson times 1.05 (scalar ceiling) | 62.59 | 55.43 | -7.03 |
| Quantile 0.5 | 71.24 | 52.58 | -21.31 |
| Quantile 0.65 | 67.74 | 58.10 | -1.12 |
| Custom VN1 loss, lambda 0 | 70.83 | 53.23 | -19.30 |
| Custom VN1 loss, lambda 1 | 65.14 | 55.92 | -9.54 |
| Custom VN1 loss, lambda 3 | 223.22 | 118.67 | +35.93 |

The in-sample Poisson bias at the four fits was between 0.00 and 0.20 percent, so a bias penalty during training has nothing to penalize.
This is the core reason a new training loss is unlikely to beat Poisson: the error is out-of-sample drift, and the loss only sees in-sample data.

Candidate designs and honest likelihood:

| Candidate | Design | Likelihood of a gain | Why | Fair test |
| --- | --- | --- | --- | --- |
| C1 Tweedie deviance (power 1.2 to 1.8) | Same mean target, variance grows with mean to the power p | Low | Changes only the weighting of large against small cells; Poisson is already mean-unbiased in sample | Two sequential pairs: LightGBM Poisson against sklearn Poisson (engine), then LightGBM Tweedie against LightGBM Poisson (E9.9) |
| C2 Horizon-weighted loss | Weight rows by h | Very low | With h as a feature, the population minimizer per h is the conditional mean whatever the weights; only finite-sample trade-offs move | Not planned |
| C3 Aggregate-bias penalty (VN1 surrogate) | Penalize per-origin bias in training | Rejected | Tested: lambda 1 worse than Poisson, lambda 3 diverged; no in-sample bias to remove | Not planned |
| C4 Quantile or median loss | Pinball | Rejected | Tested: median raises VN1 by 7 points through bias | Not planned |
| C5 Common-quantile decision layer | Keep the Poisson mean; per cell take the tau* quantile of a Tweedie distribution with that mean and a dispersion fitted in sample per demand class; tau* set so that the in-sample revenue-weighted total is unbiased (no selection tuning) | Low to medium | Derived from the metric (5.4); preserves the total in sample, so it can only move MAE; the bound is the zero-actual share (about 12 percent of error) | One-factor pair on the decision rule (E9.6) |
| C6 Recency-aware training data (not a loss) | Add fresh partial-horizon rows (E9.1) or decay weights by training-origin age (E9.2) | Medium | Targets the actual failure mode (drift between training and target periods) | E9.1, E9.2 |

Answer to "is a new stable data-driven loss feasible": a stable loss is feasible (C1, C5 are stable), but the evidence says a loss change cannot remove drift that is absent in sample, so the expected gain is small; the more promising lever is what data the loss sees (C6).

### 6.5 (d) The Client 18 design

Design as implemented (`kaggle_client18_methods/code_dataset/client18_experiments.py`, `direct_prediction` and `hist_features`):
- Pseudo-origins every 3 weeks from week 13 to the origin, using every (pseudo-origin, h) pair whose target week is before the origin, so short horizons get rows up to the last week before the origin.
- Inputs: the 13 last weekly revenues divided by their mean, selling share, log scale, current zero run, log of the 4-week and 13-week normalized means, h, day-of-year sin, cos and cos(2x) of the target week, warehouse code (categorical), product and warehouse mean normalized levels.
- Label: target revenue over the 13-week mean (floor 1), capped at 30; Poisson HGB with the baseline hyperparameters, sample weight sqrt of scale; prediction multiplied back by the 13-week mean; it replaces the whole blend forecast for the 741 Client 18 series.

Why it is scale-free and direct: the label and inputs are ratios to the series level, so one model pools series of any size, and the forecast is re-anchored to the level at each origin; each h is predicted directly from origin information.
Important correction: the global GBM is also scale-free in exactly this sense (its label is revenue over s, which is the 13-week mean), so scale-freeness is not what distinguishes the two.
The real differences are: (1) training rows up to the origin for short horizons, (2) Client 18 data only, (3) a compact raw-lag feature set without prices, season ratios or hierarchy momentum, (4) smooth day-of-year encoding learned from Client 18 alone, (5) all Client 18 series modelled, including not-launched ones with a scale floor of 1.

Train-side evidence (only `old_validation_2022` and `new_selection` entries of `kaggle_client18_methods/pulled/final-direct/client18_method/results.json`):

| Metric | Before (blend) | After (direct learner for Client 18) |
| --- | ---: | ---: |
| Client 18 VN1, selection | 75.89 | 75.87 |
| Client 18 MAE / bias, selection | 54.51 / -17.46 | 55.40 / -18.40 |
| Client 18 VN1, old validation | 71.19 | 69.86 |
| Client 18 MAE / bias, old validation | 52.77 / -16.24 | 52.93 / -14.54 |
| Full VN1, selection / old validation | 64.05 / 58.12 | 63.90 / 57.88 |

| Client 18 quarter (selection) | Origins (partial) | VN1 Before | VN1 After |
| --- | --- | ---: | ---: |
| 2021Q4 | 6 (6) | 112.89 | 101.24 |
| 2022Q1 | 13 (12) | 75.11 | 72.86 |
| 2022Q2 | 13 (12) | 57.86 | 68.01 |
| 2022Q3 | 13 (12) | 70.09 | 80.47 |
| 2022Q4 | 8 (7) | 84.32 | 80.73 |
| 2023Q1 | 1 (1), fewer than 3 | 113.69 | 91.56 |

What it fixes (inferred): it helps in the Q4 and Q1 ramp quarters, which is consistent with a client-specific seasonal shape and fresher rows.
What it does not fix: overall selection VN1 is flat (MAE worse by 0.89, bias worse by 0.94), Q2 and Q3 get about 10 points worse, which is consistent with day-of-year effects learned from one or two mid-year events per year (June 2021, July 2022 in WH177); it cannot anticipate within-horizon level changes, new series or event timing; the 13-week anchor carries any recent lump into all 13 forecasts.
Horizon growth by h was not reported for this learner, so no claim about horizon growth can be made.
Generalization to Clients 22, 30, 14 is unlikely to help: Clients 22 and 30 are overfit (IS/OOS 0.53 and 0.56), and a client-only model has less data and more variance; Client 14's problem is a decline inside the horizon after its origin, which re-anchoring cannot foresee, and the global model already re-anchors on the same 13-week level.
Recommendation: test the plausibly causal ingredients one at a time in the global GBM (fresh partial-horizon rows, E9.1), and only then a Client 18 client-specific branch with the global feature set (E9.8).

## 7. Literature notes

Peer-reviewed, 2025 or later (venue checked online on 2026-11-30; DOI or proceedings page given where found):

| Reference | Venue | Relevance here |
| --- | --- | --- |
| Damato, S., Azzimonti, D., & Corani, G. (2025). Forecasting intermittent time series with Gaussian Processes and Tweedie likelihood. doi:10.1016/j.ijforecast.2025.10.001 | International Journal of Forecasting (special issue ML/AI-Driven Forecasting in the Supply Chain); volume and pages not verified | Supports Tweedie as a distribution with a mode at zero and a long tail for intermittent series; the authors note that the Tweedie loss used for point models is a rough approximation of the density; motivates C5 |
| Rombouts, J., Ternes, M., & Wilms, I. (2025). Cross-temporal forecast reconciliation at digital platforms with machine learning. 41(1), 321-344. doi:10.1016/j.ijforecast.2024.05.008 | International Journal of Forecasting | ML reconciliation across levels; here the weekly profile error is only 2.1 points, so reconciliation has little to fix |
| Liu, Y., Qin, G., Shi, Z., Chen, Z., Yang, C., Huang, X., Wang, J., & Long, M. (2025). Sundial: A family of highly capable time series foundation models. PMLR 267:39295-39317 | ICML 2025 | Current foundation-model class; the repo's Chronos-2 evidence suggests zero-shot models do not beat the GBM on this data |
| Wang, S., Li, J., et al. (2025). TimeMixer++: A general time series pattern machine for universal predictive analysis | ICLR 2025 (oral) | Current multi-horizon neural class; the repo's self-trained nets lost by 11 to 18 points on old validation |
| Zanotti, M. (2025). On the retraining frequency of global forecasting models. Machine Learning with Applications, 22, 100769. doi:10.1016/j.mlwa.2025.100769 | Machine Learning with Applications (Elsevier; Scopus indexing assumed, not verified) | Less frequent retraining kept accuracy for global retail models; relevant to how much recency (E9.1, E9.2) can matter |
| Yılmaz Sucuoğlu, B., Beyca, Ö. F., & Kosanoğlu, F. (2026). Forecasting intermittent sales in fashion retail: A two-stage machine learning approach. Forecasting, 8(4), 56. doi:10.3390/forecast8040056 | Forecasting (MDPI; Scopus indexing assumed, not verified) | Two-stage occurrence plus size beat one-stage models on a WRMSSE metric; the metric differs from VN1, so the result does not transfer directly |
| Vandeput, N. (2025). Learnings from the VN1 Forecasting Competition. Foresight, 77, 8-13 | Foresight: The International Journal of Applied Forecasting (practitioner journal; indexing not verified) | Context on top VN1 entries only; not used as evidence |

Foundational background (pre-2025, named only, not relied on): Croston (1972, Operational Research Quarterly); Syntetos and Boylan (2005, International Journal of Forecasting); Teunter, Syntetos and Babai (2011, European Journal of Operational Research), TSB; Nikolopoulos et al. (2011, Journal of the Operational Research Society), ADIDA; Petropoulos and Kourentzes (2015, Journal of the Operational Research Society), IMAPA; Ben Taieb et al. (2012, Expert Systems with Applications), multi-step strategies; Gneiting (2011, Journal of the American Statistical Association), consistent scoring and point forecasts; Kolassa (2020, International Journal of Forecasting), the best point forecast depends on the error measure; Montero-Manso and Hyndman (2021, International Journal of Forecasting), global models; Wickramasuriya, Athanasopoulos and Hyndman (2019, Journal of the American Statistical Association), MinT; Januschowski et al. (2022, International Journal of Forecasting), forecasting with trees.

Preprints found during the search (for example on hurdle transformers, gradient boosting for intermittent demand and foundation-model benchmarks) were excluded under the project rule.
The 2025 peer-reviewed literature on hurdle GBMs for revenue metrics is thin, so the hurdle recommendation rests mainly on the repo's own evidence.

## 8. Uncertainty and limits

- Every number is a single deterministic seed; differences below about 0.1 pp are noise.
- Old validation is a subset of selection, so agreement between them is a consistency check, not replication.
- Selection holds only two Q4 seasons, and 2021 Q4 targets come from the earliest origins with the smallest training sets, so seasonal effects and data scarcity are confounded.
- The global two-stage, catalogue-feature, growth-decomposition and bias-loss results come from older protocols (block training or 4 old validation fits, scikit-learn 1.6.1); they are priors, not paired evidence under the current per-origin protocol.
- The common-quantile derivation assumes the per-origin denominator is fixed and the cells' predictive distributions are known; it is a guide for design, not a guarantee.
- Gain bounds in sections 4 and 6 are upper-bound style estimates from oracle decompositions and are not out-of-sample evidence.
- Verification level: inspected (reports, results files and code read); no new execution.
