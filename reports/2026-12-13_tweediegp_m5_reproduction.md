# Official TweedieGP M5 reproduction, 2026-12-13

## Scope and provenance

The upstream submodule is pinned at `2567d1322c8cc65f19df4f2d1774c610b167fb66` and was not edited.
Only the M5 block of `data/datasets.R` and M5 code cells 36-39 of `data/datasets.ipynb` were executed, in that order.
The raw ZIP comes from `m5::m5_download()` in archived R package `m5` 0.1.1, whose source URL is `https://github.com/krzjoa/m5-data/raw/main/datasets/m5.zip`.
The package's `datasets.R` cleanup removes the ZIP and retains the two evaluation sales CSV files.
No credentials or license acceptance were required.

The official paper is Damato, Azzimonti and Corani (2025), [International Journal of Forecasting, DOI 10.1016/j.ijforecast.2025.10.001](https://doi.org/10.1016/j.ijforecast.2025.10.001), [open PDF](https://zenodo.org/records/18155510).
The downloaded PDF had SHA256 `82ff0aabddb950ffe3c0256776c1ce78b7961d9dcc58fff3960493ac6ccb6c96`.

## Environment and exact data protocol

Python 3.11.5 was selected because upstream `environment.yml` pins Python 3.11.0 and the relevant package releases support Python 3.11.
The project-local `.venv-m5-311` contains NumPy 1.26.4 and pandas 2.2.3 for the notebook cells.
Conda and R were initially absent from PATH.
R 4.6.2 and archived `m5` 0.1.1 were installed under project-local `.m5-reproduction`; `m5` declares R >= 3.5.0.
R elapsed approximately 9 seconds for the M5 block and Python approximately 34 seconds for the four M5 notebook cells on this host.

From the project root, the R execution was equivalent to:

```r
.libPaths(c(".m5-reproduction/R-lib", .libPaths()))
options(timeout = 300)
setwd("third_party/TweedieGP/data")
lines <- readLines("datasets.R")
first <- grep("^#M5 dataset$", lines)
stopifnot(length(first) == 1)
eval(parse(text = paste(lines[first:length(lines)], collapse = "\n")))
```

The Python execution imported `os`, `datetime`, NumPy and pandas, set `PATH = os.getcwd()` inside `third_party/TweedieGP/data`, then executed the unmodified source of notebook code cells 36, 37, 38 and 39 in order.
The author code reads both evaluation sales files, removes the first five item and store identifier columns with `.iloc[:, 5:]`, concatenates the daily demand columns horizontally, and writes `data.csv` without an index.
It also writes `test.json` with all 1,969 days and `train.json` with the last 12 days removed, as written in the notebook.
The model loader uses only `data.csv` and takes the last 28 days as its forecast horizon.

Each source CSV row is one item-store demand series, with five string identifier columns `item_id`, `dept_id`, `cat_id`, `store_id`, and `state_id`, followed by nonnegative integer daily unit counts.
The train source has 30,490 rows and daily columns `d_1` through `d_1941`; the test source has 30,490 rows and `d_1942` through `d_1969`.
Each `data.csv` row is the same item-store series, with 1,969 integer daily unit-count columns `d_1` through `d_1969` and no identifiers.
The exact validated shape is 30,490 rows by 1,969 columns, with no missing or negative demand values and no all-zero training series.
A read-only chunked check confirmed identical source identifiers, row order, and all 60,034,810 output values against the two source CSV files.
No raw records were printed.

| Artifact | SHA256 |
| --- | --- |
| `sales_train_evaluation.csv` | `c21a519596680feb86f27a9e62f6c8b583f8be60c2c195f080ae8ca2990af2b7` |
| `sales_test_evaluation.csv` | `73773250dd7f7464f7a1bf3a54874dc7fc8cbb49885cd0bf1efe09bf48fd930d` |
| `data.csv` | `131c2ddf2361e085f30d96602cff375b2b9f9d22b4ae22d8bf8514edfabfc6e8` |
| `train.json` | `471d0eeeb1f24a65775469575750e345a9bf34fe594f0e695dd19bacd02cd26a` |
| `test.json` | `e982dff48f5ff54ad65be29d6b78958d55189355571dcb572445d7149d33196a` |

## Preregistered M5 comparison and run decision

Before any model execution, Table 2 of the official paper gives TweedieGP M5 scaled quantile losses `sQ0.5 = 1.75`, `sQ0.8 = 1.45`, `sQ0.9 = 1.26`, `sQ0.95 = 1.16`, and `sQ0.99 = 1.16`, scaled upper-half RPS `srps0.5+ = 1.47`, and RMSSE `0.93`.
The primary comparison metric is the mean `srps0.5+` over all M5 series and all 28 forecast days, using the paper's 11 quantiles from 0.5 to 0.99 and scaling each series by the training-set empirical-quantile score.
A future completed run will be considered numerically concordant only when every listed aggregate metric differs from its published two-decimal value by at most 0.02 absolute units.
This fixed operational tolerance allows 0.005 for publication rounding and modest Monte Carlo and software or hardware variation from 50,000 predictive samples; it is not a confidence interval.

The stock command is `python src/tweediegp/main.py -log --dataset_name M5 --likelihood tweedie --scaling median-demand`, run against a working directory containing `data/M5/data.csv`.
Its defaults include seed 42, 50,000 predictive samples, 100 maximum and 25 minimum training iterations, and up to 100 retry attempts.
No valid M5 forecast metric is claimed.
The paper reports a mean TweedieGP M5 runtime of 2.12 seconds per series on an Apple M3 CPU, implying about 17.95 hours for 30,490 series before host-specific differences.
The stock CLI writes final forecast arrays only after all series finish and has no resume mechanism, so a large background run cannot meet the requested restartability and precise progress/ETA conditions without changing upstream behavior.
The separate smoke runs below used the project-local `.venv-m5-311` with torch 2.2.0, gpytorch 1.11, linear_operator 0.6.1, and scipy 1.17.1.
The pinned `environment.yml` specifies torch 2.2.0 and gpytorch 1.11, leaves scipy unpinned, and does not list linear_operator directly.

The task log is `task_2026-12-13_quyen_m5_reproduction.log`.

## Fixed single-series smoke outcome

The first fixed series and a predeclared retry with original series index 2 were each run with the stock command and a 600-second timeout.
The second series was copied byte for byte with the original header into fresh scratch; its row SHA256 was `53eea0b23132112cbfe1dee5ccf39fd11256339a25bd7810f02175225195a767` at both locations.

| Measure | First fixed series | Original series index 2 |
| --- | ---: | ---: |
| UTC duration, seconds | 466.75 | 447.888 |
| Exit code / timed out | 0 / no | 0 / no |
| Retry attempts | 100 | 100 |
| Completed predictions | 0/1 | 0/1 |
| Checkpoint files / bytes | 0 / 0 | 0 / 0 |

Both author log tails report `NanError` at training iteration 3, and both runs exhausted 100 retry attempts.
For series index 2, free disk was 63,507,083,264 bytes before and 63,506,927,616 bytes after; free physical memory was 3,162,583,040 bytes before and 3,663,175,680 bytes after.
The second run wrote 13 forecast array files totaling 4,360 bytes, but the author log explicitly reports zero completed predictions; these arrays are not usable forecasts.
The pinned author training loop in `src/tweediegp/intermittent_gp.py` catches forward/loss exceptions and logs only their class.
A separate wrapper used the original series index 2 scratch row, author seed 42, default Tweedie GP, median-demand scaling, VariationalELBO loss, and Adam learning rate 0.1; only the optimizer loop was capped at three steps.
It did not edit the pinned source or change model hyperparameters.
The first nonfinite value was the negative VariationalELBO loss at step 2: positive infinity, 0/1 finite elements.
The first nonfinite gradient was `likelihood.raw_phi` at step 2: negative infinity, 0/1 finite elements.
After optimizer step 2, `likelihood.raw_phi` was NaN, 0/1 finite elements.
Before a third optimizer step, GPyTorch's variational strategy called `linear_operator.utils.cholesky.psd_safe_cholesky`; its `NanError` reported 3,767,481/3,767,481 NaN covariance elements in a 1,941 by 1,941 matrix.
The bounded diagnostic and traceback are recorded in ignored/untracked `.m5-reproduction/diagnostic_20261213.json`.
These observations establish the failure sequence, but do not conclusively identify a dependency incompatibility or the calculation that first overflowed; the root cause remains unresolved.
The full stock M5 run was not launched because both fixed series failed and no successful per-series runtime or checkpoint size was measured.
Its completion, numerical concordance, and disk requirement cannot be inferred reliably from the failed runs.
M5 dataset preparation succeeded, but stock M5 reproduction was not completed and no valid M5 metric was produced.

The exact second command, UTC timings, resource measurements, author log tail, and file counts are recorded in `.m5-reproduction/smoke_series2_status.json`.

## Pre-registered bounded dependency comparison

The comparison uses original M5 series index 2, seed 42, the same scratch data, model, Tweedie likelihood, Adam learning rate 0.1, median-demand scaling, and the unchanged `diagnostic_wrapper_20261213.py` capped at three optimizer steps.
The sole factor is the imported `linear_operator` package: installed 0.6.1 in the control versus a `PYTHONPATH` overlay of 0.5.1 in the variant.
The variant will be called a bounded compatibility improvement only if it completes all three steps with finite loss, gradients, and parameters where the control does not.
If both runs fail, the observed failure step and exception type will be reported without a causal claim.
The diagnostic JSON and command logs remain uncommitted.

The initial 0.5.1 overlay import raised `ModuleNotFoundError: No module named 'jaxtyping'` before any model execution.
That attempt was an incomplete environment, not a model outcome.
The installed `linear_operator` 0.5.1 metadata declares four mandatory requirements: `torch>=1.11`, `scipy`, `jaxtyping>=0.2.9`, and `typeguard~=2.13.3`.
Torch 2.2.0 and scipy 1.17.1 were already satisfied in `.venv-m5-311`.
The missing mandatory packages, `jaxtyping==0.2.9` and `typeguard==2.13.3`, were installed with `--no-deps --target .m5-reproduction/linear_operator_051` without changing the venv or upstream code.
The installed jaxtyping metadata additionally requires NumPy, typeguard, and typing-extensions; all three were satisfied by the active environment.
No optional packages were installed for this comparison.

The variant imported `linear_operator` 0.5.1, jaxtyping 0.2.9, and typeguard 2.13.3 from `.m5-reproduction/linear_operator_051`.
The same Python 3.11.5 executable imported torch 2.2.0, gpytorch 1.11, scipy 1.17.1, NumPy 1.26.4, and typing-extensions 4.16.0 from `.venv-m5-311`.
The control imported `linear_operator` 0.6.1 from `.venv-m5-311/Lib/site-packages/linear_operator/__init__.py`.
Exact loaded module paths, versions, satisfied package requirements, wrapper SHA256, and both diagnostic records are saved in ignored/untracked `.m5-reproduction/linear_operator_051_compare.json`.
The original baseline `.m5-reproduction/diagnostic_20261213.json` was restored byte for byte after the unchanged wrapper wrote the variant diagnostic.

| Diagnostic metric | Before: 0.6.1 | After: 0.5.1 overlay |
| --- | --- | --- |
| Import | Succeeded | Succeeded with mandatory dependencies |
| Step 1 loss | 2.37721586227417, finite | 2.37721586227417, finite |
| Step 1 gradients and parameters | All finite | All finite |
| First nonfinite loss | Step 2, positive infinity | Step 2, positive infinity |
| First nonfinite gradient | Step 2, `likelihood.raw_phi` negative infinity | Step 2, `likelihood.raw_phi` negative infinity |
| First nonfinite parameter after Adam | Step 2, `likelihood.raw_phi` NaN | Step 2, `likelihood.raw_phi` NaN |
| Exception before step 3 loss | `NanError`: 3,767,481/3,767,481 covariance elements NaN | `NanError`: 3,767,481/3,767,481 covariance elements NaN |
| Completed optimizer steps | 2 of 3 | 2 of 3 |

The one-factor comparison did not help: the first nonfinite values and exception were identical under both `linear_operator` versions.
Because the variant failed the preregistered three-step gate, no new stock CLI smoke, retry, tuning, or full M5 run was launched.
The earlier stock single-series smoke remains a separate failed observation with 0/1 completed predictions and no checkpoint.
M5 reproduction is not completed, and no valid M5 forecast, accuracy metric, or numerical concordance result exists.
The remaining blocker is the step-2 TweedieGP loss overflow and resulting NaN `likelihood.raw_phi`; this diagnostic does not establish the calculation that causes the overflow.

## Final bounded loss decomposition

The one-factor comparison above changed only `linear_operator` 0.6.1 to 0.5.1; both versions gave finite step-1 loss `2.37721586227417`, positive infinite step-2 loss, negative infinite step-2 `likelihood.raw_phi` gradient, and a NaN `likelihood.raw_phi` parameter after Adam step 2.
The final decomposition reused the verified 0.5.1 overlay with its mandatory imports, original series index 2, seed 42, the same model, likelihood, scaling, VariationalELBO, Adam learning rate 0.1, and author defaults; only the diagnostic loop cap was set to two optimizer updates.
An isolated copy of the wrapper recorded returned tensor summaries without changing formulas or the optimizer.

| Observed quantity | Step 1 | Step 2 |
| --- | ---: | ---: |
| `Tweedie.log_prob` | 38,820/38,820 finite; minimum -401.3893 | 37,607/38,820 finite; 1,213 negative infinity; finite minimum -1.71765e22 |
| `expected_log_prob` | 1,941/1,941 finite; mean -2.3772154 | 1,712/1,941 finite; 229 negative infinity |
| Raw KL divergence | 0.0009765625, finite | 7,249.1552734375, finite |
| Phi, rho before forward | 0.6931472, 1.5; finite | 0.7443967, 1.4750208; finite |
| Negative VariationalELBO | 2.37721586227417, finite | Positive infinity |
| First nonfinite gradient | None | `likelihood.raw_phi`: negative infinity |
| Phi, rho after Adam | 0.7443967, 1.4750208; finite | Both NaN |

The earliest nonfinite returned tensor observed in this pass was `Tweedie.log_prob` at step 2, before the negative infinite expected log probability and positive infinite total loss; the KL divergence remained finite.
The exact internal arithmetic producing those negative infinities was not isolated, so the root cause remains unresolved.
The bounded status is saved in `.m5-reproduction/loss_decomposition_20261213.json`.
M5 reproduction remains incomplete, with no valid forecast or M5 accuracy metric.
