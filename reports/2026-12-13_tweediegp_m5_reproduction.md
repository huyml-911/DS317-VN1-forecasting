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

The stock command would be `python src/tweediegp/main.py -log --dataset_name M5 --likelihood tweedie --scaling median-demand` from the upstream repository root.
Its defaults include seed 42, 50,000 predictive samples, 100 maximum and 25 minimum training iterations, and up to 100 retry attempts.
No model run was started and no M5 forecast metric is claimed.
The paper reports a mean TweedieGP M5 runtime of 2.12 seconds per series on an Apple M3 CPU, implying about 17.95 hours for 30,490 series before host-specific differences.
The stock CLI writes final forecast arrays only after all series finish and has no resume mechanism, so a large background run cannot meet the requested restartability and precise progress/ETA conditions without changing upstream behavior.
Model dependencies beyond those needed for the data protocol were therefore not installed.

The task log is `task_2026-12-13_quyen_m5_reproduction.log`.
