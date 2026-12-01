# E13 pair B1 stage 1 status (2026-12-01)

Pre-registration execution notes: commit 42081d6 (made before any upload).
Dataset: quyenuit24/vn1-e13-b1-source-20261201 (private, ready before the kernels were pushed; weeks at most 2023-01-02, 29 selection Chronos-2 files).

| Kernel | Version | Status returned by Kaggle (first check after push) |
| --- | ---: | --- |
| quyenuit24/vn1-e13-b1-tune-f-gpu (fold F) | 1 | KernelWorkerStatus.RUNNING |
| quyenuit24/vn1-e13-b1-tune-r-gpu (fold R) | 1 | KernelWorkerStatus.RUNNING |

Both kernels were accepted concurrently.
Expected duration: about 3.5 to 3.8 GPU hours per fold, time guard 8 hours with journal resume.
Nothing pulled or interpreted.

## Update after the fold F kill (2026-12-01)

- Fold F version 1 ended ERROR (`Killed` after trial 8, no traceback); diagnosis and fix are in `reports/2026-12-01_e13_pair_b1.md` section 12, commit c695368.
- Fold R version 1 also ended ERROR with a bare `Killed` at 6805 s, after 15 counted trials (0 to 14, objective 59.993 to 62.922); its journal and resume log were pulled for inspection only (not in the repo).
  Nothing was pushed or changed for fold R.
- Datasets: source dataset `quyenuit24/vn1-e13-b1-source-20261201` updated to the fixed script (status ready); new state dataset `quyenuit24/vn1-e13-b1-state-20261201` holds the fold F journal and resume log (status ready).
- Fold F relaunched as kernel version 2 with both datasets (resume from the journal).
  Status returned by Kaggle on the first check after push: KernelWorkerStatus.QUEUED.

## Update after the fold R kill (2026-12-01)

- Fold R version 1 ended ERROR (`Killed`, 15 counted trials); the pulled journal holds trials 0 to 14 COMPLETE and trial 15 RUNNING (see `reports/2026-12-01_e13_pair_b1.md` section 13, commit 934a84a).
- New state dataset `quyenuit24/vn1-e13-b1-state-r-20261201` (fold R journal and resume log only; status ready).
  The fold F state dataset and the fold F kernel were not touched.
- Fold R pushed as kernel version 2 with datasets source and state-r (resume).
  Status returned by Kaggle after the push: KernelWorkerStatus.QUEUED (two checks about one minute apart, both QUEUED).
- Nothing pulled or interpreted.

## Update after both tuning folds COMPLETE (2026-12-01)

- Fold F and fold R tuning kernels (latest runs) ended COMPLETE with 30 counted trials each; details and best parameters are in `reports/2026-12-01_e13_pair_b1.md` section 14 (commit 0ef8199).
- Evaluation state dataset `quyenuit24/vn1-e13-b1-eval-state-20261201` created (status ready).
- Evaluation kernel `quyenuit24/vn1-e13-b1-eval-gpu` pushed as version 1 (GPU, weeks at most 2023-01-02).
  Status returned by Kaggle: KernelWorkerStatus.RUNNING (checked right after the push and about one minute later).
- Nothing was scored or interpreted.
