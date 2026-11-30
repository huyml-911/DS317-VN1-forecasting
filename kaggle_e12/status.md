# E12-TL Kaggle status

Dataset: `quyenuit24/vn1-e12-source-20261130` (private, status ready, 18 MB, target weeks at most 130).
Kernel: `quyenuit24/vn1-e12-client0-tl-cpu` (private CPU script, version 1).
Status returned by Kaggle after the push: `KernelWorkerStatus.RUNNING` (2026-11-30).
Not pulled and not scored yet.
Next step after COMPLETE: pull the output to `kaggle_e12/pulled/e12/` and run `.venv/Scripts/python.exe -I scripts/e12_client0_trusted_label.py report --pulled kaggle_e12/pulled/e12 --tables-out kaggle_e12/e12_tables.md --json-out kaggle_e12/e12_results.json`.
Holdout (confirmation and old test) is not scored by this kernel or report.
Update 2026-12-01: kernel COMPLETE, output pulled to `kaggle_e12/pulled/e12/e12/` (caches not pulled) and scored on selection and old validation only.
Results: `reports/2026-11-30_e12_client0_tl_results.md`, `kaggle_e12/e12_tables.md`, `kaggle_e12/e12_results.json`.
All label-free stop criteria passed; E12-TL goes to stage F as an exploratory comparison.
