# E9.8-POP Kaggle status

Dataset: `quyenuit24/vn1-e9-8-source-20261130` (private, status ready, 18 MB, target weeks at most 130).
Kernel: `quyenuit24/vn1-e9-8-client18-pop-cpu` (private CPU script, version 1).
Status returned by Kaggle after the push: `KernelWorkerStatus.RUNNING` (2026-11-30).
Not pulled and not scored yet.
Next step after COMPLETE: pull the output to `kaggle_e9_8/pulled/` and run `.venv/Scripts/python.exe -I scripts/e9_8_client18_branch.py report --pulled kaggle_e9_8/pulled/e9_8 --tables-out kaggle_e9_8/e9_8_tables.md --json-out kaggle_e9_8/e9_8_results.json`.

Update 2026-11-30: kernel COMPLETE, output pulled, report run. Verdict: did not help, rejected at the train-side gate (Client 18 VN1 +4.70 selection, +4.55 old validation). Holdout not scored. See `reports/2026-11-30_e9_8_client18_pop_results.md`.
