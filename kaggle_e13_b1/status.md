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
