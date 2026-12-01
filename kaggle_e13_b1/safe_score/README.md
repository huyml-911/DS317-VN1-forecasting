# E13 B1 Safe Scoring

`score_e13_b1_safe.py` scores the paired `before` and `R` forecasts from an E13 B1 output folder.

The reader allowlist is origins 66 through 117, seeds 0 through 2, and 13-week target windows ending no later than 2022-12-26.

It constructs exact paths for allowed origins instead of recursively discovering forecast files.

It derives each target week from the fixed cutoff anchor before opening any per-origin NPZ file.

It reads only the `client` key from `meta.npz` and never loads its date array.

Origin 118 and later, 2023 targets, confirmation origins, and holdout artifacts are outside the job.

Run the scorer only after the E13 B1 output folder is available:

```powershell
python kaggle_e13_b1/safe_score/score_e13_b1_safe.py `
  --input-root <exact-e13-b1-output-folder> `
  --report-md kaggle_e13_b1/safe_score/report.md `
  --report-json kaggle_e13_b1/safe_score/report.json
```

The expected selection coverage is 28 of 29 origins after excluding origin 118.

The expected old-validation coverage is 3 of 4 origins after excluding origin 118.

The scorer writes per-seed coverage, common paired coverage, full and other-client paired metrics, and quarterly metrics.

Client 0 is omitted because its labels are not trusted.

Missing files produce an explicit incomplete coverage report and a nonzero exit status.

Malformed inputs, invalid forecasts, invalid shapes, and target dates outside the allowlist are refused.

Static verification for this change must not run the scorer or inspect saved forecast or label artifacts.
