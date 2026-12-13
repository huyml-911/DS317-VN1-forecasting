# Quyền remote source audit, 2026-12-13

The new `origin/Huy` commit is `a4e8083`, while `origin/main` remains at `8752062`.
The local branch and `origin/Huy` diverge, and the worktree contains unrelated changes, so no pull or merge was performed.
An initial broad workbook listing exposed other owners' holdout score notes.
That output was marked contaminated and excluded from this audit and plan.
The corrected read-only listing prints only columns A-G for Quyền's rows.
No forecasting experiment was run.

## E1: Official M5 reproduction

- Hypothesis and one-factor comparison: Match the pinned author's M5 run against its published reference, without VN1 changes.
- Protocol coverage: M5 daily, terminal 28-day horizon; VN1 splits are not applicable.
- Conclusion/status: Not run because the official M5 `data.csv` is absent.

## E2: VN1 single-step adaptations

- Hypothesis and one-factor comparison: Test L1, Z1, P1, T2, and N1 one at a time against V2, then label S3 as a composite.
- Protocol coverage: Old 4+4 origins and new 29+22 origins; no holdout access before the locked final comparison.
- Conclusion/status: Not run; Huy's `tap_con()` uses V2 group labels, which add age, dormancy, price, and a non-strict ADI boundary, whereas the author ADI excludes trailing zero weeks.

## E3: Fixed-S3 model comparison

- Hypothesis and one-factor comparison: Compare model outputs on identical S3 data, origin masks, seeds, and scorer.
- Protocol coverage: Both VN1 splits and the required full, subset, and client slices.
- Conclusion/status: Not run; Huy's new code is a GBM pipeline rather than TweedieGP.
  Its IDs, row configuration, raw weekly arrays, and CSV contract are reusable after independent validation.
  Its `chay_gbm.py` scores test origins during the run, which conflicts with the current holdout rule.

## E4: Price-only reuse rows

- Hypothesis and one-factor comparison: Keep V2 unit predictions fixed and vary only one Z1 or P1-P5 price rule.
- Protocol coverage: Both VN1 splits, with pre-origin price availability enforced.
- Conclusion/status: Not run; the source's global backward fill can use a future price for an early origin.

## Assignment and implementation gap

The assignment workbook gives Quyền 21 TweedieGP cells, all currently marked not run and all requiring three seeds.
Fifteen cells require fitting; Z1 and P1-P5 reuse V2 units and change the price multiplication.
The project brief also requires M5 S3 verification, one pre-origin subset manifest for the group and Huy's T2 row, and V2 rescoring on that subset.
The existing local adapter calls pinned author GP code and protects the origin boundary, but it returns missing forecasts for excluded T2 series, missing pre-origin prices, and fit failures.
It is therefore a subset-only prototype, not a complete VN1 or full-S3 run.
Its one-sample setting also differs from the author's 50,000-sample probabilistic run, so paper reproduction must use the author settings.

The immediate blocking decisions are the common full-coverage fallback for excluded or failed series, the zero-history-price revenue rule, and the authoritative old/new origin and scoring manifests.
