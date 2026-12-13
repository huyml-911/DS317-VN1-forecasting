# Quyền TweedieGP execution plan, 2026-12-13

An initial broad workbook listing exposed other owners' holdout score notes.
That output is contaminated and was excluded from every decision below.
The corrected assignment inspection prints only columns A-G for Quyền's rows.

## E1: Official M5 reproduction

- Hypothesis: The pinned author commit and compatible environment reproduce the published M5 reference within a declared tolerance.
- One-factor comparison: Run the author's unmodified M5 protocol against the published reference; do not combine this with VN1 adaptations.
- Protocol coverage: Author M5 daily demand and terminal 28-day horizon; VN1 old and new splits are outside this reproduction.
- Status: Not run; `third_party/TweedieGP/data/M5/data.csv` is absent.

## E2: VN1 single-step adaptations

- Hypothesis: Each of L1, Z1, P1, T2, and N1 changes VN1 selection performance under an otherwise fixed TweedieGP pipeline.
- One-factor comparison: Compare V2 against each step independently, then build S3 as a separately labeled composite benchmark.
- Protocol coverage: Four 2022 validation plus four 2023 test origins, and 29 selection plus 22 confirmation origins; holdouts are scored only after each pair is locked.
- Status: Not run; full forecast coverage, price handling, and a common subset manifest require agreement.

## E3: Model comparison on the fixed S3 pipeline

- Hypothesis: TweedieGP differs from the matched V2 model on the same origin-specific intermittent subset.
- One-factor comparison: Change only the model; keep series, preprocessing, scoring, origin, seed policy, and target fixed.
- Protocol coverage: Both VN1 split protocols, with full VN1, eligible subset, Client 0 when trusted, and other clients reported separately.
- Status: Not run; matched control forecasts and the new split's authoritative origin manifest must be verified.

## E4: Price-only reuse rows

- Hypothesis: Each Z1 or P1-P5 price rule changes revenue scores when V2 unit forecasts stay fixed.
- One-factor comparison: Reuse the same V2 unit forecasts and alter only one price rule per paired comparison.
- Protocol coverage: Both VN1 split protocols; each origin uses only prices available before it.
- Status: Not run; all six rows await complete V2 unit forecasts.

## Execution gates

1. Pin author code, Python 3.11 environment, exact seeds, and a shared scorer.
2. Build the origin-specific ADI > 1.32 manifest using the author's ADI formula, and distribute one version to the group.
3. Repair the local adapter's missing full-coverage and failure policies before running the 15 fitted rows.
4. Rescore all V2 model columns on the same subset without using holdout outcomes for design.
5. Run S3, V2, S1, S2, and the remaining assigned rows; reserve C until Đăng locks its configuration.
