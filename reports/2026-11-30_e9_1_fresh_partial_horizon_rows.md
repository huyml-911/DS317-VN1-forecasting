# E9.1 Fresh Partial-Horizon Training Rows (2026-11-30)

Status: pre-registered before the Kaggle kernel was pushed; results are appended in a later commit.
Plan: `todos/2026-11-30_final_research_plan.md` (E9.1).
Diagnostic input: `reports/2026-11-30_e9_0_horizon_zero_diagnostic.md` (section 6.3).

## 1. Hypothesis and single changed factor

- Hypothesis: the out-of-sample bias is drift that appears after the latest training origin; the control never trains on examples newer than 13 weeks before the origin, so even h1 is learned from features at least 13 weeks old.
  Adding training examples whose targets are already observed at the origin gives short and middle horizons fresher examples and moves their bias toward zero.
- Single changed factor: training-row eligibility.
  Control: training origins t on the 3-week grid (30, 33, ...) with t at most o - 13, all 13 horizons.
  Treated: the same grid extended to t at most o - 1; for t above o - 13 only the rows with h at most o - t are kept (target week t + h - 1 at most o - 1, so every label is observed before the origin).
- Everything else is identical: features, 54 columns, target, Poisson loss, 250 iterations, learning rate 0.07, 63 leaves, 100 samples per leaf, L2 1, sample weight s to the power 0.5, seed 0, the 1.2 million row cap with the per-origin sampling seed rule (`default_rng(seed + o)`, one uniform draw per row of each training origin in increasing order, keep when below min(1, cap / eligible rows)), Chronos-2, naive, TSB and the blend weights.
  The cap fraction is computed on the eligible rows of each variant, so it is slightly lower for the treated run at origins where the cap binds (from origin 85 onward); this is part of the stated rule.

## 2. Control, data and protocol

- Synchronized demo package code and data bounded to week 130 (the E7.1 bundle plus this script), scikit-learn 1.8.0, seed 0.
- Control recomputed in the same kernel from the same arrays; the kernel stops unless it reproduces full VN1 58.12 (old validation) and 64.05 (selection) within 0.006.
- Splits scored: old validation (79, 92, 105, 118) and selection (29 origins, 66 to 118); target weeks at most 130.
- Only weeks at most 130 are uploaded; confirmation (22 origins) and old-test (2023) labels, forecasts and errors are not loaded and are not scored here.
  Under AGENTS.md the experiment is not called complete until the holdout is scored once at stage F of the plan, and only if this pair passes its train-side gate.
- Leakage unit test (run in the kernel before any fit, results saved): at origins 66, 100 and 118, the treated training matrix (features, labels, scale and row index of every eligible row) is unchanged when every revenue, sales and price value at weeks at or after the origin is replaced by random values; the test also asserts that the replacement does change the labels of the excluded rows, so it is sensitive.

## 3. Scopes and reporting

- Scopes: full VN1 (includes Client 0, so that the control reproduces), Client 0 (labels not trusted at these origins, shown, never gated), other 45 clients, top 10 clients pooled and individually, Client 18, Client 22, Client 30, Client 14.
- Metrics per scope and split: VN1, MAE and signed bias (percent), per origin then averaged.
- Horizon buckets h1-3, h4-6, h7-9, h10-13 (bias must move toward zero at h1-3 and h4-6).
- Quarterly table by target calendar quarter (weekly errors aggregated within origin and quarter with actual-revenue weights, VN1 = MAE + |bias|, averaged over origins) with origin counts, a flag below 3 origins and partial-horizon counts.
- Origin-level paired counts (origins improved, mean delta) for the full scope.

## 4. Pre-registered gate (fixed now)

- G1: full VN1 improves by at least 0.10 pp on selection and on old validation (After minus Before at most -0.10 on both).
- G2: full VN1 on selection does not worsen (After minus Before at most +0.005).
- G3: other 45 clients not worse by more than 0.10 pp on either split.
- G4: leave-one-year-of-origins on selection: improvement of at least 0.10 pp both without the 2021 origins (66 to 76) and without the 2022 origins (78 to 118), computed from the saved per-origin forecasts.
- G5: not applicable (training-row eligibility is not a calendar or seasonal factor).
- Mechanism check (not gated): the absolute pooled bias of the full blend on selection falls at h1-3 and at h4-6, and the pooled h1-6 bias moves toward zero.
- Kill criteria: gate failure, or mechanism check failure (then E9.4 is downgraded to P3).
- Any failure gives "did not help"; no threshold changes after seeing results.
- Expected gain: 0 to 1 pp on full VN1; E9.0 shows h1-6 bias of -6.19 pp (-3.19 pp from origin 78 on) so the mechanism has room, but its 2021 part comes from small early training sets, so G4 matters.

## 5. Execution

- Kernel `quyenuit24/vn1-e9-1-fresh-rows-cpu` (Kaggle CPU, private), dataset `quyenuit24/vn1-e9-1-source-20261130` (bounded long table, Chronos-2 arrays of the 29 selection origins, code of the demo package, `scripts/e9_1_fresh_rows.py`).
- Script: `scripts/e9_1_fresh_rows.py` (train mode on Kaggle, report mode local and light).
- Results are not pulled or scored before the kernel is COMPLETE.
EOF
cd /d/DS317-VN1-forecasting && git add reports/2026-11-30_e9_1_fresh_partial_horizon_rows.md && git commit -q -m "Pre-register E9.1 fresh partial-horizon training rows" && git log --oneline | head -1