# Project Working Rules

- For every task that requires work, delegate the work to exactly one agent.
  If the user specifies an agent/model and reasoning level, use that choice.
  Otherwise use `gpt-6-luna` with `high` reasoning effort.
  For research, the agent independently reviews the question and must not run experiments or modify data unless requested.
- The delegated agent must run its assigned work through `codex exec` and redirect the complete process output to a task-specific `.log` file (for example, `codex exec "<task>" > <task>.log 2>&1`).
  Keep the log as an execution artifact and report only the verified final result to the user, without forwarding agent progress or intermediate messages.
  The coordinating agent may inspect the log when needed to verify completion, errors, and final artifacts.
- When the user asks to inspect or explain data, create a read-only script and present its results directly in the terminal.
- Every experiment must be fair and evaluated on both dataset splits.
- Run data-inspection scripts from the project root using Git Bash.
- State the unit represented by one row in the source file and in the long-form table, including column names, data types, meanings, and one real record.
- Scripts that print data explanations to the terminal must use Vietnamese with proper diacritics.
- Experiment reports and project documents must be written in English.
- Code comments, hints, and user-facing messages inside code must be written in English.
- Direct replies to the user and summary tables or commentary printed in the terminal must be written in Vietnamese.
- Keep replies concise, polished, and data-driven; acknowledge receipt of a task with “Ok đội trưởng”.
- Conserve tokens: prefer concise tables and direct conclusions, adding only details needed to reproduce or understand results.
- Always report experiment results as before versus after, with evaluation metrics.
  Every VN1 forecasting experiment must score both split protocols: the old split with four 2022 validation origins and four 2023 test origins; and the new split with 29 selection origins and 22 confirmation origins.
  For each split, report full VN1, Client 0 when its labels are trusted, and the other 45 clients.
  If forecasts or labels are missing for either split, state why and do not call the experiment complete.
  Comparisons must use the same data and evaluation origins, scoring method, environment, seed, and all hyperparameters outside the stated hypothesis.
  Each paired comparison may change only one factor, stated before the run.
  If multiple factors must change, separate them into sequential paired comparisons and report each pair.
- For comparisons against the final group blend, use the synchronized data and code from `results/goi_demo_VN1.zip`, seed 0, scikit-learn 1.8.0, and the per-origin GBM training protocol in `reports/baseline_tron_nhom_hai_cach_chia.md`.
  The published 52.14% score is only a reproduction check; every variant's control score must be recalculated from the same forecasts, data, and origins as that variant.
  Use one table per experiment, with metrics as rows and `Before` and `After` as columns.
  `Before` must be a baseline run with the same environment and seed as `After`.
  Example:

  | Metric | Before | After |
  | --- | ---: | ---: |
  | Full VN1 score (validation) | 64.27% | 64.27% |
  | Client 0 VN1 score (validation) | 132.37% | 132.37% |

  After the table, state whether the experiment helped, did not help, or was excluded before measurement, and explain why.
- For every forecasting training or experiment report, also report MAE and VN1 by target calendar quarter whenever weekly predictions can be mapped to dates.
  Assign each forecasted week to its calendar quarter, aggregate the weekly errors within each origin and quarter using actual-revenue weights, calculate VN1 as quarterly MAE plus the absolute quarterly signed bias, then average origin-level quarterly scores.
  Show the number of contributing origins; flag quarters with fewer than three origins and distinguish partial horizons that cross a quarter boundary.
- Commit the files for each completed experiment or other substantial task after verification.
  Stage only the files belonging to that task, and never include unrelated workspace changes in its commit.

- For tasks that prepare multiple experiments, create one dedicated dated TODO file in `todos/` and a separate dated report file in `reports/`; document each experiment independently in both files, including its hypothesis, one-factor comparison, protocol coverage, and conclusion or execution status.

- No data leakage, including leakage through experiment selection.
  Error EDA, signal searches, gate decisions, hyperparameter or blend-weight choices, and hypothesis selection may use only training and selection data (the 29 selection origins in the new split, the four 2022 validation origins in the old split).
  Never load, print, or inspect holdout results (the 22 confirmation origins or the four 2023 test origins) before a paired Before/After experiment is final.
  Pre-register tests and gate thresholds before looking at results, and do not switch tests after seeing them.
  Holdout is scored once, at the end of each paired comparison, and must not feed back into the next experiment's design.
  Mark any analysis that has already seen holdout as contaminated and do not use it as evidence.
  Exception approved by the project owner on 2026-11-29: confirmation findings may be used to upgrade the project, under anti-overfitting limits.
  Tune all parameters on selection first, pre-register a small variant set (at most three variants per experiment), allow at most one design revision after seeing confirmation, log every confirmation look, prefer the simplest variant within 0.5 pp, and label such results as confirmation-informed.
