"""Validate the completed Kaggle output and rebuild the dated task report."""
from __future__ import annotations

import json
import csv
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "kaggle_top_client_followup/pulled-final/top_client_followup/results.json"
QUARTERS = ROOT / "kaggle_top_client_followup/pulled-final/top_client_followup/quarter_metrics.csv"
REPORT = ROOT / "reports/report_2026-11-29_top_client_followup_experiments.md"
data = json.loads(RESULTS.read_text(encoding="utf-8"))
assert data["status"] == "complete"
assert data["baseline_reproduction"]["verified_origins"] == 57
assert data["seed"] == 0 and data["sklearn"] == "1.8.0"
expected = {"old_validation_2022": 4, "old_test_2023": 4, "new_selection": 29, "new_confirmation": 22}
assert {key: len(value) for key, value in data["origins"].items()} == expected
assert len(data["arms"]) == 10
assert all(set(arm["evaluations"]) == set(expected) for arm in data["arms"].values())
assert all(arm["evaluations"]["old_validation_2022"]["before"]["client0"] is None for arm in data["arms"].values())
assert all(arm["evaluations"]["new_selection"]["before"]["client0"] is None for arm in data["arms"].values())
assert all(arm["evaluations"]["old_test_2023"]["before"]["client0"]["origins"] == 3 for arm in data["arms"].values())
assert all(arm["evaluations"]["new_confirmation"]["before"]["client0"]["origins"] == 18 for arm in data["arms"].values())
with QUARTERS.open(encoding="utf-8-sig", newline="") as handle:
    quarter_rows = list(csv.DictReader(handle))
assert quarter_rows and {"experiment", "split", "quarter", "group", "arm", "mae", "vn1", "origins", "fewer_than_3_origins", "partial_horizon_origins"} <= set(quarter_rows[0])
assert all(row["group"] in {"full", "target_client", "treatment_scope", "client0", "other_45"} for row in quarter_rows)
assert all(row["arm"] in {"before", "after"} for row in quarter_rows)
control = [arm for name, arm in data["arms"].items() if "client5_baseline_negative_control" in name]
for arm in control:
    for evaluation in arm["evaluations"].values():
        assert evaluation["before"] == evaluation["after"]

def fmt(value):
    return "N/A" if value is None else f"{value:.2f}%"

def field(row, group, metric):
    value = row[group]
    return None if value is None else value[metric]

lines = [
    "# Top-Client Independent Follow-Up Experiments (2026-11-29)",
    "",
    "## Execution status",
    "",
    "The requested runnable experiment and Kaggle submission are complete.",
    "Kernel `quyenuit24/vn1-top-client-independent-follow-up-20261129` completed successfully on version 6.",
    "The output is stored in `kaggle_top_client_followup/pulled-final/top_client_followup/`.",
    f"The result records {data['baseline_reproduction']['verified_origins']} verified origins and {len(data['arms'])} independent protocol-arm runs.",
    "The detailed target-quarter table is `kaggle_top_client_followup/pulled-final/top_client_followup/quarter_metrics.csv`.",
    "The machine-readable full score output is `kaggle_top_client_followup/pulled-final/top_client_followup/results.json`.",
    "",
    "## Data and baseline protocol",
    "",
    "The job used the synchronized `results/goi_demo_VN1.zip` package through the Kaggle baseline-source dataset and the completed final-group baseline kernel.",
    "The comparison uses seed 0, scikit-learn 1.8.0 baseline metadata, and the per-origin GBM protocol in `reports/baseline_tron_nhom_hai_cach_chia.md`.",
    "Both Before and After were recomputed from the same frozen GBM, Chronos-2, Naive, and TSB forecast arrays, actuals, valid masks, origins, and scorer.",
    f"The control reproduced {data['baseline_reproduction']['old_test_vn1']:.4f}% old-test VN1 and {data['baseline_reproduction']['new_confirmation_vn1']:.4f}% new-confirmation VN1.",
    "The 52.14% reference was used only as a reproduction check.",
    "The old protocol has 4 validation origins from 2022 and 4 test origins from 2023.",
    "The new protocol has 29 selection origins and 22 confirmation origins.",
    "Old-protocol treatment parameters were fitted on old validation origins, and new-protocol parameters were fitted on new selection origins.",
    "Each fitted treatment is also scored on the other named partitions as a retrospective cross-protocol diagnostic.",
    "Old test and new confirmation contain the same four old-test origins and are not independent future holdouts.",
    "Client 0 is reported only on trusted labels: 3 old-test origins and 18 new-confirmation origins.",
    "Client 0 is unavailable on old validation and new selection because those origins precede trusted labels.",
    "",
    "## Executable treatment specifications",
    "",
    "Client 18 is calibrated only in warehouse 177 using independent H1-H4, H5-H9, and H10-H13 scales selected by mean per-origin warehouse-scope VN1.",
    "The scale grid is 0.00 through 3.00 in 0.01 steps, with ties resolved toward 1.00; dormant-series handling is unchanged.",
    "Client 14 Pair 1 changes occurrence decisions only by zeroing forecasts below a fitted threshold chosen from zero and the union of 101 empirical positive-forecast quantiles per fit origin.",
    "Among equal objective values, the threshold closest to zero is selected.",
    "Retained positive forecast magnitudes remain unchanged in Pair 1.",
    "Client 14 Pair 2 freezes Pair 1 occurrence decisions and fits a positive-cell scale over 0.00 through 3.00 in 0.01 steps by mean per-origin Client 14 VN1.",
    "Client 21 is calibrated only in warehouse 136 using a scalar fit by mean per-origin warehouse-scope VN1; no age routing is used.",
    "Client 5 is an identity baseline-to-baseline negative control.",
    "The occurrence stage is an explicit threshold rule on the available point forecasts and does not claim a separate occurrence probability model.",
    "",
    "## Paired results",
    "",
    "Each table has one independent arm and reports every required partition.",
    "Client-level rows score the entire target client; warehouse-limited arms additionally report their narrower treatment scope.",
    "Fit partitions are in-sample; old test and new confirmation are the corresponding protocol holdouts.",
]

split_labels = {
    "old_validation_2022": "Old validation 2022",
    "old_test_2023": "Old test 2023",
    "new_selection": "New selection",
    "new_confirmation": "New confirmation",
}
metrics = [
    ("Full VN1", "all", "vn1"),
    ("Full MAE", "all", "mae"),
    ("Full signed bias", "all", "bias"),
    ("Target-client VN1", "target_client", "vn1"),
    ("Target-client MAE", "target_client", "mae"),
    ("Treatment-scope VN1", "treatment_scope", "vn1"),
    ("Client 0 VN1", "client0", "vn1"),
    ("Other 45 clients VN1", "45_clients", "vn1"),
]

for name, arm in data["arms"].items():
    details = arm["treatment"]
    lines += ["", f"### `{name}`", "", f"Treatment selection details: `{json.dumps(details, sort_keys=True)}`.", "",
              "| Metric | Before | After |", "|---|---:|---:|"]
    for split, label in split_labels.items():
        evaluation = arm["evaluations"][split]
        before, after = evaluation["before"], evaluation["after"]
        for metric_name, group, key in metrics:
            b, a = field(before, group, key), field(after, group, key)
            lines.append(f"| {label} - {metric_name} | {fmt(b)} | {fmt(a)} |")
    protocol = "old" if name.startswith("old_") else "new"
    relevant_split = "old_test_2023" if protocol == "old" else "new_confirmation"
    evaluation = arm["evaluations"][relevant_split]
    b, a = evaluation["before"], evaluation["after"]
    full_delta = a["all"]["vn1"] - b["all"]["vn1"]
    target_delta = a["target_client"]["vn1"] - b["target_client"]["vn1"]
    scope_delta = a["treatment_scope"]["vn1"] - b["treatment_scope"]["vn1"]
    if full_delta < 0 and target_delta < 0:
        verdict = "Helped on this retrospective holdout: both full VN1 and target-client VN1 fell."
    elif full_delta > 0 or target_delta > 0:
        verdict = "Did not help overall on this retrospective holdout: at least one of full VN1 or target-client VN1 rose."
    else:
        verdict = "No change on this retrospective holdout."
    lines += [f"Conclusion: {verdict} Full delta {full_delta:+.2f} pp, target-client delta {target_delta:+.2f} pp, and treatment-scope delta {scope_delta:+.2f} pp.",
              "Cross-protocol partition rows are descriptive and do not replace the protocol-matched holdout conclusion."]

lines += [
    "",
    "## Target-calendar-quarter metrics",
    "",
    "The quarter CSV reports Before and After MAE/VN1 for full VN1, target client, treatment scope, Client 0 where trusted, and the other 45 clients.",
    "Each weekly forecast is assigned by target-week calendar quarter, and errors within an origin-quarter are aggregated using actual-revenue weights.",
    "Quarter VN1 is the mean of origin-level quarterly MAE plus absolute signed bias.",
    "Each CSV row includes split, quarter, group, contributing-origin count, a fewer-than-three flag, and the number of contributing origins with partial horizons crossing the quarter boundary.",
    f"The CSV contains {len(quarter_rows)} rows, including {sum(row['fewer_than_3_origins'] == 'True' for row in quarter_rows)} rows flagged below three origins.",
    "",
    "## Verification and interpretation",
    "",
    "The completed output passed origin-count, baseline reproduction, trusted Client 0, all-arm partition, and identity-control checks.",
    "Both warehouse-limited interventions report the full target-client score separately from the treated warehouse scope.",
    "All evaluations are retrospective because old test overlaps new confirmation and the source period has already been analyzed.",
    "",
]
REPORT.write_text("\n".join(lines), encoding="utf-8")
print(f"Đã ghi {REPORT.relative_to(ROOT)} với {len(data['arms'])} bảng kết quả.")
