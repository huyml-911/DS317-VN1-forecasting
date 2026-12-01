"""Render an English report from the safe-only E9.11 aggregate JSON."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def fmt(value):
    return "n/a" if value is None else f"{value:.2f}%"


def main(source: Path, destination: Path) -> None:
    result = json.loads(source.read_text(encoding="utf-8"))
    assert result["cutoff"] == "2022-12-26"
    assert result["selection_coverage"] == "28/29; origin 118 excluded by cutoff"
    assert result["old_validation_coverage"] == "3/4; origin 118 excluded by cutoff"
    before, after = "e9_1_before", "e9_11_after"
    lines = [
        "# E9.11 Safe 2022 Rerun (2026-11-30)",
        "",
        f"Status: completed on Kaggle CPU; cutoff {result['cutoff']} inclusive.",
        "",
        "Before is the E9.1-on control. After adds only off-grid recent training origins.",
        f"Selection coverage: {result['selection_coverage']}.",
        f"Old-validation coverage: {result['old_validation_coverage']}.",
        "Only the `Other 45 clients` scope is reported because it excludes untrusted Client 0 labels.",
        "The run's `Full` aggregate includes Client 0 and is withheld.",
        "The registered full-coverage gate is not assessed or passed because origin 118 is excluded.",
        "",
        f"Environment: seed {result['seed']}, scikit-learn {result['sklearn']}, GBM {result['gbm']}.",
        "",
        "## Paired Results",
        "",
    ]
    for cohort in ("selection_28", "old_validation_3_of_4"):
        lines += [f"### {cohort.replace('_', ' ').title()}", "", "| Metric | Before | After | After minus Before |", "| --- | ---: | ---: | ---: |"]
        for scope in ("Other 45 clients",):
            b = result["metrics"][before][cohort][scope]
            a = result["metrics"][after][cohort][scope]
            delta = result["paired_delta_after_minus_before"][cohort][scope]
            for metric in ("VN1", "MAE", "Bias"):
                key = metric.lower()
                lines.append(f"| {scope} {metric} | {fmt(b[key])} | {fmt(a[key])} | {fmt(delta[key])} |")
        lines += ["", f"Contributing origins: {result['metrics'][before][cohort]['Other 45 clients']['n_origins']}.", ""]
    lines += [
        "## Quarterly Results",
        "",
        "Quarter scores average per-origin MAE, signed bias, and VN1 for target weeks in that quarter.",
        "Partial-horizon origins are reported separately.",
        "",
    ]
    for cohort in ("selection_28", "old_validation_3_of_4"):
        lines += [f"### {cohort.replace('_', ' ').title()}", "", "| Quarter | Scope | Origins | Partial horizons | Before MAE | After MAE | Before VN1 | After VN1 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        before_q = result["quarterly"][before][cohort]
        after_q = result["quarterly"][after][cohort]
        for key in sorted(set(before_q) | set(after_q)):
            quarter, scope = key.split("|", 1)
            if scope != "Other 45 clients":
                continue
            b, a = before_q.get(key), after_q.get(key)
            if b is None or a is None:
                continue
            n = min(b["n_origins"], a["n_origins"])
            flag = " (<3 origins)" if n < 3 else ""
            lines.append(f"| {quarter}{flag} | {scope} | {n} | {max(b['n_partial_horizon_origins'], a['n_partial_horizon_origins'])} | {fmt(b['mae'])} | {fmt(a['mae'])} | {fmt(b['vn1'])} | {fmt(a['vn1'])} |")
        lines.append("")
    lines += [
        "## Decision",
        "",
        "This is a descriptive paired comparison on the safe pre-2023 subset.",
        "The result does not satisfy full registered protocol coverage, so it cannot pass the pre-registered gate.",
        "",
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote report: {destination}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: report_e9_11_safe_2022.py <safe-results.json> <report.md>")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
