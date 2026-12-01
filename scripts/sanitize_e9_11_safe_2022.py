"""Keep only trusted non-Client-0 aggregates from the safe E9.11 result."""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXPECTED_SELECTION = [66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94,
                     96, 98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117]
EXPECTED_OLD_VALIDATION = [79, 92, 105]


def main(source: Path, destination: Path) -> None:
    data = json.loads(source.read_text(encoding="utf-8"))
    assert data["cutoff"] == "2022-12-26"
    assert data["target_week_max"] == "2022-12-26"
    assert data["selection_origins"] == EXPECTED_SELECTION
    assert data["old_validation_origins"] == EXPECTED_OLD_VALIDATION
    assert data["selection_coverage"] == "28/29; origin 118 excluded by cutoff"
    assert data["old_validation_coverage"] == "3/4; origin 118 excluded by cutoff"

    safe = {key: value for key, value in data.items() if key not in ("metrics", "quarterly", "paired_delta_after_minus_before")}
    safe["metrics"] = {
        model: {cohort: {"Other 45 clients": values["Other 45 clients"]}
                for cohort, values in cohorts.items()}
        for model, cohorts in data["metrics"].items()
    }
    safe["quarterly"] = {
        model: {
            cohort: {key: value for key, value in values.items() if key.endswith("|Other 45 clients")}
            for cohort, values in cohorts.items()
        }
        for model, cohorts in data["quarterly"].items()
    }
    safe["paired_delta_after_minus_before"] = {
        cohort: {"Other 45 clients": values["Other 45 clients"]}
        for cohort, values in data["paired_delta_after_minus_before"].items()
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(safe, indent=2), encoding="utf-8")
    print(f"Wrote trusted-scope safe aggregates: {destination}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: sanitize_e9_11_safe_2022.py <raw-safe-results.json> <trusted-results.json>")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
