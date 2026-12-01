"""Score paired E9.1 forecasts on safe origins/targets through 2022 only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "kaggle_e9_1" / "pulled" / "e9_1" / "du_bao"
META = ROOT / "kaggle_e9_1" / "pulled" / "e9_1" / "meta.npz"
WEIGHTS = ROOT / "kaggle_e9_1" / "pulled" / "e9_1" / "trong_so_tron.json"
OUT = ROOT / "reports" / "2026-12-02_legacy_gbm_e91_paired.json"
H = 13
SELECT = (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98,
          100, 102, 104, 105, 107, 109, 111, 113, 115, 117)
OLD_VAL = (79, 92, 105)
GROUP_NAMES = ("smooth", "erratic", "intermittent", "lumpy", "new")
CUTOFF = pd.Timestamp("2022-12-31")
# E9.1 data are indexed from 2020-07-06; index 130 is 2023-01-02.
WEEK0 = pd.Timestamp("2020-07-06")


def blend(group, gbm, c2, naive, tsb, weights):
    parts = {"gbm": gbm, "C2": c2, "naive": naive, "tsb_a0.2": tsb}
    pred = sum(w * parts[k] for k, w in weights["chung"].items())
    for code, name in enumerate(GROUP_NAMES):
        take = group == code
        pred[take] = sum(w * parts[k][take] for k, w in weights["theo_nhom"][name].items())
    return pred


def calc(actual, pred, valid):
    mask = np.asarray(valid, bool)
    denom = float(actual[mask].sum())
    if denom <= 0:
        return None
    e = pred[mask].astype(np.float64) - actual[mask].astype(np.float64)
    mae = float(np.abs(e).sum() / denom * 100)
    bias = float(e.sum() / denom * 100)
    return {"mae": mae, "bias": bias, "vn1": mae + abs(bias)}


def score(origins, client_mask, dates):
    scopes = {"full": np.ones(len(client_mask), bool), "other_45": client_mask != 0}
    per_origin = {scope: [] for scope in scopes}
    quarters = {}
    for o in origins:
        path = PRED / f"o{o}.npz"
        with np.load(path, allow_pickle=False) as z:
            # Check target-date eligibility before reading or scoring labels.
            target_dates = dates[o:o + H]
            assert len(target_dates) == H and target_dates.max() <= CUTOFF, (o, target_dates.max())
            actual = z["actual"].astype(np.float64)
            valid = z["valid"]
            group = z["group"]
            common = [z[k].astype(np.float64) for k in ("c2", "naive", "tsb")]
            before = blend(group, z["gbm_control"].astype(np.float64), *common, weights)
            after = blend(group, z["gbm_fresh"].astype(np.float64), *common, weights)
            for scope, series_mask in scopes.items():
                b = calc(actual[series_mask], before[series_mask], valid[series_mask])
                a = calc(actual[series_mask], after[series_mask], valid[series_mask])
                per_origin[scope].append({"origin": int(o), "before": b, "after": a})
                for j, dt in enumerate(target_dates):
                    key = f"{dt.year}Q{dt.quarter}|{scope}"
                    q = quarters.setdefault(key, {"before": [], "after": [], "partial_origins": set(), "origins": set()})
                    q["origins"].add(int(o))
                    if len(set((d.year, d.quarter) for d in target_dates)) > 1:
                        q["partial_origins"].add(int(o))
                for quarter in sorted(set((d.year, d.quarter) for d in target_dates)):
                    cols = np.array([(d.year, d.quarter) == quarter for d in target_dates])
                    bq = calc(actual[series_mask][:, cols], before[series_mask][:, cols], valid[series_mask][:, cols])
                    aq = calc(actual[series_mask][:, cols], after[series_mask][:, cols], valid[series_mask][:, cols])
                    key = f"{quarter[0]}Q{quarter[1]}|{scope}"
                    q = quarters[key]
                    q["before"].append(bq)
                    q["after"].append(aq)
    summary = {}
    for scope, rows in per_origin.items():
        summary[scope] = {}
        for variant in ("before", "after"):
            summary[scope][variant] = {m: float(np.mean([r[variant][m] for r in rows])) for m in ("mae", "bias", "vn1")}
        summary[scope]["delta_vn1"] = summary[scope]["after"]["vn1"] - summary[scope]["before"]["vn1"]
        summary[scope]["origins"] = len(rows)
    quarter_summary = {}
    for key, q in quarters.items():
        quarter_summary[key] = {
            "origin_count": len(q["origins"]),
            "partial_horizon_origins": len(q["partial_origins"]),
            "before": {m: float(np.mean([r[m] for r in q["before"] if r is not None])) for m in ("mae", "bias", "vn1")},
            "after": {m: float(np.mean([r[m] for r in q["after"] if r is not None])) for m in ("mae", "bias", "vn1")},
        }
        quarter_summary[key]["delta_vn1"] = quarter_summary[key]["after"]["vn1"] - quarter_summary[key]["before"]["vn1"]
    return {"summary": summary, "quarters": quarter_summary,
            "per_origin": {scope: rows for scope, rows in per_origin.items()}}


if __name__ == "__main__":
    weights = json.loads(WEIGHTS.read_text(encoding="utf-8"))
    with np.load(META, allow_pickle=False) as meta:
        clients = meta["client"].astype(np.int32)
    dates = pd.date_range(WEEK0, periods=131, freq="7D")
    assert dates[130] == pd.Timestamp("2023-01-02")
    assert dates[129] == pd.Timestamp("2022-12-26")
    assert len(SELECT) == 28 and max(SELECT) == 117
    for o in sorted(set(SELECT) | set(OLD_VAL)):
        assert (PRED / f"o{o}.npz").is_file()
    selection = score(SELECT, clients, dates)
    old_validation = score(OLD_VAL, clients, dates)
    result = {
        "title": "Legacy GBM control vs legacy GBM plus E9.1, safe-only paired scoring",
        "status": "quarantined_non_decision_grade_historical_report_review_exposed_post_cutoff_quarter_metrics",
        "protocol": {"selection_origins": list(SELECT), "selection_coverage": "28/29; origin 118 excluded",
                     "old_validation_origins": list(OLD_VAL), "old_validation_coverage": "3/4; origin 118 excluded",
                     "target_cutoff": str(CUTOFF.date()), "max_scored_target_date": str(dates[max(SELECT) + H - 1].date()),
                     "seed": 0, "sklearn": "1.8.0", "control_and_treatment_same_e9_1_kernel": True,
                     "client0": "not reported separately; labels untrusted at these origins"},
        "selection": selection,
        "old_validation": old_validation,
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["protocol"], indent=2))
    for split_name in ("selection", "old_validation"):
        print(split_name, json.dumps(result[split_name]["summary"], sort_keys=True))
