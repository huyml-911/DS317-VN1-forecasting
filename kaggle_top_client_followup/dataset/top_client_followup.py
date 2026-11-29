"""Run pre-registered, client-scoped follow-ups on frozen VN1 baseline forecasts."""
import json
import os
import runpy
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(os.environ.get("VN1_FOLLOWUP_OUT", "/kaggle/working/top_client_followup"))
OUT.mkdir(parents=True, exist_ok=True)
BASE = Path(os.environ["VN1_FOLLOWUP_BASELINE"])
SOURCE = Path(os.environ["VN1_FOLLOWUP_SOURCE"])
H = 13
BLOCKS = (66, 79, 92, 105, 118, 131, 144, 157, 170)
ORIGINS = tuple(sorted({o for b in BLOCKS for o in range(b, b + 13, 2) if o + H <= 183}))
SPLITS = {"old_validation_2022": (79, 92, 105, 118), "old_test_2023": (131, 144, 157, 170),
          "new_selection": tuple(o for o in ORIGINS if o <= 118),
          "new_confirmation": tuple(o for o in ORIGINS if o >= 131)}
PROTOCOLS = {"old": ((79, 92, 105, 118), ("old_validation_2022", "old_test_2023")),
             "new": (tuple(o for o in ORIGINS if o <= 118), ("new_selection", "new_confirmation"))}
assert len(ORIGINS) == 57 and len(SPLITS["new_selection"]) == 29 and len(SPLITS["new_confirmation"]) == 22

lib = runpy.run_path(os.environ["VN1_FOLLOWUP_HELPER"])
frame, weights, info = lib["load_package"](SOURCE)
ids = np.sort(frame.unique_id.unique())
meta = frame.sort_values(["unique_id", "week"]).drop_duplicates("unique_id").set_index("unique_id").reindex(ids)
clients = meta["client"].to_numpy(dtype=np.int64)
warehouses = meta["warehouse"].to_numpy(dtype=np.int64)
products = meta["product"].to_numpy(dtype=np.int64)
weeks = np.sort(pd.to_datetime(frame.week.unique()))
assert len(ids) == 15053 and len(weeks) == 183 and info["so_chuoi"] == 15053
baseline_meta_path = BASE.parent / "results.json"
baseline_meta = json.loads(baseline_meta_path.read_text(encoding="utf-8"))
assert baseline_meta["status"] == "complete" and baseline_meta["seed"] == 0
assert baseline_meta["sklearn"] == "1.8.0"
actual_matrix = frame.pivot(index="unique_id", columns="week", values="revenue").reindex(index=ids, columns=weeks).fillna(0).to_numpy(dtype=np.float64)
flat_matrix = frame.pivot(index="unique_id", columns="week", values="is_flat_period").reindex(index=ids, columns=weeks).fillna(False).to_numpy(dtype=bool)
archived_rows = {int(row["moc"]): row for row in baseline_meta["rows"]}
assert set(archived_rows) == set(ORIGINS)
records, base = {}, {}
for origin in ORIGINS:
    with np.load(BASE / f"o{origin}.npz") as z:
        rec = {k: z[k] for k in z.files}
    pred, _ = lib["blend"](rec, weights)
    assert rec["actual"].shape == (len(ids), H) and rec["valid"].shape == (len(ids), H)
    assert np.array_equal(rec["actual"], actual_matrix[:, origin:origin + H].astype(rec["actual"].dtype))
    assert np.array_equal(rec["valid"].astype(bool), ~flat_matrix[:, origin:origin + H])
    assert np.array_equal(rec["client0"].astype(bool), clients == 0)
    records[origin], base[origin] = rec, pred

def metric(pred, rec, mask):
    return lib["score"](pred, rec["actual"], rec["valid"], row_mask=mask)

def fit_scale(origins, pred_by_origin, cell_selector, row_selector):
    grid = np.round(np.arange(0, 3.0001, .01), 2)
    values = np.zeros(len(grid), dtype=np.float64)
    for o in origins:
        z = records[o]
        use = z["valid"].astype(bool) & row_selector[:, None] & cell_selector[o]
        y = z["actual"].astype(np.float64)[use]
        p = pred_by_origin[o].astype(np.float64)[use]
        if not len(y) or y.sum() <= 0:
            raise ValueError(f"No valid positive revenue cells at origin {o}")
        e = grid[:, None] * p[None, :] - y[None, :]
        values += (np.abs(e).sum(axis=1) + np.abs(e.sum(axis=1))) / y.sum() * 100
    values /= len(origins)
    best = np.flatnonzero(np.isclose(values, values.min(), rtol=0, atol=1e-10))
    ix = min(best.tolist(), key=lambda i: (abs(grid[i] - 1), grid[i]))
    return float(grid[ix]), float(values[ix])

def fit_threshold(origins, row_mask):
    candidates = {0.0}
    for o in origins:
        p = base[o][row_mask]
        candidates.update(np.quantile(p[p > 0], np.linspace(0, 1, 101)).tolist() if np.any(p > 0) else [])
    best = None
    for threshold in sorted(candidates):
        total = []
        for o in origins:
            z = records[o]
            p = base[o].copy()
            rows = row_mask
            p[rows] = np.where(p[rows] >= threshold, p[rows], 0.0)
            m = metric(p, z, row_mask)
            total.append(m["vn1"])
        candidate = (float(np.mean(total)), abs(threshold), threshold)
        if best is None or candidate < best:
            best = candidate
    return float(best[2]), float(best[0])

def score_group(preds, origins, target_client_rows, treatment_rows=None, trusted0=True):
    out = {}
    masks = {"all": np.ones(len(ids), dtype=bool), "client0": clients == 0, "45_clients": clients != 0,
             "target_client": target_client_rows,
             "treatment_scope": treatment_rows if treatment_rows is not None else target_client_rows}
    for name, rows in masks.items():
        vals = [metric(preds[o], records[o], rows) for o in origins if not (name == "client0" and trusted0 and o < 138)]
        vals = [x for x in vals if x is not None]
        out[name] = None if not vals else {k: float(np.mean([v[k] for v in vals])) for k in ("mae", "bias", "vn1")}
        if vals: out[name]["origins"] = len(vals)
    return out

baseline_reproduction = {}
for origin in ORIGINS:
    z = records[origin]
    current = metric(base[origin], z, np.ones(len(ids), dtype=bool))
    stored = archived_rows[origin]["tat_ca"]
    assert current is not None and stored is not None
    assert abs(current["vn1"] - stored["vn1"]) <= .03
    baseline_reproduction[origin] = current["vn1"]
assert abs(np.mean([baseline_reproduction[o] for o in SPLITS["old_test_2023"]]) - 52.14) < .03
assert abs(np.mean([baseline_reproduction[o] for o in SPLITS["new_confirmation"]]) - 50.47) < .03

def quarter_rows(name, split, before, after, target_rows, origins, treatment_rows=None):
    rows = []
    groups = {"full": np.ones(len(ids), dtype=bool), "target_client": target_rows,
              "treatment_scope": treatment_rows if treatment_rows is not None else target_rows,
              "client0": clients == 0, "other_45": clients != 0}
    quarter_for = lambda o, h: str(pd.Timestamp(weeks[o + h]).to_period("Q"))
    for q in sorted(set(quarter_for(o, h) for o in origins for h in range(H))):
        for group, group_rows in groups.items():
            for arm, forecasts in (("before", before), ("after", after)):
                per_origin = []
                partial = 0
                for o in origins:
                    if group == "client0" and o < 138: continue
                    hs = [h for h in range(H) if quarter_for(o, h) == q]
                    if not hs: continue
                    z = records[o]; use = z["valid"][:, hs].astype(bool) & group_rows[:, None]
                    y = z["actual"][:, hs].astype(np.float64); p = forecasts[o][:, hs].astype(np.float64)
                    denominator = np.where(use, y, 0).sum()
                    if denominator <= 0: continue
                    if len(hs) < H: partial += 1
                    err = np.where(use, p-y, 0)
                    mae = np.abs(err).sum() / denominator * 100
                    bias = err.sum() / denominator * 100
                    per_origin.append((mae, mae + abs(bias)))
                if per_origin:
                    rows.append({"experiment": name, "split": split, "quarter": q, "group": group, "arm": arm,
                                 "mae": float(np.mean([x[0] for x in per_origin])),
                                 "vn1": float(np.mean([x[1] for x in per_origin])),
                                 "origins": len(per_origin), "fewer_than_3_origins": len(per_origin) < 3,
                                 "partial_horizon_origins": partial})
    return rows

def evaluate(name, treatment_by_origin, fit_details, target_rows, treatment_rows=None):
    result = {"treatment": fit_details, "evaluations": {}, "quarters": []}
    for split, origins in SPLITS.items():
        before = score_group(base, origins, target_rows, treatment_rows)
        after = score_group(treatment_by_origin, origins, target_rows, treatment_rows)
        result["evaluations"][split] = {"before": before, "after": after, "origins": len(origins)}
        result["quarters"].extend(quarter_rows(name, split, base, treatment_by_origin, target_rows, origins, treatment_rows))
    return result

results = {"status": "complete", "seed": 0, "sklearn": "1.8.0", "origins": {k: list(v) for k,v in SPLITS.items()},
           "arms": {}, "quarter_metrics": [], "baseline_reproduction": {"verified_origins": len(baseline_reproduction),
             "old_test_vn1": float(np.mean([baseline_reproduction[o] for o in SPLITS["old_test_2023"]])),
             "new_confirmation_vn1": float(np.mean([baseline_reproduction[o] for o in SPLITS["new_confirmation"]]))}}
for protocol, (fit_origins, eval_splits) in PROTOCOLS.items():
    # Client 18: fit a separate scalar in supported horizon buckets, within warehouse 177 only.
    target = (clients == 18) & (warehouses == 177)
    adjusted = {o: base[o].copy() for o in ORIGINS}; params = {}
    for label, lo, hi in (("H1_H4", 0, 4), ("H5_H9", 4, 9), ("H10_H13", 9, 13)):
        cell = {o: np.broadcast_to((np.arange(H) >= lo) & (np.arange(H) < hi), (len(ids), H)) for o in ORIGINS}
        scalar, objective = fit_scale(fit_origins, base, cell, target)
        for o in ORIGINS: adjusted[o][target, lo:hi] *= scalar
        params[label] = {"scale": scalar, "selection_vn1": objective, "horizons": [lo+1, hi]}
    name = f"{protocol}_client18_warehouse177_horizon_buckets"
    res = evaluate(name, adjusted, {"objective": "mean per-origin Client 18 warehouse 177 VN1; grid 0.00..3.00 step .01, ties nearest 1", "buckets": params}, clients == 18, target)
    results["arms"][name] = res; results["quarter_metrics"] += res["quarters"]

    # Client 14 Pair 1: occurrence threshold only, preserving positive sizes.
    target = clients == 14
    threshold, objective = fit_threshold(fit_origins, target)
    occurrence = {o: base[o].copy() for o in ORIGINS}
    for o in ORIGINS: occurrence[o][target] = np.where(occurrence[o][target] >= threshold, occurrence[o][target], 0)
    name = f"{protocol}_client14_occurrence_threshold"
    res = evaluate(name, occurrence, {"threshold": threshold, "objective": "minimize mean per-origin Client 14 VN1 on fit origins; candidate thresholds are 101 empirical positive-prediction quantiles plus zero; positive values remain unchanged"}, target)
    results["arms"][name] = res; results["quarter_metrics"] += res["quarters"]

    # Client 14 Pair 2: freeze Pair 1 decisions and change only positive magnitude scale.
    selector = {o: (occurrence[o] > 0) for o in ORIGINS}
    scale, objective2 = fit_scale(fit_origins, occurrence, selector, target)
    magnitude = {o: occurrence[o].copy() for o in ORIGINS}
    for o in ORIGINS: magnitude[o][target] *= scale
    name = f"{protocol}_client14_positive_magnitude_after_occurrence"
    res = evaluate(name, magnitude, {"fixed_occurrence_threshold": threshold, "positive_scale": scale,
        "objective": "minimize mean per-origin Client 14 VN1 over cells selected positive by Pair 1; scale grid 0.00..3.00 step .01, ties nearest 1"}, target)
    results["arms"][name] = res; results["quarter_metrics"] += res["quarters"]

    # Client 21: warehouse 136 only.
    target = (clients == 21) & (warehouses == 136)
    scale, objective = fit_scale(fit_origins, base, {o: np.ones((len(ids), H), dtype=bool) for o in ORIGINS}, target)
    adjusted = {o: base[o].copy() for o in ORIGINS}
    for o in ORIGINS: adjusted[o][target] *= scale
    name = f"{protocol}_client21_warehouse136_scalar"
    res = evaluate(name, adjusted, {"scale": scale, "selection_vn1": objective, "objective": "mean per-origin Client 21 warehouse 136 VN1; grid 0.00..3.00 step .01, ties nearest 1"}, clients == 21, target)
    results["arms"][name] = res; results["quarter_metrics"] += res["quarters"]

    # Client 5: explicit baseline-to-baseline negative control.
    name = f"{protocol}_client5_baseline_negative_control"
    res = evaluate(name, base, {"treatment": "identity; no forecast value changes"}, clients == 5)
    results["arms"][name] = res; results["quarter_metrics"] += res["quarters"]

with np.load(BASE / f"o{ORIGINS[0]}.npz") as z:
    results["input_checks"] = {"forecast_origins": len(ORIGINS), "series": int(z["actual"].shape[0]), "horizon": H,
        "source_series": int(frame.unique_id.nunique()), "source_weeks": int(frame.week.nunique()),
        "warehouse177_client18_series": int(((clients == 18) & (warehouses == 177)).sum()),
        "warehouse136_client21_series": int(((clients == 21) & (warehouses == 136)).sum())}
(OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
pd.DataFrame(results["quarter_metrics"]).to_csv(OUT / "quarter_metrics.csv", index=False)
print(json.dumps({"status": results["status"], "arm_count": len(results["arms"]), "output": str(OUT)}, indent=2))
