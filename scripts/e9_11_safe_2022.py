"""Safe E9.11 comparison using only targets dated through 2022-12-26."""
from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

H = 13
ORIGINS = (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102,
           104, 105, 107, 109, 111, 113, 115, 117)
OLD_VALIDATION = (79, 92, 105)
CUTOFF = pd.Timestamp("2022-12-26")
SEED = 0


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader, path
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def cell_stats(pred: np.ndarray, store: dict, scope: np.ndarray, horizon_mask: np.ndarray | None = None):
    mask = store["valid"] & scope[:, None]
    if horizon_mask is not None:
        mask &= horizon_mask[None, :]
    actual = store["actual"].astype(np.float64)
    denominator = float(actual[mask].sum())
    if denominator <= 0:
        return None
    error = pred.astype(np.float64) - actual
    mae = float(np.abs(error[mask]).sum() / denominator * 100)
    bias = float(error[mask].sum() / denominator * 100)
    return {"mae": mae, "bias": bias, "vn1": mae + abs(bias)}


def aggregate(rows: list[dict]):
    usable = [r for r in rows if r is not None]
    if not usable:
        return {"mae": None, "bias": None, "vn1": None, "n_origins": 0}
    return {key: float(np.mean([r[key] for r in usable])) for key in ("mae", "bias", "vn1")} | {"n_origins": len(usable)}


def main(root: Path, output: Path) -> None:
    import sklearn
    assert sklearn.__version__ == "1.8.0", sklearn.__version__
    sys.path.insert(0, str(root / "scripts"))
    e91 = load_module("e91_safe", root / "scripts" / "e9_1_fresh_rows.py")
    e911 = load_module("e911_safe", root / "scripts" / "e9_11_fresh_rows_extension.py")
    b1 = load_module("b1_safe", root / "thu_nghiem_toi_uu" / "b1_thanh_phan.py")
    v2, base = b1.v2, b1.v2.base
    cfg = dict(b1.GBM["gbm"])
    assert cfg == {"loss": "poisson", "iters": 250, "lr": 0.07, "leaves": 63, "min_leaf": 100, "p": 0.5}
    v2.SEED = SEED
    v2.CACHE = str(Path(os.environ.get("TMPDIR", "/tmp")) / "e9_11_safe_cache")
    Path(v2.CACHE).mkdir(parents=True, exist_ok=True)
    weights = json.loads((root / "mo_hinh" / "trong_so_tron.json").read_text(encoding="utf-8"))

    D_cut, ids, weeks, _ = base.load_data()
    assert len(ORIGINS) == 28 and set(OLD_VALIDATION).issubset(ORIGINS)
    assert weeks.max() == CUTOFF and weeks[-1] == CUTOFF and len(weeks) == 130
    assert max(ORIGINS) + H - 1 == len(weeks) - 1
    assert all(weeks[o:o + H].max() <= CUTOFF for o in ORIGINS)
    D = b1.lich_su_tu_tuan_ban_dau(D_cut, ids, weeks)
    client = np.array([int(str(item).split("_")[0]) for item in ids])
    scope_masks = {"Full": np.ones(len(ids), dtype=bool), "Other 45 clients": client != 0}

    needed = set(range(v2.TRAIN_MIN, max(ORIGINS), v2.TRAIN_STEP)) | set(ORIGINS)
    for origin in ORIGINS:
        needed.update(e911.off_grid_origins(v2, origin))
    needed = sorted(needed)
    for idx, origin in enumerate(needed, 1):
        assert origin + H <= len(weeks), f"unsafe feature/label origin {origin}"
        v2.cache_origin(origin, D, True)
        if idx % 20 == 0 or idx == len(needed):
            print(f"cached safe feature origins {idx}/{len(needed)}", flush=True)

    baseline_ts = v2.training_set
    e91_ts = e91.make_training_set_fresh(v2)
    e911_ts = e911.make_training_set_dense(v2)
    stages = (("published_baseline", baseline_ts), ("e9_1_before", e91_ts), ("e9_11_after", e911_ts))
    rows = {stage: {scope: {} for scope in scope_masks} for stage, _ in stages}
    quarter_rows = {stage: {} for stage, _ in stages}
    start_time = time.time()

    for origin_index, origin in enumerate(ORIGINS, 1):
        store = v2.init_store(origin, D)
        group = base.series_state(origin, D_cut)["group"]
        c2 = np.load(root / "c2" / f"o{origin}.npy", allow_pickle=False).astype(np.float64)
        assert c2.shape == (len(ids), H)
        for stage, training_set in stages:
            v2.training_set = training_set
            gbm = v2.fit_predict(origin, v2.ALL, cfg, len(ids)).astype(np.float64)
            pred = e911.blend(group, gbm, c2, store["fc"]["naive"], store["fc"]["tsb_a0.2"], weights)
            for scope_name, scope in scope_masks.items():
                rows[stage][scope_name][origin] = cell_stats(pred, store, scope)
                dates = weeks[origin:origin + H]
                for year, quarter in sorted(set(zip(dates.year, dates.quarter))):
                    qmask = np.asarray([(d.year == year and d.quarter == quarter) for d in dates])
                    qmetric = cell_stats(pred, store, scope, qmask)
                    key = f"{year}Q{quarter}|{scope_name}"
                    quarter_rows[stage].setdefault(key, []).append({"origin": origin, "metric": qmetric, "partial": int(qmask.sum() < H)})
            del gbm, pred
            gc.collect()
        print(f"scored safe origin {origin_index}/{len(ORIGINS)} (origin {origin})", flush=True)
        del store, c2
        gc.collect()

    # Persist only aggregate metrics and protocol metadata. No labels, forecasts, caches, or per-origin scores are written.
    result = {
        "experiment": "E9.11 dense recent training origins, safe 2022-only subset",
        "cutoff": str(CUTOFF.date()), "seed": SEED, "sklearn": sklearn.__version__, "gbm": cfg,
        "selection_origins": list(ORIGINS), "selection_coverage": "28/29; origin 118 excluded by cutoff",
        "old_validation_origins": list(OLD_VALIDATION), "old_validation_coverage": "3/4; origin 118 excluded by cutoff",
        "target_week_max": str(weeks[-1].date()), "client0": "excluded from reported scopes because these labels are not trusted",
        "metrics": {},
        "quarterly": {}, "execution_seconds": round(time.time() - start_time, 1),
    }
    cohorts = {"selection_28": ORIGINS, "old_validation_3_of_4": OLD_VALIDATION}
    for stage, scopes in rows.items():
        result["metrics"][stage] = {}
        for cohort_name, cohort_origins in cohorts.items():
            result["metrics"][stage][cohort_name] = {
                scope: aggregate([values[o] for o in cohort_origins]) for scope, values in scopes.items()
            }
    for stage, keys in quarter_rows.items():
        result["quarterly"][stage] = {cohort_name: {} for cohort_name in cohorts}
        for cohort_name, cohort_origins in cohorts.items():
            allowed = set(cohort_origins)
            for key, vals in keys.items():
                chosen = [x for x in vals if x["origin"] in allowed]
                if not chosen:
                    continue
                metrics = aggregate([x["metric"] for x in chosen])
                metrics["n_partial_horizon_origins"] = int(sum(x["partial"] for x in chosen if x["metric"] is not None))
                result["quarterly"][stage][cohort_name][key] = metrics
    result["paired_delta_after_minus_before"] = {}
    for cohort_name in cohorts:
        result["paired_delta_after_minus_before"][cohort_name] = {}
        for scope in scope_masks:
            before = result["metrics"]["e9_1_before"][cohort_name][scope]
            after = result["metrics"]["e9_11_after"][cohort_name][scope]
            result["paired_delta_after_minus_before"][cohort_name][scope] = {
                metric: (None if before[metric] is None or after[metric] is None else after[metric] - before[metric])
                for metric in ("mae", "bias", "vn1")
            }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote safe aggregate metrics only: {output.name}", flush=True)
    import shutil
    shutil.rmtree(v2.CACHE, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: e9_11_safe_2022.py <bundle-root> <aggregate-output-json>")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
