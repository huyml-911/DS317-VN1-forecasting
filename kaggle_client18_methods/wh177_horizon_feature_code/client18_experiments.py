"""Run one pre-registered Client 18 method against frozen official VN1 forecasts."""
# The approved variant adds warehouse 177 identity multiplied by horizon / 13.
from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor


OUT = Path(os.environ.get("CLIENT18_OUT", "/kaggle/working/client18_method"))
OUT.mkdir(parents=True, exist_ok=True)
METHOD = os.environ["CLIENT18_METHOD"]
SEED = 0
H = 13
LOCAL_SMOKE = os.environ.get("CLIENT18_LOCAL_SMOKE") == "1"
assert sklearn.__version__ == "1.8.0" or LOCAL_SMOKE, (
    f"Protocol requires scikit-learn 1.8.0, found {sklearn.__version__}")
ORIGINS = tuple(sorted({o for b in (66, 79, 92, 105, 118, 131, 144, 157, 170)
                        for o in range(b, b + 13, 2) if o + H <= 183}))
OLD_VAL = (79, 92, 105, 118)
OLD_TEST = (131, 144, 157, 170)
NEW_SELECT = tuple(o for o in ORIGINS if o <= 118)
NEW_CONFIRM = tuple(o for o in ORIGINS if o >= 131)
SPLITS = {"old_validation_2022": OLD_VAL, "old_test_2023": OLD_TEST,
          "new_selection": NEW_SELECT, "new_confirmation": NEW_CONFIRM}
PROTOCOLS = {"old": (OLD_VAL, ("old_validation_2022", "old_test_2023")),
             "new": (NEW_SELECT, ("new_selection", "new_confirmation"))}
assert len(ORIGINS) == 57 and len(NEW_SELECT) == 29 and len(NEW_CONFIRM) == 22
assert METHOD in {"warehouse177_residual", "client18_direct",
                  "client18_direct_wh177_horizon_feature"}


def find_input(pattern: str, label: str) -> str:
    found = sorted(set(glob.glob(pattern, recursive=True)))
    assert len(found) == 1, f"Expected one {label}; found {found}"
    return found[0]


def load_inputs():
    source_bundle = os.environ.get("VN1_SOURCE_BUNDLE")
    if source_bundle is None:
        bundles = sorted(set(glob.glob("/kaggle/input/**/bundle.zip", recursive=True)))
        if len(bundles) == 1:
            source_bundle = bundles[0]
        else:
            # Kaggle mounts both the source dataset and the baseline notebook output.
            # Select only the synchronized source dataset, never whichever parquet sorts first.
            source_pattern = ("/kaggle/input/datasets/quyenuit24/"
                              "vn1-final-baseline-source-20261128/**/clean/vn1_long.parquet")
            parquet_files = sorted(set(glob.glob(source_pattern, recursive=True)))
            assert len(parquet_files) == 1, (
                "Expected one parquet in the synchronized baseline-source dataset, "
                f"found {parquet_files}")
            source_root = Path(parquet_files[0]).parents[1]
            source_bundle = str(OUT / "mounted-synchronized-source.zip")
            with zipfile.ZipFile(source_bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for relative in ("clean/vn1_long.parquet", "mo_hinh/trong_so_tron.json",
                                 "mo_hinh/thong_tin_mo_hinh.json"):
                    source_path = source_root / relative
                    assert source_path.is_file(), f"Mounted source is missing {source_path}"
                    archive.write(source_path, relative)
    baseline_dir_env = os.environ.get("VN1_BASELINE_DIR")
    if baseline_dir_env:
        baseline_dir = Path(baseline_dir_env)
    else:
        baseline_file = find_input("/kaggle/input/**/baseline_tron_nhom/du_bao/o66.npz", "baseline forecast")
        baseline_dir = Path(baseline_file).parent
    baseline_json = baseline_dir.parent / "results.json"
    assert baseline_json.is_file(), f"Missing baseline metadata: {baseline_json}"
    baseline = json.loads(baseline_json.read_text(encoding="utf-8"))
    assert baseline["status"] == "complete" and baseline["seed"] == SEED
    assert baseline["sklearn"] == "1.8.0"
    assert sorted(int(p.stem[1:]) for p in baseline_dir.glob("o*.npz")) == list(ORIGINS)

    with zipfile.ZipFile(source_bundle) as archive:
        names = set(archive.namelist())
        prefix = "VN1/" if "VN1/clean/vn1_long.parquet" in names else ""
        members = {f"{prefix}clean/vn1_long.parquet": "clean/vn1_long.parquet",
                   f"{prefix}mo_hinh/trong_so_tron.json": "mo_hinh/trong_so_tron.json",
                   f"{prefix}mo_hinh/thong_tin_mo_hinh.json": "mo_hinh/thong_tin_mo_hinh.json"}
        assert set(members) <= names, f"Source bundle missing {set(members) - names}"
        content = {target: archive.read(source) for source, target in members.items()}
    expected = {
        "clean/vn1_long.parquet": "f7a328f23d183f5bb32e951bb16dbeda2e72247b592177af3ee46b0618cc5ded",
        "mo_hinh/trong_so_tron.json": "7c3d69dd4b8f2ebebce43a8eae2cf6d00c8823a75a6fe27bb9e0bdaed3445c4b",
    }
    # The metadata member is protected by the official source-data version and the two critical inputs by hashes.
    for key in ("clean/vn1_long.parquet", "mo_hinh/trong_so_tron.json"):
        assert hashlib.sha256(content[key]).hexdigest() == expected[key], f"Synchronized source hash mismatch: {key}"
    frame = pd.read_parquet(io.BytesIO(content["clean/vn1_long.parquet"]))
    weights = json.loads(content["mo_hinh/trong_so_tron.json"])
    info = json.loads(content["mo_hinh/thong_tin_mo_hinh.json"])
    assert frame["unique_id"].nunique() == 15053 and frame["week"].nunique() == 183
    ids = np.sort(frame["unique_id"].unique())
    meta = (frame.sort_values(["unique_id", "week"]).drop_duplicates("unique_id")
            .set_index("unique_id").reindex(ids))
    clients = meta["client"].to_numpy(dtype=np.int64)
    warehouses = meta["warehouse"].to_numpy(dtype=np.int64)
    products = meta["product"].to_numpy(dtype=np.int64)
    weeks = np.sort(pd.to_datetime(frame["week"].unique()))
    actual_matrix = (frame.pivot(index="unique_id", columns="week", values="revenue")
                     .reindex(index=ids, columns=weeks).fillna(0).to_numpy(dtype=np.float64))
    flat_matrix = (frame.pivot(index="unique_id", columns="week", values="is_flat_period")
                   .reindex(index=ids, columns=weeks).fillna(False).to_numpy(dtype=bool))
    records, baseline_preds = {}, {}
    for origin in ORIGINS:
        with np.load(baseline_dir / f"o{origin}.npz") as z:
            rec = {k: z[k].copy() for k in z.files}
        assert rec["actual"].shape == (len(ids), H)
        assert np.array_equal(rec["actual"], actual_matrix[:, origin:origin + H].astype(rec["actual"].dtype))
        assert np.array_equal(rec["valid"].astype(bool), ~flat_matrix[:, origin:origin + H])
        assert np.array_equal(rec["client0"].astype(bool), clients == 0)
        parts = {"gbm": rec["gbm"], "C2": rec["chronos2"], "naive": rec["naive"], "tsb_a0.2": rec["tsb"]}
        pred = sum(float(w) * parts[k].astype(np.float64) for k, w in weights["chung"].items())
        for group_code, name in enumerate(("smooth", "erratic", "intermittent", "lumpy", "new")):
            mask = rec["group"] == group_code
            pred[mask] = sum(float(w) * parts[k][mask].astype(np.float64)
                             for k, w in weights["theo_nhom"][name].items())
        records[origin], baseline_preds[origin] = rec, pred
    official = json.loads((baseline_dir.parent / "results.json").read_text(encoding="utf-8"))
    origin_scores = {int(r["moc"]): r["tat_ca"]["vn1"] for r in official["rows"]}
    assert set(origin_scores) == set(ORIGINS)
    for origin in ORIGINS:
        before = score(baseline_preds[origin], records[origin]["actual"], records[origin]["valid"])
        assert abs(before["vn1"] - origin_scores[origin]) <= 0.03, f"Baseline reproduction failed at origin {origin}"
    assert abs(np.mean([score(baseline_preds[o], records[o]["actual"], records[o]["valid"])["vn1"] for o in OLD_TEST]) - 52.14) < 0.03
    assert abs(np.mean([score(baseline_preds[o], records[o]["actual"], records[o]["valid"])["vn1"] for o in NEW_CONFIRM]) - 50.47) < 0.03
    return ids, clients, warehouses, products, weeks, actual_matrix, flat_matrix, records, baseline_preds, info


def score(pred, actual, valid, rows=None, cells=None):
    use = valid.astype(bool).copy()
    if rows is not None:
        use &= rows[:, None]
    if cells is not None:
        use &= cells
    den = float(np.where(use, actual, 0.0).sum(dtype=np.float64))
    if den <= 0:
        return None
    err = np.where(use, pred.astype(np.float64) - actual.astype(np.float64), 0.0)
    mae = float(np.abs(err).sum(dtype=np.float64) / den * 100)
    bias = float(err.sum(dtype=np.float64) / den * 100)
    return {"mae": mae, "bias": bias, "vn1": mae + abs(bias), "actual_revenue": den,
            "valid_cells": int(use.sum())}


def hist_features(matrix: np.ndarray, origin: int, h: int, row_idx: np.ndarray,
                  products: np.ndarray, warehouses: np.ndarray, weeks: np.ndarray):
    hist = matrix[row_idx, max(0, origin - 13):origin]
    if hist.shape[1] < 13:
        hist = np.pad(hist, ((0, 0), (13 - hist.shape[1], 0)))
    scale = np.maximum(hist.mean(axis=1), 1.0)
    norm = hist / scale[:, None]
    target_date = pd.Timestamp(weeks[origin + h - 1])
    doy = target_date.day_of_year
    angle = 2 * np.pi * doy / 365.25
    zero_run = np.zeros(len(row_idx), dtype=np.float64)
    for j in range(12, -1, -1):
        zero_run += (hist[:, j] <= 0) & (zero_run == (12 - j))
    # A compact shared feature set; no target-period outcomes or future aggregate features are used.
    x = np.column_stack([norm[:, j] for j in range(13)] + [
        (hist > 0).mean(axis=1), np.log1p(scale), zero_run,
        np.log1p(norm[:, -4:].mean(axis=1)), np.log1p(norm.mean(axis=1)),
        np.full(len(row_idx), h, dtype=np.float64),
        np.full(len(row_idx), np.sin(angle)), np.full(len(row_idx), np.cos(angle)),
        np.full(len(row_idx), np.cos(2 * angle)),
        np.searchsorted(np.unique(warehouses[row_idx]), warehouses[row_idx]).astype(np.float64),
        # Past-only product activity features distinguish the 447 Client 18 products without ordinal ID leakage.
        np.full(len(row_idx), 0.0), np.full(len(row_idx), 0.0)])
    product_codes, product_inv = np.unique(products[row_idx], return_inverse=True)
    wh_codes, wh_inv = np.unique(warehouses[row_idx], return_inverse=True)
    # Product and warehouse aggregates use only the same 13-week history window.
    product_level = np.zeros(len(product_codes), dtype=np.float64)
    np.add.at(product_level, product_inv, norm.mean(axis=1))
    product_count = np.bincount(product_inv).clip(min=1)
    x[:, -2] = np.log1p(product_level[product_inv] / product_count[product_inv])
    warehouse_level = np.zeros(len(wh_codes), dtype=np.float64)
    np.add.at(warehouse_level, wh_inv, norm.mean(axis=1))
    warehouse_count = np.bincount(wh_inv).clip(min=1)
    x[:, -1] = np.log1p(warehouse_level[wh_inv] / warehouse_count[wh_inv])
    if METHOD == "client18_direct_wh177_horizon_feature":
        # One additional feature: warehouse 177 indicator multiplied by normalized lead.
        wh177_horizon = (warehouses[row_idx] == 177).astype(np.float64) * (h / 13.0)
        x = np.column_stack([x, wh177_horizon])
    return x, scale


def residual_features(origin: int, base: np.ndarray, matrix: np.ndarray, target_week: int,
                      row_idx: np.ndarray, weeks: np.ndarray):
    hist = matrix[row_idx, max(0, origin - 13):origin]
    if hist.shape[1] < 13:
        hist = np.pad(hist, ((0, 0), (13 - hist.shape[1], 0)))
    scale = np.maximum(hist.mean(axis=1), 1.0)
    date = pd.Timestamp(weeks[target_week])
    angle = 2 * np.pi * date.day_of_year / 365.25
    return np.column_stack([
        np.full(len(row_idx), target_week - origin + 1, dtype=np.float64),
        np.full(len(row_idx), np.sin(angle)), np.full(len(row_idx), np.cos(angle)),
        np.log1p(np.maximum(base, 0) / scale), np.log1p(scale),
        (hist <= 0).mean(axis=1),
        np.log1p(hist[:, -4:].mean(axis=1) / scale),
    ]), scale


def fit_residual_arm(fit_origins, records, base, matrix, clients, warehouses, weeks):
    scope = (clients == 18) & (warehouses == 177)
    row_idx = np.flatnonzero(scope)
    xs, ys, sw = [], [], []
    for origin in fit_origins:
        rec = records[origin]
        for h in range(H):
            x, scale = residual_features(origin, base[origin][row_idx, h], matrix,
                                         origin + h, row_idx, weeks)
            y = rec["actual"][row_idx, h].astype(np.float64)
            valid = rec["valid"][row_idx, h].astype(bool)
            xs.append(x[valid])
            ys.append(np.clip((y[valid] - base[origin][row_idx[valid], h]) / scale[valid], -5, 5))
            sw.append(np.sqrt(scale[valid]))
    x = np.vstack(xs); y = np.concatenate(ys); w = np.concatenate(sw)
    w = w / max(float(w.mean()), 1e-9)
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    model.fit(x, y, ridge__sample_weight=w)
    corrected = {o: base[o].copy() for o in ORIGINS}
    for origin in ORIGINS:
        for h in range(H):
            x, scale = residual_features(origin, base[origin][row_idx, h], matrix,
                                         origin + h, row_idx, weeks)
            delta = np.clip(model.predict(x), -5, 5) * scale
            corrected[origin][row_idx, h] = np.maximum(0.0, base[origin][row_idx, h] + delta)
    return corrected, {"fit_origins": list(fit_origins), "training_rows": int(len(y)),
                       "ridge_alpha": 10.0, "normalized_residual_clip": [-5, 5],
                       "scope_series": int(len(row_idx)), "features": ["horizon", "target_week_sin_cos",
                       "log_baseline_to_scale", "log_scale", "zero_rate_13", "mean4_to_scale"]}


def direct_prediction(origin, matrix, flat, clients, warehouses, products, weeks):
    rows = np.flatnonzero(clients == 18)
    train_x, train_y, train_w = [], [], []
    # Rolling training snapshots are sampled every three weeks, matching the report's global-GBM sampling cadence.
    for pseudo in range(13, origin, 3):
        eligible_h = [h for h in range(1, H + 1) if pseudo + h <= origin]
        if not eligible_h:
            continue
        for h in eligible_h:
            target = pseudo + h - 1
            x, scale = hist_features(matrix, pseudo, h, rows, products, warehouses, weeks)
            keep = ~flat[rows, target]
            y = np.minimum(matrix[rows, target] / scale, 30.0)
            if keep.any():
                train_x.append(x[keep]); train_y.append(y[keep]); train_w.append(np.sqrt(scale[keep]))
    assert train_x, f"No pre-origin training samples at origin {origin}"
    x = np.vstack(train_x); y = np.concatenate(train_y); weights = np.concatenate(train_w)
    weights = weights / max(float(weights.mean()), 1e-9)
    categorical = np.zeros(x.shape[1], dtype=bool)
    categorical[22] = True  # Warehouse has eight Client 18 categories.
    model = HistGradientBoostingRegressor(loss="poisson", max_iter=250, learning_rate=0.07,
        max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=1.0, max_bins=255,
        random_state=SEED, categorical_features=categorical)
    model.fit(x, y, sample_weight=weights)
    pred = np.zeros((len(clients), H), dtype=np.float64)
    scales = np.zeros((len(rows), H), dtype=np.float64)
    for h in range(1, H + 1):
        x_eval, scale = hist_features(matrix, origin, h, rows, products, warehouses, weeks)
        pred[rows, h - 1] = np.maximum(0, model.predict(x_eval)) * scale
        scales[:, h - 1] = scale
    return pred, int(len(y))


def metrics_for_split(preds, origins, clients, warehouses, records, weeks, label):
    groups = {"full": np.ones(len(clients), dtype=bool), "client18": clients == 18,
              "client0_trusted": clients == 0, "other45": clients != 0}
    if METHOD == "warehouse177_residual":
        groups["treatment_scope_client18_wh177"] = (clients == 18) & (warehouses == 177)
    fit_diagnostic = METHOD == "warehouse177_residual" and label in {"old_validation_2022", "new_selection"}
    evaluation_role = "fit_diagnostic" if fit_diagnostic else (
        "held_out" if label in {"old_test_2023", "new_confirmation"} else "selection")
    output = {"split": label, "evaluation_role": evaluation_role, "origins": list(origins),
              "metrics": {}, "quarters": []}
    for name, rows in groups.items():
        selected = [o for o in origins if name != "client0_trusted" or o >= 138]
        if name == "client0_trusted" and not selected:
            output["metrics"][name] = {"status": "unavailable", "reason": "Client 0 labels are not trusted before origin 138", "origins": 0}
            continue
        before_vals, after_vals = [], []
        for o in selected:
            rec = records[o]
            before_vals.append(score(BASELINE[o], rec["actual"], rec["valid"], rows))
            after_vals.append(score(preds[o], rec["actual"], rec["valid"], rows))
        for arr in (before_vals, after_vals):
            assert arr and all(v is not None for v in arr), f"Missing valid labels for {name} / {label}"
        output["metrics"][name] = {"before": aggregate(before_vals), "after": aggregate(after_vals),
                                   "origins": len(selected)}
        quarters = sorted({str(pd.Timestamp(weeks[o + h]).to_period("Q")) for o in origins for h in range(H)})
        for q in quarters:
            for arm, forecasts in (("before", BASELINE), ("after", preds)):
                per_origin = []
                partial = 0
                for o in selected:
                    h_idx = [h for h in range(H) if str(pd.Timestamp(weeks[o + h]).to_period("Q")) == q]
                    if not h_idx:
                        continue
                    rec = records[o]
                    valid = rec["valid"][:, h_idx].astype(bool) & rows[:, None]
                    actual = rec["actual"][:, h_idx].astype(np.float64)
                    estimate = forecasts[o][:, h_idx].astype(np.float64)
                    den = float(np.where(valid, actual, 0).sum())
                    if den <= 0:
                        continue
                    err = np.where(valid, estimate - actual, 0)
                    mae = float(np.abs(err).sum() / den * 100)
                    bias = float(err.sum() / den * 100)
                    per_origin.append((mae, mae + abs(bias)))
                    partial += int(len(h_idx) < H)
                if per_origin:
                    output["quarters"].append({"split": label, "evaluation_role": evaluation_role,
                        "group": name, "quarter": q, "arm": arm,
                        "mae": float(np.mean([v[0] for v in per_origin])),
                        "vn1": float(np.mean([v[1] for v in per_origin])), "origins": len(per_origin),
                        "fewer_than_3_origins": len(per_origin) < 3,
                        "partial_horizon_origins": partial})
    return output


def aggregate(values):
    return {k: float(np.mean([v[k] for v in values])) for k in ("mae", "bias", "vn1")}


ids, CLIENTS, WAREHOUSES, PRODUCTS, WEEKS, MATRIX, FLAT, RECORDS, BASELINE, INFO = load_inputs()
if METHOD == "warehouse177_residual":
    arms = {}
    for protocol, (fit_origins, eval_splits) in PROTOCOLS.items():
        adjusted, details = fit_residual_arm(fit_origins, RECORDS, BASELINE, MATRIX,
                                             CLIENTS, WAREHOUSES, WEEKS)
        for split in eval_splits:
            arms[f"{protocol}_{split}"] = {"fit": details,
                "evaluation": metrics_for_split(adjusted, SPLITS[split], CLIENTS, WAREHOUSES,
                                                  RECORDS, WEEKS, split)}
elif METHOD in {"client18_direct", "client18_direct_wh177_horizon_feature"}:
    arms = {"rolling_direct_multi_horizon": {"origins": {}, "splits": {}}}
    direct = {}
    smoke_origin = os.environ.get("CLIENT18_SMOKE_ORIGIN")
    direct_origins = [int(smoke_origin)] if smoke_origin is not None else ORIGINS
    for origin in direct_origins:
        prediction, train_n = direct_prediction(origin, MATRIX, FLAT, CLIENTS,
                                                WAREHOUSES, PRODUCTS, WEEKS)
        direct[origin] = BASELINE[origin].copy()
        target = CLIENTS == 18
        direct[origin][target] = prediction[target]
        arms["rolling_direct_multi_horizon"]["origins"][str(origin)] = {"training_rows": train_n}
    if smoke_origin is not None:
        assert direct[direct_origins[0]].shape == BASELINE[direct_origins[0]].shape
        assert np.isfinite(direct[direct_origins[0]]).all()
        arms = {"smoke": {"origins": arms["rolling_direct_multi_horizon"]["origins"], "splits": {}}}
    else:
        for split, origins in SPLITS.items():
            arms["rolling_direct_multi_horizon"]["splits"][split] = metrics_for_split(
                direct, origins, CLIENTS, WAREHOUSES, RECORDS, WEEKS, split)

result = {"status": "smoke" if LOCAL_SMOKE or (METHOD in {"client18_direct", "client18_direct_wh177_horizon_feature"} and os.environ.get("CLIENT18_SMOKE_ORIGIN")) else "complete",
          "method": METHOD, "seed": SEED, "python": os.sys.version.split()[0],
          "sklearn": sklearn.__version__, "baseline_seed": 0, "baseline_sklearn": "1.8.0",
          "origins": {key: list(value) for key, value in SPLITS.items()}, "arms": arms,
          "input_checks": {"series": len(ids), "weeks": int(MATRIX.shape[1]), "client18_series": int((CLIENTS == 18).sum()),
                           "warehouse177_client18_series": int(((CLIENTS == 18) & (WAREHOUSES == 177)).sum()),
                           "baseline_origins": len(RECORDS), "synchronized_model": INFO["mo_hinh"]}}
(OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
pd.DataFrame([quarter for arm in arms.values() for split in ([arm["evaluation"]] if "evaluation" in arm else arm.get("splits", {}).values())
              for quarter in split["quarters"]]).to_csv(OUT / "quarter_metrics.csv", index=False)
print(json.dumps({"status": result["status"], "method": METHOD, "arms": len(arms),
                  "output": str(OUT), "baseline": "official synchronized saved predictions"}, ensure_ascii=False))
