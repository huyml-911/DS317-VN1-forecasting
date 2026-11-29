"""Validate client-specific error hypotheses on frozen forecasts, without retraining."""
from __future__ import annotations

import json
import sys
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "kaggle_top_contributor_calibration/pulled/top-contributor-calibration-src/mounted-source-repacked.zip"
BASE_ROOT = ROOT / "kaggle_final_baseline/pulled/baseline_tron_nhom"
RESULTS = json.loads((BASE_ROOT / "results.json").read_text(encoding="utf-8"))
BASELINE_DIR = BASE_ROOT / "du_bao"
OUT = ROOT / "reports/client_hypotheses_eda/validation"
OUT.mkdir(parents=True, exist_ok=True)
CLIENTS = (18, 14, 21, 5)
SPLITS = {
    "old_validation_2022": RESULTS["origins"]["old_val"],
    "old_test_2023": RESULTS["origins"]["old_test"],
    "new_selection": RESULTS["origins"]["new_selection"],
    "new_confirmation": RESULTS["origins"]["new_confirmation"],
}

with zipfile.ZipFile(SOURCE) as archive:
    long = pd.read_parquet(BytesIO(archive.read("clean/vn1_long.parquet")))
    weights = json.loads(archive.read("mo_hinh/trong_so_tron.json"))
weeks = pd.DatetimeIndex(sorted(long.week.unique()))
ids = np.sort(long.unique_id.unique())
meta = (long.groupby("unique_id", sort=True)
        .agg(client=("client", "first"), warehouse=("warehouse", "first"),
             product=("product", "first"), start=("history_start_week", "first"))
        .reindex(ids))
client_ids = meta.client.to_numpy()
warehouse_ids = meta.warehouse.to_numpy()
product_ids = meta["product"].to_numpy()
start_idx = np.searchsorted(weeks.values, meta.start.values)
sales = long.pivot(index="unique_id", columns="week", values="sales").reindex(index=ids, columns=weeks).fillna(0).to_numpy(float)
revenue = long.pivot(index="unique_id", columns="week", values="revenue").reindex(index=ids, columns=weeks).fillna(0).to_numpy(float)
N, H = len(ids), 13
assert N == 15053 and len(weeks) == 183

def blend(z):
    part = {"gbm": z["gbm"].astype(float), "C2": z["chronos2"].astype(float),
            "naive": z["naive"].astype(float), "tsb_a0.2": z["tsb"].astype(float)}
    pred = sum(float(w) * part[k] for k, w in weights["chung"].items())
    names = ("smooth", "erratic", "intermittent", "lumpy", "new")
    for code, name in enumerate(names):
        mask = z["group"] == code
        pred[mask] = sum(float(w) * part[k][mask] for k, w in weights["theo_nhom"][name].items())
    return pred

def history_groups(origin, c):
    cm = client_ids == c
    cols = np.arange(origin)
    available = cols[None, :] >= start_idx[cm, None]
    hist_sales = np.where(available, sales[cm, :origin], 0)
    ever = (hist_sales > 0).any(axis=1)
    first = np.argmax(hist_sales > 0, axis=1)
    age = origin - first
    recent_cols = np.arange(max(0, origin - 13), origin)
    recent = sales[cm][:, recent_cols]
    recent_available = recent_cols[None, :] >= start_idx[cm, None]
    active = ((recent > 0) & recent_available).any(axis=1)
    status = np.where(~ever, "no_prior_sale", np.where(active, "active", "dormant"))
    age_group = np.where(~ever, "no_prior_sale",
                         np.where(age < 26, "first_sale_lt26w",
                                  np.where(age < 52, "first_sale_26_51w", "first_sale_ge52w")))
    rcols = np.arange(max(0, origin - 13), origin)
    pcols = np.arange(max(0, origin - 26), max(0, origin - 13))
    rr = np.where(rcols[None, :] >= start_idx[cm, None], revenue[cm][:, rcols], 0).sum(axis=1)
    pr = np.where(pcols[None, :] >= start_idx[cm, None], revenue[cm][:, pcols], 0).sum(axis=1)
    growth = np.full(len(rr), "no_history", dtype=object)
    both = (rr > 0) & (pr > 0)
    ratio = np.divide(rr, pr, out=np.ones_like(rr), where=pr > 0) - 1
    growth[both & (ratio >= .20)] = "rising_ge20pct"
    growth[both & (ratio <= -.20)] = "falling_le20pct"
    growth[both & (ratio > -.20) & (ratio < .20)] = "stable"
    growth[(rr > 0) & (pr <= 0)] = "emerging_or_restart"
    growth[(rr <= 0) & (pr > 0)] = "recently_inactive"
    growth[(rr <= 0) & (pr <= 0)] = "no_demand_recent"
    return cm, status, age_group, growth

def windows_for(origin):
    result = {"all": list(range(H)), "H1": [0], "H2_4": list(range(1, 4)),
              "H5_9": list(range(4, 9)), "H10_13": list(range(9, 13))}
    by_q = defaultdict(list)
    for h in range(H):
        by_q[str(weeks[origin + h].to_period("Q"))].append(h)
    result.update({f"target_{q}": hs for q, hs in by_q.items()})
    return result

records = []
for split, origins in SPLITS.items():
    for origin in origins:
        # Load forecasts once per origin; helper receives the frozen arrays below.
        with np.load(BASELINE_DIR / f"o{origin}.npz") as z:
            pred = blend(z)
            actual = z["actual"].astype(float)
            valid = z["valid"]
        for c in CLIENTS:
            cm, status, age_group, growth = history_groups(origin, c)
            if c == 18:
                dimensions = [("warehouse", "177", warehouse_ids == 177),
                              ("warehouse", "not_177", warehouse_ids != 177),
                              ("activity", "active", status == "active"),
                              ("activity", "dormant", status == "dormant"),
                              ("activity", "no_prior_sale", status == "no_prior_sale")]
            elif c == 14:
                dimensions = []
            elif c == 21:
                dimensions = [("warehouse", "136", warehouse_ids == 136),
                              ("warehouse", "not_136", warehouse_ids != 136),
                              ("age_since_first_sale", "under_26w", age_group == "first_sale_lt26w"),
                              ("age_since_first_sale", "26_51w", age_group == "first_sale_26_51w"),
                              ("age_since_first_sale", "52w_plus", age_group == "first_sale_ge52w"),
                              ("age_since_first_sale", "no_prior_sale", age_group == "no_prior_sale"),
                              ("warehouse136_ex_top_products", "136_without_7572_11751",
                               (warehouse_ids == 136) & ~np.isin(product_ids, [7572, 11751]))]
            else:
                dimensions = [("growth", "rising_ge20pct", growth == "rising_ge20pct"),
                              ("growth", "stable", growth == "stable"),
                              ("growth", "falling_le20pct", growth == "falling_le20pct"),
                              ("growth", "emerging_or_restart", growth == "emerging_or_restart"),
                              ("growth", "recently_inactive", growth == "recently_inactive"),
                              ("warehouse", "58", warehouse_ids == 58),
                              ("warehouse", "56", warehouse_ids == 56),
                              ("warehouse", "not_58_or_56", ~np.isin(warehouse_ids, [58, 56]))]
            for window, hs in windows_for(origin).items():
                # Use the client-wide errors in the same origin and window as contribution denominators.
                client_pred = pred[cm][:, hs]
                client_actual = actual[cm][:, hs]
                client_valid = valid[cm][:, hs]
                total_abs_window = float(np.abs(client_pred[client_valid] - client_actual[client_valid]).sum())
                total_pred_window = float(client_pred[client_valid].sum())
                for dim, label, mask in [("all", "all", cm)] + dimensions:
                    if len(mask) == N:
                        rm = mask & cm
                    else:
                        rm = cm.copy()
                        rm[cm] = mask
                    for outcome in ((None, "zero", "positive") if c in (14, 5) else (None,)):
                        pu = pred[rm][:, hs]
                        yu = actual[rm][:, hs]
                        vu = valid[rm][:, hs]
                        use = vu.copy()
                        if outcome == "zero":
                            use &= yu <= 0
                        elif outcome == "positive":
                            use &= yu > 0
                        p, y = pu[use], yu[use]
                        actual_sum = float(y.sum())
                        abs_err = float(np.abs(p - y).sum())
                        signed_err = float((p - y).sum())
                        pred_sum = float(p.sum())
                        mae = abs_err / actual_sum * 100 if actual_sum > 0 else np.nan
                        bias = signed_err / actual_sum * 100 if actual_sum > 0 else np.nan
                        out_dim = ("outcome" if dim == "all" else f"{dim}_by_outcome") if outcome else dim
                        out_group = outcome if dim == "all" and outcome else label
                        records.append({"split": split, "origin": origin, "client": c,
                            "dimension": out_dim, "group": out_group,
                            "window": window, "n_cells": int(use.sum()),
                            "actual_revenue": actual_sum, "predicted_revenue": pred_sum,
                            "abs_error": abs_err, "signed_error": signed_err,
                            "mae": mae, "bias": bias,
                            "vn1": mae + abs(bias) if np.isfinite(mae) and np.isfinite(bias) else np.nan,
                            "abs_error_share_origin": abs_err / total_abs_window if total_abs_window else np.nan,
                            "forecast_share_origin": pred_sum / total_pred_window if total_pred_window else np.nan})

# Per-origin paired horizon profiles at the SAME target week and series.
pair_acc = {}
for split, origins in SPLITS.items():
    for origin in origins:
        with np.load(BASELINE_DIR / f"o{origin}.npz") as z:
            pred = blend(z)
            actual = z["actual"].astype(float)
            valid = z["valid"]
        for c in CLIENTS:
            cm = client_ids == c
            for h in range(H):
                target_idx = origin + h
                band = "short_H1_4" if h < 4 else "long_H10_13" if h >= 9 else "mid"
                if band == "mid":
                    continue
                key = (split, c, target_idx, band)
                if key not in pair_acc:
                    pair_acc[key] = [np.zeros(int(cm.sum())), np.zeros(int(cm.sum())), np.zeros(int(cm.sum())), 0]
                p, y, v = pred[cm, h], actual[cm, h], valid[cm, h]
                accum = pair_acc[key]
                accum[0][v] += p[v]
                accum[1][v] += y[v]
                accum[2][v] += 1
                accum[3] += 1

paired = []
for split in SPLITS:
    for c in CLIENTS:
        target_indices = sorted({k[2] for k in pair_acc if k[0] == split and k[1] == c})
        short_scores, long_scores = [], []
        for target_idx in target_indices:
            ks = (split, c, target_idx, "short_H1_4")
            kl = (split, c, target_idx, "long_H10_13")
            if ks not in pair_acc or kl not in pair_acc:
                continue
            ps, ys, cs, _ = pair_acc[ks]
            pl, yl, cl, _ = pair_acc[kl]
            matched = (cs > 0) & (cl > 0)
            if not matched.any():
                continue
            ys_mean = ys[matched] / cs[matched]
            yl_mean = yl[matched] / cl[matched]
            y = (ys_mean + yl_mean) / 2
            for pvec, target in ((ps[matched] / cs[matched], short_scores),
                                 (pl[matched] / cl[matched], long_scores)):
                err = pvec - y
                den = float(y.sum())
                mae = float(np.abs(err).sum() / den * 100) if den else np.nan
                bias = float(err.sum() / den * 100) if den else np.nan
                target.append({"target_week": weeks[target_idx], "mae": mae,
                               "bias": bias, "vn1": mae + abs(bias) if den else np.nan,
                               "n_series": int(matched.sum())})
        for band, vals in (("short_H1_4", short_scores), ("long_H10_13", long_scores)):
            if vals:
                paired.append({"split": split, "client": c, "band": band,
                               "target_weeks": len(vals), "mae": np.nanmean([v["mae"] for v in vals]),
                               "bias": np.nanmean([v["bias"] for v in vals]),
                               "vn1": np.nanmean([v["vn1"] for v in vals]),
                               "median_weekly_vn1": np.nanmedian([v["vn1"] for v in vals]),
                               "mean_matched_series": np.mean([v["n_series"] for v in vals])})

raw = pd.DataFrame(records)
raw.to_csv(OUT / "origin_slices.csv", index=False)
paired_df = pd.DataFrame(paired)
paired_df.to_csv(OUT / "matched_target_week_horizon.csv", index=False)

summary = (raw.groupby(["split", "client", "dimension", "group", "window"], dropna=False)
           .agg(origins=("origin", "nunique"), mean_mae=("mae", "mean"),
                mean_bias=("bias", "mean"), mean_vn1=("vn1", "mean"),
                median_vn1=("vn1", "median"), mean_abs_error_share=("abs_error_share_origin", "mean"),
                mean_forecast_share=("forecast_share_origin", "mean"),
                actual_revenue_sum=("actual_revenue", "sum"),
                predicted_revenue_sum=("predicted_revenue", "sum"),
                abs_error_sum=("abs_error", "sum"), signed_error_sum=("signed_error", "sum"))
           .reset_index())
summary.to_csv(OUT / "summary_slices.csv", index=False)

def show(dimension, groups, window="all"):
    print(f"\n{dimension.upper()} | {window} | MAE / bias / VN1; tỷ trọng lỗi/doanh thu/dự báo trên client")
    sub = summary[(summary.window == window) & (summary.dimension == dimension) & summary.group.isin(groups)]
    for split in SPLITS:
        print(f"  {split}:")
        for c in CLIENTS:
            rows = sub[(sub.split == split) & (sub.client == c)]
            if rows.empty:
                continue
            base = summary[(summary.split == split) & (summary.client == c) &
                           (summary.dimension == "all") & (summary.group == "all") &
                           (summary.window == window)]
            base_revenue = float(base.actual_revenue_sum.iloc[0]) if not base.empty else np.nan
            bits = []
            for r in rows.itertuples():
                mae = f"{r.mean_mae:.1f}%" if np.isfinite(r.mean_mae) else "N/A"
                bias = f"{r.mean_bias:+.1f}%" if np.isfinite(r.mean_bias) else "N/A"
                vn1 = f"{r.mean_vn1:.1f}%" if np.isfinite(r.mean_vn1) else "N/A"
                rev_share = r.actual_revenue_sum / base_revenue * 100 if base_revenue and np.isfinite(base_revenue) else np.nan
                bits.append(f"{r.group} MAE {mae} bias {bias} VN1 {vn1} "
                            f"(lỗi {r.mean_abs_error_share*100:.1f}%, doanh thu {rev_share:.1f}%, dự báo {r.mean_forecast_share*100:.1f}%)")
            print(f"    Client {c}: " + "; ".join(bits))

print("\nVN1 THEO QUÝ ĐÍCH")
qrows = summary[(summary.dimension == "all") & (summary.group == "all") & summary.window.str.startswith("target_")]
for split in SPLITS:
    print(f"  {split}:")
    for c in CLIENTS:
        cells = qrows[(qrows.split == split) & (qrows.client == c)]
        print(f"    Client {c}: " + "; ".join(
            f"{r.window.removeprefix('target_')} MAE {r.mean_mae:.1f}% / VN1 {r.mean_vn1:.1f}% ({int(r.origins)} mốc)"
            for r in cells.itertuples()))

print("KIỂM ĐỊNH GIẢ THUYẾT LỖI - DỰ BÁO ĐÓNG BĂNG, KHÔNG TRAIN")
print("Các tỷ lệ lỗi/VN1 là trung bình theo mốc; bias được giữ có dấu để thấy triệt tiêu.")
print("Các mốc chồng lấp, nên không diễn giải như các quan sát độc lập.")
for c in CLIENTS:
    for split in SPLITS:
        row = summary[(summary.client == c) & (summary.split == split) &
                      (summary.dimension == "all") & (summary.window == "all")]
        if not row.empty:
            r = row.iloc[0]
            print(f"Client {c}, {split}: MAE {r.mean_mae:.2f}%, bias {r.mean_bias:+.2f}%, VN1 {r.mean_vn1:.2f}% ({int(r.origins)} mốc)")

show("warehouse", ["177", "not_177"], "all")
show("warehouse", ["177", "not_177"], "H1")
show("warehouse", ["177", "not_177"], "H10_13")
show("activity", ["active", "dormant", "no_prior_sale"], "all")
show("outcome", ["all", "zero", "positive"], "all")
show("warehouse", ["136", "not_136"], "all")
show("warehouse136_ex_top_products", ["136_without_7572_11751"], "all")
show("age_since_first_sale", ["under_26w", "26_51w", "52w_plus", "no_prior_sale"], "all")
show("growth", ["rising_ge20pct", "stable", "falling_le20pct", "emerging_or_restart"], "all")
show("warehouse", ["58", "56", "not_58_or_56"], "all")

print("\nHORIZON SO SÁNH CÙNG TUẦN ĐÍCH VÀ CÙNG CHUỖI (H1-4 so với H10-13)")
for row in paired_df[paired_df.split.isin(["new_selection", "new_confirmation"])].itertuples():
    print(f"{row.split}, Client {row.client}, {row.band}: VN1 {row.vn1:.2f}%, "
          f"MAE {row.mae:.2f}%, bias {row.bias:+.2f}%, {row.target_weeks} tuần đích ghép")
print(f"\nCSV chi tiết: {OUT.relative_to(ROOT)}")
