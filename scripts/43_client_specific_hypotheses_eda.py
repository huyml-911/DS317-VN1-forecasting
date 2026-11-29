"""Read-only deep EDA for high-error VN1 clients; print findings in Vietnamese."""
from __future__ import annotations

import json
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
CLIENTS = (18, 14, 21, 5)
SOURCE = ROOT / "kaggle_top_contributor_calibration/pulled/top-contributor-calibration-src/mounted-source-repacked.zip"
BASE = ROOT / "kaggle_final_baseline/pulled/baseline_tron_nhom/du_bao"
BASELINE_RESULTS = ROOT / "kaggle_final_baseline/pulled/baseline_tron_nhom/results.json"
OUT = ROOT / "reports/client_hypotheses_eda"
OUT.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(SOURCE) as archive:
    long = pd.read_parquet(BytesIO(archive.read("clean/vn1_long.parquet")))
    weights = json.loads(archive.read("mo_hinh/trong_so_tron.json"))
CONFIRM = tuple(json.loads(BASELINE_RESULTS.read_text(encoding="utf-8"))["origins"]["new_confirmation"])
assert len(CONFIRM) == 22

weeks = pd.DatetimeIndex(sorted(long.week.unique()))
ids = np.sort(long.unique_id.unique())
meta = (long.groupby("unique_id", sort=True)
        .agg(client=("client", "first"), warehouse=("warehouse", "first"),
             product=("product", "first"), start=("history_start_week", "first"))
        .reindex(ids))
assert np.array_equal(meta.index.to_numpy(), ids)
client = meta.client.to_numpy()
start_idx = np.searchsorted(weeks.values, meta.start.values)
sales = long.pivot(index="unique_id", columns="week", values="sales").reindex(index=ids, columns=weeks).fillna(0).to_numpy(float)
revenue = long.pivot(index="unique_id", columns="week", values="revenue").reindex(index=ids, columns=weeks).fillna(0).to_numpy(float)
price = long.pivot(index="unique_id", columns="week", values="price").reindex(index=ids, columns=weeks).to_numpy(float)
flat = long.pivot(index="unique_id", columns="week", values="is_flat_period").reindex(index=ids, columns=weeks).fillna(False).to_numpy(bool)
spike = long.pivot(index="unique_id", columns="week", values="is_spike").reindex(index=ids, columns=weeks).fillna(False).to_numpy(bool)

groups = ("smooth", "erratic", "intermittent", "lumpy", "new")
def final_blend(z):
    parts = {"gbm": z["gbm"].astype(float), "C2": z["chronos2"].astype(float),
             "naive": z["naive"].astype(float), "tsb_a0.2": z["tsb"].astype(float)}
    out = sum(float(w) * parts[k] for k, w in weights["chung"].items())
    for code, name in enumerate(groups):
        mask = z["group"] == code
        ws = weights["theo_nhom"][name]
        out[mask] = sum(float(w) * parts[k][mask] for k, w in ws.items())
    return out

def score(pred, actual, use):
    den = actual[use].sum()
    if den <= 0:
        return np.nan, np.nan, np.nan
    err = pred[use] - actual[use]
    mae = np.abs(err).sum() / den * 100
    bias = err.sum() / den * 100
    return mae, bias, mae + abs(bias)

hist_rows, quarter_rows, horizon_rows = [], [], []
profile_rows = []
for o in CONFIRM:
    z = np.load(BASE / f"o{o}.npz")
    pred = final_blend(z)
    actual = z["actual"].astype(float)
    valid = z["valid"]
    for c in CLIENTS:
        cm = client == c
        # All historical summaries use weeks strictly before the origin.
        for lookback in (13, 26, 52):
            lo = max(0, o - lookback)
            cols = np.arange(lo, o)
            observed = cols[None, :] >= start_idx[cm, None]
            q = sales[cm][:, cols]
            r = revenue[cm][:, cols]
            total = np.where(observed, q, np.nan)
            denom = np.isfinite(total).sum()
            zero_rate = np.nansum(total == 0) / denom * 100 if denom else np.nan
            active = np.nansum(np.where(observed, q, 0), axis=1) > 0
            all_series_count = int(cm.sum())
            current_revenue = np.nansum(np.where(observed, r, 0))
            hist_rows.append({"origin": o, "client": c, "lookback": lookback,
                              "zero_rate": zero_rate, "active_share": active.mean() * 100,
                              "history_revenue": current_revenue,
                              "series_count": all_series_count})
        recent = slice(max(0, o - 13), o)
        prev = slice(max(0, o - 26), max(0, o - 13))
        recent_revenue = np.where(np.arange(max(0, o - 13), o)[None, :] >= start_idx[cm, None], revenue[cm, recent], 0).sum()
        prior_revenue = np.where(np.arange(max(0, o - 26), max(0, o - 13))[None, :] >= start_idx[cm, None], revenue[cm, prev], 0).sum()
        recent_price = price[cm, recent]
        prev_price = price[cm, prev]
        recent_sales = sales[cm, recent]
        prev_sales = sales[cm, prev]
        recent_price_median = np.nanmedian(np.where((recent_sales > 0) & np.isfinite(recent_price), recent_price, np.nan))
        prev_price_median = np.nanmedian(np.where((prev_sales > 0) & np.isfinite(prev_price), prev_price, np.nan))
        q13 = sales[cm, recent]
        observed13 = np.arange(max(0, o - 13), o)[None, :] >= start_idx[cm, None]
        ever_sold = (sales[cm, :o] > 0).any(axis=1)
        currently_selling = ((q13 > 0) & observed13).any(axis=1)
        age = o - start_idx[cm]
        profile_rows.append({"origin": o, "client": c, "series": int(cm.sum()),
                             "active13_pct": currently_selling.mean() * 100,
                             "dormant_pct": (ever_sold & ~currently_selling).mean() * 100,
                             "age_lt26_pct": (age < 26).mean() * 100,
                             "revenue_13w_change_pct": (recent_revenue / prior_revenue - 1) * 100 if prior_revenue else np.nan,
                             "median_price_change_pct": (recent_price_median / prev_price_median - 1) * 100 if prev_price_median else np.nan,
                             "spike_share_13w_pct": spike[cm, recent].sum() / max(1, observed13.sum()) * 100,
                             "flat_share_13w_pct": flat[cm, recent].sum() / max(1, observed13.sum()) * 100})

        # Pair-wise forecast score at each horizon for the same client and origin.
        zero_rows = []
        for h in range(13):
            target = weeks[o + h]
            use = valid[cm, h]
            mae, bias, vn1 = score(pred[cm, h], actual[cm, h], use)
            y = actual[cm, h][use]
            p = pred[cm, h][use]
            zero_rows.append({"actual_zero_pct": (y == 0).mean() * 100 if len(y) else np.nan,
                              "forecast_to_actual_zero_pct": p[y == 0].sum() / max(p.sum(), 1e-12) * 100 if len(y) else np.nan,
                              "forecast_actual_ratio": p.sum() / max(y.sum(), 1e-12) if len(y) else np.nan})
            horizon_rows.append({"origin": o, "client": c, "horizon": h + 1,
                                 "target_week": target, "quarter": str(target.to_period("Q")),
                                 "mae": mae, "bias": bias, "vn1": vn1})
        profile_rows[-1].update({
            "target_zero_pct": np.nanmean([r["actual_zero_pct"] for r in zero_rows]),
            "forecast_share_on_zero_pct": np.nanmean([r["forecast_to_actual_zero_pct"] for r in zero_rows]),
            "forecast_to_actual_total_ratio": np.nanmean([r["forecast_actual_ratio"] for r in zero_rows]),
        })
        for quarter in sorted({str(weeks[o + h].to_period("Q")) for h in range(13)}):
            hs = [h for h in range(13) if str(weeks[o + h].to_period("Q")) == quarter]
            use = valid[cm][:, hs]
            mae, bias, vn1 = score(pred[cm][:, hs], actual[cm][:, hs], use)
            quarter_rows.append({"origin": o, "client": c, "quarter": quarter,
                                 "horizons": len(hs), "mae": mae, "bias": bias, "vn1": vn1})

hist_df = pd.DataFrame(hist_rows)
profile_df = pd.DataFrame(profile_rows)
quarter_df = pd.DataFrame(quarter_rows)
horizon_df = pd.DataFrame(horizon_rows)
for name, frame in (("history_by_origin.csv", hist_df), ("profile_by_origin.csv", profile_df),
                    ("quarter_by_origin.csv", quarter_df), ("horizon_by_origin.csv", horizon_df)):
    frame.to_csv(OUT / name, index=False)

print("EDA SÂU THEO CLIENT - CHỈ DÙNG LỊCH SỬ TRƯỚC MỐC VÀ DỰ BÁO ĐÃ LƯU")
print("Các chỉ số lịch sử được tính tại 22 mốc xác nhận; không huấn luyện hoặc đổi mô hình.")
print("Client | số chuỗi | đang bán 13 tuần | ngủ đông | tuổi <26 tuần | đổi doanh thu 13w")
for c, rows in profile_df.groupby("client"):
    print(f"{c:>6} | {rows.series.mean():.0f} | {rows.active13_pct.mean():.1f}% | "
          f"{rows.dormant_pct.mean():.1f}% | {rows.age_lt26_pct.mean():.1f}% | "
          f"{rows.revenue_13w_change_pct.mean():+.1f}%")
print("\nPHÂN BIỆT SAI SỐ Ở Ô THỰC TẾ BẰNG 0")
print("Client | tỷ lệ ô đích bằng 0 | dự báo rơi vào ô 0 | tổng dự báo / thực tế")
for c, rows in profile_df.groupby("client"):
    print(f"{c:>6} | {rows.target_zero_pct.mean():.1f}% | "
          f"{rows.forecast_share_on_zero_pct.mean():.1f}% | "
          f"{rows.forecast_to_actual_total_ratio.mean():.2f}x")

print("\nQUÝ ĐÍCH - MAE / VN1 (trung bình trên các mốc đóng góp)")
for (c, q), rows in quarter_df.groupby(["client", "quarter"], sort=True):
    print(f"Client {c}, {q}: MAE {rows.mae.mean():.2f}%, VN1 {rows.vn1.mean():.2f}%, "
          f"{len(rows)} mốc; trung bình {rows.horizons.mean():.1f} tuần/mốc")

print("\nHORIZON - CÙNG CÁC MỐC XÁC NHẬN")
for c, rows in horizon_df.groupby("client"):
    h = rows.groupby("horizon").vn1.mean()
    print(f"Client {c}: H1 {h.iloc[0]:.2f}% -> H13 {h.iloc[-1]:.2f}%; "
          f"độ dốc +{h.iloc[-1]-h.iloc[0]:.2f} điểm")

fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
for ax, c in zip(axes.flat, CLIENTS):
    q = horizon_df[horizon_df.client == c].groupby("horizon").vn1.agg(["mean", "std"])
    ax.plot(q.index, q["mean"], marker="o", color="#176B87")
    ax.fill_between(q.index, q["mean"] - q["std"], q["mean"] + q["std"], color="#176B87", alpha=.15)
    ax.axhline(q["mean"].iloc[0], linestyle="--", color="#A65E2E", linewidth=1)
    ax.set_title(f"Client {c}: VN1 by horizon")
    ax.set_ylabel("VN1 (%)")
    ax.grid(alpha=.2)
axes[-1, 0].set_xlabel("Forecast horizon (weeks)")
axes[-1, 1].set_xlabel("Forecast horizon (weeks)")
fig.suptitle("Client-specific forecast error profile, confirmation origins", fontsize=14)
fig.tight_layout()
fig.savefig(OUT / "horizon_profiles.png", dpi=160)
print(f"\nĐã lưu bảng CSV và biểu đồ tại: {OUT.relative_to(ROOT)}")
