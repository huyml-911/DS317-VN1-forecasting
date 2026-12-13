"""Tính thêm độ đo cho các dự báo đã tải về từ Kaggle (không cần chạy lại mô hình).

Đọc ket_qua_kaggle/ket_qua/Huy: vn1_long.csv (dựng lại naive, lịch sử, nhà bán hàng) và du_bao_*.parquet.
Mỗi độ đo tính trên từng kỳ 13 tuần, chỉ ô được tính điểm (không thuộc giai đoạn phẳng), rồi lấy trung bình 4 kỳ.
Ghi ket_qua_them.csv cạnh ket_qua.csv (mỗi mô hình một dòng).
"""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "ket_qua_kaggle", "ket_qua", "Huy")
H = 13
TEST_ORIGINS = [131, 144, 157, 170]

df = pd.read_csv(os.path.join(DIR, "vn1_long.csv"),
                 usecols=["client", "unique_id", "week", "revenue", "is_flat_period", "history_start_week"],
                 parse_dates=["week", "history_start_week"])
weeks = pd.DatetimeIndex(sorted(df["week"].unique()))
ids = np.sort(df["unique_id"].unique())
piv = lambda c: df.pivot(index="unique_id", columns="week", values=c).reindex(index=ids, columns=weeks)
R = piv("revenue").fillna(0.0).to_numpy()
F = piv("is_flat_period").fillna(False).to_numpy(dtype=bool)
first = df.groupby("unique_id").agg(client=("client", "first"), start=("history_start_week", "first")).loc[ids]
client = first["client"].to_numpy()
start = np.searchsorted(weeks.values, first["start"].values)
HIST = np.arange(len(weeks))[None, :] >= start[:, None]
Rh = np.where(HIST, R, 0.0)
del df


def naive(o):
    """Doanh thu tuần trước mốc, giữ nguyên 13 tuần; chuỗi chưa có lịch sử trước mốc dự báo 0."""
    return np.where((start < o)[:, None], np.repeat(Rh[:, o - 1][:, None], H, axis=1), 0.0)


def doc_du_bao(path):
    d = pd.read_parquet(path)
    out = {}
    for o in TEST_ORIGINS:
        x = d[d["moc"] == weeks[o]].pivot(index="unique_id", columns="h", values="du_bao")
        out[o] = x.reindex(index=ids, columns=range(1, H + 1)).fillna(0.0).to_numpy()
    return out


def thang_do(o):
    """Trung bình |R_t - R_{t-1}| và (R_t - R_{t-1})^2 trên lịch sử từ history_start_week đến trước mốc o."""
    m = HIST[:, 1:o] & HIST[:, :o - 1]
    d = R[:, 1:o] - R[:, :o - 1]
    n = m.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s1 = np.where(m, np.abs(d), 0).sum(axis=1) / n
        s2 = np.where(m, d ** 2, 0).sum(axis=1) / n
    return s1, s2, n


def gop(fc, a, m, keys):
    """Cộng dự báo và thực tế theo nhóm chuỗi (keys) x tuần, trả về MAE%, Bias%."""
    f = pd.DataFrame(np.where(m, fc, 0.0)).groupby(keys).sum().to_numpy()
    y = pd.DataFrame(np.where(m, a, 0.0)).groupby(keys).sum().to_numpy()
    return np.abs(f - y).sum() / y.sum() * 100, (f - y).sum() / y.sum() * 100


def mot_ky(fc, o):
    a, m = R[:, o:o + H], ~F[:, o:o + H]
    e = np.where(m, fc - a, 0.0)
    y = np.where(m, a, 0.0)
    mae_pct, bias_pct = np.abs(e).sum() / y.sum(), e.sum() / y.sum()

    s1, s2, n_hist = thang_do(o)
    k = m.sum(axis=1)
    co_o = k > 0                                         # chuỗi có ô được tính điểm trong kỳ
    ok = co_o & (n_hist > 0) & (s1 > 0)
    w = y.sum(axis=1)[ok]
    mase = np.abs(e[ok]).sum(axis=1) / k[ok] / s1[ok]
    rmsse = np.sqrt((e[ok] ** 2).sum(axis=1) / k[ok] / s2[ok])

    nbh_mae, nbh_bias = gop(fc, a, m, client)
    tong_mae, tong_bias = gop(fc, a, m, np.zeros(len(ids), dtype=int))
    return {
        "diem_vn1": (mae_pct + abs(bias_pct)) * 100,
        "mae_pct": mae_pct * 100,
        "bias_pct": bias_pct * 100,
        "rmse": np.sqrt((e[m] ** 2).mean()),
        "mase_trung_vi": np.median(mase),
        "mase_tb_theo_doanh_thu": np.average(mase, weights=w),
        "rmsse_trung_vi": np.median(rmsse),
        "rmsse_tb_theo_doanh_thu": np.average(rmsse, weights=w),
        "so_chuoi_tinh_mase": int(ok.sum()),
        "so_chuoi_bi_loai": int((co_o & ~ok).sum()),
        "mae_pct_muc_nha_ban_hang": nbh_mae,
        "bias_pct_muc_nha_ban_hang": nbh_bias,
        "mae_pct_muc_tong": tong_mae,
        "bias_pct_muc_tong": tong_bias,
    }


def main():
    forecasts = {"naive": {o: naive(o) for o in TEST_ORIGINS}}
    for name in ["bolt_small_zeroshot", "chronos2_zeroshot", "chronos2_tinhchinh", "chronos2_gia_zeroshot"]:
        p = os.path.join(DIR, f"du_bao_{name}.parquet")
        if os.path.exists(p):
            forecasts[name] = doc_du_bao(p)
    for p in sorted(glob.glob(os.path.join(DIR, "du_bao_*.parquet"))):
        name = os.path.basename(p)[len("du_bao_"):-len(".parquet")]
        forecasts.setdefault(name, doc_du_bao(p))

    rows = []
    for name, fcs in forecasts.items():
        per = pd.DataFrame([mot_ky(fcs[o], o) for o in TEST_ORIGINS])
        row = {"mo_hinh": name, **per.mean().to_dict()}
        row["so_chuoi_tinh_mase"] = int(per["so_chuoi_tinh_mase"].mean())
        row["so_chuoi_bi_loai"] = int(per["so_chuoi_bi_loai"].mean())
        rows.append(row)
    bang = pd.DataFrame(rows).round(3)
    out = os.path.join(DIR, "ket_qua_them.csv")
    bang.to_csv(out, index=False)
    pd.set_option("display.width", 300)
    print(bang.to_string(index=False))
    print("Số chuỗi bị loại khỏi MASE/RMSSE theo từng kỳ (naive):",
          [mot_ky(forecasts["naive"][o], o)["so_chuoi_bi_loai"] for o in TEST_ORIGINS])
    print("Đã ghi", out)


if __name__ == "__main__":
    main()
