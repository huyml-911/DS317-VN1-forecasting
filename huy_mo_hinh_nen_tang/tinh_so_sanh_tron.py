"""So sánh mô hình trộn v2 của nhóm (reports/forecast_v2/forecasts_test_v2.parquet) với Chronos-2 zero-shot.

Dùng đúng cách tính của tinh_them_do_do.py. Thêm một bản trung bình 50/50 cố định của hai mô hình,
chỉ để minh họa (trọng số không chọn trên tập kiểm tra hay xác thực).
Ghi ket_qua_so_sanh_tron.csv cạnh ket_qua_them.csv.
"""
import os

import numpy as np
import pandas as pd

import tinh_them_do_do as t

V2 = os.path.join(t.HERE, "..", "reports", "forecast_v2", "forecasts_test_v2.parquet")

v2 = pd.read_parquet(V2)
assert len(v2) == len(t.ids) * t.H * len(t.TEST_ORIGINS), "số ô của file v2 khác"
assert set(v2["unique_id"]) == set(t.ids), "danh sách chuỗi khác"
assert sorted(v2["origin"].unique()) == [t.weeks[o] for o in t.TEST_ORIGINS], "các mốc khác"

tron, nhom = {}, {}
for o in t.TEST_ORIGINS:
    x = v2[v2["origin"] == t.weeks[o]]
    tron[o] = x.pivot(index="unique_id", columns="h", values="forecast").reindex(
        index=t.ids, columns=range(1, t.H + 1)).to_numpy()
    thuc = x.pivot(index="unique_id", columns="h", values="actual").reindex(
        index=t.ids, columns=range(1, t.H + 1)).to_numpy()
    assert not np.isnan(tron[o]).any()
    assert np.allclose(thuc, t.R[:, o:o + t.H]), "thực tế trong file v2 lệch với vn1_long.csv"
    nhom[o] = x.groupby("unique_id")["group"].first().reindex(t.ids).to_numpy()

c2 = t.doc_du_bao(os.path.join(t.DIR, "du_bao_chronos2_zeroshot.parquet"))
forecasts = {
    "v2_tron_cua_nhom": tron,
    "chronos2_zeroshot": c2,
    "tb_50_50_minh_hoa": {o: 0.5 * tron[o] + 0.5 * c2[o] for o in t.TEST_ORIGINS},
}


def diem_gop(fc, o, keys):
    """Điểm kiểu VN1 (MAE% + |Bias%|) sau khi cộng theo nhóm chuỗi x tuần."""
    a, m = t.R[:, o:o + t.H], ~t.F[:, o:o + t.H]
    mae, bias = t.gop(fc, a, m, keys)
    return mae + abs(bias)


def diem_nhom(fc, o, mask):
    a, m = t.R[:, o:o + t.H], ~t.F[:, o:o + t.H] & mask[:, None]
    e = np.where(m, fc - a, 0.0)
    y = np.where(m, a, 0.0).sum()
    return (np.abs(e).sum() + abs(e.sum())) / y * 100


GROUPS = ["smooth", "erratic", "intermittent", "lumpy", "new"]
rows = []
for name, fcs in forecasts.items():
    per = pd.DataFrame([t.mot_ky(fcs[o], o) for o in t.TEST_ORIGINS])
    row = {"mo_hinh": name}
    row["diem_vn1"] = per["diem_vn1"].mean()
    for o, v in zip(t.TEST_ORIGINS, per["diem_vn1"]):
        row[f"diem_{t.weeks[o].date()}"] = v
    row["mae_pct"] = per["mae_pct"].mean()
    row["bias_pct"] = per["bias_pct"].mean()
    row["tb_abs_bias_pct"] = per["bias_pct"].abs().mean()
    for c in ["rmse", "mase_trung_vi", "mase_tb_theo_doanh_thu", "rmsse_trung_vi", "rmsse_tb_theo_doanh_thu",
              "mae_pct_muc_nha_ban_hang", "mae_pct_muc_tong"]:
        row[c] = per[c].mean()
    row["diem_vn1_muc_nha_ban_hang"] = np.mean([diem_gop(fcs[o], o, t.client) for o in t.TEST_ORIGINS])
    row["diem_vn1_muc_tong"] = np.mean([diem_gop(fcs[o], o, np.zeros(len(t.ids), dtype=int)) for o in t.TEST_ORIGINS])
    for g in GROUPS:
        row[f"diem_vn1_{g}"] = np.mean([diem_nhom(fcs[o], o, nhom[o] == g) for o in t.TEST_ORIGINS])
    rows.append(row)

bang = pd.DataFrame(rows).round(3)
out = os.path.join(t.DIR, "ket_qua_so_sanh_tron.csv")
bang.to_csv(out, index=False)
pd.set_option("display.width", 300)
print(bang.T.to_string())
print("Nhóm có trong file v2:", sorted(set(np.concatenate(list(nhom.values())))))
print("Đã ghi", out)
