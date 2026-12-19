"""Quy đổi sai số dự báo ra chi phí cho nhà bán hàng.

Chạy:  python scripts/14_chi_phi.py      (vài giây; cần 06, 07 đã chạy)
Ghi:   reports/chi_phi/results.json, fig01_chi_phi.png, fig02_he_so_nhan.png

Mô hình chi phí (tham số đặt trước, có bảng độ nhạy):
  Nhà bán hàng nhập hàng cho cả quý theo tổng dự báo 13 tuần của từng chuỗi.
  Dư  = max(dự báo quý - thực tế quý, 0)  -> hàng tồn cuối quý. Chi phí = dư × tỷ lệ giá vốn g × (chi phí giữ hàng một quý h + rủi ro giảm giá / hư hỏng d)
  Thiếu = max(thực tế quý - dự báo quý, 0) -> hết hàng, mất lãi gộp. Chi phí = thiếu × biên lãi gộp m
  Mặc định: m = 30%, g = 1 - m = 70%, h = 25%/năm / 4 = 6,25%/quý, d = 5%.  => c_du = 0,7 × 0,1125 = 7,9% ; c_thieu = 30% (theo đơn vị doanh thu)
  Mọi số tiền tính theo đơn vị tiền của dữ liệu (không rõ loại tiền), kèm tỷ lệ trên doanh thu thực tế.
Liên hệ với điểm VN1 (ở cấp tổng quý của chuỗi): dư = (MAE + Bias)/2, thiếu = (MAE - Bias)/2 nên
  chi phí = MAE × (c_thieu + c_du)/2 + Bias × (c_du - c_thieu)/2.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "chi_phi")
M, H_Q, D_OBS = 0.30, 0.25 / 4, 0.05


def unit_costs(m=M, h=H_Q, d=D_OBS):
    return (1 - m) * (h + d), m          # c_du, c_thieu trên mỗi đơn vị doanh thu


def cost(blk, col, c_over, c_under):
    over = (blk[col] - blk["a"]).clip(lower=0)
    under = (blk["a"] - blk[col]).clip(lower=0)
    return {"du": float(over.sum()), "thieu": float(under.sum()), "chi_phi_du": float(over.sum() * c_over),
            "chi_phi_thieu": float(under.sum() * c_under), "tong": float(over.sum() * c_over + under.sum() * c_under),
            "ty_le_doanh_thu": float((over.sum() * c_over + under.sum() * c_under) / blk["a"].sum())}


def main():
    os.makedirs(OUT, exist_ok=True)
    v2 = pd.read_parquet(os.path.join(ROOT, "reports", "forecast_v2", "forecasts_test_v2.parquet"))
    v1 = pd.read_parquet(os.path.join(ROOT, "reports", "forecast", "forecasts_test.parquet"), columns=["unique_id", "origin", "week", "naive", "chon_tu_do"])
    long = pd.read_parquet(os.path.join(ROOT, "clean", "vn1_long.parquet"), columns=["unique_id", "week", "is_flat_period"])
    df = v2.merge(v1, on=["unique_id", "origin", "week"]).merge(long, on=["unique_id", "week"], how="left")
    df = df[~df["is_flat_period"].fillna(False).astype(bool)]
    blk = df.groupby(["unique_id", "origin"]).agg(v2=("forecast", "sum"), naive=("naive", "sum"), v1=("chon_tu_do", "sum"),
                                                  a=("actual", "sum"), group=("group", "first")).reset_index()
    c_over, c_under = unit_costs()
    models = {"v2": "Bản cuối (trộn theo nhóm)", "naive": "Naive", "v1": "Bản đầu"}
    res = {"params": {"bien_lai_gop_m": M, "giu_hang_moi_quy_h": H_Q, "rui_ro_ton_d": D_OBS, "c_du": c_over, "c_thieu": c_under,
                      "ty_so_toi_han": c_under / (c_under + c_over)}}
    res["tong_4_quy"] = {k: cost(blk, k, c_over, c_under) for k in models}
    res["doanh_thu_thuc_te_4_quy"] = float(blk["a"].sum())
    res["theo_quy"] = {str(o.date()): {k: cost(d, k, c_over, c_under) for k in models} | {"doanh_thu": float(d["a"].sum())}
                       for o, d in blk.groupby("origin")}
    res["theo_nhom"] = {g: {k: cost(d, k, c_over, c_under) for k in ("v2", "naive")} | {"doanh_thu": float(d["a"].sum())}
                        for g, d in blk.groupby("group") if d["a"].sum() > 0}
    tv2, tnv = res["tong_4_quy"]["v2"]["tong"], res["tong_4_quy"]["naive"]["tong"]
    res["tiet_kiem_so_voi_naive"] = {"tien": tnv - tv2, "pct": (tnv - tv2) / tnv, "moi_quy": (tnv - tv2) / 4}
    # kiểm tra công thức liên hệ với MAE / Bias ở cấp tổng quý
    mae = (blk["v2"] - blk["a"]).abs().sum(); bias = (blk["v2"] - blk["a"]).sum()
    res["cong_thuc_vn1"] = {"mae_quy": float(mae / blk["a"].sum()), "bias_quy": float(bias / blk["a"].sum()),
                            "chi_phi_theo_cong_thuc": float(mae * (c_under + c_over) / 2 + bias * (c_over - c_under) / 2),
                            "chi_phi_truc_tiep": tv2, "tien_moi_1_diem_mae": float(blk["a"].sum() / 4 * 0.01 * (c_under + c_over) / 2),
                            "tien_moi_1_diem_bias": float(blk["a"].sum() / 4 * 0.01 * (c_over - c_under) / 2)}
    # ở cấp tuần (nếu nhập hàng hằng tuần): sai số từng tuần đều thành chi phí
    wk = df.assign(over=(df["forecast"] - df["actual"]).clip(lower=0), under=(df["actual"] - df["forecast"]).clip(lower=0))
    res["neu_nhap_hang_tuan"] = {"tong": float(wk["over"].sum() * c_over + wk["under"].sum() * c_under),
                                 "ty_le_doanh_thu": float((wk["over"].sum() * c_over + wk["under"].sum() * c_under) / wk["actual"].sum())}
    # độ nhạy theo tham số
    sens = []
    for m in (0.15, 0.30, 0.45):
        for h_year in (0.15, 0.25, 0.35):
            for d in (0.0, 0.05, 0.15):
                co, cu = unit_costs(m, h_year / 4, d)
                a, b = cost(blk, "v2", co, cu)["tong"], cost(blk, "naive", co, cu)["tong"]
                sens.append({"m": m, "h_nam": h_year, "d": d, "c_du": co, "c_thieu": cu, "v2_pct": a / blk["a"].sum(),
                             "naive_pct": b / blk["a"].sum(), "tiet_kiem_pct": (b - a) / b})
    res["do_nhay"] = sens
    res["do_nhay_tom_tat"] = {"tiet_kiem_min": float(min(s["tiet_kiem_pct"] for s in sens)), "tiet_kiem_max": float(max(s["tiet_kiem_pct"] for s in sens))}
    # hệ số nhân tối ưu: chọn trên 2 quý đầu 2023, kiểm trên 2 quý sau
    origins = sorted(blk["origin"].unique())
    ks = np.round(np.arange(0.7, 1.61, 0.05), 2)
    curve = {}
    for part, os_ in (("chon", origins[:2]), ("kiem", origins[2:]), ("ca_nam", origins)):
        d = blk[blk["origin"].isin(os_)]
        curve[part] = [cost(d.assign(s=d["v2"] * k), "s", c_over, c_under)["ty_le_doanh_thu"] for k in ks]
    k_star = float(ks[int(np.argmin(curve["chon"]))])
    d_test = blk[blk["origin"].isin(origins[2:])]
    res["he_so_nhan"] = {"ks": ks.tolist(), "curve": curve, "k_chon_tren_Q1_Q2": k_star,
                         "Q3_Q4_k1": cost(d_test, "v2", c_over, c_under)["ty_le_doanh_thu"],
                         "Q3_Q4_k_star": cost(d_test.assign(s=d_test["v2"] * k_star), "s", c_over, c_under)["ty_le_doanh_thu"],
                         "vn1_Q3_Q4_k1": None, "k_toi_uu_ca_nam": float(ks[int(np.argmin(curve["ca_nam"]))])}
    # điểm VN1 khi nhân hệ số (cho thấy mục tiêu chi phí và mục tiêu điểm VN1 kéo về hai phía)
    def vn1(d, col):
        out = []
        for o, q in d.groupby("origin"):
            e = q[col] - q["actual"]
            out.append((e.abs().sum() + abs(e.sum())) / q["actual"].sum())
        return float(np.mean(out))
    dt = df[df["origin"].isin(origins[2:])]
    res["he_so_nhan"]["vn1_Q3_Q4_k1"] = vn1(dt, "forecast")
    res["he_so_nhan"]["vn1_Q3_Q4_k_star"] = vn1(dt.assign(f2=dt["forecast"] * k_star), "f2")

    # hình
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    q = res["theo_quy"]
    x = np.arange(len(q))
    for i, (k, c) in enumerate((("v2", "#c44e52"), ("naive", "#4c72b0"), ("v1", "#8c8c8c"))):
        du = [q[o][k]["chi_phi_du"] / q[o]["doanh_thu"] * 100 for o in q]
        th = [q[o][k]["chi_phi_thieu"] / q[o]["doanh_thu"] * 100 for o in q]
        ax[0].bar(x + (i - 1) * 0.27, th, 0.27, color=c, label=f"{models[k]}: mất lãi do thiếu")
        ax[0].bar(x + (i - 1) * 0.27, du, 0.27, bottom=th, color=c, alpha=0.45, hatch="//", label=f"{models[k]}: giữ hàng dư")
    ax[0].set_xticks(x, [f"quý từ {o}" for o in q], fontsize=8); ax[0].set_ylabel("% doanh thu thực tế của quý")
    ax[0].set_title("Chi phí sai số quy ra tiền, theo quý 2023"); ax[0].legend(fontsize=6.5, ncol=2)
    ax[1].plot(ks, np.array(curve["chon"]) * 100, "o-", label="Q1–Q2 2023 (dùng để chọn)")
    ax[1].plot(ks, np.array(curve["kiem"]) * 100, "s-", label="Q3–Q4 2023 (kiểm tra)")
    ax[1].axvline(1, color="k", lw=0.6); ax[1].axvline(k_star, color="#c44e52", ls="--", lw=0.8)
    ax[1].set_xlabel("Hệ số nhân dự báo"); ax[1].set_ylabel("Chi phí, % doanh thu"); ax[1].legend(fontsize=8)
    ax[1].set_title(f"Nhân dự báo lên bao nhiêu thì rẻ nhất? (chọn k = {k_star:.2f})")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig01_chi_phi.png"), dpi=130); plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: res[k] for k in res if k not in ("do_nhay", "theo_quy")}, ensure_ascii=False, indent=1, default=float)[:5000])


if __name__ == "__main__":
    main()
