"""Kịch bản A3: đo chất lượng điền khuyết giá bằng cách che và điền lại.

Ý tưởng: giá thật chỉ biết ở tuần có bán. Che ngẫu nhiên một phần các giá đã biết,
điền lại bằng từng cách, rồi so với giá thật vừa che. Cách nào điền sát giá thật hơn
thì tốt hơn. Sai số được tính cả trên giá và trên doanh thu (doanh thu = số lượng x giá),
để cùng thang với điểm VN1.

Chạy:  python kich_ban/a3_che_va_dien.py --du-lieu clean/vn1_long.parquet --ra ket_qua_kich_ban/A3
Thời gian: khoảng 1 đến 2 phút trên CPU.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

CACH_DIEN = {
    # tên: (mô tả, có dùng thông tin tương lai không)
    "dien_toi": ("Điền tới: giá gần nhất trước đó", False),
    "dien_toi_lui": ("Điền tới rồi lui (cách đang dùng)", True),
    "dien_lui": ("Điền lui: giá gần nhất sau đó", True),
    "noi_suy": ("Nội suy tuyến tính giữa giá trước và sau", True),
    "trung_vi_qua_khu": ("Trung vị các giá đã biết trước đó của chuỗi", False),
    "cung_sp_cung_tuan": ("Trung vị giá cùng sản phẩm ở kho khác cùng tuần, thiếu thì điền tới", False),
}


def dien(df, p_obs, cach):
    g = df["unique_id"].values
    s = pd.Series(p_obs, index=df.index)
    by = s.groupby(g, sort=False)
    if cach == "dien_toi":
        return by.ffill().values
    if cach == "dien_lui":
        return by.bfill().values
    if cach == "dien_toi_lui":
        f = by.ffill()
        return f.fillna(by.bfill()).values
    if cach == "noi_suy":
        t = df["t"].values.astype(float)
        tk = pd.Series(np.where(np.isnan(p_obs), np.nan, t), index=df.index).groupby(g, sort=False)
        t_prev, t_next = tk.ffill().values, tk.bfill().values
        p_prev, p_next = by.ffill().values, by.bfill().values
        both = ~np.isnan(p_prev) & ~np.isnan(p_next) & (t_next > t_prev)
        out = np.where(np.isnan(p_prev), p_next, p_prev)
        w = np.zeros_like(t)
        w[both] = (t[both] - t_prev[both]) / (t_next[both] - t_prev[both])
        out[both] = p_prev[both] + (p_next[both] - p_prev[both]) * w[both]
        return out
    if cach == "trung_vi_qua_khu":
        return by.transform(lambda x: x.expanding().median()).values
    if cach == "cung_sp_cung_tuan":
        key = [df["client"].values, df["product"].values, df["t"].values]
        m = pd.Series(p_obs, index=df.index).groupby(key, sort=False).transform("median").values
        return np.where(np.isnan(m), by.ffill().values, m)
    raise ValueError(cach)


def do(true_p, fill_p, qty):
    ok = ~np.isnan(fill_p)
    t, f, q = true_p[ok], fill_p[ok], qty[ok]
    rev = (q * t).sum()
    return {
        "ty_le_dien_duoc": ok.mean(),
        "mae_pct_gia": np.abs(f - t).sum() / t.sum() * 100,
        "trong_5pct": (np.abs(f - t) / t <= 0.05).mean() * 100,
        "mae_pct_doanh_thu": (q * np.abs(f - t)).sum() / rev * 100,
        "bias_pct_doanh_thu": (q * (f - t)).sum() / rev * 100,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--du-lieu", default="clean/vn1_long.parquet")
    ap.add_argument("--ra", default="ket_qua_kich_ban/A3")
    ap.add_argument("--ty-le", type=float, default=0.10, help="tỷ lệ giá đã biết bị che")
    ap.add_argument("--lan", type=int, default=5, help="số lần che lại với hạt giống khác nhau")
    a = ap.parse_args()
    os.makedirs(a.ra, exist_ok=True)
    t0 = time.time()

    df = pd.read_parquet(a.du_lieu, columns=["client", "product", "unique_id", "week", "sales", "price_raw"])
    df = df.sort_values(["unique_id", "week"]).reset_index(drop=True)
    df["t"] = ((df["week"] - df["week"].min()).dt.days // 7).astype(int)
    known = (df["sales"].values > 0) & (df["price_raw"].values > 0)
    p_true = np.where(known, df["price_raw"].values, np.nan)
    qty = df["sales"].values.astype(float)
    idx_known = np.flatnonzero(known)

    rows = []
    for lan in range(a.lan):
        rng = np.random.default_rng(lan)
        che = rng.choice(idx_known, size=int(round(a.ty_le * len(idx_known))), replace=False)
        p_obs = p_true.copy()
        p_obs[che] = np.nan
        fills = {c: dien(df, p_obs, c)[che] for c in CACH_DIEN}
        chung = np.logical_and.reduce([~np.isnan(v) for v in fills.values()])     # ô mà mọi cách đều điền được
        for c, v in fills.items():
            r = {"lan": lan, "cach": c}
            r.update(do(p_true[che], v, qty[che]))
            r["mae_pct_doanh_thu_o_chung"] = do(p_true[che][chung], v[chung], qty[che][chung])["mae_pct_doanh_thu"]
            rows.append(r)
        print(f"lần {lan + 1}/{a.lan}: che {len(che):,} ô, {time.time() - t0:.0f} giây", flush=True)

    kq = pd.DataFrame(rows)
    kq.to_csv(os.path.join(a.ra, "a3_tung_lan.csv"), index=False)
    cols = ["ty_le_dien_duoc", "mae_pct_gia", "trong_5pct", "mae_pct_doanh_thu", "bias_pct_doanh_thu", "mae_pct_doanh_thu_o_chung"]
    tb = kq.groupby("cach", sort=False)[cols].agg(["mean", "std"])
    tom = pd.DataFrame({"cach": list(CACH_DIEN),
                        "mo_ta": [v[0] for v in CACH_DIEN.values()],
                        "dung_tuong_lai": ["có" if v[1] else "không" for v in CACH_DIEN.values()]})
    for c in cols:
        tom[c] = tom["cach"].map(tb[(c, "mean")])
        tom[c + "_sd"] = tom["cach"].map(tb[(c, "std")])
    tom["ty_le_dien_duoc"] *= 100
    tom.to_csv(os.path.join(a.ra, "a3_tong_hop.csv"), index=False)

    meta = {"so_o_gia_da_biet": int(len(idx_known)), "ty_le_che": a.ty_le, "so_lan": a.lan,
            "so_o_bi_che_moi_lan": int(round(a.ty_le * len(idx_known))), "giay": round(time.time() - t0, 1)}
    json.dump(meta, open(os.path.join(a.ra, "a3_thong_tin.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    pd.set_option("display.width", 200)
    print(tom[["cach", "dung_tuong_lai", "ty_le_dien_duoc", "mae_pct_gia", "trong_5pct", "mae_pct_doanh_thu",
               "bias_pct_doanh_thu", "mae_pct_doanh_thu_o_chung", "mae_pct_doanh_thu_sd"]].round(3).to_string(index=False))
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
