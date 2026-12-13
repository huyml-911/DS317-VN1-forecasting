"""Cột Trộn: ghép Naive, TSB, GBM, Chronos-2 của CÙNG hàng với trọng số cố định của V2 (báo cáo, Bảng 4.2).

Chạy:  python thuc_nghiem_huy/tron.py [hàng ...]          (mặc định: mọi hàng đủ 4 thành phần)
Thành phần:
  GBM          trung bình 3 seed, trung_gian/{hàng}.npz (chay_gbm.py)
  Naive, TSB   cùng pipeline của hàng, trung_gian/{hàng}.npz (khớp số Vân đã điền)
  Chronos-2    chronos2/{hàng}.parquet (id, origin, week, yhat; 8 mốc) do Vi gửi; nếu chưa có thì dùng bản đã có:
               V2, T1, T2, N1, N2 = Chronos-2 của V2 (Chronos-2 không huấn luyện, tự chuẩn hoá từng chuỗi);
               F1 = bản không dùng giá (56,99) như hướng dẫn.
Nhóm để trộn: series_state() với lịch sử chuẩn (giống thu_nghiem_toi_uu/b3_cong_bang.py), nhóm ngoài 5 nhóm chính dùng
bộ trọng số chung GBM 0,8 + Chronos-2 0,2. Ghi du_bao/{hàng}_Tron_{mốc}_0.csv và ket_qua/{hàng}_Tron.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as pl  # noqa: E402

HERE = pl.HERE
TN = os.path.join(pl.ROOT, "huy_mo_hinh_nen_tang", "ket_qua_kaggle_thu_nghiem", "ket_qua", "Huy_thu_nghiem")
C2_CO_SAN = {"V2": "thu_nghiem_C2_tu_tuan_ban_dau.parquet", "T1": "thu_nghiem_C2_tu_tuan_ban_dau.parquet",
             "T2": "thu_nghiem_C2_tu_tuan_ban_dau.parquet", "N1": "thu_nghiem_C2_tu_tuan_ban_dau.parquet",
             "N2": "thu_nghiem_C2_tu_tuan_ban_dau.parquet", "F1": "thu_nghiem_C2.parquet"}
W = {0: {"gbm": 0.80, "c2": 0.20},                       # smooth
     1: {"gbm": 0.65, "c2": 0.35},                       # erratic
     2: {"gbm": 0.45, "tsb": 0.55},                      # intermittent
     3: {"gbm": 0.65, "c2": 0.15, "naive": 0.20},        # lumpy
     4: {"gbm": 0.40, "c2": 0.40, "naive": 0.20}}        # mới (< 26 tuần)
W_CON_LAI = {"gbm": 0.80, "c2": 0.20}                    # ngủ đông, không có giá, chưa ra mắt


def doc_parquet(g, path):
    d = pd.read_parquet(path, columns=["id", "origin", "week", "yhat"])
    d["origin"] = pd.to_datetime(d["origin"])
    out = {}
    for o in pl.ORIGINS:
        x = d[d["origin"] == g.weeks[o]]
        assert np.array_equal(x["id"].to_numpy()[::pl.H], g.ids) and len(x) == len(g.ids) * pl.H, path
        out[o] = x["yhat"].to_numpy(dtype=float).reshape(len(g.ids), pl.H)
    return out


def nhom_chuan(g):
    return {o: pl.base.series_state(o, g.Dstd)["group"] for o in pl.ORIGINS}


def tron(comp, grp):
    out = {}
    for o in pl.ORIGINS:
        gr = grp[o]
        f = sum(x * comp[k][o] for k, x in W_CON_LAI.items())
        for code, w in W.items():
            m = gr == code
            f[m] = sum(x * comp[k][o][m] for k, x in w.items())
        out[o] = f
    return out


def nguon_c2(row):
    p = os.path.join(HERE, "chronos2", f"{row}.parquet")
    if os.path.exists(p):
        return p
    if row in C2_CO_SAN:
        return os.path.join(TN, C2_CO_SAN[row])
    return None


def main():
    g = pl.Goc()
    grp = nhom_chuan(g)
    rows = sys.argv[1:] or [r for r in pl.ROWS if os.path.exists(os.path.join(HERE, "trung_gian", f"{r}.npz"))]
    tc = np.load(os.path.join(HERE, "trung_gian", "tap_con.npz"))
    subset = {o: tc[str(o)] for o in pl.ORIGINS}
    for row in rows:
        src = nguon_c2(row)
        npz = os.path.join(HERE, "trung_gian", f"{row}.npz")
        if src is None or not os.path.exists(npz):
            print(f"{row}: chưa đủ thành phần (Chronos-2: {src}, GBM: {os.path.exists(npz)}) -> bỏ qua", flush=True)
            continue
        z = np.load(npz)
        seeds = sorted({int(k.split("_")[1]) for k in z.files if k.startswith("gbm_")})
        comp = {"gbm": {o: np.mean([z[f"gbm_{s}_{o}"] for s in seeds], axis=0) for o in pl.ORIGINS},
                "naive": {o: z[f"naive_{o}"] for o in pl.ORIGINS}, "tsb": {o: z[f"tsb_{o}"] for o in pl.ORIGINS},
                "c2": doc_parquet(g, src)}
        fc = tron(comp, grp)
        for o in pl.ORIGINS:
            df = pd.DataFrame({"id": np.repeat(g.ids, pl.H), "origin": g.weeks[o].date(),
                               "week": np.tile(g.weeks[o:o + pl.H].date, len(g.ids)), "yhat": np.clip(fc[o], 0, None).ravel()})
            df.to_csv(os.path.join(HERE, "du_bao", f"{row}_Tron_{pl.ten_moc(g, o)}_0.csv"), index=False, float_format="%.4f")
        m = lambda o: subset[o]
        res = {"hang": row, "mo_hinh": "Trộn", "kiem_tra": pl.vn1(g, fc, pl.TEST), "xac_thuc": pl.vn1(g, fc, pl.VAL),
               "theo_quy": {pl.ten_moc(g, o): pl.vn1(g, fc, [o]) for o in pl.ORIGINS},
               "tap_con": {"kiem_tra": pl.vn1(g, fc, pl.TEST, m), "xac_thuc": pl.vn1(g, fc, pl.VAL, m)},
               "chronos2": os.path.relpath(src, pl.ROOT), "gbm_seeds": seeds,
               "chronos2_diem": {"kiem_tra": pl.vn1(g, comp["c2"], pl.TEST), "xac_thuc": pl.vn1(g, comp["c2"], pl.VAL)}}
        json.dump(res, open(os.path.join(HERE, "ket_qua", f"{row}_Tron.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"{row}: Trộn {res['kiem_tra']:.2f} ({res['xac_thuc']:.2f}); Chronos-2 dùng {res['chronos2']} "
              f"= {res['chronos2_diem']['kiem_tra']:.2f} ({res['chronos2_diem']['xac_thuc']:.2f})", flush=True)


if __name__ == "__main__":
    main()
