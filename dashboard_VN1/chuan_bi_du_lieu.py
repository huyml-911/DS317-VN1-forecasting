# -*- coding: utf-8 -*-
"""Chuẩn bị dữ liệu cho dashboard: đọc các bảng vùng Gold (parquet) rồi ghi một tệp JSON cho mỗi tab vào web/du_lieu/.

Nguồn Gold, theo thứ tự ưu tiên:
  1. <VN1>/bi_giam_sat/du_lieu   gói demo của nhóm (scripts/13_du_lieu_bi.py + scripts/15_du_bao_demo.py ghi)
                                 <VN1> lấy từ biến môi trường VN1_DIR hoặc tham số --vn1
  2. du_lieu_xem_truoc/          bộ xem trước do cong_cu/tao_du_lieu_xem_truoc.py tạo (khi chưa có gói demo)
Các số liệu báo cáo không nằm trong Gold (bảng so sánh mô hình, bootstrap, phân cụm, CLDL trước/sau) đọc từ nguon/.

Chạy:  python chuan_bi_du_lieu.py [--vn1 <thư mục VN1>]
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd

GOC = os.path.dirname(os.path.abspath(__file__))
NGUON = os.path.join(GOC, "nguon")
RA = os.path.join(GOC, "web", "du_lieu")
UNG_VIEN_VN1 = [os.path.join(os.path.dirname(GOC), "goi_demo_VN1", "VN1"), os.path.join(os.path.dirname(GOC), "DS317-VN1-forecasting"),
                r"C:\Users\Public\Documents\UIT\UIT\DS317\VN1"]
KIEU_BAN = ["Smooth", "Erratic", "Intermittent", "Lumpy", "Mới", "Ngủ đông", "Không có giá"]
KIEU_BAN_VI = ["Bán đều", "Bán thất thường", "Lâu lâu mới bán", "Thưa và thất thường", "Sản phẩm mới", "Ngừng bán", "Chưa có giá"]

# Mô tả các hàng của bảng thực nghiệm (bang_tong_quan.md)
HANG = {
    "S1": ("Pipeline", "Bài Moirai: L1 + Z1 + P1 + T1 + N2, tối đa 113 tuần"),
    "S2": ("Pipeline", "Bài TiRex: không xử lý (L1 + Z1 + P1 + N2)"),
    "S3": ("Pipeline", "Bài TweedieGP: L1 + Z1 + P1 + T2 + N1 (tập con ngắt quãng)"),
    "V2": ("Pipeline", "Của nhóm ở mọi bước (= hàng C)"),
    "L1": ("1. Số 0 trước lần bán đầu", "Giữ số 0 đầu chuỗi"),
    "Z1": ("2. Giá 0 ở tuần có bán", "Giữ giá 0"),
    "P1": ("3. Điền giá thiếu", "Để trống"),
    "P2": ("3. Điền giá thiếu", "Chỉ điền tới"),
    "P3": ("3. Điền giá thiếu", "Trung vị giá trước đó"),
    "P4": ("3. Điền giá thiếu", "Nội suy trước–sau"),
    "P5": ("3. Điền giá thiếu", "Trung vị giá cùng SP ở kho khác"),
    "O1": ("4. Đột biến", "Thay bằng TB 13 tuần trước"),
    "O2": ("4. Đột biến", "Kẹp về 20 lần trung vị"),
    "O3": ("4. Đột biến", "Như O1, giữ tuần 47–51"),
    "O4": ("4. Đột biến", "IQR, thay bằng mức bình thường"),
    "O5": ("4. Đột biến", "Isolation Forest, thay bằng mức bình thường"),
    "F1": ("5. Giai đoạn phẳng NBH 0", "Cắt lịch sử trước 29/08/2022 (V1)"),
    "F2": ("5. Giai đoạn phẳng NBH 0", "Cắt, lấy mức phẳng làm điểm xuất phát"),
    "T1": ("6. Lọc chuỗi khi huấn luyện", "Bỏ chuỗi > 50% tuần bằng 0"),
    "T2": ("6. Lọc chuỗi khi huấn luyện", "Chỉ giữ chuỗi ngắt quãng (ADI > 1,32)"),
    "N1": ("7. Chuẩn hoá mục tiêu", "Chia cho trung vị tuần có bán"),
    "N2": ("7. Chuẩn hoá mục tiêu", "Không chuẩn hoá"),
}
MO_HINH = ["Naive", "TSB", "GBM", "Chronos-2", "Trộn", "Moirai FT", "TiRex", "TweedieGP"]


def tim_gold(vn1):
    ung_vien = ([vn1] if vn1 else []) + ([os.environ["VN1_DIR"]] if os.environ.get("VN1_DIR") else []) + UNG_VIEN_VN1
    for v in ung_vien:
        d = os.path.join(v, "bi_giam_sat", "du_lieu")
        if os.path.exists(os.path.join(d, "fact_du_bao.parquet")):
            return d, "goi_demo", v
    d = os.path.join(GOC, "du_lieu_xem_truoc")
    if os.path.exists(os.path.join(d, "fact_doanh_thu.parquet")):
        return d, "xem_truoc", None
    raise SystemExit("Không tìm thấy dữ liệu Gold. Đặt gói demo vào <VN1>/bi_giam_sat/du_lieu hoặc chạy cong_cu/tao_du_lieu_xem_truoc.py")


def sach(x):
    """Đổi về kiểu JSON được: NaN -> None, numpy -> Python, làm tròn số thực."""
    if isinstance(x, dict):
        return {str(k): sach(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sach(v) for v in x]
    if isinstance(x, np.ndarray):
        return [sach(v) for v in x.tolist()]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if not math.isfinite(x):
            return None
        return round(x, 6) if abs(x) < 1e4 else round(x, 2)
    if isinstance(x, (pd.Timestamp,)):
        return x.strftime("%Y-%m-%d")
    if hasattr(x, "isoformat"):
        return x.isoformat()
    return x


def ghi(ten, obj):
    with open(os.path.join(RA, f"{ten}.json"), "w", encoding="utf-8") as f:
        json.dump(sach(obj), f, ensure_ascii=False, separators=(",", ":"))
    print(f"  {ten}.json  {os.path.getsize(os.path.join(RA, f'{ten}.json')) / 1024:,.0f} KB", flush=True)


def bang(df):
    return {"cot": list(df.columns), "dong": df.to_numpy().tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vn1", default=None)
    a = ap.parse_args()
    os.makedirs(RA, exist_ok=True)
    DL, nguon, vn1 = tim_gold(a.vn1)
    print(f"Đọc Gold: {DL} ({nguon})", flush=True)
    doc = lambda ten, cot=None: pd.read_parquet(os.path.join(DL, f"{ten}.parquet"), columns=cot)
    co = lambda ten: os.path.exists(os.path.join(DL, f"{ten}.parquet"))

    nbh = doc("dim_nha_ban_hang").sort_values("hang_doanh_thu")
    tg = doc("dim_thoi_gian")
    tg["ma_tuan"] = pd.to_datetime(tg["ma_tuan"])
    fact = doc("fact_doanh_thu", ["ma_chuoi", "ma_tuan", "ma_nha_ban_hang", "ma_kho", "ma_kieu_ban", "doanh_so", "doanh_thu",
                                  "la_san_pham_moi", "la_giai_doan_phang"])
    fact["ma_tuan"] = pd.to_datetime(fact["ma_tuan"])
    fd = doc("fact_du_bao")
    fd["ma_tuan"] = pd.to_datetime(fd["ma_tuan"])
    dg = doc("danh_gia_du_bao").sort_values("thu_tu_ky")
    nk = doc("nhat_ky_chay")
    tuan_cuoi = fact["ma_tuan"].max()
    quy_toi = fd.loc[fd["la_quy_toi"] == 1, "ma_tuan"].min()
    meta = {"nguon": nguon, "thu_muc_gold": DL, "vn1": vn1, "tao_luc": time.strftime("%d/%m/%Y %H:%M:%S"),
            "thoi_diem_chay": str(nk["thoi_diem_chay"].iloc[0]), "tong_giay": float(nk["tong_giay"].iloc[0]),
            "mo_hinh": str(nk["mo_hinh"].iloc[0]), "dat_3_phut": int(nk["dat_3_phut"].iloc[0]),
            "nhat_ky": nk[["thu_tu", "buoc", "giay", "ghi_chu"]].to_dict("records"),
            "tuan_cuoi": tuan_cuoi, "quy_toi_tu": quy_toi, "so_chuoi": int(fact["ma_chuoi"].nunique()),
            "so_nbh": int(len(nbh)), "so_kho": int(fact["ma_kho"].nunique()),
            "so_san_pham": int(fact["ma_chuoi"].str.split("_").str[2].nunique()),
            "tuan_dau": fact["ma_tuan"].min()}

    # ================================================================ tab Tổng quan
    print("Tổng quan", flush=True)
    tuan = pd.date_range("2022-01-03", quy_toi + pd.Timedelta(weeks=12), freq="7D")
    vt = {w: i for i, w in enumerate(tuan)}
    he_so_chung = float(fd["he_so_chung"].max())

    def chuoi_tq(f_, d_):
        thuc = f_[f_["ma_tuan"] >= tuan[0]].groupby("ma_tuan")["doanh_thu"].sum()
        a_thuc = [None] * len(tuan)
        for w, v in thuc.items():
            if w in vt:
                a_thuc[vt[w]] = v
        kt = d_[d_["la_quy_toi"] == 0].groupby("ma_tuan").agg(f=("du_bao", "sum"), v=("phuong_sai", "sum"))
        qt = d_[d_["la_quy_toi"] == 1].groupby("ma_tuan").agg(f=("du_bao", "sum"), v=("phuong_sai", "sum"))
        a_kt, a_kv, a_qt, a_qv = ([None] * len(tuan) for _ in range(4))
        for w, r in kt.iterrows():
            a_kt[vt[w]], a_kv[vt[w]] = r["f"], r["v"]
        for w, r in qt.iterrows():
            a_qt[vt[w]], a_qv[vt[w]] = r["f"], r["v"]
        return {"thuc": a_thuc, "kt_f": a_kt, "kt_v": a_kv, "qt_f": a_qt, "qt_v": a_qv}

    chuoi = {"tat_ca": chuoi_tq(fact, fd)}
    for m, g in fact.groupby("ma_nha_ban_hang"):
        chuoi[str(m)] = chuoi_tq(g, fd[fd["ma_nha_ban_hang"] == m])
    # theo nhà bán hàng / kho: dự kiến quý tới và cùng kỳ năm trước
    ck0, ck1 = quy_toi - pd.Timedelta(weeks=52), quy_toi - pd.Timedelta(weeks=40)
    ck = fact[(fact["ma_tuan"] >= ck0) & (fact["ma_tuan"] <= ck1)]
    qt = fd[fd["la_quy_toi"] == 1]
    theo_nbh = qt.groupby("ma_nha_ban_hang")["du_bao"].sum().rename("du_kien").to_frame().join(
        ck.groupby("ma_nha_ban_hang")["doanh_thu"].sum().rename("cung_ky"), how="outer").fillna(0).reset_index()
    theo_kho = qt.groupby(["ma_nha_ban_hang", "ma_kho"])["du_bao"].sum().rename("du_kien").to_frame().join(
        ck.groupby(["ma_nha_ban_hang", "ma_kho"])["doanh_thu"].sum().rename("cung_ky"), how="outer").fillna(0).reset_index()
    # KPI kinh doanh 2023 (giống trang Chỉ số kinh doanh)
    f2 = fact.merge(tg[["ma_tuan", "nam", "quy"]], on="ma_tuan")

    def kpi_kd(x):
        q = x.groupby("quy")["doanh_thu"].sum()
        d23 = x[x["nam"] == 2023]
        dt23, dt22 = q.reindex([20231, 20232, 20233, 20234]).sum(), q.reindex([20221, 20222, 20223, 20224]).sum()
        moi = d23.loc[d23["la_san_pham_moi"] == 1, "doanh_thu"].sum() / d23["doanh_thu"].sum() if d23["doanh_thu"].sum() else None
        ngu = [d23[d23["quy"] == k].pipe(lambda g: g.loc[g["ma_kieu_ban"] == 5, "ma_chuoi"].nunique() / max(g["ma_chuoi"].nunique(), 1))
               for k in [20231, 20232, 20233, 20234]]
        tang = [q.get(k, np.nan) / q.get(k - 10, np.nan) - 1 if q.get(k - 10, 0) else None for k in [20231, 20232, 20233, 20234]]
        return {"dt23": dt23, "dt22": dt22, "tang_truong": dt23 / dt22 - 1 if dt22 else None, "ty_trong_moi": moi,
                "ngu_dong_quy": ngu, "ngu_dong": float(np.mean(ngu)), "tang_quy": tang}

    kpi = {"tat_ca": kpi_kd(f2)}
    for m, g in f2.groupby("ma_nha_ban_hang"):
        kpi[str(m)] = kpi_kd(g)
    kh = doc("giam_sat_kieu_hong") if co("giam_sat_kieu_hong") else None
    ghi("tong_quan", {
        "meta": meta, "tuan": [w.strftime("%Y-%m-%d") for w in tuan], "he_so_chung": he_so_chung,
        "nbh": nbh[["ma_nha_ban_hang", "nha_ban_hang", "quy_mo", "so_chuoi", "so_kho", "hang_doanh_thu"]].to_dict("records"),
        "chuoi": chuoi, "theo_nbh": theo_nbh.to_dict("records"), "theo_kho": bang(theo_kho),
        "cung_ky": [ck0.strftime("%Y-%m-%d"), ck1.strftime("%Y-%m-%d")], "kpi_kd": kpi,
        "danh_gia": dg.to_dict("records"),
        "canh_bao": (kh[kh["thu_tu_moc"] == kh["thu_tu_moc"].max()].to_dict("records") if kh is not None else []),
    })

    # ================================================================ tab Đề xuất nhập hàng
    print("Đề xuất", flush=True)
    ut = doc("uu_tien_nhap").sort_values("thu_hang")
    cot = ["thu_hang", "ma_chuoi", "ma_nha_ban_hang", "ma_kho", "ma_san_pham", "ma_kieu_ban", "doanh_so_13_tuan_truoc",
           "doanh_thu_13_tuan_truoc", "doanh_thu_cung_quy_nam_truoc", "du_bao_doanh_thu", "du_bao_p10", "du_bao_p90",
           "gia_gan_nhat", "de_xuat_nhap", "hanh_dong"]
    # hệ số dự phòng a mà script 15 đã chọn (suy ngược từ đề xuất của chuỗi lớn nhất)
    r0 = ut[(ut["du_bao_p90"] > ut["du_bao_doanh_thu"] * 1.05)].head(200)
    a_ = ((r0["de_xuat_nhap"] * r0["gia_gan_nhat"] - r0["du_bao_doanh_thu"]) / (r0["du_bao_p90"] - r0["du_bao_doanh_thu"])).median()
    # kiểm lại trên 4 kỳ 2023: tỉ lệ doanh thu thực tế được phục vụ đủ theo từng hệ số a (để thanh trượt hiện hệ quả)
    kt = fd[fd["la_quy_toi"] == 0].groupby(["moc", "ma_chuoi"]).agg(t=("doanh_thu_thuc", "sum"), f=("du_bao", "sum"),
                                                                     p=("du_bao_p90", "sum"), ok=("o_cham", "min"))
    kt = kt[(kt["ok"] == 1) & (kt["t"] > 0)]
    luoi_a = np.round(np.arange(0, 3.01, 0.1), 1)
    phuc_vu = [float(kt.loc[kt["t"] <= kt["f"] + x * (kt["p"] - kt["f"]), "t"].sum() / kt["t"].sum()) for x in luoi_a]
    ton_them = [float(((kt["f"] + x * (kt["p"] - kt["f"])).sum() / kt["t"].sum())) for x in luoi_a]
    ghi("de_xuat", {"he_so_a": round(float(a_), 1) if np.isfinite(a_) else 1.0, "luoi_a": luoi_a, "phuc_vu": phuc_vu,
                    "ty_le_hang_so_thuc": ton_them, "kieu_ban": KIEU_BAN_VI,
                    "nbh": dict(zip(nbh["ma_nha_ban_hang"].astype(str), nbh["nha_ban_hang"])), **bang(ut[cot])})

    # ================================================================ tab Dự báo & đánh giá
    print("Dự báo & đánh giá", flush=True)
    kq = pd.read_csv(os.path.join(NGUON, "ket_qua_tung_o.csv"))

    def so(x):
        try:
            return float(str(x).replace(".", "").replace(",", ".")) if str(x) not in ("", "nan") else None
        except ValueError:
            return None

    kq["test"], kq["val"] = kq["Kiểm tra (2023)"].map(so), kq["Xác thực (2022)"].map(so)
    ma_tran = []
    for h, (buoc, mo_ta) in HANG.items():
        r = {"hang": h, "buoc": buoc, "mo_ta": mo_ta}
        for m in MO_HINH:
            x = kq[(kq["Hàng"] == h) & (kq["Mô hình"] == m)]
            r[m] = [x["test"].iloc[0], x["val"].iloc[0], x["Trạng thái"].iloc[0]] if len(x) else None
        ma_tran.append(r)
    # theo kỳ, theo nhóm và theo tầm dự báo, tính lại từ fact_du_bao (đúng mô hình đang chạy)
    k = fd[(fd["la_quy_toi"] == 0) & (fd["o_cham"] == 1)].copy()
    k["e"], k["en"] = k["du_bao"] - k["doanh_thu_thuc"], k["du_bao_naive"] - k["doanh_thu_thuc"]

    def vn1(g, c="e"):
        a = g["doanh_thu_thuc"].sum()
        return (g[c].abs().sum() + abs(g[c].sum())) / a * 100 if a else None

    nhom = []
    for kb, g in k.groupby("ma_kieu_ban"):
        v = [vn1(x) for _, x in g.groupby("moc")]
        vn = [vn1(x, "en") for _, x in g.groupby("moc")]
        nhom.append({"ma": int(kb), "ten": KIEU_BAN_VI[int(kb)], "vn1": float(np.nanmean([x for x in v if x is not None])),
                     "vn1_naive": float(np.nanmean([x for x in vn if x is not None])),
                     "ty_trong_dt": g["doanh_thu_thuc"].sum() / k["doanh_thu_thuc"].sum(),
                     "bias": g["e"].sum() / g["doanh_thu_thuc"].sum() * 100 if g["doanh_thu_thuc"].sum() else None})
    tam = k.groupby("tam_du_bao").apply(lambda g: pd.Series({
        "mae": g["e"].abs().sum() / g["doanh_thu_thuc"].sum() * 100, "bias": g["e"].sum() / g["doanh_thu_thuc"].sum() * 100,
        "mae_naive": g["en"].abs().sum() / g["doanh_thu_thuc"].sum() * 100}), include_groups=False).reset_index()
    # dự báo vs thực tế theo tuần (4 kỳ 2023) cho tất cả và từng NBH, từng kiểu bán
    tuan_kt = sorted(k["ma_tuan"].unique())

    def dv(g):
        # khoảng 80% của tổng: gộp phương sai từng chuỗi + phần sai số chung c x f (như scripts/15_du_bao_demo.py)
        x = g.groupby("ma_tuan").agg(t=("doanh_thu_thuc", "sum"), f=("du_bao", "sum"), v=("phuong_sai", "sum"),
                                      n=("du_bao_naive", "sum")).reindex(tuan_kt)
        nua = 1.2816 * np.sqrt(x["v"] + (he_so_chung * x["f"]) ** 2)
        x["lo"], x["hi"] = np.maximum(x["f"] - nua, 0), x["f"] + nua
        return {c: x[c].to_numpy() for c in ("t", "f", "lo", "hi", "n")}

    dvt = {"tat_ca": dv(k)}
    for m, g in k.groupby("ma_nha_ban_hang"):
        dvt[f"nbh_{m}"] = dv(g)
    for kb, g in k.groupby("ma_kieu_ban"):
        dvt[f"kb_{kb}"] = dv(g)
    mq = doc("muc_quan_trong") if co("muc_quan_trong") else pd.read_csv(os.path.join(NGUON, "muc_quan_trong.csv"), encoding="utf-8-sig")
    # độ tập trung sai số: phần sai số tuyệt đối của 1%, 5%, 20% chuỗi sai nhiều nhất
    ae = k.groupby("ma_chuoi")["e"].apply(lambda s: s.abs().sum()).sort_values(ascending=False)
    tap_trung = {f"top_{p}": float(ae.head(max(1, int(len(ae) * p / 100))).sum() / ae.sum()) for p in (1, 5, 20)}
    ghi("du_bao", {
        "ma_tran": ma_tran, "mo_hinh": MO_HINH, "danh_gia": dg.to_dict("records"),
        "bootstrap": json.load(open(os.path.join(NGUON, "bootstrap_ket_qua.json"), encoding="utf-8")),
        "theo_nhom": nhom, "theo_tam": tam.to_dict("records"), "tap_trung": tap_trung,
        "tuan_kt": [pd.Timestamp(w).strftime("%Y-%m-%d") for w in tuan_kt], "moc_kt": sorted(k["moc"].astype(str).unique()),
        "dv": dvt, "kieu_ban": KIEU_BAN_VI,
        "muc_quan_trong": mq.sort_values("thu_hang").head(20).to_dict("records"),
        "trong_so": json.load(open(os.path.join(NGUON, "trong_so_tron.json"), encoding="utf-8")),
        "thong_tin": json.load(open(os.path.join(NGUON, "thong_tin_mo_hinh.json"), encoding="utf-8")),
    })

    # ================================================================ tab Khai phá
    print("Khai phá", flush=True)
    cum = json.load(open(os.path.join(NGUON, "cluster_numbers.json"), encoding="utf-8"))
    f3 = f2[f2["quy"] >= 20211]
    kb_quy = f3.groupby(["quy", "ma_kieu_ban"]).agg(n=("ma_chuoi", "nunique"), dt=("doanh_thu", "sum")).reset_index()
    # ADI và CV² của từng chuỗi trên lịch sử đến tuần cuối (như series_state), mẫu để vẽ phân tán
    h = fact[fact["la_giai_doan_phang"] == 0].groupby("ma_chuoi").agg(
        tuoi=("ma_tuan", "count"), n_ban=("doanh_so", lambda s: int((s > 0).sum())),
        tb=("doanh_so", lambda s: s[s > 0].mean() if (s > 0).any() else np.nan),
        tb2=("doanh_so", lambda s: (s[s > 0] ** 2).mean() if (s > 0).any() else np.nan),
        dt52=("doanh_thu", lambda s: s.iloc[-52:].sum()))
    h["adi"] = h["tuoi"] / h["n_ban"].replace(0, np.nan)
    h["cv2"] = (h["tb2"] - h["tb"] ** 2) / h["tb"] ** 2
    cuoi = fact[fact["ma_tuan"] == tuan_cuoi].set_index("ma_chuoi")["ma_kieu_ban"]
    h = h.join(cuoi).dropna(subset=["adi", "cv2", "ma_kieu_ban"])
    h = h[h["ma_kieu_ban"] <= 3]
    mau = h.sample(min(4000, len(h)), random_state=0)
    luat = doc("cldl_luat")
    ghi("khai_pha", {
        "cum": {k_: cum.get(k_) for k_ in ("k_selection", "final_k", "final_silhouette", "clusters_origin1", "crosstab_A_vs_B_origin1",
                                            "ari_A_vs_B_origin1", "A_origin1", "stability", "stay_rate_B_1->2", "pca_explained_variance",
                                            "pca_loadings", "eligibility_by_origin", "flags_by_origin", "sb_silhouette_in_feature_space")},
        "kieu_ban": KIEU_BAN_VI, "kieu_ban_en": KIEU_BAN,
        "kb_quy": kb_quy.to_dict("records"),
        "phan_tan": {"adi": mau["adi"].to_numpy(), "cv2": mau["cv2"].to_numpy(), "kb": mau["ma_kieu_ban"].astype(int).to_numpy(),
                     "dt": mau["dt52"].to_numpy(), "n": int(len(h))},
        "ngoai_lai": luat[luat["ma_luat"].isin(["R6", "R7", "R8", "R9"])].to_dict("records"),
    })

    # ================================================================ tab Chất lượng dữ liệu
    print("Chất lượng dữ liệu", flush=True)
    out = {"truoc_sau": bang(pd.read_csv(os.path.join(NGUON, "dq_dimensions_before_after.csv"))), "luat": luat.to_dict("records")}
    if co("fact_cldl"):
        c = doc("fact_cldl")
        c["ma_tuan"] = pd.to_datetime(c["ma_tuan"])
        kc = doc("dim_khia_canh").sort_values("thu_tu")
        tuan_c = sorted(c["ma_tuan"].unique())
        out["khia_canh"] = kc.to_dict("records")
        out["tuan"] = [pd.Timestamp(w).strftime("%Y-%m-%d") for w in tuan_c]
        out["diem"], out["tong"], out["theo_nbh"] = {}, {}, {}
        for pb, g in c.groupby("phien_ban"):
            w = g.groupby(["ma_khia_canh", "ma_tuan"])[["dat", "tong"]].sum()
            out["diem"][pb] = {m: (x["dat"] / x["tong"]).droplevel(0).reindex(tuan_c).to_numpy() for m, x in w.groupby(level=0)}
            t = g.groupby("ma_khia_canh")[["dat", "tong"]].sum()
            out["tong"][pb] = {m: {"dat": int(r["dat"]), "tong": int(r["tong"])} for m, r in t.iterrows()}
            n = g.groupby(["ma_khia_canh", "ma_nha_ban_hang"])[["dat", "tong"]].sum()
            out["theo_nbh"][pb] = {m: {str(i[1]): r["dat"] / r["tong"] for i, r in x.iterrows()} for m, x in n.groupby(level=0)}
    if co("cldl_cot"):
        cc = doc("cldl_cot").groupby(["phien_ban", "thu_tu_cot", "cot", "ma_khia_canh", "quy_tac"])[["dat", "tong"]].sum().reset_index()
        cc["diem"] = cc["dat"] / cc["tong"]
        out["theo_cot"] = cc.to_dict("records")
    out["sao"] = {t: (lambda d: {"so_dong": int(len(d)), "cot": list(d.columns)})(doc(t))
                  for t in ["fact_doanh_thu", "fact_du_bao", "fact_cldl", "dim_thoi_gian", "dim_san_pham", "dim_kho",
                            "dim_nha_ban_hang", "dim_kieu_ban", "dim_khia_canh"] if co(t)}
    out["nbh"] = dict(zip(nbh["ma_nha_ban_hang"].astype(str), nbh["nha_ban_hang"]))
    ghi("chat_luong", out)

    # ================================================================ tab Giám sát
    print("Giám sát", flush=True)
    gs = {"kieu_hong": kh.to_dict("records") if kh is not None else []}
    if co("acctempo"):
        gs["acctempo"] = doc("acctempo").to_dict("records")
    ghi("giam_sat", gs)
    ghi("meta", meta)
    print("Xong.", flush=True)


if __name__ == "__main__":
    main()
