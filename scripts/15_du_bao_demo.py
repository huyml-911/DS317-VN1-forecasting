# -*- coding: utf-8 -*-
"""Luồng dự báo cho demo BI (và cũng là luồng tự làm lại mỗi khi có dữ liệu mới). Mục tiêu: dưới 3 phút trên CPU.

Chạy:  python scripts/15_du_bao_demo.py [thư mục ra]      (mặc định bi_giam_sat/du_lieu), rồi bấm "Làm mới" trong Power BI.
       Hoặc nhấp đúp bi_giam_sat/chay_du_bao.bat

Các bước (mỗi bước ghi thời gian vào nhat_ky_chay.parquet):
  1. Nạp dữ liệu      đọc 5 file CSV gốc trong raw/ bằng chính hàm của scripts/01_clean.py, ghi bảng sạch vào demo_chay/sach/
  2. Tiền xử lý       dựng ma trận và đặc trưng bằng chính hàm lúc huấn luyện (06_forecast, 07_forecast_v2, b1_thanh_phan),
                      rồi so dấu vân tay đặc trưng với lúc huấn luyện (mo_hinh/thong_tin_mo_hinh.json)
  3. Dự báo           bản trộn theo nhóm (mô hình cuối của nhóm): GBM đã lưu (mo_hinh/gbm_<mốc>_<tb|p10|p90>.joblib),
                      Chronos-2 zero-shot (mo_hinh/chronos-2), naive và TSB, trọng số mo_hinh/trong_so_tron.json;
                      không huấn luyện lại. Chronos-2 chạy trực tiếp ở mốc quý tới; 4 mốc 2023 đọc từ bước lưu mô hình
                      (thêm --day-du để chạy lại cả 5 mốc, lâu hơn 3 phút)
  4. Đánh giá         điểm VN1 của mô hình và của naive trên 4 kỳ kiểm tra, độ phủ của khoảng 80%
  5. Quyết định       danh sách ưu tiên nhập hàng quý tới kèm lý do
  6. Ghi kết quả      fact_du_bao, uu_tien_nhap, danh_gia_du_bao, muc_quan_trong, nhat_ky_chay (.parquet)
Không có dữ liệu tồn kho trong VN1, nên "đề xuất nhập" là lượng cần có sẵn cho 13 tuần ở mức phục vụ 90% tính theo
doanh thu (kiểm lại trên 4 kỳ 2023), chưa trừ hàng còn trong kho.
"""
import importlib.util
import json
import os
import sys
import time

T0 = time.time()
import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
_THU_MUC = [a for a in sys.argv[1:] if not a.startswith("--")]   # bỏ qua cờ như --day-du (trước đây cờ bị hiểu là thư mục ghi)
OUT = _THU_MUC[0] if _THU_MUC else os.path.join(ROOT, "bi_giam_sat", "du_lieu")
MH = os.path.join(ROOT, "mo_hinh")
SACH = os.path.join(ROOT, "demo_chay", "sach")
nhat_ky = []
moc_tg = [T0]


def ghi_buoc(ten, ghi_chu=""):
    now = time.time()
    nhat_ky.append({"thu_tu": len(nhat_ky) + 1, "buoc": ten, "giay": round(now - moc_tg[-1], 1), "ghi_chu": ghi_chu})
    moc_tg.append(now)
    print(f"[{now - T0:6.1f}s] {ten}: {ghi_chu}", flush=True)


def nap(ten, duong_dan):
    spec = importlib.util.spec_from_file_location(ten, duong_dan)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------ 1. nạp dữ liệu (CSV gốc -> bảng sạch, đúng quy trình làm sạch)
os.makedirs(SACH, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
lam_sach = nap("clean_vn1", os.path.join(HERE, "01_clean.py"))
lam_sach.OUT = SACH
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    lam_sach.main()
so_dong = len(pd.read_parquet(os.path.join(SACH, "vn1_long.parquet"), columns=["week"]))
ghi_buoc("Nạp dữ liệu", f"5 file CSV gốc -> bảng sạch {so_dong:,} dòng (01_clean.py)")

# ------------------------------------------------------------------ 2. tiền xử lý giống lúc huấn luyện
lm = nap("luu_mo_hinh", os.path.join(HERE, "14_luu_mo_hinh.py"))
v2, base, H = lm.v2, lm.base, lm.H
info = json.load(open(os.path.join(MH, "thong_tin_mo_hinh.json"), encoding="utf-8"))
D, ids, weeks = lm.nap_du_lieu(SACH)
T = len(weeks)
origins = lm.moc_du_bao(weeks)
dac_trung, khop = {}, []
for o in origins:
    cols, X, _, idx, s = v2.features(o, D, False)
    assert cols == info["dac_trung"], "danh sách đặc trưng khác lúc huấn luyện"
    dac_trung[o] = (X, idx, s)
    ref = info["moc"].get(str(o), {}).get("van_tay_dac_trung")
    khop.append(ref == lm.van_tay(X))
du_lieu_moi = info["van_tay_doanh_thu"] != lm.van_tay(D["Rh"])
ghi_buoc("Tiền xử lý", f"{len(cols)} đặc trưng x {len(origins)} mốc; đặc trưng khớp lúc huấn luyện ở {sum(khop)}/{len(khop)} mốc"
         + ("; dữ liệu đã đổi so với lúc huấn luyện" if du_lieu_moi else ""))

# ------------------------------------------------------------------ 3. dự báo bằng mô hình đã lưu
N = len(ids)
du_bao = {}
for o in origins:
    X, idx, s = dac_trung[o]
    out = {}
    for loai in ("tb", "p10", "p90"):
        m = joblib.load(os.path.join(MH, f"gbm_{o}_{loai}.joblib"))
        f = np.zeros((N, H))
        f[idx] = np.clip(m.predict(X), 0, None).reshape(len(idx), H) * s[:, None]
        out[loai] = f
    out["p10"] = np.minimum(out["p10"], out["tb"])
    out["p90"] = np.maximum(out["p90"], out["tb"])
    du_bao[o] = out
ghi_buoc("Dự báo GBM", f"{len(origins)} mốc x 3 mô hình đã lưu (trung bình, phân vị 0,1 và 0,9), {N:,} chuỗi x {H} tuần")

# Chronos-2 (zero-shot, lịch sử từ tuần bán đầu): mốc quý tới luôn chạy trực tiếp; 4 mốc 2023 đọc dự báo đã chạy ở bước lưu
# mô hình nếu dữ liệu trước mốc không đổi (dấu vân tay khớp), trừ khi chạy với --day-du.
DAY_DU = "--day-du" in sys.argv
import torch
torch.set_num_threads(max(1, os.cpu_count() or 1))
pipe = lm.nap_chronos2()
c2, nguon_c2 = {}, []
for o in origins:
    tep = os.path.join(MH, f"chronos2_{o}.npz")
    if not DAY_DU and o < T and os.path.exists(tep) and str(np.load(tep)["van_tay"]) == lm.van_tay_moc(D, o):
        c2[o] = np.load(tep)["q"]
        nguon_c2.append("đọc")
    else:
        c2[o] = lm.du_bao_chronos2(pipe, D, o)
        nguon_c2.append("chạy")
ghi_buoc("Dự báo Chronos-2", f"{nguon_c2.count('chạy')} mốc chạy trực tiếp (gồm quý tới), {nguon_c2.count('đọc')} mốc 2023 "
                             "đọc từ bước lưu mô hình" if not DAY_DU else "chạy trực tiếp cả 5 mốc")

# Trộn theo nhóm Syntetos-Boylan: trọng số chọn trên 4 mốc xác thực 2022; nhóm lấy từ lịch sử chuẩn (giống so sánh công bằng);
# nhóm ngoài 5 nhóm chính (ngủ đông, không có giá, chưa ra mắt) dùng bộ trọng số chung.
ts = json.load(open(os.path.join(MH, "trong_so_tron.json"), encoding="utf-8"))
D_chuan = base.load_data()[0]
TEN_NHOM = ["smooth", "erratic", "intermittent", "lumpy", "new"]
gbm_rieng, c2_rieng = {}, {}
for o in origins:
    st_o = v2.init_store(o, D)
    thanh_phan = {"gbm": du_bao[o]["tb"], "C2": c2[o][1], "naive": st_o["fc"]["naive"], "tsb_a0.2": st_o["fc"]["tsb_a0.2"],
                  "mean13": st_o["fc"]["mean13"]}
    nhom = base.series_state(o, D_chuan)["group"]
    tron = sum(w * thanh_phan[k] for k, w in ts["chung"].items())
    for code, ten in enumerate(TEN_NHOM):
        m = nhom == code
        tron[m] = sum(w * thanh_phan[k][m] for k, w in ts["theo_nhom"][ten].items())
    gbm_rieng[o], c2_rieng[o] = du_bao[o]["tb"], c2[o][1]
    # khoảng của bản trộn: giữ độ rộng hai phía của mô hình phân vị GBM quanh dự báo trộn
    du_bao[o] = {"tb": tron, "p10": np.maximum(tron - (du_bao[o]["tb"] - du_bao[o]["p10"]), 0),
                 "p90": tron + (du_bao[o]["p90"] - du_bao[o]["tb"])}
ghi_buoc("Trộn theo nhóm", "GBM + Chronos-2 + naive + TSB, 5 bộ trọng số theo nhóm (trong_so_tron.json)")

# ------------------------------------------------------------------ 4. đánh giá trên 4 kỳ kiểm tra 2023
TEST = list(v2.TEST_ORIGINS)
store = {o: v2.init_store(o, D) for o in TEST}
rows_dg = []
for i, o in enumerate(TEST):
    st = store[o]
    v_mh = v2.vn1({o: st}, [o], lambda o: du_bao[o]["tb"]) * 100
    v_nv = v2.vn1({o: st}, [o], lambda o: st["fc"]["naive"]) * 100
    v_gbm = v2.vn1({o: st}, [o], lambda o: gbm_rieng[o]) * 100
    v_c2 = v2.vn1({o: st}, [o], lambda o: c2_rieng[o]) * 100
    a, ok = st["actual"], st["valid"]
    phu = ((a >= du_bao[o]["p10"]) & (a <= du_bao[o]["p90"]) & ok).sum() / ok.sum()
    sai = (du_bao[o]["tb"] - a)[ok]
    rows_dg.append({"thu_tu_ky": i + 1, "ky": f"Kỳ {i + 1} ({weeks[o]:%d/%m/%Y})", "vn1_mo_hinh": v_mh, "vn1_naive": v_nv, "vn1_gbm": v_gbm, "vn1_chronos2": v_c2,
                    "mae_pct": np.abs(sai).sum() / a[ok].sum() * 100, "bias_pct": sai.sum() / a[ok].sum() * 100,
                    "do_phu_khoang_80": phu, "ty_le_vuot_p90": ((a > du_bao[o]["p90"]) & ok).sum() / ok.sum()})
dg = pd.DataFrame(rows_dg)
dg.loc[len(dg)] = {"thu_tu_ky": 5, "ky": "Trung bình 4 kỳ", **dg.drop(columns=["thu_tu_ky", "ky"]).mean().to_dict()}
ghi_buoc("Đánh giá", f"VN1 bản trộn {dg['vn1_mo_hinh'].iloc[-1]:.2f} (GBM {dg['vn1_gbm'].iloc[-1]:.2f}, "
                     f"Chronos-2 {dg['vn1_chronos2'].iloc[-1]:.2f}), naive {dg['vn1_naive'].iloc[-1]:.2f}, "
                     f"độ phủ khoảng 80% {dg['do_phu_khoang_80'].iloc[-1]:.0%}, ô vượt P90 {dg['ty_le_vuot_p90'].iloc[-1]:.1%}")

# ------------------------------------------------------------------ 5. ưu tiên nhập hàng quý tới
# Lượng cần có sẵn trong 13 tuần = dự báo + a x (tổng P90 theo tuần - dự báo). Chọn a nhỏ nhất (bước 0,1) sao cho ở 4 kỳ
# kiểm tra 2023, các chuỗi-kỳ có đủ hàng chiếm >= 90% doanh thu thực tế (mức phục vụ 90% tính theo doanh thu).
def phu_tong(a):
    du, tong = 0.0, 0.0
    for o in TEST:
        ok = store[o]["valid"].all(axis=1)
        thuc = store[o]["actual"].sum(axis=1)
        tb, p90 = du_bao[o]["tb"].sum(axis=1), du_bao[o]["p90"].sum(axis=1)
        m = ok & (thuc > 0)
        du += thuc[m][thuc[m] <= tb[m] + a * (p90[m] - tb[m])].sum()
        tong += thuc[m].sum()
    return du / tong


he_so = next((a for a in np.round(np.arange(0, 3.01, 0.1), 1) if phu_tong(a) >= 0.9), 3.0)
muc_phuc_vu = phu_tong(he_so)
oq = origins[-1]
st_q = base.series_state(oq, D)
g = np.where(st_q["group"] == 7, 4, st_q["group"])
gia = D["P"][:, oq - 1]
gia = np.where(np.isfinite(gia) & (gia > 0), gia, np.nan)
tb13, p10_13, p90_13 = (du_bao[oq][k].sum(axis=1) for k in ("tb", "p10", "p90"))
can_co = tb13 + he_so * (p90_13 - tb13)
dt_truoc = D["Rh"][:, oq - 13:oq].sum(axis=1)
ds_truoc = D["Qh"][:, oq - 13:oq].sum(axis=1)
dt_nam_truoc = D["Rh"][:, oq - 52:oq - 39].sum(axis=1)       # cùng quý năm trước
ma = pd.Series(ids).str.split("_", expand=True).astype(int).to_numpy()
ut = pd.DataFrame({"ma_chuoi": ids, "ma_nha_ban_hang": ma[:, 0], "ma_kho": ma[:, 1], "ma_san_pham": ma[:, 2],
                   "ma_kieu_ban": g.astype("int64"), "doanh_thu_13_tuan_truoc": dt_truoc, "doanh_so_13_tuan_truoc": ds_truoc,
                   "doanh_thu_cung_quy_nam_truoc": dt_nam_truoc, "du_bao_doanh_thu": tb13, "du_bao_p10": p10_13,
                   "du_bao_p90": p90_13, "gia_gan_nhat": gia})
ut = ut[(ut["du_bao_doanh_thu"] > 0) & ut["gia_gan_nhat"].notna()].copy()
ut["du_bao_doanh_so"] = ut["du_bao_doanh_thu"] / ut["gia_gan_nhat"]
ut["de_xuat_nhap"] = np.ceil(can_co[ut.index] / ut["gia_gan_nhat"]).astype("int64")
ut["chenh_lech_so_voi_quy_truoc"] = ut["de_xuat_nhap"] - ut["doanh_so_13_tuan_truoc"].round().astype("int64")
ut["tang_truong"] = np.where(ut["doanh_thu_13_tuan_truoc"] > 0, ut["du_bao_doanh_thu"] / ut["doanh_thu_13_tuan_truoc"] - 1, np.nan)
ut["do_bat_dinh"] = (ut["du_bao_p90"] - ut["du_bao_p10"]) / ut["du_bao_doanh_thu"]
ut["hanh_dong"] = np.select([ut["doanh_so_13_tuan_truoc"] == 0, ut["tang_truong"] >= 0.15, ut["tang_truong"] <= -0.15],
                            ["Nhập mới", "Nhập thêm", "Giảm nhập"], "Giữ mức")
# điểm ưu tiên: doanh thu có thể mất nếu thiếu hàng (dự báo doanh thu), cộng thêm phần tăng so với quý trước
ut["diem_uu_tien"] = ut["du_bao_doanh_thu"] + np.maximum(ut["du_bao_doanh_thu"] - ut["doanh_thu_13_tuan_truoc"], 0)
ut = ut.sort_values("diem_uu_tien", ascending=False).reset_index(drop=True)
ut["thu_hang"] = np.arange(1, len(ut) + 1, dtype="int64")
ten_kb = ["Smooth", "Erratic", "Intermittent", "Lumpy", "Mới", "Ngủ đông", "Không có giá"]
tong_dt = ut["du_bao_doanh_thu"].sum()
ut["ty_trong_luy_ke"] = ut["du_bao_doanh_thu"].cumsum() / tong_dt


def ly_do(r):
    p = []
    if r.thu_hang <= 100:
        p.append(f"thuộc 100 chuỗi doanh thu dự báo lớn nhất ({r.ty_trong_luy_ke:.0%} lũy kế)")
    if r.hanh_dong == "Nhập mới":
        p.append("quý trước chưa bán, mô hình dự báo có bán")
    elif np.isfinite(r.tang_truong) and abs(r.tang_truong) >= 0.15:
        p.append(f"dự báo {'tăng' if r.tang_truong > 0 else 'giảm'} {abs(r.tang_truong):.0%} so với 13 tuần trước")
    else:
        p.append("doanh thu dự báo gần mức quý trước")
    if r.doanh_thu_cung_quy_nam_truoc > 0 and r.du_bao_doanh_thu > 1.3 * r.doanh_thu_cung_quy_nam_truoc:
        p.append("cao hơn cùng quý năm trước")
    if r.do_bat_dinh >= 1.5:
        p.append("bất định cao: đề xuất đã cộng phần dự phòng theo P90")
    p.append(f"kiểu bán {ten_kb[r.ma_kieu_ban]}" + (" (dự báo đáng tin hơn)" if r.ma_kieu_ban == 0 else ""))
    t = "; ".join(p)
    return t[:1].upper() + t[1:]


ut["ly_do"] = [ly_do(r) for r in ut.itertuples()]
ut["ma_nha_ban_hang"] = ut["ma_nha_ban_hang"].astype("int64")
ut["ma_kho"] = ut["ma_kho"].astype("int64")
ut["ma_san_pham"] = ut["ma_san_pham"].astype("int64")
ghi_buoc("Quyết định", f"{len(ut):,} chuỗi có dự báo quý tới; hệ số dự phòng a = {he_so} "
                       f"(2023: chuỗi đủ hàng chiếm {muc_phuc_vu:.0%} doanh thu)")

# ------------------------------------------------------------------ 6. ghi kết quả cho Power BI
tuan_moc = lambda o: weeks[o] if o < T else weeks[-1] + pd.Timedelta(days=7)
rows = []
for i, o in enumerate(origins):
    exists = D["start"] < o
    co_that = o < T
    # giữ cả chuỗi bắt đầu bán trong kỳ (dự báo 0) để điểm VN1 trong Power BI khớp với vn1() của Python
    ii = np.flatnonzero(exists | (D["R"][:, o:o + H].sum(axis=1) > 0)) if co_that else np.flatnonzero(exists)
    gg = base.series_state(o, D)["group"][ii]
    naive = np.where(exists, D["Rh"][:, o - 1], 0.0)[ii]
    w0 = tuan_moc(o)
    nhan_ky = f"Kỳ {i + 1} ({w0:%d/%m/%Y})" if co_that else f"Quý tới ({w0:%d/%m/%Y})"
    for h in range(H):
        rows.append(pd.DataFrame({"ma_chuoi": ids[ii], "ma_tuan": (w0 + pd.Timedelta(weeks=h)).date(), "moc": w0.date(),
                                  "ky_du_bao": nhan_ky, "tam_du_bao": np.int64(h + 1), "ma_kieu_ban": np.where(gg == 7, 4, gg).astype("int64"),
                                  "du_bao": du_bao[o]["tb"][ii, h], "du_bao_p10": du_bao[o]["p10"][ii, h],
                                  "du_bao_p90": du_bao[o]["p90"][ii, h], "du_bao_naive": naive,
                                  "doanh_thu_thuc": D["R"][ii, o + h] if co_that else np.full(len(ii), np.nan),
                                  "o_cham": (~D["F"][ii, o + h]).astype("int64") if co_that else np.zeros(len(ii), "int64"),
                                  "la_quy_toi": np.int64(not co_that)}))
fd = pd.concat(rows, ignore_index=True)
ma_fd = fd["ma_chuoi"].str.split("_", expand=True).astype("int64")
fd["ma_nha_ban_hang"], fd["ma_kho"], fd["ma_san_pham"] = ma_fd[0], ma_fd[1], ma_fd[2]
# Khoảng 80% khi cộng nhiều chuỗi (Power BI): phương sai từng chuỗi lấy từ P10-P90, cộng thêm phần sai số chung c x dự báo
# (sai số các chuỗi cùng chiều nên cộng phương sai độc lập cho khoảng quá hẹp, cộng thẳng P10/P90 thì quá rộng).
# c chọn nhỏ nhất để ở 4 kỳ 2023, 80% cặp (nhà bán hàng, tuần) có doanh thu thực tế nằm trong khoảng.
fd["phuong_sai"] = ((fd["du_bao_p90"] - fd["du_bao_p10"]) / 2.5631) ** 2
kt = fd[fd["la_quy_toi"] == 0].groupby(["ma_tuan", "ma_nha_ban_hang"]).agg(t=("doanh_thu_thuc", "sum"), f=("du_bao", "sum"),
                                                                            v=("phuong_sai", "sum"))
kt = kt[kt["t"] > 0]
phu_c = lambda c: float(((kt["t"] - kt["f"]).abs() <= 1.2816 * np.sqrt(kt["v"] + (c * kt["f"]) ** 2)).mean())
he_so_chung = next((c for c in np.round(np.arange(0, 1.001, 0.01), 2) if phu_c(c) >= 0.8), 1.0)
fd["he_so_chung"] = he_so_chung
dg["do_phu_80_nbh_tuan"] = np.nan
for i, o in enumerate(TEST):
    x = kt[kt.index.get_level_values(0) >= weeks[o].date()]
    x = x[x.index.get_level_values(0) < (weeks[o] + pd.Timedelta(weeks=H)).date()]
    dg.loc[i, "do_phu_80_nbh_tuan"] = float(((x["t"] - x["f"]).abs() <= 1.2816 * np.sqrt(x["v"] + (he_so_chung * x["f"]) ** 2)).mean())
dg.loc[len(dg) - 1, "do_phu_80_nbh_tuan"] = phu_c(he_so_chung)
fd.to_parquet(os.path.join(OUT, "fact_du_bao.parquet"), index=False)
ut.to_parquet(os.path.join(OUT, "uu_tien_nhap.parquet"), index=False)
dg.to_parquet(os.path.join(OUT, "danh_gia_du_bao.parquet"), index=False)
mq = pd.read_csv(os.path.join(MH, "muc_quan_trong.csv"), encoding="utf-8-sig")
mq.to_parquet(os.path.join(OUT, "muc_quan_trong.parquet"), index=False)
ghi_buoc("Ghi kết quả", f"fact_du_bao {len(fd):,} dòng, uu_tien_nhap {len(ut):,} dòng; hệ số sai số chung c = {he_so_chung}")

tong = time.time() - T0
nk = pd.DataFrame(nhat_ky)
nk["thoi_diem_chay"] = time.strftime("%d/%m/%Y %H:%M:%S")
nk["tong_giay"] = round(tong, 1)
nk["mo_hinh"] = (f"Trộn theo nhóm: GBM đã lưu lúc {info['thoi_diem_huan_luyen']} (sklearn {info['sklearn']}) + Chronos-2 "
                 "zero-shot + naive + TSB")
nk["dat_3_phut"] = int(tong <= 180)
nk.to_parquet(os.path.join(OUT, "nhat_ky_chay.parquet"), index=False)
print(f"Xong trong {tong:.0f} giây ({'đạt' if tong <= 180 else 'vượt'} mốc 3 phút). Mở Power BI và bấm Làm mới.", flush=True)
