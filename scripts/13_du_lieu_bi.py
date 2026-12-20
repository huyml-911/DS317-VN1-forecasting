# -*- coding: utf-8 -*-
"""Dữ liệu (vùng Gold) cho ứng dụng BI giám sát CLDL đầu vào và dashboard KPI của DS317 (VN1).

Chạy:  python 13_du_lieu_bi.py <thư mục VN1> <thư mục ra>
Đọc (không sửa): raw/Phase 0,1 - Sales/Price.csv, clean/vn1_long.parquet, scripts/06_forecast.py,
                 thu_nghiem_toi_uu/du_bao_cong_bang/*.parquet
Ghi vào <thư mục ra>:
  Lược đồ hình sao (Chương 5)
    fact_doanh_thu.parquet      hạt: 1 chuỗi (nhà bán hàng x kho x sản phẩm) x 1 tuần, từ tuần bán đầu tiên
    dim_thoi_gian, dim_san_pham, dim_kho, dim_nha_ban_hang, dim_kieu_ban
  Giám sát CLDL (Chương 4)
    fact_cldl.parquet           hạt: 1 tuần x 1 nhà bán hàng x 1 phiên bản dữ liệu x 1 khía cạnh (số ô đạt, số ô kiểm tra)
    dim_khia_canh, dim_phien_ban, cldl_luat (14 luật, toàn bộ dữ liệu)
    acctempo.parquet            chỉ số kiểu AccTEMPO cho bài toán hồi quy: 1 dòng = (phiên bản, mô hình, mốc)
Mọi chiều dùng chung (dim_thoi_gian, dim_nha_ban_hang) được cả hai bảng fact dùng: chiều thống nhất (conformed).
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

VN1 = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
RAW = os.path.join(VN1, "raw")
DB = os.path.join(VN1, "thu_nghiem_toi_uu", "du_bao_cong_bang")

_spec = importlib.util.spec_from_file_location("base", os.path.join(VN1, "scripts", "06_forecast.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
H = base.H
VAL, TEST = base.VAL_ORIGINS, base.TEST_ORIGINS
KHOA = ["Client", "Warehouse", "Product"]


def luu(df, ten):
    df.to_parquet(os.path.join(OUT, f"{ten}.parquet"), index=False)
    print(f"{ten}: {len(df):,} dòng, {df.shape[1]} cột", flush=True)


# =============================================================== 1. dữ liệu thô và sạch dạng ma trận chuỗi x tuần
def doc_rong(ten):
    return pd.read_csv(os.path.join(RAW, ten))


s0, s1 = doc_rong("Phase 0 - Sales.csv"), doc_rong("Phase 1 - Sales.csv")
p0, p1 = doc_rong("Phase 0 - Price.csv"), doc_rong("Phase 1 - Price.csv")
dup_raw = s0.duplicated(KHOA, keep=False).to_numpy()           # luật duy nhất trên file thô
S_raw = s0.merge(s1, on=KHOA, how="outer").copy()
P_raw = p0.merge(p1, on=KHOA, how="outer").copy()
S_raw["unique_id"] = S_raw[KHOA].astype(str).agg("_".join, axis=1)
P_raw["unique_id"] = P_raw[KHOA].astype(str).agg("_".join, axis=1)
S_raw = S_raw.set_index("unique_id").sort_index()
P_raw = P_raw.set_index("unique_id").reindex(S_raw.index)
tuan_cot = [c for c in S_raw.columns if c not in KHOA]
TUAN = pd.DatetimeIndex(pd.to_datetime(tuan_cot))
ids = S_raw.index.to_numpy()
meta = S_raw[KHOA].copy()
S = S_raw[tuan_cot].to_numpy(dtype=float)                     # số lượng thô
P = P_raw[tuan_cot].to_numpy(dtype=float)                     # giá thô (NaN = trống)
N, T = S.shape
print("thô:", N, "chuỗi x", T, "tuần", TUAN[0].date(), "..", TUAN[-1].date())

df = pd.read_parquet(os.path.join(VN1, "clean", "vn1_long.parquet"))
dup_sach = df.duplicated(["unique_id", "week"], keep=False).to_numpy()


def piv(cot, fill=np.nan):
    return df.pivot(index="unique_id", columns="week", values=cot).reindex(index=ids, columns=TUAN).to_numpy(dtype=float)


Pc = piv("price")                   # giá sau làm sạch (đã điền)
Rc = piv("revenue")
Fl = piv("is_flat_period")
ACT = ~np.isnan(piv("sales"))       # ô thuộc bảng sạch = từ tuần bán đầu tiên trở đi
assert ACT.sum() == len(df)
dup_sach_m = np.zeros((N, T), bool)
if dup_sach.any():
    raise SystemExit("bảng sạch có dòng trùng")

# kho chỉ thuộc một nhà bán hàng
kho_nbh = meta.groupby("Warehouse")["Client"].nunique()
kho_loi = set(kho_nbh[kho_nbh > 1].index)
KHO_OK = ~meta["Warehouse"].isin(kho_loi).to_numpy()[:, None]

# lịch tuần liên tục
gap = np.r_[7, np.diff(TUAN.values).astype("timedelta64[D]").astype(int)]
LICH_OK = (gap == 7)[None, :]

# ---------------------------------------------------------------- luật proxy chính xác (dùng chung hai phiên bản)
ban = np.nan_to_num(S) > 0
# R9: số lượng > 0 lặp y hệt từ 13 tuần liên tiếp
R9 = np.zeros((N, T), bool)
for i in range(N):
    x = S[i]
    j = 0
    while j < T:
        k = j
        while k + 1 < T and x[k + 1] == x[j]:
            k += 1
        if x[j] > 0 and k - j + 1 >= 13:
            R9[i, j:k + 1] = True
        j = k + 1
# R8: số lượng > 20 lần trung vị các tuần có bán của chuỗi
med = np.nanmedian(np.where(ban, S, np.nan), axis=1)
R8 = ban & (S > 20 * med[:, None])
# R7: giá nhảy > 10 lần so với tuần liền trước (hai tuần đều có giá > 0)
Pp = np.where(P > 0, P, np.nan)
ratio = Pp[:, 1:] / Pp[:, :-1]
R7 = np.zeros((N, T), bool)
R7[:, 1:] = (ratio > 10) | (ratio < 0.1)
CX_OK = ~(R9 | R8 | R7)

# ---------------------------------------------------------------- 6 khía cạnh ở mức ô, hai phiên bản
# (áp dụng, đạt) cho từng khía cạnh; cùng tập ô (từ tuần bán đầu tiên) cho cả hai phiên bản để so sánh trước/sau
DUP_RAW = np.repeat(dup_raw[:, None], T, axis=1) if len(dup_raw) == N else np.zeros((N, T), bool)
gia_tu_tuong_lai = ~np.isnan(Pc) & (np.cumsum(np.nan_to_num(P) > 0, axis=1) == 0)    # giá điền ngược (lấy từ tuần sau)
KC = {
    "Thô": {
        "DD": (ban, ~np.isnan(P)),
        "DN": (ACT, ~DUP_RAW),
        "HL": (ACT, (S >= 0) & (S == np.round(S)) & (~ban | np.isnan(P) | (P > 0))),
        "NQ": (ACT, (np.isnan(P) == ~ban) & KHO_OK),
        "KT": (ACT, np.broadcast_to(LICH_OK, (N, T))),
        "CX": (ban, CX_OK),
    },
    "Sạch": {
        "DD": (ban, ~np.isnan(Pc)),
        "DN": (ACT, ~dup_sach_m),
        "HL": (ACT, (S >= 0) & (S == np.round(S)) & (np.isnan(Pc) | (Pc > 0)) & ~(Rc < 0)),
        "NQ": (ACT, (np.isnan(Pc) | (np.abs(Rc - np.where(ban, S * Pc, 0.0)) <= 1e-6 * np.maximum(1, np.abs(Rc)))) & KHO_OK),
        "KT": (ACT, LICH_OK & ~gia_tu_tuong_lai),
        "CX": (ban, CX_OK),
    },
}
KHIA_CANH = [("DD", "Đầy đủ", "Completeness", 1, "Ô có bán phải có giá (ô giá trống ở tuần không bán không tính là thiếu)."),
             ("DN", "Duy nhất", "Uniqueness", 2, "Mỗi bộ nhà bán hàng, kho, sản phẩm và tuần chỉ có một dòng."),
             ("HL", "Hợp lệ", "Validity", 3, "Số lượng là số nguyên không âm; giá > 0 khi có bán; doanh thu không âm."),
             ("NQ", "Nhất quán", "Consistency", 4, "Thô: giá trống khi và chỉ khi không bán. Sạch: doanh thu = số lượng x giá. "
                                                    "Cả hai: mỗi kho chỉ thuộc một nhà bán hàng."),
             ("KT", "Kịp thời", "Timeliness", 5, "Lịch tuần liên tục cách đều 7 ngày; giá dùng cho một tuần không được lấy từ tuần sau."),
             ("CX", "Chính xác (ước lượng)", "Accuracy", 6, "Ô có bán không thuộc đoạn số lượng lặp từ 13 tuần (R9), "
                                                             "không đột biến > 20 lần trung vị (R8), giá không nhảy > 10 lần (R7).")]

client = meta["Client"].to_numpy()
week_idx = np.arange(T)
rows = []
for pb, d in KC.items():
    for ma, (apd, dat) in d.items():
        apd = apd & ACT
        dat = dat & apd
        a = pd.DataFrame({"c": np.repeat(client, T), "t": np.tile(week_idx, N), "tong": apd.ravel().astype(np.int32),
                          "dat": dat.ravel().astype(np.int32)})
        a = a[a["tong"] > 0].groupby(["t", "c"], as_index=False)[["dat", "tong"]].sum()
        a["phien_ban"], a["ma_khia_canh"] = pb, ma
        rows.append(a)
cl = pd.concat(rows, ignore_index=True)
cl["ma_tuan"] = TUAN[cl["t"].to_numpy()].date
fact_cldl = cl.rename(columns={"c": "ma_nha_ban_hang"})[["ma_tuan", "ma_nha_ban_hang", "phien_ban", "ma_khia_canh", "dat", "tong"]]
fact_cldl["ma_nha_ban_hang"] = fact_cldl["ma_nha_ban_hang"].astype("int64")
fact_cldl[["dat", "tong"]] = fact_cldl[["dat", "tong"]].astype("int64")
luu(fact_cldl, "fact_cldl")
tong_kc = fact_cldl.groupby(["phien_ban", "ma_khia_canh"])[["dat", "tong"]].sum()
tong_kc["diem"] = tong_kc["dat"] / tong_kc["tong"]
print(tong_kc)

# ---------------------------------------------------------------- chi tiết theo CỘT dữ liệu (khóa, tuần, số lượng, giá, doanh thu)
# Cùng các luật như trên nhưng tách theo cột bị kiểm tra; hạt: 1 tuần x 1 phiên bản x 1 cột x 1 luật (số ô đạt, số ô kiểm tra).
keys_ok = (meta[KHOA].notna().all(axis=1) & (meta[KHOA] >= 0).all(axis=1)
           & (meta[KHOA] == meta[KHOA].round()).all(axis=1)).to_numpy()[:, None]
co_dong_gia = (~np.isnan(P).all(axis=1))[:, None]
thu_hai = (TUAN.dayofweek == 0)[None, :]
B = lambda m: np.broadcast_to(m, (N, T))
so_nguyen = (S >= 0) & (S == np.round(S))
LUAT_COT = [  # (cột, thứ tự, khía cạnh, quy tắc, {phiên bản: (áp dụng, đạt)})
    ("Khóa (Client, Warehouse, Product)", 1, "DD", "Ba cột khóa không trống", {"Thô": (ACT, B(keys_ok)), "Sạch": (ACT, B(keys_ok))}),
    ("Khóa (Client, Warehouse, Product)", 1, "DN", "Khóa + tuần không trùng", {"Thô": (ACT, ~DUP_RAW), "Sạch": (ACT, ~dup_sach_m)}),
    ("Khóa (Client, Warehouse, Product)", 1, "HL", "Khóa là số nguyên không âm", {"Thô": (ACT, B(keys_ok)), "Sạch": (ACT, B(keys_ok))}),
    ("Khóa (Client, Warehouse, Product)", 1, "NQ", "Kho thuộc một nhà bán hàng; khóa có trong cả file giá",
     {"Thô": (ACT, B(KHO_OK & co_dong_gia)), "Sạch": (ACT, B(KHO_OK & co_dong_gia))}),
    ("Tuần (week)", 2, "HL", "Ngày đầu tuần là thứ Hai", {"Thô": (ACT, B(thu_hai)), "Sạch": (ACT, B(thu_hai))}),
    ("Tuần (week)", 2, "KT", "Các tuần liên tục, cách nhau 7 ngày", {"Thô": (ACT, B(LICH_OK)), "Sạch": (ACT, B(LICH_OK))}),
    ("Số lượng (sales)", 3, "DD", "Ô số lượng không trống", {"Thô": (ACT, ~np.isnan(S)), "Sạch": (ACT, ~np.isnan(S))}),
    ("Số lượng (sales)", 3, "HL", "Số nguyên không âm", {"Thô": (ACT, so_nguyen), "Sạch": (ACT, so_nguyen)}),
    ("Số lượng (sales)", 3, "CX", "Không lặp y hệt từ 13 tuần (R9), không đột biến > 20 lần trung vị (R8)",
     {"Thô": (ban, ~(R9 | R8)), "Sạch": (ban, ~(R9 | R8))}),
    ("Giá (price)", 4, "DD", "Tuần có bán thì có giá", {"Thô": (ban, ~np.isnan(P)), "Sạch": (ban, ~np.isnan(Pc))}),
    ("Giá (price)", 4, "HL", "Giá > 0 khi có bán", {"Thô": (ACT, ~ban | np.isnan(P) | (P > 0)), "Sạch": (ACT, np.isnan(Pc) | (Pc > 0))}),
    ("Giá (price)", 4, "NQ", "Thô: giá trống khi và chỉ khi không bán", {"Thô": (ACT, np.isnan(P) == ~ban)}),
    ("Giá (price)", 4, "KT", "Giá không lấy từ tuần sau (điền ngược)", {"Sạch": (ACT, ~gia_tu_tuong_lai)}),
    ("Giá (price)", 4, "CX", "Giá không nhảy > 10 lần so với tuần trước (R7)", {"Thô": (ban, ~R7), "Sạch": (ban, ~R7)}),
    ("Doanh thu (revenue)", 5, "HL", "Doanh thu không âm", {"Sạch": (ACT, ~(Rc < 0))}),
    ("Doanh thu (revenue)", 5, "NQ", "Doanh thu = số lượng x giá",
     {"Sạch": (ACT, np.isnan(Pc) | (np.abs(Rc - np.where(ban, S * Pc, 0.0)) <= 1e-6 * np.maximum(1, np.abs(Rc))))}),
]
rows = []
for cot, tt_cot, kc, quy_tac, d in LUAT_COT:
    for pb, (apd, dat) in d.items():
        apd = apd & ACT
        dat = dat & apd
        rows.append(pd.DataFrame({"ma_tuan": TUAN.date, "phien_ban": pb, "cot": cot, "thu_tu_cot": np.int64(tt_cot),
                                  "ma_khia_canh": kc, "quy_tac": quy_tac, "dat": dat.sum(axis=0).astype("int64"),
                                  "tong": apd.sum(axis=0).astype("int64")}))
cldl_cot = pd.concat(rows, ignore_index=True)
cldl_cot = cldl_cot[cldl_cot["tong"] > 0]
luu(cldl_cot, "cldl_cot")
x = cldl_cot.groupby(["phien_ban", "cot", "ma_khia_canh"])[["dat", "tong"]].sum()
print((x["dat"] / x["tong"]).round(4).to_string())

dim_kc = pd.DataFrame(KHIA_CANH, columns=["ma_khia_canh", "khia_canh", "ten_tieng_anh", "thu_tu", "quy_tac"])
dim_kc["thu_tu"] = dim_kc["thu_tu"].astype("int64")
luu(dim_kc, "dim_khia_canh")
luu(pd.DataFrame({"phien_ban": ["Thô", "Sạch"], "thu_tu_phien_ban": np.array([1, 2], dtype="int64"),
                  "mo_ta": ["5 file CSV gốc (Phase 0 + Phase 1), giá 0 giữ nguyên",
                            "vn1_long.parquet: giá 0 coi là thiếu, điền giá gần nhất, doanh thu = số lượng x giá"]}),
     "dim_phien_ban")

# 14 luật trên toàn bộ dữ liệu (đã tính ở notebook 04_chat_luong_du_lieu)
luat = pd.read_csv(os.path.join(VN1, "reports", "dq", "dq_rules.csv"))
luat.columns = ["luat", "nhom", "vi_pham", "tong_kiem_tra", "phan_tram", "ghi_chu"]
luat["ma_luat"] = luat["luat"].str.extract(r"^(R\d+)")[0]
luat["thu_tu_luat"] = luat["ma_luat"].str[1:].astype("int64")
luat["ty_le_vi_pham"] = luat["phan_tram"] / 100
luat["luat"] = luat["luat"].str.replace(r"^R\d+\s+", "", regex=True)
luat["ghi_chu"] = luat["ghi_chu"].fillna("")
luu(luat[["ma_luat", "thu_tu_luat", "luat", "nhom", "vi_pham", "tong_kiem_tra", "ty_le_vi_pham", "ghi_chu"]], "cldl_luat")

# =============================================================== 2. lược đồ hình sao
D, ids_b, weeks_b, _ = base.load_data()
assert np.array_equal(ids_b, ids) and np.array_equal(weeks_b.values, TUAN.values)
GROUPS = base.GROUPS                      # smooth, erratic, intermittent, lumpy, new, dormant, no_price, chua_ra_mat

# nhãn kiểu bán tính lại đầu mỗi quý, chỉ từ dữ liệu trước tuần đó (như chiều thay đổi chậm loại 2: nhãn theo thời điểm)
q_start = [o for o in range(1, T) if TUAN[o].quarter != TUAN[o - 1].quarter]
nhan = np.full((N, T), 4, dtype=np.int64)          # mặc định: mới
for k, o in enumerate(q_start):
    st = base.series_state(o, D) if o >= 52 else None
    if st is None:                                 # trước tuần 52: chỉ cần nhóm, tính lại phần nhóm của series_state
        Q, start = D["Qh"][:, :o], D["start"]
        exists = start < o
        age = np.where(exists, o - start, 0)
        nz = Q > 0
        n_nz = nz.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_nz = Q.sum(axis=1) / n_nz
            cv2 = ((Q ** 2).sum(axis=1) / n_nz - mean_nz ** 2) / mean_nz ** 2
            adi = age / n_nz
        last_sale = np.where(n_nz > 0, o - 1 - np.argmax(nz[:, ::-1], axis=1), -1)
        zero_run = np.where(exists, np.minimum(o - 1 - last_sale, age), 0)
        has_price = ((D["Praw"][:, :o] > 0) & nz).any(axis=1)
        sb = np.where(adi < 1.32, np.where(cv2 < 0.49, 0, 1), np.where(cv2 < 0.49, 2, 3))
        g = np.where(~exists, 7, np.where(age < 26, 4, np.where(zero_run >= 26, 5, np.where(~has_price, 6, sb))))
    else:
        g = st["group"]
    g = np.where(g == 7, 4, g)                    # chưa ra mắt ở đầu quý -> mới
    end = q_start[k + 1] if k + 1 < len(q_start) else T
    nhan[:, o:end] = g[:, None]
# quý đầu tiên (07/2020) và các tuần trước q_start[0]: mọi chuỗi đều mới
fact = df[["unique_id", "week", "client", "warehouse", "product", "sales", "revenue", "price", "weeks_since_first_sale",
           "is_flat_period"]].copy()
ii = pd.Index(ids).get_indexer(fact["unique_id"])
tt = TUAN.get_indexer(fact["week"])
fact["ma_kieu_ban"] = nhan[ii, tt]
fact["co_ban"] = (fact["sales"] > 0).astype("int64")
fact["la_san_pham_moi"] = (fact["weeks_since_first_sale"] < 26).astype("int64")
fact["la_giai_doan_phang"] = fact["is_flat_period"].astype("int64")


# dự báo doanh thu 13 tuần cho 4 kỳ kiểm tra 2023: bản trộn theo nhóm (lịch sử từ tuần bán đầu) và naive
def doc_db(ten):
    d = pd.read_parquet(os.path.join(DB, ten))
    return d[d["origin"].isin(TUAN[TEST])]


db = doc_db("du_bao_to_hop_co_nhom_tu_tuan_ban_dau.parquet").rename(columns={"yhat": "du_bao"})
nv = doc_db("du_bao_thong_ke_tu_history_start_naive.parquet").rename(columns={"yhat": "du_bao_naive"})
db = db.merge(nv, on=["id", "origin", "week"])
ngoai = db.merge(fact[["unique_id", "week"]], left_on=["id", "week"], right_on=["unique_id", "week"], how="left", indicator=True)
bo = ngoai[ngoai["_merge"] == "left_only"]
print("dự báo cho ô trước tuần bán đầu (bị bỏ):", len(bo), "tổng dự báo", round(bo["du_bao"].sum(), 1))
fact = fact.merge(db[["id", "week", "du_bao", "du_bao_naive"]], left_on=["unique_id", "week"], right_on=["id", "week"], how="left")

# kiểm tra: điểm VN1 tính từ bảng fact phải khớp kết quả so sánh công bằng (52,14 và naive 65,38)
ky = {TUAN[o]: f"Kỳ {i + 1}" for i, o in enumerate(TEST)}
fact["ky"] = None
for o in TEST:
    m = (fact["week"] >= TUAN[o]) & (fact["week"] < TUAN[o] + pd.Timedelta(weeks=H))
    fact.loc[m, "ky"] = ky[TUAN[o]]


def vn1_fact(cot, mask=None):
    x = fact[fact["ky"].notna() & (fact["la_giai_doan_phang"] == 0)]
    if mask is not None:
        x = x[mask(x)]
    v = []
    for _, g in x.groupby("ky"):
        a, f = g["revenue"].fillna(0), g[cot].fillna(0)
        v.append((np.abs(f - a).sum() + abs((f - a).sum())) / a.sum() * 100)
    return np.mean(v)


print("VN1 kiểm tra từ fact: trộn theo nhóm %.2f | naive %.2f" % (vn1_fact("du_bao"), vn1_fact("du_bao_naive")))

fact_out = pd.DataFrame({
    "ma_chuoi": fact["unique_id"], "ma_tuan": fact["week"].dt.date,
    "ma_nha_ban_hang": fact["client"].astype("int64"), "ma_kho": fact["warehouse"].astype("int64"),
    "ma_san_pham": fact["product"].astype("int64"), "ma_kieu_ban": fact["ma_kieu_ban"].astype("int64"),
    "doanh_so": fact["sales"].astype("int64"), "doanh_thu": fact["revenue"].astype(float),
    "gia": fact["price"].astype(float), "co_ban": fact["co_ban"], "la_san_pham_moi": fact["la_san_pham_moi"],
    "la_giai_doan_phang": fact["la_giai_doan_phang"],
    "du_bao_doanh_thu": fact["du_bao"].astype(float), "du_bao_naive": fact["du_bao_naive"].astype(float)})
luu(fact_out, "fact_doanh_thu")

# ---------------------------------------------------------------- chiều
# lịch kéo dài thêm 13 tuần sau dữ liệu để chứa dự báo quý tới (15_du_bao_demo.py)
TUAN_X = TUAN.append(pd.date_range(TUAN[-1] + pd.Timedelta(days=7), periods=H, freq="7D"))
iso = TUAN_X.isocalendar()
ky_ten = {TUAN[o]: f"Kỳ {i + 1} ({TUAN[o]:%d/%m/%Y})" for i, o in enumerate(TEST)}
ky_cot = []
for w in TUAN_X:
    ten = ""
    for o in TEST:
        if TUAN[o] <= w < TUAN[o] + pd.Timedelta(weeks=H):
            ten = ky_ten[TUAN[o]]
    ky_cot.append(ten)
ky_cot = [k if k or w <= TUAN[-1] else f"Quý tới ({TUAN[-1] + pd.Timedelta(days=7):%d/%m/%Y})" for k, w in zip(ky_cot, TUAN_X)]
dim_tg = pd.DataFrame({
    "ma_tuan": TUAN_X.date, "nam": TUAN_X.year.astype("int64"), "quy": (TUAN_X.year * 10 + TUAN_X.quarter).astype("int64"),
    "ten_quy": [f"Q{q}/{y}" for q, y in zip(TUAN_X.quarter, TUAN_X.year)],
    "thang": (TUAN_X.year * 100 + TUAN_X.month).astype("int64"), "ten_thang": TUAN_X.strftime("%m/%Y"),
    "tuan_iso": iso.week.to_numpy().astype("int64"),
    "la_cao_diem": np.isin(iso.week.to_numpy(), [47, 48, 49, 50, 51]).astype("int64"),
    "ky_du_bao": ky_cot, "so_thu_tu_tuan": np.arange(len(TUAN_X), dtype="int64"),
    "la_tuong_lai": (TUAN_X > TUAN[-1]).astype("int64")})
luu(dim_tg, "dim_thoi_gian")

nbh = df.groupby("client").agg(so_chuoi=("unique_id", "nunique"), so_kho=("warehouse", "nunique"),
                               doanh_thu=("revenue", "sum"), phang=("is_flat_period", "any")).reset_index()
nbh = nbh.sort_values("doanh_thu", ascending=False).reset_index(drop=True)
nbh["hang"] = np.arange(1, len(nbh) + 1)
nbh["quy_mo"] = np.where(nbh["hang"] <= 5, "Lớn (top 5)", np.where(nbh["hang"] <= 15, "Vừa (6-15)", "Nhỏ"))
dim_nbh = pd.DataFrame({"ma_nha_ban_hang": nbh["client"].astype("int64"),
                        "nha_ban_hang": nbh["client"].map(lambda c: f"NBH {c:02d}"),
                        "so_chuoi": nbh["so_chuoi"].astype("int64"), "so_kho": nbh["so_kho"].astype("int64"),
                        "hang_doanh_thu": nbh["hang"].astype("int64"), "quy_mo": nbh["quy_mo"],
                        "co_giai_doan_phang": np.where(nbh["phang"], "Có", "Không")}).sort_values("ma_nha_ban_hang")
luu(dim_nbh, "dim_nha_ban_hang")

kho = df.groupby("warehouse").agg(ma_nha_ban_hang=("client", "first"), so_chuoi=("unique_id", "nunique"),
                                  so_san_pham=("product", "nunique")).reset_index()
luu(pd.DataFrame({"ma_kho": kho["warehouse"].astype("int64"), "kho": kho["warehouse"].map(lambda k: f"Kho {k:03d}"),
                  "ma_nha_ban_hang_quan_ly": kho["ma_nha_ban_hang"].astype("int64"),
                  "so_chuoi": kho["so_chuoi"].astype("int64"), "so_san_pham": kho["so_san_pham"].astype("int64")}), "dim_kho")

sp = df[df["sales"] > 0].groupby("product").agg(gia_trung_vi=("price", "median")).reset_index()
sp2 = df.groupby("product").agg(so_nha_ban_hang=("client", "nunique"), so_kho=("warehouse", "nunique"),
                                tuan_ban_dau=("first_sale_week", "min")).reset_index().merge(sp, on="product", how="left")
q = sp2["gia_trung_vi"].quantile([1 / 3, 2 / 3]).to_numpy()
sp2["bac_gia"] = np.where(sp2["gia_trung_vi"].isna(), "Không có giá",
                          np.where(sp2["gia_trung_vi"] <= q[0], "Thấp", np.where(sp2["gia_trung_vi"] <= q[1], "Trung bình", "Cao")))
luu(pd.DataFrame({"ma_san_pham": sp2["product"].astype("int64"), "san_pham": sp2["product"].map(lambda p: f"SP {p:05d}"),
                  "bac_gia": sp2["bac_gia"], "gia_trung_vi": sp2["gia_trung_vi"].astype(float),
                  "so_nha_ban_hang": sp2["so_nha_ban_hang"].astype("int64"), "so_kho": sp2["so_kho"].astype("int64"),
                  "nam_ra_mat": sp2["tuan_ban_dau"].dt.year.astype("int64")}), "dim_san_pham")

luu(pd.DataFrame({
    "ma_kieu_ban": np.arange(7, dtype="int64"),
    "kieu_ban": ["Smooth", "Erratic", "Intermittent", "Lumpy", "Mới", "Ngủ đông", "Không có giá"],
    "mo_ta": ["Bán đều, lượng ổn định", "Bán đều, lượng dao động", "Bán thưa, lượng nhỏ đều", "Bán thưa, lượng dao động",
              "Dưới 26 tuần lịch sử", "26 tuần liền không bán", "Chưa có giá hợp lệ"],
    "quy_tac": ["ADI < 1,32 và CV² < 0,49", "ADI < 1,32 và CV² ≥ 0,49", "ADI ≥ 1,32 và CV² < 0,49", "ADI ≥ 1,32 và CV² ≥ 0,49",
                "Tuổi < 26 tuần", "Chuỗi 0 từ 26 tuần", "Không có giá > 0"],
    "nhom_lon": ["Syntetos-Boylan"] * 4 + ["Nhãn cố định"] * 3}), "dim_kieu_ban")

# =============================================================== 3. chỉ số kiểu AccTEMPO cho hồi quy
# Phiên bản dữ liệu: V1 cắt giai đoạn phẳng của nhà bán hàng 0 (lịch sử từ history_start), V2 giữ toàn bộ lịch sử.
# Hội đồng mô hình: naive, GBM, Chronos-2 (đại diện mỗi họ đã chọn trên validation cho từng phiên bản).
# Pha: 4 mốc trong năm (dữ liệu mốc trước là tiền tố của mốc sau), trọng số wp = (0,4; 0,3; 0,2; 0,1) như TEMPO-DQ.
PB = {"V1 cắt giai đoạn phẳng": "tu_history_start", "V2 giữ toàn bộ lịch sử": "tu_tuan_ban_dau"}
MO_HINH = {"Naive": "thong_ke_{}_naive", "GBM": "cay_{}_gbm", "Chronos-2": None}
C2 = {"tu_history_start": "nen_tang_tu_history_start_C2_co_gia", "tu_tuan_ban_dau": "nen_tang_tu_tuan_ban_dau_C2"}
WP = [0.4, 0.3, 0.2, 0.1]
R_all, F_all, Rh = D["R"], D["F"], D["Rh"]
gstate = {o: base.series_state(o, D)["group"] for o in VAL + TEST}


def doc_fc(ten):
    d = pd.read_parquet(os.path.join(DB, f"du_bao_{ten}.parquet"))
    out = {}
    for o in VAL + TEST:
        x = d[d["origin"] == TUAN[o]]
        assert np.array_equal(x["id"].to_numpy()[::H], ids)
        out[o] = x["yhat"].to_numpy(float).reshape(N, H)
    return out


def jsd(p, q):
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    kl = lambda a, b: np.sum(np.where(a > 0, a * np.log2(np.where(a > 0, a, 1) / np.where(b > 0, b, 1)), 0))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def psi(ref, cur, bins):
    a = np.histogram(ref, bins)[0] + 0.5
    b = np.histogram(cur, bins)[0] + 0.5
    a, b = a / a.sum(), b / b.sum()
    return float(np.sum((b - a) * np.log(b / a)))


def auc(score, y):
    # AUC = P(score của ô có bán > score của ô không bán) cho score nhị phân
    pos, neg = score[y], score[~y]
    p1, n1 = pos.mean(), neg.mean()
    return p1 * (1 - n1) + 0.5 * (p1 * n1 + (1 - p1) * (1 - n1))


def lich_su(o, ls):
    # ma trận doanh thu dùng làm đầu vào tại mốc o cho phiên bản ls
    return Rh if ls == "tu_history_start" else R_all


BINS = np.r_[-0.5, np.linspace(0.01, np.log1p(R_all.max()) + 0.01, 30)]
rows = []
for pb, ls in PB.items():
    fcs = {ten: doc_fc(tep.format(ls) if tep else C2[ls]) for ten, tep in MO_HINH.items()}
    for nam, origins in (("Xác thực 2022", VAL), ("Kiểm tra 2023", TEST)):
        for p, o in enumerate(origins):
            valid = ~F_all[:, o:o + H]
            a = np.where(valid, R_all[:, o:o + H], 0.0)
            g = gstate[o]
            Rin = lich_su(o, ls)[:, :o]
            # sức khoẻ dữ liệu đầu vào tại mốc (chung cho mọi mô hình của phiên bản)
            exist = D["start"] < o if ls == "tu_history_start" else (np.cumsum(R_all[:, :o] > 0, axis=1)[:, -1] > 0)
            cur = np.log1p(Rin[exist, o - 13:o].ravel())
            ref = np.log1p(Rin[exist, o - 65:o - 13].ravel())
            ref = ref[~np.isnan(ref)]
            s_drift = max(0.0, 1 - psi(ref, cur, BINS) / 0.5)
            m_in = ACT[:, :o] & (np.arange(o)[None, :] >= (D["start"][:, None] if ls == "tu_history_start" else 0))
            s_leak = 1 - 2 * abs(auc(np.isnan(Pc[:, :o][m_in]), ban[:, :o][m_in]) - 0.5)
            fc_naive = fcs["Naive"][o]
            for mh, fc in fcs.items():
                f = np.where(valid, np.nan_to_num(fc[o], nan=0.0), 0.0)
                e = f - a
                mae, bias = np.abs(e).sum() / a.sum(), e.sum() / a.sum()
                vn1 = mae + abs(bias)
                en = np.where(valid, fc_naive, 0) - a
                vn1_naive = np.abs(en).sum() / a.sum() + abs(en.sum() / a.sum())
                v_g = []
                for c in range(5):                            # vĩ mô theo 5 nhóm (như BalancedAcc vĩ mô theo lớp)
                    m = g == c
                    if a[m].sum() > 0:
                        v_g.append(min(1.0, (np.abs(e[m]).sum() + abs(e[m].sum())) / a[m].sum()))
                s_mae, s_bias = max(0, 1 - mae), max(0, 1 - abs(bias))
                s_vimo = 1 - np.mean(v_g)
                s_skill = float(np.clip((1 - vn1 / vn1_naive + 1) / 2, 0, 1))      # như (kappa + 1) / 2, naive = 0,5
                sperf = (s_mae * s_bias * s_vimo * s_skill) ** 0.25
                tf, ta = f.sum(axis=1), a.sum(axis=1)
                s_nan = float(np.mean(np.isfinite(fc[o]) & (fc[o] >= 0)))
                s_jsd = 1 - jsd(np.histogram(np.log1p(tf), BINS)[0] + 0.5, np.histogram(np.log1p(ta), BINS)[0] + 0.5)
                sd_f, sd_a = np.std(np.log1p(tf)), np.std(np.log1p(ta))
                s_ent = min(sd_f / sd_a, sd_a / sd_f)
                s_phu = a[tf > 0].sum() / a.sum()             # phần doanh thu thật nằm ở chuỗi được dự báo > 0
                comp = [s_nan, s_jsd, s_ent, s_drift, s_phu, s_leak]
                ssan = float(np.prod(np.maximum(comp, 1e-6)) ** (1 / 6))
                m3 = sperf ** 0.6 * ssan ** 0.4
                rows.append({"phien_ban": pb, "mo_hinh": mh, "tap": nam, "pha": f"P{p + 1}", "wp": WP[p],
                             "moc": TUAN[o].date(), "vn1": vn1 * 100, "mae_pt": mae * 100, "bias_pt": bias * 100,
                             "s_mae": s_mae, "s_bias": s_bias, "s_vi_mo_nhom": s_vimo, "s_vuot_naive": s_skill,
                             "s_nan": s_nan, "s_jsd": s_jsd, "s_phan_tan": s_ent, "s_troi": s_drift, "s_phu": s_phu,
                             "s_ro_ri": s_leak, "sperf": sperf, "ssan": ssan, "m3": m3})
acc = pd.DataFrame(rows)
# ngưỡng mặt phẳng chẩn đoán: x0 = 0,75 như TEMPO-DQ; y0 = Sperf của naive trên validation (mức "vượt mốc cơ sở")
Y0 = acc[(acc["mo_hinh"] == "Naive") & (acc["tap"] == "Xác thực 2022")]["sperf"].mean()
X0 = 0.75
acc["vung"] = np.where(acc["ssan"] >= X0, np.where(acc["sperf"] >= Y0, "Q1 Phù hợp", "Q4 Khoẻ, hiệu năng thấp"),
                       np.where(acc["sperf"] >= Y0, "Q2 Hiệu năng cao, sức khoẻ thấp", "Q3 Cả hai thấp"))
acc["x0"], acc["y0"] = X0, Y0
acc["cau_hinh"] = acc["phien_ban"].str[:2] + " | " + acc["mo_hinh"] + " | " + acc["tap"].str[-4:] + " | " + acc["pha"]
acc["thu_tu_mo_hinh"] = acc["mo_hinh"].map({"Naive": 1, "GBM": 2, "Chronos-2": 3}).astype("int64")
luu(acc, "acctempo")
print("y0 =", round(Y0, 4))
m2 = acc.groupby(["phien_ban", "tap", "pha", "wp"])["m3"].mean().reset_index()
m1 = m2.assign(w=m2["wp"] * m2["m3"]).groupby(["phien_ban", "tap"])["w"].sum()
print(m1)
print(acc.groupby(["phien_ban", "tap", "mo_hinh"])[["vn1", "sperf", "ssan", "m3"]].mean().round(4))

# =============================================================== 4. bốn kiểu hỏng theo kế hoạch giám sát BT4 (mục 3.4)
# Mỗi mốc dự báo (đầu quý) tính các dấu hiệu chỉ từ dữ liệu trước mốc; Bias% theo nhóm tính khi kỳ 13 tuần đã có số thật.
fc_cuoi = doc_fc("to_hop_co_nhom_tu_tuan_ban_dau")          # mô hình cuối (trộn theo nhóm, giữ toàn bộ lịch sử)
iso_w = TUAN.isocalendar().week.to_numpy()
cao_diem = np.isin(iso_w, [47, 48, 49, 50, 51])
first = np.argmax(ACT, axis=1)
TEN_NHOM = ["Smooth", "Erratic", "Intermittent", "Lumpy", "Mới"]
rows, bias_truoc = [], None
for k, o in enumerate(VAL + TEST):
    w = slice(o - 13, o)
    sold = ban[:, w] & ACT[:, w]
    out = []
    # F1 rò rỉ: AUC của cờ "giá trống" khi đoán tuần có bán, trên ô trước mốc; giá đã điền và giá thô
    m_in = ACT[:, :o]
    auc2 = lambda x: max(x, 1 - x)                  # cờ đoán ngược chiều cũng là rò rỉ: lấy max(AUC, 1 - AUC)
    auc_dien = auc2(auc(np.isnan(Pc[:, :o][m_in]), ban[:, :o][m_in]))
    auc_tho = auc2(auc(np.isnan(P[:, :o][m_in]), ban[:, :o][m_in]))
    out += [("F1", "Rò rỉ thông tin tương lai", "AUC cờ giá trống, giá đã điền", auc_dien, 0.95, "≤", auc_dien <= 0.95),
            ("F1", "Rò rỉ thông tin tương lai", "AUC cờ giá trống, giá thô (không được dùng)", auc_tho, 0.95, "≤", auc_tho <= 0.95)]
    # F2 thiếu dữ liệu: ô có bán thiếu giá hợp lệ; số chuỗi mới so với trung bình 4 quý trước
    thieu = (np.isnan(P[:, w]) | (np.nan_to_num(P[:, w]) <= 0))[sold].mean()
    moi = lambda a, b: int(((first >= a) & (first < b)).sum())
    n_moi = moi(o - 13, o)
    tb_moi = np.mean([moi(o - 13 * (j + 1), o - 13 * j) for j in range(1, 5) if o - 13 * (j + 1) >= 0])
    out += [("F2", "Thiếu dữ liệu", "Tỷ lệ ô có bán thiếu giá hợp lệ, 13 tuần trước mốc", thieu, 0.01, "≤", thieu <= 0.01),
            ("F2", "Thiếu dữ liệu", "Số chuỗi mới / trung bình 4 quý trước", n_moi / tb_moi, 1.5, "≤", n_moi / tb_moi <= 1.5)]
    # F3 trôi dữ liệu: PSI doanh thu và giá (ô có bán) giữa 13 tuần trước mốc và 52 tuần trước đó
    ref_w = slice(max(0, o - 65), o - 13)
    r_cur = np.log1p(R_all[:, w][sold]); r_ref = np.log1p(R_all[:, ref_w][ban[:, ref_w] & ACT[:, ref_w]])
    rb = np.quantile(r_ref, np.linspace(0, 1, 11)); rb[0], rb[-1] = -np.inf, np.inf
    p_cur = np.log(Pc[:, w][sold & (Pc[:, w] > 0)]); pr = Pc[:, ref_w][ban[:, ref_w] & ACT[:, ref_w] & (Pc[:, ref_w] > 0)]
    p_ref = np.log(pr); pb_ = np.quantile(p_ref, np.linspace(0, 1, 11)); pb_[0], pb_[-1] = -np.inf, np.inf
    psi_r, psi_p = psi(r_ref, r_cur, rb), psi(p_ref, p_cur, pb_)
    out += [("F3", "Dữ liệu trôi theo thời gian", "PSI doanh thu tuần (ô có bán)", psi_r, 0.25, "≤", psi_r <= 0.25),
            ("F3", "Dữ liệu trôi theo thời gian", "PSI giá (ô có bán)", psi_p, 0.25, "≤", psi_p <= 0.25)]
    # Bias% theo nhóm của kỳ này (mô hình cuối); vượt ngưỡng khi |Bias| > 5 hai kỳ liền hoặc đổi dấu và |Bias| > 5
    valid = ~F_all[:, o:o + H]
    a = np.where(valid, R_all[:, o:o + H], 0.0); f = np.where(valid, fc_cuoi[o], 0.0)
    g = gstate[o]
    bias_g = np.array([(f[g == c].sum() - a[g == c].sum()) / a[g == c].sum() * 100 if a[g == c].sum() > 0 else 0.0
                       for c in range(5)])
    if bias_truoc is None or k == len(VAL):          # đầu mỗi năm đánh giá không so với kỳ trước
        n_vuot = 0
    else:
        n_vuot = int(sum(((abs(b) > 5) & (abs(bt) > 5)) | ((np.sign(b) != np.sign(bt)) & (abs(b) > 5))
                         for b, bt in zip(bias_g, bias_truoc)))
    bias_truoc = bias_g
    worst = int(np.argmax(np.abs(bias_g)))
    out += [("F3", "Dữ liệu trôi theo thời gian", f"Số nhóm Bias% vượt ±5 hai kỳ liền hoặc đổi dấu (lớn nhất: {TEN_NHOM[worst]} "
             f"{bias_g[worst]:+.1f}%)", float(n_vuot), 0, "≤", n_vuot == 0)]
    # F4 giá trị mục tiêu bị nhiễu: đoạn lặp và đột biến ngoài mùa cao điểm
    lap = R9[:, w][sold].mean()
    dot = (R8[:, w] & ~cao_diem[None, w])[sold].mean()
    out += [("F4", "Giá trị mục tiêu bị nhiễu", "Tỷ lệ ô có bán thuộc đoạn lặp từ 13 tuần", lap, 0.01, "≤", lap <= 0.01),
            ("F4", "Giá trị mục tiêu bị nhiễu", "Tỷ lệ ô đột biến > 20 lần ngoài tuần 47-51", dot, 0.002, "≤", dot <= 0.002)]
    for ma, ten, cs, gt, ng, ss, ok in out:
        rows.append({"moc": TUAN[o].date(), "ten_moc": f"{TUAN[o]:%d/%m/%Y}", "thu_tu_moc": k + 1,
                     "tap": "Xác thực 2022" if o in VAL else "Kiểm tra 2023",
                     "ma_kieu_hong": ma, "kieu_hong": f"{ma} {ten}", "chi_so": cs.split(" (lớn nhất")[0],
                     "chi_tiet": cs, "gia_tri": float(gt), "nguong": float(ng), "dieu_kien": f"{ss} {ng:g}",
                     "dat": int(bool(ok))})
kh = pd.DataFrame(rows)
kh["thu_tu_moc"] = kh["thu_tu_moc"].astype("int64")
kh["dat"] = kh["dat"].astype("int64")
HANH_DONG = {"F1": "Loại đặc trưng, tính lại mọi đặc trưng chỉ từ dữ liệu trước mốc",
             "F2": "Cảnh báo nguồn dữ liệu, điền giá bằng giá gần nhất trước mốc",
             "F3": "Huấn luyện lại với dữ liệu gần nhất",
             "F4": "Gắn cờ để mô hình biết đoạn đó không phải doanh số thật"}
kh["hanh_dong"] = kh["ma_kieu_hong"].map(HANH_DONG)
kh["trang_thai"] = np.where(kh["dat"] == 1, "Đạt", "Vượt ngưỡng")
kh["chi_so_nguong"] = kh["chi_so"] + " (" + kh["dieu_kien"] + ")"
kh["tham_chieu"] = kh["chi_so"].str.contains("giá thô").astype("int64")     # dòng minh hoạ, không tính vào cảnh báo
kh["thu_tu_chi_so"] = kh.groupby("moc").cumcount().astype("int64") + 1
luu(kh, "giam_sat_kieu_hong")
print(kh.pivot_table(index="chi_so", columns="ten_moc", values="gia_tri", sort=False).round(4).to_string())
print(kh[["ten_moc", "chi_tiet"]][kh["ma_kieu_hong"].eq("F3") & kh["chi_tiet"].str.startswith("Số nhóm")].to_string())
