# -*- coding: utf-8 -*-
"""Kịch bản bổ sung của đồ án VN1 (DS317, Nhóm 8), chạy trên đúng pipeline của mô hình cuối (VN1 52,14).

Chạy:  python kich_ban/chay_kich_ban.py            khoảng 2 đến 4 giờ. Bị ngắt thì chạy lại đúng lệnh này, phần đã xong được giữ.
       python kich_ban/chay_kich_ban.py --thu      chạy thử 5-10 phút để kiểm tra máy (ít dữ liệu, số KHÔNG dùng để báo cáo)
       thêm --chi B1 B4 để chỉ chạy vài kịch bản; --khong-c2-dong-hanh để bỏ phần Chronos-2 có biến đồng hành.

Mỗi biến thể chỉ đổi đúng một thứ so với bản gốc. Chronos-2, naive, TSB và trọng số trộn theo nhóm giữ nguyên; chỉ phần GBM
được huấn luyện lại. Mọi biến thể được chấm bằng cùng một hàm VN1, trên cùng doanh thu thực tế.
  B0  bản gốc: mô hình cuối, 3 seed x 8 mốc (seed 0 ở 4 mốc 2023 phải ra khoảng 52,14)
  A1  tầm dự báo: chấm lại B0 theo tuần 1-4, 5-8, 9-13
  A2  huấn luyện lại: mô hình đầu 2023 dùng cả năm, hoặc train lại mỗi 2 quý, so với train lại mỗi quý
  B1  điền khuyết giá: không điền, chỉ điền tới, trung vị các giá trước đó của chuỗi (gốc: điền tới rồi lui)
  B2  ngoại lai: thay tuần đột biến bằng trung bình 13 tuần trước, kẹp về 20 lần trung vị (gốc: giữ nguyên)
  B3  chung hay riêng: bỏ cột nhóm, mỗi nhóm một mô hình (gốc: một mô hình chung có cột nhóm)
  B4  làm giàu (BT6): +N thông tin nhóm, +H giá trị hồi quy, +N+H; kèm kiểm tra rò rỉ và Chronos-2 có biến đồng hành
Mặc định mọi biến thể chạy đủ các seed trên cả 8 mốc (4 xác thực 2022, 4 kiểm tra 2023). Biến thể được chọn của mỗi kịch bản
là biến thể có VN1 xác thực thấp nhất; kết luận theo luật chốt trước ở BT6 (điểm kiểm tra chỉ để xem có đi cùng chiều không).
Thêm --sang-loc để chạy kiểu tiết kiệm: chỉ biến thể tốt nhất mỗi kịch bản mới chạy thêm seed và chấm kiểm tra.
Kết quả: ket_qua_kich_ban/BANG_TONG_HOP.md, các file .csv, nhat_ky.txt và ket_qua_gui_lai.zip (file cần gửi lại).
Mô hình của từng biến thể: mo_hinh_kich_ban/. Dự báo: ket_qua_kich_ban/du_bao/.
"""
import argparse
import gc
import importlib.util
import json
import os
import shutil
import sys
import time
import warnings
import zipfile

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore", category=RuntimeWarning)
T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def nap(ten, duong_dan):
    spec = importlib.util.spec_from_file_location(ten, duong_dan)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


lm = nap("luu_mo_hinh", os.path.join(ROOT, "scripts", "14_luu_mo_hinh.py"))   # kéo theo b1_thanh_phan, 07_forecast_v2, 06_forecast
v2, base, H = lm.v2, lm.base, lm.H

ap = argparse.ArgumentParser()
ap.add_argument("--thu", action="store_true", help="chạy thử nhanh để kiểm tra máy, số không dùng được")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--nguong-nhieu", type=float, default=0.8, help="mức dao động điểm VN1 theo seed của bản gốc")
ap.add_argument("--chi", nargs="*", default=None, help="chỉ chạy các kịch bản này, ví dụ: --chi B1 B4")
ap.add_argument("--khong-c2-dong-hanh", action="store_true", help="bỏ phần Chronos-2 có biến đồng hành")
ap.add_argument("--giu-cache", action="store_true", help="không xóa cache đặc trưng (tốn vài GB)")
ap.add_argument("--sang-loc", action="store_true", help="chỉ chạy đủ seed và chấm kiểm tra cho biến thể tốt nhất mỗi kịch bản")
ARGS = ap.parse_args()

CFG = dict(lm.CFG)
TRAIN_MIN, TRAIN_STEP, MAX_ROWS = v2.TRAIN_MIN, v2.TRAIN_STEP, v2.MAX_ROWS
VAL, TEST = list(base.VAL_ORIGINS), list(base.TEST_ORIGINS)
SEEDS = list(range(ARGS.seeds))
HAU_TO = ""
if ARGS.thu:
    VAL, TEST, SEEDS = VAL[:1], TEST[:2], [0, 1]
    TRAIN_STEP, MAX_ROWS, CFG["iters"] = 9, 60_000, 20
    HAU_TO = "_thu"
ORIG = VAL + TEST
KQ = os.path.join(ROOT, "ket_qua_kich_ban" + HAU_TO)
MHK = os.path.join(ROOT, "mo_hinh_kich_ban" + HAU_TO)
CR = os.path.join(ROOT, "_cache_kich_ban" + HAU_TO)
C2_DIR = os.path.join(KQ, "_chronos2")
for _d in (KQ, MHK, CR, C2_DIR):
    os.makedirs(_d, exist_ok=True)
NGUONG = ARGS.nguong_nhieu
TEN_NHOM = ["smooth", "erratic", "intermittent", "lumpy", "new"]
SO_CU = {"vn1_tron_kt": 52.14, "vn1_gbm_kt": 56.62, "vn1_c2_kt": 55.16, "vn1_tron_xt": 58.12, "vn1_gbm_xt": 58.08, "vn1_c2_xt": 63.22}

_LOG = open(os.path.join(KQ, "nhat_ky.txt"), "a", encoding="utf-8")


def log(*a):
    dong = f"[{time.strftime('%d/%m %H:%M:%S')} | {(time.time() - T0) / 60:6.1f} phút] " + " ".join(str(x) for x in a)
    print(dong, flush=True)
    _LOG.write(dong + "\n")
    _LOG.flush()


# ------------------------------------------------------------------ bảng kết quả, ghi từng dòng để chạy tiếp được
CT = os.path.join(KQ, "ket_qua_chi_tiet.csv")
DONE = set()
if os.path.exists(CT):
    _ct = pd.read_csv(CT)
    DONE = set(zip(_ct["bien_the"].astype(str), _ct["seed"].astype(str), _ct["moc"].astype(str)))


def da_xong(bt, seed, o):
    return (bt, str(seed), str(o)) in DONE


def ghi_dong(row):
    pd.DataFrame([row]).to_csv(CT, mode="a", header=not os.path.exists(CT), index=False, encoding="utf-8")
    DONE.add((row["bien_the"], str(row["seed"]), str(row["moc"])))


def doc_ct():
    return pd.read_csv(CT) if os.path.exists(CT) else pd.DataFrame(columns=["bien_the", "seed", "moc", "vn1_tron"])


# ------------------------------------------------------------------ dữ liệu và các thành phần giữ cố định
log("=" * 78)
log(f"Bắt đầu{' CHẠY THỬ' if ARGS.thu else ''}: scikit-learn {sklearn.__version__}, python {sys.version.split()[0]}, seed {SEEDS}")
if sklearn.__version__ != "1.8.0":
    log("CẢNH BÁO: mô hình cuối dùng scikit-learn 1.8.0; bản khác có thể cho số lệch. Chạy cai_dat.bat để cài đúng bản.")
D, ids, weeks = lm.nap_du_lieu()          # lịch sử từ tuần bán đầu tiên (giữ giai đoạn phẳng), giống mô hình cuối
D_chuan = base.load_data()[0]             # dùng để xếp nhóm khi trộn, giống demo
N, T = D["Rh"].shape
TS = json.load(open(os.path.join(ROOT, "mo_hinh", "trong_so_tron.json"), encoding="utf-8"))
store = {o: v2.init_store(o, D) for o in ORIG}
nhom = {o: base.series_state(o, D_chuan)["group"] for o in ORIG}


def ngay(o):
    return str(weeks[o].date())


log(f"Dữ liệu: {N:,} chuỗi x {T} tuần; xác thực {[ngay(o) for o in VAL]}; kiểm tra {[ngay(o) for o in TEST]}")

_PIPE = {}
C2_THAY = []


def pipe_c2():
    if "p" not in _PIPE:
        _PIPE["p"] = lm.nap_chronos2()
        import torch
        log(f"Đã nạp Chronos-2, GPU: {torch.cuda.is_available()}")
    return _PIPE["p"]


def c2_goc(o):
    """Dự báo trung vị của Chronos-2 ở mốc o: đọc bản đã lưu của mô hình cuối nếu dữ liệu khớp, không thì chạy và lưu lại."""
    tep_mh = os.path.join(ROOT, "mo_hinh", f"chronos2_{o}.npz")
    if os.path.exists(tep_mh) and str(np.load(tep_mh)["van_tay"]) == lm.van_tay_moc(D, o):
        return np.load(tep_mh)["q"][1]
    tep = os.path.join(C2_DIR, f"c2_{o}.npz")
    if os.path.exists(tep):
        return np.load(tep)["q"][1]
    try:
        t1 = time.time()
        q = lm.du_bao_chronos2(pipe_c2(), D, o)
    except Exception as e:
        if not ARGS.thu:
            raise SystemExit(f"Không chạy được Chronos-2 ({e}). Chạy cai_dat.bat (cần Internet để tải trọng số) rồi chạy lại.")
        log(f"CHẠY THỬ: không có Chronos-2 ({type(e).__name__}), tạm dùng trung bình 13 tuần cho mốc {ngay(o)}")
        C2_THAY.append(o)
        return store[o]["fc"]["mean13"]
    np.savez_compressed(tep, q=q)
    log(f"Chronos-2 mốc {ngay(o)}: {time.time() - t1:.0f}s")
    return q[1]


C2 = {o: c2_goc(o) for o in ORIG}


def tron(o, gbm, c2=None):
    """Trộn theo nhóm Syntetos-Boylan với trọng số của mô hình cuối (giống scripts/15_du_bao_demo.py)."""
    tp = {"gbm": gbm, "C2": C2[o] if c2 is None else c2, "naive": store[o]["fc"]["naive"],
          "tsb_a0.2": store[o]["fc"]["tsb_a0.2"], "mean13": store[o]["fc"]["mean13"]}
    out = sum(w * tp[k] for k, w in TS["chung"].items())
    for code, ten in enumerate(TEN_NHOM):
        m = nhom[o] == code
        out[m] = sum(w * tp[k][m] for k, w in TS["theo_nhom"][ten].items())
    return out


def cham(o, f, mask=None):
    """(VN1, MAE%, Bias%) của một kỳ 13 tuần, cùng hàm chấm của nhóm (06_forecast.score)."""
    sc = base.score({o: store[o]}, [o], lambda _: f, None if mask is None else (lambda _: mask))
    if sc["wmape"] is None:
        return np.nan, np.nan, np.nan
    return (sc["wmape"] + abs(sc["bias"])) * 100, sc["wmape"] * 100, sc["bias"] * 100


TAM = (("tuần 1-4", "t1_4", slice(0, 4)), ("tuần 5-8", "t5_8", slice(4, 8)), ("tuần 9-13", "t9_13", slice(8, 13)))


def vn1_cot(o, f, hs):
    st = store[o]
    v = st["valid"][:, hs]
    a = np.where(v, st["actual"][:, hs], 0.0)
    e = np.where(v, f[:, hs] - st["actual"][:, hs], 0.0)
    tong = a.sum()
    return ((np.abs(e).sum() + abs(e.sum())) / tong * 100, np.abs(e).sum() / tong * 100, e.sum() / tong * 100)


def danh_gia(o, gbm):
    f = tron(o, gbm)
    r = dict(zip(["vn1_tron", "mae_tron", "bias_tron"], cham(o, f)))
    r.update(zip(["vn1_gbm", "mae_gbm", "bias_gbm"], cham(o, gbm)))
    for code, ten in enumerate(TEN_NHOM):
        r[f"vn1_{ten}"] = cham(o, f, nhom[o] == code)[0]
    for _, k, hs in TAM:
        r[f"vn1_{k}"] = vn1_cot(o, f, hs)[0]
    return r


# ------------------------------------------------------------------ tuần đột biến (nhân quả) và các bản dữ liệu
_DB = {}


def lay_dot_bien(Dv, khoa, he_so=20, toi_thieu=4):
    """Tuần đột biến: số lượng > 20 lần trung vị các tuần có bán TRƯỚC đó của chuỗi (cần ít nhất 4 tuần), không nhìn tương lai."""
    if khoa not in _DB:
        Q = Dv["Qh"]
        Qs = np.where(Q > 0, Q, np.nan)
        S = np.zeros(Q.shape, bool)
        NG = np.full(Q.shape, np.nan)
        for w in range(toi_thieu, Q.shape[1]):
            r = np.flatnonzero(Q[:, w] > 0)
            if len(r) == 0:
                continue
            prev = Qs[r, :w]
            ok = (~np.isnan(prev)).sum(axis=1) >= toi_thieu
            nguong = he_so * np.nanmedian(prev, axis=1)
            NG[r, w] = np.where(ok, nguong, np.nan)
            S[r, w] = ok & (Q[r, w] > nguong)
        _DB[khoa] = (S, NG)
    return _DB[khoa]


_DV = {}


def du_lieu(fs):
    """Bản dữ liệu GBM nhìn thấy. Điểm luôn chấm trên doanh thu thực tế gốc (store), nên mọi biến thể so được với nhau."""
    if fs in ("goc", "lam_giau"):
        return D
    if fs in _DV:
        return _DV[fs]
    Dv = dict(D)
    hist = np.arange(T)[None, :] >= D["start"][:, None]
    if fs.startswith("gia_"):
        praw = np.where(D["Praw"] > 0, D["Praw"], np.nan)
        if fs == "gia_khong_dien":
            P = praw
        elif fs == "gia_chi_dien_toi":
            P = pd.DataFrame(praw).ffill(axis=1).to_numpy()
        else:          # gia_trung_vi: trung vị các giá đã biết tính đến tuần đó (không dùng giá sau), giữ nguyên giá đã biết
            P = np.where(np.isnan(praw), pd.DataFrame(praw.T).expanding(min_periods=1).median().to_numpy().T, praw)
        Dv["P"] = np.where(hist, P, np.nan)
        Dv["Rh"] = np.where(hist & (D["Qh"] > 0), D["Qh"] * np.nan_to_num(P), 0.0)
        ten_cach = {"gia_khong_dien": "để trống", "gia_chi_dien_toi": "chỉ điền tới", "gia_trung_vi": "trung vị các giá trước đó"}[fs]
        log(f"{fs}: giá {ten_cach}; doanh thu lịch sử tính lại từ giá này")
    elif fs.startswith("nl_"):
        S, NG = lay_dot_bien(D, "goc")
        if fs == "nl_thay_ngoai_mua":      # BỔ SUNG: giữ đột biến ở tuần ISO 47-51 (mùa cao điểm là nhu cầu thật), chỉ sửa đột biến ngoài mùa
            tuan_iso = pd.DatetimeIndex(np.asarray(weeks)).isocalendar().week.to_numpy()
            S = S & ~((tuan_iso >= 47) & (tuan_iso <= 51))[None, :]
        Qh, Rh = D["Qh"].copy(), D["Rh"].copy()
        ii, ww = np.nonzero(S)
        if fs in ("nl_thay_tb13", "nl_thay_ngoai_mua"):
            for i, w in zip(ii, ww):
                lo = max(int(D["start"][i]), w - 13)
                if w > lo:
                    Qh[i, w] = D["Qh"][i, lo:w].mean()
                    Rh[i, w] = D["Rh"][i, lo:w].mean()
        else:
            Qh[ii, ww] = NG[ii, ww]
            Rh[ii, ww] = NG[ii, ww] * np.nan_to_num(D["P"][ii, ww])
        Dv["Qh"], Dv["Rh"] = Qh, Rh
        log(f"{fs}: sửa {len(ii):,} tuần đột biến trong dữ liệu đầu vào và nhãn huấn luyện")
    _DV[fs] = Dv
    return Dv


# ------------------------------------------------------------------ gói làm giàu N (thông tin nhóm) và H (giá trị hồi quy)
EXTRA_N = ["n_kc_adi", "n_kc_cv2", "n_mv_nhom", "n_cum_km", "n_kc_tam", "n_dot_bien_52", "n_phang_52"]
EXTRA_H = ["h_doc_26", "h_doc_52", "h_du_4", "h_he_so_co_gian", "h_co_gian_hien_tai", "h_tsb", "h_ses"]
COT_TOM_TAT = ["log_scale", "nz52", "adi", "cv2", "q4_share", "log_price", "trend_13_52", "std13"]
T_KMEANS = base.VAL_ORIGINS[0] - H        # K-means khớp một lần ở mốc này (trước mọi mốc dự báo), các mốc sau gán vào tâm gần nhất
_KM = {}


def lay_kmeans(Dv, khoa):
    if khoa not in _KM:
        cols, X, _, _, _ = v2.features(T_KMEANS, Dv, False)
        Z = X[::H][:, [cols.index(c) for c in COT_TOM_TAT]].astype(np.float64)
        med = np.nanmedian(Z, axis=0)
        Z = np.where(np.isnan(Z), med, Z)
        mu, sd = Z.mean(axis=0), Z.std(axis=0) + 1e-9
        km = KMeans(n_clusters=5, n_init=10, random_state=0).fit((Z - mu) / sd)
        _KM[khoa] = (med, mu, sd, km)
    return _KM[khoa]


def mua_vu_nhom(t, Dv, g):
    """Hệ số mùa vụ của từng nhóm cho 13 tuần sau mốc t: doanh thu của nhóm cùng kỳ năm trước / mức nền 13 tuần trước đó."""
    if t < 65:
        return np.full((8, H), np.nan)
    co = Dv["start"] <= t - 65
    tot = np.stack([Dv["Rh"][co & (g == c)].sum(axis=0) for c in range(8)])
    nen = tot[:, t - 65:t - 52].mean(axis=1)
    f = tot[:, t - 52:t - 52 + H] / np.where(nen > 0, nen, np.nan)[:, None]
    return np.clip(np.nan_to_num(f, nan=1.0), 0.5, 3.0)


def xu_huong(Ri, s, a):
    """Hồi quy tuyến tính doanh thu (chia quy mô) theo thời gian trên các tuần của Ri thuộc lịch sử: (độ dốc, hệ số chặn, Y, mặt nạ)."""
    w = Ri.shape[1]
    Y = Ri / s[:, None]
    x = np.arange(w, dtype=float)[None, :]
    m = (np.arange(w)[None, :] >= (w - np.minimum(a, w))[:, None]).astype(float)
    sw, sx, sy = m.sum(axis=1), (m * x).sum(axis=1), (m * Y).sum(axis=1)
    sxx, sxy = (m * x * x).sum(axis=1), (m * x * Y).sum(axis=1)
    den = sxx - sx * sx / np.maximum(sw, 1)
    ok = (sw >= 8) & (den > 0)
    b = np.where(ok, (sxy - sx * sy / np.maximum(sw, 1)) / np.where(den > 0, den, 1), np.nan)
    a0 = np.where(ok, (sy - b * sx) / np.maximum(sw, 1), np.nan)
    return b, a0, Y, m


def co_gian_theo_nha_ban(t, Dv, cua_so=104):
    """Độ co giãn theo giá của từng nhà bán hàng: hồi quy log lượng bán theo log giá (đã trừ trung bình từng chuỗi), 104 tuần trước mốc."""
    lo = max(0, t - cua_so)
    Q, P = Dv["Qh"][:, lo:t], Dv["Praw"][:, lo:t]
    ok = (Q > 0) & (P > 0)
    lq = np.where(ok, np.log(np.where(ok, Q, 1.0)), np.nan)
    lp = np.where(ok, np.log(np.where(ok, P, 1.0)), np.nan)
    dx = lp - np.nanmean(lp, axis=1, keepdims=True)
    dy = lq - np.nanmean(lq, axis=1, keepdims=True)
    sxy, sxx = np.nansum(dx * dy, axis=1), np.nansum(dx * dx, axis=1)
    use = ok.sum(axis=1) >= 3
    c = Dv["client"]
    nc = int(c.max()) + 1
    Sxy = np.bincount(c[use], weights=sxy[use], minlength=nc)
    Sxx = np.bincount(c[use], weights=sxx[use], minlength=nc)
    return np.clip(np.where(Sxx > 1e-6, Sxy / np.maximum(Sxx, 1e-12), 0.0), -5, 1)


def them_cot(t, Dv, cols, X, idx, s, khoa):
    """14 cột làm giàu cho các chuỗi idx ở mốc t, chỉ dùng dữ liệu trước mốc."""
    st = base.series_state(t, Dv)
    g, a = st["group"], st["age"][idx]
    one = X[::H]
    ps = {"n_kc_adi": np.clip(np.log(np.minimum(st["adi"][idx], 60) / 1.32), -3, 4),
          "n_kc_cv2": np.clip(np.log((np.nan_to_num(st["cv2"][idx]) + 1e-3) / 0.49), -6, 4)}
    med, mu, sd, km = lay_kmeans(Dv, khoa)
    Z = one[:, [cols.index(c) for c in COT_TOM_TAT]].astype(np.float64)
    dist = km.transform((np.where(np.isnan(Z), med, Z) - mu) / sd)
    ps["n_cum_km"], ps["n_kc_tam"] = dist.argmin(axis=1).astype(float), dist.min(axis=1)
    S = lay_dot_bien(Dv, "goc" if Dv is D else khoa)[0]
    ps["n_dot_bien_52"] = S[idx, max(0, t - 52):t].sum(axis=1).astype(float)
    ps["n_phang_52"] = Dv["F"][idx, max(0, t - 52):t].mean(axis=1)
    w26, w52 = min(26, t), min(52, t)
    ps["h_doc_26"] = xu_huong(Dv["Rh"][idx, t - w26:t], s, a)[0]
    b52, a52, Y, m = xu_huong(Dv["Rh"][idx, t - w52:t], s, a)
    x = np.arange(w52, dtype=float)[None, :]
    ps["h_doc_52"] = b52
    ps["h_du_4"] = np.nanmean(np.where(m > 0, Y - (a52[:, None] + b52[:, None] * x), np.nan)[:, -4:], axis=1)
    e = co_gian_theo_nha_ban(t, Dv)[Dv["client"][idx]]
    ps["h_he_so_co_gian"] = e
    ps["h_co_gian_hien_tai"] = e * np.log(np.nan_to_num(one[:, cols.index("price_rel")].astype(np.float64), nan=1.0))
    sf = base.smoothing_family(t, Dv, 0.2)
    gia = np.nan_to_num(Dv["P"][idx, t - 1])
    ps["h_tsb"], ps["h_ses"] = sf["tsb"][idx] * gia / s, sf["ses"][idx] * gia / s
    mv = mua_vu_nhom(t, Dv, g)[g[idx]]
    X2 = np.empty((len(idx) * H, len(EXTRA_N) + len(EXTRA_H)), dtype=np.float32)
    for j, k in enumerate(EXTRA_N + EXTRA_H):
        X2[:, j] = mv.ravel() if k == "n_mv_nhom" else np.repeat(ps[k], H)
    return EXTRA_N + EXTRA_H, X2


def tinh_dt(t, fs, Dv, with_target=True, khoa=None):
    cols, X, y, idx, s = v2.features(t, Dv, with_target)
    if fs == "lam_giau":
        c_them, X2 = them_cot(t, Dv, cols, X, idx, s, khoa or fs)
        cols, X = cols + c_them, np.hstack([X, X2])
    return cols, X, y, idx, s


# ------------------------------------------------------------------ cache đặc trưng, tập huấn luyện, mô hình
def xay_cache(fs, moc_max):
    d = os.path.join(CR, fs)
    os.makedirs(d, exist_ok=True)
    ts = sorted(set(range(TRAIN_MIN, moc_max - H + 1, TRAIN_STEP)) | {o for o in ORIG if o <= moc_max})
    can = [t for t in ts if not os.path.exists(os.path.join(d, f"xong_{t}"))]
    if not can:
        return
    t1 = time.time()
    Dv = du_lieu(fs)
    tep_cot = os.path.join(d, "cot.json")
    for t in can:
        cols, X, y, idx, s = tinh_dt(t, fs, Dv)
        for ten, arr in (("X", X.astype(np.float32)), ("y", y), ("s", s), ("idx", idx)):
            np.save(os.path.join(d, f"{ten}_{t}.npy"), arr)
        if os.path.exists(tep_cot):
            assert json.load(open(tep_cot, encoding="utf-8")) == cols, "danh sách cột đổi giữa các mốc"
        else:
            json.dump(cols, open(tep_cot, "w", encoding="utf-8"))
        open(os.path.join(d, f"xong_{t}"), "w").close()
    log(f"Cache đặc trưng '{fs}': {len(can)} mốc, {len(cols)} cột, {time.time() - t1:.0f}s")


def cot(fs):
    return json.load(open(os.path.join(CR, fs, "cot.json"), encoding="utf-8"))


def tap_huan_luyen(fs, o, seed):
    """Giống hệt v2.training_set: các mốc huấn luyện <= o - 13, lấy mẫu tối đa MAX_ROWS dòng theo seed."""
    d = os.path.join(CR, fs)
    ts = list(range(TRAIN_MIN, o - H + 1, TRAIN_STEP))
    rng = np.random.default_rng(seed + o)
    sizes = []
    for t in ts:
        a_ = np.load(os.path.join(d, f"y_{t}.npy"), mmap_mode="r")
        sizes.append(a_.shape[0])
        del a_
    frac = min(1.0, MAX_ROWS / sum(sizes))
    Xs, ys, ws = [], [], []
    for t, m in zip(ts, sizes):
        keep = np.flatnonzero(rng.random(m) < frac) if frac < 1 else np.arange(m)
        Xs.append(np.array(np.load(os.path.join(d, f"X_{t}.npy"), mmap_mode="r")[keep]))
        ys.append(np.array(np.load(os.path.join(d, f"y_{t}.npy"), mmap_mode="r")[keep]))
        ws.append(np.repeat(np.load(os.path.join(d, f"s_{t}.npy")), H)[keep])
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws)


def nap_moc(fs, o):
    d = os.path.join(CR, fs)
    return (np.load(os.path.join(d, f"X_{o}.npy")), np.load(os.path.join(d, f"idx_{o}.npy")),
            np.load(os.path.join(d, f"s_{o}.npy")))


def fit(X, y, w, dung, seed):
    """Cùng cấu hình GBM của mô hình cuối (14_luu_mo_hinh.mo_hinh_moi('tb')), chỉ đổi random_state theo seed."""
    weight = w ** CFG["p"]
    weight = weight / weight.mean()
    cat = [dung.index(c) for c in ("group", "client", "n_cum_km") if c in dung]
    m = HistGradientBoostingRegressor(loss=CFG["loss"], max_iter=CFG["iters"], learning_rate=CFG["lr"], max_leaf_nodes=CFG["leaves"],
                                      min_samples_leaf=CFG["min_leaf"], l2_regularization=1.0, categorical_features=cat or None,
                                      random_state=seed)
    m.fit(X, np.clip(y, 0, 30), sample_weight=weight)
    return m


def chon_cot(X, di):
    return X if len(di) == X.shape[1] and di == list(range(X.shape[1])) else X[:, di]


BT = {
    "B0_goc": {"kb": "B0", "fs": "goc", "cot": lambda c: c, "mo_ta": "Bản gốc: mô hình cuối"},
    "B1_khong_dien": {"kb": "B1", "fs": "gia_khong_dien", "cot": lambda c: c, "mo_ta": "Giá không điền, để trống"},
    "B1_chi_dien_toi": {"kb": "B1", "fs": "gia_chi_dien_toi", "cot": lambda c: c, "mo_ta": "Giá chỉ điền tới, không điền lui"},
    "B1_trung_vi": {"kb": "B1", "fs": "gia_trung_vi", "cot": lambda c: c, "mo_ta": "Giá điền bằng trung vị các giá trước đó của chuỗi"},
    "B2_thay_tb13": {"kb": "B2", "fs": "nl_thay_tb13", "cot": lambda c: c, "mo_ta": "Thay tuần đột biến bằng trung bình 13 tuần trước"},
    "B2_kep_nguong": {"kb": "B2", "fs": "nl_kep_nguong", "cot": lambda c: c, "mo_ta": "Kẹp tuần đột biến về 20 lần trung vị"},
    "B2_thay_ngoai_mua": {"kb": "B2", "fs": "nl_thay_ngoai_mua", "cot": lambda c: c,
                          "mo_ta": "Giữ đột biến tuần 47-51, chỉ thay đột biến ngoài mùa bằng trung bình 13 tuần (thêm sau khi xem kết quả)"},
    "B3_bo_cot_nhom": {"kb": "B3", "fs": "goc", "cot": lambda c: [x for x in c if x != "group"], "mo_ta": "Một mô hình chung, bỏ cột nhóm"},
    "B3_moi_nhom": {"kb": "B3", "fs": "goc", "cot": lambda c: c, "theo_nhom": True, "mo_ta": "Mỗi nhóm kiểu nhu cầu một mô hình"},
    "B3_hai_mo_hinh": {"kb": "B3", "fs": "goc", "cot": lambda c: c, "theo_nhom": True, "gop_nhom": [[0, 1], [2, 3, 4]],
                       "mo_ta": "Hai mô hình: bán đều (smooth, erratic) và bán thưa hoặc mới (intermittent, lumpy, new) (thêm sau khi xem kết quả)"},
    "B4_them_N": {"kb": "B4", "fs": "lam_giau", "cot": lambda c: [x for x in c if x not in EXTRA_H], "mo_ta": "Thêm gói N: thông tin nhóm"},
    "B4_them_H": {"kb": "B4", "fs": "lam_giau", "cot": lambda c: [x for x in c if x not in EXTRA_N], "mo_ta": "Thêm gói H: giá trị hồi quy"},
    "B4_them_NH": {"kb": "B4", "fs": "lam_giau", "cot": lambda c: c, "mo_ta": "Thêm cả gói N và gói H"},
}
KB_TEN = {"B0": "Bản gốc", "B1": "Điền khuyết giá", "B2": "Ngoại lai", "B3": "Chung hay riêng", "B4": "Làm giàu (BT6)"}


def tep_du_bao(bt, seed, o):
    return os.path.join(KQ, "du_bao", bt, f"s{seed}_{o}.npz")


def chay(bt, seed, o):
    """Huấn luyện GBM của biến thể bt ở mốc o với seed, lưu mô hình và dự báo, ghi một dòng kết quả."""
    if da_xong(bt, seed, o):
        return
    cfg = BT[bt]
    fs = cfg["fs"]
    xay_cache(fs, o)
    cols = cot(fs)
    dung = cfg["cot"](cols)
    di = [cols.index(c) for c in dung]
    t1 = time.time()
    X, y, w = tap_huan_luyen(fs, o, seed)
    n_dong = len(y)
    thu_muc = os.path.join(MHK, bt)
    os.makedirs(thu_muc, exist_ok=True)
    Xo, idx, s = nap_moc(fs, o)
    if cfg.get("theo_nhom"):
        gi = cols.index("group")
        can_it = 2_000 if ARGS.thu else 20_000
        models = {}
        gop = cfg.get("gop_nhom") or [[c] for c in range(5)]     # mặc định mỗi nhóm một mô hình; BỔ SUNG: có thể gộp nhóm
        for cs in gop:
            r = np.isin(X[:, gi], cs)
            if r.sum() >= can_it:
                models[cs[0] if len(cs) == 1 else tuple(cs)] = fit(X[r], y[r], w[r], dung, seed)
        joblib.dump(models, os.path.join(thu_muc, f"gbm_{o}_s{seed}.joblib"), compress=3)
        pred = np.zeros(len(Xo))
        con = np.ones(len(Xo), bool)
        for khoa, m in models.items():
            r = np.isin(Xo[:, gi], [khoa] if isinstance(khoa, int) else list(khoa))
            if r.any():
                pred[r] = m.predict(Xo[r])
                con[r] = False
        if con.any():          # nhóm quá nhỏ (ví dụ chuỗi không có giá) dùng mô hình chung của bản gốc, cùng seed
            pred[con] = joblib.load(os.path.join(MHK, "B0_goc", f"gbm_{o}_s{seed}.joblib")).predict(Xo[con])
    else:
        m = fit(chon_cot(X, di), y, w, dung, seed)
        joblib.dump(m, os.path.join(thu_muc, f"gbm_{o}_s{seed}.joblib"), compress=3)
        pred = m.predict(chon_cot(Xo, di))
    del X, y, w
    gc.collect()
    f = np.zeros((N, H))
    f[idx] = np.clip(pred, 0, None).reshape(len(idx), H) * s[:, None]
    os.makedirs(os.path.dirname(tep_du_bao(bt, seed, o)), exist_ok=True)
    np.savez_compressed(tep_du_bao(bt, seed, o), gbm=f.astype(np.float32))
    row = {"kich_ban": cfg["kb"], "bien_the": bt, "seed": seed, "moc": o, "ngay_moc": ngay(o),
           "tap": "xac_thuc" if o in VAL else "kiem_tra", **danh_gia(o, f), "so_dong_huan_luyen": n_dong,
           "so_cot": len(dung), "giay": round(time.time() - t1, 1)}
    ghi_dong(row)
    log(f"{bt} seed {seed} mốc {ngay(o)}: VN1 trộn {row['vn1_tron']:.2f}, GBM {row['vn1_gbm']:.2f} ({row['giay']:.0f}s)")


def diem_tb(bt, seeds, moc):
    df = doc_ct()
    x = df[(df["bien_the"] == bt) & df["seed"].isin(seeds) & df["moc"].isin(moc)]
    return float(x["vn1_tron"].mean()) if len(x) else np.nan


def xoa_cache(fs):
    if ARGS.giu_cache:
        return
    gc.collect()
    shutil.rmtree(os.path.join(CR, fs), ignore_errors=True)


# ------------------------------------------------------------------ A1, A2, kiểm tra rò rỉ, Chronos-2 có biến đồng hành
def a1_tam_du_bao():
    rows = []
    for seed in SEEDS:
        for o in TEST:
            f = tron(o, np.load(tep_du_bao("B0_goc", seed, o))["gbm"].astype(np.float64))
            for ten, _, hs in TAM:
                v, mae, bias = vn1_cot(o, f, hs)
                rows.append({"tam": ten, "seed": seed, "moc": ngay(o), "vn1_tron": v, "mae_tron": mae, "bias_tron": bias,
                             "vn1_naive": vn1_cot(o, store[o]["fc"]["naive"], hs)[0]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(KQ, "a1_tam_du_bao_chi_tiet.csv"), index=False, encoding="utf-8-sig")
    tom = df.groupby("tam", sort=False)[["vn1_tron", "mae_tron", "bias_tron", "vn1_naive"]].mean().reset_index()
    tom.to_csv(os.path.join(KQ, "a1_tam_du_bao.csv"), index=False, encoding="utf-8-sig")
    log("A1 tầm dự báo (VN1 bản trộn): " + "; ".join(f"{r.tam} {r.vn1_tron:.2f}" for r in tom.itertuples()))
    return tom


def a2_huan_luyen_lai():
    if len(TEST) < 2:
        return None
    tep_tom = os.path.join(KQ, "a2_huan_luyen_lai.csv")
    if os.path.exists(tep_tom):
        return pd.read_csv(tep_tom)
    xay_cache("goc", max(TEST))
    rows = []
    for seed in SEEDS:
        mh = {o: joblib.load(os.path.join(MHK, "B0_goc", f"gbm_{o}_s{seed}.joblib")) for o in TEST}
        for i, o in enumerate(TEST):
            Xo, idx, s = nap_moc("goc", o)
            for cach, o_mh in (("train lại mỗi quý", o), ("train lại mỗi 2 quý", TEST[(i // 2) * 2]), ("không train lại từ đầu 2023", TEST[0])):
                f = np.zeros((N, H))
                f[idx] = np.clip(mh[o_mh].predict(Xo), 0, None).reshape(len(idx), H) * s[:, None]
                r = danh_gia(o, f)
                rows.append({"cach": cach, "seed": seed, "moc": ngay(o), "mo_hinh_tu_moc": ngay(o_mh), "vn1_tron": r["vn1_tron"],
                             "vn1_gbm": r["vn1_gbm"], "bias_tron": r["bias_tron"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(KQ, "a2_huan_luyen_lai_chi_tiet.csv"), index=False, encoding="utf-8-sig")
    tom = df.groupby("cach", sort=False)[["vn1_tron", "vn1_gbm", "bias_tron"]].mean().reset_index()
    tom.to_csv(os.path.join(KQ, "a2_huan_luyen_lai.csv"), index=False, encoding="utf-8-sig")
    log("A2 huấn luyện lại (VN1 bản trộn, trung bình các quý 2023): " + "; ".join(f"{r.cach} {r.vn1_tron:.2f}" for r in tom.itertuples()))
    return tom


def kiem_tra_ro_ri():
    """Tính mọi cột (gốc + làm giàu) hai lần ở vài mốc: trên dữ liệu thật và trên dữ liệu bị ghi đè số rác từ mốc trở đi.
    Cột nào khác nhau là cột đang nhìn thấy tương lai."""
    tep = os.path.join(KQ, "kiem_tra_ro_ri.csv")
    if os.path.exists(tep):
        return pd.read_csv(tep)
    rows = []
    for o in sorted({VAL[0], TEST[0], TEST[-1]}):
        Dc = dict(D)
        for k, rac in (("R", 9.9e6), ("Rh", 9.9e6), ("Qh", 9.9e5), ("P", 999.0), ("Praw", 999.0)):
            A = D[k].copy()
            A[:, o:] = rac
            Dc[k] = A
        F = D["F"].copy()
        F[:, o:] = True
        Dc["F"] = F
        c1, X1, _, i1, s1 = tinh_dt(o, "lam_giau", D, False, khoa="lam_giau")
        c2_, X2, _, i2, s2 = tinh_dt(o, "lam_giau", Dc, False, khoa=f"ro_ri_{o}")
        assert c1 == c2_ and np.array_equal(i1, i2) and np.allclose(s1, s2)
        for j, c in enumerate(c1):
            a, b = X1[:, j].astype(np.float64), X2[:, j].astype(np.float64)
            same = (np.isnan(a) == np.isnan(b)) & (np.isnan(a) | np.isclose(a, b, rtol=1e-5, atol=1e-6))
            rows.append({"moc": ngay(o), "cot": c, "goi": "N" if c in EXTRA_N else ("H" if c in EXTRA_H else "gốc"),
                         "giong_het": bool(same.all()), "so_o_khac": int((~same).sum())})
        _KM.pop(f"ro_ri_{o}", None)
        _DB.pop(f"ro_ri_{o}", None)
    df = pd.DataFrame(rows)
    df.to_csv(tep, index=False, encoding="utf-8-sig")
    log(f"Kiểm tra rò rỉ: {int(df['giong_het'].sum())}/{len(df)} (cột x mốc) giống hệt khi xóa dữ liệu sau mốc"
        + ("" if df["giong_het"].all() else "; CÓ CỘT NHÌN THẤY TƯƠNG LAI: " + ", ".join(sorted(set(df.loc[~df['giong_het'], 'cot'])))))
    return df


def c2_dong_hanh():
    """BT6 mục 6.4d: Chronos-2 thêm biến đồng hành từ gói N (mùa vụ của nhóm cho cả quá khứ và 13 tuần tới; cờ đột biến và
    cờ giai đoạn phẳng trong quá khứ), so với Chronos-2 gốc ở cùng mốc."""
    tep_kq = os.path.join(KQ, "c2_dong_hanh.csv")
    if ARGS.khong_c2_dong_hanh or os.path.exists(tep_kq):
        return
    try:
        pipe = pipe_c2()
    except Exception as e:
        log(f"Bỏ qua Chronos-2 có biến đồng hành: không nạp được Chronos-2 ({type(e).__name__})")
        return
    S = lay_dot_bien(D, "goc")[0]
    rows = []
    try:
        for o in ORIG:
            tep = os.path.join(C2_DIR, f"c2dh_{o}.npz")
            if os.path.exists(tep):
                q = np.load(tep)["q"]
            else:
                t1 = time.time()
                g = base.series_state(o, D)["group"]
                tot = np.stack([D["Rh"][g == c].sum(axis=0) for c in range(8)])
                mv = np.ones((8, o + H))
                for w in range(65, o + H):
                    nen = tot[:, w - 65:w - 52].mean(axis=1)
                    mv[:, w] = np.where(nen > 0, tot[:, w - 52] / np.where(nen > 0, nen, 1), 1.0)
                mv = np.clip(mv, 0.5, 3.0).astype(np.float32)
                live = np.flatnonzero(D["start"] < o)
                inputs = []
                for i in live:
                    a, gi = int(D["start"][i]), int(g[i])
                    inputs.append({"target": D["Rh"][i, a:o].astype(np.float32),
                                   "past_covariates": {"mua_vu_nhom": mv[gi, a:o], "dot_bien": S[i, a:o].astype(np.float32),
                                                       "phang": D["F"][i, a:o].astype(np.float32)},
                                   "future_covariates": {"mua_vu_nhom": mv[gi, o:o + H]}})
                qs, _ = pipe.predict_quantiles(inputs, prediction_length=H, quantile_levels=[0.1, 0.5, 0.9],
                                               batch_size=lm.C2_LO, cross_learning=True)
                q = np.zeros((3, N, H))
                q[:, live] = np.clip(np.stack([x[0].float().cpu().numpy() for x in qs]), 0, None).transpose(2, 0, 1)
                np.savez_compressed(tep, q=q)
                log(f"Chronos-2 có biến đồng hành, mốc {ngay(o)}: {time.time() - t1:.0f}s")
            gbm0 = np.load(tep_du_bao("B0_goc", 0, o))["gbm"].astype(np.float64)
            rows.append({"moc": ngay(o), "tap": "xac_thuc" if o in VAL else "kiem_tra",
                         "vn1_c2_goc": cham(o, C2[o])[0], "vn1_c2_dong_hanh": cham(o, q[1])[0],
                         "vn1_tron_goc": cham(o, tron(o, gbm0))[0], "vn1_tron_c2_dong_hanh": cham(o, tron(o, gbm0, q[1]))[0]})
    except Exception as e:
        log(f"Chronos-2 có biến đồng hành dừng giữa chừng ({type(e).__name__}: {e}); giữ các mốc đã xong")
    if rows:
        pd.DataFrame(rows).to_csv(tep_kq, index=False, encoding="utf-8-sig")
        log("Chronos-2 có biến đồng hành: xong " + str(len(rows)) + " mốc")


# ------------------------------------------------------------------ tổng hợp và luật kết luận
def ket_luan(r):
    d = r.get("chenh_xt", np.nan)
    if pd.isna(d):
        return "chưa chạy"
    tot, tong = map(int, str(r["so_quy_tot_hon_xt"]).split("/"))
    can = int(np.ceil(0.75 * tong))
    dt = r.get("chenh_kt", np.nan)
    nhom_mt = any(r.get(f"chenh_{t_}_xt", np.nan) < -NGUONG and r.get(f"so_quy_tot_hon_{t_}_xt", 0) >= can
                  for t_ in ("erratic", "lumpy")) and not any(r.get(f"chenh_{t_}_xt", np.nan) > NGUONG for t_ in ("erratic", "lumpy"))
    if d < -NGUONG and tot >= can:
        if pd.isna(dt):
            return "hơn bản gốc trên xác thực, chưa chấm kiểm tra"
        return "Có ích" if dt < 0 else "Không có ích (chỉ tốt trên xác thực)"
    if abs(d) <= NGUONG and nhom_mt:
        return "Có ích một phần (erratic hoặc lumpy tốt lên)"
    if d < -NGUONG:
        return "Không có ích (không tốt đều các quý)"
    return "Không có ích (" + ("trong ngưỡng nhiễu" if abs(d) <= NGUONG else "tệ hơn bản gốc") + ")"


def tong_hop():
    df = doc_ct()
    g0 = df[df["bien_the"] == "B0_goc"]
    rows = []
    for bt, cfg in BT.items():
        x = df[df["bien_the"] == bt]
        if x.empty:
            continue
        r = {"kich_ban": cfg["kb"], "ten_kich_ban": KB_TEN[cfg["kb"]], "bien_the": bt, "mo_ta": cfg["mo_ta"]}
        for tap, moc in (("xt", VAL), ("kt", TEST)):
            xx = x[x["moc"].isin(moc)]
            if xx.empty:
                continue
            seeds = sorted(xx["seed"].unique())
            gg = g0[g0["moc"].isin(moc) & g0["seed"].isin(seeds)]
            m = xx.merge(gg, on=["seed", "moc"], suffixes=("", "_goc"))
            r[f"seed_{tap}"] = ",".join(str(s_) for s_ in seeds)
            r[f"vn1_{tap}"] = xx["vn1_tron"].mean()
            r[f"vn1_gbm_{tap}"] = xx["vn1_gbm"].mean()
            if bt != "B0_goc" and len(m):
                per = m.assign(c=m["vn1_tron"] - m["vn1_tron_goc"]).groupby("moc")["c"].mean()
                r[f"vn1_goc_{tap}"] = m["vn1_tron_goc"].mean()
                r[f"chenh_{tap}"] = per.mean()
                r[f"so_quy_tot_hon_{tap}"] = f"{int((per < 0).sum())}/{len(per)}"
                r[f"chenh_gbm_{tap}"] = (m["vn1_gbm"] - m["vn1_gbm_goc"]).mean()
                for ten in TEN_NHOM:
                    pg = m.assign(c=m[f"vn1_{ten}"] - m[f"vn1_{ten}_goc"]).groupby("moc")["c"].mean()
                    r[f"chenh_{ten}_{tap}"] = pg.mean()
                    r[f"so_quy_tot_hon_{ten}_{tap}"] = int((pg < 0).sum())
        r["ket_luan"] = "mốc so sánh" if bt == "B0_goc" else ket_luan(r)
        rows.append(r)
    bang = pd.DataFrame(rows)
    bang["chon_theo_xac_thuc"] = False
    if "vn1_xt" in bang:
        for kb, x in bang[bang["kich_ban"] != "B0"].groupby("kich_ban"):
            if x["vn1_xt"].notna().any():
                bang.loc[x["vn1_xt"].idxmin(), "chon_theo_xac_thuc"] = True
    bang.to_csv(os.path.join(KQ, "bang_tong_hop.csv"), index=False, encoding="utf-8-sig")
    return df, bang


def so(x, n=2):
    return "" if x is None or pd.isna(x) else f"{x:.{n}f}".replace(".", ",")


def viet_md(df, bang, a1, a2):
    L = [f"# Kết quả kịch bản bổ sung VN1{' (CHẠY THỬ, số không dùng được)' if ARGS.thu else ''}", "",
         f"Chạy lúc {time.strftime('%d/%m/%Y %H:%M')}, tổng {(time.time() - T0) / 60:.0f} phút; scikit-learn {sklearn.__version__}; "
         f"seed {SEEDS}; ngưỡng nhiễu {so(NGUONG, 1)} điểm. Điểm VN1 = MAE% + |Bias%|, tính từng quý rồi lấy trung bình; "
         "càng thấp càng tốt. Chênh lệch = biến thể trừ bản gốc, ghép cặp cùng seed và cùng quý; âm là tốt hơn.", ""]
    if C2_THAY:
        L += [f"Chronos-2 không chạy được ở các mốc {[ngay(o) for o in C2_THAY]}, đã thay bằng trung bình 13 tuần.", ""]
    g0 = df[df["bien_the"] == "B0_goc"]
    k0 = g0[(g0["seed"] == 0) & g0["moc"].isin(TEST)]
    x0 = g0[(g0["seed"] == 0) & g0["moc"].isin(VAL)]
    c2kt = np.mean([cham(o, C2[o])[0] for o in TEST])
    c2xt = np.mean([cham(o, C2[o])[0] for o in VAL])
    L += ["## 1. Bản gốc chạy lại có khớp số cũ không", "", "| Chỉ số | Số cũ | Chạy lại (seed 0) |", "|---|---|---|",
          f"| VN1 bản trộn, kiểm tra 2023 | {so(SO_CU['vn1_tron_kt'])} | {so(k0['vn1_tron'].mean())} |",
          f"| VN1 GBM, kiểm tra 2023 | {so(SO_CU['vn1_gbm_kt'])} | {so(k0['vn1_gbm'].mean())} |",
          f"| VN1 Chronos-2, kiểm tra 2023 | {so(SO_CU['vn1_c2_kt'])} | {so(c2kt)} |",
          f"| VN1 bản trộn, xác thực 2022 | {so(SO_CU['vn1_tron_xt'])} | {so(x0['vn1_tron'].mean())} |",
          f"| VN1 GBM, xác thực 2022 | {so(SO_CU['vn1_gbm_xt'])} | {so(x0['vn1_gbm'].mean())} |",
          f"| VN1 Chronos-2, xác thực 2022 | {so(SO_CU['vn1_c2_xt'])} | {so(c2xt)} |", ""]
    sd = g0.groupby(["tap", "seed"])["vn1_tron"].mean().groupby("tap").agg(["mean", "std", "count"])
    L += ["Dao động theo seed của bản gốc (trung bình 4 quý, độ lệch chuẩn giữa các seed): " +
          "; ".join(f"{'xác thực' if t == 'xac_thuc' else 'kiểm tra'} {so(r['mean'])} ± {so(r['std'])} ({int(r['count'])} seed)"
                    for t, r in sd.iterrows()), ""]
    co_ich = [r["mo_ta"] for r in bang.to_dict("records") if r["ket_luan"] == "Có ích"]
    mot_phan = [r["mo_ta"] for r in bang.to_dict("records") if str(r["ket_luan"]).startswith("Có ích một phần")]
    L += ["**Đọc nhanh:** " + (("Có ích theo luật: " + "; ".join(co_ich) + ". ") if co_ich else "Không biến thể nào có ích theo luật. ")
          + (("Có ích một phần: " + "; ".join(mot_phan) + ".") if mot_phan else ""), ""]
    L += ["## 2. Các kịch bản B1 đến B4", "",
          "| Kịch bản | Biến thể | Seed | VN1 xác thực | Chênh | Số quý tốt hơn | Chênh erratic | Chênh lumpy | VN1 kiểm tra | Chênh kiểm tra | Kết luận |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in bang.to_dict("records"):
        if r["bien_the"] == "B0_goc":
            L.append(f"| Bản gốc | {r['mo_ta']} | {r.get('seed_xt', '')} | {so(r.get('vn1_xt'))} | | | | | {so(r.get('vn1_kt'))} | | mốc so sánh |")
            continue
        L.append(f"| {r['ten_kich_ban']} | {r['mo_ta']}{' **(chọn)**' if r.get('chon_theo_xac_thuc') else ''} | {r.get('seed_xt', '')} | "
                 f"{so(r.get('vn1_xt'))} | {so(r.get('chenh_xt'))} | "
                 f"{r.get('so_quy_tot_hon_xt', '')} | {so(r.get('chenh_erratic_xt'))} | {so(r.get('chenh_lumpy_xt'))} | "
                 f"{so(r.get('vn1_kt'))} | {so(r.get('chenh_kt'))} | {r['ket_luan']} |")
    L += ["", "Luật kết luận (chốt trước ở BT6): Có ích khi VN1 xác thực giảm quá ngưỡng nhiễu, tốt hơn ở ít nhất 3/4 quý và kiểm tra "
          "đi cùng chiều; Có ích một phần khi điểm tổng trong ngưỡng nhiễu nhưng erratic hoặc lumpy tốt lên quá ngưỡng nhiễu và ở ít "
          "nhất 3/4 quý, đồng thời nhóm mục tiêu còn lại không tệ đi quá ngưỡng (điểm theo nhóm dao động mạnh hơn điểm tổng, nên đọc "
          "thận trọng); còn lại là Không có ích. "
          + ("Chỉ biến thể tốt nhất của mỗi kịch bản, nếu hơn bản gốc ở seed 0, mới chạy thêm seed và chấm kiểm tra." if ARGS.sang_loc else
             "Mọi biến thể chạy đủ seed trên cả 8 quý; (chọn) là biến thể có VN1 xác thực thấp nhất của kịch bản, điểm kiểm tra chỉ "
             "dùng để xem có đi cùng chiều không."), ""]
    tam_cols = [f"vn1_{k}" for _, k, _ in TAM]
    if set(tam_cols) <= set(df.columns):
        kt = df[df["moc"].isin(TEST)].groupby("bien_the", sort=False)[tam_cols].mean()
        L += ["### Điểm VN1 bản trộn theo tầm dự báo, 4 quý kiểm tra 2023", "", "| Biến thể | Tuần 1-4 | Tuần 5-8 | Tuần 9-13 |", "|---|---|---|---|"]
        L += [f"| {BT[b]['mo_ta']} | " + " | ".join(so(v) for v in r_) + " |" for b, r_ in kt.iterrows()]
        L.append("")
    if a1 is not None:
        L += ["## 3. A1 Tầm dự báo (bản gốc, 4 quý 2023)", "", "| Tầm | VN1 bản trộn | MAE% | Bias% | VN1 naive |", "|---|---|---|---|---|"]
        L += [f"| {r.tam} | {so(r.vn1_tron)} | {so(r.mae_tron)} | {so(r.bias_tron)} | {so(r.vn1_naive)} |" for r in a1.itertuples()]
        L.append("")
    if a2 is not None:
        L += ["## 4. A2 Huấn luyện lại (4 quý 2023)", "", "| Cách | VN1 bản trộn | VN1 GBM | Bias% bản trộn |", "|---|---|---|---|"]
        L += [f"| {r.cach} | {so(r.vn1_tron)} | {so(r.vn1_gbm)} | {so(r.bias_tron)} |" for r in a2.itertuples()]
        L.append("")
    tep_a3 = os.path.join(KQ, "A3", "a3_tong_hop.csv")
    if os.path.exists(tep_a3):
        a3 = pd.read_csv(tep_a3)
        L += ["## 5. A3 Che-và-điền giá (che 10% giá đã biết, 5 lần)", "", "| Cách điền | Dùng giá sau đó | Điền được | Sai số doanh thu |",
              "|---|---|---|---|"]
        L += [f"| {r.mo_ta} | {r.dung_tuong_lai} | {so(r.ty_le_dien_duoc, 1)}% | {so(r.mae_pct_doanh_thu)}% |" for r in a3.itertuples()]
        L.append("")
    tep_rr = os.path.join(KQ, "kiem_tra_ro_ri.csv")
    if os.path.exists(tep_rr):
        rr = pd.read_csv(tep_rr)
        L += ["## 6. Kiểm tra rò rỉ của các cột", "",
              f"{int(rr['giong_het'].sum())}/{len(rr)} (cột x mốc) giống hệt khi ghi đè số rác lên toàn bộ dữ liệu từ mốc trở đi. " +
              ("Không cột nào nhìn thấy tương lai." if rr["giong_het"].all() else
               "Cột nhìn thấy tương lai: " + ", ".join(sorted(set(rr.loc[~rr["giong_het"], "cot"])))), ""]
    tep_c2 = os.path.join(KQ, "c2_dong_hanh.csv")
    if os.path.exists(tep_c2):
        c2 = pd.read_csv(tep_c2)
        L += ["## 7. Chronos-2 có biến đồng hành (BT6 mục 6.4d)", "", "| Tập | Chronos-2 gốc | Có biến đồng hành | Trộn gốc | Trộn với bản đồng hành |",
              "|---|---|---|---|---|"]
        for tap, x in c2.groupby("tap", sort=False):
            L.append(f"| {'xác thực' if tap == 'xac_thuc' else 'kiểm tra'} | {so(x['vn1_c2_goc'].mean())} | {so(x['vn1_c2_dong_hanh'].mean())} | "
                     f"{so(x['vn1_tron_goc'].mean())} | {so(x['vn1_tron_c2_dong_hanh'].mean())} |")
        L.append("")
    L += ["## Các file", "", "- ket_qua_chi_tiet.csv: một dòng cho mỗi biến thể x seed x mốc (VN1, MAE%, Bias%, điểm theo nhóm, thời gian).",
          "- bang_tong_hop.csv: bảng mục 2 ở dạng số.", "- a1_*, a2_*, A3/, kiem_tra_ro_ri.csv, c2_dong_hanh.csv: các mục 3 đến 7.",
          "- nhat_ky.txt: nhật ký chạy. Mô hình từng biến thể nằm ở mo_hinh_kich_ban/ (không cần gửi).", ""]
    open(os.path.join(KQ, "BANG_TONG_HOP.md"), "w", encoding="utf-8").write("\n".join(L))


def nen_ket_qua():
    tep = os.path.join(KQ, "ket_qua_gui_lai.zip")
    with zipfile.ZipFile(tep, "w", zipfile.ZIP_DEFLATED) as z:
        for goc, thu_muc, files in os.walk(KQ):
            thu_muc[:] = [d for d in thu_muc if d not in ("du_bao", "_chronos2")]
            for f in files:
                if f != "ket_qua_gui_lai.zip":
                    p = os.path.join(goc, f)
                    z.write(p, os.path.relpath(p, KQ))
    return tep


# ------------------------------------------------------------------ chạy
def main():
    muon = lambda kb: ARGS.chi is None or kb in ARGS.chi
    log(f"B0 bản gốc: {len(SEEDS)} seed x {len(ORIG)} mốc")
    for seed in SEEDS:
        for o in ORIG:
            chay("B0_goc", seed, o)
    a1 = a1_tam_du_bao()
    a2 = a2_huan_luyen_lai()
    if muon("B4"):
        kiem_tra_ro_ri()
    for kb in ("B3", "B1", "B2", "B4"):
        if not muon(kb):
            continue
        cac = [b for b in BT if BT[b]["kb"] == kb]
        if not ARGS.sang_loc:
            log(f"{kb} {KB_TEN[kb]}: chạy đủ {len(cac)} biến thể x {len(SEEDS)} seed x {len(ORIG)} mốc")
            for b in cac:
                for seed in SEEDS:
                    for o in ORIG:
                        chay(b, seed, o)
            for fs in {BT[b]["fs"] for b in cac} - {"goc"}:
                xoa_cache(fs)
            if kb == "B3":
                xoa_cache("goc")
            continue
        log(f"{kb} {KB_TEN[kb]}: sàng lọc {len(cac)} biến thể, seed 0, {len(VAL)} mốc xác thực")
        for b in cac:
            for o in VAL:
                chay(b, 0, o)
        goc0 = diem_tb("B0_goc", [0], VAL)
        tot = min(cac, key=lambda b: diem_tb(b, [0], VAL))
        log(f"{kb}: tốt nhất {tot} VN1 {diem_tb(tot, [0], VAL):.2f} so với bản gốc {goc0:.2f} (seed 0, xác thực)")
        if diem_tb(tot, [0], VAL) < goc0 or ARGS.thu:
            for seed in SEEDS[1:]:
                for o in VAL:
                    chay(tot, seed, o)
            if diem_tb(tot, SEEDS, VAL) < diem_tb("B0_goc", SEEDS, VAL) or ARGS.thu:
                log(f"{kb}: {tot} " + ("(chạy thử: ép chạy tiếp để kiểm tra code)" if ARGS.thu else
                                       f"vẫn hơn bản gốc với {len(SEEDS)} seed") + ", chấm kiểm tra 2023")
                for seed in SEEDS:
                    for o in TEST:
                        chay(tot, seed, o)
            else:
                log(f"{kb}: {tot} không còn hơn bản gốc khi thêm seed, không chấm kiểm tra")
        for fs in {BT[b]["fs"] for b in cac} - {"goc"}:
            xoa_cache(fs)
        if kb == "B3":
            xoa_cache("goc")
    if muon("B4"):
        c2_dong_hanh()
    df, bang = tong_hop()
    viet_md(df, bang, a1, a2)
    tep = nen_ket_qua()
    if not ARGS.giu_cache:
        gc.collect()
        shutil.rmtree(CR, ignore_errors=True)
    log(f"XONG sau {(time.time() - T0) / 60:.0f} phút. Bảng kết quả: {os.path.join(KQ, 'BANG_TONG_HOP.md')}")
    log(f"File cần gửi lại: {tep}")


if __name__ == "__main__":
    main()
