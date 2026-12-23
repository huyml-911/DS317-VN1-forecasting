"""Chạy các ô Naive và TSB của Vân trong bảng thực nghiệm VN1 (hàng = cách xử lý dữ liệu, cột = mô hình).

Mỗi hàng lấy cấu hình V2 (data_engineer_v2.chuan_bi_du_lieu: lịch sử từ tuần bán đầu) và chỉ đổi đúng một bước,
chỉ ở các tuần trước mốc. Chấm bằng hàm vn1() của 07_forecast_v2.py, nên điểm so được với mọi cột trong Sheet.

Chạy:
  python scripts/14_van_chay_o.py kiem_tra            V2 x Naive, phải ra 65,38 (68,62)
  python scripts/14_van_chay_o.py o V2 TSB            một ô (hàng, mô hình)
  python scripts/14_van_chay_o.py luu_tsb_v2          lưu dự báo số lượng V2 x TSB cho các ô nhân giá
  python scripts/14_van_chay_o.py o_re                các ô chỉ cần pipeline của Vân
  python scripts/14_van_chay_o.py nhan_gia            6 ô TSB nhân giá (Z1, P1-P5)
  python scripts/14_van_chay_o.py test_ro_ri          kiểm tra pipeline không đọc dữ liệu sau mốc
  python scripts/14_van_chay_o.py o_con_lai           S1, O1-O5 (Naive, TSB) và S3 chấm trên tập con †

Kết quả: out/<hàng>_<mô hình>_<mốc>_1.csv và một dòng trong out/ket_qua_van.csv (điểm kiểm tra, xác thực, từng quý).
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
C = __import__("10_thong_ke_chung")                       # base = 06_forecast, v2 = 07_forecast_v2
de = C._load("de", "data_engineer_v2.py")
OUT = os.path.join(C.ROOT, "out")
os.makedirs(OUT, exist_ok=True)

df = de.doc_bang_sach(os.path.join(C.ROOT, "clean"))
D0, ids, weeks, seller0 = de.chuan_bi_du_lieu(df=df)     # cấu hình V2
H, VAL, TEST, MOC = C.H, C.VAL, C.TEST, C.ORIGINS
_stores = {}


def stores(o):
    """Cấu trúc chấm điểm của 07 (actual = doanh thu gốc, valid = bỏ ô giai đoạn phẳng). Tính khi cần."""
    if o not in _stores:
        _stores[o] = C.make_store(o, D0)
    return _stores[o]


def rep(v):
    return np.repeat(np.asarray(v, float)[:, None], H, axis=1)


def ten_moc(o):
    return f"{weeks[o].year}Q{weeks[o].quarter}"


# ================================================================ pipeline (bước 1)
def tinh_gia(D, o, giu_gia_0=False, cach="P0"):
    Pr = D["Praw"][:, :o]
    hop_le = (Pr >= 0) if giu_gia_0 else (Pr > 0)          # Z1 giữ giá 0; V2 coi giá 0 là thiếu
    V = pd.DataFrame(np.where(hop_le, Pr, np.nan))
    if cach == "P0":                                        # V2, nhưng chỉ trong các tuần trước mốc
        V = V.ffill(axis=1).bfill(axis=1)
    elif cach == "P2":
        V = V.ffill(axis=1)
    elif cach == "P3":
        V = V.fillna(V.T.expanding().median().T.shift(1, axis=1))
    elif cach == "P4":
        V = V.interpolate(axis=1, limit_area="inside").ffill(axis=1)
    elif cach == "P5":
        V = V.fillna(V.groupby(D["prod"]).transform("median"))
    # P1: để trống
    return V.to_numpy()


def pipeline_gia(giu_gia_0=False, cach="P0"):
    def pipe(D0, o):
        D = dict(D0)
        P = tinh_gia(D0, o, giu_gia_0, cach)
        Q = D0["Qh"][:, :o]
        D["P"] = D0["P"].copy()
        D["P"][:, :o] = P
        D["Rh"] = D0["Rh"].copy()
        D["Rh"][:, :o] = np.where(Q > 0, np.nan_to_num(Q * P), 0.0)
        return D
    return pipe


def l1(D0, o):
    D = dict(D0)
    D["start"] = np.where(D0["start"] < o, 0, D0["start"])  # chỉ chuỗi đã bán trước mốc
    return D


_cat = None


def cat_phang():
    global _cat
    if _cat is None:
        _cat = de.chuan_bi_du_lieu(df=df, tu_tuan_ban_dau=False)[0]["start"]
    return _cat


def f1(D0, o):
    D = dict(D0)
    CAT = cat_phang()
    cat = np.where(CAT <= o, CAT, D0["start"])              # giai đoạn phẳng chưa kết thúc thì chưa cắt
    hist = np.arange(D0["Rh"].shape[1])[None, :] >= cat[:, None]
    D["start"] = cat
    D["Rh"], D["Qh"] = np.where(hist, D0["Rh"], 0.0), np.where(hist, D0["Qh"], 0.0)
    return D


def f2(D0, o, k=13):
    D = f1(D0, o)
    bi_cat = D["start"] > D0["start"]
    for M in ("Rh", "Qh"):
        for i in np.flatnonzero(bi_cat):
            a, b = D0["start"][i], D["start"][i]
            D[M][i, max(a, b - k):b] = D0[M][i, a:b].mean()  # k tuần cuối giai đoạn phẳng = mức trung bình của nó
    D["start"] = np.where(bi_cat, np.maximum(D0["start"], D["start"] - k), D["start"])
    return D


# ---------------------------------------------------------------- bước 4: đột biến (O1-O5), chỉ dùng tuần < o
SPIKE = 20


def _med_nz(Q):
    return np.nanmedian(np.where(Q > 0, Q, np.nan), axis=1)


def _sua_dot_bien(D0, o, phat_hien, thay):
    """phat_hien(Q) -> ma trận bool đột biến trong các tuần < o; thay(Q, M) -> số lượng mới. Doanh thu = số lượng x giá V2."""
    D = dict(D0)
    Q = D0["Qh"][:, :o]
    M = phat_hien(Q) & (Q > 0)
    Qn = np.where(M, thay(Q, M), Q)
    D["Qh"], D["Rh"] = D0["Qh"].copy(), D0["Rh"].copy()
    D["Qh"][:, :o] = Qn
    D["Rh"][:, :o] = np.where(M, Qn * np.nan_to_num(D0["P"][:, :o]), D0["Rh"][:, :o])
    D["so_dot_bien"] = int(M.sum())
    return D


def _luat_20(Q):
    return Q > SPIKE * _med_nz(Q)[:, None]


def _tb13_truoc(Q, M):
    """Trung bình 13 tuần ngay trước mỗi ô (không tính chính ô đó)."""
    cs = np.concatenate([np.zeros((len(Q), 1)), np.cumsum(Q, axis=1)], axis=1)
    t = np.arange(Q.shape[1])
    lo = np.maximum(t - 13, 0)
    n = np.maximum(t - lo, 1)
    return (cs[:, t] - cs[:, lo]) / n


def _muc_binh_thuong(Q, M):
    """Trung vị các tuần có bán, bỏ chính các ô đột biến."""
    med = np.nanmedian(np.where((Q > 0) & ~M, Q, np.nan), axis=1)
    return np.broadcast_to(np.nan_to_num(med)[:, None], Q.shape)


def o1(D0, o):
    return _sua_dot_bien(D0, o, _luat_20, _tb13_truoc)


def o2(D0, o):
    return _sua_dot_bien(D0, o, _luat_20, lambda Q, M: np.broadcast_to((SPIKE * _med_nz(Q))[:, None], Q.shape))


def o3(D0, o):
    woy = np.asarray(D0["woy_ext"][:o])
    cuoi_nam = (woy >= 47) & (woy <= 51)
    return _sua_dot_bien(D0, o, lambda Q: _luat_20(Q) & ~cuoi_nam[None, :], _tb13_truoc)


def _iqr(Q):
    X = np.where(Q > 0, Q, np.nan)
    q1, q3 = np.nanpercentile(X, 25, axis=1), np.nanpercentile(X, 75, axis=1)
    return Q > (q3 + 1.5 * (q3 - q1))[:, None]


def o4(D0, o):
    return _sua_dot_bien(D0, o, _iqr, _muc_binh_thuong)


def _iforest(Q, contamination=0.01, seed=0):
    """Một Isolation Forest chung cho mọi chuỗi, trên các tuần có bán; đặc trưng là mức bán so với trung vị
    và so với trung bình 13 tuần trước của chính chuỗi (log)."""
    from sklearn.ensemble import IsolationForest
    nz = Q > 0
    med = _med_nz(Q)[:, None]
    tb = _tb13_truoc(Q, None)
    f1_ = np.log1p(Q / np.where(med > 0, med, 1))
    f2_ = np.log1p(Q / np.where(tb > 0, tb, med))
    X = np.column_stack([f1_[nz], f2_[nz]])
    m = IsolationForest(n_estimators=100, max_samples=min(100_000, len(X)), contamination=contamination,
                        random_state=seed).fit(X)
    out = np.zeros_like(nz)
    out[nz] = (m.predict(X) == -1) & (X[:, 0] > np.log1p(1.0))   # chỉ ô cao hơn trung vị mới là đột biến
    return out


def o5(D0, o):
    return _sua_dot_bien(D0, o, _iforest, _muc_binh_thuong)


def s1(D0, o, so_tuan=113):
    """Bài Moirai: như S2 (L1 + Z1 + P1), chỉ giữ tối đa 113 tuần gần nhất trước mốc. T1, N2 không tác động Naive/TSB."""
    D = PIPELINES["S2"](D0, o)
    bd = np.maximum(D["start"], o - so_tuan)
    hist = np.arange(D["Rh"].shape[1])[None, :] >= bd[:, None]
    D["Rh"], D["Qh"] = np.where(hist, D["Rh"], 0.0), np.where(hist, D["Qh"], 0.0)
    D["start"] = np.where(D["start"] < o, bd, D["start"])
    return D


PIPELINES = {"V2": lambda D, o: D, "V2_tinh_lai": pipeline_gia(), "Z1": pipeline_gia(giu_gia_0=True),
             "L1": l1, "F1": f1, "F2": f2,
             "S2": lambda D, o: pipeline_gia(giu_gia_0=True, cach="P1")(l1(D, o), o)}
for c in ("P1", "P2", "P3", "P4", "P5"):
    PIPELINES[c] = pipeline_gia(cach=c)
PIPELINES.update({"O1": o1, "O2": o2, "O3": o3, "O4": o4, "O5": o5, "S1": s1})
PIPELINES["S3"] = PIPELINES["S2"]   # S3 = L1 + Z1 + P1 + T2 + N1; T2, N1 không tác động Naive/TSB, khác ở tập chấm


def tap_con_S3(o):
    """Tập con † của S3: chuỗi intermittent hoặc lumpy (ADI >= 1,32) tại mốc o, chỉ từ tuần < o, lịch sử V2."""
    g, _ = C.sb_groups(o, D0)
    return np.isin(g, [2, 3])


# ================================================================ mô hình
def naive(D, o):                                            # giống init_store() của 07
    return rep(D["Rh"][:, o - 1])


def tsb_so_luong(D, o):
    return C.base.smoothing_family(o, D, 0.2)["tsb"]       # alpha 0,2 như Trộn


def tsb(D, o):
    return rep(tsb_so_luong(D, o) * np.nan_to_num(D["P"][:, o - 1]))


def tsb_nhan_gia(D, o):
    q = np.load(os.path.join(OUT, f"V2_TSB_{ten_moc(o)}_1_qty.npy"))   # số lượng của V2
    return rep(q * np.nan_to_num(D["P"][:, o - 1]))                    # giá theo pipeline của hàng


MODELS = {"Naive": naive, "TSB": tsb, "TSB_nhan_gia": tsb_nhan_gia}


# ================================================================ chạy và chấm
def run_cell(hang, mo_hinh, o, seed=1):
    D = PIPELINES[hang](D0, o)
    exists = C.base.series_state(o, D)["exists"]
    pred = np.where(exists[:, None], np.nan_to_num(MODELS[mo_hinh](D, o)), 0.0)   # chưa ra mắt -> 0
    pd.DataFrame(pred, index=ids, columns=[f"h{h}" for h in range(1, H + 1)]) \
      .to_csv(os.path.join(OUT, f"{hang}_{mo_hinh}_{ten_moc(o)}_{seed}.csv"))
    return pred


def cham_o(hang, mo_hinh, ghi=True, tap_con=False, ten=None):
    t = time.time()
    fc = {o: run_cell(hang, mo_hinh, o) for o in MOC}
    pick = lambda o: fc[o]
    mask = (lambda o: tap_con_S3(o)) if tap_con else None
    xac_thuc = C.v2.vn1({o: stores(o) for o in VAL}, VAL, pick, mask) * 100
    kiem_tra = C.v2.vn1({o: stores(o) for o in TEST}, TEST, pick, mask) * 100
    tung_moc = {ten_moc(o): C.v2.vn1({o: stores(o)}, [o], pick, mask) * 100 for o in MOC}
    hang = ten or hang
    ghi_chu = "; ".join(f"{k} {v:.2f}".replace(".", ",") for k, v in tung_moc.items())
    print(f"{hang} x {mo_hinh}: kiểm tra {kiem_tra:.2f}, xác thực {xac_thuc:.2f}  [{ghi_chu}]  ({time.time() - t:.0f}s)", flush=True)
    if ghi:
        p = os.path.join(OUT, "ket_qua_van.csv")
        old = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
        row = pd.DataFrame([{"hang": hang, "mo_hinh": mo_hinh, "kiem_tra": round(kiem_tra, 2),
                             "xac_thuc": round(xac_thuc, 2), "ghi_chu": ghi_chu}])
        if len(old):
            old = old[~((old.hang == hang) & (old.mo_hinh == mo_hinh))]
        pd.concat([old, row], ignore_index=True).to_csv(p, index=False)
    return kiem_tra, xac_thuc, tung_moc


def test_ro_ri(hang, o=105):
    rng = np.random.default_rng(0)
    D1 = dict(D0)
    for M in ("Rh", "Qh", "P", "Praw"):
        D1[M] = D0[M].copy()
        D1[M][:, o:] = rng.random(D1[M][:, o:].shape) * 1e6
    a, b = PIPELINES[hang](D0, o), PIPELINES[hang](D1, o)
    for M in ("Rh", "Qh", "P"):
        assert np.allclose(a[M][:, :o], b[M][:, :o], equal_nan=True), (hang, M)
    assert (a["start"] == b["start"]).all(), hang
    print("không rò rỉ:", hang)


if __name__ == "__main__":
    lenh = sys.argv[1] if len(sys.argv) > 1 else "kiem_tra"
    if lenh == "kiem_tra":
        kt, xt, _ = cham_o("V2", "Naive", ghi=False)
        print("ĐÚNG" if (round(kt, 2), round(xt, 2)) == (65.38, 68.62) else "LỆCH so với 65,38 (68,62)")
    elif lenh == "o":
        cham_o(sys.argv[2], sys.argv[3])
    elif lenh == "luu_tsb_v2":
        for o in MOC:
            np.save(os.path.join(OUT, f"V2_TSB_{ten_moc(o)}_1_qty.npy"), tsb_so_luong(D0, o))
        print("đã lưu dự báo số lượng V2 x TSB")
    elif lenh == "o_re":
        for hang in ("V2_tinh_lai", "L1", "Z1", "P1", "P2", "P3", "P4", "P5", "F2", "S2"):
            cham_o(hang, "Naive")
        for hang in ("L1", "F2", "S2"):
            cham_o(hang, "TSB")
    elif lenh == "nhan_gia":
        for hang in ("Z1", "P1", "P2", "P3", "P4", "P5"):
            cham_o(hang, "TSB_nhan_gia")
    elif lenh == "o_con_lai":
        for hang in ("S1", "O1", "O2", "O3", "O4", "O5"):
            for mh in ("Naive", "TSB"):
                cham_o(hang, mh)
        for mh in ("Naive", "TSB"):
            cham_o("S3", mh, tap_con=True)
            cham_o("V2", mh, tap_con=True, ten="V2_tap_con_S3")
        rows = [pd.DataFrame({"unique_id": ids, "moc": ten_moc(o), "thuoc_tap_con": tap_con_S3(o)}) for o in MOC]
        pd.concat(rows).to_csv(os.path.join(OUT, "tap_con_S3_Van.csv"), index=False)
    elif lenh == "dem_dot_bien":
        for hang in ("O1", "O2", "O3", "O4", "O5"):
            print(hang, {ten_moc(o): PIPELINES[hang](D0, o)["so_dot_bien"] for o in (79, 170)})
    elif lenh == "test_ro_ri":
        for h in PIPELINES:
            test_ro_ri(h)
