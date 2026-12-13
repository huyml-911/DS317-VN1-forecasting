"""Pipeline dữ liệu + GBM cho bảng thực nghiệm VN1 (phần của Huy: cột GBM và Trộn).

Mỗi hàng của bảng = một cấu hình 7 bước; hàng V2 = cấu hình của nhóm, các hàng khác chỉ đổi đúng một bước
(trừ S1, S2, S3, C là tổ hợp). Đặc trưng, tập huấn luyện và HistGradientBoosting giữ nguyên scripts/07_forecast_v2.py.

Bước  Mã   Ý nghĩa
L     0/1  0: lịch sử bắt đầu từ tuần bán đầu tiên (V2) | 1: giữ số 0 đầu chuỗi (lịch sử từ tuần đầu của dữ liệu)
Z     0/1  0: giá 0 ở tuần có bán coi là thiếu (V2)     | 1: giữ giá 0
P     0-5  0: điền tới rồi lui (V2) | 1: không điền | 2: chỉ điền tới | 3: trung vị giá TRƯỚC đó của chuỗi
           4: nội suy giữa giá trước và sau (chỉ dùng giá trước mốc; đoạn sát mốc điền tới)
           5: trung vị giá cùng sản phẩm, cùng nhà bán hàng, ở kho khác trong cùng tuần; còn thiếu thì để trống
           (Naive/TSB của L1, Z1, P1-P5, S2, V2, F1 tính bằng file này khớp đúng số Vân đã điền)
O     0-5  0: không sửa (V2) | 1: đột biến (> 20 lần trung vị) thay bằng trung bình 13 tuần trước | 2: kẹp về 20 lần
           trung vị | 3: như 1 nhưng giữ tuần 47-51 | 4: phát hiện bằng IQR (Q3 + 3 IQR), thay bằng trung vị
           5: phát hiện bằng Isolation Forest, thay bằng trung vị. Trung vị và mô hình phát hiện chỉ học trên tuần < mốc.
F     0-2  0: giữ giai đoạn phẳng (V2) | 1: cắt lịch sử trước 29/08/2022 | 2: thay giai đoạn phẳng bằng mức trung
           bình của chính nó (tính trên tuần < mốc), làm điểm xuất phát
T     0-2  lọc chuỗi khi HUẤN LUYỆN (dự báo và chấm vẫn đủ mọi chuỗi): 0 không lọc | 1 bỏ chuỗi > 50% tuần bằng 0
           (tính tại từng mốc huấn luyện) | 2 chỉ giữ chuỗi intermittent + lumpy (ADI > 1,32) tại mốc dự báo
N     0-2  chuẩn hoá mục tiêu và đặc trưng mức: 0 chia mức doanh thu 13 tuần (V2) | 1 chia trung vị các tuần có bán
           | 2 không chuẩn hoá. Trọng số mẫu (mức 13 tuần ^ 0,5) giữ như V2; mục tiêu cắt ở 30 lần mẫu số (N0, N1)
           hoặc 30 x mức 13 tuần (N2, vì mẫu số = 1).
win   None hoặc 113: chỉ dùng 113 tuần gần nhất trước mốc (S1)
Hàng có P1: bỏ đặc trưng giá (log_price, price_rel, price_chg) vì khi không điền, ô giá trống = tuần không bán.

Chống rò rỉ: ở mốc o, D_o chỉ dựng từ dữ liệu tuần < o; đặc trưng ở mốc huấn luyện t chỉ dùng tuần < t, mục tiêu
t..t+12 <= o-1. Điểm luôn chấm trên doanh thu thực tế gốc của V2 (clean/vn1_long.parquet) và ô hợp lệ của V2.
"""
import importlib.util
import os
import shutil
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
_spec = importlib.util.spec_from_file_location("forecast_v2", os.path.join(ROOT, "scripts", "07_forecast_v2.py"))
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)
base, H = v2.base, v2.H
VAL, TEST = v2.VAL_ORIGINS, v2.TEST_ORIGINS
ORIGINS = VAL + TEST
TRAIN_MIN, TRAIN_STEP, MAX_ROWS = v2.TRAIN_MIN, v2.TRAIN_STEP, v2.MAX_ROWS
CFG_GBM = {"loss": "poisson", "iters": 250, "lr": 0.07, "leaves": 63, "min_leaf": 100, "p": 0.5}   # cấu hình V2
PRICE_FEATS = ("log_price", "price_rel", "price_chg")
warnings.filterwarnings("ignore", category=RuntimeWarning)

V2CFG = {"L": 0, "Z": 0, "P": 0, "O": 0, "F": 0, "T": 0, "N": 0, "win": None}
ROWS = {"V2": {}, "L1": {"L": 1}, "Z1": {"Z": 1},
        **{f"P{k}": {"P": k} for k in range(1, 6)}, **{f"O{k}": {"O": k} for k in range(1, 6)},
        "F1": {"F": 1}, "F2": {"F": 2}, "T1": {"T": 1}, "T2": {"T": 2}, "N1": {"N": 1}, "N2": {"N": 2},
        "S1": {"L": 1, "Z": 1, "P": 1, "T": 1, "N": 2, "win": 113},
        "S2": {"L": 1, "Z": 1, "P": 1, "N": 2},
        "S3": {"L": 1, "Z": 1, "P": 1, "T": 2, "N": 1},
        "Cthu": {"P": 4, "T": 1, "N": 1}}         # thử: bước tốt nhất theo xác thực, bỏ ngưỡng 0,8 của luật hàng C


def cfg_of(row, extra=None):
    c = dict(V2CFG)
    c.update(ROWS[row] if extra is None else extra)
    return c


def phu_thuoc_moc(c):
    """Pipeline mà D phải dựng lại ở từng mốc dự báo (bước dùng thống kê đến mốc, hoặc nhìn về sau trong lịch sử)."""
    return c["O"] != 0 or c["P"] == 4 or c["F"] == 2 or c["win"] is not None


# ---------------------------------------------------------------- dữ liệu gốc
class Goc:
    """Ma trận chuỗi x tuần từ clean/vn1_long.parquet (đúng thứ tự ids của V2)."""

    def __init__(self):
        D, ids, weeks, seller0 = base.load_data()        # D chuẩn của V2 bản F1 (history_start); dùng R, F để chấm
        self.Dstd, self.ids, self.weeks, self.seller0 = D, ids, weeks, seller0
        df = pd.read_parquet(os.path.join(base.CLEAN, "vn1_long.parquet"),
                             columns=["unique_id", "week", "sales", "price_raw", "price", "revenue", "first_sale_week",
                                      "history_start_week", "client", "product"])
        piv = lambda c: df.pivot(index="unique_id", columns="week", values=c).reindex(index=ids, columns=weeks).to_numpy()
        meta = df.groupby("unique_id")[["first_sale_week", "history_start_week", "client", "product"]].first().loc[ids]
        self.S = np.nan_to_num(piv("sales")).astype(float)
        self.Praw = piv("price_raw").astype(float)
        self.Pv2 = piv("price").astype(float)
        self.Rv2 = np.nan_to_num(piv("revenue")).astype(float)
        self.first = np.searchsorted(weeks.values, meta["first_sale_week"].values)
        self.cut = np.searchsorted(weeks.values, meta["history_start_week"].values)
        self.grp_cp = pd.factorize(meta["client"].astype(str) + "_" + meta["product"].astype(str))[0]
        n, T = self.S.shape
        self.cols = np.arange(T)
        self.active = self.cols[None, :] >= self.first[:, None]
        self.F = D["F"]
        self.woy = D["woy_ext"][:T]
        # chấm điểm: luôn trên doanh thu thực tế gốc của V2 và ô hợp lệ của V2 (bỏ ô giai đoạn phẳng)
        Dv2 = self.D_v2()
        self.store = {o: v2.init_store(o, Dv2) for o in ORIGINS}

    def D_v2(self):
        """D của hàng V2 (lịch sử từ tuần bán đầu tiên), giống thu_nghiem_toi_uu/b1_thanh_phan.py --tu-tuan-ban-dau."""
        D = dict(self.Dstd)
        hist = self.active
        D["start"] = self.first.copy()
        D["Rh"] = np.where(hist, self.Rv2, 0.0)
        D["Qh"] = np.where(hist, self.S, 0.0)
        D["Praw"] = np.where(hist, self.Praw, np.nan)
        return D


# ---------------------------------------------------------------- các bước xử lý
def _ffill(M):
    return pd.DataFrame(M).ffill(axis=1).to_numpy()


def _bfill(M):
    return pd.DataFrame(M).bfill(axis=1).to_numpy()


def gia(g, c, o):
    """Bước Z + P: ma trận giá (chỉ cột < o có ý nghĩa). Trước tuần bán đầu tiên giá để trống, như clean/vn1_long."""
    return np.where(g.active, _gia(g, c, o), np.nan)


def _gia(g, c, o):
    Pr = g.Praw
    valid = np.where(g.active & (Pr > 0), Pr, np.nan) if c["Z"] == 0 else np.where(g.active & (Pr >= 0), Pr, np.nan)
    p = c["P"]
    if p == 0:
        return _bfill(_ffill(valid))
    if p == 1:
        return valid
    if p == 2:
        return _ffill(valid)
    if p == 3:                                   # trung vị các giá hợp lệ trước tuần đó (không nhìn về sau)
        out = valid.copy()
        med = np.full(len(valid), np.nan)
        for t in range(valid.shape[1]):
            miss = np.isnan(valid[:, t])
            out[miss, t] = med[miss]
            if t + 1 < valid.shape[1]:
                med = np.nanmedian(valid[:, :t + 1], axis=1)
        return out
    if p == 4:                                   # nội suy chỉ bằng giá < o; sau giá cuối cùng: điền tới; trước giá đầu: điền lui
        v = valid.copy()
        v[:, o:] = np.nan
        T = v.shape[1]
        colm = np.where(~np.isnan(v), np.arange(T)[None, :], np.nan)
        ip, inx = _ffill(colm), _bfill(colm)
        rows = np.arange(len(v))[:, None]
        vp = np.where(np.isnan(ip), np.nan, v[rows, np.nan_to_num(ip).astype(int)])
        vn = np.where(np.isnan(inx), np.nan, v[rows, np.nan_to_num(inx).astype(int)])
        tt = np.arange(T)[None, :]
        lam = np.where((inx > ip), (tt - ip) / np.where(inx > ip, inx - ip, 1), 0.0)
        out = np.where(~np.isnan(vp) & ~np.isnan(vn), vp + lam * (vn - vp), np.where(np.isnan(vp), vn, vp))
        out = np.where(~np.isnan(v), v, out)
        return out
    if p == 5:                                   # trung vị cùng tuần ở kho khác (cùng nhà bán hàng, cùng sản phẩm)
        med = pd.DataFrame(valid).groupby(g.grp_cp).transform("median").to_numpy()
        return np.where(np.isnan(valid), med, valid)           # còn thiếu thì để trống (khớp pipeline của Vân)
    raise ValueError(p)


def dot_bien(g, c, o, S):
    """Bước O: sửa số lượng ở các tuần < o; phát hiện chỉ bằng dữ liệu < o; không đụng giai đoạn phẳng."""
    k = c["O"]
    if k == 0:
        return S
    B = (g.cols[None, :] < o) & (S > 0) & ~g.F & g.active
    Sb = np.where(B, S, np.nan)
    med = np.nanmedian(Sb, axis=1)
    medc = np.nan_to_num(med)[:, None]
    S2 = S.copy()
    if k in (1, 2, 3):
        spike = B & (S > 20 * medc)
        if k == 2:
            S2 = np.where(spike, 20 * medc, S)
        else:
            cs = np.concatenate([np.zeros((len(S), 1)), np.cumsum(np.where(g.active, S, 0.0), axis=1)], axis=1)
            T = S.shape[1]
            lo = np.maximum(g.cols[None, :] - 13, g.first[:, None])
            n_prev = np.maximum(g.cols[None, :] - lo, 0)
            rows = np.arange(len(S))[:, None]
            tot = cs[rows, np.broadcast_to(g.cols[None, :], S.shape)] - cs[rows, np.clip(lo, 0, T)]
            mean13 = np.where(n_prev > 0, tot / np.maximum(n_prev, 1), medc)
            if k == 3:
                spike = spike & ~np.isin(g.woy, [47, 48, 49, 50, 51])[None, :]
            S2 = np.where(spike, mean13, S)
    elif k == 4:
        q1, q3 = np.nanpercentile(Sb, 25, axis=1), np.nanpercentile(Sb, 75, axis=1)
        fence = q3 + 3 * (q3 - q1)
        enough = (B.sum(axis=1) >= 8)[:, None]
        spike = B & enough & (S > np.nan_to_num(fence, nan=np.inf)[:, None]) & (S > medc)
        S2 = np.where(spike, medc, S)
    elif k == 5:
        r, cc = np.nonzero(B)
        x = np.column_stack([np.log(S[r, cc] / med[r]), np.log1p(med[r])])
        iso = IsolationForest(n_estimators=200, contamination=0.002, random_state=0, n_jobs=4).fit(
            x[np.random.default_rng(0).permutation(len(x))[:200_000]])
        flag = (iso.predict(x) == -1) & (x[:, 0] > 0)                # chỉ đột biến tăng
        S2[r[flag], cc[flag]] = med[r[flag]]
    return S2


def dung_D(g, c, o):
    """D của cấu hình c tại mốc dự báo o (chỉ dùng dữ liệu tuần < o, trừ bước điền lui của V2 khi P = 0)."""
    P = gia(g, c, o)
    S = dot_bien(g, c, o, g.S)
    R = np.nan_to_num(np.where(S > 0, S * P, 0.0))
    Q = S.copy()
    if c["F"] == 2:                               # thay giai đoạn phẳng (tuần < o) bằng mức trung bình của nó
        fl = g.F & (g.cols[None, :] < o)
        n = fl.sum(axis=1)
        lvR = np.where(fl, R, 0).sum(axis=1) / np.maximum(n, 1)
        lvQ = np.where(fl, Q, 0).sum(axis=1) / np.maximum(n, 1)
        R = np.where(fl, lvR[:, None], R)
        Q = np.where(fl, lvQ[:, None], Q)
    start = np.zeros_like(g.first) if c["L"] == 1 else g.first.copy()
    if c["F"] == 1:
        start = np.maximum(start, g.cut)
    if c["win"] is not None:
        start = np.maximum(start, max(0, o - c["win"]))
    hist = g.cols[None, :] >= start[:, None]
    D = dict(g.Dstd)
    D.update({"start": start, "Rh": np.where(hist, R, 0.0), "Qh": np.where(hist, Q, 0.0), "P": P,
              "Praw": np.where(hist, g.Praw, np.nan)})
    return D


# ---------------------------------------------------------------- đặc trưng (giữ nguyên 07_forecast_v2.features, thêm N)
def features(o, D, with_target, N=0):
    st = base.series_state(o, D)
    age, g, R = st["age"], st["group"], D["Rh"]
    m13_all, m52_all = base.wmean(R, o, 13, age), base.wmean(R, o, 52, age)
    scale = np.where(m13_all > 0, m13_all, m52_all)
    idx = np.flatnonzero(st["exists"] & (scale > 0) & (g != 5))
    s_v2, a, Ri = scale[idx], age[idx], R[idx]
    if N == 0:
        s = s_v2
    elif N == 1:
        Qi = D["Qh"][idx, :o]
        md = np.nanmedian(np.where(Qi > 0, Ri[:, :o], np.nan), axis=1)
        s = np.where(np.isfinite(md) & (md > 0), md, s_v2)
    else:
        s = np.ones_like(s_v2)
    nzf = (Ri > 0).astype(float)
    wm = lambda M, w: base.wmean(M, o, w, a)
    f = {"age": np.minimum(a, 156), "zero_run": st["zero_run"][idx], "group": g[idx], "client": D["client"][idx],
         "log_scale": np.log1p(s_v2), "last": Ri[:, o - 1] / s, "m4": wm(Ri, 4) / s, "m13": wm(Ri, 13) / s, "m26": wm(Ri, 26) / s,
         "m52": wm(Ri, 52) / s, "max13": Ri[:, o - 13:o].max(axis=1) / s, "nz4": wm(nzf, 4), "nz13": wm(nzf, 13), "nz52": wm(nzf, 52),
         "adi": np.minimum(st["adi"][idx], 60), "cv2": np.minimum(np.nan_to_num(st["cv2"][idx]), 20), "q4_share": st["q4_share"][idx]}
    P = D["P"][idx]
    price_last = P[:, o - 1]
    price_med = np.nanmedian(np.where(D["Qh"][idx, :o] > 0, P[:, :o], np.nan), axis=1)
    f["log_price"] = np.log(np.where(price_last > 0, price_last, np.nan))
    f["price_rel"] = np.clip(price_last / price_med, 1 / 3, 3)
    for k in (2, 3, 4):
        f[f"lag{k}"] = np.where(a >= k, Ri[:, o - k], np.nan) / s
    f["m8"] = wm(Ri, 8) / s
    f["std13"] = Ri[:, o - 13:o].std(axis=1) / s
    f["max52"] = Ri[:, max(0, o - 52):o].max(axis=1) / s
    r4, r13, r52 = wm(Ri, 4) / s_v2, wm(Ri, 13) / s_v2, wm(Ri, 52) / s_v2      # xu hướng tính như V2, không phụ thuộc N
    f["trend_4_13"] = np.log((r4 + 0.1) / (r13 + 0.1))
    f["trend_13_52"] = np.log((r13 + 0.1) / (r52 + 0.1))
    f["nz26"] = wm(nzf, 26)
    f["price_chg"] = np.clip(np.log(price_last / np.nanmean(P[:, o - 13:o], axis=1)), -1, 1)
    f["flag_q4"] = st["flag_q4"][idx].astype(float)
    ex = st["exists"].astype(float)
    for name in ("client", "wh", "prod"):
        codes = D[name]
        n = codes.max() + 1
        t4 = np.bincount(codes, weights=R[:, o - 4:o].sum(axis=1), minlength=n) / 4
        t13 = np.bincount(codes, weights=R[:, o - 13:o].sum(axis=1), minlength=n) / 13
        t52 = np.bincount(codes, weights=R[:, max(0, o - 52):o].sum(axis=1), minlength=n) / min(52, o)
        cnt = np.bincount(codes, weights=ex, minlength=n)
        cd = codes[idx]
        f[name + "_log13"] = np.log1p(t13[cd])
        f[name + "_mom_4_13"] = np.log((t4[cd] + 1) / (t13[cd] + 1))
        f[name + "_mom_13_52"] = np.log((t13[cd] + 1) / (t52[cd] + 1))
        f[name + "_n"] = cnt[cd]
        f[name + "_share"] = m13_all[idx] / (t13[cd] + 1e-9)
        if name == "prod":
            f["prod_sibling_level"] = np.log1p(np.maximum(t13[cd] - m13_all[idx], 0) / np.maximum(cnt[cd] - 1, 1) / s)
    n = len(idx)
    hh = np.arange(1, H + 1)
    tw = o + hh - 1
    per_h = {"h": np.tile(hh, n), "woy": np.tile(D["woy_ext"][tw], n),
             "is_bf": np.tile(np.isin(D["woy_ext"][tw], [47, 48]).astype(float), n)}
    nan_h = np.full(n * H, np.nan)
    if o >= 65:
        sg, sc = base.season_ratios(o, D)
        per_h["season_global"] = np.tile(sg, n)
        per_h["season_client"] = sc[D["client"][idx]].ravel()
        base_lvl = Ri[:, o - 65:o - 52].mean(axis=1)
        ok = (a >= 65) & (base_lvl > 0)
        safe = np.where(base_lvl > 0, base_lvl, 1.0)
        own = np.stack([Ri[:, o - 52 + h - 2:o - 52 + h + 1].mean(axis=1) for h in hh], axis=1)
        per_h["season_own"] = np.where(ok[:, None], np.clip(own / safe[:, None], 0, 10), np.nan).ravel()
        f["season_own_h13"] = np.where(ok, np.clip(Ri[:, o - 52:o - 39].mean(axis=1) / safe, 0, 10), np.nan)
        sg2 = base.season_ratios(o - 52, D)[0] if o - 52 >= 65 else sg
        per_h["season_global_2y"] = np.tile((sg + sg2) / 2, n)
    else:
        per_h["season_global"] = nan_h; per_h["season_client"] = nan_h; per_h["season_own"] = nan_h
        f["season_own_h13"] = np.full(n, np.nan); per_h["season_global_2y"] = nan_h
    cols = list(f) + list(per_h)
    X = np.empty((n * H, len(cols)), dtype=np.float32)
    for j, k in enumerate(f):
        X[:, j] = np.repeat(np.asarray(f[k], dtype=np.float64), H)
    for j, k in enumerate(per_h):
        X[:, len(f) + j] = per_h[k]
    y = None
    if with_target:
        if N in (0, 1):                                                # đúng biểu thức V2: y / mẫu số, cắt 30 lúc fit
            y = (Ri[:, o:o + H] / s[:, None]).ravel().astype(np.float32)
        else:                                                          # N2 (mẫu số 1): cắt 30 x mức 13 tuần
            y = (np.minimum(Ri[:, o:o + H], 30 * s_v2[:, None]) / s[:, None]).ravel().astype(np.float32)
    nz_hist = (D["Qh"][idx, :o] > 0).sum(axis=1)
    zshare = 1 - nz_hist / np.maximum(a, 1)
    return cols, X, y, idx, s, s_v2, zshare


# ---------------------------------------------------------------- cache, huấn luyện, dự báo
def train_origins(o, c):
    lo = TRAIN_MIN if c["win"] is None else max(TRAIN_MIN, o - c["win"] + TRAIN_MIN)
    return [t for t in range(TRAIN_MIN, o - H + 1, TRAIN_STEP) if t >= lo]


def cache_moc(cache, t, D, c, with_target=True):
    cols, X, y, idx, s, s_v2, zs = features(t, D, with_target, c["N"])
    np.save(os.path.join(cache, f"X_{t}.npy"), X)
    for k, v in (("idx", idx), ("s", s), ("w", s_v2), ("z", zs)):
        np.save(os.path.join(cache, f"{k}_{t}.npy"), v)
    if with_target:
        np.save(os.path.join(cache, f"y_{t}.npy"), y)
    return cols


def training_set(cache, o, c, seed, giu=None):
    """Như 07_forecast_v2.training_set; lọc T trước khi lấy mẫu. giu: mặt nạ chuỗi (T2)."""
    rng = np.random.default_rng(seed + o)
    ts = train_origins(o, c)
    masks = []
    for t in ts:
        idx = np.load(os.path.join(cache, f"idx_{t}.npy"))
        m = np.ones(len(idx), dtype=bool)
        if c["T"] == 1:
            m &= np.load(os.path.join(cache, f"z_{t}.npy")) <= 0.5
        if c["T"] == 2:
            m &= giu[idx]
        masks.append(np.repeat(m, H))
    sizes = [int(m.sum()) for m in masks]
    frac = min(1.0, MAX_ROWS / sum(sizes))
    Xs, ys, ws = [], [], []
    for t, m, sz in zip(ts, masks, sizes):
        rows = np.flatnonzero(m)
        keep = rows[np.flatnonzero(rng.random(sz) < frac)] if frac < 1 else rows
        Xs.append(np.load(os.path.join(cache, f"X_{t}.npy"), mmap_mode="r")[keep])
        ys.append(np.load(os.path.join(cache, f"y_{t}.npy"), mmap_mode="r")[keep])
        ws.append(np.repeat(np.load(os.path.join(cache, f"w_{t}.npy")), H)[keep])
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws)


def fit_predict(cache, o, c, cols, seed, n_series, giu=None):
    X, y, w = training_set(cache, o, c, seed, giu)
    use = [k for k in cols if not (c["P"] == 1 and k in PRICE_FEATS)]
    ci = [cols.index(k) for k in use]
    cat = [use.index(k) for k in ("group", "client")]
    weight = w ** CFG_GBM["p"]
    ymax = 30.0 if c["N"] in (0, 1) else None
    yy = np.clip(y, 0, ymax)
    model = HistGradientBoostingRegressor(loss=CFG_GBM["loss"], max_iter=CFG_GBM["iters"], learning_rate=CFG_GBM["lr"],
                                          max_leaf_nodes=CFG_GBM["leaves"], min_samples_leaf=CFG_GBM["min_leaf"],
                                          l2_regularization=1.0, categorical_features=cat, random_state=seed)
    model.fit(X[:, ci], yy, sample_weight=weight / weight.mean())
    del X, y, w
    Xo = np.load(os.path.join(cache, f"X_{o}.npy"))
    idx, s = np.load(os.path.join(cache, f"idx_{o}.npy")), np.load(os.path.join(cache, f"s_{o}.npy"))
    out = np.zeros((n_series, H))
    out[idx] = np.clip(model.predict(Xo[:, ci]), 0, None).reshape(len(idx), H) * s[:, None]
    return out


def tap_con(g, D, o):
    """Tập con intermittent + lumpy (ADI > 1,32) tại mốc o, chỉ bằng dữ liệu < o (dùng cho T2 và ô †)."""
    return np.isin(base.series_state(o, D)["group"], [2, 3])


def chay_gbm(g, c, seeds, cache_root, log=print, origins=ORIGINS):
    """Trả về {seed: {o: dự báo (n, 13)}} và {o: (naive, tsb)} của cấu hình c."""
    n = len(g.ids)
    out = {s: {} for s in seeds}
    don_gian = {}
    os.makedirs(cache_root, exist_ok=True)
    if not phu_thuoc_moc(c):
        D = dung_D(g, c, max(ORIGINS))
        cache = os.path.join(cache_root, "chung")
        os.makedirs(cache, exist_ok=True)
        t0 = time.time()
        need = sorted(set(t for o in origins for t in train_origins(o, c)) | set(origins))
        cols = None
        for t in need:
            cols = cache_moc(cache, t, D, c)
        log(f"  đặc trưng {len(need)} mốc: {time.time() - t0:.0f}s")
        for o in origins:
            st = v2.init_store(o, D)
            don_gian[o] = (st["fc"]["naive"], st["fc"]["tsb_a0.2"])
            giu = tap_con(g, D, o) if c["T"] == 2 else None
            for s in seeds:
                t1 = time.time()
                out[s][o] = fit_predict(cache, o, c, cols, s, n, giu)
                log(f"  mốc {g.weeks[o].date()} seed {s}: {time.time() - t1:.0f}s")
        shutil.rmtree(cache, ignore_errors=True)
    else:
        for o in origins:
            t0 = time.time()
            D = dung_D(g, c, o)
            cache = os.path.join(cache_root, f"moc_{o}")
            os.makedirs(cache, exist_ok=True)
            for t in train_origins(o, c):
                cols = cache_moc(cache, t, D, c)
            cols = cache_moc(cache, o, D, c)
            st = v2.init_store(o, D)
            don_gian[o] = (st["fc"]["naive"], st["fc"]["tsb_a0.2"])
            giu = tap_con(g, D, o) if c["T"] == 2 else None
            log(f"  mốc {g.weeks[o].date()}: dựng D + đặc trưng {time.time() - t0:.0f}s")
            for s in seeds:
                t1 = time.time()
                out[s][o] = fit_predict(cache, o, c, cols, s, n, giu)
                log(f"  mốc {g.weeks[o].date()} seed {s}: {time.time() - t1:.0f}s")
            shutil.rmtree(cache, ignore_errors=True)
    return out, don_gian


# ---------------------------------------------------------------- chấm điểm
def ten_moc(g, o):
    w = g.weeks[o]
    return f"{w.year}Q{(w.month - 1) // 3 + 1}"


def vn1(g, fc, origins, mask=None):
    """Điểm VN1 (MAE% + |Bias%|) trung bình các kỳ, doanh thu thực tế gốc, ô hợp lệ của V2. mask: hàm o -> mặt nạ chuỗi."""
    return v2.vn1({o: g.store[o] for o in origins}, origins, lambda o: fc[o], mask) * 100
