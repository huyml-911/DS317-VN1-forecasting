"""Bước 2: hồi quy tuyến tính, Ridge và Lasso trên đúng bảng đặc trưng của GBM v2, ở cả 8 mốc.

Chạy:  python thu_nghiem_toi_uu/b2_hoi_quy_tuyen_tinh.py                      pipeline V2: lịch sử từ tuần bán đầu tiên
                                                                             (giữ giai đoạn phẳng, như mô hình cuối)
       python thu_nghiem_toi_uu/b2_hoi_quy_tuyen_tinh.py --tu-history-start   bản V1: lịch sử từ history_start_week
                                                                             (cắt giai đoạn phẳng, như bảng so sánh 5 họ)

Giữ nguyên mọi thứ của GBM v2 (scripts/07_forecast_v2.py, thu_nghiem_toi_uu/b1_thanh_phan.py), chỉ đổi mô hình:
  * 54 đặc trưng, một dòng cho mỗi (chuỗi, mốc, tầm h); mục tiêu = doanh thu tuần / mức bán gần đây của chuỗi, cắt trong [0, 30];
  * tập huấn luyện tối đa 1,2 triệu dòng lấy từ các mốc <= T - 13 (hạt giống 0); trọng số mẫu = (mức bán)^0,5;
  * dự báo = clip(mô hình, 0, 30) x mức bán; chuỗi không được dự báo (ngủ đông, mức bán 0) nhận 0, như GBM.
Tiền xử lý mà mô hình tuyến tính cần (cây không cần), học trên tập huấn luyện của từng mốc:
  * group, client (GBM coi là biến phân loại), woy (tuần trong năm), h (tầm dự báo): mã hoá one-hot, vì cây tách được
    các cột này theo từng giá trị còn mô hình tuyến tính chỉ làm được điều đó qua one-hot;
  * cột số: cắt đuôi ở phân vị 0,1% và 99,9%; ô trống điền trung vị, thêm một cột cờ thiếu cho mỗi cột có ô trống;
  * chuẩn hoá về trung bình 0, độ lệch chuẩn 1, để hệ số phạt của Ridge và Lasso tác động đều lên các cột.
Chọn hệ số phạt alpha bằng điểm VN1 trung bình 4 mốc xác thực 2022. 4 mốc kiểm tra 2023 chỉ chạy một lần với alpha đã chọn.
Ghi thu_nghiem_toi_uu/hoi_quy_tuyen_tinh[_tu_history_start]/: ket_qua.json, ket_qua.md, du_bao_<mô hình>.npy (8 mốc x chuỗi x 13).
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np
import sklearn
from sklearn.linear_model import Lasso, LinearRegression, Ridge

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("b1_thanh_phan", os.path.join(HERE, "b1_thanh_phan.py"))
b1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b1)
v2 = b1.v2                                  # cùng bản 07_forecast_v2 mà GBM của nhóm dùng
base, H = v2.base, v2.H
VAL, TEST = v2.VAL_ORIGINS, v2.TEST_ORIGINS
ORIGINS = VAL + TEST
CAT = ("group", "client", "woy", "h")
P_TRONG_SO = 0.5                            # như cấu hình GBM v2 đã chọn
DUOI = (0.001, 0.999)

MO_HINH = {
    "hoi_quy_tuyen_tinh": {"ten": "Hồi quy tuyến tính (OLS)", "tao": lambda a: LinearRegression(), "alpha": [None]},
    "ridge": {"ten": "Ridge (phạt L2)", "tao": lambda a: Ridge(alpha=a, solver="cholesky"),
              "alpha": [1e-1, 1e1, 1e3, 1e4, 1e5, 1e6, 3e6, 1e7, 3e7, 1e8]},
    "lasso": {"ten": "Lasso (phạt L1)", "tao": lambda a: Lasso(alpha=a, precompute=True, max_iter=20000, tol=1e-4),
              "alpha": [1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 2e-1, 5e-1, 1.0]},
}


class TienXuLy:
    """Học trên tập huấn luyện của một mốc, áp nguyên cho mốc cần dự báo (không nhìn dữ liệu của mốc đó)."""

    def fit_transform(self, X, cols):
        self.ci = [cols.index(c) for c in CAT]
        self.ni = [j for j, c in enumerate(cols) if c not in CAT]
        Xn = self._so(X)
        self.thap, self.cao = np.nanquantile(Xn, DUOI[0], axis=0), np.nanquantile(Xn, DUOI[1], axis=0)
        Xn = np.clip(Xn, self.thap, self.cao)
        self.med = np.nan_to_num(np.nanmedian(Xn, axis=0))
        self.thieu = np.flatnonzero(np.isnan(Xn).any(axis=0))
        self.muc = [np.unique(X[:, j]) for j in self.ci]
        Z = self._lap(X, Xn)
        self.mu, self.sd = Z.mean(axis=0), Z.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        Z -= self.mu
        Z /= self.sd
        self.ten = ([cols[j] for j in self.ni] + [cols[self.ni[j]] + "_thieu" for j in self.thieu]
                    + [f"{c}={int(v)}" for c, m in zip(CAT, self.muc) for v in m])
        return Z

    def transform(self, X):
        Z = self._lap(X, np.clip(self._so(X), self.thap, self.cao))
        Z -= self.mu
        Z /= self.sd
        return Z

    def _so(self, X):
        Xn = X[:, self.ni].astype(np.float64)
        Xn[~np.isfinite(Xn)] = np.nan
        return Xn

    def _lap(self, X, Xn):
        thieu = np.isnan(Xn[:, self.thieu]).astype(np.float64)
        Xn = np.where(np.isnan(Xn), self.med, Xn)
        mot_nong = [(X[:, j][:, None] == m[None, :]).astype(np.float64) for j, m in zip(self.ci, self.muc)]
        return np.hstack([Xn, thieu] + mot_nong)


def du_lieu_moc(o, n_series):
    """Tập huấn luyện đã tiền xử lý cho mốc o và bảng đặc trưng của chính mốc o."""
    X, y, w = v2.training_set(o, v2.SEED)
    txl = TienXuLy()
    Z = txl.fit_transform(X, v2.ALL)
    del X
    trong_so = w.astype(np.float64) ** P_TRONG_SO
    Zo = txl.transform(np.load(os.path.join(v2.CACHE, f"X_{o}.npy")))
    idx, s = np.load(os.path.join(v2.CACHE, f"idx_{o}.npy")), np.load(os.path.join(v2.CACHE, f"s_{o}.npy"))
    return {"Z": Z, "y": np.clip(y.astype(np.float64), 0, 30), "w": trong_so / trong_so.mean(), "Zo": Zo, "idx": idx, "s": s,
            "n_series": n_series, "ten": txl.ten}


def du_bao(dl, ten, alpha):
    t0 = time.time()
    m = MO_HINH[ten]["tao"](alpha)
    m.fit(dl["Z"], dl["y"], sample_weight=dl["w"])
    out = np.zeros((dl["n_series"], H))
    out[dl["idx"]] = np.clip(m.predict(dl["Zo"]), 0, 30).reshape(len(dl["idx"]), H) * dl["s"][:, None]
    he_so = np.asarray(m.coef_).ravel()
    return out, {"giay": round(time.time() - t0, 1), "so_cot": int(he_so.size), "so_he_so_khac_0": int((np.abs(he_so) > 1e-12).sum())}


def khoa(ten, alpha):
    return ten if alpha is None else f"{ten}_a{alpha:g}"


def ghi_md(path, kq, nhan):
    L = [f"# Hồi quy tuyến tính, Ridge, Lasso trên bảng đặc trưng của GBM v2 ({nhan})", "",
         f"Tạo bởi `thu_nghiem_toi_uu/b2_hoi_quy_tuyen_tinh.py`, scikit-learn {sklearn.__version__}. "
         "Điểm VN1 = MAE% + |Bias%| của từng kỳ 13 tuần, trung bình 4 kỳ; thấp hơn là tốt hơn.", "",
         "## Chọn alpha trên 4 mốc xác thực 2022", "", "| Mô hình | alpha | VN1 xác thực | MAE% | Bias% |", "|---|---:|---:|---:|---:|"]
    for ten, d in kq["xac_thuc"].items():
        for a, r in d.items():
            L.append(f"| {MO_HINH[ten]['ten'] if ten in MO_HINH else ten} | {a} | {r['diem_vn1'] * 100:.2f} | {r['wmape'] * 100:.2f} | {r['bias'] * 100:+.2f} |")
    L += ["", "## Kết quả (kiểm tra 2023 chạy một lần với alpha đã chọn)", "",
          "| Mô hình | alpha | VN1 xác thực | VN1 kiểm tra | MAE% kiểm tra | Bias% kiểm tra | Theo quý 2023 |", "|---|---:|---:|---:|---:|---:|---|"]
    for ten, r in kq["ket_qua"].items():
        q = " / ".join(f"{x['diem_vn1'] * 100:.2f}" for x in r["kiem_tra"]["theo_moc"].values())
        tb = r["kiem_tra"]["toan_bo"]
        L.append(f"| {r['ten']} | {r['alpha'] if r['alpha'] is not None else '–'} | {r['xac_thuc']['diem_vn1'] * 100:.2f} | "
                 f"{tb['diem_vn1'] * 100:.2f} | {tb['wmape'] * 100:.2f} | {tb['bias'] * 100:+.2f} | {q} |")
    L += ["", "## Theo nhóm kiểu nhu cầu (kiểm tra 2023, điểm VN1)", "", "| Mô hình | " + " | ".join(base.GROUPS[:5]) + " |",
          "|---|" + "---:|" * 5]
    for ten, r in kq["ket_qua"].items():
        L.append(f"| {r['ten']} | " + " | ".join(f"{r['kiem_tra']['theo_nhom'][g]['diem_vn1'] * 100:.2f}" for g in base.GROUPS[:5]) + " |")
    L += ["", f"Thời gian chạy: {kq['thoi_gian_phut']} phút trên {os.cpu_count()} lõi CPU."]
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


def main():
    v1 = "--tu-history-start" in sys.argv
    nhan = "V1, cắt giai đoạn phẳng" if v1 else "V2, giữ giai đoạn phẳng"
    out_dir = os.path.join(HERE, "hoi_quy_tuyen_tinh" + ("_tu_history_start" if v1 else ""))
    v2.CACHE = os.path.join(HERE, "_cache" if v1 else "_cache_tu_tuan_ban_dau")      # cùng chỗ cache với b1_thanh_phan.py
    os.makedirs(v2.CACHE, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    t_bat_dau = time.time()
    D, ids, weeks, seller0 = base.load_data()
    if not v1:
        D = b1.lich_su_tu_tuan_ban_dau(D, ids, weeks)
    train = list(range(v2.TRAIN_MIN, max(ORIGINS) - H + 1, v2.TRAIN_STEP))
    for t in sorted(set(train) | set(ORIGINS)):
        v2.cache_origin(t, D, True)
    print(f"[{nhan}] đặc trưng: {len(v2.ALL)} cột, {time.time() - t_bat_dau:.0f}s", flush=True)

    store = {o: v2.init_store(o, D) for o in ORIGINS}
    pick = lambda k: (lambda o: store[o]["fc"][k])
    kq = {"setup": {"phien_ban": nhan, "dac_trung": v2.ALL, "so_dac_trung": len(v2.ALL), "p_trong_so": P_TRONG_SO,
                    "cat_duoi": DUOI, "sklearn": sklearn.__version__, "moc_xac_thuc": [str(weeks[o].date()) for o in VAL],
                    "moc_kiem_tra": [str(weeks[o].date()) for o in TEST]},
          "xac_thuc": {}, "ket_qua": {}, "chi_tiet_fit": {}}
    naive_val, naive_test = v2.summarize(store, VAL, pick("naive")), v2.summarize(store, TEST, pick("naive"))
    print(f"[{nhan}] naive: xác thực {naive_val['diem_vn1']:.4f}, kiểm tra {naive_test['diem_vn1']:.4f}", flush=True)

    # ---- chọn alpha trên 4 mốc xác thực ----
    for o in VAL:
        dl = du_lieu_moc(o, len(ids))
        kq["setup"].setdefault("so_cot_sau_tien_xu_ly", {})[str(weeks[o].date())] = len(dl["ten"])
        for ten, cfg in MO_HINH.items():
            for a in cfg["alpha"]:
                store[o]["fc"][khoa(ten, a)], ct = du_bao(dl, ten, a)
                kq["chi_tiet_fit"][f"{khoa(ten, a)}@{weeks[o].date()}"] = ct
        print(f"[{nhan}] xác thực mốc {weeks[o].date()} xong, {time.time() - t_bat_dau:.0f}s", flush=True)
        del dl
    chon = {}
    for ten, cfg in MO_HINH.items():
        kq["xac_thuc"][ten] = {}
        for a in cfg["alpha"]:
            r = v2.summarize(store, VAL, pick(khoa(ten, a)))
            kq["xac_thuc"][ten][str(a) if a is not None else "–"] = {k: r[k] for k in ("diem_vn1", "wmape", "bias")}
            print(f"  {khoa(ten, a):28s} xác thực VN1 {r['diem_vn1']:.4f} wmape {r['wmape']:.4f} bias {r['bias']:+.4f}", flush=True)
        chon[ten] = min(cfg["alpha"], key=lambda a: v2.vn1(store, VAL, pick(khoa(ten, a))))

    # ---- kiểm tra 2023: chạy một lần với alpha đã chọn ----
    for o in TEST:
        dl = du_lieu_moc(o, len(ids))
        for ten in MO_HINH:
            store[o]["fc"][khoa(ten, chon[ten])], ct = du_bao(dl, ten, chon[ten])
            kq["chi_tiet_fit"][f"{khoa(ten, chon[ten])}@{weeks[o].date()}"] = ct
        print(f"[{nhan}] kiểm tra mốc {weeks[o].date()} xong, {time.time() - t_bat_dau:.0f}s", flush=True)
        del dl
    for ten in list(MO_HINH) + ["naive"]:
        k = khoa(ten, chon[ten]) if ten in MO_HINH else "naive"
        kq["ket_qua"][ten] = {"ten": MO_HINH[ten]["ten"] if ten in MO_HINH else "Naive", "alpha": chon.get(ten),
                              "xac_thuc": v2.summarize(store, VAL, pick(k)),
                              "kiem_tra": v2.full_scores(store, TEST, pick(k), seller0, weeks)}
        if ten in MO_HINH:
            np.save(os.path.join(out_dir, f"du_bao_{ten}.npy"), np.stack([store[o]["fc"][k] for o in ORIGINS]))
    kq["thoi_gian_phut"] = round((time.time() - t_bat_dau) / 60, 1)
    json.dump(kq, open(os.path.join(out_dir, "ket_qua.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ghi_md(os.path.join(out_dir, "ket_qua.md"), kq, nhan)
    for ten, r in kq["ket_qua"].items():
        print(f"[{nhan}] {r['ten']:28s} alpha {r['alpha']}: xác thực {r['xac_thuc']['diem_vn1'] * 100:.2f}, "
              f"kiểm tra {r['kiem_tra']['toan_bo']['diem_vn1'] * 100:.2f}", flush=True)


if __name__ == "__main__":
    main()
