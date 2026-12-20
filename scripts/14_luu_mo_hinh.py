# -*- coding: utf-8 -*-
"""Huấn luyện một lần và LƯU mô hình dự báo để demo (BI) dùng lại, không phải huấn luyện lại lúc trình bày.

Chạy:  python scripts/14_luu_mo_hinh.py               (khoảng 15 phút trên CPU, chỉ chạy lại khi đổi mô hình hoặc có dữ liệu mới)
       python scripts/14_luu_mo_hinh.py --chi-chronos  (giữ GBM đã lưu, chỉ chuẩn bị Chronos-2 và trọng số trộn)

Mô hình cuối của nhóm: BẢN TRỘN THEO NHÓM (so sánh công bằng, lịch sử từ tuần bán đầu tiên, tức giữ giai đoạn phẳng):
mỗi nhóm Syntetos-Boylan có một bộ trọng số (chọn trên 4 mốc xác thực 2022) cho GBM, Chronos-2, naive và TSB.
  * GBM toàn cục (HistGradientBoosting, cấu hình v2): dùng NGUYÊN hàm đặc trưng và tập huấn luyện của
    scripts/07_forecast_v2.py và thu_nghiem_toi_uu/b1_thanh_phan.py.
  * Chronos-2 (amazon/chronos-2, zero-shot, học chéo giữa các chuỗi trong lô 256, trung vị): không huấn luyện thêm,
    trọng số tải một lần về mo_hinh/chronos-2 để demo chạy không cần mạng. Trên CPU khoảng 1-2 phút mỗi mốc.
  * naive và TSB tính trực tiếp từ dữ liệu ở mốc dự báo.

Ở mỗi mốc o (4 mốc kiểm tra 2023 và mốc quý tới = tuần ngay sau dữ liệu), mô hình chỉ học từ các mốc huấn luyện <= o - 13.
Mỗi mốc lưu 3 mô hình: trung bình (dự báo điểm) và hai mô hình phân vị 0,1 / 0,9 (khoảng dự báo 80%).

Ghi vào mo_hinh/:
  gbm_<mốc>_<loại>.joblib     loại = tb, p10, p90
  chronos-2/                  trọng số Chronos-2
  chronos2_<mốc>.npz          dự báo Chronos-2 cho 4 mốc kiểm tra 2023 (demo đọc lại nếu dữ liệu không đổi,
                              chỉ chạy trực tiếp mốc quý tới cho kịp 3 phút; 15_du_bao_demo.py --day-du chạy lại cả 5 mốc)
  trong_so_tron.json          trọng số trộn theo nhóm (đọc từ thu_nghiem_toi_uu/so_sanh_cong_bang.json)
  thong_tin_mo_hinh.json      cấu hình, danh sách đặc trưng, dấu vân tay dữ liệu và đặc trưng ở từng mốc (để demo kiểm tra
                              tiền xử lý giống lúc huấn luyện), thời gian huấn luyện
  muc_quan_trong.csv          mức quan trọng hoán vị của từng đặc trưng (mô hình mốc 09/10/2023, chấm trên kỳ kiểm tra cuối)
"""
import hashlib
import importlib.util
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "mo_hinh")


def nap(ten, duong_dan):
    spec = importlib.util.spec_from_file_location(ten, duong_dan)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


b1 = nap("b1_thanh_phan", os.path.join(ROOT, "thu_nghiem_toi_uu", "b1_thanh_phan.py"))
v2 = b1.v2                      # cùng một bản 07_forecast_v2 mà b1 dùng
base, H = v2.base, v2.H
CFG = b1.GBM["gbm"]             # {"loss": "poisson", "iters": 250, "lr": 0.07, "leaves": 63, "min_leaf": 100, "p": 0.5}
LOAI = {"tb": {}, "p10": {"loss": "quantile", "quantile": 0.1}, "p90": {"loss": "quantile", "quantile": 0.9}}

TEN_DAC_TRUNG = {
    "age": "Tuổi chuỗi (số tuần từ lần bán đầu)", "zero_run": "Số tuần liên tiếp không bán gần nhất", "group": "Nhóm kiểu nhu cầu",
    "client": "Nhà bán hàng", "log_scale": "Quy mô doanh thu 13 tuần (log)", "last": "Doanh thu tuần gần nhất",
    "m4": "Trung bình 4 tuần", "m8": "Trung bình 8 tuần", "m13": "Trung bình 13 tuần", "m26": "Trung bình 26 tuần",
    "m52": "Trung bình 52 tuần", "max13": "Đỉnh 13 tuần", "max52": "Đỉnh 52 tuần", "std13": "Độ dao động 13 tuần",
    "nz4": "Tỷ lệ tuần có bán, 4 tuần", "nz13": "Tỷ lệ tuần có bán, 13 tuần", "nz26": "Tỷ lệ tuần có bán, 26 tuần",
    "nz52": "Tỷ lệ tuần có bán, 52 tuần", "adi": "Khoảng cách trung bình giữa hai lần bán (ADI)", "cv2": "Độ biến động lượng bán (CV²)",
    "q4_share": "Tỷ trọng doanh thu quý 4", "flag_q4": "Cờ chuỗi mùa vụ quý 4", "log_price": "Giá gần nhất (log)",
    "price_rel": "Giá so với trung vị giá", "price_chg": "Thay đổi giá so với 13 tuần", "lag2": "Doanh thu trễ 2 tuần",
    "lag3": "Doanh thu trễ 3 tuần", "lag4": "Doanh thu trễ 4 tuần", "trend_4_13": "Xu hướng 4 so với 13 tuần",
    "trend_13_52": "Xu hướng 13 so với 52 tuần", "h": "Tầm dự báo (tuần thứ mấy)", "woy": "Tuần trong năm",
    "is_bf": "Tuần Black Friday (47-48)", "season_global": "Hệ số mùa vụ toàn thị trường", "season_client": "Hệ số mùa vụ của nhà bán hàng",
    "season_own": "Mùa vụ của chính chuỗi (cùng kỳ năm trước)", "season_own_h13": "Mùa vụ của chính chuỗi, cả 13 tuần",
    "season_global_2y": "Hệ số mùa vụ trung bình hai năm", "prod_sibling_level": "Mức bán của cùng sản phẩm ở kho khác",
}
for _k, _v in (("client", "nhà bán hàng"), ("wh", "kho"), ("prod", "sản phẩm")):
    TEN_DAC_TRUNG.update({f"{_k}_log13": f"Quy mô 13 tuần của {_v}", f"{_k}_mom_4_13": f"Đà 4/13 tuần của {_v}",
                          f"{_k}_mom_13_52": f"Đà 13/52 tuần của {_v}", f"{_k}_n": f"Số chuỗi đang bán của {_v}",
                          f"{_k}_share": f"Tỷ trọng của chuỗi trong {_v}"})


def van_tay(a):
    return hashlib.sha1(np.ascontiguousarray(np.nan_to_num(np.asarray(a, dtype=np.float64), nan=-9.99e9)).tobytes()).hexdigest()[:16]


C2_REPO, C2_LO = "amazon/chronos-2", 256


def nap_chronos2():
    """Nạp Chronos-2 từ mo_hinh/chronos-2 (tải về một lần nếu chưa có)."""
    from chronos import Chronos2Pipeline
    thu_muc = os.path.join(OUT, "chronos-2")
    if not os.path.exists(os.path.join(thu_muc, "config.json")):
        from huggingface_hub import snapshot_download
        snapshot_download(C2_REPO, local_dir=thu_muc)
    import torch
    return Chronos2Pipeline.from_pretrained(thu_muc, device_map="cuda" if torch.cuda.is_available() else "cpu")


def du_bao_chronos2(pipe, D, o):
    """Chronos-2 zero-shot ở mốc o, ngữ cảnh = doanh thu từ tuần bán đầu tiên đến trước mốc (giống bản chạy Kaggle của Huy:
    AutoGluon Chronos2 mặc định, học chéo trong lô 256 theo thứ tự mã chuỗi, lấy trung vị). Trả về (p10, p50, p90)."""
    N = D["Rh"].shape[0]
    live = np.flatnonzero(D["start"] < o)
    ctx = [D["Rh"][i, D["start"][i]:o].astype(np.float32) for i in live]
    q, _ = pipe.predict_quantiles(ctx, prediction_length=H, quantile_levels=[0.1, 0.5, 0.9], batch_size=C2_LO,
                                  cross_learning=True)
    out = np.zeros((3, N, H))
    out[:, live] = np.clip(np.stack([x[0].float().cpu().numpy() for x in q]), 0, None).transpose(2, 0, 1)
    return out


def van_tay_moc(D, o):
    return van_tay(D["Rh"][:, :o])


def nap_du_lieu(thu_muc_sach=None):
    """Đọc bảng sạch và dựng ma trận như lúc huấn luyện (lịch sử từ tuần bán đầu tiên)."""
    if thu_muc_sach:
        base.CLEAN = thu_muc_sach
        b1.base.CLEAN = thu_muc_sach
    D, ids, weeks, seller0 = base.load_data()
    D = b1.lich_su_tu_tuan_ban_dau(D, ids, weeks)
    return D, ids, weeks


def moc_du_bao(weeks):
    return list(v2.TEST_ORIGINS) + [len(weeks)]       # 4 mốc kiểm tra 2023 + quý tới


def mo_hinh_moi(loai):
    cfg = CFG | LOAI[loai]
    extra = {"quantile": cfg["quantile"]} if cfg["loss"] == "quantile" else {}
    return HistGradientBoostingRegressor(loss=cfg["loss"], max_iter=cfg["iters"], learning_rate=cfg["lr"], max_leaf_nodes=cfg["leaves"],
                                         min_samples_leaf=cfg["min_leaf"], l2_regularization=1.0,
                                         categorical_features=[v2.ALL.index("group"), v2.ALL.index("client")],
                                         random_state=v2.SEED, **extra)


def muc_quan_trong(model, o, D, n_lap=2, seed=0):
    """Hoán vị từng đặc trưng trên dữ liệu kỳ o (đã có số thật), đo phần sai số tuyệt đối (doanh thu) tăng thêm."""
    cols, X, y, idx, s = v2.features(o, D, True)
    w = np.repeat(s, H)
    goc = np.abs(np.clip(model.predict(X), 0, None) - y) @ w
    rng = np.random.default_rng(seed)
    out = []
    for j, c in enumerate(cols):
        tang = []
        for _ in range(n_lap):
            Xp = X.copy()
            Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
            tang.append((np.abs(np.clip(model.predict(Xp), 0, None) - y) @ w - goc) / goc)
        out.append((c, float(np.mean(tang))))
    df = pd.DataFrame(out, columns=["dac_trung", "muc_tang_sai_so"]).sort_values("muc_tang_sai_so", ascending=False)
    df["ten_dac_trung"] = df["dac_trung"].map(TEN_DAC_TRUNG).fillna(df["dac_trung"])
    df["thu_hang"] = np.arange(1, len(df) + 1)
    return df


def chuan_bi_chronos2(D, weeks, info):
    """Tải trọng số Chronos-2, dự báo sẵn 4 mốc kiểm tra (demo chỉ chạy trực tiếp quý tới), chép trọng số trộn theo nhóm."""
    t1 = time.time()
    pipe = nap_chronos2()
    for o in v2.TEST_ORIGINS:
        t2 = time.time()
        q = du_bao_chronos2(pipe, D, o)
        np.savez_compressed(os.path.join(OUT, f"chronos2_{o}.npz"), q=q, van_tay=van_tay_moc(D, o))
        print(f"  Chronos-2 mốc {weeks[o].date()}: {time.time() - t2:.0f}s", flush=True)
    info["chronos2"] = {"repo": C2_REPO, "lo": C2_LO, "hoc_cheo": True, "giay_4_moc": round(time.time() - t1, 1)}
    ss = json.load(open(os.path.join(ROOT, "thu_nghiem_toi_uu", "so_sanh_cong_bang.json"), encoding="utf-8"))["tu_tuan_ban_dau"]
    json.dump({"theo_nhom": ss["tron_theo_nhom"], "chung": ss["tron_toan_cuc"],
               "nguon": "thu_nghiem_toi_uu/so_sanh_cong_bang.json, tu_tuan_ban_dau (chọn trên 4 mốc xác thực 2022)"},
              open(os.path.join(OUT, "trong_so_tron.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)



def huan_luyen_mot_moc(o, D, weeks, t0):
    """Huấn luyện lại 3 mô hình GBM của MỘT mốc để trình bày bước huấn luyện (khoảng 1-2 phút).
    Ghi vào mo_hinh/_demo_huan_luyen/, KHÔNG ghi đè mô hình đã lưu dùng cho demo 52,14; rồi so dự báo với mô hình đã lưu."""
    ra = os.path.join(OUT, "_demo_huan_luyen")
    os.makedirs(ra, exist_ok=True)
    tuan = weeks[o].date() if o < len(weeks) else (weeks[-1] + pd.Timedelta(days=7)).date()
    train = list(range(v2.TRAIN_MIN, o - H + 1, v2.TRAIN_STEP))
    for t in train:
        v2.cache_origin(t, D, True)
    print(f"[{time.time() - t0:6.1f}s] Dữ liệu huấn luyện mốc {tuan} (o = {o}): {len(train)} mốc cắt quá khứ, "
          f"mỗi mốc chỉ dùng dữ liệu trước nó; {len(v2.ALL)} đặc trưng", flush=True)
    X, y, w = v2.training_set(o, v2.SEED)
    weight = w ** CFG["p"]
    weight = weight / weight.mean()
    print(f"[{time.time() - t0:6.1f}s] Tập huấn luyện: {len(y):,} dòng x {X.shape[1]} đặc trưng; mục tiêu = doanh thu chia mức 13 tuần", flush=True)
    _, Xo, _, _, _ = v2.features(o, D, False)
    for loai in (["tb"] if "--chi-tb" in sys.argv else LOAI):   # --chi-tb: chỉ mô hình trung bình, khoảng 40 giây
        t1 = time.time()
        m = mo_hinh_moi(loai)
        m.fit(X, np.clip(y, 0, 30), sample_weight=weight)
        joblib.dump(m, os.path.join(ra, f"gbm_{o}_{loai}.joblib"), compress=3)
        cu = os.path.join(OUT, f"gbm_{o}_{loai}.joblib")
        so = ""
        if os.path.exists(cu):
            lech = float(np.max(np.abs(m.predict(Xo) - joblib.load(cu).predict(Xo))))
            so = f"; lệch tối đa so với mô hình đã lưu {lech:.2e}" + (" (giống hệt)" if lech < 1e-9 else "")
        ten = {"tb": "trung bình (Poisson)", "p10": "phân vị 0,1", "p90": "phân vị 0,9"}[loai]
        print(f"[{time.time() - t0:6.1f}s] GBM {ten}: {m.n_iter_} cây, {time.time() - t1:.0f}s{so}", flush=True)
    print(f"Xong trong {time.time() - t0:.0f} giây. Mô hình mới ở {ra} (mô hình demo trong mo_hinh/ giữ nguyên).", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    v2.CACHE = os.path.join(OUT, "_cache")
    os.makedirs(v2.CACHE, exist_ok=True)
    t0 = time.time()
    D, ids, weeks = nap_du_lieu()
    if "--moc" in sys.argv:          # python scripts/14_luu_mo_hinh.py --moc 183 [--chi-tb]   (183 = quý tới; 170 = mốc 09/10/2023)
        o = int(sys.argv[sys.argv.index("--moc") + 1])
        print(f"[{time.time() - t0:6.1f}s] Nạp bảng sạch: {D['Rh'].shape[0]:,} chuỗi x {len(weeks)} tuần", flush=True)
        huan_luyen_mot_moc(o, D, weeks, t0)
        return
    if "--chi-chronos" in sys.argv:
        info = json.load(open(os.path.join(OUT, "thong_tin_mo_hinh.json"), encoding="utf-8"))
        chuan_bi_chronos2(D, weeks, info)
        json.dump(info, open(os.path.join(OUT, "thong_tin_mo_hinh.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"xong Chronos-2: {(time.time() - t0) / 60:.1f} phút", flush=True)
        return
    origins = moc_du_bao(weeks)
    train = list(range(v2.TRAIN_MIN, max(origins) - H + 1, v2.TRAIN_STEP))
    for t in train:
        v2.cache_origin(t, D, True)
    print(f"dữ liệu và đặc trưng huấn luyện: {len(v2.ALL)} cột, {time.time() - t0:.0f}s", flush=True)

    info = {"mo_hinh": "GBM toàn cục (HistGradientBoostingRegressor), lịch sử từ tuần bán đầu tiên", "cau_hinh": CFG,
            "phan_vi": {"p10": 0.1, "p90": 0.9}, "dac_trung": v2.ALL, "sklearn": sklearn.__version__,
            "python": sys.version.split()[0], "so_chuoi": int(len(ids)), "tuan_dau": str(weeks[0].date()),
            "tuan_cuoi": str(weeks[-1].date()), "van_tay_doanh_thu": van_tay(D["Rh"]), "moc": {}}
    for o in origins:
        t1 = time.time()
        X, y, w = v2.training_set(o, v2.SEED)
        weight = w ** CFG["p"]
        weight = weight / weight.mean()
        for loai in LOAI:
            m = mo_hinh_moi(loai)
            m.fit(X, np.clip(y, 0, 30), sample_weight=weight)
            joblib.dump(m, os.path.join(OUT, f"gbm_{o}_{loai}.joblib"), compress=3)
        cols, Xo, _, idx, s = v2.features(o, D, False)
        tuan = weeks[o].date() if o < len(weeks) else (weeks[-1] + pd.Timedelta(days=7)).date()
        info["moc"][str(o)] = {"tuan_moc": str(tuan), "so_dong_huan_luyen": int(len(y)), "van_tay_dac_trung": van_tay(Xo),
                               "giay": round(time.time() - t1, 1)}
        print(f"  mốc {tuan}: 3 mô hình, {len(y):,} dòng, {time.time() - t1:.0f}s", flush=True)
        del X, y, w

    chuan_bi_chronos2(D, weeks, info)

    o_last = v2.TEST_ORIGINS[-1]
    t1 = time.time()
    mq = muc_quan_trong(joblib.load(os.path.join(OUT, f"gbm_{o_last}_tb.joblib")), o_last, D)
    mq.to_csv(os.path.join(OUT, "muc_quan_trong.csv"), index=False, encoding="utf-8-sig")
    print(f"mức quan trọng hoán vị: {time.time() - t1:.0f}s; 5 đặc trưng đầu:", list(mq["dac_trung"][:5]), flush=True)
    info["giay_tong"] = round(time.time() - t0, 1)
    info["thoi_diem_huan_luyen"] = time.strftime("%Y-%m-%d %H:%M")
    json.dump(info, open(os.path.join(OUT, "thong_tin_mo_hinh.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"xong: {info['giay_tong'] / 60:.1f} phút, mô hình ở {OUT}", flush=True)


if __name__ == "__main__":
    main()
