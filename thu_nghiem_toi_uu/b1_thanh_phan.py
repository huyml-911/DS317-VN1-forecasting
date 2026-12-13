"""Bước 1: chạy lại các thành phần của mô hình v2 (scripts/07_forecast_v2.py) ở cả 8 mốc và lưu riêng từng thành phần.

Chạy:  python thu_nghiem_toi_uu/b1_thanh_phan.py [tên biến thể GBM ...]

Dùng nguyên hàm của 07_forecast_v2.py (đặc trưng, tập huấn luyện, HistGradientBoosting), nhưng ghi cache và kết quả vào
thu_nghiem_toi_uu/ (không đụng reports/forecast_v2). Ở mỗi mốc, mô hình học lại chỉ trên các mốc huấn luyện <= T - 13.
Ghi thanh_phan/<tên>.npy, mảng (8 mốc, số chuỗi, 13), theo thứ tự mốc VAL + TEST.
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "thanh_phan")
_spec = importlib.util.spec_from_file_location("forecast_v2", os.path.join(ROOT, "scripts", "07_forecast_v2.py"))
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)
v2.CACHE = os.path.join(HERE, "_cache")
base, H = v2.base, v2.H
ORIGINS = v2.VAL_ORIGINS + v2.TEST_ORIGINS

C0 = {"loss": "poisson", "iters": 250, "lr": 0.07, "leaves": 63, "min_leaf": 100, "p": 0.5}   # cấu hình v2 đã chọn
GBM = {"gbm": C0,                                        # mô hình trung bình của v2 ("moi")
       "gbm_trung_vi": C0 | {"loss": "absolute_error"},  # mô hình trung vị của v2
       "gbm_p0": C0 | {"p": 0.0},                        # trọng số chuỗi (mức bán)^0
       "gbm_p1": C0 | {"p": 1.0}}                        # trọng số chuỗi (mức bán)^1


def lich_su_tu_tuan_ban_dau(D, ids, weeks):
    """Đổi điểm bắt đầu lịch sử của mỗi chuỗi từ history_start_week sang tuần bán đầu tiên (giữ cả giai đoạn phẳng).
    Ô dùng để chấm điểm (D["F"]) không đổi."""
    import pandas as pd
    df = pd.read_parquet(os.path.join(base.CLEAN, "vn1_long.parquet"), columns=["unique_id", "week", "sales", "revenue",
                                                                                  "price_raw", "first_sale_week"])
    first = df.groupby("unique_id")["first_sale_week"].first().loc[ids].values
    start = np.searchsorted(weeks.values, first)
    piv = lambda c: df.pivot(index="unique_id", columns="week", values=c).reindex(index=ids, columns=weeks).to_numpy()
    hist = np.arange(len(weeks))[None, :] >= start[:, None]
    D = dict(D)
    D["start"] = start
    D["Rh"] = np.where(hist, np.nan_to_num(piv("revenue")), 0.0)
    D["Qh"] = np.where(hist, np.nan_to_num(piv("sales")), 0.0)
    D["Praw"] = np.where(hist, piv("price_raw"), np.nan)
    return D


def main():
    global OUT
    args = sys.argv[1:]
    tu_dau = "--tu-tuan-ban-dau" in args
    chon = [a for a in args if not a.startswith("--")] or ["gbm", "gbm_trung_vi"]
    if tu_dau:
        OUT = OUT + "_tu_tuan_ban_dau"
        v2.CACHE = v2.CACHE + "_tu_tuan_ban_dau"
    os.makedirs(v2.CACHE, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    D, ids, weeks, seller0 = base.load_data()
    if tu_dau:
        D = lich_su_tu_tuan_ban_dau(D, ids, weeks)
        print("lịch sử từ tuần bán đầu tiên", flush=True)
    t0 = time.time()
    train = list(range(v2.TRAIN_MIN, max(ORIGINS) - H + 1, v2.TRAIN_STEP))
    for t in sorted(set(train) | set(ORIGINS)):
        v2.cache_origin(t, D, True)
    print(f"đặc trưng: {len(v2.ALL)} cột, {time.time() - t0:.0f}s", flush=True)

    tg_path = os.path.join(OUT, "thoi_gian.json")
    tg = json.load(open(tg_path, encoding="utf-8")) if os.path.exists(tg_path) else {}
    if not os.path.exists(os.path.join(OUT, "naive.npy")):
        stores = [v2.init_store(o, D) for o in ORIGINS]
        for k in ("naive", "mean13", "tsb_a0.2"):
            np.save(os.path.join(OUT, f"{k}.npy"), np.stack([s["fc"][k] for s in stores]))
        np.save(os.path.join(OUT, "ids.npy"), ids)
        np.save(os.path.join(OUT, "origins.npy"), np.array(ORIGINS))
    for name in chon:
        t1 = time.time()
        out = []
        for o in ORIGINS:
            out.append(v2.fit_predict(o, v2.ALL, GBM[name], len(ids)))
            print(f"  {name} mốc {weeks[o].date()} xong, {time.time() - t1:.0f}s", flush=True)
        np.save(os.path.join(OUT, f"{name}.npy"), np.stack(out))
        tg[name] = round((time.time() - t1) / 60, 2)
        json.dump(tg, open(tg_path, "w", encoding="utf-8"), indent=1)
        print(f"{name}: {tg[name]} phút", flush=True)


if __name__ == "__main__":
    main()
