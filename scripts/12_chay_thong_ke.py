"""Chạy họ thống kê cổ điển ở 8 mốc, lưu dự báo SỐ LƯỢNG từng chuỗi vào _cache/ (một file .npy cho mỗi mô hình x mốc).

Chạy:  python scripts/12_chay_thong_ke.py nhanh      (mốc + làm trơn mũ + gián đoạn, vài phút)
       python scripts/12_chay_thong_ke.py tsb_luoi   (lưới tham số TSB, để chọn trên validation)
       python scripts/12_chay_thong_ke.py arima      (AutoARIMA, khoảng 1,5 giờ trên 2 nhân CPU)

Nguyên tắc
  - Tại mốc o mỗi chuỗi chỉ thấy lượng bán các tuần history_start .. o-1 (không thấy gì của tương lai, không thấy chuỗi khác).
  - Chuỗi chưa có lịch sử tại mốc (chưa ra mắt) -> dự báo 0, giống mọi phương pháp của nhóm.
  - Mỗi mốc khớp lại mô hình từ đầu (huấn luyện lại ở cả 8 mốc).
  - Dự báo âm (ARIMA, ETS có thể ra số âm) được cắt về 0 vì lượng bán không âm.
  - Nếu một mô hình không khớp được trên một chuỗi (thường do chuỗi quá ngắn), StatsForecast dùng Naive thay thế.
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
C = __import__("10_thong_ke_chung")
from statsforecast import StatsForecast
from statsforecast.models import (ADIDA, IMAPA, TSB, AutoARIMA, AutoETS, CrostonSBA, Naive,
                                  SimpleExponentialSmoothingOptimized)

CACHE = os.path.join(C.ROOT, "_cache_thong_ke")
os.makedirs(CACHE, exist_ok=True)
H = C.H
D, ids, weeks, _ = C.base.load_data()
Q, START = D["Qh"], D["start"]
TIMES_FILE = os.path.join(CACHE, "thoi_gian.json" if sys.argv[1] != "tsb_luoi" else "thoi_gian_tsb.json")
times = json.load(open(TIMES_FILE)) if os.path.exists(TIMES_FILE) else {}


def long_df(o):
    """Bảng dài (unique_id, ds, y) của các chuỗi đã có lịch sử tại mốc o; ds là chỉ số tuần."""
    rows = np.flatnonzero(START < o)
    lens = o - START[rows]
    uid = np.repeat(rows, lens)
    ds = np.concatenate([np.arange(START[i], o) for i in rows])
    return pd.DataFrame({"unique_id": uid, "ds": ds, "y": Q[uid, ds]}), rows


def save(name, o, qty):
    np.save(os.path.join(CACHE, f"{name}__{o}.npy"), np.clip(np.nan_to_num(qty), 0, None).astype("float32"))


def add_time(name, sec):
    times[name] = times.get(name, 0.0) + sec
    json.dump(times, open(TIMES_FILE, "w"), indent=1)


def baselines(o):
    st = C.base.series_state(o, D)
    age = st["age"]
    t = time.time()
    naive = np.repeat(Q[:, o - 1][:, None], H, axis=1)
    save("Naive", o, naive); add_time("Naive", time.time() - t)
    t = time.time()
    seas = Q[:, o - 52:o - 52 + H]                                    # cùng tuần năm trước
    save("SeasonalNaive", o, np.where((age >= 52)[:, None], seas, naive)); add_time("SeasonalNaive", time.time() - t)
    t = time.time()
    wa = C.base.wmean(Q, o, 13, age)                                   # trung bình 13 tuần gần nhất (tính cả tuần 0)
    save("WindowAverage13", o, np.repeat(wa[:, None], H, axis=1)); add_time("WindowAverage13", time.time() - t)


def run_sf(models, o, Y, rows, n_jobs=2):
    """models: dict tên -> đối tượng mô hình StatsForecast. Mỗi mô hình chạy riêng để đo thời gian riêng."""
    for name, m in models.items():
        t = time.time()
        f = StatsForecast(models=[m], freq=1, n_jobs=n_jobs, fallback_model=Naive()).forecast(df=Y, h=H)
        col = [c for c in f.columns if c not in ("unique_id", "ds")][0]
        out = np.zeros((len(ids), H))
        uid = f["unique_id"].to_numpy().reshape(-1, H)[:, 0]
        out[uid] = f[col].to_numpy().reshape(-1, H)
        save(name, o, out)
        add_time(name, time.time() - t)
        print(f"  mốc {o} {name}: {time.time() - t:.1f}s", flush=True)


def main(mode):
    for o in C.ORIGINS:
        Y, rows = long_df(o)
        print(f"mốc {o} ({weeks[o].date()}): {len(rows)} chuỗi có lịch sử", flush=True)
        if mode == "nhanh":
            baselines(o)
            run_sf({"SES": SimpleExponentialSmoothingOptimized(), "AutoETS": AutoETS(season_length=1, model="ZZN"),
                    "CrostonSBA": CrostonSBA(), "ADIDA": ADIDA(), "IMAPA": IMAPA()}, o, Y, rows)
        elif mode == "tsb_luoi":
            grid = {f"TSB_d{a}_p{b}": TSB(alpha_d=a, alpha_p=b) for a in (0.05, 0.1, 0.2, 0.3) for b in (0.05, 0.1, 0.2, 0.3)}
            run_sf(grid, o, Y, rows)
        elif mode == "arima":
            run_sf({"AutoARIMA": AutoARIMA(max_p=2, max_q=2, approximation=True)}, o, Y, rows)


if __name__ == "__main__":
    main(sys.argv[1])
