"""Phần dùng chung cho họ thống kê cổ điển (Vân).

- Đọc dữ liệu bằng đúng hàm load_data() của scripts/06_forecast.py (cùng ma trận chuỗi x tuần, cùng cách cắt lịch sử
  của nhà bán hàng 0) và chấm điểm bằng đúng hàm vn1() của scripts/07_forecast_v2.py, để điểm so được với cả nhóm.
- 8 mốc: xác thực 79, 92, 105, 118 (2022-01-10, 04-11, 07-11, 10-10); kiểm tra 131, 144, 157, 170 (2023-01-09, 04-10, 07-10, 10-09).
- Tại mốc o (chỉ số tuần T) mô hình chỉ thấy các tuần < o, tức tuần cuối cùng nhìn thấy là o-1.
"""
import importlib.util
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


base = _load("forecast_base", "06_forecast.py")
v2 = _load("forecast_v2", "07_forecast_v2.py")
H, VAL, TEST = base.H, base.VAL_ORIGINS, base.TEST_ORIGINS
ORIGINS = VAL + TEST
SB = ["smooth", "erratic", "intermittent", "lumpy"]


def sb_groups(o, D):
    """Nhóm Syntetos-Boylan của mọi chuỗi đã có lịch sử tại mốc o (chỉ dùng tuần < o, tính từ history_start_week).
    ADI = số tuần lịch sử / số tuần có bán ; CV2 = (độ lệch chuẩn / trung bình)^2 của lượng bán ở các tuần có bán.
    Ngưỡng 1,32 và 0,49 (Syntetos, Boylan & Croston 2005). Trả về mã 0..3, -1 nếu chuỗi chưa có lịch sử."""
    st = base.series_state(o, D)
    adi, cv2 = st["adi"], np.nan_to_num(st["cv2"], nan=0.0)   # chuỗi chưa bán tuần nào: CV2 coi là 0 -> intermittent
    g = np.where(adi < 1.32, np.where(cv2 < 0.49, 0, 1), np.where(cv2 < 0.49, 2, 3))
    return np.where(st["exists"], g, -1), st


def make_store(o, D):
    """Cấu trúc 'store' của 06/07 để dùng lại base.score và v2.vn1: actual = doanh thu thật 13 tuần, valid = ô được chấm."""
    s = v2.init_store(o, D)
    g, st = sb_groups(o, D)
    s["sb"] = g
    s["group_team"] = st["group"]
    return s


def score_row(stores_val, stores_test, fc_val, fc_test):
    """fc_*: dict mốc -> ma trận (chuỗi x 13) doanh thu dự báo. Trả về các cột điểm của ket_qua.csv."""
    pv = lambda o: fc_val[o]
    pt = lambda o: fc_test[o]
    row = {"vn1_val": v2.vn1(stores_val, VAL, pv) * 100,
           "vn1_test": v2.vn1(stores_test, TEST, pt) * 100}
    # MAE% và Bias% của test: tính từng kỳ rồi lấy trung bình 4 kỳ (cùng cách với điểm VN1)
    maes, biases = [], []
    for o in TEST:
        sc = base.score(stores_test, [o], pt)
        maes.append(sc["wmape"]); biases.append(sc["bias"])
    row["mae_test"] = float(np.mean(maes)) * 100
    row["bias_test"] = float(np.mean(biases)) * 100
    for c, name in enumerate(SB):
        row[f"vn1_{name}"] = v2.vn1(stores_test, TEST, pt, lambda o, c=c: stores_test[o]["sb"] == c) * 100
    return row


def score_by_group(stores, origins, fc):
    return {name: v2.vn1(stores, origins, lambda o: fc[o], lambda o, c=c: stores[o]["sb"] == c) * 100 for c, name in enumerate(SB)}


def to_long(fc, ids, weeks, origins):
    """Ma trận dự báo -> bảng dài 4 cột id, origin, week, yhat (doanh thu)."""
    parts = []
    n = len(ids)
    for o in origins:
        parts.append(pd.DataFrame({"id": np.repeat(ids, H), "origin": weeks[o],
                                   "week": np.tile(pd.date_range(weeks[o], periods=H, freq="7D").values, n),
                                   "yhat": fc[o].reshape(-1).astype("float32")}))
    return pd.concat(parts, ignore_index=True)
