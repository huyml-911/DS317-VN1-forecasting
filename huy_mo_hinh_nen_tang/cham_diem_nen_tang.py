"""Chấm dự báo của họ mô hình nền tảng (tải từ Kaggle) bằng code chung của nhóm, ghi ket_qua/Huy/ket_qua.csv.

Chạy:  python huy_mo_hinh_nen_tang/cham_diem_nen_tang.py

Đọc ket_qua_kaggle/ket_qua/Huy/du_bao_<mô hình>.parquet (cột id, origin, week, yhat; 8 mốc) và thoi_gian.json.
Điểm dùng vn1() của scripts/07_forecast_v2.py, nhóm kiểu nhu cầu lấy từ series_state() ở từng mốc (qua init_store).
vn1_val: 4 mốc xác thực 2022; vn1_test, mae_test, bias_test, vn1_<nhóm>: 4 mốc kiểm tra 2023.
mae_test và bias_test là trung bình của từng kỳ 13 tuần (cùng cách lấy trung bình với điểm VN1), bias có dấu.
"""
import importlib.util
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(HERE, "ket_qua_kaggle", "ket_qua", "Huy")
OUT = os.path.join(HERE, "ket_qua", "Huy")

_spec = importlib.util.spec_from_file_location("forecast_v2", os.path.join(ROOT, "scripts", "07_forecast_v2.py"))
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)
base, H = v2.base, v2.H
VAL, TEST = v2.VAL_ORIGINS, v2.TEST_ORIGINS

MODELS = [("nen_tang", "zero_shot", "ChronosBolt_small"), ("nen_tang", "zero_shot", "Chronos2"),
          ("nen_tang", "bien_phu", "Chronos2_co_gia"), ("nen_tang", "tinh_chinh", "Chronos2_tinh_chinh"),
          ("nen_tang", "tinh_chinh", "Chronos2_tinh_chinh_2lan")]


def main():
    D, ids, weeks, seller0 = base.load_data()
    store = {o: v2.init_store(o, D) for o in VAL + TEST}
    p_tg = os.path.join(SRC, "thoi_gian.json")
    tg = json.load(open(p_tg, encoding="utf-8")) if os.path.exists(p_tg) else {"thoi_gian_phut": {}}
    phan_cung = tg.get("phan_cung", "Kaggle T4")

    co = []
    for ho, nhanh, name in MODELS:
        p = os.path.join(SRC, f"du_bao_{name}.parquet")
        if not os.path.exists(p):
            continue
        d = pd.read_parquet(p)
        assert list(d.columns) == ["id", "origin", "week", "yhat"], d.columns
        assert len(d) == len(ids) * H * len(VAL + TEST), f"{name}: số dòng {len(d)}"
        for o in VAL + TEST:
            x = d[d["origin"] == weeks[o]]
            assert np.array_equal(x["id"].to_numpy()[::H], ids), f"{name}: thứ tự chuỗi ở mốc {o}"
            assert np.array_equal(x["week"].to_numpy()[:H], weeks[o:o + H].values), f"{name}: tuần ở mốc {o}"
            m = x["yhat"].to_numpy().reshape(len(ids), H)
            assert np.isfinite(m).all() and (m >= 0).all()
            store[o]["fc"][name] = m
        co.append((ho, nhanh, name, tg["thoi_gian_phut"].get(name)))

    rows = []
    for ho, nhanh, name, phut in [("moc_so_sanh", "naive", "naive", 0.0)] + co:
        pick = lambda o, k=name: store[o]["fc"][k]
        per = [base.score(store, [o], pick) for o in TEST]
        row = {"ho": ho, "nhanh": nhanh, "model": name,
               "vn1_val": v2.vn1(store, VAL, pick) * 100, "vn1_test": v2.vn1(store, TEST, pick) * 100,
               "mae_test": np.mean([s["wmape"] for s in per]) * 100, "bias_test": np.mean([s["bias"] for s in per]) * 100}
        for g in ["smooth", "erratic", "intermittent", "lumpy"]:
            c = base.GROUPS.index(g)
            row[f"vn1_{g}"] = v2.vn1(store, TEST, pick, lambda o, c=c: store[o]["group"] == c) * 100
        row["thoi_gian_phut"] = phut
        row["phan_cung"] = "" if name == "naive" else phan_cung
        rows.append(row)

    os.makedirs(OUT, exist_ok=True)
    bang = pd.DataFrame(rows).round(2)
    bang.to_csv(os.path.join(OUT, "ket_qua.csv"), index=False)
    pd.set_option("display.width", 250)
    print(bang.to_string(index=False))
    print("Đã ghi", os.path.join(OUT, "ket_qua.csv"))


if __name__ == "__main__":
    main()
