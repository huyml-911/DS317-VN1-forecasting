"""Xuất dự báo của bản cải tiến trên 4 mốc XÁC THỰC 2022 (seed 0), để hiệu chỉnh khoảng dự báo mà không chạm tập kiểm tra.

scripts/07_forecast_v2.py chỉ lưu dự báo của tập kiểm tra. File này chạy lại đúng cấu hình đã chọn ("moi" + mô hình trung vị
+ trộn theo nhóm) trên mốc xác thực và lưu từng thành phần.

Đầu ra: reports/bo_sung/du_bao_xac_thuc_v2.parquet
  unique_id, origin, h, week, group, moi, trung_vi, naive, mean13, tsb_a0.2, tron, actual, valid (False = ô giai đoạn phẳng, không chấm)
Chạy: python bo_sung/17_xuat_du_bao_xac_thuc.py   (khoảng 8 phút trên máy 2 nhân)
"""
import importlib.util
import json
import os
import shutil

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "bo_sung")
spec = importlib.util.spec_from_file_location("v2", os.path.join(ROOT, "scripts", "07_forecast_v2.py"))
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
v2.CACHE = os.path.join(OUT, "_cache_xac_thuc")
CFG = {"loss": "poisson", "iters": 250, "lr": 0.07, "leaves": 63, "min_leaf": 100, "p": 0.5}
COMPS = ["moi", "trung_vi", "naive", "mean13", "tsb_a0.2"]


def main():
    os.makedirs(v2.CACHE, exist_ok=True)
    v2.SEED = 0
    D, ids, weeks, seller0 = v2.base.load_data()
    n = len(ids)
    H, VAL = v2.H, v2.VAL_ORIGINS
    for t in sorted(set(range(v2.TRAIN_MIN, max(VAL) - H + 1, v2.TRAIN_STEP)) | set(VAL)):
        v2.cache_origin(t, D, True)
    val = {o: v2.init_store(o, D) for o in VAL}
    for o in VAL:
        val[o]["fc"]["moi"] = v2.fit_predict(o, v2.ALL, CFG, n)
        val[o]["fc"]["trung_vi"] = v2.fit_predict(o, v2.ALL, CFG | {"loss": "absolute_error"}, n)
    w = v2.blend_weights(val, VAL, COMPS)
    rows = []
    for o in VAL:
        s = val[o]
        d = {"unique_id": np.repeat(ids, H), "origin": weeks[o], "h": np.tile(np.arange(1, H + 1), n),
             "week": np.tile(weeks[o:o + H].values, n), "group": np.repeat(np.array(v2.GROUPS)[s["group"]], H)}
        d.update({c: s["fc"][c].ravel() for c in COMPS})
        d.update({"tron": v2.blended(val, o, w).ravel(), "actual": s["actual"].ravel(), "valid": s["valid"].ravel()})
        rows.append(pd.DataFrame(d))
    pd.concat(rows, ignore_index=True).to_parquet(os.path.join(OUT, "du_bao_xac_thuc_v2.parquet"), index=False)
    json.dump({"ty_le_tron": {v2.GROUPS[c]: {k: x for k, x in ww.items() if x > 0} for c, ww in w.items()},
               "diem_vn1_tron": v2.vn1(val, VAL, lambda o: v2.blended(val, o, w))},
              open(os.path.join(OUT, "du_bao_xac_thuc_v2.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    shutil.rmtree(v2.CACHE, ignore_errors=True)
    print("xong", json.load(open(os.path.join(OUT, "du_bao_xac_thuc_v2.json"), encoding="utf-8")))


if __name__ == "__main__":
    main()
