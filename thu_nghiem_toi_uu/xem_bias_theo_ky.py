"""In MAE% và Bias% từng kỳ (8 mốc) của vài thành phần, để xem độ lệch có ổn định giữa 2022 và 2023 không."""
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
_spec = importlib.util.spec_from_file_location("forecast_v2", os.path.join(ROOT, "scripts", "07_forecast_v2.py"))
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)
base = v2.base
ORIGINS = v2.VAL_ORIGINS + v2.TEST_ORIGINS
D, ids, weeks, _ = base.load_data()
store = {o: v2.init_store(o, D) for o in ORIGINS}
TP = os.path.join(HERE, "thanh_phan")
for name in ["naive", "gbm", "gbm_trung_vi", "tsb_a0.2"]:
    arr = np.load(os.path.join(TP, f"{name}.npy"))
    s = [base.score(store, [o], lambda o, i=i: arr[i]) for i, o in enumerate(ORIGINS)]
    print(f"{name:14s} bias% " + " ".join(f"{x['bias'] * 100:+6.1f}" for x in s) + "   mae% " + " ".join(f"{x['wmape'] * 100:5.1f}" for x in s))
print("mốc:", [str(weeks[o].date()) for o in ORIGINS])
print(json.dumps({k: v.get("k") for k, v in json.load(open(os.path.join(HERE, "trong_so_chon.json"), encoding="utf-8")).items()
                  if isinstance(v, dict) and "k" in v}, ensure_ascii=False))
