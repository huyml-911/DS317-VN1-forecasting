"""Đổi dự báo số lượng sang doanh thu, chấm điểm VN1, chọn tham số trên validation, ghi file nộp.

Chạy:  python scripts/13_cham_diem_thong_ke.py [thư mục ra]       (mặc định ../ket_qua/Van, cạnh thư mục dự án)
Ghi:   ket_qua.csv, du_bao_<mô hình>.parquet, chan_doan.json (số liệu phụ dùng cho tra_loi.md)

Doanh thu dự báo = số lượng dự báo x giá gần nhất đã biết của chuỗi (giá tuần o-1, đã điền tiếp từ lần bán trước).
Giá tương lai không biết trước nên mọi mô hình trong họ này dùng cùng một giá; khác biệt điểm chỉ đến từ số lượng.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
C = __import__("10_thong_ke_chung")
CACHE = os.path.join(C.ROOT, "_cache_thong_ke")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(C.ROOT), "ket_qua", "Van")
os.makedirs(OUT, exist_ok=True)
H, VAL, TEST, ORIG = C.H, C.VAL, C.TEST, C.ORIGINS
HW = "CPU 2 nhân (máy ảo đám mây Linux, 7 GB RAM), không GPU"

D, ids, weeks, seller0 = C.base.load_data()
stores = {o: C.make_store(o, D) for o in ORIG}
sv = {o: stores[o] for o in VAL}
stt = {o: stores[o] for o in TEST}
price = {o: np.nan_to_num(D["P"][:, o - 1])[:, None] for o in ORIG}
times = {}
for f in ("thoi_gian.json", "thoi_gian_tsb.json"):
    p = os.path.join(CACHE, f)
    if os.path.exists(p):
        times.update(json.load(open(p)))


def load(name):
    p0 = os.path.join(CACHE, f"{name}__{ORIG[0]}.npy")
    if not all(os.path.exists(os.path.join(CACHE, f"{name}__{o}.npy")) for o in ORIG):
        return None
    return {o: np.load(os.path.join(CACHE, f"{name}__{o}.npy")).astype(float) * price[o] for o in ORIG}


# ---- chọn tham số TSB trên validation
tsb_grid = sorted({f.split("__")[0] for f in os.listdir(CACHE) if f.startswith("TSB_d")})
tsb_val = {}
for n in tsb_grid:
    fc = load(n)
    if fc is not None:
        tsb_val[n] = C.v2.vn1(sv, VAL, lambda o: fc[o]) * 100
best_tsb = min(tsb_val, key=tsb_val.get)
print("TSB lưới (vn1_val):", {k: round(v, 2) for k, v in sorted(tsb_val.items(), key=lambda x: x[1])[:5]}, "-> chọn", best_tsb)

MODELS = [("moc", "Naive"), ("moc", "SeasonalNaive"), ("moc", "WindowAverage13"),
          ("lam_tron_mu", "SES"), ("lam_tron_mu", "AutoETS"),
          ("arima", "AutoARIMA"),
          ("gian_doan", "CrostonSBA"), ("gian_doan", best_tsb), ("gian_doan", "ADIDA"), ("gian_doan", "IMAPA")]
FC, rows = {}, []
for nhanh, name in MODELS:
    fc = load(name)
    if fc is None:
        print("chưa có", name); continue
    FC[name] = fc
    r = {"ho": "thong_ke", "nhanh": nhanh, "model": name}
    r.update(C.score_row(sv, stt, {o: fc[o] for o in VAL}, {o: fc[o] for o in TEST}))
    tm = times.get(name, 0) + (sum(v for k, v in times.items() if k.startswith("TSB_d")) - times.get(name, 0) if name == best_tsb else 0)
    r["thoi_gian_phut"] = round(tm / 60, 2)
    r["phan_cung"] = HW
    rows.append(r)

# ---- chọn theo nhóm: mỗi nhóm SB dùng mô hình có điểm VN1 validation thấp nhất của nhóm đó
val_grp = {n: C.score_by_group(sv, VAL, FC[n]) for n in FC}
choice = {g: min(FC, key=lambda n: val_grp[n][g]) for g in C.SB}
combo = {}
for o in ORIG:
    out = np.zeros((len(ids), H))
    for c, g in enumerate(C.SB):
        m = stores[o]["sb"] == c
        out[m] = FC[choice[g]][o][m]
    combo[o] = out
name_combo = "ThongKe_chon_theo_nhom"
FC[name_combo] = combo
r = {"ho": "thong_ke", "nhanh": "chon_theo_nhom", "model": name_combo}
r.update(C.score_row(sv, stt, {o: combo[o] for o in VAL}, {o: combo[o] for o in TEST}))
r["thoi_gian_phut"] = round(sum(x["thoi_gian_phut"] for x in rows if x["model"] in set(choice.values())), 2)
r["phan_cung"] = HW
rows.append(r)
print("chọn theo nhóm:", choice)

res = pd.DataFrame(rows)
cols = ["ho", "nhanh", "model", "vn1_val", "vn1_test", "mae_test", "bias_test", "vn1_smooth", "vn1_erratic", "vn1_intermittent",
        "vn1_lumpy", "thoi_gian_phut", "phan_cung"]
res = res[cols]
res.to_csv(os.path.join(OUT, "ket_qua.csv"), index=False, float_format="%.2f")
pd.set_option("display.width", 250)
print(res.drop(columns=["phan_cung", "ho"]).round(2).to_string(index=False))

# ---- dự báo chi tiết: 8 mốc (4 validation + 4 test), doanh thu
for n, fc in FC.items():
    C.to_long(fc, ids, weeks, ORIG).to_parquet(os.path.join(OUT, f"du_bao_{n}.parquet"), index=False)

# ---- chẩn đoán phục vụ tra_loi.md
diag = {"tsb_luoi_val": tsb_val, "chon_theo_nhom": choice, "val_theo_nhom": val_grp}
diag["test_theo_moc"] = {n: {str(weeks[o].date()): C.v2.vn1(stt, [o], lambda o, n=n: FC[n][o]) * 100 for o in TEST} for n in FC}
diag["test_bias_theo_moc"] = {n: {str(weeks[o].date()): C.base.score(stt, [o], lambda o, n=n: FC[n][o])["bias"] * 100 for o in TEST} for n in FC}
diag["test_bias_theo_nhom"] = {n: {g: float(np.mean([C.base.score(stt, [o], lambda o, n=n: FC[n][o], lambda o, c=c: stt[o]["sb"] == c)["bias"]
                                                     for o in TEST])) * 100 for c, g in enumerate(C.SB)} for n in FC}
# theo độ dài lịch sử tại mốc
buckets = [(0, 52, "<52 tuần"), (52, 104, "52-103 tuần"), (104, 999, ">=104 tuần")]
age = {o: C.base.series_state(o, D)["age"] for o in TEST}
diag["test_theo_do_dai"] = {n: {lab: C.v2.vn1(stt, TEST, lambda o, n=n: FC[n][o], lambda o, a=a, b=b: (age[o] >= a) & (age[o] < b) & (age[o] > 0)) * 100
                                for a, b, lab in buckets} for n in FC}
diag["do_dai_phan_bo"] = {lab: {"so_chuoi_tb": float(np.mean([((age[o] >= a) & (age[o] < b) & (age[o] > 0)).sum() for o in TEST])),
                                "ty_trong_doanh_thu": float(np.mean([np.where(stt[o]["valid"], stt[o]["actual"], 0)[(age[o] >= a) & (age[o] < b) & (age[o] > 0)].sum()
                                                                     / np.where(stt[o]["valid"], stt[o]["actual"], 0).sum() for o in TEST]))} for a, b, lab in buckets}
diag["trung_vi_tuan_lich_su_test"] = {str(weeks[o].date()): float(np.median(age[o][age[o] > 0])) for o in TEST}
# tỷ lệ chuỗi bị dự báo 0 cả 13 tuần
diag["ty_le_du_bao_0_test"] = {n: float(np.mean([(FC[n][o][stt[o]["sb"] >= 0].sum(axis=1) == 0).mean() for o in TEST])) for n in FC}
# nhà bán hàng 0 so với phần còn lại
diag["test_nha_ban_hang_0"] = {n: {"nbh0": C.v2.vn1(stt, TEST, lambda o, n=n: FC[n][o], lambda o: seller0) * 100,
                                   "con_lai": C.v2.vn1(stt, TEST, lambda o, n=n: FC[n][o], lambda o: ~seller0) * 100} for n in FC}
# MAE% và |bias| riêng intermittent+lumpy
for c, g in enumerate(C.SB):
    diag.setdefault("test_mae_theo_nhom", {})
for n in FC:
    diag.setdefault("test_mae_theo_nhom", {})[n] = {g: float(np.mean([C.base.score(stt, [o], lambda o, n=n: FC[n][o], lambda o, c=c: stt[o]["sb"] == c)["wmape"]
                                                                       for o in TEST])) * 100 for c, g in enumerate(C.SB)}
json.dump(diag, open(os.path.join(C.ROOT, "chan_doan_thong_ke.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: diag[k] for k in ("chon_theo_nhom", "trung_vi_tuan_lich_su_test", "do_dai_phan_bo")}, ensure_ascii=False, indent=1))
