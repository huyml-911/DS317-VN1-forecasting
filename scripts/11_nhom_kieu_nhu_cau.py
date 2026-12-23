"""EDA: gán mỗi chuỗi ở mỗi mốc vào 1 trong 4 nhóm kiểu nhu cầu (smooth, erratic, intermittent, lumpy).

Ghi ../ket_qua/Van/nhom_kieu_nhu_cau.csv (id, origin, group, adi, cv2, so_tuan_lich_su, so_tuan_co_ban, nhom_mo_rong)
và mo_ta_nhom.csv; in bảng mô tả nhóm (số chuỗi, tỷ lệ tuần bằng 0, tỷ trọng doanh thu 13 tuần tới) để đưa vào tra_loi.md.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
C = __import__("10_thong_ke_chung")

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(C.ROOT), "ket_qua", "Van")
os.makedirs(OUT, exist_ok=True)
D, ids, weeks, seller0 = C.base.load_data()
TEAM = C.base.GROUPS

rows, desc = [], []
for o in C.ORIGINS:
    g, st = C.sb_groups(o, D)
    e = g >= 0
    n_nz = (D["Qh"][:, :o] > 0).sum(axis=1)
    rows.append(pd.DataFrame({"id": ids[e], "origin": weeks[o].date(), "group": np.array(C.SB)[g[e]],
                              "adi": np.round(st["adi"][e], 3), "cv2": np.round(np.nan_to_num(st["cv2"][e]), 3),
                              "so_tuan_lich_su": st["age"][e], "so_tuan_co_ban": n_nz[e],
                              "nhom_mo_rong": np.array(TEAM)[st["group"][e]]}))
    fut = np.where(~D["F"][:, o:o + C.H], D["R"][:, o:o + C.H], 0).sum(axis=1)
    hist_zero = 1 - n_nz / np.maximum(st["age"], 1)
    for c, name in enumerate(C.SB):
        m = g == c
        desc.append({"origin": str(weeks[o].date()), "tap": "val" if o in C.VAL else "test", "group": name, "so_chuoi": int(m.sum()),
                     "ty_le_tuan_0": float(hist_zero[m].mean()), "ty_trong_doanh_thu_13_tuan_toi": float(fut[m].sum() / fut.sum())})
    desc.append({"origin": str(weeks[o].date()), "tap": "val" if o in C.VAL else "test", "group": "chua_ra_mat", "so_chuoi": int((~e).sum()),
                 "ty_le_tuan_0": None, "ty_trong_doanh_thu_13_tuan_toi": float(fut[~e].sum() / fut.sum())})

df = pd.concat(rows, ignore_index=True)
df.to_csv(os.path.join(OUT, "nhom_kieu_nhu_cau.csv"), index=False)
d = pd.DataFrame(desc)
d.to_csv(os.path.join(OUT, "mo_ta_nhom.csv"), index=False)
print(df.shape)
print(d.pivot_table(index="group", columns="origin", values="so_chuoi"))
print(d.groupby(["tap", "group"])[["so_chuoi", "ty_le_tuan_0", "ty_trong_doanh_thu_13_tuan_toi"]].mean().round(3))
print(pd.crosstab(df["group"], df["nhom_mo_rong"]))
