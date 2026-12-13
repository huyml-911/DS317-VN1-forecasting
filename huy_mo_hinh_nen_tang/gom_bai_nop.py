"""Gom bài nộp của Huy vào ket_qua/Huy/: chép dự báo 8 mốc, thêm dòng Chronos2_tu_tuan_ban_dau vào ket_qua.csv, kiểm tra định dạng.

Chạy:  python huy_mo_hinh_nen_tang/gom_bai_nop.py
"""
import os
import shutil

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "ket_qua", "Huy")
SRC = os.path.join(HERE, "ket_qua_kaggle", "ket_qua", "Huy")
CB = os.path.join(ROOT, "thu_nghiem_toi_uu")
N_DONG = 15053 * 13 * 8

for m in ["ChronosBolt_small", "Chronos2", "Chronos2_co_gia", "Chronos2_tinh_chinh"]:
    shutil.copy(os.path.join(SRC, f"du_bao_{m}.parquet"), os.path.join(OUT, f"du_bao_{m}.parquet"))
shutil.copy(os.path.join(CB, "du_bao_cong_bang", "du_bao_nen_tang_tu_tuan_ban_dau_C2.parquet"),
            os.path.join(OUT, "du_bao_Chronos2_tu_tuan_ban_dau.parquet"))

# Dòng mới lấy đúng số trong so_sanh_cong_bang.csv
cb = pd.read_csv(os.path.join(CB, "so_sanh_cong_bang.csv"))
r = cb[(cb["ho"] == "nen_tang") & (cb["lich_su"] == "tu_tuan_ban_dau")].iloc[0]
kq = pd.read_csv(os.path.join(OUT, "ket_qua.csv"))
moi = {c: r[c] for c in kq.columns if c in r.index}
moi.update({"ho": "nen_tang", "nhanh": "zero_shot", "model": "Chronos2_tu_tuan_ban_dau"})
kq = pd.concat([kq[kq["model"] != "Chronos2_tu_tuan_ban_dau"], pd.DataFrame([moi])], ignore_index=True)
kq.to_csv(os.path.join(OUT, "ket_qua.csv"), index=False)

for p in sorted(os.listdir(OUT)):
    if p.endswith(".parquet"):
        d = pd.read_parquet(os.path.join(OUT, p))
        ok = list(d.columns) == ["id", "origin", "week", "yhat"] and len(d) == N_DONG and d["origin"].nunique() == 8
        print(f"{p}: {len(d):,} dòng, cột {list(d.columns)}, {d['id'].nunique()} chuỗi, {d['origin'].nunique()} mốc -> "
              f"{'đúng' if ok else 'SAI'}")
    m = p[len("du_bao_"):-len(".parquet")] if p.startswith("du_bao_") else None
    if m is not None and m not in set(kq["model"]):
        print("   không có dòng tương ứng trong ket_qua.csv:", m)
print(kq.to_string(index=False))
