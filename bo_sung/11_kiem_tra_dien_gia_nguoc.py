"""Kiểm tra rò rỉ của bước điền giá ngược (backward fill) trong scripts/01_clean.py.

Bước làm sạch điền giá thiếu bằng forward fill rồi backward fill. Backward fill chỉ tác động lên các tuần
TRƯỚC tuần đầu tiên có giá hợp lệ của chuỗi. Tại mốc dự báo o, nếu chuỗi chưa có giá hợp lệ nào trước o thì
giá và doanh thu quá khứ của nó (dùng làm đặc trưng) được tính bằng giá lấy từ tuần >= o, tức là thông tin tương lai.

Đầu ra (reports/bo_sung/):
  dien_gia_nguoc_theo_moc.csv   mỗi mốc: số chuỗi đưa vào mô hình, số chuỗi dính giá tương lai, theo nhóm, % doanh thu kỳ tới
  dien_gia_nguoc.json           tóm tắt cho báo cáo
Chạy: python bo_sung/11_kiem_tra_dien_gia_nguoc.py   (trong thư mục VN1/huy-forecasting/)
"""
import importlib.util
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "bo_sung")
_spec = importlib.util.spec_from_file_location("forecast_base", os.path.join(ROOT, "scripts", "06_forecast.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
H, GROUPS, VAL, TEST = base.H, base.GROUPS, base.VAL_ORIGINS, base.TEST_ORIGINS
TRAIN = list(range(30, max(VAL + TEST) - H + 1, 3))          # giống 07_forecast_v2.py


def main():
    os.makedirs(OUT, exist_ok=True)
    D, ids, weeks, seller0 = base.load_data()
    df = pd.read_parquet(os.path.join(ROOT, "clean", "vn1_long.parquet"), columns=["unique_id", "week", "price_raw"])
    fp_week = df[df["price_raw"] > 0].groupby("unique_id")["week"].min().reindex(ids)
    fp = np.where(fp_week.notna(), np.searchsorted(weeks.values, fp_week.fillna(weeks[0]).values), np.iinfo(np.int32).max)
    never = fp_week.isna().to_numpy()

    rows = []
    for o in sorted(set(TRAIN) | set(VAL) | set(TEST)):
        st = base.series_state(o, D)
        age, g = st["age"], st["group"]
        m13, m52 = base.wmean(D["Rh"], o, 13, age), base.wmean(D["Rh"], o, 52, age)
        scale = np.where(m13 > 0, m13, m52)
        used = st["exists"] & (scale > 0) & (g != 5)            # đúng tập chuỗi mà features() của 07 đưa vào
        leak = used & ~never & (fp >= o)
        r = {"moc": o, "tuan": str(weeks[o].date()) if o < len(weeks) else "", "vai_tro": "kiểm tra" if o in TEST else "xác thực" if o in VAL else "huấn luyện",
             "chuoi_dua_vao_mo_hinh": int(used.sum()), "chuoi_dung_gia_tuong_lai": int(leak.sum()),
             **{f"nhom_{GROUPS[c]}": int((leak & (g == c)).sum()) for c in range(8) if (leak & (g == c)).any()}}
        if o + H <= D["R"].shape[1]:
            valid = ~D["F"][:, o:o + H]
            act = np.where(valid, D["R"][:, o:o + H], 0.0)
            r["pct_doanh_thu_ky_toi"] = float(act[leak].sum() / act.sum() * 100)
        rows.append(r)
    t = pd.DataFrame(rows).fillna(0)
    t.to_csv(os.path.join(OUT, "dien_gia_nguoc_theo_moc.csv"), index=False, encoding="utf-8")

    tr = t[t["vai_tro"] == "huấn luyện"]
    summary = {
        "chuoi_khong_bao_gio_co_gia": int(never.sum()),
        "huan_luyen_pct_dong_dung_gia_tuong_lai": float(tr["chuoi_dung_gia_tuong_lai"].sum() / tr["chuoi_dua_vao_mo_hinh"].sum() * 100),
        "xac_thuc": t[t["vai_tro"] == "xác thực"][["tuan", "chuoi_dua_vao_mo_hinh", "chuoi_dung_gia_tuong_lai", "pct_doanh_thu_ky_toi"]].to_dict("records"),
        "kiem_tra": t[t["vai_tro"] == "kiểm tra"][["tuan", "chuoi_dua_vao_mo_hinh", "chuoi_dung_gia_tuong_lai", "pct_doanh_thu_ky_toi"]].to_dict("records"),
        "chuoi_dinh_o_moc_kiem_tra": {str(weeks[o].date()): [str(x) for x in ids[(lambda st: st["exists"] & ~never & (fp >= o))(base.series_state(o, D))]] for o in TEST},
    }
    json.dump(summary, open(os.path.join(OUT, "dien_gia_nguoc.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(t.to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "chuoi_dinh_o_moc_kiem_tra"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
