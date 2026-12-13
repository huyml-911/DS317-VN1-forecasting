"""Chuyển dự báo Chronos-2 của Vi ({hàng}_Chronos-2_{mốc}_0.csv, dạng ngang unique_id + 13 tuần)
sang chronos2/{hàng}.parquet (id, origin, week, yhat; đủ mọi chuỗi, đúng thứ tự Goc.ids) để tron.py đọc.

Chạy:  python thuc_nghiem_huy/nhap_chronos2_vi.py [thư mục csv]   (mặc định thuc_nghiem_huy/chronos2_vi_raw)
T1, T2, N1, N2 dùng Chronos-2 của V2 (Chronos-2 không huấn luyện nên lọc tập huấn luyện/chuẩn hoá của GBM không đổi nó).
Chuỗi thiếu trong file của Vi (nếu có) điền 0 và được in ra.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as pl  # noqa: E402

DUNG_V2 = ["T1", "T2", "N1", "N2"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(pl.HERE, "chronos2_vi_raw")
    out_dir = os.path.join(pl.HERE, "chronos2")
    os.makedirs(out_dir, exist_ok=True)
    g = pl.Goc()
    ten = {pl.ten_moc(g, o): o for o in pl.ORIGINS}
    rows = sorted({m.group(1) for f in os.listdir(src) if (m := re.match(r"(\w+)_Chronos-2_\d{4}Q\d_0\.csv$", f))})
    for row in rows:
        parts = []
        for q, o in ten.items():
            d = pd.read_csv(os.path.join(src, f"{row}_Chronos-2_{q}_0.csv")).set_index("unique_id")
            wk = pd.to_datetime(d.columns)
            assert len(wk) == pl.H and (wk == g.weeks[o:o + pl.H]).all(), (row, q, wk[0])
            thieu = len(pd.Index(g.ids).difference(d.index))
            if thieu:
                print(f"  {row} {q}: thiếu {thieu} chuỗi -> 0")
            y = d.reindex(g.ids).fillna(0.0).to_numpy(dtype=float)
            parts.append(pd.DataFrame({"id": np.repeat(g.ids, pl.H), "origin": g.weeks[o],
                                       "week": np.tile(g.weeks[o:o + pl.H], len(g.ids)), "yhat": y.ravel()}))
        df = pd.concat(parts, ignore_index=True)
        for r in [row] + (DUNG_V2 if row == "V2" else []):
            df.to_parquet(os.path.join(out_dir, f"{r}.parquet"), index=False)
        print(f"{row}: {len(df)} dòng" + (f" (cũng ghi cho {', '.join(DUNG_V2)})" if row == "V2" else ""), flush=True)


if __name__ == "__main__":
    main()
