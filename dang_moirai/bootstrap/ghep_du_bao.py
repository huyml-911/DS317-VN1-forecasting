"""Ghép dự báo kiểm tra (mốc 131, 144, 157, 170) của nhiều hệ thành một bảng cho bootstrap_vn1.py.

Dùng:  python ghep_du_bao.py <file ra .parquet> TÊN=thư_mục/tiền_tố [TÊN=...]
Ví dụ: python ghep_du_bao.py ghep_du_bao.parquet C=du_bao_C/V2_Tron S1=../du_bao/S1_MoiraiFT S2=du_bao_S2/S2_TiRex
  -> đọc {tiền_tố}_2023Q1_0.csv ... {tiền_tố}_2023Q4_0.csv.

Nhận hai dạng file: dạng dài (id, origin, week, yhat) hoặc dạng ngang (unique_id + 13 cột ngày tuần).
Bảng ra: unique_id, moc, y (doanh thu thực tế gốc), và một cột dự báo mỗi hệ; 15.053 x 13 x 4 dòng.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cham_diem as c

QUY = {131: "2023Q1", 144: "2023Q2", 157: "2023Q3", 170: "2023Q4"}


def doc(g, path, o):
    df = pd.read_csv(path)
    if {"id", "origin", "week", "yhat"} <= set(df.columns):
        df["origin"] = pd.to_datetime(df["origin"]); df["week"] = pd.to_datetime(df["week"])
        return c.from_long(g, df[["id", "origin", "week", "yhat"]], [o])[o]
    t = df.set_index("unique_id")
    assert t.index.is_unique and len(t.columns) == c.H, path
    want = [pd.Timestamp(g.weeks[o]) + pd.Timedelta(days=7 * h) for h in range(c.H)]
    assert [pd.Timestamp(x) for x in t.columns] == want, f"{path}: cột tuần lệch mốc"
    t = t.reindex(g.ids)
    assert not t.isna().any().any(), f"{path}: thiếu chuỗi hoặc ô trống"
    return t.to_numpy(float)


def main(out, specs):
    g = c.load_grid()
    he = dict(s.split("=", 1) for s in specs)
    y = {h: {o: doc(g, f"{p}_{q}_0.csv", o) for o, q in QUY.items()} for h, p in he.items()}
    for h in he:
        print(h, "điểm kiểm tra", round(c.cham(g, y[h], list(QUY))["vn1"], 2))
    rows = [pd.DataFrame({"unique_id": np.repeat(g.ids, c.H), "moc": o, "y": g.R[:, o:o + c.H].ravel(),
                          **{h: y[h][o].ravel() for h in he}}) for o in QUY]
    d = pd.concat(rows, ignore_index=True)
    d.to_parquet(out, index=False)
    print(d.shape, "->", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
