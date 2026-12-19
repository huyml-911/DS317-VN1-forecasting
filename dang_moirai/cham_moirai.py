"""Đọc kết quả Kaggle (npz mỗi hàng x mốc), ghi file nộp {hàng}_MoiraiFT_{quý}_0.csv và chấm bằng cham_diem.py.
Dùng:  python cham_moirai.py <thư mục chứa S1_118.npz ...> <hàng> [val|test|all]"""
import os, sys
import numpy as np, pandas as pd
import cham_diem as c

QUY = {79: "2022Q1", 92: "2022Q2", 105: "2022Q3", 118: "2022Q4", 131: "2023Q1", 144: "2023Q2", 157: "2023Q3", 170: "2023Q4"}
OUT = os.environ.get("VN1_DU_BAO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "du_bao"))


def main(src, row, which="all"):
    os.makedirs(OUT, exist_ok=True)
    g = c.load_grid()
    ors = {"val": c.VAL_ORIGINS, "test": c.TEST_ORIGINS, "all": c.ALL_ORIGINS}[which]
    y = {}
    for o in ors:
        p = os.path.join(src, f"{row}_{o}.npz")
        if os.path.exists(p):
            y[o] = np.load(p)["yhat"].astype(float)
    done = [o for o in ors if o in y]
    if len(done) < len(ors):
        print("thiếu mốc:", [o for o in ors if o not in y])
    for o in done:
        df = c.to_long(g, {o: y[o]}, [o]); df["unique_id"] = df["id"]
        df[["id", "origin", "week", "yhat"]].to_csv(os.path.join(OUT, f"{row}_MoiraiFT_{QUY[o]}_0.csv"), index=False)
    res = {}
    for name, grp in (("xac thuc", c.VAL_ORIGINS), ("kiem tra", c.TEST_ORIGINS)):
        if all(o in y for o in grp):
            r = c.cham(g, y, grp); res[name] = r
            print(f"{row} {name}: {r['vn1']:.2f}  mae {r['mae']:.2f} bias {r['bias']:+.2f}  tung quy {[round(k, 2) for k in r['ky']]}")
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "all")
