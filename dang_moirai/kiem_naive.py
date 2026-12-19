"""Kiểm dữ liệu: Naive (lặp tuần cuối) chấm trên ma trận của du_lieu.py phải ra đúng số mong đợi, dạng kiểm tra (xác thực)."""
import numpy as np
import cham_diem as c, du_lieu as d
g = c.load_grid()
df = d.nap_bang(); ids, weeks = d.luoi(df)
assert (ids == g.ids).all() and (weeks == g.weeks).all()
m = d.ma_tran(df, ids, weeks)
print("o co ban nhung gia trong:", int(np.isnan(m["R_p1"]).sum()), "| o co ban gia 0:", int(((m["Q"] > 0) & (m["Praw"] == 0)).sum()))
def naive(R, cach):
    out = {}
    for o in c.ALL_ORIGINS:
        last = R[:, o - 1].copy()
        if cach == "nan0": last = np.nan_to_num(last)
        elif cach == "ffill":
            X = R[:, :o]; idx = np.where(~np.isnan(X), np.arange(o)[None, :], -1).max(axis=1)
            last = np.where(idx >= 0, X[np.arange(len(X)), np.maximum(idx, 0)], 0.0)
        out[o] = np.repeat(last[:, None], 13, axis=1)
    return out
def cham(y):
    v = c.cham(g, y, c.VAL_ORIGINS)["vn1"]; t = c.cham(g, y, c.TEST_ORIGINS)["vn1"]; return "%.2f (%.2f)" % (t, v)
print("V2   (R_v2)      :", cham(naive(m["R_v2"], "nan0")), " mong đợi 65,38 (68,62)")
for cach in ("nan0", "ffill"):
    print("S2/P1 (R_p1,", cach, "):", cham(naive(m["R_p1"], cach)), " mong đợi 65,45 (68,64)")
