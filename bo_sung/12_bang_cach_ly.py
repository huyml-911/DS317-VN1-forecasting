"""Bảng cách ly dòng lỗi: mọi ô chuỗi-tuần vi phạm luật chất lượng dữ liệu được tách ra một bảng riêng, kèm mã luật
và cách pipeline xử lý. Luật giống notebooks/04_chat_luong_du_lieu.py (R3, R6, R7, R8, R9 là các luật có vi phạm).

Đầu ra (reports/bo_sung/):
  bang_cach_ly.csv           một dòng cho mỗi (ô, luật): unique_id, tuần, số lượng, giá gốc, mã luật
  bang_cach_ly_tom_tat.csv   số ô, số chuỗi theo luật và cách xử lý trong pipeline
Chạy: python bo_sung/12_bang_cach_ly.py   (trong thư mục VN1/huy-forecasting/)
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.environ.get("VN1_DATA_DIR") or next((p for p in (os.path.join(ROOT, "raw"), os.path.join(ROOT, "..", "data", "raw", "vn1-forecasting")) if os.path.isdir(p)), os.path.join(ROOT, "raw"))
OUT = os.path.join(ROOT, "reports", "bo_sung")
KEYS = ["Client", "Warehouse", "Product"]
XU_LY = {
    "R3": ("Giá ≤ 0 ở tuần có bán", "Coi là thiếu, điền bằng giá hợp lệ gần nhất của chuỗi"),
    "R6": ("Cùng sản phẩm, cùng tuần, giá chênh > 10 lần giữa các chuỗi", "Giữ nguyên, chỉ theo dõi"),
    "R7": ("Giá nhảy > 10 lần so với tuần liền trước", "Giữ nguyên, chỉ theo dõi"),
    "R8": ("Số lượng > 20 lần trung vị các tuần có bán của chuỗi", "Giữ nguyên, gắn cờ is_spike"),
    "R9": ("Số lượng lặp lại y hệt ≥ 13 tuần liên tiếp", "Nhà bán hàng 0: cắt khỏi lịch sử và tập chấm (đang thử cách khác)"),
}


def main():
    os.makedirs(OUT, exist_ok=True)
    rd = lambda f: pd.read_csv(os.path.join(RAW, f)).set_index(KEYS)
    S = pd.concat([rd("Phase 0 - Sales.csv"), rd("Phase 1 - Sales.csv")], axis=1).sort_index()
    P = pd.concat([rd("Phase 0 - Price.csv"), rd("Phase 1 - Price.csv")], axis=1).reindex(index=S.index, columns=S.columns)
    weeks = pd.to_datetime(S.columns)
    uid = (S.index.get_level_values("Client").astype(str) + "_" + S.index.get_level_values("Warehouse").astype(str) + "_"
           + S.index.get_level_values("Product").astype(str)).to_numpy()
    Sv, Pv = S.to_numpy(dtype=float), P.to_numpy(dtype=float)
    sale = Sv > 0
    n, T = Sv.shape
    flags = {}
    flags["R3"] = sale & (Pv <= 0)
    obs = sale & (Pv > 0)
    r, c = np.nonzero(obs)
    pl = pd.DataFrame({"product": S.index.get_level_values("Product").to_numpy()[r], "week": c, "price": Pv[r, c], "r": r})
    g = pl.groupby(["product", "week"])["price"].agg(["min", "max", "size"])
    bad = g[(g["size"] >= 2) & (g["max"] / g["min"] > 10)].index
    m6 = pl.set_index(["product", "week"]).index.isin(bad)
    flags["R6"] = np.zeros_like(sale)
    flags["R6"][pl["r"].to_numpy()[m6], pl["week"].to_numpy()[m6]] = True
    both = obs[:, 1:] & obs[:, :-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(both, Pv[:, 1:] / Pv[:, :-1], np.nan)
    flags["R7"] = np.zeros_like(sale)
    flags["R7"][:, 1:] = both & ((ratio > 10) | (ratio < 0.1))
    med = np.nanmedian(np.where(sale, Sv, np.nan), axis=1)
    flags["R8"] = Sv > 20 * med[:, None]
    run = np.where(sale[:, 0], 1, 0)
    runlen = np.zeros_like(Sv, dtype=int); runlen[:, 0] = run
    for t in range(1, T):
        run = np.where(sale[:, t] & (Sv[:, t] == Sv[:, t - 1]), run + 1, np.where(sale[:, t], 1, 0)); runlen[:, t] = run
    in_run = np.zeros_like(sale); carry = np.zeros(n, dtype=int)
    for t in range(T - 1, -1, -1):
        carry = np.where(runlen[:, t] >= 13, runlen[:, t], np.where((carry > 1) & (runlen[:, t] > 0), carry - 1, 0))
        in_run[:, t] = carry > 0
        carry = np.where(runlen[:, t] == 1, 0, carry)
    flags["R9"] = in_run

    parts, summ = [], []
    for code, M in flags.items():
        rr, cc = np.nonzero(M)
        parts.append(pd.DataFrame({"unique_id": uid[rr], "client": S.index.get_level_values("Client").to_numpy()[rr], "week": weeks.values[cc],
                                   "sales": Sv[rr, cc], "price_raw": Pv[rr, cc], "luat": code}))
        summ.append({"luat": code, "noi_dung": XU_LY[code][0], "so_o": int(M.sum()), "so_chuoi": int(M.any(axis=1).sum()),
                     "pct_o_co_ban": float(M.sum() / sale.sum() * 100), "xu_ly_trong_pipeline": XU_LY[code][1]})
    q = pd.concat(parts, ignore_index=True).sort_values(["luat", "unique_id", "week"])
    q.to_csv(os.path.join(OUT, "bang_cach_ly.csv"), index=False, encoding="utf-8")
    s = pd.DataFrame(summ)
    s.loc[len(s)] = {"luat": "Tổng (ô khác nhau)", "noi_dung": "Ô vi phạm ít nhất một luật", "so_o": int(q[["unique_id", "week"]].drop_duplicates().shape[0]),
                     "so_chuoi": int(q["unique_id"].nunique()), "pct_o_co_ban": float(q[["unique_id", "week"]].drop_duplicates().shape[0] / sale.sum() * 100),
                     "xu_ly_trong_pipeline": ""}
    s.to_csv(os.path.join(OUT, "bang_cach_ly_tom_tat.csv"), index=False, encoding="utf-8-sig")
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
