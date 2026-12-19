"""Dựng ma trận doanh thu (15.053 chuỗi x 183 tuần) cho từng hàng của cột Moirai FT.

Nguồn: clean/vn1_long.parquet (tạo bằng scripts/01_clean.py). Chỉ đọc.
  V2 : lịch sử từ tuần bán đầu (L0), giá 0/trống coi là thiếu rồi điền tới rồi lui (Z0, P0).
  S2 : L1 + Z1 + P1  giữ số 0 đầu chuỗi, giữ giá 0 (doanh thu 0), giá trống để trống (doanh thu NaN = không quan sát được).
Ma trận trả về có NaN ở ô "có bán nhưng không có giá" (chỉ hàng P1), ô trước tuần bán đầu = 0.
"""
import os
import numpy as np
import pandas as pd

CLEAN = os.environ.get("VN1_CLEAN", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "clean", "vn1_long.parquet"))


def nap_bang():
    return pd.read_parquet(CLEAN)


def luoi(df):
    weeks = pd.DatetimeIndex(sorted(df["week"].unique()))
    ids = np.sort(df["unique_id"].unique())
    return ids, weeks


def pivot(df, ids, weeks, col):
    return df.pivot(index="unique_id", columns="week", values=col).reindex(index=ids, columns=weeks).to_numpy()


def ma_tran(df, ids, weeks):
    """Trả về dict: Q số lượng (0 trước tuần bán đầu), R_v2 doanh thu V2, R_p1 doanh thu P1 (NaN khi giá trống), first tuần bán đầu."""
    Q = np.nan_to_num(pivot(df, ids, weeks, "sales"))
    R_v2 = np.nan_to_num(pivot(df, ids, weeks, "revenue"))
    Praw = pivot(df, ids, weeks, "price_raw")
    # P1 + Z1: giá gốc, 0 giữ nguyên, trống để trống
    R_p1 = np.where(Q > 0, np.where(np.isnan(Praw), np.nan, Q * np.nan_to_num(Praw)), 0.0)
    first = df.groupby("unique_id")["first_sale_week"].first().loc[ids].values
    first = np.searchsorted(weeks.values, first)
    return {"Q": Q, "R_v2": R_v2, "R_p1": R_p1, "first": first, "Praw": Praw}
