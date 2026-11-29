"""Read-only train-era EDA of Client 18 (WH177 and other warehouses) and Client 14.

Leakage guard: the long table is cut to week index <= 130 (2023-01-02) right after loading, so no
confirmation or 2023 test week is ever loaded, printed or used. No forecast, result, report or log file is
opened, and no model is trained. Questions and pass criteria are pre-registered in
reports/2026-11-29_train_era_client18_14_eda.md. Run from the project root with Git Bash:
    .venv/Scripts/python.exe -I scripts/eda_train_era_client18_14.py
Terminal text is Vietnamese.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 200)

ROOT = Path(__file__).resolve().parents[1]
LONG = ROOT / "clean" / "vn1_long.parquet"
START = pd.Timestamp("2020-07-06")
T_MAX_WEEK = 130                  # last allowed week index (2023-01-02)
T = T_MAX_WEEK + 1
H = 13
# The 29 selection origins (hardcoded so no results file has to be opened).
SELECTION = [66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107,
             109, 111, 113, 115, 117, 118]
OLD_VAL = [79, 92, 105, 118]
assert len(SELECTION) == 29 and max(SELECTION) + H - 1 == T_MAX_WEEK

# Pre-registered thresholds.
LUMP_X = 2.0
PRICE_SHIFT = 0.10
REG_UP, REG_NEXT = 1.5, 1.25
BLOCK_STARTS = [1 + 13 * k for k in range(10)]   # end-aligned 13-week blocks: weeks 1..130
L1_THR, L2_THR, L3_THR = 0.15, 0.15, 0.05


def title(text: str) -> None:
    print("\n" + "=" * 110 + f"\n{text}\n" + "=" * 110)


def show(df: pd.DataFrame, head: str | None = None, index: bool = True, floatfmt: str = "{:,.2f}") -> None:
    if head:
        print(f"\n--- {head}")
    print(df.to_string(index=index, float_format=lambda v: floatfmt.format(v)))


def vn1(pred: np.ndarray, actual: np.ndarray) -> tuple[float, float, float]:
    den = float(actual.sum())
    if den <= 0:
        return np.nan, np.nan, np.nan
    err = pred - actual
    mae, bias = float(np.abs(err).sum() / den * 100), float(err.sum() / den * 100)
    return mae + abs(bias), mae, bias


def load():
    long = pd.read_parquet(LONG)
    # Leakage guard first: drop every row after week 130 at once.
    wk = ((pd.to_datetime(long["week"]) - START).dt.days // 7).to_numpy()
    long = long[wk <= T_MAX_WEEK].copy()
    long["wi"] = wk[wk <= T_MAX_WEEK]
    assert long["wi"].max() == T_MAX_WEEK and long["week"].max() == START + pd.Timedelta(weeks=T_MAX_WEEK)
    codes, uids = pd.factorize(long["unique_id"], sort=True)
    n = len(uids)
    R, Q = np.zeros((n, T)), np.zeros((n, T))
    PZ, FL = np.zeros((n, T), bool), np.zeros((n, T), bool)
    wi = long["wi"].to_numpy()
    rev, units = long["revenue"].to_numpy(), long["sales"].to_numpy().astype(float)
    # Cells with sales but no usable price (revenue NaN) are treated as 0 revenue and 0 units; counted in NPU.
    NPU = np.zeros((n, T))
    nan_rev = np.isnan(rev)
    NPU[codes, wi] = np.where(nan_rev, units, 0.0)
    R[codes, wi] = np.where(nan_rev, 0.0, rev)
    Q[codes, wi] = np.where(nan_rev, 0.0, units)
    PZ[codes, wi] = long["price_was_zero"].to_numpy()
    FL[codes, wi] = long["is_flat_period"].to_numpy()
    meta = long.groupby(codes).agg(client=("client", "first"), warehouse=("warehouse", "first"),
                                   product=("product", "first"))
    return long, np.asarray(uids), R, Q, PZ, FL, NPU, meta["client"].to_numpy(), meta["warehouse"].to_numpy(), meta["product"].to_numpy()


def describe_units(long: pd.DataFrame, uids, R, Q, client, wh, prod) -> None:
    title("0. ĐƠN VỊ MỘT DÒNG VÀ CẤU TRÚC DỮ LIỆU (chỉ tuần 0 đến 130)")
    print("File gốc Phase 0 Sales/Price: MỘT DÒNG = MỘT CHUỖI (Client, Warehouse, Product); các cột là Client, Warehouse,")
    print("Product (int) và các cột tuần (float, ngày thứ Hai). Sales = số lượng bán, Price = giá giao dịch (trống khi không bán).")
    print("Script này KHÔNG mở file gốc (để không nạp tuần sau 130); dòng gốc bên dưới được dựng lại từ bảng dài, tuần 0 đến 4.")
    i = int(np.flatnonzero((client == 18) & (wh == 177) & (R[:, 60] > 0))[0])
    print(f"\nChuỗi ví dụ {uids[i]}: Client={client[i]}, Warehouse={wh[i]}, Product={prod[i]}")
    print("  Sales  tuần 0..4:", Q[i, :5].tolist())
    print("  Doanh thu tuần 0..4:", np.round(R[i, :5], 2).tolist())
    print("\nBảng dài clean/vn1_long.parquet: MỘT DÒNG = MỘT CHUỖI TRONG MỘT TUẦN (sau khi cắt: tuần 0 đến 130).")
    cols = [("client", "int64", "mã nhà bán hàng"), ("warehouse", "int64", "mã kho"), ("product", "int64", "mã sản phẩm"),
            ("unique_id", "str", "client_warehouse_product"), ("week", "datetime64", "ngày thứ Hai của tuần"),
            ("sales", "int64", "số đơn vị bán trong tuần"), ("price_raw", "float64", "giá thô, 0 nếu nguồn ghi 0"),
            ("price", "float64", "giá đã thay giá 0 bằng giá gần nhất"),
            ("revenue", "float64", "doanh thu tuần = sales x price (mục tiêu dự báo)"),
            ("first_sale_week", "datetime64", "tuần bán đầu tiên của chuỗi"),
            ("weeks_since_first_sale", "int32", "số tuần kể từ lần bán đầu"), ("zero_run", "int32", "số tuần 0 liên tiếp trước tuần này"),
            ("is_spike", "bool", "cờ đỉnh bất thường"), ("price_was_zero", "bool", "giá gốc bằng 0 đã được thay"),
            ("is_test", "bool", "cờ tuần thuộc tập test (luôn False sau khi cắt)"),
            ("is_flat_period", "bool", "tuần số liệu phẳng do suy ra từ số thô hơn (Client 0)"),
            ("history_start_week", "datetime64", "tuần bắt đầu lịch sử dùng được")]
    show(pd.DataFrame(cols, columns=["cột", "kiểu", "ý nghĩa"]), index=False)
    print("\nMột record thật (chuỗi trên, tuần 60):")
    row = long[(long["unique_id"] == uids[i]) & (long["wi"] == 60)].drop(columns=["wi"]).iloc[0]
    print(row.to_string())
    print(f"\nSố dòng sau khi cắt: {len(long):,}; số chuỗi: {len(uids):,}; tuần {long['week'].min().date()} đến {long['week'].max().date()}")
    print(f"is_test có True sau khi cắt: {bool(long['is_test'].any())}")


def block_table(R: np.ndarray, Q: np.ndarray) -> pd.DataFrame:
    """13-week block revenue, regime flag, and the three pre-block signals L1, L2, L3."""
    tot = np.array([R[:, s:s + 13].sum() for s in BLOCK_STARTS])
    rows = []
    for k, s in enumerate(BLOCK_STARTS):
        ref = tot[max(0, k - 4):k].mean() if k >= 2 else np.nan
        ratio = tot[k] / ref if ref and ref > 0 else np.nan
        nxt = tot[k + 1] / ref if (k < 9 and ref and ref > 0) else np.nan
        flag = ""
        if np.isfinite(ratio):
            if ratio >= REG_UP and (k == 9 or nxt >= REG_NEXT):
                flag = "up" if k < 9 else "up?"
            elif ratio <= 1 / REG_UP and (k == 9 or nxt <= 1 / REG_NEXT):
                flag = "down" if k < 9 else "down?"
        l1 = l2 = l3 = np.nan
        if k >= 2:
            w1, w0 = slice(s - 13, s), slice(s - 26, s - 13)
            c1, c0 = (R[:, w1] > 0).sum(0).mean(), (R[:, w0] > 0).sum(0).mean()
            l1 = c1 / c0 - 1 if c0 > 0 else np.nan
            m4, m13 = R[:, s - 4:s].sum() / 4, R[:, s - 13:s].sum() / 13
            l2 = np.log((m4 + 1e-9) / (m13 + 1e-9)) if m13 > 0 else np.nan
            r1, q1, r0, q0 = R[:, w1].sum(1), Q[:, w1].sum(1), R[:, w0].sum(1), Q[:, w0].sum(1)
            ok = (q1 > 0) & (q0 > 0) & (r1 > 0) & (r0 > 0)
            if ok.any():
                lr = np.log((r1[ok] / q1[ok]) / (r0[ok] / q0[ok]))
                l3 = float(np.exp((r0[ok] * lr).sum() / r0[ok].sum()) - 1)
        rows.append({"block": k, "weeks": f"{s}-{s + 12}", "start": (START + pd.Timedelta(weeks=s)).date(),
                     "revenue_M": tot[k] / 1e6, "ratio_vs_ref": ratio, "next_vs_ref": nxt, "flag": flag,
                     "L1_active": l1, "L2_mom": l2, "L3_price": l3})
    return pd.DataFrame(rows)


def period_table(R, Q, labels: np.ndarray, first: np.ndarray, last: np.ndarray) -> pd.DataFrame:
    rows = []
    t_idx = np.arange(T)
    alive_all = (t_idx[None, :] >= first[:, None]) & (first[:, None] >= 0)
    for lab in pd.unique(labels):
        sel = labels == lab
        nw = int(sel.sum())
        rev, units = R[:, sel].sum(), Q[:, sel].sum()
        act = (R[:, sel] > 0).sum(0).mean()
        alive = alive_all[:, sel]
        zero_share = float(((R[:, sel] == 0) & alive).sum() / max(alive.sum(), 1))
        ts = np.flatnonzero(sel)
        entries = int(((first >= ts[0]) & (first <= ts[-1]) & (first > 0)).sum())
        exits = int(((last >= ts[0]) & (last <= ts[-1]) & (last <= T_MAX_WEEK - 26) & (last >= 0)).sum())
        stopped = int(((last >= ts[0]) & (last <= ts[-1]) & (last <= T_MAX_WEEK - 8) & (last >= 0)).sum())
        rows.append({"period": lab, "weeks": nw, "rev_per_wk_M": rev / nw / 1e6, "units_per_wk": units / nw,
                     "uv": rev / units if units > 0 else np.nan, "active_series_per_wk": act,
                     "zero_share_alive": zero_share, "entries": entries, "exits_26wk_silent": exits, "stopped_8wk": stopped})
    return pd.DataFrame(rows)


def q1_level(name, R, Q, uids, wh, prod, dates) -> None:
    title(f"Q1. MỨC DOANH THU VÀ CHẾ ĐỘ: {name}  ({R.shape[0]} chuỗi, tổng {R.sum() / 1e6:,.2f} triệu)")
    sold = R > 0
    first = np.where(sold.any(1), sold.argmax(1), -1)
    last = np.where(sold.any(1), T - 1 - sold[:, ::-1].argmax(1), -1)
    q = dates.to_period("Q").astype(str).to_numpy()
    h = np.array([f"{d.year}H{1 if d.month <= 6 else 2}" for d in dates])
    y = np.array([str(d.year) for d in dates])
    for lab, nm in ((q, "theo quý"), (h, "theo nửa năm"), (y, "theo năm")):
        show(period_table(R, Q, lab, first, last), f"{name}: {nm} (entries = series có tuần bán đầu tiên trong kỳ, bỏ tuần 0; exits = lần bán cuối trong kỳ và im lặng 26 tuần cuối kỳ train, stopped_8wk = im lặng ít nhất 8 tuần cuối kỳ train; cả hai bị chặn phải)", index=False,
             floatfmt="{:,.3f}")
    # concentration per year
    rows = []
    for yy in pd.unique(y):
        sel = y == yy
        tot = R[:, sel].sum()
        s_rev = R[:, sel].sum(1)
        top10 = np.sort(s_rev)[::-1][:10].sum() / tot
        p_rev = pd.Series(s_rev).groupby(prod).sum().sort_values(ascending=False)
        w_rev = pd.Series(s_rev).groupby(wh).sum().sort_values(ascending=False)
        rows.append({"year": yy, "revenue_M": tot / 1e6, "top10_series_share": top10, "top5_product_share": p_rev.iloc[:5].sum() / tot,
                     "top3_products": ",".join(str(p) for p in p_rev.index[:3]), "n_products": int((p_rev > 0).sum()),
                     "warehouse_shares": "; ".join(f"{w}:{v / tot:.1%}" for w, v in w_rev.items() if v / tot >= 0.005)})
    show(pd.DataFrame(rows), f"{name}: tập trung doanh thu theo năm", index=False, floatfmt="{:,.3f}")
    qq = dates.to_period("Q").astype(str).to_numpy()
    rows = []
    for lab in pd.unique(qq):
        sel = qq == lab
        prev_lab = str(pd.Period(lab, "Q") - 4)
        sel0 = qq == prev_lab
        if sel0.sum() == 0 or sel.sum() < 13 or sel0.sum() < 13:
            continue
        rows.append({"quarter": lab, "rev_yoy": R[:, sel].sum() / R[:, sel0].sum() - 1, "units_yoy": Q[:, sel].sum() / Q[:, sel0].sum() - 1,
                     "active_series_yoy": (R[:, sel] > 0).sum(0).mean() / (R[:, sel0] > 0).sum(0).mean() - 1})
    show(pd.DataFrame(rows), f"{name}: tăng trưởng so với cùng quý năm trước (chỉ quý đủ 13 tuần ở cả hai năm)", index=False, floatfmt="{:,.3f}")
    # churn bookkeeping: revenue of series that stopped selling vs series that entered, around the last two quarters
    h1 = np.flatnonzero((dates >= "2022-01-03") & (dates <= "2022-06-27"))
    q4w = np.flatnonzero((dates >= "2022-10-03") & (dates <= "2022-12-26"))
    stopped_s = (last >= 0) & (last <= T_MAX_WEEK - 8)
    new_q4 = (first >= q4w[0]) & (first <= q4w[-1])
    stop_after_h1 = stopped_s & (last >= h1[-1])
    print(f"{name}: chuỗi dừng bán (im lặng >= 8 tuần cuối kỳ, lần bán cuối sau 2022-06): {int(stop_after_h1.sum())}, chiếm {R[stop_after_h1][:, h1].sum() / R[:, h1].sum():.1%} doanh thu nửa đầu 2022; "
          f"chuỗi mới vào trong quý 4 2022: {int(new_q4.sum())}, chiếm {R[new_q4][:, q4w].sum() / R[:, q4w].sum():.1%} doanh thu quý 4 2022")
    # weekly revenue of the last 17 train weeks next to the same weeks 52 weeks earlier
    wk_idx = np.arange(T - 17, T)
    show(pd.DataFrame({"week": [dates[t].date() for t in wk_idx], "rev_M": R.sum(0)[wk_idx] / 1e6, "active": (R[:, wk_idx] > 0).sum(0),
                       "rev_M_52wk_earlier": R.sum(0)[wk_idx - 52] / 1e6, "active_52wk_earlier": (R[:, wk_idx - 52] > 0).sum(0)}),
         f"{name}: 17 tuần cuối của giai đoạn train và cùng tuần cách 52 tuần trước", index=False, floatfmt="{:,.3f}")
    bt = block_table(R, Q)
    show(bt, f"{name}: khối 13 tuần (ref = trung bình 4 khối trước; flag theo tiêu chí đăng ký; L1/L2/L3 đo trong 13 tuần trước khối)", index=False,
         floatfmt="{:,.3f}")


def classify(R, Q, first, i: int, t: int) -> tuple[str, float]:
    """Driver class of one cell and its unit value relative to the median of the previous 13 sold weeks."""
    if t < 13:
        return "left-censored", np.nan
    if t - first[i] < 13:
        return "new", np.nan
    prev = slice(t - 13, t)
    sold = Q[i, prev] > 0
    if not sold.any():
        return "reactivated", np.nan
    uvp = np.median(R[i, prev][sold] / Q[i, prev][sold])
    uv = R[i, t] / Q[i, t] if Q[i, t] > 0 else np.nan
    ratio = uv / uvp if np.isfinite(uv) else np.nan
    return ("price shift" if np.isfinite(ratio) and abs(ratio - 1) > PRICE_SHIFT else "quantity jump"), ratio


def q2_lumps(name, R, Q, uids, dates) -> None:
    title(f"Q2. NGUỒN GỐC CÁC CỤC DOANH THU (lump): {name}")
    n = R.shape[0]
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(R, axis=1)], axis=1)
    m13 = np.full((n, T), np.nan)
    m13[:, 13:] = (cs[:, 13:T] - cs[:, :T - 13]) / 13.0
    lump = (R > 0) & (R >= LUMP_X * m13)
    sold = R > 0
    first = np.where(sold.any(1), sold.argmax(1), -1)
    tot = R.sum()
    flat = np.sort(R.ravel())[::-1]
    print(f"Chia sẻ doanh thu của top 10 / 30 / 100 ô (chuỗi, tuần): {flat[:10].sum() / tot:.1%} / {flat[:30].sum() / tot:.1%} / {flat[:100].sum() / tot:.1%}")
    print(f"Số ô có bán: {int(sold.sum()):,}; ô lump: {int(lump.sum()):,} ({lump.sum() / max(sold.sum(), 1):.1%} số ô bán); doanh thu lump / tổng: {R[lump].sum() / tot:.1%}")
    # driver classes for every lump cell
    ii, tt = np.nonzero(lump)
    out_c = [classify(R, Q, first, i, t) for i, t in zip(ii, tt)]
    cls = np.array([c for c, _ in out_c])
    uvr = np.array([r for _, r in out_c])
    rev = R[ii, tt]
    tab = pd.DataFrame({"class": cls, "rev": rev}).groupby("class").agg(cells=("rev", "size"), revenue_M=("rev", lambda v: v.sum() / 1e6))
    tab["share_of_lump_rev"] = tab["revenue_M"] * 1e6 / rev.sum()
    tab["share_of_scope_rev"] = tab["revenue_M"] * 1e6 / tot
    show(tab.sort_values("revenue_M", ascending=False), f"{name}: nhóm nguyên nhân của ô lump", floatfmt="{:,.3f}")
    ok = np.isfinite(uvr)
    if ok.any():
        w = rev[ok]
        pdir = pd.DataFrame({"lump cells with a price reference": [int(ok.sum())],
                             "rev share, unit value >10% below ref (discount)": [w[uvr[ok] < 1 - PRICE_SHIFT].sum() / w.sum()],
                             "rev share, within +-10%": [w[np.abs(uvr[ok] - 1) <= PRICE_SHIFT].sum() / w.sum()],
                             "rev share, unit value >10% above ref": [w[uvr[ok] > 1 + PRICE_SHIFT].sum() / w.sum()],
                             "rev-weighted median ratio": [float(pd.Series(uvr[ok]).sort_values().iloc[np.searchsorted(np.cumsum(w[np.argsort(uvr[ok])]), w.sum() / 2)])]})
        show(pdir, f"{name}: hướng giá của các ô lump (so với trung vị giá đơn vị 13 tuần bán trước)", index=False, floatfmt="{:,.3f}")
    # top 15 cells
    top = np.argsort(R.ravel())[::-1][:15]
    rows = []
    for f in top:
        i, t = divmod(int(f), T)
        mm = m13[i, t]
        uv = R[i, t] / Q[i, t] if Q[i, t] > 0 else np.nan
        rows.append({"series": uids[i], "week": dates[t].date(), "units": Q[i, t], "unit_value": uv, "revenue_M": R[i, t] / 1e6,
                     "x_trailing13": R[i, t] / mm if (mm and mm > 0) else np.inf, "is_lump": bool(lump[i, t]),
                     "class": classify(R, Q, first, i, t)[0], "share_of_scope": R[i, t] / tot})
    show(pd.DataFrame(rows), f"{name}: 15 ô lớn nhất (x_trailing13 = inf khi trung bình 13 tuần trước bằng 0)", index=False, floatfmt="{:,.3f}")
    # regularity
    reg_rev = tot_rev = 0.0
    n_ser = n_reg = 0
    gaps_all = []
    for i in np.flatnonzero(lump.sum(1) >= 3):
        w = np.flatnonzero(lump[i])
        g = np.diff(w)
        cv = g.std() / g.mean()
        n_ser += 1
        tot_rev += R[i, w].sum()
        if cv <= 0.5:
            n_reg += 1
            reg_rev += R[i, w].sum()
            gaps_all.append(float(np.median(g)))
    print(f"\nChuỗi có >= 3 lump: {n_ser}; trong đó đều đặn (CV khoảng cách <= 0.5): {n_reg}; doanh thu lump của nhóm đều đặn = {reg_rev / max(R[lump].sum(), 1):.1%} tổng doanh thu lump"
          + (f"; khoảng cách trung vị các chuỗi đều đặn: {np.median(gaps_all):.1f} tuần" if gaps_all else ""))
    # calendar clustering
    qend = dates.to_period("Q").end_time.normalize()
    late = (dates.day >= 22)
    qe2 = ((qend - dates).days < 14)
    lump_w = np.where(lump, R, 0.0).sum(0)
    rows = []
    for yy in (2020, 2021, 2022):
        sel = np.asarray(dates.year == yy) & (np.arange(T) >= 13)
        if lump_w[sel].sum() <= 0:
            continue
        for lab, m in (("late-month weeks (start day >= 22)", late), ("last 2 weeks of quarter", qe2)):
            m = np.asarray(m)
            rows.append({"year": yy, "condition": lab, "share_of_weeks": float(m[sel].mean()),
                         "share_of_lump_rev": float(lump_w[sel & m].sum() / lump_w[sel].sum()),
                         "delta_pp": float(lump_w[sel & m].sum() / lump_w[sel].sum() - m[sel].mean()) * 100})
    show(pd.DataFrame(rows), f"{name}: lump theo lịch (ngưỡng đăng ký: lệch >= +10 điểm % ở mọi năm đủ)", index=False, floatfmt="{:,.3f}")
    breadth = lump.sum(0)
    uv_m = np.full((n, T), np.nan)
    uv_m[ii, tt] = np.log(np.where(ok, uvr, np.nan))
    act_n = (R > 0).sum(0)
    ev = np.flatnonzero((breadth >= 0.4 * np.maximum(act_n, 1)) & (np.arange(T) >= 13) & (act_n >= 10))
    if len(ev):
        rows_e = []
        for t in ev:
            wts = np.where(np.isfinite(uv_m[:, t]), R[:, t], 0.0)
            dl = float((np.nan_to_num(uv_m[:, t]) * wts).sum() / wts.sum()) if wts.sum() > 0 else np.nan
            rows_e.append({"week": dates[t].date(), "n_lumping": int(breadth[t]), "n_active": int(act_n[t]),
                           "lump_share_of_week_rev": lump_w[t] / max(R[:, t].sum(), 1e-9), "wmean_dlog_unit_value": dl})
        show(pd.DataFrame(rows_e), f"{name}: tuần đồng loạt (>= 40% chuỗi đang bán cùng lump; wmean_dlog_unit_value < 0 nghĩa là giảm giá)", index=False, floatfmt="{:,.3f}")
        evm = pd.DataFrame({"y": dates.year[ev], "m": dates.month[ev]}).pivot_table(index="m", columns="y", aggfunc="size", fill_value=0)
        show(evm, f"{name}: số tuần đồng loạt theo tháng và năm")
    wk = np.argsort(lump_w)[::-1][:10]
    show(pd.DataFrame({"week": [dates[t].date() for t in wk], "lump_rev_M": lump_w[wk] / 1e6, "share_of_week_rev": lump_w[wk] / np.maximum(R.sum(0)[wk], 1e-9),
                       "n_series_lumping": breadth[wk], "n_series_active": (R[:, wk] > 0).sum(0)}), f"{name}: 10 tuần có doanh thu lump lớn nhất (đồng loạt nhiều chuỗi?)", index=False, floatfmt="{:,.3f}")
    month = pd.DataFrame({"m": dates.month, "y": dates.year, "v": lump_w})
    month = month[(np.arange(T) >= 13) & (dates.year <= 2022)].pivot_table(index="m", columns="y", values="v", aggfunc="sum").fillna(0)
    show((month / month.sum() * 100).round(1), f"{name}: tỷ trọng doanh thu lump theo tháng trong năm (%, mỗi cột cộng 100; 2020 chỉ có tháng 10 đến 12 sau khi đủ lịch sử 13 tuần)")


def q3_price(name, R, Q, PZ, NPU, dates) -> None:
    title(f"Q3. GIÁ HAY SỐ LƯỢNG: {name}")
    q = dates.to_period("Q").astype(str).to_numpy()
    qs = list(pd.unique(q))
    rows = []
    prev = None
    for lab in qs:
        sel = q == lab
        nw = int(sel.sum())
        rev, un = R[:, sel].sum() / nw, Q[:, sel].sum() / nw
        uv = rev / un
        rec = {"quarter": lab, "weeks": nw, "rev_per_wk_M": rev / 1e6, "units_per_wk": un, "unit_value": uv}
        if prev is not None:
            dr, du, dv = np.log(rev / prev[0]), np.log(un / prev[1]), np.log(uv / prev[2])
            pq = qs[qs.index(lab) - 1]
            sa, sb = q == pq, sel
            r0, q0, r1, q1 = R[:, sa].sum(1), Q[:, sa].sum(1), R[:, sb].sum(1), Q[:, sb].sum(1)
            ok = (q0 > 0) & (q1 > 0) & (r0 > 0) & (r1 > 0)
            lr = np.log((r1[ok] / q1[ok]) / (r0[ok] / q0[ok]))
            matched = float(np.exp((r0[ok] * lr).sum() / r0[ok].sum()) - 1) if ok.any() else np.nan
            rec.update({"dlog_rev": dr, "dlog_units": du, "dlog_unit_value": dv,
                        "quantity_share": abs(du) / (abs(du) + abs(dv)) if (abs(du) + abs(dv)) > 0 else np.nan,
                        "matched_price_chg": matched})
        rows.append(rec)
        prev = (rev, un, uv)
    df = pd.DataFrame(rows)
    show(df, f"{name}: phân rã thay đổi doanh thu/tuần giữa các quý (quantity_share = |dlog units| / (|dlog units| + |dlog unit value|))", index=False, floatfmt="{:,.3f}")
    qshare = df[df["weeks"] == 13]["quantity_share"].dropna()
    print(f"(chỉ tính quý đủ 13 tuần) Số quý có quantity_share >= 0.8: {(qshare >= 0.8).sum()}/{len(qshare)}; <= 0.2: {(qshare <= 0.2).sum()}/{len(qshare)}")
    wk_r, wk_u = R.sum(0)[1:], Q.sum(0)[1:]
    ok = (wk_r > 0) & (wk_u > 0)
    print(f"Tương quan tuần giữa log số lượng và log doanh thu: {np.corrcoef(np.log(wk_u[ok]), np.log(wk_r[ok]))[0, 1]:.3f}")
    # artifacts
    tot = R.sum()
    sold = Q > 0
    uv_cell = np.where(sold, R / np.where(sold, Q, 1), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(uv_cell, axis=1)
    ratio = uv_cell / med[:, None]
    out = sold & ((ratio > 3) | (ratio < 1 / 3))
    print(f"Ô có bán nhưng không có giá dùng được (doanh thu NaN, đã loại khỏi R và Q): {int((NPU > 0).sum())} ô, {NPU.sum():,.0f} đơn vị")
    print(f"price_was_zero: {int(PZ.sum())} ô, doanh thu {R[PZ].sum() / tot:.2%} tổng. Ô có giá đơn vị > 3x hoặc < 1/3 trung vị chuỗi: {int(out.sum())} ô, doanh thu {R[out].sum() / tot:.2%} tổng")
    print(f"Ô bán có doanh thu = 0 hoặc units = 0 nhưng bên kia > 0: {int(((R > 0) != (Q > 0)).sum())}")


def q4_entry(name, R) -> None:
    sold = R > 0
    first = np.where(sold.any(1), sold.argmax(1), 10 ** 6)
    rows = []
    for o in SELECTION:
        fut = R[:, o:o + H].sum(1)
        tot = fut.sum()
        act_prev = (R[:, o - 13:o] > 0).any(1)
        new = first >= o
        react = (~act_prev) & (first < o)
        long_dormant = react & ~(R[:, o - 26:o] > 0).any(1)
        rows.append({"origin": o, "new_share": fut[new].sum() / tot, "reactivated_share": fut[react].sum() / tot,
                     "of_which_dormant_26wk": fut[long_dormant].sum() / tot, "inactive_total": fut[new | react].sum() / tot,
                     "n_new": int((new & (fut > 0)).sum()), "n_react": int((react & (fut > 0)).sum())})
    df = pd.DataFrame(rows)
    s = pd.DataFrame({"mean_29": df.drop(columns="origin").mean(), "min_29": df.drop(columns="origin").min(),
                      "max_29": df.drop(columns="origin").max(),
                      "mean_oldval4": df[df["origin"].isin(OLD_VAL)].drop(columns="origin").mean()})
    show(s, f"{name}: phần doanh thu 13 tuần tương lai đến từ chuỗi không bán trong 13 tuần trước (sàn MAE cho mô hình chỉ dựa lịch sử)", floatfmt="{:,.4f}")
    return df


REF_NAMES = ["mean13", "median13", "mean4", "last", "mean52", "seasonal52", "sameQ_LY_level", "mean13_xLYratio", "median13_xLYratio", "zero"]


def q5_refs(name, R, FLAT, dates) -> None:
    title(f"Q5. TRẦN DỰ BÁO VỚI THAM CHIẾU ĐƠN GIẢN (chỉ train-era): {name}")
    assert not FLAT.any(), "flat-period cells must not exist in these scopes"
    all_mondays = pd.date_range(dates[0] - pd.Timedelta(weeks=20), dates[-1] + pd.Timedelta(weeks=20), freq="W-MON")
    q_size = pd.Series(all_mondays.to_period("Q").astype(str)).value_counts().to_dict()
    ext = pd.date_range(dates[0], periods=T + H, freq="W-MON")
    res = {r: [] for r in REF_NAMES}
    qres = []
    for o in SELECTION:
        hist = R[:, :o]
        act = R[:, o:o + H]
        ly = R[:, o - 52:o - 52 + H]
        # Exploratory (added after seeing Q1/Q2): scope-level last-year seasonal ratio = LY target window total / LY pre-window total.
        ly_ratio = R[:, o - 52:o - 52 + H].sum() / max(R[:, o - 65:o - 52].sum(), 1e-9)
        preds = {"mean13": np.repeat(hist[:, o - 13:].mean(1)[:, None], H, 1),
                 "median13": np.repeat(np.median(hist[:, o - 13:], axis=1)[:, None], H, 1),
                 "mean4": np.repeat(hist[:, o - 4:].mean(1)[:, None], H, 1),
                 "last": np.repeat(hist[:, o - 1][:, None], H, 1),
                 "mean52": np.repeat(hist[:, o - 52:].mean(1)[:, None], H, 1),
                 "seasonal52": ly, "sameQ_LY_level": np.repeat(ly.mean(1)[:, None], H, 1), "zero": np.zeros_like(act)}
        preds["mean13_xLYratio"] = preds["mean13"] * ly_ratio
        preds["median13_xLYratio"] = preds["median13"] * ly_ratio
        qlab = [str(ext[o + h].to_period("Q")) for h in range(H)]
        for r in REF_NAMES:
            res[r].append(vn1(preds[r], act) + (o,))
            for qq in sorted(set(qlab)):
                hs = [h for h in range(H) if qlab[h] == qq]
                qres.append({"ref": r, "quarter": qq, "origin": o, "partial": len(hs) < q_size.get(qq, 13),
                             "vn1": vn1(preds[r][:, hs], act[:, hs])[0]})
    rows = []
    best_base = min(("mean13", "median13"), key=lambda r: np.mean([x[0] for x in res[r]]))
    bv = np.array([x[0] for x in res[best_base]])
    for r in REF_NAMES:
        v = np.array([x[0] for x in res[r]])
        b = np.array([x[2] for x in res[r]])
        mae = np.array([x[1] for x in res[r]])
        ov = [x[0] for x in res[r] if x[3] in OLD_VAL]
        rows.append({"reference": r, "VN1_mean29": v.mean(), "MAE_mean29": mae.mean(), "bias_mean29": b.mean(),
                     "VN1_median29": np.median(v), "VN1_oldval4": np.mean(ov), "origins_better_than_best_base": int((v < bv).sum()),
                     "gap_vs_best_base": bv.mean() - v.mean()})
    df = pd.DataFrame(rows)
    show(df, f"{name}: VN1 = MAE có trọng số + |bias| (điểm %), tham chiếu tốt nhất trong mean13/median13 là {best_base}", index=False, floatfmt="{:,.2f}")
    inf = df[(df["gap_vs_best_base"] >= 2.0) & (df["origins_better_than_best_base"] >= 18) & ~df["reference"].isin(["mean13", "median13"])]
    print("(mean13_xLYratio và median13_xLYratio là tham chiếu thăm dò thêm sau khi xem Q1/Q2, không thuộc đăng ký ban đầu)")
    print("Tham chiếu 'informative' theo tiêu chí đăng ký:", ", ".join(inf["reference"]) if len(inf) else "không có")
    qd = pd.DataFrame(qres)
    pv = qd.pivot_table(index="quarter", columns="ref", values="vn1", aggfunc="mean", dropna=False)[["mean13", "median13", "mean52", "mean13_xLYratio", "median13_xLYratio", "seasonal52", "last"]]
    cnt = qd[qd["ref"] == "mean13"].groupby("quarter").agg(origins=("origin", "nunique"), partial_origins=("partial", "sum"))
    out = pv.join(cnt)
    out["note"] = np.where(out["origins"] < 3, "fewer than 3 origins", np.where(out["partial_origins"] > 0, "includes partial horizons", ""))
    show(out, f"{name}: VN1 theo quý mục tiêu (trung bình qua các mốc; partial = horizon vắt qua ranh giới quý)", floatfmt="{:,.2f}")


def q6_cross(R, Q, client) -> None:
    title("Q6. SO SÁNH CHÉO CÁC CLIENT: chế độ thay đổi và tín hiệu dẫn dắt (chỉ tuần <= 130)")
    tot_all = R.sum()
    recs = []
    for c in np.unique(client):
        m = client == c
        if R[m].sum() <= 0:
            continue
        bt = block_table(R[m], Q[m])
        bt["client"] = c
        bt["share_train_rev"] = R[m].sum() / tot_all
        recs.append(bt)
    allb = pd.concat(recs, ignore_index=True)
    # Materiality filter (added after seeing that tiny ramping clients dominate the unfiltered flag list):
    # clients with at least 1% of train-era revenue. The unfiltered statistics are printed as well.
    mat = allb[allb["share_train_rev"] >= 0.01]
    print(f"Số client: {allb['client'].nunique()}; client đủ lớn (>= 1% doanh thu train-era): {mat['client'].nunique()} -> {sorted(mat['client'].unique().tolist())}")
    ev = mat[mat["flag"] != ""]
    show(ev[ev["block"] >= 2][["client", "block", "weeks", "start", "revenue_M", "ratio_vs_ref", "next_vs_ref", "flag", "L1_active", "L2_mom", "L3_price", "share_train_rev"]],
         "Client đủ lớn: mọi khối 13 tuần bị gắn cờ chế độ (flag có dấu ? = khối cuối, chưa xác nhận)", index=False, floatfmt="{:,.3f}")

    def dirn(f):
        return 1 if f == "up" else (-1 if f == "down" else 0)

    def usefulness(frame, label):
        pool = frame[(frame["block"] >= 2) & (frame["block"] <= 8)].copy()
        pool["dir"] = pool["flag"].map(dirn)
        rows = []
        for nm, thr in (("L1_active", L1_THR), ("L2_mom", L2_THR), ("L3_price", L3_THR)):
            both = fired = events = pairs = 0
            for d in (1, -1):
                e = pool["dir"] == d
                f = (pool[nm] * d) >= thr
                events += int(e.sum())
                fired += int(f.sum())
                both += int((e & f).sum())
                pairs += len(pool)
            base = events / pairs
            hit_rate = both / events if events else np.nan
            prec = both / fired if fired else np.nan
            rows.append({"signal": nm, "events": events, "fired": fired, "fired_and_event": both, "hit_rate": hit_rate,
                         "precision": prec, "base_rate": base, "lift": prec / base if base and np.isfinite(prec) else np.nan,
                         "useful": bool(np.isfinite(hit_rate) and hit_rate >= 0.6 and np.isfinite(prec) and prec >= 2 * base)})
        show(pd.DataFrame(rows), f"Tín hiệu dẫn dắt, {label} (khối 2 đến 8, sự kiện đã xác nhận, cả hai chiều; useful = hit >= 0.6 và precision >= 2x base)", index=False, floatfmt="{:,.3f}")

    usefulness(allb, "mọi client")
    usefulness(mat, "client đủ lớn")
    cand = ev[ev["block"] >= 2].copy()
    cand["dir"] = cand["flag"].str.replace("?", "", regex=False).map({"up": 1, "down": -1})
    for nm, thr in (("L1_active", L1_THR), ("L2_mom", L2_THR), ("L3_price", L3_THR)):
        cand[nm + "_existed"] = (cand[nm] * cand["dir"]) >= thr
    show(cand[["client", "block", "start", "flag", "ratio_vs_ref", "L1_active_existed", "L2_mom_existed", "L3_price_existed"]],
         "Client đủ lớn: tín hiệu có tồn tại trước khối bị gắn cờ theo đúng chiều không", index=False, floatfmt="{:,.3f}")

    # Q4 seasonal uplift per client: is last year's Q4 uplift a leading signal for this year's?
    rows = []
    for c in sorted(mat["client"].unique()):
        m = client == c
        tot = np.array([R[m][:, s:s + 13].sum() for s in BLOCK_STARTS])
        u20 = tot[1] / tot[0] if tot[0] > 0 else np.nan
        u21 = tot[5] / tot[2:5].mean() if tot[2:5].mean() > 0 else np.nan
        u22 = tot[9] / tot[6:9].mean() if tot[6:9].mean() > 0 else np.nan
        rows.append({"client": c, "share_train_rev": R[m].sum() / tot_all, "Q4_2020_vs_prev_block": u20,
                     "Q4_2021_vs_3prev": u21, "Q4_2022_vs_3prev": u22})
    q4 = pd.DataFrame(rows)
    show(q4, "Client đủ lớn: độ tăng của khối quý 4 (khối 13 tuần bắt đầu giữa tháng 10) so với các khối trước đó", index=False, floatfmt="{:,.3f}")
    # Exploratory (added after seeing Q1): does active-series growth outpacing revenue growth (x) precede a fall in YoY revenue growth (y)?
    dq = pd.date_range(START, periods=T, freq="W-MON").to_period("Q").astype(str).to_numpy()
    prow = []
    for c in sorted(mat["client"].unique()):
        m = client == c
        yoy_rev, yoy_act = {}, {}
        for lab in pd.unique(dq):
            sel, sel0 = dq == lab, dq == str(pd.Period(lab, "Q") - 4)
            if sel.sum() == 13 and sel0.sum() == 13 and R[m][:, sel0].sum() > 0:
                yoy_rev[lab] = R[m][:, sel].sum() / R[m][:, sel0].sum() - 1
                yoy_act[lab] = (R[m][:, sel] > 0).sum(0).mean() / max((R[m][:, sel0] > 0).sum(0).mean(), 1e-9) - 1
        labs = sorted(yoy_rev)
        for l0, l1 in zip(labs[:-1], labs[1:]):
            if str(pd.Period(l1, "Q") - 1) == l0:
                prow.append({"client": c, "quarter": l0, "x_active_minus_rev_yoy": yoy_act[l0] - yoy_rev[l0], "y_next_change_rev_yoy": yoy_rev[l1] - yoy_rev[l0]})
    pdf = pd.DataFrame(prow)
    from scipy.stats import spearmanr as _sp
    r2 = _sp(pdf["x_active_minus_rev_yoy"], pdf["y_next_change_rev_yoy"])
    print()
    print(f"Thăm dò: {len(pdf)} cặp (client đủ lớn, quý); Spearman(x = tăng trưởng số chuỗi active trừ tăng trưởng doanh thu, YoY; y = thay đổi YoY doanh thu quý kế) = {r2.statistic:.2f} (p = {r2.pvalue:.3f}); cùng dấu: {float((np.sign(pdf['x_active_minus_rev_yoy']) == np.sign(pdf['y_next_change_rev_yoy'])).mean()):.0%}")
    show(pdf[pdf["client"].isin([14, 18])], "Các cặp của Client 14 và Client 18", index=False, floatfmt="{:,.3f}")
    ok = q4[["Q4_2021_vs_3prev", "Q4_2022_vs_3prev"]].dropna()
    from scipy.stats import spearmanr
    rho = spearmanr(ok["Q4_2021_vs_3prev"], ok["Q4_2022_vs_3prev"])
    up21, up22 = ok["Q4_2021_vs_3prev"] >= 1.2, ok["Q4_2022_vs_3prev"] >= 1.2
    print(f"\nSpearman giữa độ tăng Q4 2021 và Q4 2022 qua {len(ok)} client đủ lớn: rho = {rho.statistic:.2f} (p = {rho.pvalue:.3f})")
    print(f"Client có tăng Q4 >= 1.2x năm 2021: {int(up21.sum())}; trong đó cũng tăng >= 1.2x năm 2022: {int((up21 & up22).sum())}; "
          f"không tăng 2021 nhưng tăng 2022: {int((~up21 & up22).sum())}")


def main() -> None:
    long, uids, R, Q, PZ, FL, NPU, client, wh, prod = load()
    dates = pd.DatetimeIndex([START + pd.Timedelta(weeks=int(t)) for t in range(T)])
    assert R.shape[1] == 131 and dates[-1] == pd.Timestamp("2023-01-02")
    describe_units(long, uids, R, Q, client, wh, prod)
    scopes = {"WH177": (client == 18) & (wh == 177), "C18_exWH177": (client == 18) & (wh != 177), "C14": client == 14}
    for name, m in scopes.items():
        q1_level(name, R[m], Q[m], uids[m], wh[m], prod[m], dates)
    title("Q1 (bổ sung). Client 18 theo kho: doanh thu theo năm")
    c18 = client == 18
    y = np.array([d.year for d in dates])
    show(pd.DataFrame({yy: pd.Series(R[c18][:, y == yy].sum(1)).groupby(wh[c18]).sum() / 1e6 for yy in (2020, 2021, 2022)}), "Doanh thu (triệu) của Client 18 theo kho và năm (2020 chỉ nửa năm sau)", floatfmt="{:,.3f}")
    for name, m in scopes.items():
        q2_lumps(name, R[m], Q[m], uids[m], dates)
    for name, m in scopes.items():
        q3_price(name, R[m], Q[m], PZ[m], NPU[m], dates)
    title("Q4. BIÊN CHỖ CHO CHUỖI MỚI VÀ KÍCH HOẠT LẠI (29 mốc selection)")
    for name, m in scopes.items():
        q4_entry(name, R[m])
    for name, m in scopes.items():
        q5_refs(name, R[m], FL[m], dates)
    q6_cross(R, Q, client)
    print("\nHoàn tất: không có mô hình nào được huấn luyện; chỉ dùng tuần <= 130.")


if __name__ == "__main__":
    main()
