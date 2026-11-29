"""Train-side error analysis of the final group blend and of the plain global GBM (selection origins only).

Read-only. Inputs:
  - kaggle_final_baseline/pulled/baseline_tron_nhom/du_bao/o<origin>.npz for the 29 selection origins only
    (the 57-origin folder also holds confirmation and old-test files; those names are never built or opened);
  - clean/vn1_long.parquet, read with a week filter (week <= 2023-01-02, index 130) plus identifier columns only;
  - the published blend weights inside results/goi_demo_VN1.zip.
Confirmation (22 origins) and old-test (2023) labels are never loaded, scored or printed.
Pre-registration: reports/2026-11-29_train_error_analysis.md.

Run from the project root with Git Bash:
    .venv/Scripts/python.exe -I scripts/eda_train_error_analysis.py [--tables-out reports/<file>.md]
Terminal text is Vietnamese; the optional markdown tables are English.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
LONG = ROOT / "clean" / "vn1_long.parquet"
DU_BAO = ROOT / "kaggle_final_baseline" / "pulled" / "baseline_tron_nhom" / "du_bao"
DEMO_ZIP = ROOT / "results" / "goi_demo_VN1.zip"
START = pd.Timestamp("2020-07-06")
CUTOFF = pd.Timestamp("2023-01-02")
T = 131
H = 13
SELECTION = (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107,
             109, 111, 113, 115, 117, 118)
OLD_VAL = (79, 92, 105, 118)
assert len(SELECTION) == 29 and max(SELECTION) + H - 1 == T - 1
PUBLISHED = {"old_val": 58.12, "selection": 64.05}
GROUP_NAMES = ("smooth", "erratic", "intermittent", "lumpy", "new", "dormant", "no_price", "not_launched")
BLEND_GROUPS = ("smooth", "erratic", "intermittent", "lumpy", "new")
LUMP_X, EVENT_SHARE, EVENT_MIN_ACTIVE, TOP_CELLS = 2.0, 0.40, 10, 100
WH177_EVENTS_EDA = ["2020-10-12", "2020-11-16", "2020-11-23", "2020-11-30", "2020-12-07", "2020-12-14", "2021-06-21",
                    "2021-11-22", "2021-11-29", "2021-12-06", "2021-12-13", "2022-07-11", "2022-11-21", "2022-11-28",
                    "2022-12-05", "2022-12-12"]


# ------------------------------------------------------------------ loading (bounded)
def load_panel():
    ids_all = np.sort(pq.read_table(LONG, columns=["unique_id"]).column("unique_id").unique().to_numpy(zero_copy_only=False))
    long = pq.read_table(LONG, columns=["unique_id", "client", "warehouse", "product", "week", "sales", "revenue"],
                         filters=[("week", "<=", CUTOFF)]).to_pandas()
    assert long["week"].max() == CUTOFF
    wi = ((long["week"] - START).dt.days // 7).to_numpy()
    row = np.searchsorted(ids_all, long["unique_id"].to_numpy())
    N = len(ids_all)
    R, Q = np.zeros((N, T)), np.zeros((N, T))
    rev = long["revenue"].to_numpy()
    R[row, wi] = np.nan_to_num(rev)
    Q[row, wi] = long["sales"].to_numpy().astype(float)
    meta = long.drop_duplicates("unique_id")
    idx = np.searchsorted(ids_all, meta["unique_id"].to_numpy())
    client = np.full(N, -1)
    wh = np.full(N, -1)
    client[idx], wh[idx] = meta["client"].to_numpy(), meta["warehouse"].to_numpy()
    # Series that first sell after week 130 have no bounded rows; identifiers come from the identifier columns only.
    missing = np.flatnonzero(client < 0)
    if len(missing):
        ident = pq.read_table(LONG, columns=["unique_id", "client", "warehouse"]).to_pandas().drop_duplicates("unique_id")
        pos = np.searchsorted(ids_all, ident["unique_id"].to_numpy())
        client[pos], wh[pos] = ident["client"].to_numpy(), ident["warehouse"].to_numpy()
    assert (client >= 0).all()
    return ids_all, R, Q, client, wh


def blend_weights():
    with zipfile.ZipFile(DEMO_ZIP) as z:
        return json.loads(z.read("VN1/mo_hinh/trong_so_tron.json").decode("utf-8"))


def blend(group, gbm, c2, naive, tsb, weights):
    parts = {"gbm": gbm, "C2": c2, "naive": naive, "tsb_a0.2": tsb}
    out = sum(w * parts[k] for k, w in weights["chung"].items())
    for code, name in enumerate(BLEND_GROUPS):
        take = group == code
        out[take] = sum(w * parts[k][take] for k, w in weights["theo_nhom"][name].items())
    return out


def compute_events(R, wh):
    """Warehouse event weeks: at least 40 percent of >= 10 active series lump (pre-registered E7.1 rule)."""
    n = R.shape[0]
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(R, axis=1)], axis=1)
    m13 = np.full(R.shape, np.nan)
    m13[:, 13:] = (cs[:, 13:T] - cs[:, :T - 13]) / 13.0
    with np.errstate(invalid="ignore"):
        lump = (R > 0) & (R >= LUMP_X * m13)
    whs = np.unique(wh)
    code = np.searchsorted(whs, wh)
    act = np.stack([np.bincount(code, weights=(R[:, s] > 0).astype(float), minlength=len(whs)) for s in range(T)], axis=1)
    nl = np.stack([np.bincount(code, weights=lump[:, s].astype(float), minlength=len(whs)) for s in range(T)], axis=1)
    ev = (act >= EVENT_MIN_ACTIVE) & (nl >= EVENT_SHARE * np.maximum(act, 1)) & (np.arange(T)[None, :] >= 13)
    return ev, code, lump


class Panel:
    def __init__(self):
        self.ids, self.R, self.Q, self.client, self.wh = load_panel()
        self.weights = blend_weights()
        self.dates = pd.DatetimeIndex([START + pd.Timedelta(weeks=s) for s in range(T)])
        self.ev, self.wcode, self.lump = compute_events(self.R, self.wh)
        got = [str(self.dates[s].date()) for s in np.flatnonzero(self.ev[np.searchsorted(np.unique(self.wh), 177)])]
        assert got == WH177_EVENTS_EDA, got
        self.A, self.V, self.Fb, self.Fg, self.G = {}, {}, {}, {}, {}
        self.newmask, self.reactmask, self.topmask = {}, {}, {}
        for o in SELECTION:
            with np.load(DU_BAO / f"o{o}.npz") as z:
                actual, valid = z["actual"].astype(np.float64), z["valid"]
                gbm, c2 = z["gbm"].astype(np.float64), z["chronos2"].astype(np.float64)
                naive, tsb, grp = z["naive"].astype(np.float64), z["tsb"].astype(np.float64), z["group"]
            # alignment check against the bounded long table (target weeks <= 130 only)
            assert np.allclose(actual, self.R[:, o:o + H], atol=1.0), f"origin {o}: saved actuals differ from the long table"
            self.A[o], self.V[o], self.G[o], self.Fg[o] = actual, valid, grp, gbm
            self.Fb[o] = blend(grp, gbm, c2, naive, tsb, self.weights)
            sold13 = self.Q[:, o - 13:o].sum(axis=1) > 0
            sold_before = self.Q[:, :o - 13].sum(axis=1) > 0
            self.newmask[o] = (~sold13 & ~sold_before)[:, None] & np.ones((1, H), bool)
            self.reactmask[o] = (~sold13 & sold_before)[:, None] & np.ones((1, H), bool)

    def week_dates(self, o):
        return self.dates[o:o + H]

    def stat(self, F, o, mask):
        m = self.V[o] & mask
        a = self.A[o][m].sum()
        if a <= 0:
            return None
        err = (F[o] - self.A[o])[m]
        return float(np.abs(err).sum() / a * 100), float(err.sum() / a * 100)

    def agg(self, F, origins, scope, week_fn=None, cell_fn=None):
        rows = []
        for o in origins:
            m = np.broadcast_to(scope[:, None], (len(scope), H)).copy()
            if week_fn is not None:
                m &= week_fn(o)[None, :]
            if cell_fn is not None:
                m &= cell_fn(o)
            r = self.stat(F, o, m)
            if r is not None:
                rows.append(r)
        if not rows:
            return None
        return {"mae": float(np.mean([r[0] for r in rows])), "bias": float(np.mean([r[1] for r in rows])),
                "vn1": float(np.mean([r[0] + abs(r[1]) for r in rows])), "n": len(rows)}


# ------------------------------------------------------------------ output helpers
class Out:
    def __init__(self):
        self.md = []

    def table(self, vi_title, en_title, header, rows, note=""):
        print(f"\n--- {vi_title}")
        df = pd.DataFrame(rows, columns=header)
        print(df.to_string(index=False))
        self.md.append(f"\n### {en_title}\n" + (f"\n{note}\n" if note else "") + "\n" + md_table(header, rows))


def md_table(header, rows):
    right = ["---:" if rows and str(rows[0][j])[:1] in "0123456789-+n" else "---" for j in range(len(header))]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(right) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def f(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables-out", type=Path, default=None)
    args = ap.parse_args()
    P = Panel()
    out = Out()
    client, wh = P.client, P.wh
    rev_client = np.bincount(client, weights=P.R.sum(axis=1), minlength=client.max() + 1)
    share = rev_client / rev_client.sum()
    top = [int(c) for c in np.argsort(-rev_client)[:10]]
    full = np.ones(len(client), bool)
    scopes = {"Full": full}
    for c in top:
        scopes[f"Client {c}" + ("*" if c == 0 else "")] = client == c
    scopes["Rest (non-top-10 clients)"] = ~np.isin(client, top)
    focus = {"WH177": (client == 18) & (wh == 177), "Client 18 excl. WH177": (client == 18) & (wh != 177)}
    allsc = {**scopes, **focus}
    small = {k: allsc[k] for k in ("Full", "Rest (non-top-10 clients)", "Client 18", "WH177", "Client 18 excl. WH177", "Client 14") if k in allsc}
    splits = {"old validation (4 origins)": OLD_VAL, "selection (29 origins)": SELECTION}

    print("=" * 100 + "\nPHÂN TÍCH SAI SỐ TRÊN TẬP HUẤN LUYỆN (chỉ 29 mốc selection, tuần đích <= 130)\n" + "=" * 100)
    print("Đơn vị một dòng của dữ liệu gốc: một chuỗi (Client, Warehouse, Product) với doanh thu theo tuần.")
    print("Đơn vị một dòng của bảng dài: một chuỗi trong một tuần; cột client, warehouse, product (int64), week (Monday), sales (int64, đơn vị), price (float64), revenue (float64 = sales x price, mục tiêu dự báo).")
    print("Đơn vị một ô phân tích: (chuỗi, tuần đích) của một mốc; mỗi mốc có 13 tuần đích. Bản ghi thật: 18_177_10125, tuần 2021-08-30, sales 52, price 135.18, revenue 7029.48.")
    print("Client 0* có nhãn chưa đáng tin ở các mốc này (E4.0), chỉ hiển thị để tham khảo.")
    out.md.append("Client 0 is marked with * because its labels are not trusted at these origins (E4.0); it is shown for information only.")

    # ---------------------------------------------------------------- reproduction
    rep = {k: P.agg(P.Fb, o_, full)["vn1"] for k, o_ in (("old_val", OLD_VAL), ("selection", SELECTION))}
    repg = {k: P.agg(P.Fg, o_, full)["vn1"] for k, o_ in (("old_val", OLD_VAL), ("selection", SELECTION))}
    out.table("Kiểm tra tái lập", "Reproduction check", ["Split", "Published full VN1", "Blend recomputed", "Plain GBM recomputed"],
              [["Old validation", "58.12", f(rep["old_val"], 4), f(repg["old_val"], 4)],
               ["Selection", "64.05", f(rep["selection"], 4), f(repg["selection"], 4)]],
              "The blend is rebuilt from the saved GBM, Chronos-2, naive and TSB arrays with the published group weights and scored with the repo definition.")
    assert abs(rep["old_val"] - 58.12) < 0.006 and abs(rep["selection"] - 64.05) < 0.006, "reproduction failed"

    # ---------------------------------------------------------------- headline
    rows = []
    err_share = {}
    for sname, origins in splits.items():
        tot = {o: np.abs(P.Fb[o] - P.A[o])[P.V[o]].sum() for o in origins}
        for name, sc in allsc.items():
            b, g = P.agg(P.Fb, origins, sc), P.agg(P.Fg, origins, sc)
            a_share = float(np.mean([np.abs(P.Fb[o] - P.A[o])[P.V[o] & sc[:, None]].sum() / tot[o] for o in origins]))
            r_share = float(np.mean([P.A[o][P.V[o] & sc[:, None]].sum() / P.A[o][P.V[o]].sum() for o in origins]))
            err_share[(sname, name)] = (r_share, a_share)
            rows.append([sname.split(" (")[0], name, f"{100 * r_share:.1f}%", f"{100 * a_share:.1f}%", f(b["mae"]), f(b["bias"]), f(b["vn1"]),
                         f(g["mae"]), f(g["bias"]), f(g["vn1"])])
    out.table("Bảng chính: top 10 client và phần còn lại", "Headline: top 10 revenue contributors and the rest",
              ["Split", "Scope", "Target revenue share", "Share of abs error (blend)", "Blend MAE", "Blend bias", "Blend VN1", "GBM MAE", "GBM bias", "GBM VN1"], rows,
              "Top 10 clients are ranked by revenue share on weeks up to 130 (share column in the next table). Blend is the final group blend, GBM is the plain global GBM used inside it. Values are percent, means over origins (VN1 = MAE + absolute bias per origin).")
    out.table("Tỷ trọng doanh thu của top 10 (tuần <= 130)", "Revenue share of the top 10 clients (weeks up to 130)",
              ["Client", "Revenue share"], [[f"Client {c}" + ("*" if c == 0 else ""), f"{100 * share[c]:.1f}%"] for c in top] + [["Rest", f"{100 * (1 - share[top].sum()):.1f}%"]])

    # ---------------------------------------------------------------- quarter and year
    def period_table(kind):
        rows = []
        for sname, origins in splits.items():
            keyfn = (lambda d: f"{d.year}Q{d.quarter}") if kind == "quarter" else (lambda d: str(d.year))
            keys = sorted({keyfn(d) for o in origins for d in P.week_dates(o)})
            nums = {}
            for k in keys:
                os_ = [o for o in origins if any(keyfn(d) == k for d in P.week_dates(o))]
                partial = sum(1 for o in os_ if sum(keyfn(d) == k for d in P.week_dates(o)) < H)
                nums[k] = (os_, partial)
            for name, sc in allsc.items():
                row = [sname.split(" (")[0], name]
                for k in keys:
                    os_, partial = nums[k]
                    r = P.agg(P.Fb, os_, sc, lambda o, k=k: np.array([keyfn(d) == k for d in P.week_dates(o)]))
                    row.append("n/a" if r is None else f"{r['vn1']:.1f}" + ("*" if len(os_) < 3 else ""))
                rows.append(row)
            rows.append([sname.split(" (")[0], "Origins (partial horizon)"] + [f"{len(nums[k][0])} ({nums[k][1]})" for k in keys])
        return keys, rows
    for kind, vi in (("quarter", "theo quý đích"), ("year", "theo năm đích")):
        keys_all = sorted({(f"{d.year}Q{d.quarter}" if kind == "quarter" else str(d.year)) for o in SELECTION for d in P.week_dates(o)})
        header = ["Split", "Scope"] + keys_all
        _, rows = period_table(kind)
        # old validation has fewer keys; pad rows to the selection key list
        fixed = []
        for r in rows:
            sp = r[0]
            keys_sp = sorted({(f"{d.year}Q{d.quarter}" if kind == "quarter" else str(d.year)) for o in splits["old validation (4 origins)" if sp == "old validation" else "selection (29 origins)"] for d in P.week_dates(o)})
            cells = dict(zip(keys_sp, r[2:]))
            fixed.append(r[:2] + [cells.get(k, "-") for k in keys_all])
        out.table(f"VN1 của bản trộn {vi}", f"Blend VN1 by target calendar {kind}", header, fixed,
                  "Weekly errors are aggregated within origin and period with actual-revenue weights, VN1 = period MAE plus absolute period bias, averaged over origins. A star marks fewer than 3 contributing origins. The last row gives origin counts, with partial-horizon origins (the 13-week horizon crosses the period boundary) in brackets. 2023 holds the single week 2023-01-02.")
    # MAE and bias by quarter for the full scope
    for kind in ("quarter",):
        for sname, origins in splits.items():
            keys = sorted({f"{d.year}Q{d.quarter}" for o in origins for d in P.week_dates(o)})
            rows = []
            for k in keys:
                os_ = [o for o in origins if any(f"{d.year}Q{d.quarter}" == k for d in P.week_dates(o))]
                row = [k, len(os_)]
                for name in ("Full", "Client 18", "Client 14"):
                    r = P.agg(P.Fb, os_, allsc[name], lambda o, k=k: np.array([f"{d.year}Q{d.quarter}" == k for d in P.week_dates(o)]))
                    row += [f(r["mae"], 1), f(r["bias"], 1)] if r else ["n/a", "n/a"]
                rows.append(row)
            out.table(f"MAE và bias theo quý, {sname}", f"Blend MAE and bias by target quarter, {sname}",
                      ["Quarter", "Origins", "Full MAE", "Full bias", "Client 18 MAE", "Client 18 bias", "Client 14 MAE", "Client 14 bias"], rows)

    # ---------------------------------------------------------------- season: event, Q4, month
    def evcells(o):
        return P.ev[P.wcode][:, o:o + H]

    def q4cols(o):
        return np.array([d.month >= 10 for d in P.week_dates(o)])
    strata = {"event weeks": lambda o: evcells(o),
              "non-event Q4 weeks": lambda o: ~evcells(o) & q4cols(o)[None, :],
              "non-event non-Q4 weeks": lambda o: ~evcells(o) & ~q4cols(o)[None, :]}
    rows = []
    for sname, origins in splits.items():
        for name, sc in allsc.items():
            row = [sname.split(" (")[0], name]
            for lab, fn in strata.items():
                r = P.agg(P.Fb, origins, sc, None, fn)
                rs = float(np.mean([P.A[o][P.V[o] & sc[:, None] & fn(o)].sum() / max(P.A[o][P.V[o] & sc[:, None]].sum(), 1e-9) for o in origins]))
                es = float(np.mean([np.abs(P.Fb[o] - P.A[o])[P.V[o] & sc[:, None] & fn(o)].sum() / max(np.abs(P.Fb[o] - P.A[o])[P.V[o] & sc[:, None]].sum(), 1e-9) for o in origins]))
                row += [f"{f(r['vn1'], 1)} / {f(r['bias'], 1)} ({100 * rs:.0f}%; {100 * es:.0f}%)" if r else "n/a"]
            rows.append(row)
    out.table("Mùa vụ: tuần sự kiện, quý 4 không sự kiện, còn lại", "Season strata: event weeks, non-event Q4 weeks, other weeks",
              ["Split", "Scope"] + [f"{k}: VN1 / bias (revenue share; abs error share)" for k in strata], rows,
              "Event weeks follow the E7.1 pre-registered rule (at least 40 percent of at least 10 active series of the warehouse lump together, lump = revenue at least 2 times the previous 13-week mean), applied here as retrospective labels of the target week. Each stratum is aggregated within origin, then averaged over origins containing it.")
    for sname, origins in splits.items():
        rows = []
        for m in range(1, 13):
            os_ = [o for o in origins if any(d.month == m for d in P.week_dates(o))]
            if not os_:
                continue
            row = [m, len(os_)]
            for name in small:
                r = P.agg(P.Fb, os_, small[name], lambda o, m=m: np.array([d.month == m for d in P.week_dates(o)]))
                row.append("n/a" if r is None else f"{r['vn1']:.1f}" + ("*" if len(os_) < 3 else ""))
            rows.append(row)
        out.table(f"VN1 theo tháng trong năm, {sname}", f"Blend VN1 by month of year of the target week, {sname}",
                  ["Month", "Origins"] + list(small), rows, "A star marks fewer than 3 contributing origins. Months combine the same month of different years within the split.")

    # ---------------------------------------------------------------- per origin
    rows = []
    for o in SELECTION:
        d = P.week_dates(o)
        row = [o, f"{d[0].date()} to {d[-1].date()}", "yes" if o in OLD_VAL else ""]
        for name in ("Full", "Client 18", "Client 14"):
            r = P.agg(P.Fb, [o], allsc[name])
            row += [f(r["vn1"], 1), f(r["bias"], 1)]
        rows.append(row)
    out.table("VN1 theo từng mốc", "Blend VN1 and bias by selection origin",
              ["Origin", "Target weeks", "Old validation", "Full VN1", "Full bias", "Client 18 VN1", "Client 18 bias", "Client 14 VN1", "Client 14 bias"], rows)

    # ---------------------------------------------------------------- horizon
    for sname, origins in splits.items():
        rows = []
        for name in small:
            row = [name]
            for h in range(H):
                r = P.agg(P.Fb, origins, small[name], lambda o, h=h: np.arange(H) == h)
                row.append(f(r["vn1"], 1) if r else "n/a")
            rows.append(row)
        out.table(f"VN1 theo tầm dự báo, {sname}", f"Blend VN1 by horizon (weeks ahead), {sname}", ["Scope"] + [f"h{h}" for h in range(1, H + 1)], rows)
        rows = []
        for name in small:
            row = [name]
            for h in range(H):
                r = P.agg(P.Fb, origins, small[name], lambda o, h=h: np.arange(H) == h)
                row.append(f(r["bias"], 1) if r else "n/a")
            rows.append(row)
        out.table(f"Bias theo tầm dự báo, {sname}", f"Blend bias by horizon, {sname}", ["Scope"] + [f"h{h}" for h in range(1, H + 1)], rows)

    # ---------------------------------------------------------------- demand class
    for sname, origins in splits.items():
        rows = []
        for code, gname in enumerate(GROUP_NAMES):
            fn = lambda o, code=code: np.broadcast_to((P.G[o] == code)[:, None], (len(client), H))
            rsh = float(np.mean([P.A[o][P.V[o] & fn(o)].sum() / P.A[o][P.V[o]].sum() for o in origins]))
            if rsh == 0:
                continue
            ash = float(np.mean([np.abs(P.Fb[o] - P.A[o])[P.V[o] & fn(o)].sum() / np.abs(P.Fb[o] - P.A[o])[P.V[o]].sum() for o in origins]))
            b, g = P.agg(P.Fb, origins, full, None, fn), P.agg(P.Fg, origins, full, None, fn)
            c18 = P.agg(P.Fb, origins, allsc["Client 18"], None, fn)
            contrib = float(np.mean([(P.Fb[o] - P.A[o])[P.V[o] & fn(o)].sum() / P.A[o][P.V[o]].sum() * 100 for o in origins]))
            c0s = float(np.mean([P.A[o][P.V[o] & fn(o) & (client == 0)[:, None]].sum() / max(P.A[o][P.V[o] & fn(o)].sum(), 1e-9) for o in origins]))
            rows.append([gname, f"{100 * rsh:.1f}%", f"{100 * ash:.1f}%", f(b["mae"]), f(b["bias"]), f(b["vn1"]), f(g["vn1"]), f(c18["vn1"]) if c18 else "n/a", f"{100 * c0s:.0f}%", f(contrib)])
        out.table(f"Theo nhóm nhu cầu, {sname}", f"By demand class (Syntetos-Boylan class at the origin), {sname}",
                  ["Class", "Target revenue share", "Share of abs error", "Blend MAE", "Blend bias", "Blend VN1", "GBM VN1", "Client 18 blend VN1", "Client 0 share of class revenue", "Contribution to full bias (pp)"], rows,
                  "The class is the one the repo assigns at each origin (smooth, erratic, intermittent, lumpy; new = age below 26 weeks; dormant = no sale for 26 weeks; no_price; not_launched). The GBM does not forecast the dormant class.")

    # ---------------------------------------------------------------- decomposition
    def zero_cells(o):
        return P.A[o] == 0

    def lump_cells(o):
        return P.lump[:, o:o + H]

    rows = []
    comp_rows = []
    for sname, origins in splits.items():
        for name, sc in allsc.items():
            vals = {k: [] for k in ("zero_e", "zero_over", "lump_e", "toplump_e", "new_e", "react_e", "new_rev", "react_rev", "toplump_rev")}
            comp = {k: [] for k in ("vn1", "level", "weekly", "series", "scaled", "mae", "wk_mae")}
            for o in origins:
                m = P.V[o] & sc[:, None]
                a = P.A[o][m].sum()
                if a <= 0:
                    continue
                err = P.Fb[o] - P.A[o]
                ae = np.abs(err)
                tot = ae[m].sum()
                pos = np.clip(err, 0, None)[m].sum()
                vals["zero_e"].append(ae[m & zero_cells(o)].sum() / tot)
                vals["zero_over"].append(pos and (err[m & zero_cells(o)].sum() / pos))
                lc = m & lump_cells(o)
                vals["lump_e"].append(ae[lc].sum() / tot)
                if lc.any():
                    flat = np.flatnonzero(lc.ravel())
                    sel = flat[np.argsort(-P.A[o].ravel()[flat])[:TOP_CELLS]]
                    topm = np.zeros(lc.size, bool)
                    topm[sel] = True
                    topm = topm.reshape(lc.shape)
                else:
                    topm = np.zeros(lc.shape, bool)
                vals["toplump_e"].append(ae[topm].sum() / tot)
                vals["toplump_rev"].append(P.A[o][topm].sum() / a)
                vals["new_e"].append(ae[m & P.newmask[o]].sum() / tot)
                vals["react_e"].append(ae[m & P.reactmask[o]].sum() / tot)
                vals["new_rev"].append(P.A[o][m & P.newmask[o]].sum() / a)
                vals["react_rev"].append(P.A[o][m & P.reactmask[o]].sum() / a)
                mae, bias = ae[m].sum() / a * 100, err[m].sum() / a * 100
                wk = np.abs(np.where(m, err, 0.0).sum(axis=0)).sum() / a * 100
                fsum = P.Fb[o][m].sum()
                scaled = np.abs(P.Fb[o][m] * (a / fsum) - P.A[o][m]).sum() / a * 100 if fsum > 0 else np.nan
                comp["vn1"].append(mae + abs(bias))
                comp["level"].append(2 * abs(bias))
                comp["weekly"].append(wk - abs(bias))
                comp["series"].append(mae - wk)
                comp["scaled"].append(scaled)
                comp["mae"].append(mae)
                comp["wk_mae"].append(wk)
            mean = lambda k: float(np.nanmean(vals[k])) if vals[k] else None
            pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"
            rows.append([sname.split(" (")[0], name, pct(mean("zero_e")), pct(mean("lump_e")), f"{pct(mean('toplump_e'))} ({pct(mean('toplump_rev'))})",
                         f"{pct(mean('new_e'))} ({pct(mean('new_rev'))})", f"{pct(mean('react_e'))} ({pct(mean('react_rev'))})"])
            c = {k: float(np.nanmean(v)) for k, v in comp.items()}
            comp_rows.append([sname.split(" (")[0], name, f(c["vn1"], 1), f(c["level"], 1), f(c["weekly"], 1), f(c["series"], 1), f(c["scaled"], 1), f(c["vn1"] - c["scaled"], 1)])
    out.table("Phân rã sai số: ô bằng 0, ô lump, ô lump lớn nhất, chuỗi mới, chuỗi kích hoạt lại",
              "Error decomposition by cell type (share of absolute error; share of actual revenue in brackets where relevant)",
              ["Split", "Scope", "Zero-actual cells", "Lump cells (at least 2x trailing 13-week mean)", "Top-100 lump cells per origin (revenue share)",
               "New series (revenue share)", "Reactivated series (revenue share)"], rows,
              "Zero-actual cells are valid cells with no sales (all their error is over-forecast). New = no sale ever before the origin; reactivated = sold before but not in the 13 weeks before the origin. Shares are means over origins of the cell-set absolute error over the scope absolute error. Cell sets overlap (a new series can also lump), so shares do not add to 100 percent.")
    out.table("Phân rã VN1: mức, hình dạng theo tuần, lẫn giữa các chuỗi", "VN1 decomposition into level, weekly profile and series mix",
              ["Split", "Scope", "VN1", "Level (2 x abs bias)", "Weekly profile (week-aggregate MAE minus abs bias)", "Series mix (MAE minus week-aggregate MAE)", "VN1 if level were exact", "Ceiling gain from an exact level"], comp_rows,
              "VN1 = MAE + abs bias = 2 x abs bias + (week-aggregate MAE - abs bias) + (MAE - week-aggregate MAE), where the week-aggregate MAE is the absolute error of the scope-level weekly sum over actual revenue. Exact-level VN1 rescales the scope forecast of each origin to the actual total (oracle, not achievable). Means over origins.")

    # ---------------------------------------------------------------- bias sign consistency across origins
    rows = []
    for sname, origins in splits.items():
        for name in small:
            res = [P.stat(P.Fb, o, np.broadcast_to(small[name][:, None], (len(client), H))) for o in origins]
            biases = [r[1] for r in res if r is not None]
            rows.append([sname.split(" (")[0], name, len(biases), sum(b < 0 for b in biases), f(float(np.mean(biases)), 1), f(float(np.min(biases)), 1), f(float(np.max(biases)), 1)])
    out.table("Độ ổn định dấu của bias giữa các mốc", "Bias sign consistency across origins (blend)",
              ["Split", "Scope", "Origins", "Origins with negative bias", "Mean bias", "Min bias", "Max bias"], rows,
              "A scalar level correction can only help when the bias keeps its sign; a split between negative and positive origins means a constant factor cannot work.")

    # ---------------------------------------------------------------- EDA cross-check numbers
    rows = []
    for sname, origins in splits.items():
        for name in ("WH177", "Client 18 excl. WH177", "Client 14"):
            sc = allsc[name]
            r = P.agg(P.Fb, origins, sc)
            newshare = float(np.mean([P.A[o][P.V[o] & sc[:, None] & (P.newmask[o] | P.reactmask[o])].sum() / P.A[o][P.V[o] & sc[:, None]].sum() for o in origins]))
            evs = float(np.mean([P.A[o][P.V[o] & sc[:, None] & evcells(o)].sum() / P.A[o][P.V[o] & sc[:, None]].sum() for o in origins]))
            rows.append([sname.split(" (")[0], name, f(r["vn1"]), f(r["bias"]), f"{100 * newshare:.1f}%", f"{100 * evs:.1f}%"])
    out.table("Đối chiếu với EDA Client 18 và Client 14", "Cross-check inputs for the train-era EDA claims",
              ["Split", "Scope", "Blend VN1", "Blend bias", "New or reactivated revenue share (floor for a history-only model)", "Event-week revenue share"], rows)

    if args.tables_out:
        args.tables_out.write_text("\n".join(out.md) + "\n", encoding="utf-8")
        print(f"\nĐã ghi bảng markdown (tiếng Anh) vào {args.tables_out}")
    print("\nHoàn tất: chỉ dùng 29 mốc selection và tuần <= 130; không đọc nhãn xác nhận hay kiểm tra 2023.")


if __name__ == "__main__":
    main()
