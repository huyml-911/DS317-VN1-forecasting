"""Underfit analysis of the global GBM on the top 10 revenue clients (selection origins only, target weeks <= 130).

Inputs (read-only):
  - kaggle_final_baseline/pulled/baseline_tron_nhom/du_bao/o<origin>.npz for the 29 selection origins only (via scripts/eda_train_error_analysis.py);
  - clean/vn1_long.parquet read with a week filter (week <= 2023-01-02) plus identifier columns;
  - kaggle_underfit_top10/pulled/: in-sample aggregates of the per-origin GBM refit (Kaggle CPU run, bundle cut at week 130).
Confirmation (22 origins) and old-test (2023) labels, forecasts and errors are never loaded.
Pre-registration: reports/2026-11-29_underfit_top10_analysis.md.

Run from the project root with Git Bash:
    .venv/Scripts/python.exe -I scripts/eda_underfit_top10.py [--tables-out <file>.md]
Terminal text is Vietnamese; the optional markdown tables are English.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
PULLED = ROOT / "kaggle_underfit_top10" / "pulled"
_spec = importlib.util.spec_from_file_location("eda_train", ROOT / "scripts" / "eda_train_error_analysis.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)
SELECTION, OLD_VAL, H, T = E.SELECTION, E.OLD_VAL, E.H, E.T
SPLITS = {"old validation": OLD_VAL, "selection": SELECTION}
TOP_EXPECTED = [0, 18, 41, 14, 38, 22, 30, 42, 5, 16]
HB = [("h1-3", 0, 3), ("h4-6", 3, 6), ("h7-9", 6, 9), ("h10-13", 9, 13)]
SPLIT_HALF_WEEK = 98
GROUP_NAMES = E.GROUP_NAMES


def f(x, nd=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def trio(r, nd=1):
    return "n/a" if r is None else f"{r['mae']:.{nd}f} / {r['bias']:.{nd}f} / {r['vn1']:.{nd}f}"


class Out:
    def __init__(self):
        self.md = []

    def table(self, vi, en, header, rows, note=""):
        print(f"\n--- {vi}")
        print(pd.DataFrame(rows, columns=header).to_string(index=False))
        self.md.append(f"\n### {en}\n" + (f"\n{note}\n" if note else "") + "\n" + E.md_table(header, rows))


# ------------------------------------------------------------------ data
def load_extra(P):
    ident = pq.read_table(E.LONG, columns=["unique_id", "client", "warehouse", "product"]).to_pandas().drop_duplicates("unique_id")
    pos = np.searchsorted(P.ids, ident["unique_id"].to_numpy())
    prod = np.zeros(len(P.ids), dtype=np.int64)
    prod[pos] = ident["product"].to_numpy()
    started = P.Q > 0
    start = np.where(started.any(axis=1), started.argmax(axis=1), T)
    return prod, start


def load_insample(P):
    A = pd.read_parquet(PULLED / "insample_A.parquet")
    B = pd.read_parquet(PULLED / "insample_B.parquet")
    C = pd.read_parquet(PULLED / "insample_C.parquet")
    meta = json.loads((PULLED / "meta.json").read_text())
    assert sorted(A["o"].unique()) == list(SELECTION) and A["t"].max() <= max(SELECTION) - H
    modelled, repro = {}, []
    for o in SELECTION:
        with np.load(PULLED / f"oos_o{o}.npz", allow_pickle=True) as z:
            ids, pred = z["ids"], z["pred"].astype(np.float64)
        pos = np.searchsorted(P.ids, ids)
        assert (P.ids[pos] == ids).all()
        m = np.zeros(len(P.ids), bool)
        m[pos] = True
        modelled[o] = np.broadcast_to(m[:, None], (len(P.ids), H))
        saved = P.Fg[o][pos]
        repro.append((o, float(np.abs(pred - saved).sum() / saved.sum()), float(np.abs(pred.sum() - saved.sum()) / saved.sum()),
                      float(np.mean(np.abs(pred - saved) <= 0.01 * saved + 1e-3))))
    return A, B, C, meta, modelled, repro


def scope_defs(P, top):
    cl, wh = P.client, P.wh
    s = {"Full": np.ones(len(cl), bool)}
    spec = {"Full": (None, None)}
    for c in top:
        s[f"Client {c}" + ("*" if c == 0 else "")] = cl == c
        spec[f"Client {c}" + ("*" if c == 0 else "")] = ({c}, None)
    s["WH177"] = (cl == 18) & (wh == 177)
    spec["WH177"] = ({18}, True)
    s["Client 18 excl. WH177"] = (cl == 18) & (wh != 177)
    spec["Client 18 excl. WH177"] = ({18}, False)
    s["Rest (non-top-10)"] = ~np.isin(cl, top)
    spec["Rest (non-top-10)"] = (set(top), "rest")
    return s, spec


def df_scope(df, spec):
    cs, w = spec
    if cs is None:
        return np.ones(len(df), bool)
    if w == "rest":
        return ~df["client"].isin(cs).to_numpy()
    m = df["client"].isin(cs).to_numpy().copy()
    if w is True:
        m &= df["wh177"].to_numpy()
    elif w is False:
        m &= ~df["wh177"].to_numpy()
    return m


# ------------------------------------------------------------------ in-sample metrics
def is_unit_table(A, spec, origins, unit_cols, filt=None):
    """Per (o, t, extra unit) VN1 rows for a scope; returns DataFrame with mae, bias, vn1 per unit."""
    d = A[A["o"].isin(origins)]
    d = d[df_scope(d, spec)]
    if filt is not None:
        d = d[filt(d)]
    g = d.groupby(["o", "t"] + unit_cols)[["act", "ae", "err"]].sum().reset_index()
    g = g[g["act"] > 0]
    g["mae"], g["bias"] = g["ae"] / g["act"] * 100, g["err"] / g["act"] * 100
    g["vn1"] = g["mae"] + g["bias"].abs()
    return g


def is_summary(A, spec, origins, latest=False):
    g = is_unit_table(A, spec, origins, [])
    if latest:
        g = g[g["t"] == g.groupby("o")["t"].transform("max")]
    per_o = g.groupby("o")[["mae", "bias", "vn1"]].mean()
    return {"mae": float(per_o["mae"].mean()), "bias": float(per_o["bias"].mean()), "vn1": float(per_o["vn1"].mean()), "n": len(per_o)}


def is_by(A, spec, origins, col_fn, keys):
    """In-sample mean over (o,t)-units of mae/bias/vn1 per key; col_fn adds a key column to A."""
    d = A[A["o"].isin(origins)].copy()
    d = d[df_scope(d, spec)]
    d["key"] = col_fn(d)
    g = d.groupby(["o", "t", "key"])[["act", "ae", "err"]].sum().reset_index()
    g = g[g["act"] > 0]
    g["mae"], g["bias"] = g["ae"] / g["act"] * 100, g["err"] / g["act"] * 100
    g["vn1"] = g["mae"] + g["bias"].abs()
    out = {}
    for k in keys:
        x = g[g["key"] == k]
        out[k] = None if x.empty else {"mae": float(x["mae"].mean()), "bias": float(x["bias"].mean()), "vn1": float(x["vn1"].mean()), "n": int(x.groupby(["o", "t"]).ngroups)}
    return out


# ------------------------------------------------------------------ out-of-sample helpers
def stat_cells(F, A, V, mask):
    m = V & mask
    a = A[m].sum()
    if a <= 0:
        return None
    err = (F - A)[m]
    return float(np.abs(err).sum() / a * 100), float(err.sum() / a * 100)


def agg_dict(Fd, P, origins, scope, week_fn=None, cell_fn=None):
    return P.agg(Fd, origins, scope, week_fn, cell_fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables-out", type=Path, default=None)
    args = ap.parse_args()
    P = E.Panel()
    out = Out()
    prod, start = load_extra(P)
    A_is, B_is, C_is, meta, MOD, repro = load_insample(P)
    rev_client = np.bincount(P.client, weights=P.R.sum(axis=1), minlength=P.client.max() + 1)
    share = rev_client / rev_client.sum()
    top = [int(c) for c in np.argsort(-rev_client)[:10]]
    assert top == TOP_EXPECTED, top
    SC, SPEC = scope_defs(P, top)
    client_scopes = [k for k in SC if k not in ("Full", "Rest (non-top-10)")]
    N = len(P.ids)
    wk_idx = np.arange(T)
    dates = P.dates

    print("=" * 100 + "\nPHÂN TÍCH UNDERFIT CỦA GBM TOÀN CỤC TRÊN TOP 10 CLIENT (29 mốc selection, tuần đích <= 130)\n" + "=" * 100)
    print("Đơn vị một dòng dữ liệu gốc: một chuỗi (Client, Warehouse, Product) với doanh thu theo tuần.")
    print("Đơn vị một dòng bảng dài: một chuỗi trong một tuần; cột client, warehouse, product (int64), unique_id (chuỗi), week (Monday), sales (int64, đơn vị), revenue (float64 = sales x price, mục tiêu dự báo).")
    print("Ô ngoài mẫu: (chuỗi, tuần đích) của một mốc selection. Ô trong mẫu: (chuỗi, tuần đích) của một mốc huấn luyện t của GBM tại mốc o.")
    print("Bản ghi thật: 18_177_10125, tuần 2021-08-30, sales 52, price 135.18, revenue 7029.48. Client 0* có nhãn chưa đáng tin (E4.0).")
    out.md.append("Client 0 is marked with * because its labels are not trusted at these origins (E4.0); it is shown for information only.")

    # ---------------------------------------------------------------- reproduction of the refit
    rows = [[o, f"{100 * a:.3f}%", f"{100 * b:.3f}%", f"{100 * c:.1f}%"] for o, a, b, c in repro]
    worst = max(r[1] for r in repro)
    out.table("Kiểm tra tái lập: GBM huấn luyện lại trên Kaggle so với dự báo đã lưu", "Reproduction check: refit GBM versus saved forecasts (selection origins)",
              ["Origin", "Sum abs diff / saved forecast sum", "Total forecast diff", "Cells within 1%"], rows[:3] + [["...", "", "", ""]] + rows[-2:],
              f"Worst origin by sum of absolute differences: {100 * worst:.3f}% of the saved forecast sum (all 29 origins checked).")
    print(f"Sai khác lớn nhất giữa mô hình huấn luyện lại và dự báo đã lưu: {100 * worst:.3f}% tổng dự báo.")
    assert worst < 0.01, "refit does not reproduce the saved GBM forecasts"

    # ---------------------------------------------------------------- headline: OOS and IS
    rows, verd = [], {}
    # references on modelled cells
    Rm = np.where(wk_idx[None, :] >= start[:, None], P.R, np.nan)
    ref_mean, ref_med = {}, {}
    for o in SELECTION:
        win = Rm[:, o - 13:o]
        mn = np.nan_to_num(np.nanmean(win, axis=1))
        md = np.nan_to_num(np.nanmedian(win, axis=1))
        ref_mean[o] = np.repeat(mn[:, None], H, axis=1)
        ref_med[o] = np.repeat(md[:, None], H, axis=1)
    S = np.full((12, N, T), np.nan, dtype=np.float32)
    j = 0
    for k in list(range(-6, 0)) + list(range(1, 7)):
        if k > 0:
            S[j][:, :T - k] = Rm[:, k:]
        else:
            S[j][:, -k:] = Rm[:, :T + k]
        j += 1
    cnt = (~np.isnan(S)).sum(axis=0)
    fl_mean, fl_med = np.nanmean(S, axis=0), np.nanmedian(S, axis=0)
    del S
    bad = (cnt < 6) | (wk_idx[None, :] < start[:, None])
    floor_mean, floor_med = {}, {}
    for o in SELECTION:
        fb_mean = np.where(bad[:, o:o + H] | np.isnan(fl_mean[:, o:o + H]), ref_mean[o], fl_mean[:, o:o + H])
        fb_med = np.where(bad[:, o:o + H] | np.isnan(fl_med[:, o:o + H]), ref_mean[o], fl_med[:, o:o + H])
        floor_mean[o], floor_med[o] = fb_mean, fb_med
    cellf = lambda o: MOD[o]
    pan_is = {k: is_summary(A_is, SPEC["Full"], o_) for k, o_ in (("old", OLD_VAL), ("sel", SELECTION))}
    pan_is_l = {k: is_summary(A_is, SPEC["Full"], o_, True) for k, o_ in (("old", OLD_VAL), ("sel", SELECTION))}
    for name in SC:
        d = {}
        for sk, origins in (("old", OLD_VAL), ("sel", SELECTION)):
            sc = SC[name]
            d[sk] = {"is": is_summary(A_is, SPEC[name], origins), "isl": is_summary(A_is, SPEC[name], origins, True),
                     "oos": P.agg(P.Fg, origins, sc, None, cellf), "oos_all": P.agg(P.Fg, origins, sc),
                     "blend": P.agg(P.Fb, origins, sc), "mean13": P.agg(ref_mean, origins, sc, None, cellf), "med13": P.agg(ref_med, origins, sc, None, cellf),
                     "fl_mean": P.agg(floor_mean, origins, sc, None, cellf), "fl_med": P.agg(floor_med, origins, sc, None, cellf)}
        verd[name] = d
    verdicts = {}
    for name, d in verd.items():
        v = {}
        for sk in ("sel", "old"):
            x = d[sk]
            oos, isv, isl = x["oos"]["vn1"], x["is"]["vn1"], x["isl"]["vn1"]
            ref = min(x["mean13"]["vn1"], x["med13"]["vn1"])
            floor = min(x["fl_mean"]["vn1"], x["fl_med"]["vn1"])
            panel_is, panel_isl = pan_is[sk]["vn1"], pan_is_l[sk]["vn1"]

            def decide(isv_, panel_):
                if oos - floor <= 10:
                    return "noise floor"
                r = isv_ / oos
                if r >= 0.75 and isv_ >= panel_:
                    return "underfit"
                if r < 0.60:
                    return "overfit"
                return "mixed"
            v[sk] = {"oos": oos, "is": isv, "isl": isl, "ratio": isv / oos, "gap": oos - isv, "ref": ref, "floor": floor, "verdict": decide(isv, panel_is),
                     "verdict_latest": decide(isl, panel_isl), "naive_tag": (ref - oos) < 3, "level_tag": abs(x["is"]["bias"]) >= 10,
                     "is_bias": x["is"]["bias"], "oos_bias": x["oos"]["bias"]}
        verdicts[name] = v
    for sk, label in (("old", "old validation"), ("sel", "selection")):
        rows = []
        for name in SC:
            x, v = verd[name][sk], verdicts[name][sk]
            tags = []
            if v["naive_tag"]:
                tags.append("no better than naive")
            if v["level_tag"]:
                tags.append("level underfit")
            rows.append([name, f(x["blend"]["vn1"]), f(x["oos_all"]["vn1"]), f(x["oos"]["vn1"]), f(x["oos"]["mae"]), f(x["oos"]["bias"]), f(x["is"]["vn1"]), f(x["is"]["mae"]), f(x["is"]["bias"]),
                         f(v["gap"]), f(v["ratio"], 2), f(v["ref"]), f(v["floor"]), v["verdict"] + (" (robust)" if v["verdict"] == verdicts[name]["old" if sk == "sel" else "sel"]["verdict"] == v["verdict_latest"] else ""), ", ".join(tags)])
        out.table(f"Bảng chính in-sample và ngoài mẫu, {label}", f"In-sample versus out-of-sample, GBM, {label} ({len(SPLITS[label])} origins)",
                  ["Scope", "Blend VN1 (all cells)", "GBM OOS VN1 (all cells)", "GBM OOS VN1 (modelled)", "OOS MAE", "OOS bias", "IS VN1", "IS MAE", "IS bias", "Gap (OOS-IS)", "Ratio IS/OOS",
                   "REF (best of mean13, median13)", "FLOOR (oracle level)", "Verdict", "Tags"], rows,
                  "OOS and REF and FLOOR are on modelled cells only (cells of series the GBM forecasts). All values are percent means over origins. IS is the in-sample VN1 averaged over training origins, then over origins. "
                  "Verdict rules are the pre-registered ones. A verdict is marked robust when it agrees with the other split and with the IS of the latest training origin.")
    rows = []
    for name in SC:
        v = verdicts[name]["sel"]
        rows.append([name, f"{100 * (share[int(name.split()[1].rstrip('*'))] if name.startswith('Client ') and name.split()[1].rstrip('*').isdigit() and len(name.split()) == 2 else np.nan):.1f}%"
                     if name.startswith("Client ") and name.split()[1].rstrip("*").isdigit() and len(name.split()) == 2 else "-", f(v["is"]), f(v["isl"]), f(v["oos"]), f(v["ratio"], 2),
                     v["verdict"], verdicts[name]["old"]["verdict"], v["verdict_latest"]])
    out.table("Độ bền của kết luận", "Verdict robustness (selection IS, selection IS-latest, old validation)",
              ["Scope", "Revenue share (weeks <= 130)", "IS", "IS-latest", "OOS", "Ratio", "Verdict (selection)", "Verdict (old validation)", "Verdict (selection, IS-latest)"], rows)
    pan_rows = [[sk, f(pan_is[k]["vn1"]), f(pan_is_l[k]["vn1"])] for sk, k in (("old validation", "old"), ("selection", "sel"))]
    out.table("In-sample của toàn bộ panel", "Full-panel in-sample VN1 (threshold for the underfit rule)", ["Split", "IS VN1", "IS-latest VN1"], pan_rows)

    # ---------------------------------------------------------------- oracle level gain per scope
    def level_oracle(F, scope, origins):
        v0, v1 = [], []
        for o in origins:
            m = P.V[o] & scope[:, None]
            a = P.A[o][m].sum()
            fs = F[o][m].sum()
            if a <= 0 or fs <= 0:
                continue
            e = F[o][m] - P.A[o][m]
            v0.append(np.abs(e).sum() / a * 100 + abs(e.sum()) / a * 100)
            e2 = F[o][m] * (a / fs) - P.A[o][m]
            v1.append(np.abs(e2).sum() / a * 100)
        return float(np.mean(v0)) - float(np.mean(v1)) if v0 else None

    # ---------------------------------------------------------------- breakdown tables (GBM, all valid cells; IS from Kaggle aggregates)
    def quarter_keyfn(kind):
        return (lambda d: f"{d.year}Q{d.quarter}") if kind == "quarter" else (lambda d: str(d.year))

    def oos_period(F, origins, scope, kind):
        kf = quarter_keyfn(kind)
        keys = sorted({kf(d) for o in origins for d in P.week_dates(o)})
        res = {}
        for k in keys:
            os_ = [o for o in origins if any(kf(d) == k for d in P.week_dates(o))]
            partial = sum(1 for o in os_ if sum(kf(d) == k for d in P.week_dates(o)) < H)
            r = P.agg(F, os_, scope, lambda o, k=k: np.array([kf(d) == k for d in P.week_dates(o)]))
            res[k] = (r, len(os_), partial)
        return keys, res

    for kind in ("quarter", "year"):
        keys_all = sorted({quarter_keyfn(kind)(d) for o in SELECTION for d in P.week_dates(o)})
        rows = []
        for sk, origins in SPLITS.items():
            keys = sorted({quarter_keyfn(kind)(d) for o in origins for d in P.week_dates(o)})
            for name in client_scopes:
                _, res = oos_period(P.Fg, origins, SC[name], kind)
                rows.append([sk, name] + [(trio(res[k][0]) + ("*" if res[k][1] < 3 else "")) if k in res else "-" for k in keys_all])
            _, res = oos_period(P.Fg, origins, SC["Full"], kind)
            rows.append([sk, "Origins (partial horizon)"] + [f"{res[k][1]} ({res[k][2]})" if k in res else "-" for k in keys_all])
        out.table(f"MAE / bias / VN1 theo {kind} đích (GBM)", f"GBM out-of-sample MAE / bias / VN1 by target calendar {kind}",
                  ["Split", "Scope"] + keys_all, rows,
                  "Each cell is MAE / signed bias / VN1 in percent, aggregated within origin and period then averaged over origins. A star marks fewer than 3 origins. The last row gives origin counts (partial-horizon origins in brackets). 2023 is the single week 2023-01-02.")
    # in-sample by quarter of target week (target week index = t + h)
    qlab = lambda d: pd.Series([f"{dates[w].year}Q{dates[w].quarter}" for w in (d["t"].to_numpy() + d["h"].to_numpy())], index=d.index)
    qkeys = sorted({f"{dates[w].year}Q{dates[w].quarter}" for w in range(30, 118)})
    rows = []
    for sk, origins in SPLITS.items():
        for name in client_scopes:
            r = is_by(A_is, SPEC[name], origins, qlab, qkeys)
            rows.append([sk, name] + [trio(r[k]) if r[k] else "-" for k in qkeys])
    out.table("MAE / bias / VN1 trong mẫu theo quý đích", "GBM in-sample MAE / bias / VN1 by target calendar quarter (units are training origin t and fit origin o)",
              ["Split", "Scope"] + qkeys, rows, "Units are (fit origin, training origin) pairs; a training window crossing a quarter boundary contributes to both quarters. The number of units per quarter is large (at least 3) except at the edges.")

    # horizon: OOS and IS
    for sk, origins in SPLITS.items():
        rows = []
        for name in client_scopes:
            row = [name]
            for lab, a, b in HB:
                r = P.agg(P.Fg, origins, SC[name], lambda o, a=a, b=b: (np.arange(H) >= a) & (np.arange(H) < b))
                row.append(trio(r))
            hkey = lambda d: pd.Series(np.select([d["h"] < 3, d["h"] < 6, d["h"] < 9], ["h1-3", "h4-6", "h7-9"], "h10-13"), index=d.index)
            ri = is_by(A_is, SPEC[name], origins, hkey, [x[0] for x in HB])
            row += [trio(ri[x[0]]) if ri[x[0]] else "-" for x in HB]
            rows.append(row)
        out.table(f"Theo tầm dự báo, {sk}", f"GBM MAE / bias / VN1 by horizon bucket, {sk} (out-of-sample then in-sample)",
                  ["Scope"] + [f"OOS {x[0]}" for x in HB] + [f"IS {x[0]}" for x in HB], rows)

    # event strata
    def evc(o):
        return P.ev[P.wcode][:, o:o + H]

    def q4c(o):
        return np.array([d.month >= 10 for d in P.week_dates(o)])
    strata = {"event weeks": lambda o: evc(o), "non-event Q4 weeks": lambda o: ~evc(o) & q4c(o)[None, :], "non-event non-Q4 weeks": lambda o: ~evc(o) & ~q4c(o)[None, :]}
    rows = []
    for sk, origins in SPLITS.items():
        for name in client_scopes:
            row = [sk, name]
            for lab, fn in strata.items():
                r = P.agg(P.Fg, origins, SC[name], None, fn)
                rs = float(np.mean([P.A[o][P.V[o] & SC[name][:, None] & fn(o)].sum() / max(P.A[o][P.V[o] & SC[name][:, None]].sum(), 1e-9) for o in origins]))
                es = float(np.mean([np.abs(P.Fg[o] - P.A[o])[P.V[o] & SC[name][:, None] & fn(o)].sum() / max(np.abs(P.Fg[o] - P.A[o])[P.V[o] & SC[name][:, None]].sum(), 1e-9) for o in origins]))
                row.append(f"{trio(r)} ({100 * rs:.0f}%; {100 * es:.0f}%)" if r else "n/a")
            rows.append(row)
    out.table("Tuần sự kiện, Q4 không sự kiện, còn lại (ngoài mẫu)", "GBM out-of-sample MAE / bias / VN1 by season stratum (revenue share; abs error share)",
              ["Split", "Scope"] + list(strata), rows,
              "Event weeks follow the pre-registered E7.1 rule applied retrospectively to the target week (evaluation label, not a feature).")

    # cell-type decomposition: OOS (modelled cells) and IS (pooled), shares of scope absolute error
    def oos_cells(F, scope, origins, pick):
        e_sh, r_sh, b_c = [], [], []
        for o in origins:
            m = P.V[o] & scope[:, None] & MOD[o]
            a = P.A[o][m].sum()
            ae_t = np.abs(F[o] - P.A[o])[m].sum()
            if a <= 0 or ae_t <= 0:
                continue
            c = m & pick(o)
            e_sh.append(np.abs(F[o] - P.A[o])[c].sum() / ae_t)
            r_sh.append(P.A[o][c].sum() / a)
            b_c.append((F[o] - P.A[o])[c].sum() / a * 100)
        return (float(np.mean(e_sh)), float(np.mean(r_sh)), float(np.mean(b_c))) if e_sh else None

    cell_defs = {"zero-actual": lambda o: P.A[o] == 0, "lump": lambda o: P.lump[:, o:o + H], "event week": lambda o: evc(o), "reactivated": lambda o: P.reactmask[o]}
    for sk, origins in SPLITS.items():
        rows = []
        for name in client_scopes + ["Full"]:
            row = [name]
            d = B_is[B_is["o"].isin(origins)]
            d = d[df_scope(d, SPEC[name])]
            tot_ae, tot_act = d["ae"].sum(), d["act"].sum()
            for lab, key in (("zero-actual", "zero"), ("lump", "lump"), ("event week", "ev"), ("reactivated", "react")):
                o_ = oos_cells(P.Fg, SC[name], origins, cell_defs[lab])
                x = d[d[key]]
                row.append(f"OOS {100 * o_[0]:.0f}% / {100 * o_[1]:.0f}% / {o_[2]:.1f}; IS {100 * x['ae'].sum() / tot_ae:.0f}% / {100 * x['act'].sum() / tot_act:.0f}% / {100 * x['err'].sum() / tot_act:.1f}")
            rows.append(row)
        out.table(f"Phân rã theo loại ô, {sk}", f"Error by cell type, {sk}: share of abs error / share of revenue / contribution to bias (points)",
                  ["Scope", "Zero-actual cells", "Lump cells", "Event-week cells", "Reactivated series"], rows,
                  "OOS is restricted to modelled cells. IS is pooled over training origins; cell types are the same definitions (lump = at least 2 times the trailing 13-week mean; event = E7.1 rule). New (never sold) and not-launched series have no in-sample cells by construction.")
    # demand class
    for sk, origins in SPLITS.items():
        rows = []
        for name in client_scopes:
            row = [name]
            d = B_is[B_is["o"].isin(origins)]
            d = d[df_scope(d, SPEC[name])]
            tot_ae = d["ae"].sum()
            for code in (0, 1, 2, 3, 4):
                o_ = oos_cells(P.Fg, SC[name], origins, lambda o, code=code: np.broadcast_to((P.G[o] == code)[:, None], (N, H)))
                x = d[d["group"] == code]
                row.append(f"OOS {100 * o_[0]:.0f}%/{100 * o_[1]:.0f}% ; IS {100 * x['ae'].sum() / tot_ae:.0f}%/{100 * x['act'].sum() / d['act'].sum():.0f}%" if o_ else f"IS {100 * x['ae'].sum() / tot_ae:.0f}%/{100 * x['act'].sum() / d['act'].sum():.0f}%")
            rows.append(row)
        out.table(f"Theo nhóm nhu cầu, {sk}", f"Demand class, {sk}: share of abs error / share of revenue",
                  ["Scope"] + list(GROUP_NAMES[:5]), rows, "Class assigned by the repo at the origin (OOS) or at the training origin (IS). Modelled cells only.")

    # level vs shape and exact-level oracle
    rows = []
    for sk, origins in SPLITS.items():
        for name in client_scopes:
            comp = {k: [] for k in ("vn1", "level", "weekly", "series")}
            for o in origins:
                m = P.V[o] & SC[name][:, None]
                a = P.A[o][m].sum()
                if a <= 0:
                    continue
                err = P.Fg[o] - P.A[o]
                mae, bias = np.abs(err)[m].sum() / a * 100, err[m].sum() / a * 100
                wk = np.abs(np.where(m, err, 0.0).sum(axis=0)).sum() / a * 100
                comp["vn1"].append(mae + abs(bias)); comp["level"].append(2 * abs(bias)); comp["weekly"].append(wk - abs(bias)); comp["series"].append(mae - wk)
            g = level_oracle(P.Fg, SC[name], origins)
            rows.append([sk, name] + [f(float(np.mean(comp[k]))) for k in ("vn1", "level", "weekly", "series")] + [f(g)])
    out.table("Mức so với hình dạng", "Level versus shape (GBM, all valid cells)", ["Split", "Scope", "VN1", "Level (2 x abs bias)", "Weekly profile", "Series mix", "Exact-level oracle gain"], rows,
              "VN1 = 2 x abs bias + weekly profile + series mix. The oracle gain rescales the scope forecast of each origin to its actual total (not achievable).")

    # residual structure
    def concentration(scope, origins):
        ae = np.zeros(N)
        for o in origins:
            ae += np.where(P.V[o] & scope[:, None], np.abs(P.Fg[o] - P.A[o]), 0).sum(axis=1)
        s = np.flatnonzero((ae > 0) & scope)
        v = np.sort(ae[s])[::-1]
        tot = v.sum()
        sh = [v[:max(1, int(np.ceil(q * len(v))))].sum() / tot for q in (0.01, 0.05, 0.20)]
        pa = pd.Series(ae[s]).groupby(prod[s]).sum().sort_values(ascending=False)
        wa = pd.Series(ae[s]).groupby(P.wh[s]).sum().sort_values(ascending=False)
        return sh, float(pa.iloc[:10].sum() / tot), len(pa), [(int(k), float(x / tot)) for k, x in wa.iloc[:3].items()], len(s)

    def concentration_is(spec, origins):
        d = C_is[C_is["o"].isin(origins)]
        d = d[df_scope_c(d, spec)]
        v = d.groupby("uid")["ae"].sum().sort_values(ascending=False).to_numpy()
        tot = v.sum()
        return [v[:max(1, int(np.ceil(q * len(v))))].sum() / tot for q in (0.01, 0.05, 0.20)]

    uid_client = pd.Series(P.client, index=P.ids)
    uid_wh = pd.Series(P.wh, index=P.ids)

    def df_scope_c(d, spec):
        cl, wh = uid_client.loc[d["uid"]].to_numpy(), uid_wh.loc[d["uid"]].to_numpy()
        cs, w = spec
        if cs is None:
            return np.ones(len(d), bool)
        if w == "rest":
            return ~np.isin(cl, list(cs))
        m = np.isin(cl, list(cs)).copy()
        if w is True:
            m &= wh == 177
        elif w is False:
            m &= wh != 177
        return m
    for sk, origins in SPLITS.items():
        rows = []
        for name in client_scopes:
            sh, top10p, nprod, wtop, ns = concentration(SC[name], origins)
            shi = concentration_is(SPEC[name], origins)
            rows.append([name, ns, *[f"{100 * x:.0f}%" for x in sh], *[f"{100 * x:.0f}%" for x in shi], f"{100 * top10p:.0f}% of {nprod}", ", ".join(f"WH{k} {100 * x:.0f}%" for k, x in wtop)])
        out.table(f"Cấu trúc phần dư, {sk}", f"Residual structure, {sk}: share of GBM absolute error carried by the top series, products and warehouses",
                  ["Scope", "Series with error", "OOS top 1% series", "OOS top 5%", "OOS top 20%", "IS top 1%", "IS top 5%", "IS top 20%", "OOS top 10 products (of n)", "OOS top 3 warehouses"], rows,
                  "Per-series absolute error is pooled over the origins of the split (all valid cells for OOS; training cells of the fits for IS).")

    # ---------------------------------------------------------------- signal tests
    EVs = P.ev[P.wcode]
    weeks_t = np.arange(66, T)
    half_w = {1: weeks_t[weeks_t <= SPLIT_HALF_WEEK], 2: weeks_t[weeks_t > SPLIT_HALF_WEEK]}

    def weekly_resid(scope, F):
        sa, sf = np.zeros(T), np.zeros(T)
        for o in SELECTION:
            m = P.V[o] & scope[:, None]
            sa[o:o + H] += (P.A[o] * m).sum(axis=0)
            sf[o:o + H] += (F[o] * m).sum(axis=0)
        e = np.where(sa > 0, (sa - sf) / np.where(sa > 0, sa, 1), np.nan)
        return e

    def vn1_apply(F, scope, origins, factor_fn, week_ok=None):
        vs = []
        for o in origins:
            m = P.V[o] & scope[:, None]
            if week_ok is not None:
                m = m & week_ok(o)[None, :]
            a = P.A[o][m].sum()
            if a <= 0:
                continue
            Fo = F[o] * factor_fn(o)[None, :] if factor_fn else F[o]
            e = (Fo - P.A[o])[m]
            vs.append((np.abs(e).sum() + abs(e.sum())) / a * 100)
        return float(np.mean(vs)) if vs else np.nan

    def beta_fit(scope, F, x_cells_fn, cell_sel):
        num = den = 0.0
        for o in SELECTION:
            m = P.V[o] & scope[:, None] & cell_sel(o)[None, :]
            if not m.any():
                continue
            xf = x_cells_fn(o)[None, :] * F[o]
            num += (xf * (P.A[o] - F[o]))[m].sum()
            den += (xf ** 2)[m].sum()
        return num / den if den > 0 else 0.0

    def spear(x, y):
        s = pd.DataFrame({"x": x, "y": y}).dropna()
        return float(s["x"].rank().corr(s["y"].rank())) if len(s) > 4 and s["x"].nunique() > 1 else np.nan

    def week_signals(scope):
        sig = {}
        w1 = np.zeros(T)
        for w in range(52, T):
            r = P.R[scope, w - 52]
            den = r.sum()
            w1[w] = (r * EVs[scope, w - 52]).sum() / den if den > 0 else 0.0
        sig["W1 prior-year event"] = w1
        iso = np.array([d.isocalendar().week for d in dates])
        sig["W2 holiday ISO 46-49"] = ((iso >= 46) & (iso <= 49)).astype(float)
        day = np.array([d.day for d in dates])
        sig["W3a day>=22"] = (day >= 22).astype(float)
        sig["W3b day<=7"] = (day <= 7).astype(float)
        return sig

    def origin_signals(scope, F):
        tot = P.R[scope].sum(axis=0)
        sig = {"O1 momentum 4/13": {}, "O2 momentum 13/52": {}, "O3 lagged bias": {}, "O4 lump breadth": {}}
        bias = {}
        for o in SELECTION:
            r = stat_cells(F[o], P.A[o], P.V[o], scope[:, None])
            bias[o] = r[1] if r else np.nan
        for o in SELECTION:
            sig["O1 momentum 4/13"][o] = np.log((tot[o - 4:o].mean() + 1) / (tot[o - 13:o].mean() + 1))
            sig["O2 momentum 13/52"][o] = np.log((tot[o - 13:o].mean() + 1) / (tot[o - 52:o].mean() + 1))
            act4 = (P.R[scope, o - 4:o] > 0).sum()
            sig["O4 lump breadth"][o] = P.lump[scope, o - 4:o].sum() / max(act4, 1)
            if o - 13 in bias:
                sig["O3 lagged bias"][o] = bias[o - 13]
        return sig, bias

    sig_rows, sig_detail = [], {}
    for name in client_scopes:
        scope, F = SC[name], P.Fg
        e = weekly_resid(scope, F)
        ws = week_signals(scope)
        osig, bias = origin_signals(scope, F)
        res = {}
        base_all = vn1_apply(F, scope, SELECTION, None)
        base_old = vn1_apply(F, scope, OLD_VAL, None)
        for sname, x in ws.items():
            xs = pd.Series(x[weeks_t], index=weeks_t)
            es = pd.Series(e[weeks_t], index=weeks_t)
            rho = spear(xs, es)
            r1, r2 = spear(xs[half_w[1]], es[half_w[1]]), spear(xs[half_w[2]], es[half_w[2]])
            assoc = abs(rho) >= 0.30 and np.sign(r1) == np.sign(r2) and abs(r1) >= 0.15 and abs(r2) >= 0.15
            beta = {}
            for h_, other in ((1, 2), (2, 1)):
                sel = (lambda o, h_=h_: np.isin(np.arange(o, o + H), half_w[h_]))
                beta[h_] = beta_fit(scope, F, lambda o: x[o:o + H], sel)
            fac = lambda o: 1 + np.array([beta[2 if w <= SPLIT_HALF_WEEK else 1] * x[w] for w in range(o, o + H)])
            gain = base_all - vn1_apply(F, scope, SELECTION, fac)
            gain_old = base_old - vn1_apply(F, scope, OLD_VAL, fac)
            q4_21 = lambda o: np.array([not (dates[w].year == 2021 and dates[w].quarter == 4) for w in range(o, o + H)])
            q4_22 = lambda o: np.array([not (dates[w].year == 2022 and dates[w].quarter == 4) for w in range(o, o + H)])
            g_x21 = vn1_apply(F, scope, SELECTION, None, q4_21) - vn1_apply(F, scope, SELECTION, fac, q4_21)
            g_x22 = vn1_apply(F, scope, SELECTION, None, q4_22) - vn1_apply(F, scope, SELECTION, fac, q4_22)
            flip = np.sign(beta[1]) != np.sign(beta[2])
            lvl = "strong" if gain >= 5 else "plausible" if gain >= 2 else "no"
            passed = assoc and gain >= 2 and not flip and min(g_x21, g_x22) > 0
            res[sname] = {"rho": rho, "r1": r1, "r2": r2, "assoc": assoc, "gain": gain, "gain_old": gain_old, "gx21": g_x21, "gx22": g_x22, "flip": flip, "level": lvl, "pass": passed}
        for sname, xd in osig.items():
            os_ = [o for o in SELECTION if o in xd and not np.isnan(bias[o])]
            xv = np.array([xd[o] for o in os_])
            bv = np.array([bias[o] for o in os_])
            rho = spear(xv, bv)
            half1, half2 = os_[:len(os_) // 2], os_[len(os_) // 2:]
            i1, i2 = np.arange(len(half1)), np.arange(len(half1), len(os_))
            r1, r2 = spear(xv[i1], bv[i1]), spear(xv[i2], bv[i2])
            assoc = abs(rho) >= 0.45 and np.sign(r1) == np.sign(r2) and abs(r1) >= 0.20 and abs(r2) >= 0.20
            xm = xv.mean()
            xmap = dict(zip(os_, xv - xm))
            beta = {}
            for h_, hs in ((1, half1), (2, half2)):
                num = den = 0.0
                for o in hs:
                    m = P.V[o] & scope[:, None]
                    xf = xmap[o] * F[o]
                    num += (xf * (P.A[o] - F[o]))[m].sum()
                    den += (xf ** 2)[m].sum()
                beta[h_] = num / den if den > 0 else 0.0
            fac = lambda o: np.full(H, 1 + beta[2 if o in half1 else 1] * xmap[o])
            b_all, b_old = vn1_apply(F, scope, os_, None), vn1_apply(F, scope, [o for o in OLD_VAL if o in xmap], None)
            gain = b_all - vn1_apply(F, scope, os_, fac)
            ov = [o for o in OLD_VAL if o in xmap]
            gain_old = (b_old - vn1_apply(F, scope, ov, fac)) if ov else np.nan
            x21 = [o for o in os_ if o > 78]
            x22 = [o for o in os_ if o < 111]
            g_x21 = vn1_apply(F, scope, x21, None) - vn1_apply(F, scope, x21, fac)
            g_x22 = vn1_apply(F, scope, x22, None) - vn1_apply(F, scope, x22, fac)
            flip = np.sign(beta[1]) != np.sign(beta[2])
            lvl = "strong" if gain >= 5 else "plausible" if gain >= 2 else "no"
            passed = assoc and gain >= 2 and not flip and min(g_x21, g_x22) > 0
            res[sname] = {"rho": rho, "r1": r1, "r2": r2, "assoc": assoc, "gain": gain, "gain_old": gain_old, "gx21": g_x21, "gx22": g_x22, "flip": flip, "level": lvl, "pass": passed, "n": len(os_)}
        sig_detail[name] = res
    snames = list(next(iter(sig_detail.values())))
    rows = []
    for name in client_scopes:
        rows.append([name] + [f"{f(sig_detail[name][s]["rho"], 2)} ; {f(sig_detail[name][s]["gain"])}" + (" PASS" if sig_detail[name][s]["pass"] else "") for s in snames])
    out.table("Kiểm định tín hiệu: rho | lợi ích VN1 chéo thời gian", "Signal tests: Spearman rho ; cross-fit VN1 gain on selection (points); PASS = pre-registered association, gain, sign and season checks all hold",
              ["Scope"] + snames, rows,
              "Weekly signals W1 to W3 use n = 65 target weeks (rho threshold 0.30, halves 0.15); origin signals O1 to O4 use 29 origins (22 for O3; rho threshold 0.45, halves 0.20). "
              "Gain is the client selection VN1 before minus after a two-fold temporal cross-fit multiplicative correction. 96 tests are run, so isolated passes should be read with multiple-testing caution.")
    rows = []
    for name in client_scopes:
        for s in snames:
            d = sig_detail[name][s]
            if d["assoc"] or d["gain"] >= 2:
                rows.append([name, s, f(d["rho"], 2), f(d["r1"], 2), f(d["r2"], 2), str(d["assoc"]), f(d["gain"], 2), f(d["gain_old"], 2), f(d["gx21"], 2), f(d["gx22"], 2), str(d["flip"]), d["level"], "PASS" if d["pass"] else "fail"])
    out.table("Chi tiết tín hiệu vượt một phần ngưỡng", "Signal details for tests passing association or gain",
              ["Scope", "Signal", "rho", "rho half 1", "rho half 2", "Association", "Gain selection", "Gain old validation", "Gain excl. 2021Q4", "Gain excl. 2022Q4", "Beta sign flips", "Gain level", "Verdict"], rows or [["none", "", "", "", "", "", "", "", "", "", "", "", ""]])

    # ---------------------------------------------------------------- fixes by rule
    pan_ev = float(np.mean([np.abs(P.Fg[o] - P.A[o])[P.V[o] & evc(o)].sum() / np.abs(P.Fg[o] - P.A[o])[P.V[o]].sum() for o in SELECTION]))
    pan_lump = oos_cells(P.Fg, SC["Full"], SELECTION, cell_defs["lump"])[0]
    rows = []
    fixes = {}
    for name in client_scopes:
        v = verdicts[name]["sel"]
        d = verd[name]["sel"]
        fl = []
        gain_lvl = level_oracle(P.Fg, SC[name], SELECTION)
        gain_lvl_old = level_oracle(P.Fg, SC[name], OLD_VAL)
        for s in snames:
            sd = sig_detail[name][s]
            if sd["pass"]:
                fl.append((sd["gain"], f"feature {s}", f"cross-fit gain {sd['gain']:.1f} (old validation {f(sd['gain_old'])})", "falsified if gain disappears excluding 2021Q4 or 2022Q4"))
        if abs(v["is_bias"]) >= 10 and np.sign(v["is_bias"]) == np.sign(v["oos_bias"]):
            fl.append((gain_lvl, "loss/weights (revenue-weighted fit)", f"IS bias {v['is_bias']:.1f}, OOS bias {v['oos_bias']:.1f}, exact-level ceiling {gain_lvl:.1f} (old validation {f(gain_lvl_old)})", "falsified if a revenue-weighted refit does not move IS and OOS bias"))
        ev_sh = oos_cells(P.Fg, SC[name], SELECTION, cell_defs["event week"])[0]
        lp_sh = oos_cells(P.Fg, SC[name], SELECTION, cell_defs["lump"])[0]
        if v["verdict"] in ("underfit", "mixed") and (ev_sh >= pan_ev + 0.10 or lp_sh >= pan_lump + 0.10):
            fl.append((0.0, "per-client branch", f"event share of error {100 * ev_sh:.0f}% (panel {100 * pan_ev:.0f}%), lump share {100 * lp_sh:.0f}% (panel {100 * pan_lump:.0f}%)", "falsified if a client-specific model does not beat the global one on old validation"))
        if v["verdict"] == "overfit":
            fl.append((0.0, "regularisation or pooling", f"IS/OOS ratio {v['ratio']:.2f}", "falsified if stronger regularisation raises IS error without lowering OOS error"))
        z, nw, rc = oos_cells(P.Fg, SC[name], SELECTION, cell_defs["zero-actual"])[0], None, oos_cells(P.Fg, SC[name], SELECTION, cell_defs["reactivated"])[0]
        newsh = float(np.mean([np.abs(P.Fg[o] - P.A[o])[P.V[o] & SC[name][:, None] & P.newmask[o]].sum() / max(np.abs(P.Fg[o] - P.A[o])[P.V[o] & SC[name][:, None]].sum(), 1e-9) for o in SELECTION]))
        floor_share = z + newsh + rc
        if v["verdict"] == "noise floor" or floor_share >= 0.25:
            fl.append((0.0, "accept floor", f"verdict {v['verdict']}, floor shares (zero-actual {100 * z:.0f}% + new {100 * newsh:.0f}% + reactivated {100 * rc:.0f}%) = {100 * floor_share:.0f}%; OOS minus FLOOR {v['oos'] - v['floor']:.1f}", "falsified if a model closes the gap to FLOOR on old validation"))
        fl.sort(key=lambda t: -t[0])
        fixes[name] = fl
        rows.append([name, v["verdict"], " ; ".join(f"{k}: {ev}" for _, k, ev, _ in fl) or "none"])
    out.table("Sửa lỗi đề xuất theo quy tắc đã đăng ký", "Fixes selected by the pre-registered rules (ordered by estimated recoverable VN1 points)", ["Scope", "Verdict", "Fixes with evidence"], rows)

    if args.tables_out:
        args.tables_out.write_text("\n".join(out.md) + "\n", encoding="utf-8")
        print(f"\nĐã ghi bảng markdown (tiếng Anh) vào {args.tables_out}")
    print("\nHoàn tất: chỉ dùng 29 mốc selection và tuần <= 130; không đọc nhãn xác nhận hay kiểm tra 2023.")


if __name__ == "__main__":
    main()
