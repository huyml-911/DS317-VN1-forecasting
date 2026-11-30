"""E12.0 Is the Client 0 underfit a label artifact? Read-only diagnostic on selection origins only (target weeks <= 130).

Inputs (read-only):
  - scripts/eda_train_error_analysis.py Panel: bounded long table (week <= 130) and saved forecasts of the 29 selection origins only;
  - kaggle_underfit_top10/pulled/insample_A.parquet: in-sample aggregates per (o, t, client, WH177 flag, h) from the existing Kaggle job.
Confirmation (22 origins) and old-test (2023) labels, forecasts and errors are never loaded.
Pre-registration (committed before results): reports/2026-11-30_e12_0_client0_label_artifact.md, section 0.

Run from the project root with Git Bash:
    .venv/Scripts/python.exe -I scripts/eda_e12_0_client0_label_artifact.py [--tables-out <file>.md] [--json-out <file>.json]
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
PANEL_IS = {"old validation": 44.8, "selection": 44.2}  # full-panel in-sample VN1 from the underfit report
REPRO_IS = {"old validation": 74.3, "selection": 84.2}  # Client 0 in-sample VN1 from the underfit report
# Pre-registered thresholds (section 0.4 of the report); do not change after seeing results.
TH = {"flat_dom": 0.50, "flat_rel": 0.20, "is_margin": 10.0, "is_bias": 10.0, "contam": 5.0, "min_units": 8, "min_fits": 3,
      "under": 0.8, "over": 1.25, "z": 2.8, "mde_max": 5.0, "min_blocks": 2}
MD = []  # markdown chunks (English)


def f(x, nd=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def show(vi_title, en_title, header, rows, note=""):
    """Print a Vietnamese-titled table to the terminal and keep the English markdown version."""
    print(f"\n--- {vi_title}")
    print(pd.DataFrame(rows, columns=header).to_string(index=False))
    MD.append(f"\n#### {en_title}\n" + (f"\n{note}\n" if note else "") + "\n" + E.md_table(header, rows))


def qlabel(ts):
    return f"{ts.year}Q{(ts.month - 1) // 3 + 1}"


def score(ae, err, a):
    """MAE, signed bias and VN1 in percent of summed actual revenue."""
    mae, bias = ae / a * 100, err / a * 100
    return mae, bias, mae + abs(bias)


def star(n):
    return f"{n}*" if n < 3 else f"{n}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables-out")
    ap.add_argument("--json-out")
    args = ap.parse_args()
    res = {}

    P = E.Panel()
    c0 = P.client == 0
    print(f"Đã nạp bảng dài tới tuần {T - 1} (2023-01-02) và dự báo của {len(SELECTION)} gốc chọn lọc; không đọc xác nhận hay test cũ.")

    # ---------------------------------------------------------------- units and one real record
    long = pq.read_table(E.LONG, columns=["unique_id", "client", "warehouse", "product", "week", "sales", "price", "revenue", "is_flat_period"],
                         filters=[("week", "<=", E.CUTOFF)]).to_pandas()
    print("\n=== Đơn vị dữ liệu ===")
    print("Tệp nguồn raw/Phase 0 - Sales.csv: một dòng là một chuỗi (Client, Warehouse, Product) với một cột float64 cho mỗi tuần (số lượng bán).")
    print("Bảng dài clean/vn1_long.parquet: một dòng là một chuỗi trong một tuần.")
    print(long.dtypes.to_string())
    rec = long[(long["unique_id"] == "0_1_367") & (long["week"].isin([E.START, E.START + pd.Timedelta(weeks=120)]))]
    print("Bản ghi thật của Client 0:")
    print(rec.to_string(index=False))
    MD.append("\n### Units\n\nOne row of the source file is one series (Client, Warehouse, Product) with one float64 column per week.\n"
              "One row of `clean/vn1_long.parquet` is one series-week.\n\n"
              + E.md_table(["Column", "Dtype"], [[c, str(t)] for c, t in long.dtypes.items()])
              + "\n\nReal Client 0 records (weeks <= 130):\n\n"
              + E.md_table(list(rec.columns), [[str(v) for v in r] for r in rec.to_numpy()]))

    # ---------------------------------------------------------------- B, independent detector
    Qc = P.Q[c0]
    pos = Qc > 0
    nsell = pos.sum(axis=0)
    mult7 = ((Qc % 7 == 0) & pos).sum(axis=0)
    share = np.where(nsell > 0, mult7 / np.maximum(nsell, 1), 0.0)
    art = np.flatnonzero((nsell >= 50) & (share >= 0.5))
    B = int(art[-1]) + 1
    print(f"\n=== Ranh giới giai đoạn phẳng (dò độc lập, tuần <= 130) ===\nB = {B} ({P.dates[B].date()}); {len(art)} tuần bị xếp là nhân tạo, tuần cuối {art[-1]}; "
          f"tuần sạch {B}..{T - 1} = {T - B} tuần.")
    assert B == 112, B
    flat_sales = Qc[:, :B][pos[:, :B]]
    clean_sales = Qc[:, B:][pos[:, B:]]
    sh_flat, sh_clean = float((flat_sales % 7 == 0).mean()), float((clean_sales % 7 == 0).mean())
    print(f"Tỷ lệ ô dương là bội số của 7: giai đoạn phẳng {sh_flat:.3f}, giai đoạn sạch {sh_clean:.3f}.")
    res["B"], res["share_mult7_flat"], res["share_mult7_clean"] = B, sh_flat, sh_clean
    flatcol = {o: (np.arange(o, o + H) < B) for o in SELECTION}

    # ---------------------------------------------------------------- Q2 counting
    def cls(o):
        return "fully flat" if o + H - 1 < B else ("mixed" if o < B else "fully clean")

    def a_tot(o):
        m = P.V[o] & c0[:, None]
        return float(P.A[o][m].sum())

    rows, cnt = [], {}
    for name, org in SPLITS.items():
        for k in ("fully flat", "mixed", "fully clean"):
            sel = [o for o in org if cls(o) == k]
            sc = [o for o in sel if a_tot(o) > 0]
            cnt[(name, k)] = (sel, sc)
            rows.append([name, k, len(sel), ", ".join(map(str, sel)), len(sc)])
    show("Q2: số gốc theo loại cửa sổ mục tiêu", "Q2 Origins by target-window class (Client 0)",
         ["Protocol", "Class", "Origins", "List", "With positive scored Client 0 actual"], rows)
    clean_weeks = T - B
    n_blocks = clean_weeks // H
    scored_sel = [o for o in SELECTION if a_tot(o) > 0]
    fully_clean_sel = cnt[("selection", "fully clean")][0]
    res["q2"] = {"clean_weeks": clean_weeks, "blocks13": n_blocks, "scored_selection_origins": scored_sel, "fully_clean_selection": fully_clean_sel,
                 "scored_old_val": [o for o in OLD_VAL if a_tot(o) > 0]}
    print(f"Tuần sạch mục tiêu <= 130: {clean_weeks}; số khối 13 tuần không chồng lấn: {n_blocks}; gốc có doanh thu thực chấm điểm dương: {scored_sel}.")
    print(f"Gốc đầy đủ sạch (chọn lọc): {fully_clean_sel}; lịch sử sạch tối đa cho gốc 118: {118 - B} tuần.")

    # ---------------------------------------------------------------- OOS per origin
    def oos_origin(F, o):
        V = P.V[o] & c0[:, None]
        A_, err = P.A[o], F[o] - P.A[o]
        fl = flatcol[o][None, :]
        return {"o": o, "a": float(A_[V].sum()), "aeF": float(np.abs(err)[V & fl].sum()), "aeC": float(np.abs(err)[V & ~fl].sum()),
                "eF": float(err[V & fl].sum()), "eC": float(err[V & ~fl].sum()), "nF": int((V & fl).sum()), "nC": int((V & ~fl).sum())}

    models = {"blend": P.Fb, "GBM": P.Fg}
    oos = {m: {o: oos_origin(F, o) for o in SELECTION} for m, F in models.items()}
    rows, summ = [], {}
    for name, org in SPLITS.items():
        for m in models:
            rs = [oos[m][o] for o in org if oos[m][o]["a"] > 0]
            if not rs:
                rows.append([name, m, 0] + ["n/a"] * 9)
                continue
            allv = np.array([score(r["aeF"] + r["aeC"], r["eF"] + r["eC"], r["a"]) for r in rs])
            clean = np.array([score(r["aeC"], r["eC"], r["a"]) for r in rs])  # flat cells have zero actual, so a is the clean denominator
            fc_mae = np.mean([r["aeF"] / r["a"] * 100 for r in rs])
            fc_bias = np.mean([r["eF"] / r["a"] * 100 for r in rs])
            share_ae = sum(r["aeF"] for r in rs) / sum(r["aeF"] + r["aeC"] for r in rs)
            summ[(name, m)] = {"n": len(rs), "all": allv.mean(axis=0).tolist(), "clean": clean.mean(axis=0).tolist(), "flat_mae": fc_mae,
                               "flat_bias": fc_bias, "flat_share_ae": share_ae, "contam": float(np.mean(allv[:, 2] - clean[:, 2]))}
            rows.append([name, m, len(rs), *[f(v) for v in allv.mean(axis=0)], *[f(v) for v in clean.mean(axis=0)], f(fc_mae), f(fc_bias),
                         f"{share_ae * 100:.1f}%"])
    show("Q3: sai số ngoài mẫu của Client 0, mọi ô chấm điểm so với chỉ ô sạch", "Q3 Client 0 out-of-sample, all scored cells versus clean-target cells",
         ["Protocol", "Model", "Scored origins", "All MAE", "All bias", "All VN1", "Clean MAE", "Clean bias", "Clean VN1",
          "Flat contrib MAE (pts)", "Flat contrib bias (pts)", "Flat share of abs error"], rows,
         "Scored origins are those with positive scored Client 0 actual revenue.\nFlat contribution is forecast error on scored (not flagged) cells of flat target weeks, which have zero actual revenue, divided by the origin's scored actual revenue.")
    res["oos_summary"] = {f"{k[0]}|{k[1]}": v for k, v in summ.items()}

    # per-origin table (blend and GBM)
    rows = []
    for o in scored_sel:
        rb, rg = oos["blend"][o], oos["GBM"][o]
        ab = score(rb["aeF"] + rb["aeC"], rb["eF"] + rb["eC"], rb["a"])
        cb = score(rb["aeC"], rb["eC"], rb["a"])
        ag = score(rg["aeF"] + rg["aeC"], rg["eF"] + rg["eC"], rg["a"])
        rows.append([o, cls(o), int((~flatcol[o]).sum()), "yes" if o in OLD_VAL else "", f"{rb['a'] / 1e6:.2f}", f(ab[0]), f(ab[1]), f(ab[2]), f(cb[2]),
                     f(rb["aeF"] / rb["a"] * 100), f(ag[2]), f(rg["aeF"] / rg["a"] * 100)])
    show("Q3: từng gốc có điểm", "Q3 Per-origin Client 0 scores (selection origins with positive scored actual)",
         ["Origin", "Class", "Clean target weeks", "Old val", "Actual revenue (M)", "Blend MAE", "Blend bias", "Blend VN1", "Blend clean-only VN1",
          "Blend flat contrib MAE", "GBM VN1", "GBM flat contrib MAE"], rows)

    # fully clean origins only
    rows = []
    for name, org in SPLITS.items():
        fc = [o for o in org if cls(o) == "fully clean"]
        for m in models:
            rs = [oos[m][o] for o in fc if oos[m][o]["a"] > 0]
            if rs:
                sc = np.array([score(r["aeC"], r["eC"], r["a"]) for r in rs])
                rows.append([name, m, len(rs), ", ".join(str(r["o"]) for r in rs), *[f(v) for v in sc.mean(axis=0)]])
    show("Q3: chỉ các gốc đầy đủ sạch", "Q3 Fully clean origins only (all 13 target weeks >= 112)", ["Protocol", "Model", "Origins", "List", "MAE", "Bias", "VN1"], rows)

    # ---------------------------------------------------------------- flat level vs forecast (flagged cells)
    rows, lvl = [], {}
    for m, F in models.items():
        rr = []
        for o in SELECTION:
            fl = flatcol[o][None, :]
            msk = c0[:, None] & ~P.V[o] & fl
            act = float(P.A[o][msk].sum())
            if act > 0:
                rr.append((o, float(F[o][msk].sum()) / act, float((F[o][msk] > 0).mean()), int(msk.sum())))
        ratio = np.mean([r[1] for r in rr])
        lvl[m] = {"ratio": float(ratio), "pos_share": float(np.mean([r[2] for r in rr])), "n_origins": len(rr),
                  "verdict": "under-forecast" if ratio < TH["under"] else ("over-forecast" if ratio > TH["over"] else "close")}
        mixed = [r[1] for r in rr if cls(r[0]) == "mixed"]
        flatr = [r[1] for r in rr if cls(r[0]) == "fully flat"]
        rows.append([m, len(rr), f(ratio, 3), f(float(np.mean(flatr)) if flatr else None, 3), f(float(np.mean(mixed)) if mixed else None, 3),
                     f"{lvl[m]['pos_share'] * 100:.1f}%", lvl[m]["verdict"]])
    show("Q3: dự báo so với mức phẳng đã gán ở các ô bị gắn cờ", "Q3 Forecast versus imputed flat level on flagged cells (outside the scoring mask)",
         ["Model", "Origins with flagged flat cells", "Forecast / imputed actual (mean)", "Fully flat origins", "Mixed origins", "Flagged cells with forecast > 0", "Verdict"], rows,
         f"Share of flat-period positive sales cells that are multiples of 7: {sh_flat:.3f} (clean period {sh_clean:.3f}).")
    res["flat_level"] = lvl

    # ---------------------------------------------------------------- post-hoc descriptive: forecast level versus the last flat level
    L0 = float(P.R[c0][:, B - 8:B].sum() / 8)  # mean weekly imputed revenue of Client 0 in the last 8 flat weeks
    rows = []
    for o in scored_sel:
        V = P.V[o] & c0[:, None] & ~flatcol[o][None, :]
        nw = int((~flatcol[o]).sum())
        fb, fg, ac = P.Fb[o][V].sum() / nw, P.Fg[o][V].sum() / nw, P.A[o][V].sum() / nw
        rows.append([o, cls(o), nw, f(ac / L0, 3), f(fb / L0, 3), f(fg / L0, 3), f(fb / ac, 3)])
    show("Hậu nghiệm (mô tả): mức dự báo so với mức phẳng cuối", "Post-hoc descriptive: weekly forecast level on clean target weeks relative to the last flat level",
         ["Origin", "Class", "Clean target weeks", "Actual / flat level", "Blend / flat level", "GBM / flat level", "Blend / actual"], rows,
         f"Flat level is the mean weekly imputed Client 0 revenue of weeks {B - 8} to {B - 1} ({L0 / 1e6:.2f} M).\n"
         "This table is descriptive and post-hoc, it is not part of the pre-registered tests and changes no verdict.")

    # ---------------------------------------------------------------- quarterly OOS
    def quarter_cols(o):
        return np.array([qlabel(P.dates[w]) for w in range(o, o + H)])

    def quarterly(m, org):
        F = models[m]
        acc = {}
        for o in org:
            if oos[m][o]["a"] <= 0:
                continue
            qc, V = quarter_cols(o), P.V[o] & c0[:, None]
            for q in sorted(set(qc)):
                part = int((qc == q).sum()) < H
                for per, pm in (("clean", ~flatcol[o]), ("flat", flatcol[o])):
                    cm = (qc == q) & pm
                    if not cm.any():
                        continue
                    mk = V & cm[None, :]
                    A_, err = P.A[o][mk], (F[o] - P.A[o])[mk]
                    d = acc.setdefault((q, per), {"v": [], "n": 0, "part": 0})
                    if per == "clean":
                        a = A_.sum()
                        if a <= 0:
                            continue
                        d["v"].append(score(np.abs(err).sum(), err.sum(), a))
                    else:
                        d["v"].append((np.abs(err).sum() / oos[m][o]["a"] * 100, err.sum() / oos[m][o]["a"] * 100, np.nan))
                    d["n"] += 1
                    d["part"] += int(part)
        return acc

    rows = []
    for name, org in SPLITS.items():
        for m in models:
            acc = quarterly(m, org)
            for (q, per), d in sorted(acc.items()):
                v = np.array(d["v"])
                if per == "clean":
                    cell = f"{f(v[:, 0].mean())} / {f(v[:, 1].mean())} / {f(v[:, 2].mean())}"
                else:
                    cell = f"contrib {f(v[:, 0].mean())} / {f(v[:, 1].mean())} / n/a"
                rows.append([name, m, q, per, cell, f"{star(d['n'])} ({d['part']})"])
    show("Q3: theo quý đích và giai đoạn (MAE / bias / VN1; ô phẳng là đóng góp theo điểm)", "Q3 Client 0 out-of-sample by target quarter and period",
         ["Protocol", "Model", "Target quarter", "Period", "MAE / bias / VN1", "Origins (partial horizon)"], rows,
         "Clean cells: MAE, bias and VN1 on the cells of that quarter and period, averaged over origins.\n"
         "Flat cells carry zero scored actual revenue, so their row shows forecast mass as MAE and bias contribution in points of the origin's scored actual revenue.\n"
         "A star marks fewer than 3 origins.")

    # ---------------------------------------------------------------- in-sample (aggregates)
    IA = pd.read_parquet(PULLED / "insample_A.parquet")
    assert sorted(IA["o"].unique()) == list(SELECTION) and IA["t"].max() <= max(SELECTION) - H
    IA["tw"] = IA["t"] + IA["h"]
    IA["per"] = np.where(IA["tw"] < B, "flat", "clean")
    IA["q"] = [qlabel(P.dates[w]) for w in IA["tw"]]

    def is_units(d, keys):
        g = d.groupby(["o", "t"] + keys)[["n", "act", "ae", "err"]].sum().reset_index()
        g = g[g["act"] > 0]
        g["mae"], g["bias"] = g["ae"] / g["act"] * 100, g["err"] / g["act"] * 100
        g["vn1"] = g["mae"] + g["bias"].abs()
        return g

    def is_mean(g, org):
        g = g[g["o"].isin(org)]
        if g.empty:
            return None
        po = g.groupby("o")[["mae", "bias", "vn1"]].mean()
        return {"mae": float(po["mae"].mean()), "bias": float(po["bias"].mean()), "vn1": float(po["vn1"].mean()), "units": len(g), "fits": g["o"].nunique()}

    ISc = IA[IA["client"] == 0]
    rows, isr = [], {}
    for name, org in SPLITS.items():
        d = ISc[ISc["o"].isin(org)]
        r_all = is_mean(is_units(ISc, []), org)
        r_flat = is_mean(is_units(ISc[ISc["per"] == "flat"], []), org)
        r_clean = is_mean(is_units(ISc[ISc["per"] == "clean"], []), org)
        panel_all = is_mean(is_units(IA, []), org)
        ae_f, ae_c = d.loc[d["per"] == "flat", "ae"].sum(), d.loc[d["per"] == "clean", "ae"].sum()
        act_f, act_c = d.loc[d["per"] == "flat", "act"].sum(), d.loc[d["per"] == "clean", "act"].sum()
        n_f, n_c = int(d.loc[d["per"] == "flat", "n"].sum()), int(d.loc[d["per"] == "clean", "n"].sum())
        isr[name] = {"all": r_all, "flat": r_flat, "clean": r_clean, "panel": panel_all["vn1"], "flat_share_ae": float(ae_f / (ae_f + ae_c)),
                     "flat_share_act": float(act_f / (act_f + act_c)), "cells_flat": n_f, "cells_clean": n_c}
        print(f"\nKiểm tra tái lập ({name}): VN1 trong mẫu của Client 0 = {r_all['vn1']:.2f} (báo cáo {REPRO_IS[name]}); toàn bộ panel = {panel_all['vn1']:.2f} (báo cáo {PANEL_IS[name]}).")
        assert abs(r_all["vn1"] - REPRO_IS[name]) <= 0.1, (name, r_all["vn1"])
        for lab, r in (("all rows", r_all), ("flat-period rows", r_flat), ("clean-period rows", r_clean)):
            rows.append([name, lab, "n/a" if r is None else r["fits"], "n/a" if r is None else r["units"], f(r and r["mae"]), f(r and r["bias"]), f(r and r["vn1"])])
        rows.append([name, "pooled share of in-sample abs error / actual / cells in flat rows", "", "",
                     f"{isr[name]['flat_share_ae'] * 100:.1f}% / {isr[name]['flat_share_act'] * 100:.1f}% / {n_f / (n_f + n_c) * 100:.1f}%", "", ""])
    show("Q1: trong mẫu của Client 0 theo giai đoạn của tuần đích t+h", "Q1 Client 0 in-sample by period of the target week t+h (GBM refit at each origin)",
         ["Protocol", "Rows", "Fits o", "Units (o, t)", "MAE", "Bias", "VN1"], rows,
         "A unit is one (fit o, training origin t) with positive actual revenue in that period; VN1 is averaged over t then over fits.\n"
         "The all-rows line reproduces the underfit report (84.2 and 74.3).")
    res["insample"] = isr

    # in-sample by quarter and period
    rows = []
    for name, org in SPLITS.items():
        g = is_units(ISc[ISc["o"].isin(org)], ["q", "per"])
        for (q, per), x in g.groupby(["q", "per"]):
            po = x.groupby("o")[["mae", "bias", "vn1"]].mean()
            rows.append([name, q, per, f"{len(po)}" if len(po) >= 3 else f"{len(po)}*", len(x), f(po["mae"].mean()), f(po["bias"].mean()), f(po["vn1"].mean())])
    show("Q1: trong mẫu theo quý và giai đoạn", "Q1 Client 0 in-sample by target quarter and period",
         ["Protocol", "Target quarter", "Period", "Fits o", "Units", "MAE", "Bias", "VN1"], rows,
         "In-sample quarters assign the target week t+h to its calendar quarter; a star marks fewer than 3 fits.")

    # ---------------------------------------------------------------- weekly signed error and detectable shift
    wk_rows = []
    for w in range(B, T):
        num = den = 0.0
        for o in SELECTION:
            if o <= w < o + H:
                V = P.V[o][:, w - o] & c0
                den += P.A[o][V, w - o].sum()
                num += (P.Fb[o][V, w - o] - P.A[o][V, w - o]).sum()
        if den > 0:
            wk_rows.append((w, num / den * 100))
    ev = np.array([r[1] for r in wk_rows])
    se = ev.std(ddof=1) / np.sqrt(len(ev))
    mde = TH["z"] * se
    res["weekly"] = {"n_weeks": len(ev), "mean_bias": float(ev.mean()), "sd": float(ev.std(ddof=1)), "se": float(se), "mde": float(mde)}
    show("Q4: sai số có dấu theo tuần đích sạch của blend (gộp các gốc chọn lọc)", "Q4 Weekly signed error of the blend on clean target weeks (pooled over selection origins)",
         ["Weeks", "Mean bias (%)", "SD (%)", "SE (%)", "Min detectable shift (2.8 x SE, pts)", "Non-overlapping 13-week blocks"],
         [[len(ev), f(ev.mean()), f(ev.std(ddof=1)), f(se), f(mde), n_blocks]],
         "Weekly errors of adjacent weeks are positively correlated, so the true standard error is larger than shown (the detectable shift is optimistic).")

    # ---------------------------------------------------------------- mechanical verdict
    s_is, o_is = isr["selection"], isr["old validation"]
    cl = s_is["clean"]
    suff = cl is not None and cl["units"] >= TH["min_units"] and cl["fits"] >= TH["min_fits"]
    a_art = bool(s_is["flat_share_ae"] >= TH["flat_dom"] and cl is not None and cl["vn1"] <= s_is["panel"] + TH["is_margin"])
    a_gen = bool(suff and cl["vn1"] >= s_is["panel"] + TH["is_margin"] and cl["bias"] >= TH["is_bias"])
    sm = {m: summ.get(("selection", m)) for m in models}
    contam = {m: sm[m]["contam"] >= TH["contam"] for m in models}
    flat_share_oos = {m: sm[m]["flat_share_ae"] for m in models}
    clean_bias_gbm = sm["GBM"]["clean"][1]
    if a_art and (any(contam.values()) or any(v >= TH["flat_dom"] for v in flat_share_oos.values())):
        verdict = "(b) label artifact"
    elif a_gen and clean_bias_gbm >= TH["is_bias"] and not any(contam.values()):
        verdict = "(a) genuine underfit"
    else:
        verdict = "(c) inconclusive"
    valid_train = bool(mde <= TH["mde_max"] and n_blocks >= TH["min_blocks"])
    res["verdict"] = {"in_sample_evidence_sufficient": suff, "A_art": a_art, "A_gen": a_gen, "contamination_by_model": contam,
                      "oos_flat_share_ae": flat_share_oos, "gbm_clean_bias": clean_bias_gbm, "verdict": verdict, "validatable_on_train": valid_train}
    rows = [["In-sample clean evidence sufficient (>= 8 units, >= 3 fits)", str(suff)],
            ["A_art (flat rows >= 50% of IS abs error and clean IS VN1 <= panel + 10)", str(a_art)],
            ["A_gen (clean IS VN1 >= panel + 10 and clean IS bias >= +10)", str(a_gen)],
            ["OOS flat contamination (all minus clean VN1 >= 5), blend / GBM", f"{contam['blend']} ({f(sm['blend']['contam'])}) / {contam['GBM']} ({f(sm['GBM']['contam'])})"],
            ["OOS flat share of absolute error, blend / GBM", f"{flat_share_oos['blend'] * 100:.1f}% / {flat_share_oos['GBM'] * 100:.1f}%"],
            ["GBM clean-only OOS bias (selection)", f(clean_bias_gbm)],
            ["Mechanical verdict", verdict],
            ["Branch validatable on train (MDE <= 5 pts and >= 2 blocks)", f"{valid_train} (MDE {f(mde)}, blocks {n_blocks})"]]
    show("Q4: phán quyết cơ học theo ngưỡng đã đăng ký", "Q4 Mechanical verdict from the pre-registered rules", ["Test", "Result"], rows)

    if args.tables_out:
        Path(args.tables_out).write_text("\n".join(MD) + "\n", encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("\nHoàn tất: chỉ đọc, không huấn luyện, không đụng tới dữ liệu xác nhận hoặc test cũ.")


if __name__ == "__main__":
    main()
