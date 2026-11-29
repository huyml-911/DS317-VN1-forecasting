"""E9.0 read-only diagnostic: horizon x target-quarter cross tables, zero-cell breakdown, common-quantile (tau*) estimate and
stale training-row age, on selection (29 origins) and old validation (4 origins) only.

Run from the project root in Git Bash:
  .venv/Scripts/python.exe -I scripts/eda_e9_0_horizon_zero_diagnostic.py [--report reports/2026-11-30_e9_0_horizon_zero_diagnostic.md]

Leakage guard: the long table is the E7.1 bundle cut at week 130 (asserted), only the 29 selection forecast files are opened, and
confirmation (22 origins) and old-test (2023) labels, forecasts and errors never enter this script.
Pre-registration (questions, thresholds): reports/2026-11-30_e9_0_horizon_zero_diagnostic.md, sections 1 to 3.
With --report the script replaces everything from the marker line "## 5. Results" onward in that file with the English tables.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
PULLED = ROOT / "kaggle_e7_1" / "pulled"
H = 13
SELECT = (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107,
          109, 111, 113, 115, 117, 118)
OLD_VAL = (79, 92, 105, 118)
assert len(SELECT) == 29 and max(SELECT) + H - 1 == 130
TARGET = {"old_val": 58.12, "selection": 64.05}
GROUP_NAMES = ("smooth", "erratic", "intermittent", "lumpy", "new")
CLASS_NAMES = {0: "smooth", 1: "erratic", 2: "intermittent", 3: "lumpy", 4: "new", 6: "no price"}
BUCKETS = {"h1-3": list(range(0, 3)), "h4-6": list(range(3, 6)), "h7-9": list(range(6, 9)), "h10-13": list(range(9, 13))}
ALL_H = list(range(H))
TRAIN_MIN, TRAIN_STEP, MAX_ROWS = 30, 3, 1_200_000
MARKER = "## 5. Results"


# ------------------------------------------------------------------ data
def blend(group, gbm, c2, naive, tsb, weights):
    parts = {"gbm": gbm, "C2": c2, "naive": naive, "tsb_a0.2": tsb}
    result = sum(w * parts[k] for k, w in weights["chung"].items())
    for code, name in enumerate(GROUP_NAMES):
        take = group == code
        result[take] = sum(w * parts[k][take] for k, w in weights["theo_nhom"][name].items())
    return result


class Data:
    def __init__(self):
        meta = np.load(PULLED / "e7_1" / "meta.npz", allow_pickle=True)
        self.ids = meta["ids"].astype(str)
        self.client, self.wh = meta["client"], meta["wh_id"]
        self.rev = meta["revenue_le130"]
        self.weights = json.loads((PULLED / "e7_1" / "trong_so_tron.json").read_text(encoding="utf-8"))
        t = pq.read_table(PULLED / "e7_1_src" / "clean" / "vn1_long.parquet",
                          columns=["unique_id", "week", "sales", "revenue", "first_sale_week"]).to_pandas()
        assert t["week"].max() == pd.Timestamp("2023-01-02"), "long table must end at week 130"
        weeks = pd.DatetimeIndex(sorted(t["week"].unique()))
        assert len(weeks) == 131
        ids = np.sort(t["unique_id"].unique())
        assert np.array_equal(ids, self.ids)
        piv = lambda c: t.pivot(index="unique_id", columns="week", values=c).reindex(index=ids, columns=weeks)
        R = piv("revenue").fillna(0.0).to_numpy()
        Q = piv("sales").fillna(0.0).to_numpy()
        first = t.groupby("unique_id")["first_sale_week"].first().loc[ids]
        self.start = np.searchsorted(weeks.values, first.values)
        hist = np.arange(len(weeks))[None, :] >= self.start[:, None]
        self.R, self.Rh, self.Qh = R, np.where(hist, R, 0.0), np.where(hist, Q, 0.0)
        self.weeks = weeks
        self.dates = pd.date_range(weeks[0], periods=len(weeks) + H, freq="7D")
        self.N = len(ids)
        self.fc = {}
        for o in SELECT:
            with np.load(PULLED / "e7_1" / "du_bao" / f"o{o}.npz") as z:
                d = {k: z[k] for k in z.files}
            f_b = blend(d["group"], d["gbm_control"].astype(np.float64), d["c2"].astype(np.float64),
                        d["naive"].astype(np.float64), d["tsb"].astype(np.float64), self.weights)
            age = np.where(self.start < o, o - self.start, 0)
            m13, m52 = self.wmean(o, 13, age), self.wmean(o, 52, age)
            self.fc[o] = {"blend": f_b, "gbm": d["gbm_control"].astype(np.float64), "y": d["actual"].astype(np.float64),
                          "v": d["valid"], "g": d["group"], "s": np.where(m13 > 0, m13, m52)}
            assert np.allclose(self.fc[o]["y"], R[:, o:o + H].astype(np.float32), atol=1e-3), "saved actuals differ from the bounded table"
        self.qlab = {o: [f"{self.dates[o + j].year}Q{self.dates[o + j].quarter}" for j in range(H)] for o in SELECT}

    def wmean(self, o, w, age):
        return self.Rh[:, max(0, o - w):o].sum(axis=1) / np.maximum(np.minimum(w, age), 1)

    def modelled_idx(self, t):
        """Rebuild the GBM row index at training origin t (exists, positive scale, not dormant)."""
        exists = self.start < t
        age = np.where(exists, t - self.start, 0)
        nz = self.Qh[:, :t] > 0
        last = np.where(nz.any(axis=1), t - 1 - np.argmax(nz[:, ::-1], axis=1), -1)
        zero_run = np.where(exists, np.minimum(t - 1 - last, age), 0)
        dormant = exists & (age >= 26) & (zero_run >= 26)
        m13, m52 = self.wmean(t, 13, age), self.wmean(t, 52, age)
        s = np.where(m13 > 0, m13, m52)
        return np.flatnonzero(exists & (s > 0) & ~dormant)


# ------------------------------------------------------------------ metrics
class Metrics:
    """Per-origin column sums (absolute error, signed error, actual) for each model, scope and origin."""

    def __init__(self, D: Data, scopes: dict):
        self.D, self.scopes = D, scopes
        self.cs = {}
        for model in ("blend", "gbm"):
            for o in SELECT:
                p = D.fc[o]
                e = (p[model] - p["y"]) * p["v"]
                a = p["y"] * p["v"]
                for name, rows in scopes.items():
                    self.cs[(model, o, name)] = (np.abs(e[rows]).sum(axis=0), e[rows].sum(axis=0), a[rows].sum(axis=0))

    def slice(self, model, origins, scope, hcols, quarter=None):
        """Mean over origins of MAE%, bias%, VN1 of the slice; None when no origin contributes."""
        rows = []
        partial = 0
        for o in origins:
            cols = [j for j in hcols if quarter is None or self.D.qlab[o][j] == quarter]
            if not cols:
                continue
            ab, er, ac = (x[cols].sum() for x in self.cs[(model, o, scope)])
            if ac <= 0:
                continue
            rows.append((100 * ab / ac, 100 * er / ac))
            partial += len(cols) < len(hcols)
        if not rows:
            return None
        mae, bias = np.mean([r[0] for r in rows]), np.mean([r[1] for r in rows])
        return {"n": len(rows), "partial": partial, "mae": mae, "bias": bias, "vn1": float(np.mean([r[0] + abs(r[1]) for r in rows])),
                "neg_share": float(np.mean([r[1] < 0 for r in rows]))}


def md_table(header, rows, text_cols=1):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * text_cols + ["---:"] * (len(header) - text_cols)) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def cell(m):
    if m is None:
        return "-"
    return f"{m['vn1']:.1f} ({m['mae']:.1f}/{m['bias']:+.1f}) n={m['n']}{'*' if m['n'] < 3 else ''}{f' p{m['partial']}' if m['partial'] else ''}"


def quarters_of(origins, D):
    return sorted({q for o in origins for q in D.qlab[o]})


# ------------------------------------------------------------------ main analysis
def analyse(D: Data):
    out = {}
    md = []
    client, wh = D.client, D.wh
    rev_c = np.bincount(client, weights=D.rev, minlength=client.max() + 1)
    top = [int(c) for c in np.argsort(-rev_c)[:10]]
    scopes = {"Full": np.ones(D.N, bool), "Other 45 clients": client != 0, "Client 0 (labels not trusted)": client == 0,
              "Top 10 pooled": np.isin(client, top), "Client 18": client == 18, "Client 18 WH177": (client == 18) & (wh == 177),
              "Client 18 excl. WH177": (client == 18) & (wh != 177)}
    for c in sorted(set(top) | {14, 22, 30, 38}):
        scopes[f"Client {c}"] = client == c
    M = Metrics(D, scopes)
    sel, old = SELECT, OLD_VAL

    # ---- reproduction
    def full_vn1(origins, model="blend"):
        return float(np.mean([M.slice(model, [o], "Full", ALL_H)["vn1"] for o in origins]))
    repro = {"old_val": full_vn1(old), "selection": full_vn1(sel)}
    assert all(abs(repro[k] - TARGET[k]) < 0.006 for k in repro), f"control not reproduced: {repro}"
    out["repro"] = repro
    md.append("### 5.1 Control reproduction\n\n" + md_table(["Split", "Published", "Recomputed from saved forecasts"],
              [["Full VN1, old validation", "58.12", f"{repro['old_val']:.4f}"], ["Full VN1, selection", "64.05", f"{repro['selection']:.4f}"]]) +
              f"\n\nGBM component alone (same cells): full VN1 {full_vn1(old, 'gbm'):.2f} (old validation), {full_vn1(sel, 'gbm'):.2f} (selection).")
    out["top10"] = top

    # ---- Q1 horizon x quarter
    qs = quarters_of(sel, D)
    leg = "Cell format: slice VN1 (MAE/bias), n = origins, `*` = fewer than 3 origins, pK = K origins whose bucket crosses a quarter boundary. Slice VN1 is only comparable between slices."
    rows = []
    for scope in ("Full", "Client 18 WH177", "Client 18 excl. WH177"):
        for j in ALL_H:
            rows.append([scope, f"h{j + 1}"] + [cell(M.slice("blend", sel, scope, [j], q)) for q in qs])
    md.append("### 5.2 Horizon by target quarter, single horizons (blend, selection)\n\n" + leg + "\n\n" + md_table(["Scope", "h"] + qs, rows))
    bucket_rows = []
    for scope in ["Full", "Other 45 clients", "Top 10 pooled"] + [f"Client {c}" for c in top] + ["Client 18 WH177", "Client 18 excl. WH177"]:
        for b, cols in BUCKETS.items():
            bucket_rows.append([scope, b] + [cell(M.slice("blend", sel, scope, cols, q)) for q in qs])
    md.append("### 5.3 Horizon bucket by target quarter (blend, selection)\n\n" + leg + "\n\n" + md_table(["Scope", "Bucket"] + qs, bucket_rows))
    qo = quarters_of(old, D)
    rows = []
    for scope in ("Full", "Top 10 pooled", "Client 18 WH177", "Client 18 excl. WH177"):
        for b, cols in BUCKETS.items():
            rows.append([scope, b] + [cell(M.slice("blend", old, scope, cols, q)) for q in qo])
    md.append("### 5.4 Horizon bucket by target quarter (blend, old validation, 4 origins)\n\n" + leg + "\n\n" + md_table(["Scope", "Bucket"] + qo, rows))
    rows = [["GBM alone, Full", b] + [cell(M.slice("gbm", sel, "Full", cols, q)) for q in qs] for b, cols in BUCKETS.items()]
    md.append("### 5.5 Horizon bucket by target quarter (global GBM component alone, selection)\n\n" + leg + "\n\n" + md_table(["Scope", "Bucket"] + qs, rows))

    def q1_stats(origins, label):
        el, gq = [], {}
        for q in quarters_of(origins, D):
            a, b = M.slice("blend", origins, "Full", BUCKETS["h1-3"], q), M.slice("blend", origins, "Full", BUCKETS["h10-13"], q)
            if a and b and a["n"] >= 3 and b["n"] >= 3:
                gq[q] = b["vn1"] - a["vn1"]
        spread = {}
        for b, cols in BUCKETS.items():
            v = [m["vn1"] for q in quarters_of(origins, D) if (m := M.slice("blend", origins, "Full", cols, q)) and m["n"] >= 3]
            spread[b] = (max(v) - min(v), len(v)) if len(v) >= 2 else (None, len(v))
        g = list(gq.values())
        med_g = float(np.median(g)) if g else None
        sp = [s[0] for s in spread.values() if s[0] is not None]
        med_s = float(np.median(sp)) if sp else None
        return {"label": label, "gq": gq, "pos_share": float(np.mean([x > 0 for x in g])) if g else None, "median_gq": med_g,
                "spread": spread, "median_spread": med_s}
    q1 = q1_stats(sel, "all selection origins")
    q1b = q1_stats(tuple(o for o in sel if o >= 78), "origins 78 and later (robustness)")
    sep = bool(q1["gq"] and q1["pos_share"] >= 0.75 and q1["median_gq"] >= 3.0)
    dom = bool(q1["median_spread"] is not None and q1["median_gq"] is not None and q1["median_spread"] > 2 * abs(q1["median_gq"]))
    q1["horizon_separable"], q1["season_dominant"] = sep, dom
    out["q1"] = {"all": q1, "robust": q1b}
    rows = []
    for st in (q1, q1b):
        rows.append([st["label"], ", ".join(f"{q}: {v:+.1f}" for q, v in st["gq"].items()) or "none eligible",
                     "n/a" if st["pos_share"] is None else f"{100 * st['pos_share']:.0f}%", "n/a" if st["median_gq"] is None else f"{st['median_gq']:+.1f}",
                     ", ".join(f"{b}: {'n/a' if s[0] is None else f'{s[0]:.1f}'} ({s[1]} q)" for b, s in st["spread"].items()),
                     "n/a" if st["median_spread"] is None else f"{st['median_spread']:.1f}"])
    md.append("### 5.6 Q1 statistics (Full, blend)\n\nG_q = slice VN1 of h10-13 minus h1-3 within quarter q (cells with at least 3 origins); S_b = range of the slice VN1 of bucket b across eligible quarters.\n\n" +
              md_table(["Origins", "G_q per quarter", "G_q > 0 share", "Median G_q", "S_b per bucket", "Median S_b"], rows) +
              f"\n\nPre-registered verdict: horizon effect separable = {'yes' if sep else 'no'} (needs positive share at least 75 percent and median G_q at least 3.0); season effect dominant = {'yes' if dom else 'no'} (median S_b more than 2 times |median G_q|).")

    # ---- Q2 zero-cell partition
    def partition(origins, cols, scope_rows, quarter=None):
        names = ["not-launched", "dormant or zero-scale", "modelled actual-zero", "modelled lump", "modelled other"]
        acc = {n: [0.0, 0.0] for n in names}
        near = [0.0, 0.0]
        total = [0.0, 0.0]
        per = []
        z_mass = [0.0, 0.0]
        for o in origins:
            c = [j for j in cols if quarter is None or D.qlab[o][j] == quarter]
            if not c:
                continue
            p = D.fc[o]
            f, y, v, g, s = p["blend"][scope_rows][:, c], p["y"][scope_rows][:, c], p["v"][scope_rows][:, c], p["g"][scope_rows], p["s"][scope_rows][:, None]
            e = (f - y) * v
            act = (y * v).sum()
            if act <= 0:
                continue
            nl = (g == 7)[:, None] & v
            dm = ((g == 5) | ((g != 7) & (p["s"][scope_rows] <= 0)))[:, None] & v & ~nl
            mod = v & ~nl & ~dm
            az = mod & (y == 0)
            lump = mod & (y > 0) & (y >= 2 * s)
            oth = mod & ~az & ~lump
            row = {}
            for n, m in zip(names, (nl, dm, az, lump, oth)):
                row[n] = (np.abs(e[m]).sum() / act * 100, e[m].sum() / act * 100)
            nz = mod & (f < 0.05 * s)
            row["near-zero forecast overlay"] = (np.abs(e[nz]).sum() / act * 100, e[nz].sum() / act * 100)
            row["Total"] = (np.abs(e).sum() / act * 100, e.sum() / act * 100)
            big = az & (f >= 0.25 * s)
            z_mass[0] += np.abs(e[big]).sum()
            z_mass[1] += np.abs(e[az]).sum()
            per.append(row)
        if not per:
            return None
        res = {k: (float(np.mean([r[k][0] for r in per])), float(np.mean([r[k][1] for r in per]))) for k in per[0]}
        res["n"] = len(per)
        res["az_material_share"] = z_mass[0] / z_mass[1] if z_mass[1] > 0 else None
        return res

    def part_rows(res):
        tot = res["Total"][0]
        return [[k, f"{100 * v[0] / tot:.1f}%", f"{v[0]:.2f}", f"{v[1]:+.2f}"] for k, v in res.items() if isinstance(v, tuple)]
    zc = {}
    for label, origins in (("selection", sel), ("old validation", old)):
        for sname in ("Full", "Other 45 clients"):
            zc[(label, sname)] = partition(origins, ALL_H, scopes[sname])
    for (label, sname), res in zc.items():
        md.append(f"### 5.7 Zero-cell partition: {sname}, {label}\n\nShare of blend absolute error, contribution to MAE and to bias in pp of actual revenue (mean over origins; the five parts add up to Total; the overlay is a subset of the modelled parts).\n\n" +
                  md_table(["Part", "Share of abs error", "MAE contribution (pp)", "Bias contribution (pp)"], part_rows(res)) +
                  (f"\n\nShare of the modelled actual-zero absolute error that sits in cells with forecast at least 0.25 s: {100 * res['az_material_share']:.1f}%." if res["az_material_share"] is not None else ""))
    rows = []
    for b, cols in BUCKETS.items():
        for sname in ("selection", "old validation"):
            r = partition(sel if sname == "selection" else old, cols, scopes["Full"])
            if r:
                rows.append([b, sname] + [f"{100 * r[k][0] / r['Total'][0]:.1f}% / {r[k][1]:+.2f}" for k in ("not-launched", "modelled actual-zero", "modelled lump", "near-zero forecast overlay")])
    md.append("### 5.8 Zero-cell parts by horizon bucket (Full, blend)\n\nCell format: share of abs error / bias contribution in pp.\n\n" +
              md_table(["Bucket", "Split", "Not-launched", "Modelled actual-zero", "Modelled lump", "Near-zero forecast overlay"], rows))
    rows = []
    for q in qs:
        r = partition(sel, ALL_H, scopes["Full"], q)
        if r:
            rows.append([q, r["n"]] + [f"{100 * r[k][0] / r['Total'][0]:.1f}% / {r[k][1]:+.2f}" for k in ("not-launched", "modelled actual-zero", "modelled lump", "near-zero forecast overlay")])
    md.append("### 5.9 Zero-cell parts by target quarter (Full, blend, selection)\n\nCell format: share of abs error / bias contribution in pp; quarters with fewer than 3 origins are flagged in the n column of 5.3.\n\n" +
              md_table(["Quarter", "Origins", "Not-launched", "Modelled actual-zero", "Modelled lump", "Near-zero forecast overlay"], rows))
    # bucket x quarter for the three key parts (Full, selection)
    rows = []
    for b, cols in BUCKETS.items():
        row = [b]
        for q in qs:
            r = partition(sel, cols, scopes["Full"], q)
            row.append("-" if r is None else f"{100 * r['not-launched'][0] / r['Total'][0]:.0f}/{100 * r['modelled actual-zero'][0] / r['Total'][0]:.0f}/{100 * r['modelled lump'][0] / r['Total'][0]:.0f} (n={r['n']}{'*' if r['n'] < 3 else ''})")
        rows.append(row)
    md.append("### 5.10 Zero-cell parts by horizon bucket and target quarter (Full, blend, selection)\n\nCell format: share of abs error in percent for not-launched / modelled actual-zero / modelled lump.\n\n" + md_table(["Bucket"] + qs, rows))

    # Q2 checks
    chk = {}
    for label in ("selection", "old validation"):
        for sname in ("Full", "Other 45 clients"):
            r = zc[(label, sname)]
            tot = r["Total"][0]
            chk[(label, sname)] = {"az_share": r["modelled actual-zero"][0] / tot, "az_material": r["az_material_share"],
                                   "near_share": r["near-zero forecast overlay"][0] / tot, "nl_share": r["not-launched"][0] / tot, "nl_bias": r["not-launched"][1]}

    # E9.7 mechanism
    mech = []
    for o in sel:
        p = D.fc[o]
        R = D.R
        trail = R[:, o - 13:o].sum(axis=1)
        newmask = (D.start >= o - 13) & (D.start <= o - 1)
        cl_tr = np.bincount(client, weights=trail, minlength=client.max() + 1)
        cl_new = np.bincount(client, weights=np.where(newmask, trail, 0.0), minlength=client.max() + 1)
        a_c = np.minimum(np.divide(cl_new, cl_tr, out=np.zeros_like(cl_tr), where=cl_tr > 0), 0.5)
        act = (p["y"] * p["v"])
        nl_act = np.bincount(client, weights=np.where(p["g"] == 7, act.sum(axis=1), 0.0), minlength=client.max() + 1)
        cl_act = np.bincount(client, weights=act.sum(axis=1), minlength=client.max() + 1)
        cl_f = np.bincount(client, weights=(p["blend"] * p["v"]).sum(axis=1), minlength=client.max() + 1)
        for c in range(client.max() + 1):
            if c != 0 and cl_tr[c] > 0 and cl_act[c] > 0:
                mech.append((o, c, a_c[c], nl_act[c] / cl_act[c], a_c[c] * cl_f[c], nl_act[c]))
    mech = pd.DataFrame(mech, columns=["o", "client", "a_c", "nl_share", "implied", "realised"])
    rho = float(mech["a_c"].corr(mech["nl_share"], method="spearman"))
    pos = mech[mech["realised"] > 0]
    ratio_med = float(np.median(pos["implied"] / pos["realised"]))
    ratio_pool = float(pos["implied"].sum() / pos["realised"].sum())
    out["e97_mech"] = {"spearman": rho, "median_ratio": ratio_med, "pooled_ratio": ratio_pool, "pairs": len(mech), "pairs_realised_pos": len(pos)}
    md.append("### 5.11 E9.7 mechanism check (selection, Clients other than 0)\n\n" + md_table(["Statistic", "Value"],
              [["(origin, client) pairs", len(mech)], ["Spearman(a_c, realised not-launched revenue share)", f"{rho:.3f}"],
               ["Pairs with realised not-launched revenue above 0", len(pos)], ["Median ratio implied allowance / realised", f"{ratio_med:.2f}"],
               ["Pooled ratio implied allowance / realised", f"{ratio_pool:.2f}"]]))

    # ---- Q3 tau*
    sel_set = list(sel)

    def tau_stats(scope, cols):
        rows_ = scopes[scope]
        f_all, y_all, f_pos, y_pos = [], [], [], []
        for o in sel_set:
            p = D.fc[o]
            f, y, v = p["blend"][rows_][:, cols], p["y"][rows_][:, cols], p["v"][rows_][:, cols]
            f_all.append((f * v).sum())
            y_all.append((y * v).sum())
            m = v & (f > 0)
            f_pos.append(f[m])
            y_pos.append(y[m])
        c = sum(y_all) / sum(f_all)
        fp, yp = np.concatenate(f_pos), np.concatenate(y_pos)
        before, after, neg = [], [], []
        for o in sel_set:
            p = D.fc[o]
            f, y, v = p["blend"][rows_][:, cols], p["y"][rows_][:, cols], p["v"][rows_][:, cols]
            act = (y * v).sum()
            if act <= 0:
                continue
            for lst, k in ((before, 1.0), (after, c)):
                e = (k * f - y) * v
                lst.append(100 * np.abs(e).sum() / act + abs(100 * e.sum() / act))
            neg.append(((f - y) * v).sum() < 0)
        return {"c": c, "tau_mean": float(np.mean(yp <= fp)), "tau_star": float(np.mean(yp <= c * fp)), "cells": len(fp),
                "vn1_before": float(np.mean(before)), "vn1_after": float(np.mean(after)), "neg_share": float(np.mean(neg))}
    tau_rows, tau = [], {}
    for scope in ("Full", "Other 45 clients", "Top 10 pooled", "Client 18", "Client 14", "Client 22", "Client 30", "Client 38", "Client 0 (labels not trusted)"):
        for lab, cols in [("all h", ALL_H)] + list(BUCKETS.items()):
            r = tau_stats(scope, cols)
            tau[(scope, lab)] = r
            tau_rows.append([scope, lab, r["cells"], f"{r['c']:.3f}", f"{r['tau_mean']:.3f}", f"{r['tau_star']:.3f}", f"{r['vn1_before']:.2f}", f"{r['vn1_after']:.2f}", f"{100 * r['neg_share']:.0f}%"])
    md.append("### 5.12 Common-quantile estimate tau* by scope and horizon bucket (selection, diagnostic only)\n\nc = total actual over total forecast, tau_mean = share of forecast-bearing cells with actual at most the forecast, tau* = the same for c times the forecast. VN1 columns are slice VN1 before and after multiplying by c (in-sample scalar ceiling, not a deployable gain). Last column: share of origins with negative bias.\n\n" +
              md_table(["Scope", "Horizons", "Forecast-bearing cells", "c", "tau_mean", "tau*", "VN1 before", "VN1 with c", "Origins with bias < 0"], tau_rows))
    rows, cs = [], []
    for j in ALL_H:
        r = tau_stats("Full", [j])
        cs.append(r["c"])
        rows.append([f"h{j + 1}", f"{r['c']:.3f}", f"{r['tau_mean']:.3f}", f"{r['tau_star']:.3f}", f"{r['vn1_before']:.2f}", f"{r['vn1_after']:.2f}"])
    ceil = []
    for o in sel:
        p = D.fc[o]
        e = (p["blend"] * np.array(cs)[None, :] - p["y"]) * p["v"]
        act = (p["y"] * p["v"]).sum()
        ceil.append(100 * np.abs(e).sum() / act + abs(100 * e.sum() / act))
    out["tau_h_ceiling"] = float(np.mean(ceil))
    md.append("### 5.13 tau* per single horizon (Full, selection)\n\n" + md_table(["h", "c", "tau_mean", "tau*", "Slice VN1 before", "Slice VN1 with c"], rows) +
              f"\n\nHorizon-specific scalar applied to all 13 horizons: 13-week full VN1 {out['tau_h_ceiling']:.2f} against the control {repro['selection']:.2f} (in-sample on selection, an upper bound for any scalar).")
    # demand classes
    rows, cls = [], {}
    tot_abs = 0.0
    abs_by = {}
    cnt0, cnt = {}, {}
    for o in sel:
        p = D.fc[o]
        e = np.abs(p["blend"] - p["y"]) * p["v"]
        tot_abs += e.sum()
        for code in range(8):
            r = p["g"] == code
            abs_by[code] = abs_by.get(code, 0.0) + e[r].sum()
        for code in CLASS_NAMES:
            m = (p["g"] == code)[:, None] & p["v"] & (p["blend"] > 0)
            cnt[code] = cnt.get(code, 0) + int(m.sum())
            cnt0[code] = cnt0.get(code, 0) + int((m & (p["y"] == 0)).sum())
    for code, nm in CLASS_NAMES.items():
        pi0 = cnt0[code] / max(cnt[code], 1)
        cls[code] = {"pi0": pi0, "err_share": abs_by[code] / tot_abs}
        rows.append([nm, cnt[code], f"{pi0:.3f}", f"{100 * abs_by[code] / tot_abs:.1f}%"])
    tau_full = tau[("Full", "all h")]["tau_star"]
    meet = [c for c, v in cls.items() if v["pi0"] >= tau_full]
    meet_share = sum(cls[c]["err_share"] for c in meet)
    out["q3"] = {"tau_full": tau_full, "classes_meeting": [CLASS_NAMES[c] for c in meet], "meet_error_share": meet_share}
    md.append("### 5.14 Zero-actual share by demand class (selection, blend)\n\npi0 = share of forecast-bearing modelled cells with actual revenue 0.\n\n" +
              md_table(["Class", "Forecast-bearing cells", "pi0", "Share of selection abs error"], rows) +
              f"\n\nFull tau* = {tau_full:.3f}; classes with pi0 at least tau*: {', '.join(CLASS_NAMES[c] for c in meet) or 'none'}, carrying {100 * meet_share:.1f}% of absolute error.")

    # ---- Q4 stale rows
    grid = list(range(TRAIN_MIN, max(SELECT), TRAIN_STEP))
    chk_ok, chk_n = 0, 0
    for t in grid:
        f = PULLED / "e7_1" / "cache" / f"idx_{t}.npy"
        if f.exists():
            chk_n += 1
            chk_ok += int(np.array_equal(np.load(f), D.modelled_idx(t)))
    n_idx = {t: len(D.modelled_idx(t)) for t in grid}
    age_rows = []
    for j in ALL_H:
        h = j + 1
        cf, ct, ff, ft = [], [], [], []
        for o in sel:
            t0 = max(t for t in grid if t <= o - H)
            t1 = max(t for t in grid if t <= o - h)
            cf.append(o - t0)
            ct.append(o - (t0 + h - 1))
            ff.append(o - t1)
            ft.append(o - (t1 + h - 1))
        age_rows.append([f"h{h}", f"{np.mean(cf):.1f} ({min(cf)}-{max(cf)})", f"{np.mean(ct):.1f}", f"{np.mean(ff):.1f} ({min(ff)}-{max(ff)})", f"{np.mean(ft):.1f}"])
    extra = []
    for o in sel:
        base_rows = sum(n_idx[t] * H for t in grid if t <= o - H)
        add = sum(n_idx[t] * (o - t) for t in grid if o - H < t <= o - 1)
        frac = min(1.0, MAX_ROWS / base_rows)
        frac2 = min(1.0, MAX_ROWS / (base_rows + add))
        extra.append((o, base_rows, add, frac, frac2))
    rows = [[o, f"{b:,}", f"{a:,}", f"{100 * a / b:.1f}%", f"{100 * (a * f2) / MAX_ROWS:.1f}%" if f2 < 1 else "all kept"] for o, b, a, f1, f2 in extra]
    out["stale"] = {"idx_check": f"{chk_ok}/{chk_n}", "mean_extra_pct": float(np.mean([a / b for _, b, a, _, _ in extra]))}
    b16 = M.slice("blend", sel, "Full", BUCKETS["h1-3"] + BUCKETS["h4-6"])
    b16_late = M.slice("blend", tuple(o for o in sel if o >= 78), "Full", BUCKETS["h1-3"] + BUCKETS["h4-6"])
    out["q4"] = {"bias_h16": b16["bias"], "neg_share": b16["neg_share"], "bias_h16_from78": b16_late["bias"], "neg_share_from78": b16_late["neg_share"]}
    md.append("### 5.15 Stale training rows (selection origins)\n\nFeature age = origin minus the origin of the newest training example; target age = origin minus its target week. Cells show the mean (min-max) over the 29 origins. Control rule: grid origins at most o - 13; E9.1 rule: grid origins t at most o - 1 with t + h - 1 at most o - 1.\n\n" +
              md_table(["h", "Control feature age", "Control target age", "E9.1 feature age", "E9.1 target age"], age_rows) +
              f"\n\nRebuilt model row index matches the cached E7.1 index on {chk_ok} of {chk_n} cached training origins.\n\n" +
              md_table(["Origin", "Control rows before cap", "E9.1 extra rows before cap", "Extra / control", "Extra rows as share of the 1.2M cap after capping"], rows) +
              f"\n\nBlend bias at h1-6 (Full, selection): {b16['bias']:+.2f} pp on average, negative at {100 * b16['neg_share']:.0f}% of origins.\n\nDescriptive extra (not part of the verdict): using only origins 78 and later, the h1-6 bias is {b16_late['bias']:+.2f} pp on average, negative at {100 * b16_late['neg_share']:.0f}% of origins.")

    # ---- verdicts
    def passed(x):
        return "pass" if x else "fail"
    both = lambda f: all(f(chk[(s, "Full")]) for s in ("selection", "old validation"))
    e92 = {"a zero-actual error share at least 10% (both splits)": both(lambda c: c["az_share"] >= 0.10),
           "b at least 40% of that error at forecast at least 0.25 s (both splits)": both(lambda c: c["az_material"] is not None and c["az_material"] >= 0.40),
           "c near-zero forecast cells carry at least 1% of abs error (both splits)": both(lambda c: c["near_share"] >= 0.01)}
    e97 = {"a not-launched cells carry at least 5% of abs error (both splits)": both(lambda c: c["nl_share"] >= 0.05),
           "b not-launched bias contribution at most -1.0 pp (both splits)": both(lambda c: c["nl_bias"] <= -1.0),
           "c Spearman at least 0.5 and median ratio between 0.5 and 2": bool(rho >= 0.5 and 0.5 <= ratio_med <= 2.0)}
    e96 = {"a zero-actual error share at least 10% (both splits)": e92["a zero-actual error share at least 10% (both splits)"],
           "b Full tau* at least 0.55": bool(tau_full >= 0.55),
           "c a demand class with pi0 at least Full tau* carrying at least 5% of abs error": bool(meet and meet_share >= 0.05)}
    redundant = abs(tau_full - 0.5) <= 0.05
    q4ok = bool(b16["bias"] < 0 and b16["neg_share"] >= 0.60)
    out["verdict"] = {"E9.2": {k: bool(v) for k, v in e92.items()}, "E9.6": {k: bool(v) for k, v in e96.items()}, "E9.7": {k: bool(v) for k, v in e97.items()},
                      "E9.6 redundant with scalar": bool(redundant), "E9.1 mechanism plausible (Q4)": q4ok}
    rows = [[exp, k, passed(v)] for exp, d in (("E9.2", e92), ("E9.6", e96), ("E9.7", e97)) for k, v in d.items()]
    rows.append(["E9.6", "tau* within 0.05 of 0.50 (redundancy rule; pass here means redundant)", passed(redundant)])
    rows.append(["E9.1", "Q4: h1-6 bias negative on average and at 60% of origins or more", passed(q4ok)])
    md.append("### 5.16 Pre-registered threshold checks (Full scope, blend)\n\n" + md_table(["Experiment", "Check", "Result"], rows, text_cols=2) +
              "\n\nRobustness on Other 45 clients (not part of the verdict): " + "; ".join(
                  f"{s}: zero-actual share {100 * chk[(s, 'Other 45 clients')]['az_share']:.1f}%, material share {100 * (chk[(s, 'Other 45 clients')]['az_material'] or 0):.1f}%, near-zero share {100 * chk[(s, 'Other 45 clients')]['near_share']:.1f}%, not-launched share {100 * chk[(s, 'Other 45 clients')]['nl_share']:.1f}% and bias {chk[(s, 'Other 45 clients')]['nl_bias']:+.2f} pp"
                  for s in ("selection", "old validation")) + ".")
    out["chk"] = {f"{a}|{b}": v for (a, b), v in chk.items()}
    return out, "\n\n".join(md)


def terminal(D: Data, out):
    sys.stdout.reconfigure(encoding="utf-8")
    o = 100
    j = int(np.flatnonzero(D.ids == "18_177_10125")[0]) if "18_177_10125" in D.ids else 0
    p = D.fc[o]
    print("Đơn vị dữ liệu: một dòng trong mảng dự báo là một chuỗi (client_kho_sản phẩm), mỗi cột là một tầm h = 1..13 từ mốc o.")
    print("Các cột: ids (chuỗi ký tự), client/wh_id/product (int), group (uint8: 0-4 nhóm nhu cầu, 5 ngủ đông, 6 không giá, 7 chưa ra mắt),")
    print("         gbm_control, c2, naive, tsb (float32, doanh thu dự báo), actual (float32, doanh thu thực), valid (bool, ô được chấm điểm).")
    print(f"Một bản ghi thật: chuỗi {D.ids[j]}, mốc {o}, h=1 (tuần {D.dates[o].date()}): dự báo trộn {p['blend'][j, 0]:.2f}, GBM {p['gbm'][j, 0]:.2f}, thực tế {p['y'][j, 0]:.2f}, hợp lệ {bool(p['v'][j, 0])}, nhóm {int(p['g'][j])}")
    print(f"\nTái lập bản đối chứng: kiểm tra cũ {out['repro']['old_val']:.4f} (58.12), chọn mốc {out['repro']['selection']:.4f} (64.05)")
    q1 = out["q1"]["all"]
    print("\nQ1 - hiệu ứng tầm dự báo so với hiệu ứng quý:")
    print("  G_q (h10-13 trừ h1-3) theo quý:", {q: round(v, 1) for q, v in q1["gq"].items()})
    print(f"  tỷ lệ G_q>0: {q1['pos_share']}, trung vị G_q: {q1['median_gq']}, trung vị S_b: {q1['median_spread']}")
    print(f"  tầm dự báo tách được: {'có' if q1['horizon_separable'] else 'không'}; hiệu ứng mùa vụ chiếm ưu thế: {'có' if q1['season_dominant'] else 'không'}")
    print("\nQ2/Q3/Q4 - kiểm tra ngưỡng đã đăng ký:")
    for exp, d in out["verdict"].items():
        print(f"  {exp}: {d}")
    print(f"\ntau* (Full, mọi h) = {out['q3']['tau_full']:.3f}; lớp nhu cầu có pi0 >= tau*: {out['q3']['classes_meeting']} ({100 * out['q3']['meet_error_share']:.1f}% sai số tuyệt đối)")
    print(f"Hệ số theo từng h áp dụng cho mọi tầm: VN1 đầy đủ {out['tau_h_ceiling']:.2f} so với đối chứng {out['repro']['selection']:.2f} (chỉ là cận trên trong mẫu)")
    print(f"E9.7: Spearman {out['e97_mech']['spearman']:.3f}, tỷ lệ trung vị {out['e97_mech']['median_ratio']:.2f}, tỷ lệ gộp {out['e97_mech']['pooled_ratio']:.2f}")
    print(f"Chỉ số dòng huấn luyện dựng lại khớp bộ nhớ đệm: {out['stale']['idx_check']}; dòng thêm trung bình của E9.1 = {100 * out['stale']['mean_extra_pct']:.1f}% so với đối chứng")
    print(f"Lệch h1-6 (Full, chọn mốc) = {out['q4']['bias_h16']:+.2f} pp, âm ở {100 * out['q4']['neg_share']:.0f}% số mốc")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    a = ap.parse_args()
    D = Data()
    out, md = analyse(D)
    terminal(D, out)
    if a.report is not None:
        text = a.report.read_text(encoding="utf-8")
        head, _, rest = text.partition(MARKER)
        tail = rest[rest.index("\n## 6. "):] if "\n## 6. " in rest else ""      # keep the hand-written conclusions
        a.report.write_text(head.rstrip("\n") + "\n\n" + MARKER + "\n\n" + md + "\n" + tail, encoding="utf-8")
        print(f"\nĐã ghi các bảng kết quả vào {a.report}")
    if a.json_out is not None:
        a.json_out.write_text(json.dumps(out, indent=1, default=lambda x: x if not isinstance(x, np.generic) else x.item()), encoding="utf-8")


if __name__ == "__main__":
    main()
