"""Phase 1 read-only signal EDA (E1.1, E1.2, E1.3) on the 29 selection origins only.

Blind to holdout: the long table is truncated to weeks 0..130 right after loading, and only
selection-origin forecast files are opened. Tests and thresholds are pre-registered in
reports/2026-11-29_phase1_selection_only.md. Terminal text is Vietnamese.
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "results" / "goi_demo_VN1.zip"
PRED_DIR = ROOT / "kaggle_final_baseline" / "pulled" / "baseline_tron_nhom" / "du_bao"
OUT_DIR = ROOT / "reports" / "phase1_selection_only_2026-11-29"
GROUP_NAMES = ("smooth", "erratic", "intermittent", "lumpy", "new")
H = 13
# The 29 selection origins (hardcoded so no results file has to be opened).
SELECTION = [66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107,
             109, 111, 113, 115, 117, 118]
I5 = [66, 79, 92, 105, 118]       # independent-target subset (non-overlapping 13-week windows)
OLD_VAL = [79, 92, 105, 118]
T_MAX = max(SELECTION) + H        # weeks 0..130 only

# Pre-registered thresholds.
MIN_FINITE_ORIGINS = 20
MIN_CAUC_EFFECT, MIN_SPREAD_PP, MIN_SIGN_SHARE, MIN_I5_SAME = 0.03, 2.0, 0.70, 4
MIN_ABS_RHO, PERM_P = 0.40, 0.05
LEVEL_GAP_PP, LEVEL_WIN_ORIGINS = 1.0, 18
NEW_FAMILY = {"weeks_since_peak", "cycle_phase", "cycle_phase_regular", "sibling_jump4", "warehouse_breadth4"}


def score(pred, actual, valid):
    use = valid.astype(bool)
    den = float(np.where(use, actual, 0.0).sum())
    if den <= 0:
        return {"mae": np.nan, "bias": np.nan, "vn1": np.nan}
    err = np.where(use, pred - actual, 0.0)
    mae, bias = float(np.abs(err).sum() / den * 100), float(err.sum() / den * 100)
    return {"mae": mae, "bias": bias, "vn1": mae + abs(bias)}


def blend(saved, weights):
    parts = {"gbm": saved["gbm"].astype(np.float64), "C2": saved["chronos2"].astype(np.float64),
             "naive": saved["naive"].astype(np.float64), "tsb_a0.2": saved["tsb"].astype(np.float64)}
    pred = sum(float(w) * parts[k] for k, w in weights["chung"].items())
    for code, name in enumerate(GROUP_NAMES):
        use = saved["group"] == code
        cand = sum(float(w) * parts[k] for k, w in weights["theo_nhom"][name].items())
        pred[use] = cand[use]
    return pred


def auc(s, labels):
    pos, neg = labels.sum(), len(labels) - labels.sum()
    if pos == 0 or neg == 0 or np.nanstd(s) == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return float((r[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def conditional_auc(s, labels, strata):
    num = den = 0.0
    for k in np.unique(strata):
        m = strata == k
        a = auc(s[m], labels[m])
        if np.isfinite(a):
            w = labels[m].sum() * (~labels[m]).sum()
            num, den = num + a * w, den + w
    return num / den if den > 0 else np.nan


def tercile_spread(s, err, actual):
    ranks = pd.Series(s).rank(method="average")
    try:
        bins = pd.qcut(ranks, 3, labels=False, duplicates="drop").to_numpy()
    except ValueError:
        return np.nan
    tot = actual.sum()
    if np.isnan(bins).all() or np.nanmax(bins) < 1 or tot <= 0:
        return np.nan
    return float((err[bins == np.nanmax(bins)].sum() - err[bins == 0].sum()) / tot * 100)


def same_sign_share(x, ref_sign):
    x = x.dropna()
    return float((np.sign(x) == ref_sign).mean()) if len(x) else np.nan


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(PACKAGE) as archive:
        weights = json.loads(archive.read("VN1/mo_hinh/trong_so_tron.json"))
        long = pd.read_parquet(io.BytesIO(archive.read("VN1/clean/vn1_long.parquet")))
    # Leakage guard: identifiers and week grid first, then drop every row after week T_MAX-1 at once.
    ids = np.sort(long["unique_id"].unique())
    weeks_all = pd.DatetimeIndex(sorted(pd.to_datetime(long["week"].unique())))
    weeks = weeks_all[:T_MAX]
    long = long[pd.to_datetime(long["week"]) <= weeks[-1]]
    meta = long.groupby("unique_id", sort=True).agg(client=("client", "first"), warehouse=("warehouse", "first"),
                                                    product=("product", "first")).reindex(ids)
    client, wh, prod = meta["client"].to_numpy(), meta["warehouse"].to_numpy(), meta["product"].to_numpy()
    R = (long.pivot(index="unique_id", columns="week", values="revenue").reindex(index=ids, columns=weeks)
         .fillna(0.0).to_numpy(dtype=np.float64))
    flat = (long.pivot(index="unique_id", columns="week", values="is_flat_period").reindex(index=ids, columns=weeks)
            .fillna(False).to_numpy(dtype=bool))
    n_series, n_weeks = R.shape
    assert n_weeks == T_MAX and len(SELECTION) == 29

    csum = np.concatenate([np.zeros((n_series, 1)), np.cumsum(R, axis=1)], axis=1)
    trail13 = np.full_like(R, np.nan)
    trail13[:, 13:] = (csum[:, 13:-1] - csum[:, :-14]) / 13.0
    J = np.zeros_like(R, dtype=bool)
    J[:, 13:] = (R[:, 13:] > 0) & (R[:, 13:] >= 2.0 * trail13[:, 13:])
    peak_weeks = [np.flatnonzero(J[i]) for i in range(n_series)]

    all_mondays = pd.date_range(weeks[0] - pd.Timedelta(weeks=20), weeks[-1] + pd.Timedelta(weeks=20), freq="W-MON")
    q_size = pd.Series(all_mondays.to_period("Q").astype(str)).value_counts().to_dict()
    ext_weeks = pd.date_range(weeks[0], periods=n_weeks + H, freq="W-MON")

    scopes = {"WH177": (client == 18) & (wh == 177), "C18_exWH177": (client == 18) & (wh != 177), "C14": client == 14}
    prod_codes, prod_inv = np.unique(prod, return_inverse=True)
    wh_codes, wh_inv = np.unique(wh, return_inverse=True)

    origin_rows, cell_rows, q_rows, d_rows, wh_rows = [], [], [], [], []
    for o in SELECTION:
        with np.load(PRED_DIR / f"o{o}.npz") as saved:
            pred = blend(saved, weights)
            actual = saved["actual"].astype(np.float64)
            valid = saved["valid"].astype(bool)
        assert np.allclose(actual, R[:, o:o + H], atol=1e-2) and np.array_equal(valid, ~flat[:, o:o + H])
        hist = R[:, :o]
        m13, m52, m4 = hist[:, o - 13:].mean(1), hist[:, o - 52:].mean(1), hist[:, o - 4:].mean(1)
        med13 = np.median(hist[:, o - 13:], axis=1)
        scale = np.where(m13 > 0, m13, m52)
        levels = {"blend": pred, "median13": np.repeat(med13[:, None], H, 1), "mean13": np.repeat(m13[:, None], H, 1),
                  "mean52": np.repeat(m52[:, None], H, 1), "seasonal52": R[:, o - 52:o - 52 + H]}
        jump4 = J[:, o - 4:o].any(axis=1).astype(float)
        cnt = np.bincount(prod_inv, minlength=len(prod_codes)).astype(float)
        sj = np.bincount(prod_inv, weights=jump4, minlength=len(prod_codes))
        sibling = np.where(cnt[prod_inv] > 1, (sj[prod_inv] - jump4) / np.maximum(cnt[prod_inv] - 1, 1), np.nan)
        quarters = [str(ext_weeks[o + h].to_period("Q")) for h in range(H)]
        for sname, smask in scopes.items():
            rows = np.flatnonzero(smask)
            p, a, v = pred[rows], actual[rows], valid[rows]
            rec = {"origin": o, "scope": sname}
            for ln, lp in levels.items():
                rec.update({f"{ln}_{k}": x for k, x in score(lp[rows], a, v).items()})
            agg13, agg52, agg4 = m13[rows].sum(), m52[rows].sum(), m4[rows].sum()
            rec.update({
                "agg_trend_13_52": np.log((agg13 + 1) / (agg52 + 1)), "agg_mom_4_13": np.log((agg4 + 1) / (agg13 + 1)),
                "agg_lag1_ratio": np.log((hist[rows, o - 1].sum() + 1) / (agg13 + 1)),
                "agg_yoy_13": np.log((agg13 + 1) / (hist[rows, o - 65:o - 52].mean(axis=1).sum() + 1)),
                "active_ratio_13_vs_prev13": (hist[rows, o - 13:] > 0).any(1).sum() / max((hist[rows, o - 26:o - 13] > 0).any(1).sum(), 1),
                "breadth_jump4": float(jump4[rows].mean())})
            origin_rows.append(rec)
            for q in sorted(set(quarters)):
                hs = [h for h in range(H) if quarters[h] == q]
                for ln in ("blend", "median13", "mean13"):
                    sc = score(levels[ln][rows][:, hs], a[:, hs], v[:, hs])
                    q_rows.append({"scope": sname, "forecast": ln, "origin": o, "quarter": q, "weeks": len(hs),
                                   "partial": len(hs) < q_size.get(q, 13), **sc})
            jump_lbl = (a > 0) & (a >= 2.0 * m13[rows][:, None])
            sc_r = scale[rows]
            lp_idx = np.full(len(rows), -1)
            gap_med, gap_cv = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
            for j, i in enumerate(rows):
                pk = peak_weeks[i][peak_weeks[i] < o]
                if len(pk):
                    lp_idx[j] = pk[-1]
                if len(pk) >= 3:
                    g = np.diff(pk)
                    gap_med[j], gap_cv[j] = np.median(g), g.std() / g.mean()
            wsp = np.where(lp_idx[:, None] >= 0, o + np.arange(H)[None, :] - lp_idx[:, None], np.nan)
            phase = -np.abs(np.log(wsp / gap_med[:, None]))
            wh_b = np.bincount(wh_inv[rows], weights=jump4[rows], minlength=len(wh_codes)) / np.maximum(
                np.bincount(wh_inv[rows], minlength=len(wh_codes)), 1)

            def rep(x):
                return np.repeat(x[:, None], H, axis=1)

            safe = np.where(sc_r > 0, sc_r, 1)
            sig = {"weeks_since_peak": wsp, "cycle_phase": phase,
                   "cycle_phase_regular": np.where((gap_cv <= 0.5)[:, None], phase, np.nan),
                   "sibling_jump4": rep(sibling[rows]), "warehouse_breadth4": rep(wh_b[wh_inv[rows]]),
                   "ref_lag1_ratio": rep(np.where(sc_r > 0, hist[rows, o - 1] / safe, np.nan)),
                   "ref_trend_13_52": rep(np.log((m13[rows] + 0.1) / (m52[rows] + 0.1))),
                   "ref_peak_52w_ago": J[rows, o - 52:o - 52 + H].astype(float)}
            base = v & (sc_r[:, None] > 0)
            ratio_all = p / safe[:, None]
            for gname, g in sig.items():
                use = base & np.isfinite(g)
                if use.sum() < 30:
                    continue
                s_ = g[use]
                strata = pd.qcut(pd.Series(ratio_all[use]).rank(method="first"), 10, labels=False).to_numpy()
                cell_rows.append({"origin": o, "scope": sname, "signal": gname, "cells": int(use.sum()),
                                  "jump_rate": float(jump_lbl[use].mean()), "auc_jump": auc(s_, jump_lbl[use]),
                                  "cauc": conditional_auc(s_, jump_lbl[use], strata),
                                  "spread_pp": tercile_spread(s_, (p - a)[use], a[use])})
            err = np.where(v, p - a, 0.0)
            for hb, hs in (("H1", [0]), ("H2-3", [1, 2]), ("H4-9", list(range(3, 9))), ("H10-13", list(range(9, 13)))):
                e, aa = err[:, hs], np.where(v[:, hs], a[:, hs], 0)
                zero, jl = (aa == 0) & v[:, hs], jump_lbl[:, hs] & v[:, hs]
                d_rows.append({"origin": o, "scope": sname, "hbucket": hb, "abs_err": np.abs(e).sum(), "signed_err": e.sum(),
                               "actual": aa.sum(), "abs_err_zero_actual": np.abs(e[zero]).sum(),
                               "abs_err_jump": np.abs(e[jl]).sum(), "abs_err_other": np.abs(e[~zero & ~jl]).sum()})
            if sname == "C18_exWH177":
                for w in np.unique(wh[rows]):
                    wm = wh[rows] == w
                    wh_rows.append({"origin": o, "warehouse": int(w), "abs_err": np.abs(err[wm]).sum(),
                                    "signed_err": err[wm].sum(), "actual": np.where(v[wm], a[wm], 0).sum()})

    origin_df, cell_df, q_df = pd.DataFrame(origin_rows), pd.DataFrame(cell_rows), pd.DataFrame(q_rows)
    d_df, wh_df = pd.DataFrame(d_rows), pd.DataFrame(wh_rows)
    for nm, df in (("origin_metrics", origin_df), ("cell_signals", cell_df), ("quarter_raw", q_df)):
        df.to_csv(OUT_DIR / f"{nm}.csv", index=False)

    print("=" * 100)
    print("PHẠM VI DỮ LIỆU: chỉ 29 mốc selection (66 đến 118); bảng dài bị cắt ở tuần 0-130; không đọc mốc confirmation hay old test.")
    print("Đơn vị một dòng: file nguồn = một chuỗi (client, kho, sản phẩm) x một tuần; bảng cell_signals = một mốc x phạm vi x tín hiệu;")
    print("  .npz = một chuỗi x 13 tuần dự báo. Old_val (79, 92, 105, 118) nằm trong selection, không độc lập. I5 = mốc cách nhau 13 tuần.")
    print("\n" + "=" * 100)
    print("1) DỰ BÁO TRỘN so với dự báo mức (VN1 %, trung bình 29 mốc; bias % trong ngoặc; gap = VN1 trộn - VN1 mức, wins = số mốc mức tốt hơn)")
    lv_rows = []
    for sc, g in origin_df.groupby("scope"):
        r = {"scope": sc}
        for ln in ("blend", "median13", "mean13", "mean52", "seasonal52"):
            r[ln] = f"{g[f'{ln}_vn1'].mean():.2f} ({g[f'{ln}_bias'].mean():+.2f})"
            if ln != "blend":
                gap = g["blend_vn1"] - g[f"{ln}_vn1"]
                r[f"{ln}_gap"] = round(gap.mean(), 2)
                r[f"{ln}_wins"] = int((gap > 0).sum())
                r[f"{ln}_beats"] = bool(gap.mean() >= LEVEL_GAP_PP and (gap > 0).sum() >= LEVEL_WIN_ORIGINS)
        lv_rows.append(r)
    lv = pd.DataFrame(lv_rows)
    lv.to_csv(OUT_DIR / "level_forecasts.csv", index=False)
    print(lv.T.to_string(header=False))
    half = origin_df.assign(half=np.where(origin_df["origin"] <= SELECTION[13], "nua_dau_14_moc", "nua_sau_15_moc"))
    print("   Bias % của dự báo trộn theo nửa đầu / nửa sau:")
    print(half.groupby(["scope", "half"])["blend_bias"].mean().round(2).to_string())

    print("\n" + "=" * 100)
    print("2) KIỂM ĐỊNH TÍN HIỆU MỨC Ô (T1 = cAUC trong thập phân vị dự báo trộn, T2 = chênh lệch sai số có dấu tercile cao - thấp)")
    res = []
    for (sc, sg), g in cell_df.groupby(["scope", "signal"]):
        g = g.set_index("origin")
        ca, sp = g["cauc"].dropna(), g["spread_pp"].dropna()
        ca_m, sp_m = ca.mean(), sp.mean()
        ca_sign, sp_sign = np.sign(ca_m - 0.5), np.sign(sp_m)
        ca_i5, sp_i5 = (ca.reindex(I5).dropna() - 0.5), sp.reindex(I5).dropna()
        t1 = (len(ca) >= MIN_FINITE_ORIGINS and abs(ca_m - 0.5) >= MIN_CAUC_EFFECT
              and same_sign_share(ca - 0.5, ca_sign) >= MIN_SIGN_SHARE and len(ca_i5) >= 4
              and (np.sign(ca_i5) == ca_sign).sum() >= MIN_I5_SAME)
        t2 = (len(sp) >= MIN_FINITE_ORIGINS and abs(sp_m) >= MIN_SPREAD_PP and same_sign_share(sp, sp_sign) >= MIN_SIGN_SHARE
              and len(sp_i5) >= 4 and (np.sign(sp_i5) == sp_sign).sum() >= MIN_I5_SAME)
        coherent = ca_sign == -sp_sign and ca_sign != 0
        res.append({"scope": sc, "signal": sg, "new_family": sg in NEW_FAMILY, "origins_finite": len(ca),
                    "jump_rate": g["jump_rate"].mean(), "auc_raw": g["auc_jump"].mean(), "cauc": ca_m,
                    "cauc_sign_share": same_sign_share(ca - 0.5, ca_sign), "cauc_I5_same": int((np.sign(ca_i5) == ca_sign).sum()),
                    "cauc_oldval": ca.reindex(OLD_VAL).mean(), "spread_pp": sp_m,
                    "spread_sign_share": same_sign_share(sp, sp_sign), "spread_I5_same": int((np.sign(sp_i5) == sp_sign).sum()),
                    "spread_oldval": sp.reindex(OLD_VAL).mean(), "T1": bool(t1), "T2": bool(t2),
                    "coherent": bool(coherent), "beyond_blend": bool(t1 and t2 and coherent)})
    res = pd.DataFrame(res)
    res.to_csv(OUT_DIR / "signal_tests.csv", index=False)
    print(res.round(3).to_string(index=False))

    print("\n" + "=" * 100)
    print("3) TÍN HIỆU TỔNG HỢP MỨC MỐC so với Bias% của dự báo trộn (Spearman, hoán vị dịch vòng, hai nửa)")
    agg = ["agg_trend_13_52", "agg_mom_4_13", "agg_lag1_ratio", "agg_yoy_13", "active_ratio_13_vs_prev13", "breadth_jump4"]
    o_rows = []
    for sc in scopes:
        g = origin_df[origin_df.scope == sc].sort_values("origin")
        y = g["blend_bias"].to_numpy()
        for s_ in agg:
            x = g[s_].to_numpy()
            rho = spearmanr(x, y).statistic
            if not np.isfinite(rho):
                o_rows.append({"scope": sc, "signal": s_, "rho": np.nan, "perm_p": np.nan, "rho_half1": np.nan,
                               "rho_half2": np.nan, "pass": False})
                continue
            null = [spearmanr(np.roll(x, k), y).statistic for k in range(1, len(x))]
            p = (1 + sum(abs(n) >= abs(rho) for n in null)) / (1 + len(null))
            r1, r2 = spearmanr(x[:14], y[:14]).statistic, spearmanr(x[14:], y[14:]).statistic
            ok = abs(rho) >= MIN_ABS_RHO and p < PERM_P and np.sign(r1) == np.sign(r2) == np.sign(rho)
            o_rows.append({"scope": sc, "signal": s_, "rho": rho, "perm_p": p, "rho_half1": r1, "rho_half2": r2, "pass": bool(ok)})
    o_df = pd.DataFrame(o_rows)
    o_df.to_csv(OUT_DIR / "origin_level_tests.csv", index=False)
    print(o_df.round(3).to_string(index=False))

    print("\n" + "=" * 100)
    print("4) THEO QUÝ MỤC TIÊU: MAE và VN1 % (trọng số doanh thu thực, trong mốc x quý, rồi trung bình qua mốc)")
    qt = (q_df.groupby(["scope", "quarter", "forecast"]).agg(origins=("origin", "nunique"), partial=("partial", "sum"),
          mae=("mae", "mean"), vn1=("vn1", "mean")).reset_index())
    qt["flag_lt3"] = qt["origins"] < 3
    qt.to_csv(OUT_DIR / "quarter_summary.csv", index=False)
    pv = qt.pivot_table(index=["scope", "quarter", "origins", "partial", "flag_lt3"], columns="forecast",
                        values=["mae", "vn1"]).round(2)
    pv.columns = [f"{a}_{b}" for a, b in pv.columns]
    print(pv.reset_index().to_string(index=False))
    print("   partial = số mốc có quý bị cắt ngang chân trời (chỉ một phần tuần của quý); flag_lt3 = ít hơn 3 mốc.")

    print("\n" + "=" * 100)
    print("5) PHÂN RÃ SAI SỐ THEO NHÓM CHÂN TRỜI (% doanh thu thực của nhóm)")
    dd = d_df.groupby(["scope", "hbucket"]).sum(numeric_only=True).reset_index().drop(columns="origin")
    for c in ("abs_err", "signed_err", "abs_err_zero_actual", "abs_err_jump", "abs_err_other"):
        dd[c + "_pct"] = dd[c] / dd["actual"] * 100
    dd.to_csv(OUT_DIR / "error_decomposition.csv", index=False)
    print(dd[["scope", "hbucket", "abs_err_pct", "signed_err_pct", "abs_err_zero_actual_pct", "abs_err_jump_pct",
              "abs_err_other_pct"]].round(2).to_string(index=False))

    print("\n" + "=" * 100)
    print("6) CLIENT 18 NGOÀI WH177: tỷ trọng sai số theo kho (gộp 29 mốc)")
    ws = wh_df.groupby("warehouse").sum(numeric_only=True).reset_index().drop(columns="origin")
    ws["revenue_share"] = ws["actual"] / ws["actual"].sum() * 100
    ws["abs_err_share"] = ws["abs_err"] / ws["abs_err"].sum() * 100
    ws["mae_pct"] = ws["abs_err"] / ws["actual"] * 100
    ws["bias_pct"] = ws["signed_err"] / ws["actual"] * 100
    ws = ws.sort_values("abs_err_share", ascending=False)
    ws.to_csv(OUT_DIR / "c18_warehouse_error.csv", index=False)
    print(ws.head(8)[["warehouse", "revenue_share", "abs_err_share", "mae_pct", "bias_pct"]].round(2).to_string(index=False))

    print("\n" + "=" * 100)
    print("7) CHU KỲ ĐỈNH TRÊN LỊCH SỬ tuần 13-130 (đỉnh = doanh thu > 0 và >= 2 x trung bình 13 tuần trước)")
    buckets = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 8), (9, 13), (14, 26), (27, 999)]
    gap_rows, haz_rows, ac_rows = [], [], []
    for sc, smask in scopes.items():
        rows = np.flatnonzero(smask)
        Js = J[rows, 13:]
        started = np.cumsum(R[rows] > 0, axis=1)[:, 13:] > 0
        base_rate = Js[started].mean()
        last = np.full(len(rows), -10 ** 6)
        dist = np.zeros((len(rows), n_weeks - 13))
        for t in range(n_weeks):
            if t >= 13:
                dist[:, t - 13] = t - last
            last = np.where(J[rows, t], t, last)
        for lo, hi in buckets:
            m = started & (dist >= lo) & (dist <= hi)
            haz_rows.append({"scope": sc, "weeks_since_peak": f"{lo}-{hi}" if hi < 999 else f">{lo - 1}", "cells": int(m.sum()),
                             "lift": float(Js[m].mean() / base_rate) if m.sum() else np.nan})
        gm, gc = [], []
        for i in rows:
            pk = peak_weeks[i]
            if len(pk) >= 3:
                g = np.diff(pk)
                gm.append(np.median(g))
                gc.append(g.std() / g.mean())
        gc = np.array(gc)
        gap_rows.append({"scope": sc, "series": len(rows), "series_ge3_peaks": len(gc), "gap_p25": np.percentile(gm, 25) if gm else np.nan,
                         "gap_p50": np.median(gm) if gm else np.nan, "gap_p75": np.percentile(gm, 75) if gm else np.nan,
                         "gap_cv_median": np.median(gc) if len(gc) else np.nan,
                         "share_regular_cv_le_0.5": float((gc <= 0.5).mean()) if len(gc) else np.nan, "base_peak_rate": float(base_rate)})
        for k in (1, 2, 3, 4, 8, 13, 26, 52):
            s0 = 13 + k
            cur, prev, ok = J[rows, s0:], J[rows, s0 - k:n_weeks - k], started[:, s0 - 13:]
            ac_rows.append({"scope": sc, "lag": k, "lift": float(cur[ok & prev].mean() / base_rate) if (ok & prev).sum() else np.nan})
    gaps, haz, ac = pd.DataFrame(gap_rows), pd.DataFrame(haz_rows), pd.DataFrame(ac_rows)
    gaps.to_csv(OUT_DIR / "inter_peak_gaps.csv", index=False)
    haz.to_csv(OUT_DIR / "peak_hazard.csv", index=False)
    ac.to_csv(OUT_DIR / "jump_autocorrelation.csv", index=False)
    print(gaps.round(3).to_string(index=False))
    print("   Lift xác suất đỉnh theo số tuần kể từ đỉnh trước:")
    print(haz.pivot_table(index="weeks_since_peak", columns="scope", values="lift", sort=False).round(2).to_string())
    print("   Lift xác suất đỉnh khi tuần cách k tuần trước là đỉnh:")
    print(ac.pivot_table(index="lag", columns="scope", values="lift").round(2).to_string())

    print("\n" + "=" * 100)
    print("8) KẾT LUẬN CỔNG (theo ngưỡng đã đăng ký trước)")
    for sc in scopes:
        cell_pass = list(res[(res.scope == sc) & res.beyond_blend].signal)
        org_pass = list(o_df[(o_df.scope == sc) & o_df["pass"]].signal)
        new_pass = [s for s in cell_pass if s in NEW_FAMILY]
        print(f"  {sc}: tín hiệu mức ô đạt = {cell_pass or 'không'}; họ mới = {new_pass or 'không'}; tổng hợp mức mốc đạt = {org_pass or 'không'}")
    print("  E1.1 (WH177): 'dự báo được' nếu có bất kỳ tín hiệu đạt; ngược lại 'nhiễu ngoài mức' và mở E2.4.")
    print("  E1.2 (C18 ngoài WH177): mở E2.2 nếu có tín hiệu họ mới đạt.")
    print("  E1.3 (C14): mở E2.1 nếu có tín hiệu họ mới đạt; ngược lại mở E2.3.")
    print("\nĐã ghi CSV vào", OUT_DIR.relative_to(ROOT))


if __name__ == "__main__":
    main()
