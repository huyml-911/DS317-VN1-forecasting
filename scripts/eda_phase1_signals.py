"""Phase 1 read-only signal EDA (E1.1 WH177, E1.2 Client 18 non-WH177, E1.3 Client 14).

Reads the synchronized saved group-blend forecasts and the clean long table.
Trains nothing and writes only new CSV summaries under reports/phase1_signal_eda_2026-11-29/.
Terminal explanations are printed in Vietnamese.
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
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "results" / "goi_demo_VN1.zip"
PRED_DIR = ROOT / "kaggle_final_baseline" / "pulled" / "baseline_tron_nhom" / "du_bao"
BASELINE_RESULTS = ROOT / "kaggle_final_baseline" / "pulled" / "baseline_tron_nhom" / "results.json"
OUT_DIR = ROOT / "reports" / "phase1_signal_eda_2026-11-29"
GROUP_NAMES = ("smooth", "erratic", "intermittent", "lumpy", "new")
H = 13

# Predeclared decision thresholds (fixed before the first run).
MIN_ABS_AUC_EFFECT = 0.05      # |mean AUC - 0.5| on selection origins
MIN_ABS_RHO = 0.05             # |mean Spearman(signal, normalized residual)| on selection origins
MIN_SIGN_SHARE_SEL = 0.70      # share of selection origins with the same sign as the mean
MIN_SIGN_COUNT_OLDVAL = 3      # of 4 old-validation origins with the same sign
ORIGIN_LEVEL_P = 0.05          # Spearman p-value across selection origins for aggregate signals
# Beyond-blend tests (added after the first run showed the normalized-residual Spearman is dominated by
# the skew of mean forecasts; thresholds fixed before the second run).
MIN_ABS_COND_AUC_EFFECT = 0.03  # |mean AUC - 0.5| within blend-forecast deciles
MIN_ABS_SPREAD_PP = 2.0         # |top-minus-bottom tercile signed-error contribution| in pp of scope revenue

# Signals that do not exist in the GBM feature set (scripts/07_forecast_v2.py in the package).
NEW_FAMILY = {"cycle_phase", "cycle_phase_regular", "weeks_since_peak", "sibling_jump4", "warehouse_breadth4"}


def score(pred, actual, valid):
    use = valid.astype(bool)
    den = float(np.where(use, actual, 0.0).sum())
    if den <= 0:
        return {"mae": np.nan, "bias": np.nan, "vn1": np.nan}
    err = np.where(use, pred - actual, 0.0)
    mae = float(np.abs(err).sum() / den * 100.0)
    bias = float(err.sum() / den * 100.0)
    return {"mae": mae, "bias": bias, "vn1": mae + abs(bias)}


def blend(saved, weights):
    parts = {"gbm": saved["gbm"].astype(np.float64), "C2": saved["chronos2"].astype(np.float64),
             "naive": saved["naive"].astype(np.float64), "tsb_a0.2": saved["tsb"].astype(np.float64)}
    pred = sum(float(w) * parts[k] for k, w in weights["chung"].items())
    group = saved["group"]
    for code, name in enumerate(GROUP_NAMES):
        use = group == code
        cand = sum(float(w) * parts[k] for k, w in weights["theo_nhom"][name].items())
        pred[use] = cand[use]
    return pred


def auc(score_values, labels):
    """Rank-based AUC; NaN when one class is empty or the score is constant."""
    pos = labels.sum()
    neg = len(labels) - pos
    if pos == 0 or neg == 0 or np.nanstd(score_values) == 0:
        return np.nan
    ranks = pd.Series(score_values).rank().to_numpy()
    return float((ranks[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def conditional_auc(score_values, labels, strata):
    """Pair-weighted mean AUC inside strata of the blend forecast; isolates information beyond the blend."""
    num, den = 0.0, 0.0
    for s in np.unique(strata):
        m = strata == s
        a = auc(score_values[m], labels[m])
        if np.isfinite(a):
            w = labels[m].sum() * (~labels[m]).sum()
            num += a * w
            den += w
    return num / den if den > 0 else np.nan


def tercile_spread(score_values, err, actual):
    """Signed-error contribution (pp of revenue) of the top signal tercile minus the bottom tercile."""
    ranks = pd.Series(score_values).rank(method="average")
    try:
        bins = pd.qcut(ranks, 3, labels=False, duplicates="drop").to_numpy()
    except ValueError:
        return np.nan
    if np.nanmax(bins) < 1:
        return np.nan
    tot = actual.sum()
    if tot <= 0:
        return np.nan
    top, bot = bins == np.nanmax(bins), bins == 0
    return float((err[top].sum() - err[bot].sum()) / tot * 100.0)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(PACKAGE) as archive:
        weights = json.loads(archive.read("VN1/mo_hinh/trong_so_tron.json"))
        long = pd.read_parquet(io.BytesIO(archive.read("VN1/clean/vn1_long.parquet")))
    origins_cfg = json.loads(BASELINE_RESULTS.read_text(encoding="utf-8"))["origins"]
    partitions = {"old_val": origins_cfg["old_val"], "old_test": origins_cfg["old_test"],
                  "new_selection": origins_cfg["new_selection"], "new_confirmation": origins_cfg["new_confirmation"]}
    saved_origins = sorted(int(p.stem[1:]) for p in PRED_DIR.glob("o*.npz"))
    assert [len(partitions[k]) for k in partitions] == [4, 4, 29, 22] and len(saved_origins) == 57

    weeks = pd.DatetimeIndex(sorted(pd.to_datetime(long["week"].unique())))
    ids = np.sort(long["unique_id"].unique())
    meta = long.groupby("unique_id", sort=True).agg(client=("client", "first"), warehouse=("warehouse", "first"),
                                                    product=("product", "first")).reindex(ids)
    client = meta["client"].to_numpy()
    wh = meta["warehouse"].to_numpy()
    prod = meta["product"].to_numpy()
    R = (long.pivot(index="unique_id", columns="week", values="revenue")
         .reindex(index=ids, columns=weeks).fillna(0.0).to_numpy(dtype=np.float64))
    flat = (long.pivot(index="unique_id", columns="week", values="is_flat_period")
            .reindex(index=ids, columns=weeks).fillna(False).to_numpy(dtype=bool))
    n_series, n_weeks = R.shape

    # Rolling peak indicator: revenue > 0 and at least 2x the mean of the 13 preceding weeks.
    csum = np.concatenate([np.zeros((n_series, 1)), np.cumsum(R, axis=1)], axis=1)
    trail13 = np.full_like(R, np.nan)
    trail13[:, 13:] = (csum[:, 13:-1] - csum[:, :-14]) / 13.0
    J = np.zeros_like(R, dtype=bool)
    J[:, 13:] = (R[:, 13:] > 0) & (R[:, 13:] >= 2.0 * trail13[:, 13:])
    peak_weeks = [np.flatnonzero(J[i]) for i in range(n_series)]

    # Calendar quarter sizes, used to count partial-horizon origins.
    all_mondays = pd.date_range(weeks[0] - pd.Timedelta(weeks=20), weeks[-1] + pd.Timedelta(weeks=20), freq="W-MON")
    q_size = pd.Series(all_mondays.to_period("Q").astype(str)).value_counts().to_dict()
    ext_weeks = pd.date_range(weeks[0], periods=n_weeks + H, freq="W-MON")

    scopes = {
        "WH177": (client == 18) & (wh == 177),
        "C18_exWH177": (client == 18) & (wh != 177),
        "C18_all": client == 18,
        "C14": client == 14,
    }
    full_scope = np.ones(n_series, dtype=bool)

    # Product siblings: other series of the same product (all clients).
    prod_codes, prod_inv = np.unique(prod, return_inverse=True)
    wh_codes, wh_inv = np.unique(wh, return_inverse=True)

    cell_rows, origin_rows, quarter_rows, decomp_rows, wh_rows = [], [], [], [], []
    full_check = {}
    for o in saved_origins:
        with np.load(PRED_DIR / f"o{o}.npz") as saved:
            pred = blend(saved, weights)
            actual = saved["actual"].astype(np.float64)
            valid = saved["valid"].astype(bool)
            dgroup = saved["group"].astype(int)
        assert np.allclose(actual, R[:, o:o + H], atol=1e-2) and np.array_equal(valid, ~flat[:, o:o + H])
        full_check[o] = score(pred, actual, valid)["vn1"]
        hist = R[:, :o]
        m13 = hist[:, o - 13:].mean(axis=1)
        m52 = hist[:, o - 52:].mean(axis=1)
        med13 = np.median(hist[:, o - 13:], axis=1)
        m4 = hist[:, o - 4:].mean(axis=1)
        scale = np.where(m13 > 0, m13, m52)
        levels = {"blend": pred, "median13": np.repeat(med13[:, None], H, axis=1),
                  "mean13": np.repeat(m13[:, None], H, axis=1), "mean52": np.repeat(m52[:, None], H, axis=1),
                  "seasonal52": R[:, o - 52:o - 52 + H]}
        jump4 = J[:, o - 4:o].any(axis=1).astype(float)
        sib_cnt = np.bincount(prod_inv, minlength=len(prod_codes)).astype(float)
        sib_jump = np.bincount(prod_inv, weights=jump4, minlength=len(prod_codes))
        sibling_jump4 = np.where(sib_cnt[prod_inv] > 1, (sib_jump[prod_inv] - jump4) / np.maximum(sib_cnt[prod_inv] - 1, 1), np.nan)
        protos = [k for k, v in partitions.items() if o in v]
        quarters = [str(ext_weeks[o + h].to_period("Q")) for h in range(H)]

        for sname, smask in scopes.items():
            rows = np.flatnonzero(smask)
            p, a, v = pred[rows], actual[rows], valid[rows]
            # Per-scope origin metrics, level forecasts, and aggregate pre-origin signals.
            rec = {"origin": o, "origin_date": str(weeks[o].date()), "scope": sname}
            for lname, lp in levels.items():
                sc = score(lp[rows], a, v)
                rec.update({f"{lname}_{k}": sc[k] for k in sc})
            h1 = score(p[:, :1], a[:, :1], v[:, :1])
            rec.update({"blend_h1_mae": h1["mae"], "blend_h1_bias": h1["bias"], "blend_h1_vn1": h1["vn1"]})
            agg13, agg52, agg4 = m13[rows].sum(), m52[rows].sum(), m4[rows].sum()
            agg_last = hist[rows, o - 1].sum()
            agg_ly = hist[rows, o - 65:o - 52].mean(axis=1).sum()
            act_now = (hist[rows, o - 13:] > 0).any(axis=1).sum()
            act_prev = (hist[rows, o - 26:o - 13] > 0).any(axis=1).sum()
            rev13 = hist[rows, o - 13:].sum(axis=1)
            rec.update({
                "agg_trend_13_52": np.log((agg13 + 1) / (agg52 + 1)),
                "agg_mom_4_13": np.log((agg4 + 1) / (agg13 + 1)),
                "agg_lag1_ratio": np.log((agg_last + 1) / (agg13 + 1)),
                "agg_yoy_13": np.log((agg13 + 1) / (agg_ly + 1)),
                "active_ratio_13_vs_prev13": act_now / max(act_prev, 1),
                "breadth_jump4": float(jump4[rows].mean()),
                "smooth_revenue_share13": float(rev13[dgroup[rows] == 0].sum() / max(rev13.sum(), 1e-9)),
                "lumpy_intermittent_share13": float(rev13[np.isin(dgroup[rows], [2, 3])].sum() / max(rev13.sum(), 1e-9)),
                "n_series": len(rows), "revenue": float(np.where(v, a, 0).sum()),
            })
            for pr in protos:
                origin_rows.append({"partition": pr, **rec})

            # Quarterly metrics per level forecast.
            for q in sorted(set(quarters)):
                hs = [h for h in range(H) if quarters[h] == q]
                for lname in ("blend", "median13", "seasonal52"):
                    sc = score(levels[lname][rows][:, hs], a[:, hs], v[:, hs])
                    for pr in protos:
                        quarter_rows.append({"partition": pr, "scope": sname, "forecast": lname, "origin": o,
                                             "quarter": q, "weeks_covered": len(hs),
                                             "partial": len(hs) < q_size.get(q, 13), **sc})

            if sname == "C18_all":
                continue
            # Cell-level signals.
            jump_lbl = (a > 0) & (a >= 2.0 * m13[rows][:, None])
            resid = np.where(scale[rows][:, None] > 0, (a - p) / np.where(scale[rows] > 0, scale[rows], 1)[:, None], np.nan)
            lp_idx = np.full(len(rows), -1)
            gap_med = np.full(len(rows), np.nan)
            gap_cv = np.full(len(rows), np.nan)
            for j, i in enumerate(rows):
                pk = peak_weeks[i]
                pk = pk[pk < o]
                if len(pk):
                    lp_idx[j] = pk[-1]
                if len(pk) >= 3:
                    g = np.diff(pk)
                    gap_med[j] = np.median(g)
                    gap_cv[j] = g.std() / g.mean()
            hh = np.arange(H)[None, :]
            wsp = np.where(lp_idx[:, None] >= 0, o + hh - lp_idx[:, None], np.nan)
            phase = -np.abs(np.log(wsp / gap_med[:, None]))
            wh_b = np.bincount(wh_inv[rows], weights=jump4[rows], minlength=len(wh_codes)) / np.maximum(
                np.bincount(wh_inv[rows], minlength=len(wh_codes)), 1)
            sig = {
                "cycle_phase": phase,
                "cycle_phase_regular": np.where((gap_cv <= 0.5)[:, None], phase, np.nan),
                "weeks_since_peak": wsp,
                "sibling_jump4": np.repeat(sibling_jump4[rows][:, None], H, axis=1),
                "warehouse_breadth4": np.repeat(wh_b[wh_inv[rows]][:, None], H, axis=1),
                "ref_lag1_ratio": np.repeat(np.where(scale[rows] > 0, hist[rows, o - 1] / np.where(scale[rows] > 0, scale[rows], 1), np.nan)[:, None], H, axis=1),
                "ref_trend_13_52": np.repeat(np.log((m13[rows] + 0.1) / (m52[rows] + 0.1))[:, None], H, axis=1),
                "ref_peak_52w_ago": J[rows, o - 52:o - 52 + H].astype(float),
            }
            base = v & (scale[rows][:, None] > 0)
            for gname, gmask in sig.items():
                use = base & np.isfinite(gmask)
                if use.sum() < 30:
                    continue
                s_ = gmask[use]
                rec_c = {"origin": o, "scope": sname, "signal": gname, "cells": int(use.sum()),
                         "coverage": float(use.sum() / max(base.sum(), 1)), "jump_rate": float(jump_lbl[use].mean()),
                         "auc_jump": auc(s_, jump_lbl[use])}
                rho = spearmanr(s_, resid[use]).statistic if np.nanstd(s_) > 0 else np.nan
                rec_c["rho_resid"] = float(rho) if rho is not None else np.nan
                ratio = np.where(scale[rows][:, None] > 0, p / np.where(scale[rows] > 0, scale[rows], 1)[:, None], 0)[use]
                strata = pd.qcut(pd.Series(ratio).rank(method="first"), 10, labels=False).to_numpy()
                rec_c["cond_auc_jump"] = conditional_auc(s_, jump_lbl[use], strata)
                rec_c["tercile_spread_pp"] = tercile_spread(s_, (p - a)[use], a[use])
                for pr in protos:
                    cell_rows.append({"partition": pr, **rec_c})

            # Error decomposition by horizon bucket and cell type.
            err = np.where(v, p - a, 0.0)
            den = float(np.where(v, a, 0).sum())
            for hb, hs in (("H1", [0]), ("H2-3", [1, 2]), ("H4-9", list(range(3, 9))), ("H10-13", list(range(9, 13)))):
                e = err[:, hs]
                aa = np.where(v[:, hs], a[:, hs], 0)
                jl = jump_lbl[:, hs] & v[:, hs]
                zero = (aa == 0) & v[:, hs]
                drec = {"origin": o, "scope": sname, "hbucket": hb, "den_all_h": den,
                        "abs_err": float(np.abs(e).sum()), "signed_err": float(e.sum()), "actual": float(aa.sum()),
                        "abs_err_zero_actual": float(np.abs(e[zero]).sum()),
                        "abs_err_jump": float(np.abs(e[jl]).sum()),
                        "under_err_jump": float(-e[jl & (e < 0)].sum()),
                        "abs_err_other": float(np.abs(e[~zero & ~jl]).sum()),
                        "jump_actual": float(aa[jl].sum())}
                for pr in protos:
                    decomp_rows.append({"partition": pr, **drec})
            if sname == "C18_exWH177":
                for w in np.unique(wh[rows]):
                    wm = wh[rows] == w
                    for pr in protos:
                        wh_rows.append({"partition": pr, "origin": o, "warehouse": int(w),
                                        "abs_err": float(np.abs(err[wm]).sum()), "signed_err": float(err[wm].sum()),
                                        "actual": float(np.where(v[wm], a[wm], 0).sum()),
                                        "abs_err_h10_13": float(np.abs(err[wm][:, 9:]).sum()),
                                        "actual_h10_13": float(np.where(v[wm][:, 9:], a[wm][:, 9:], 0).sum()),
                                        "signed_err_h10_13": float(err[wm][:, 9:].sum())})

    origin_df = pd.DataFrame(origin_rows)
    cell_df = pd.DataFrame(cell_rows)
    quarter_df = pd.DataFrame(quarter_rows)
    decomp_df = pd.DataFrame(decomp_rows)
    wh_df = pd.DataFrame(wh_rows)
    for name, df in (("origin_metrics", origin_df), ("cell_signals", cell_df), ("quarter_metrics", quarter_df),
                     ("error_decomposition", decomp_df), ("c18_warehouse_error", wh_df)):
        df.to_csv(OUT_DIR / f"{name}.csv", index=False)

    order = list(partitions)
    print("=" * 100)
    print("KIỂM TRA TÁI LẬP: VN1 toàn bộ (trung bình theo mốc) từ dự báo trộn nhóm đã lưu")
    for pr in order:
        print(f"  {pr:17s} {np.mean([full_check[o] for o in partitions[pr]]):6.2f}%  ({len(partitions[pr])} mốc)")
    print("  Mốc tham chiếu: old_test 52.14%, new_confirmation 50.47%.")
    print("Đơn vị một dòng: file nguồn = một chuỗi (client, kho, sản phẩm) x một tuần; bảng dài cell_signals = "
          "một mốc x phạm vi x tín hiệu; bảng dự báo .npz = một chuỗi x 13 tuần dự báo.")
    print("Lưu ý: old_val (79, 92, 105, 118) nằm trong 29 mốc selection, nên 'lặp lại trên old_val' không độc lập.")

    # 1) Level forecasts versus blend, per scope and partition.
    print("\n" + "=" * 100)
    print("1) SO SÁNH DỰ BÁO TRỘN VỚI DỰ BÁO MỨC TRƯỚC MỐC (VN1 %, trung bình theo mốc; bias % trong ngoặc)")
    lv = []
    for (sc, pr), g in origin_df.groupby(["scope", "partition"]):
        r = {"scope": sc, "partition": pr, "origins": len(g)}
        for lname in ("blend", "median13", "mean13", "mean52", "seasonal52"):
            r[lname] = f"{g[f'{lname}_vn1'].mean():.2f} ({g[f'{lname}_bias'].mean():+.2f})"
        lv.append(r)
    lv = pd.DataFrame(lv)
    lv["partition"] = pd.Categorical(lv["partition"], order)
    lv = lv.sort_values(["scope", "partition"])
    lv.to_csv(OUT_DIR / "level_forecasts_summary.csv", index=False)
    print(lv.to_string(index=False))

    # 2) Cell-level signal tests.
    print("\n" + "=" * 100)
    print("2) KIỂM ĐỊNH TÍN HIỆU MỨC Ô (chuỗi x tuần): AUC bước nhảy và Spearman với phần dư chuẩn hoá của dự báo trộn")
    print("   Bước nhảy = doanh thu thực > 0 và >= 2 x trung bình 13 tuần trước mốc. Phần dư = (thực - dự báo) / mức chuỗi.")
    summ = []
    for (sc, sg), g in cell_df.groupby(["scope", "signal"]):
        r = {"scope": sc, "signal": sg, "new_family": sg in NEW_FAMILY}
        for pr in order:
            gg = g[g["partition"] == pr]
            ae = gg["auc_jump"] - 0.5
            rh = gg["rho_resid"]
            r[f"{pr}_auc"] = gg["auc_jump"].mean()
            r[f"{pr}_auc_sign"] = float((np.sign(ae) == np.sign(ae.mean())).mean()) if len(ae.dropna()) else np.nan
            r[f"{pr}_auc_n_same"] = int((np.sign(ae) == np.sign(ae.mean())).sum())
            r[f"{pr}_rho"] = rh.mean()
            r[f"{pr}_rho_sign"] = float((np.sign(rh) == np.sign(rh.mean())).mean()) if len(rh.dropna()) else np.nan
            r[f"{pr}_rho_n_same"] = int((np.sign(rh) == np.sign(rh.mean())).sum())
            ca = gg["cond_auc_jump"] - 0.5
            r[f"{pr}_cauc"] = gg["cond_auc_jump"].mean()
            r[f"{pr}_cauc_sign"] = float((np.sign(ca) == np.sign(ca.mean())).mean()) if len(ca.dropna()) else np.nan
            r[f"{pr}_cauc_n_same"] = int((np.sign(ca) == np.sign(ca.mean())).sum())
            sp = gg["tercile_spread_pp"]
            r[f"{pr}_spread"] = sp.mean()
            r[f"{pr}_spread_sign"] = float((np.sign(sp) == np.sign(sp.mean())).mean()) if len(sp.dropna()) else np.nan
            r[f"{pr}_spread_n_same"] = int((np.sign(sp) == np.sign(sp.mean())).sum())
            r[f"{pr}_coverage"] = gg["coverage"].mean()
            r[f"{pr}_jump_rate"] = gg["jump_rate"].mean()
        sel_auc = abs(r["new_selection_auc"] - 0.5) >= MIN_ABS_AUC_EFFECT and r["new_selection_auc_sign"] >= MIN_SIGN_SHARE_SEL
        rep_auc = (np.sign(r["old_val_auc"] - 0.5) == np.sign(r["new_selection_auc"] - 0.5)) and \
            ((np.sign(g[g.partition == "old_val"]["auc_jump"] - 0.5) == np.sign(r["new_selection_auc"] - 0.5)).sum() >= MIN_SIGN_COUNT_OLDVAL)
        sel_rho = abs(r["new_selection_rho"]) >= MIN_ABS_RHO and r["new_selection_rho_sign"] >= MIN_SIGN_SHARE_SEL
        rep_rho = (np.sign(r["old_val_rho"]) == np.sign(r["new_selection_rho"])) and \
            ((np.sign(g[g.partition == "old_val"]["rho_resid"]) == np.sign(r["new_selection_rho"])).sum() >= MIN_SIGN_COUNT_OLDVAL)
        ov = g[g.partition == "old_val"]
        sel_ca = abs(r["new_selection_cauc"] - 0.5) >= MIN_ABS_COND_AUC_EFFECT and r["new_selection_cauc_sign"] >= MIN_SIGN_SHARE_SEL
        rep_ca = (np.sign(ov["cond_auc_jump"] - 0.5) == np.sign(r["new_selection_cauc"] - 0.5)).sum() >= MIN_SIGN_COUNT_OLDVAL
        sel_sp = abs(r["new_selection_spread"]) >= MIN_ABS_SPREAD_PP and r["new_selection_spread_sign"] >= MIN_SIGN_SHARE_SEL
        rep_sp = (np.sign(ov["tercile_spread_pp"]) == np.sign(r["new_selection_spread"])).sum() >= MIN_SIGN_COUNT_OLDVAL
        r["pass_cond_auc"] = bool(sel_ca and rep_ca)
        r["pass_spread"] = bool(sel_sp and rep_sp)
        r["pass_beyond_blend_v2"] = bool(sel_ca and rep_ca and sel_sp and rep_sp)
        r["holdouts_same_spread_sign"] = bool(np.sign(r["old_test_spread"]) == np.sign(r["new_selection_spread"]) ==
                                              np.sign(r["new_confirmation_spread"]))
        r["pass_jump_rank"] = bool(sel_auc and rep_auc)
        r["pass_resid_rho_v1"] = bool(sel_rho and rep_rho)
        r["holdouts_same_rho_sign"] = bool(np.sign(r["old_test_rho"]) == np.sign(r["new_selection_rho"]) ==
                                           np.sign(r["new_confirmation_rho"]))
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT_DIR / "signal_test_summary.csv", index=False)
    show = summ[["scope", "signal", "new_family", "new_selection_coverage", "new_selection_jump_rate",
                 "new_selection_auc", "new_selection_auc_sign", "old_val_auc", "old_val_auc_n_same",
                 "old_test_auc", "new_confirmation_auc", "pass_jump_rank"]].copy()
    show.columns = ["phạm vi", "tín hiệu", "mới?", "phủ_sel", "tỷ lệ nhảy", "AUC_sel", "cùng dấu_sel", "AUC_oldval",
                    "n cùng dấu/4", "AUC_oldtest", "AUC_conf", "đạt xếp hạng"]
    print("   2a) AUC thô (tín hiệu có xếp hạng được tuần nhảy không):")
    print(show.round(3).to_string(index=False))
    show = summ[["scope", "signal", "new_selection_cauc", "new_selection_cauc_sign", "old_val_cauc", "old_val_cauc_n_same",
                 "old_test_cauc", "new_confirmation_cauc", "new_selection_spread", "new_selection_spread_sign",
                 "old_val_spread", "old_val_spread_n_same", "old_test_spread", "new_confirmation_spread",
                 "pass_cond_auc", "pass_spread", "pass_beyond_blend_v2", "pass_resid_rho_v1"]].copy()
    show.columns = ["phạm vi", "tín hiệu", "cAUC_sel", "cùng dấu", "cAUC_oldval", "n/4", "cAUC_oldtest", "cAUC_conf",
                    "spread_sel", "cùng dấu ", "spread_oldval", "n/4 ", "spread_oldtest", "spread_conf",
                    "đạt cAUC", "đạt spread", "ĐẠT NGOÀI TRỘN", "rho_v1(lỗi)"]
    print("   2b) Thông tin ngoài dự báo trộn: cAUC = AUC trong từng thập phân vị của dự báo trộn; spread = đóng góp sai số có dấu")
    print("       (pp doanh thu phạm vi) của 1/3 tín hiệu cao trừ 1/3 thấp. rho_v1 bị lệch do phân phối lệch, chỉ để tham khảo.")
    print(show.round(3).to_string(index=False))

    # 3) Origin-level aggregate signals versus scope bias.
    print("\n" + "=" * 100)
    print("3) TÍN HIỆU TỔNG HỢP MỨC MỐC so với Bias% của dự báo trộn trong phạm vi (Spearman qua các mốc)")
    agg_sigs = ["agg_trend_13_52", "agg_mom_4_13", "agg_lag1_ratio", "agg_yoy_13", "active_ratio_13_vs_prev13", "breadth_jump4",
                "smooth_revenue_share13", "lumpy_intermittent_share13"]
    orows = []
    for sc in ("WH177", "C18_exWH177", "C14"):
        g = origin_df[origin_df.scope == sc]
        sel = g[g.partition == "new_selection"]
        ov = g[g.partition == "old_val"]
        cf = g[g.partition == "new_confirmation"]
        for s_ in agg_sigs:
            rs1 = spearmanr(sel[s_], sel["blend_h1_bias"])
            ro1 = spearmanr(ov[s_], ov["blend_h1_bias"]).statistic
            rs = spearmanr(sel[s_], sel["blend_bias"])
            ro = spearmanr(ov[s_], ov["blend_bias"]).statistic
            rc = spearmanr(cf[s_], cf["blend_bias"]).statistic
            # Retrospective check only: linear fit on selection, mean predicted bias on confirmation.
            b1, b0 = np.polyfit(sel[s_], sel["blend_bias"], 1)
            orows.append({"scope": sc, "signal": s_, "rho_sel": rs.statistic, "p_sel": rs.pvalue, "rho_oldval": ro,
                          "rho_conf": rc, "sel_mean": sel[s_].mean(), "conf_mean": cf[s_].mean(),
                          "conf_pred_bias_from_sel_fit": float(np.mean(b0 + b1 * cf[s_])),
                          "conf_actual_bias": cf["blend_bias"].mean(),
                          "pass": bool(rs.pvalue < ORIGIN_LEVEL_P and np.sign(ro) == np.sign(rs.statistic)),
                          "rho_sel_h1bias": rs1.statistic, "p_sel_h1bias": rs1.pvalue, "rho_oldval_h1bias": ro1,
                          "pass_h1": bool(rs1.pvalue < ORIGIN_LEVEL_P and np.sign(ro1) == np.sign(rs1.statistic))})
    orows = pd.DataFrame(orows)
    orows.to_csv(OUT_DIR / "origin_signal_tests.csv", index=False)
    print(orows.round(3).to_string(index=False))

    # 4) Quarterly table for blend and median13.
    print("\n" + "=" * 100)
    print("4) THEO QUÝ MỤC TIÊU: MAE và VN1 (%), gộp theo mốc x quý với trọng số doanh thu thực, rồi trung bình qua mốc")
    qt = (quarter_df.groupby(["scope", "partition", "forecast", "quarter"])
          .agg(origins=("origin", "nunique"), partial_origins=("partial", "sum"), mae=("mae", "mean"),
               bias=("bias", "mean"), vn1=("vn1", "mean")).reset_index())
    qt["flag_lt3"] = qt["origins"] < 3
    qt.to_csv(OUT_DIR / "quarter_summary.csv", index=False)
    piv = qt[qt.forecast.isin(["blend", "median13"])].pivot_table(
        index=["scope", "partition", "quarter", "origins", "partial_origins", "flag_lt3"], columns="forecast",
        values=["mae", "vn1"]).round(2)
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.reset_index()
    piv["partition"] = pd.Categorical(piv["partition"], order)
    piv = piv[piv.scope != "C18_all"].sort_values(["scope", "partition", "quarter"])
    print(piv.to_string(index=False))

    # 5) Error decomposition.
    print("\n" + "=" * 100)
    print("5) PHÂN RÃ SAI SỐ THEO NHÓM CHÂN TRỜI (tổng theo mốc, % so với doanh thu thực của nhóm chân trời)")
    dd = decomp_df.groupby(["scope", "partition", "hbucket"]).sum(numeric_only=True).reset_index()
    for c in ("abs_err", "signed_err", "abs_err_zero_actual", "abs_err_jump", "under_err_jump", "abs_err_other"):
        dd[c + "_pct"] = dd[c] / dd["actual"] * 100
    dd["jump_actual_share"] = dd["jump_actual"] / dd["actual"] * 100
    dd["partition"] = pd.Categorical(dd["partition"], order)
    dd = dd.sort_values(["scope", "partition", "hbucket"])
    dd.to_csv(OUT_DIR / "error_decomposition_summary.csv", index=False)
    cols = ["scope", "partition", "hbucket", "abs_err_pct", "signed_err_pct", "abs_err_zero_actual_pct",
            "abs_err_jump_pct", "under_err_jump_pct", "abs_err_other_pct", "jump_actual_share"]
    print("   abs_err_pct = MAE% pooled; zero = ô thực bằng 0; jump = ô bước nhảy; under_jump = phần dự báo thiếu ở ô nhảy.")
    print(dd[cols].round(2).to_string(index=False))

    # 6) Client 18 non-WH177 warehouse shares.
    print("\n" + "=" * 100)
    print("6) CLIENT 18 NGOÀI WH177: tỷ trọng sai số tuyệt đối theo kho (pooled theo mốc)")
    ws = wh_df.groupby(["partition", "warehouse"]).sum(numeric_only=True).reset_index()
    tot = ws.groupby("partition")[["abs_err", "actual"]].transform("sum")
    ws["abs_err_share"] = ws["abs_err"] / tot["abs_err"] * 100
    ws["revenue_share"] = ws["actual"] / tot["actual"] * 100
    ws["mae_pct"] = ws["abs_err"] / ws["actual"] * 100
    ws["bias_pct"] = ws["signed_err"] / ws["actual"] * 100
    ws["bias_h10_13_pct"] = ws["signed_err_h10_13"] / ws["actual_h10_13"] * 100
    ws["partition"] = pd.Categorical(ws["partition"], order)
    ws = ws.sort_values(["partition", "abs_err_share"], ascending=[True, False])
    ws.to_csv(OUT_DIR / "c18_warehouse_summary.csv", index=False)
    print(ws[["partition", "warehouse", "revenue_share", "abs_err_share", "mae_pct", "bias_pct", "bias_h10_13_pct"]]
          .groupby("partition", observed=True).head(6).round(2).to_string(index=False))

    # 7) Peak hazard, inter-peak gaps and jump autocorrelation on history only.
    print("\n" + "=" * 100)
    print("7) CHU KỲ ĐỈNH TRÊN LỊCH SỬ: khoảng cách giữa các đỉnh, xác suất đỉnh theo số tuần kể từ đỉnh trước, tự tương quan bước nhảy")
    eras = {"fit_era_w13_130": (13, 131), "holdout_era_w131_182": (131, n_weeks)}
    haz_rows, gap_rows, ac_rows = [], [], []
    buckets = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 8), (9, 13), (14, 26), (27, 999)]
    jmap = {2: (J, peak_weeks)}
    J3 = np.zeros_like(J)
    J3[:, 13:] = (R[:, 13:] > 0) & (R[:, 13:] >= 3.0 * trail13[:, 13:])
    jmap[3] = (J3, [np.flatnonzero(J3[i]) for i in range(n_series)])
    for sc, mult in [(s, m) for m in (2, 3) for s in ("WH177", "C18_exWH177", "C14")]:
        JJ, PW = jmap[mult]
        rows = np.flatnonzero(scopes[sc])
        for era, (t0, t1) in eras.items():
            Js = JJ[rows, t0:t1]
            started = np.cumsum(R[rows, :t1] > 0, axis=1)[:, t0:t1] > 0
            base_rate = Js[started].mean()
            # Weeks since last peak at each week, computed from all prior weeks.
            last = np.full(len(rows), -10**6)
            dist = np.zeros((len(rows), t1 - t0))
            for t in range(t1):
                if t >= t0:
                    dist[:, t - t0] = t - last
                last = np.where(JJ[rows, t], t, last)
            for lo, hi in buckets:
                m = started & (dist >= lo) & (dist <= hi)
                haz_rows.append({"peak_mult": mult, "scope": sc, "era": era, "weeks_since_peak": f"{lo}-{hi}" if hi < 999 else f">{lo - 1}",
                                 "cells": int(m.sum()), "peak_rate": float(Js[m].mean()) if m.sum() else np.nan,
                                 "lift": float(Js[m].mean() / base_rate) if m.sum() else np.nan})
            gaps_cv, gaps_med, n_reg = [], [], 0
            for i in rows:
                pk = PW[i]
                pk = pk[(pk >= t0) & (pk < t1)]
                if len(pk) >= 3:
                    g = np.diff(pk)
                    gaps_med.append(np.median(g))
                    gaps_cv.append(g.std() / g.mean())
            gaps_cv = np.array(gaps_cv)
            gap_rows.append({"peak_mult": mult, "scope": sc, "era": era, "series": len(rows), "series_ge3_peaks": len(gaps_cv),
                             "median_gap_p25": np.percentile(gaps_med, 25) if len(gaps_med) else np.nan,
                             "median_gap_p50": np.median(gaps_med) if len(gaps_med) else np.nan,
                             "median_gap_p75": np.percentile(gaps_med, 75) if len(gaps_med) else np.nan,
                             "gap_cv_median": np.median(gaps_cv) if len(gaps_cv) else np.nan,
                             "share_regular_cv_le_0.5": float((gaps_cv <= 0.5).mean()) if len(gaps_cv) else np.nan,
                             "base_peak_rate": float(base_rate)})
            for k in (1, 2, 3, 4, 8, 13, 26, 52):
                s0 = max(t0, 13 + k)
                cur = JJ[rows, s0:t1]
                prev = JJ[rows, s0 - k:t1 - k]
                ok = started[:, s0 - t0:]
                ac_rows.append({"peak_mult": mult, "scope": sc, "era": era, "lag": k,
                                "p_jump_given_prev_jump": float(cur[ok & prev].mean()) if (ok & prev).sum() else np.nan,
                                "lift": float(cur[ok & prev].mean() / base_rate) if (ok & prev).sum() else np.nan})
    haz = pd.DataFrame(haz_rows)
    gaps = pd.DataFrame(gap_rows)
    ac = pd.DataFrame(ac_rows)
    haz.to_csv(OUT_DIR / "peak_hazard.csv", index=False)
    gaps.to_csv(OUT_DIR / "inter_peak_gaps.csv", index=False)
    ac.to_csv(OUT_DIR / "jump_autocorrelation.csv", index=False)
    print("   Đỉnh = tuần có doanh thu > 0 và >= peak_mult (2 hoặc 3) x trung bình 13 tuần ngay trước đó.")
    print(gaps.round(3).to_string(index=False))
    print(haz.pivot_table(index=["peak_mult", "scope", "weeks_since_peak"], columns="era", values="lift", sort=False).round(2).to_string())
    print(ac.pivot_table(index=["peak_mult", "scope", "lag"], columns="era", values="lift").round(2).to_string())
    print("\nĐã ghi các bảng CSV vào", OUT_DIR.relative_to(ROOT))


if __name__ == "__main__":
    main()
