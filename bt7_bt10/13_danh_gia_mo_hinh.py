"""Chương 10 – Đánh giá sâu bản cuối: MAE, MASE, phân tích phần dư, 10 chuỗi sai nhiều nhất,
mức quan trọng của đặc trưng, phân rã xu hướng - mùa vụ (STL).

Chạy:  python scripts/13_danh_gia_mo_hinh.py            (khoảng 15-25 phút vì phải dựng lại đặc trưng để đo mức quan trọng)
       python scripts/13_danh_gia_mo_hinh.py --no-fi    (bỏ phần mức quan trọng đặc trưng, vài chục giây)
Cần:   01, 06, 07 đã chạy (reports/forecast_v2/forecasts_test_v2.parquet, reports/forecast/forecasts_test.parquet)
Ghi:   reports/danh_gia_mo_hinh/results.json, fig01..fig06 *.png
"""
import importlib.util
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.seasonal import STL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "danh_gia_mo_hinh")
H = 13
TEST_ORIGINS = [131, 144, 157, 170]
GROUP_VI = {"smooth": "smooth", "erratic": "erratic", "intermittent": "intermittent", "lumpy": "lumpy", "new": "hàng mới",
            "dormant": "ngừng bán", "no_price": "không giá", "chua_ra_mat": "chưa ra mắt"}


def load_module(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ljung_box(x, lags=(1, 4, 13)):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    acf = np.array([np.sum(x[k:] * x[:-k]) / np.sum(x * x) for k in range(1, max(lags) + 1)])
    out = {}
    for L in lags:
        q = n * (n + 2) * np.sum(acf[:L] ** 2 / (n - np.arange(1, L + 1)))
        out[str(L)] = {"Q": float(q), "p": float(1 - stats.chi2.cdf(q, L))}
    return out, acf


def main(do_fi=True):
    os.makedirs(OUT, exist_ok=True)
    base = load_module("forecast_base", "06_forecast.py")
    D, ids, weeks, seller0 = base.load_data()
    pos = {u: i for i, u in enumerate(ids)}
    v2 = pd.read_parquet(os.path.join(ROOT, "reports", "forecast_v2", "forecasts_test_v2.parquet"))
    v1 = pd.read_parquet(os.path.join(ROOT, "reports", "forecast", "forecasts_test.parquet"), columns=["unique_id", "origin", "week", "naive", "chon_tu_do", "gbm_revenue"])
    df = v2.merge(v1, on=["unique_id", "origin", "week"], validate="one_to_one")
    row = df["unique_id"].map(pos).to_numpy()
    o_idx = np.searchsorted(weeks.values, df["origin"].values)
    df["valid"] = ~D["F"][row, o_idx + df["h"].to_numpy() - 1]
    df = df[df["valid"]].copy()
    df["client"] = D["client"][df["unique_id"].map(pos).to_numpy()]
    df["e"] = df["forecast"] - df["actual"]
    df["e_naive"] = df["naive"] - df["actual"]
    res = {}

    # ---------------- 1. MAE ----------------
    def mae_block(d):
        a = d["actual"].sum()
        return {"mae_tien_moi_o": float(d["e"].abs().mean()), "mae_naive_tien_moi_o": float(d["e_naive"].abs().mean()),
                "mae_pct": float(d["e"].abs().sum() / a) if a else None, "mae_pct_naive": float(d["e_naive"].abs().sum() / a) if a else None,
                "bias_pct": float(d["e"].sum() / a) if a else None, "rmse": float(np.sqrt((d["e"] ** 2).mean())),
                "share_actual": float(a / df["actual"].sum()), "n_o": int(len(d))}
    res["mae"] = {"toan_bo": mae_block(df), "theo_ky": {str(k.date()): mae_block(d) for k, d in df.groupby("origin")},
                  "theo_nhom": {GROUP_VI.get(g, g): mae_block(d) for g, d in df.groupby("group")}}
    # MAE ở cấp tổng 13 tuần của chuỗi (đúng câu hỏi "nhập bao nhiêu cho cả quý")
    blk = df.groupby(["unique_id", "origin"]).agg(fc=("forecast", "sum"), a=("actual", "sum"), nv=("naive", "sum"), group=("group", "first"))
    res["mae"]["tong_quy_moi_chuoi"] = {"mae_tien": float((blk["fc"] - blk["a"]).abs().mean()), "mae_tien_naive": float((blk["nv"] - blk["a"]).abs().mean()),
                                        "mae_pct": float((blk["fc"] - blk["a"]).abs().sum() / blk["a"].sum()),
                                        "mae_pct_naive": float((blk["nv"] - blk["a"]).abs().sum() / blk["a"].sum())}

    # ---------------- 2. MASE ----------------
    rows = []
    for o in TEST_ORIGINS:
        R = D["Rh"][:, :o]
        d1 = np.abs(np.diff(R, axis=1))
        ok = np.arange(1, o)[None, :] > D["start"][:, None]           # chỉ các cặp tuần đều nằm trong lịch sử
        n = ok.sum(axis=1)
        scale = np.where(n > 0, (d1 * ok).sum(axis=1) / np.maximum(n, 1), np.nan)
        d = df[df["origin"] == weeks[o]]
        g = d.groupby("unique_id").agg(ae=("e", lambda x: np.abs(x).mean()), ae_nv=("e_naive", lambda x: np.abs(x).mean()),
                                       a=("actual", "sum"), group=("group", "first"))
        g["scale"] = scale[g.index.map(pos)]
        g["w"] = D["Rh"][g.index.map(pos), o - 13:o].sum(axis=1)
        g["origin"] = str(weeks[o].date())
        rows.append(g)
    M = pd.concat(rows)
    # ---- backtesting nhiều mô hình: MAE, WAPE, MASE (trung vị theo chuỗi), Bias theo từng quý ----
    mcols = {"naive": "Naive (baseline)", "gbm_revenue": "Bản đầu: GBM doanh thu", "chon_tu_do": "Bản đầu: mỗi nhóm tự chọn", "forecast": "Bản cuối: trộn theo nhóm"}
    bt = {}
    for col, name in mcols.items():
        per = []
        for o, d in df.groupby("origin"):
            e = d[col] - d["actual"]
            a = d["actual"].sum()
            g = d.assign(ae=e.abs()).groupby("unique_id")["ae"].mean()
            s_ = M[M["origin"] == str(o.date())]["scale"]
            s_ = s_[(s_ > 0) & np.isfinite(s_)]
            mm = (g.reindex(s_.index) / s_).dropna()
            per.append({"quy": str(o.date()), "mae": float(e.abs().mean()), "wape": float(e.abs().sum() / a), "bias": float(e.sum() / a),
                        "vn1": float((e.abs().sum() + abs(e.sum())) / a), "mase_median": float(mm.median())})
        bt[name] = {"theo_quy": per, **{k: float(np.mean([x[k] for x in per])) for k in ("mae", "wape", "bias", "vn1", "mase_median")}}
    res["backtest"] = bt
    M = M[(M["scale"] > 0) & np.isfinite(M["scale"])]
    M["mase"], M["mase_naive"] = M["ae"] / M["scale"], M["ae_nv"] / M["scale"]

    def mase_block(d):
        w = d["w"]
        return {"n": int(len(d)), "median": float(d["mase"].median()), "median_naive": float(d["mase_naive"].median()),
                "weighted": float((d["mase"] * w).sum() / w.sum()) if w.sum() else None,
                "weighted_naive": float((d["mase_naive"] * w).sum() / w.sum()) if w.sum() else None,
                "share_lt1": float((d["mase"] < 1).mean()), "share_better_than_naive": float((d["mase"] < d["mase_naive"]).mean())}
    res["mase"] = {"toan_bo": mase_block(M), "theo_nhom": {GROUP_VI.get(g, g): mase_block(d) for g, d in M.groupby("group")},
                   "theo_ky": {k: mase_block(d) for k, d in M.groupby("origin")},
                   "note": "thang đo = MAE của naive một bước (|y_t - y_{t-1}|) trên lịch sử trước mốc; trọng số = doanh thu 13 tuần trước mốc"}

    # ---------------- 3. Phần dư ----------------
    e = df["e"]
    tot = df.groupby("week")[["e", "actual", "forecast"]].sum()
    lb, acf_tot = ljung_box(tot["e"].to_numpy())
    # tự tương quan phần dư trong cùng chuỗi giữa hai tuần liền nhau (gộp mọi chuỗi), chỉ chuỗi có bán
    s = df.sort_values(["unique_id", "origin", "h"])
    lag = s.groupby(["unique_id", "origin"])["e"].shift(1)
    m = lag.notna() & (s.groupby(["unique_id", "origin"])["actual"].transform("sum") > 0)
    r1 = float(np.corrcoef(s.loc[m, "e"], lag[m])[0, 1])
    df["fc_bin"] = pd.qcut(df["forecast"].rank(method="first"), 10, labels=False)
    calib = df.groupby("fc_bin").agg(fc=("forecast", "mean"), a=("actual", "mean"), mae=("e", lambda x: np.abs(x).mean()))
    woy = df["week"].dt.isocalendar().week
    peak = woy.isin([47, 48, 49, 50, 51])
    res["residuals"] = {
        "quantiles": {str(q): float(e.quantile(q)) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)},
        "mean": float(e.mean()), "share_e_positive": float((e > 0).mean()), "share_e_zero": float((e == 0).mean()),
        "skew_nonzero_actual": float(stats.skew(e[df["actual"] > 0])),
        "share_abs_err_top1pct_cells": float(e.abs().sort_values(ascending=False).iloc[:len(e) // 100].sum() / e.abs().sum()),
        "by_horizon": {int(h): {"bias_pct": float(d["e"].sum() / d["actual"].sum()), "mae_pct": float(d["e"].abs().sum() / d["actual"].sum())}
                       for h, d in df.groupby("h")},
        "calibration_deciles": [{"decile": int(i + 1), "mean_forecast": float(r_.fc), "mean_actual": float(r_.a), "mae": float(r_.mae)} for i, r_ in calib.iterrows()],
        "peak_weeks": {"bias_pct": float(df.loc[peak, "e"].sum() / df.loc[peak, "actual"].sum()),
                       "mae_pct": float(df.loc[peak, "e"].abs().sum() / df.loc[peak, "actual"].sum()),
                       "share_actual": float(df.loc[peak, "actual"].sum() / df["actual"].sum())},
        "other_weeks": {"bias_pct": float(df.loc[~peak, "e"].sum() / df.loc[~peak, "actual"].sum()),
                        "mae_pct": float(df.loc[~peak, "e"].abs().sum() / df.loc[~peak, "actual"].sum())},
        "within_series_lag1_corr": r1,
        "total_level": {"weekly_bias_pct": (tot["e"] / tot["actual"]).round(4).tolist(), "weeks": [str(w.date()) for w in tot.index],
                        "ljung_box": lb, "acf": acf_tot[:13].round(3).tolist()},
        "by_seller_top": None}
    sel = df.groupby("client").agg(e=("e", "sum"), ae=("e", lambda x: np.abs(x).sum()), a=("actual", "sum"))
    sel["share_ae"] = sel["ae"] / sel["ae"].sum()
    res["residuals"]["by_seller_top"] = [{"client": int(c), "share_ae": float(r_.share_ae), "bias_pct": float(r_.e / r_.a) if r_.a else None,
                                          "share_actual": float(r_.a / sel["a"].sum())} for c, r_ in sel.sort_values("ae", ascending=False).head(5).iterrows()]

    # ---------------- 4. 10 chuỗi sai nhiều nhất (cộng cả 4 kỳ) ----------------
    ser = df.groupby("unique_id").agg(ae=("e", lambda x: np.abs(x).sum()), e=("e", "sum"), a=("actual", "sum"), fc=("forecast", "sum"),
                                      nv_ae=("e_naive", lambda x: np.abs(x).sum()))
    ser["share_ae"] = ser["ae"] / ser["ae"].sum()
    top = ser.sort_values("ae", ascending=False).head(10)
    top_rows = []
    for uid, r_ in top.iterrows():
        i = pos[uid]
        grp = df[df["unique_id"] == uid].groupby("origin")["group"].first()
        hist = D["R"][i, :131]
        test = D["R"][i, 131:183]
        start = int(D["start"][i])
        q = [float(D["R"][i, o:o + H].sum()) for o in TEST_ORIGINS]
        f = [float(df[(df["unique_id"] == uid) & (df["origin"] == weeks[o])]["forecast"].sum()) for o in TEST_ORIGINS]
        nzh = hist[start:] if start < 131 else np.array([])
        top_rows.append({"unique_id": uid, "client": int(uid.split("_")[0]), "groups": [GROUP_VI.get(g, g) for g in grp.tolist()],
                         "share_total_ae": float(r_.share_ae), "actual_2023": float(r_.a), "forecast_2023": float(r_.fc), "bias_pct": float(r_.e / r_.a) if r_.a else None,
                         "mae_pct": float(r_.ae / r_.a) if r_.a else None, "naive_mae_pct": float(r_.nv_ae / r_.a) if r_.a else None,
                         "actual_by_quarter": q, "forecast_by_quarter": f, "weeks_history_before_2023": int(max(0, 131 - start)),
                         "hist_mean_week": float(nzh.mean()) if len(nzh) else 0.0, "test_mean_week": float(test.mean()),
                         "test_max_over_median": float(test.max() / max(np.median(test[test > 0]), 1e-9)) if (test > 0).any() else None,
                         "share_test_weeks_zero": float((test == 0).mean())})
    res["top10"] = {"share_total_ae_top10": float(top["share_ae"].sum()), "share_total_actual_top10": float(top["a"].sum() / ser["a"].sum()),
                    "n_series": int(len(ser)), "series": top_rows}

    # ---------------- 5. Phân rã xu hướng - mùa vụ (STL, chu kỳ 52 tuần) ----------------
    def stl_block(y, name):
        y = pd.Series(y, index=weeks)
        fit = STL(y, period=52, robust=True, seasonal=13).fit()
        R_, S_, T_ = fit.resid, fit.seasonal, fit.trend
        Fs = max(0.0, 1 - np.var(R_) / np.var(S_ + R_))
        Ft = max(0.0, 1 - np.var(R_) / np.var(T_ + R_))
        top_s = S_.groupby(S_.index.isocalendar().week).mean().sort_values(ascending=False)
        return fit, {"name": name, "seasonal_strength": float(Fs), "trend_strength": float(Ft),
                     "trend_start": float(T_.iloc[26]), "trend_end": float(T_.iloc[-26]), "trend_change_pct": float(T_.iloc[-26] / T_.iloc[26] - 1),
                     "peak_woy": [int(w) for w in top_s.index[:5]], "peak_seasonal_vs_trend": float((S_ / T_).max()),
                     "trough_woy": [int(w) for w in top_s.index[-3:]]}
    asg = pd.read_parquet(os.path.join(ROOT, "clean", "clusters", "assignments.parquet"))
    lab = asg[asg["origin"] == 131].set_index("unique_id")["label_A"].reindex(ids).fillna("khác").to_numpy()
    keep = ~seller0                                       # bỏ nhà bán hàng 0: giai đoạn số liệu phẳng xóa dấu vết mùa vụ
    stl = {}
    fits = {}
    fits["tong"], stl["tong_bo_nha_ban_0"] = stl_block(D["R"][keep].sum(axis=0), "Tổng (bỏ nhà bán hàng 0)")
    _, stl["tong_ca_nha_ban_0"] = stl_block(D["R"].sum(axis=0), "Tổng (giữ nhà bán hàng 0)")
    for g in ("smooth", "erratic", "intermittent", "lumpy"):
        fits[g], stl[g] = stl_block(D["R"][keep & (lab == g)].sum(axis=0), g)
    # phần dư của mô hình ở cấp tổng có còn mang mùa vụ không: tương quan với thành phần mùa vụ của tổng
    S_tot = fits["tong"].seasonal
    ew = (tot["e"] / tot["actual"]).reindex(S_tot.index).dropna()
    stl["corr_weekly_bias_vs_seasonal"] = float(np.corrcoef(ew, S_tot.loc[ew.index])[0, 1])
    res["stl"] = stl

    # ---------------- 6. Mức quan trọng đặc trưng (permutation) ----------------
    if do_fi:
        res["feature_importance"] = feature_importance(D)

    # ---------------- hình ----------------
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    figs(df, M, tot, top, top_rows, fits, D, pos, weeks, res)
    print(json.dumps({k: v for k, v in res.items() if k in ("mae", "mase")}, ensure_ascii=False, indent=1)[:4000])


def feature_importance(D):
    """Dựng lại đặc trưng như 07, khớp mô hình trung bình đã chọn ở mốc kiểm tra cuối (2023-10-02), rồi đo
    mức tăng sai số (MAE% trên doanh thu) khi xáo trộn từng đặc trưng trên các dòng của mốc đó."""
    v2m = load_module("forecast_v2", "07_forecast_v2.py")
    from sklearn.ensemble import HistGradientBoostingRegressor
    cfg_all = json.load(open(os.path.join(ROOT, "reports", "forecast_v2", "results.json"), encoding="utf-8"))["chosen"]
    os.makedirs(v2m.CACHE, exist_ok=True)
    o = TEST_ORIGINS[-1]
    for t in sorted(set(range(v2m.TRAIN_MIN, o - H + 1, v2m.TRAIN_STEP)) | {o}):
        if not os.path.exists(os.path.join(v2m.CACHE, f"y_{t}.npy")):
            v2m.cache_origin(t, D, True)
        elif v2m.ALL is None:
            v2m.ALL = v2m.features(t, D, False)[0]
    cols = v2m.ALL if cfg_all["feature_set"] == "mới" else v2m.OLD
    cfg = cfg_all["mean_model_cfg"]
    X, y, w = v2m.training_set(o, v2m.SEED)
    ci = [v2m.ALL.index(c) for c in cols]
    cat = [cols.index(c) for c in ("group", "client")]
    weight = w ** cfg["p"]
    model = HistGradientBoostingRegressor(loss=cfg["loss"], max_iter=cfg["iters"], learning_rate=cfg["lr"], max_leaf_nodes=cfg["leaves"],
                                          min_samples_leaf=cfg["min_leaf"], l2_regularization=1.0, categorical_features=cat, random_state=v2m.SEED)
    model.fit(X[:, ci], np.clip(y, 0, 30), sample_weight=weight / weight.mean())
    del X, y, w
    Xo = np.load(os.path.join(v2m.CACHE, f"X_{o}.npy"))[:, ci]
    yo = np.load(os.path.join(v2m.CACHE, f"y_{o}.npy"))
    s = np.repeat(np.load(os.path.join(v2m.CACHE, f"s_{o}.npy")), H)
    rng = np.random.default_rng(0)
    take = rng.choice(len(yo), size=min(150_000, len(yo)), replace=False)
    Xs, ys, ss = Xo[take], yo[take] * ss_(s, take), s[take]

    def err(Xm):
        p = np.clip(model.predict(Xm), 0, None) * ss
        return np.abs(p - ys).sum() / ys.sum()
    base_err = err(Xs)
    imp = {}
    for j, c in enumerate(cols):
        vals = []
        for rep in range(3):
            Xp = Xs.copy()
            Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
            vals.append(err(Xp) - base_err)
        imp[c] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    import shutil
    shutil.rmtree(v2m.CACHE, ignore_errors=True)
    return {"origin": "dự báo từ 2023-10-09 (dữ liệu đến 2023-10-02)","n_rows": int(len(take)), "base_mae_pct": float(base_err), "n_features": len(cols),
            "importance": dict(sorted(imp.items(), key=lambda kv: -kv[1]["mean"]))}


def ss_(s, take):
    return s[take]


def figs(df, M, tot, top, top_rows, fits, D, pos, weeks, res):
    # fig01: MASE theo nhóm
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    groups = [g for g in ("smooth", "erratic", "intermittent", "lumpy", "new") if g in set(M["group"])]
    data = [np.clip(M.loc[M["group"] == g, "mase"], 0, 5) for g in groups]
    ax[0].boxplot(data, tick_labels=[GROUP_VI[g] for g in groups], showfliers=False)
    ax[0].plot(range(1, len(groups) + 1), [M.loc[M["group"] == g, "mase_naive"].median() for g in groups], "r^", label="trung vị MASE của naive")
    ax[0].axhline(1, color="k", ls="--", lw=0.8); ax[0].set_title("MASE từng (chuỗi, kỳ) theo nhóm, 2023"); ax[0].legend(fontsize=8)
    h = res["residuals"]["by_horizon"]
    ax[1].plot(list(h), [v["mae_pct"] * 100 for v in h.values()], "o-", label="MAE%")
    ax[1].plot(list(h), [v["bias_pct"] * 100 for v in h.values()], "s-", label="Bias%")
    ax[1].axhline(0, color="k", lw=0.6); ax[1].set_xlabel("Tầm dự báo (tuần)"); ax[1].set_title("Sai số theo tầm dự báo"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig01_mase_va_tam.png"), dpi=130); plt.close(fig)

    # fig02: phần dư
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    c = res["residuals"]["calibration_deciles"]
    ax[0].plot([x["mean_forecast"] for x in c], [x["mean_actual"] for x in c], "o-"); mx = max(x["mean_forecast"] for x in c)
    ax[0].plot([0, mx], [0, mx], "k--", lw=0.8); ax[0].set_xscale("symlog"); ax[0].set_yscale("symlog")
    ax[0].set_xlabel("Dự báo trung bình (thập phân vị)"); ax[0].set_ylabel("Thực tế trung bình"); ax[0].set_title("Hiệu chuẩn: dự báo so với thực tế")
    tb = res["residuals"]["total_level"]
    ax[1].bar(range(len(tb["weekly_bias_pct"])), np.array(tb["weekly_bias_pct"]) * 100, color=["#c44e52" if v > 0 else "#4c72b0" for v in tb["weekly_bias_pct"]])
    ax[1].set_title("Bias% của tổng doanh thu từng tuần, 2023"); ax[1].set_xlabel("Tuần thứ (từ 02/01/2023)")
    ax[2].bar(range(1, 14), res["residuals"]["total_level"]["acf"], color="#8172b3"); ax[2].axhline(1.96 / np.sqrt(len(tb["weekly_bias_pct"])), ls="--", color="k")
    ax[2].axhline(-1.96 / np.sqrt(len(tb["weekly_bias_pct"])), ls="--", color="k"); ax[2].set_title("Tự tương quan phần dư cấp tổng"); ax[2].set_xlabel("Độ trễ (tuần)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig02_phan_du.png"), dpi=130); plt.close(fig)

    # fig03: 10 chuỗi sai nhiều nhất
    fig, axes = plt.subplots(5, 2, figsize=(13, 13), sharex=True)
    for ax, r_ in zip(axes.ravel(), top_rows):
        i = pos[r_["unique_id"]]
        ax.plot(weeks[79:], D["R"][i, 79:], color="k", lw=1, label="thực tế")
        d = df[df["unique_id"] == r_["unique_id"]].sort_values("week")
        ax.plot(d["week"], d["forecast"], color="#c44e52", lw=1.2, label="dự báo bản cuối")
        ax.plot(d["week"], d["naive"], color="#4c72b0", lw=0.8, ls=":", label="naive")
        ax.set_title(f"{r_['unique_id']} ({r_['share_total_ae'] * 100:.2f}% tổng sai số)", fontsize=9)
        ax.axvline(weeks[131], color="grey", lw=0.6)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig03_top10_chuoi.png"), dpi=120); plt.close(fig)

    # fig04: STL
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    f_ = fits["tong"]
    for ax, (nm, s) in zip(axes, (("Dữ liệu", f_.observed), ("Xu hướng", f_.trend), ("Mùa vụ", f_.seasonal), ("Phần dư", f_.resid))):
        ax.plot(s.index, s.values, lw=1); ax.set_ylabel(nm)
    axes[0].set_title("STL doanh thu tổng theo tuần (bỏ nhà bán hàng 0), chu kỳ 52 tuần")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig04_stl_tong.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    for g in ("smooth", "erratic", "intermittent", "lumpy"):
        s = fits[g].seasonal / fits[g].trend
        ax.plot(s.index, s.values * 100, lw=1, label=f"{g} (Fs = {res['stl'][g]['seasonal_strength']:.2f})")
    ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("Mùa vụ / xu hướng (%)"); ax.legend(fontsize=8)
    ax.set_title("Thành phần mùa vụ theo nhóm kiểu bán (tính trên tổng của nhóm)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig05_stl_theo_nhom.png"), dpi=130); plt.close(fig)

    if "feature_importance" in res:
        fi = res["feature_importance"]["importance"]
        k = list(fi)[:20]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(range(len(k)), [fi[c]["mean"] * 100 for c in k], xerr=[fi[c]["std"] * 100 for c in k], color="#55a868")
        ax.set_yticks(range(len(k)), k, fontsize=8); ax.invert_yaxis(); ax.set_xlabel("MAE% tăng thêm khi xáo trộn đặc trưng (điểm %)")
        ax.set_title("Mức quan trọng đặc trưng (permutation), mốc 2023-10-02")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig06_muc_quan_trong.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main(do_fi="--no-fi" not in sys.argv)
