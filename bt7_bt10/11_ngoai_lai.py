"""Chương 8 – Phát hiện ngoại lai bằng thuật toán: IQR, Isolation Forest, DBSCAN; so với cờ luật; bài tính tay.

Chạy:  python scripts/11_ngoai_lai.py        (khoảng 5-10 phút, CPU; cần 01 và 03 đã chạy)
Ghi:   reports/ngoai_lai/results.json, fig01..fig04 *.png, ngoai_lai_o.parquet (cờ từng ô)

Ba cấp phát hiện:
  ô (chuỗi x tuần có bán)  IQR trên log doanh thu của từng chuỗi; Isolation Forest trên 4 đặc trưng tương đối của ô.
  chuỗi                    DBSCAN trên 11 con số mô tả chuỗi (cùng bộ của 03_cluster.py, mốc 1 = 2023-01-02); điểm nhiễu = chuỗi ngoại lai.
So với cờ luật cũ (is_spike: hơn 20 lần trung vị). Đo tác động lên dự báo bằng một phép thử rẻ: dự báo trung bình 13 tuần,
thay ô bị gắn cờ bằng mức thường của chuỗi, chấm điểm VN1 trên 4 mốc xác thực 2022 và 4 mốc kiểm tra 2023.
Mọi cờ dùng cho phép thử chỉ tính từ dữ liệu trước mốc.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN = os.path.join(ROOT, "clean")
OUT = os.path.join(ROOT, "reports", "ngoai_lai")
H = 13
VAL_ORIGINS, TEST_ORIGINS = [79, 92, 105, 118], [131, 144, 157, 170]
IQR_K = 1.5
IF_CONTAM = 0.01
MIN_NZ = 8                      # chuỗi cần ít nhất 8 tuần có bán mới tính được tứ phân vị có nghĩa
FEATS11 = ["zero_share", "log_adi", "log_cv2", "log_mean_nz", "log_rev52", "seasonal_strength", "trend", "log_recency",
           "log_price", "price_cv", "q4_share"]
PEAK_WOY = [47, 48, 49, 50, 51]
SEED = 0


# ---------------------------------------------------------------- cấp ô
def cell_features(nz):
    """4 đặc trưng tương đối của ô có bán, tính trong từng chuỗi. nz đã sắp theo (unique_id, week)."""
    g = nz.groupby("unique_id", sort=False)
    med_r = g["revenue"].transform("median")
    med_q = g["sales"].transform("median")
    med_p = g["price"].transform("median")
    prev = g["revenue"].transform(lambda s: s.shift(1).rolling(8, min_periods=1).mean())
    X = pd.DataFrame({"rev_vs_median": np.log(nz["revenue"] / med_r),
                      "rev_vs_prev8": np.log(nz["revenue"] / prev),
                      "qty_vs_median": np.log(nz["sales"] / med_q),
                      "price_vs_median": np.log(nz["price"] / med_p)})
    return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def iqr_flags(nz, k=IQR_K):
    """Cờ trên của IQR, tính trên log doanh thu của các tuần có bán trong từng chuỗi."""
    lr = np.log(nz["revenue"])
    g = lr.groupby(nz["unique_id"], sort=False)
    q1, q3, n = g.transform(lambda s: s.quantile(0.25)), g.transform(lambda s: s.quantile(0.75)), g.transform("size")
    upper = q3 + k * (q3 - q1)
    lower = q1 - k * (q3 - q1)
    ok = n >= MIN_NZ
    return (ok & (lr > upper)).to_numpy(), (ok & (lr < lower)).to_numpy()


def describe(mask, nz):
    m = np.asarray(mask)
    if m.sum() == 0:
        return {"n_cells": 0}
    d = nz[m]
    return {"n_cells": int(m.sum()), "share_cells": float(m.mean()), "n_series": int(d["unique_id"].nunique()),
            "share_q4": float(d["week"].dt.month.isin([10, 11, 12]).mean()),
            "share_peak_weeks": float(d["week"].dt.isocalendar().week.isin(PEAK_WOY).mean()),
            "share_seller0": float((d["client"] == 0).mean()), "share_flat_period": float(d["is_flat_period"].mean()),
            "share_revenue": float(d["revenue"].sum() / nz["revenue"].sum())}


def jaccard(a, b):
    a, b = np.asarray(a), np.asarray(b)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else None


# ---------------------------------------------------------------- phép thử tác động lên dự báo
def matrices(df):
    weeks = pd.DatetimeIndex(sorted(df["week"].unique()))
    ids = np.sort(df["unique_id"].unique())
    piv = lambda col: df.pivot(index="unique_id", columns="week", values=col).reindex(index=ids, columns=weeks)
    start = df.groupby("unique_id")["history_start_week"].first().loc[ids]
    s_idx = np.searchsorted(weeks.values, start.values)
    R = piv("revenue").fillna(0.0).to_numpy()
    hist = np.arange(len(weeks))[None, :] >= s_idx[:, None]
    return {"R": R, "Rh": np.where(hist, R, 0.0), "F": piv("is_flat_period").fillna(False).to_numpy(dtype=bool),
            "Q": piv("sales").fillna(0.0).to_numpy(), "P": piv("price").to_numpy(), "start": s_idx, "weeks": weeks, "ids": ids}


def flags_before(M, o, method, iso_model=None):
    """Cờ trên ma trận chuỗi x tuần, chỉ dùng tuần < o. Trả về ma trận bool cùng kích thước M['Rh'][:, :o]."""
    R = M["Rh"][:, :o]
    pos = R > 0
    if method == "none":
        return np.zeros_like(pos)
    L = np.where(pos, np.log(np.where(pos, R, 1.0)), np.nan)
    n = pos.sum(axis=1)
    with np.errstate(all="ignore"):
        med = np.nanmedian(L, axis=1)
        if method == "rule20":
            return pos & (L > med[:, None] + np.log(20)) & (n[:, None] >= 1)
        if method.startswith("iqr"):
            k = float(method[3:])
            q1, q3 = np.nanpercentile(L, 25, axis=1), np.nanpercentile(L, 75, axis=1)
            return pos & (n[:, None] >= MIN_NZ) & (L > (q3 + k * (q3 - q1))[:, None])
        if method == "iforest":
            Q, P = M["Q"][:, :o], np.nan_to_num(M["P"][:, :o], nan=1.0)
            lq = np.where(pos, np.log(np.maximum(Q, 1e-9)), np.nan)
            lp = np.where(pos, np.log(np.maximum(P, 1e-9)), np.nan)
            prev = pd.DataFrame(np.where(pos, R, np.nan)).T.shift(1).rolling(8, min_periods=1).mean().T.to_numpy()
            feats = np.stack([L - med[:, None], L - np.log(prev), lq - np.nanmedian(lq, axis=1)[:, None],
                              lp - np.nanmedian(lp, axis=1)[:, None]], axis=-1)
            rows, cols = np.nonzero(pos)
            X = np.nan_to_num(feats[rows, cols], nan=0.0, posinf=0.0, neginf=0.0)
            model = IsolationForest(n_estimators=200, max_samples=256, contamination=IF_CONTAM, random_state=SEED, n_jobs=-1).fit(X)
            out = np.zeros_like(pos)
            # chỉ cờ ngoại lai PHÍA TRÊN (doanh thu cao bất thường) để so cùng chiều với luật và IQR
            hit = (model.predict(X) == -1) & (X[:, 0] > 0)
            out[rows[hit], cols[hit]] = True
            return out
    raise ValueError(method)


def mean13_with_cap(M, o, flag):
    """Trung bình 13 tuần gần nhất; ô bị gắn cờ được thay bằng trung vị doanh thu tuần có bán của chuỗi (trước mốc)."""
    R = M["Rh"][:, :o].copy()
    pos = R > 0
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(pos & ~flag, R, np.nan), axis=1)
    R = np.where(flag, np.nan_to_num(med)[:, None], R)
    age = np.clip(o - M["start"], 0, None)
    fc = R[:, o - 13:o].sum(axis=1) / np.maximum(np.minimum(13, age), 1)
    return np.where(M["start"] < o, fc, 0.0)


def vn1_score(M, origins, fc_of):
    per = []
    for o in origins:
        A = M["R"][:, o:o + H]
        valid = ~M["F"][:, o:o + H]
        F_ = np.repeat(fc_of(o)[:, None], H, axis=1)
        e = np.where(valid, F_ - A, 0.0)
        a = np.where(valid, A, 0.0).sum()
        per.append({"mae": float(np.abs(e).sum() / a), "bias": float(e.sum() / a)})
    return {"diem_vn1": float(np.mean([p["mae"] + abs(p["bias"]) for p in per])), "theo_moc": per}


# ---------------------------------------------------------------- bài tính tay
def hand_examples(nz, feat1):
    out = {}
    # (a) IQR trên một chuỗi thật có 12 tuần có bán gần nhất trước mốc 1 và một tuần vọt lên
    pre = nz[nz["week"] < pd.Timestamp("2023-01-02")]
    cand = []
    for uid, d in pre.groupby("unique_id"):
        if (d["client"].iloc[0] == 0) or len(d) < 12:
            continue
        v = d["sales"].to_numpy()[-12:]
        if v.max() >= 4 * np.median(v) and v.max() <= 60 and np.median(v) >= 3 and len(set(v)) >= 6:
            cand.append((uid, d.iloc[-12:]))
        if len(cand) >= 1:
            break
    uid, d = cand[0]
    v = d["sales"].to_numpy().astype(int)
    s = np.sort(v)
    q1, q3 = float(np.percentile(s, 25)), float(np.percentile(s, 75))
    out["iqr"] = {"unique_id": uid, "weeks": [str(w.date()) for w in d["week"]], "values": v.tolist(), "sorted": s.tolist(),
                  "q1": q1, "median": float(np.median(s)), "q3": q3, "iqr": q3 - q1, "upper_1.5": q3 + 1.5 * (q3 - q1),
                  "lower_1.5": q1 - 1.5 * (q3 - q1), "upper_3": q3 + 3 * (q3 - q1),
                  "outliers_1.5": [int(x) for x in v if x > q3 + 1.5 * (q3 - q1) or x < q1 - 1.5 * (q3 - q1)]}
    # (b) DBSCAN trên 8 chuỗi thật, 2 chiều: log doanh thu tuần (log_rev52 - log 52) và tỷ lệ tuần bán 0
    e = feat1[feat1["eligibility"] == "eligible"].copy()
    e["x"] = (e["log_rev52"] - np.log(52)).round(1)
    e["y"] = e["zero_share"].round(1)
    rng = np.random.default_rng(3)
    pick = list(e[(e["y"] <= 0.1) & (e["x"].between(4.0, 4.6))].sample(3, random_state=1).index) + \
           list(e[(e["y"].between(0.7, 0.8)) & (e["x"].between(0.8, 1.4))].sample(3, random_state=1).index) + \
           list(e[(e["y"].between(0.3, 0.5)) & (e["x"].between(7.0, 8.5))].sample(1, random_state=1).index) + \
           list(e[(e["y"].between(0.4, 0.5)) & (e["x"].between(2.5, 3.0))].sample(1, random_state=1).index)
    P = e.loc[pick, ["unique_id", "x", "y"]].reset_index(drop=True)
    P["name"] = [f"P{i + 1}" for i in range(len(P))]
    XY = P[["x", "y"]].to_numpy()
    Dm = np.sqrt(((XY[:, None, :] - XY[None, :, :]) ** 2).sum(-1))
    eps, mpts = 1.0, 3
    neigh = [[P["name"][j] for j in range(len(P)) if Dm[i, j] <= eps] for i in range(len(P))]
    core = [len(nb) >= mpts for nb in neigh]
    lab = DBSCAN(eps=eps, min_samples=mpts).fit_predict(XY)
    out["dbscan"] = {"eps": eps, "min_pts": mpts, "points": P.to_dict("records"), "dist": np.round(Dm, 2).tolist(),
                     "neighbors": neigh, "core": core, "labels": lab.tolist()}
    _ = rng
    # (c) Isolation Forest: c(n), điểm s cho vài độ sâu trung bình
    Hn = lambda i: np.log(i) + 0.5772156649
    c = lambda n: 2 * Hn(n - 1) - 2 * (n - 1) / n
    out["iforest"] = {"c_12": float(c(12)), "c_256": float(c(256)),
                      "s_12": {str(h): float(2 ** (-h / c(12))) for h in (1, 2, 3, 4, 5)},
                      "s_256": {str(h): float(2 ** (-h / c(256))) for h in (2, 4, 6, 8, 10, 12)}}
    # một cây cô lập tay trên 12 giá trị của (a): chia ngẫu nhiên theo các ngưỡng cố định để minh họa
    vals = v.tolist()

    def depth(x, data, splits):
        dpt = 0
        for t in splits:
            if len(data) <= 1:
                break
            lo, hi = min(data), max(data)
            if not (lo < t < hi):
                continue
            data = [z for z in data if (z < t) == (x < t)]
            dpt += 1
        return dpt + (c(len(data)) if len(data) > 1 else 0)

    mx, md = max(vals), sorted(vals)[len(vals) // 2]
    rng2 = np.random.default_rng(7)
    trees = [sorted(rng2.uniform(min(vals), max(vals), 8), key=lambda _: rng2.random()) for _ in range(5)]
    out["iforest"]["tree_demo"] = {"x_spike": mx, "x_typical": md,
                                   "depth_spike": [round(depth(mx, vals, t), 2) for t in trees],
                                   "depth_typical": [round(depth(md, vals, t), 2) for t in trees]}
    hs, ht = np.mean(out["iforest"]["tree_demo"]["depth_spike"]), np.mean(out["iforest"]["tree_demo"]["depth_typical"])
    out["iforest"]["tree_demo"].update({"mean_spike": float(hs), "mean_typical": float(ht),
                                        "score_spike": float(2 ** (-hs / c(12))), "score_typical": float(2 ** (-ht / c(12)))})
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_parquet(os.path.join(CLEAN, "vn1_long.parquet"))
    df = df.sort_values(["unique_id", "week"]).reset_index(drop=True)
    nz = df[(df["sales"] > 0) & (df["revenue"] > 0)].reset_index(drop=True)
    res = {"n_cells_nonzero": int(len(nz))}

    # ---- cấp ô: luật, IQR, Isolation Forest trên toàn bộ 183 tuần (mô tả) ----
    rule = nz["is_spike"].to_numpy()
    iqr15_hi, iqr15_lo = iqr_flags(nz, 1.5)
    iqr3_hi, _ = iqr_flags(nz, 3.0)
    X = cell_features(nz)
    iso = IsolationForest(n_estimators=200, max_samples=256, contamination=IF_CONTAM, random_state=SEED, n_jobs=-1).fit(X)
    score = -iso.score_samples(X)
    iso_all = iso.predict(X) == -1
    iso_hi = iso_all & (X["rev_vs_median"].to_numpy() > 0)
    res["cell_methods"] = {"luat_20_lan_trung_vi": describe(rule, nz), "iqr_1.5_tren": describe(iqr15_hi, nz), "iqr_1.5_duoi": describe(iqr15_lo, nz),
                           "iqr_3_tren": describe(iqr3_hi, nz), "iforest_tat_ca": describe(iso_all, nz), "iforest_phia_tren": describe(iso_hi, nz)}
    res["iforest_direction"] = {"share_low_side": float((iso_all & ~iso_hi).sum() / max(iso_all.sum(), 1)),
                                "share_by_driver": {c: float((iso_all & (X[c].abs() == X.abs().max(axis=1))).sum() / max(iso_all.sum(), 1)) for c in X.columns}}
    meths = {"Luật 20×": rule, "IQR 1,5": iqr15_hi, "IQR 3": iqr3_hi, "IForest (trên)": iso_hi}
    res["jaccard"] = {a: {b: jaccard(meths[a], meths[b]) for b in meths} for a in meths}
    res["overlap_with_rule"] = {k: {"share_of_method_also_rule": float((v & rule).sum() / max(v.sum(), 1)),
                                    "share_of_rule_caught": float((v & rule).sum() / max(rule.sum(), 1))} for k, v in meths.items()}
    flags = nz[["unique_id", "week"]].copy()
    flags["rule20"], flags["iqr15"], flags["iqr3"], flags["iforest"], flags["iforest_score"] = rule, iqr15_hi, iqr3_hi, iso_hi, score
    flags.to_parquet(os.path.join(OUT, "ngoai_lai_o.parquet"), index=False)

    # ---- cấp chuỗi: DBSCAN trên 11 con số ở mốc 1 ----
    f1 = pd.read_parquet(os.path.join(CLEAN, "clusters", "features_origin1.parquet"))
    e = f1[f1["eligibility"] == "eligible"].reset_index(drop=True)
    Z = e[FEATS11].astype(float)
    Z = Z.fillna(Z.median())
    Z = Z.clip(Z.quantile(0.01), Z.quantile(0.99), axis=1)
    Z = ((Z - Z.mean()) / Z.std()).to_numpy()
    mpts = 2 * Z.shape[1]
    kd = np.sort(NearestNeighbors(n_neighbors=mpts).fit(Z).kneighbors(Z)[0][:, -1])
    eps_grid = [float(np.quantile(kd, q)) for q in (0.80, 0.90, 0.95, 0.98)]
    scan = []
    for q, eps in zip((0.80, 0.90, 0.95, 0.98), eps_grid):
        lab = DBSCAN(eps=eps, min_samples=mpts).fit_predict(Z)
        sizes = pd.Series(lab[lab >= 0]).value_counts().sort_values(ascending=False)
        scan.append({"quantile": q, "eps": eps, "n_clusters": int(sizes.size), "noise_share": float((lab == -1).mean()),
                     "largest_cluster_share": float(sizes.iloc[0] / len(lab)) if sizes.size else 0.0})
    eps = eps_grid[2]                                # chọn eps tại phân vị 95 của khoảng cách k-láng giềng (điểm gãy của đường k-distance)
    lab = DBSCAN(eps=eps, min_samples=mpts).fit_predict(Z)
    e["dbscan"] = lab
    noise = e["dbscan"] == -1
    prof = lambda d: {"n": int(len(d)), "share_series": float(len(d) / len(e)), "share_rev52": float(d["rev52"].sum() / e["rev52"].sum()),
                      **{c: float(d[c].median()) for c in ("zero_share", "adi", "cv2", "rev52", "price_median", "q4_share", "price_cv", "trend")},
                      "label_A": d["label_A"].value_counts(normalize=True).round(3).to_dict(),
                      "label_B": d["label_B"].value_counts(normalize=True).round(3).to_dict(),
                      "share_seller0": float(d["unique_id"].str.startswith("0_").mean())}
    res["dbscan"] = {"min_pts": mpts, "eps": eps, "scan": scan, "n_clusters": int(lab.max() + 1),
                     "noise": prof(e[noise]), "core": prof(e[~noise]),
                     "why_noise_top_features": {c: float(np.abs(Z[noise.to_numpy(), i]).mean() / np.abs(Z[~noise.to_numpy(), i]).mean())
                                                for i, c in enumerate(FEATS11)}}
    # chuỗi nhiễu có nhiều cờ ô hơn không?
    cell_rate = flags.groupby("unique_id")[["rule20", "iqr15", "iforest"]].mean()
    j = e.set_index("unique_id").join(cell_rate)
    res["dbscan"]["cell_flag_rate"] = {"noise": j[j["dbscan"] == -1][["rule20", "iqr15", "iforest"]].mean().to_dict(),
                                       "core": j[j["dbscan"] != -1][["rule20", "iqr15", "iforest"]].mean().to_dict()}

    # ---- phép thử tác động lên dự báo ----
    M = matrices(df)
    impact = {}
    for meth in ("none", "rule20", "iqr1.5", "iqr3", "iforest"):
        impact[meth] = {}
        for name, origins in (("xac_thuc_2022", VAL_ORIGINS), ("kiem_tra_2023", TEST_ORIGINS)):
            cache = {o: mean13_with_cap(M, o, flags_before(M, o, meth)) for o in origins}
            impact[meth][name] = vn1_score(M, origins, lambda o: cache[o])
        print(meth, {k: round(v["diem_vn1"] * 100, 2) for k, v in impact[meth].items()}, flush=True)
    res["forecast_impact_mean13"] = impact

    # ---- bài tính tay ----
    res["hand"] = hand_examples(nz, f1)

    # ---- hình ----
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    mo = lambda m: nz.loc[m, "week"].dt.month.value_counts(normalize=True).reindex(range(1, 13), fill_value=0)
    for (lbl, m), c in zip(meths.items(), ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]):
        ax[0].plot(range(1, 13), mo(m) * 100, marker="o", label=lbl, color=c)
    ax[0].plot(range(1, 13), nz["week"].dt.month.value_counts(normalize=True).reindex(range(1, 13)) * 100, "k--", label="Mọi ô có bán")
    ax[0].set_title("Ô bị gắn cờ rơi vào tháng nào (%)"); ax[0].set_xticks(range(1, 13)); ax[0].legend(fontsize=8)
    ax[1].hist(score, bins=80, color="#8172b3"); thr = np.sort(score)[-int(len(score) * IF_CONTAM)]
    ax[1].axvline(thr, color="k", ls="--"); ax[1].set_title("Điểm bất thường Isolation Forest (vạch: ngưỡng 1%)")
    ax[2].plot(np.arange(len(kd)) / len(kd) * 100, kd, color="#4c72b0"); ax[2].axhline(eps, color="k", ls="--")
    ax[2].set_title(f"Khoảng cách tới láng giềng thứ {mpts} (eps = {eps:.2f})"); ax[2].set_xlabel("% chuỗi (xếp tăng dần)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig01_ba_phuong_phap.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(e.loc[~noise, "log_rev52"], e.loc[~noise, "zero_share"], s=3, alpha=0.3, label="Thuộc cụm", color="#4c72b0")
    ax.scatter(e.loc[noise, "log_rev52"], e.loc[noise, "zero_share"], s=6, alpha=0.8, label="Nhiễu DBSCAN (chuỗi ngoại lai)", color="#c44e52")
    ax.set_xlabel("log doanh thu 52 tuần"); ax.set_ylabel("Tỷ lệ tuần bán 0"); ax.legend(); ax.set_title("DBSCAN trên 6.954 chuỗi, mốc 2023-01-02")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig02_dbscan.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    names = {"none": "Không xử lý", "rule20": "Luật 20×", "iqr1.5": "IQR 1,5", "iqr3": "IQR 3", "iforest": "IForest"}
    xs = np.arange(len(names))
    for i, (k, c) in enumerate((("xac_thuc_2022", "#4c72b0"), ("kiem_tra_2023", "#dd8452"))):
        vals = [impact[m][k]["diem_vn1"] * 100 for m in names]
        b = ax.bar(xs + (i - 0.5) * 0.38, vals, 0.38, label=k.replace("_", " "), color=c)
        ax.bar_label(b, fmt="%.1f", fontsize=8)
    ax.set_xticks(xs, list(names.values())); ax.set_ylabel("Điểm VN1"); ax.set_ylim(50, None); ax.legend()
    ax.set_title("Trung bình 13 tuần, thay ô ngoại lai bằng mức thường: điểm VN1")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig03_tac_dong_du_bao.png"), dpi=130); plt.close(fig)

    h = res["hand"]["iqr"]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(range(12), h["values"], color=["#c44e52" if x in h["outliers_1.5"] else "#4c72b0" for x in h["values"]])
    for y_, s_ in ((h["q1"], "Q1"), (h["q3"], "Q3"), (h["upper_1.5"], "Q3 + 1,5·IQR")):
        ax.axhline(y_, ls="--", color="k", lw=0.8); ax.text(11.6, y_, s_, fontsize=8, va="bottom", ha="right")
    ax.set_xticks(range(12), [w[5:] for w in h["weeks"]], rotation=45, fontsize=7); ax.set_ylabel("Số lượng bán")
    ax.set_title(f"Bài tính tay IQR: chuỗi {h['unique_id']}, 12 tuần có bán gần nhất trước 2023-01-02")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig04_tinh_tay_iqr.png"), dpi=130); plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("cell_methods", "jaccard")}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
