"""Chương 8 – phần bổ sung theo bài tập về nhà: tính Silhouette, Purity, Entropy, PSI trên bộ dữ liệu nhỏ (tính tay được),
và so sánh K-means với DBSCAN trên dữ liệu đồ án.

Chạy:  python scripts/11b_ngoai_lai_bo_sung.py     (vài giây; cần 03 và 11 đã chạy)
Ghi:   reports/ngoai_lai/bo_sung.json
"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_samples, silhouette_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "ngoai_lai")
FEATS11 = ["zero_share", "log_adi", "log_cv2", "log_mean_nz", "log_rev52", "seasonal_strength", "trend", "log_recency",
           "log_price", "price_cv", "q4_share"]


def purity_entropy(clusters, labels):
    t = pd.crosstab(pd.Series(clusters, name="cum"), pd.Series(labels, name="nhan"))
    n = t.values.sum()
    purity = t.max(axis=1).sum() / n
    p = t.div(t.sum(axis=1), axis=0)
    h = -(p * np.log2(p.where(p > 0))).sum(axis=1)
    ent = (t.sum(axis=1) / n * h).sum()
    return float(purity), float(ent), t, h


def psi(e, a):
    e, a = np.asarray(e, float), np.asarray(a, float)
    terms = (a - e) * np.log(a / e)
    return float(terms.sum()), terms.tolist()


def main():
    R = json.load(open(os.path.join(OUT, "results.json"), encoding="utf-8"))
    f1 = pd.read_parquet(os.path.join(ROOT, "clean", "clusters", "features_origin1.parquet"))
    f4 = pd.read_parquet(os.path.join(ROOT, "clean", "clusters", "features_origin4.parquet"))
    out = {}

    # ---------- (1) bộ dữ liệu nhỏ: 8 chuỗi của bài tính tay DBSCAN ----------
    pts = pd.DataFrame(R["hand"]["dbscan"]["points"])
    lab = f1.set_index("unique_id").loc[pts["unique_id"], "label_A"].tolist()
    pts["kieu_ban"] = lab
    XY = pts[["x", "y"]].to_numpy()
    km = KMeans(n_clusters=3, n_init=20, random_state=0).fit(XY)
    # đặt tên cụm theo thứ tự xuất hiện để dễ đọc
    order = {c: i + 1 for i, c in enumerate(dict.fromkeys(km.labels_))}
    cl = np.array([order[c] for c in km.labels_])
    pts["cum_kmeans"] = cl
    D = np.sqrt(((XY[:, None] - XY[None]) ** 2).sum(-1))
    sil = silhouette_samples(XY, cl)
    detail = []
    for i in range(len(pts)):
        same = [j for j in range(len(pts)) if cl[j] == cl[i] and j != i]
        a = D[i, same].mean() if same else 0.0
        others = {c: D[i, cl == c].mean() for c in set(cl) if c != cl[i]}
        bc = min(others, key=others.get)
        detail.append({"diem": pts["name"][i], "cum": int(cl[i]), "a": float(a), "b": float(others[bc]), "cum_gan_nhat": int(bc),
                       "s": float(sil[i]), "khoang_cach_cung_cum": [round(float(D[i, j]), 2) for j in same],
                       "khoang_cach_cum_gan": [round(float(D[i, j]), 2) for j in np.flatnonzero(cl == bc)]})
    pur, ent, tab, hk = purity_entropy(cl, lab)
    out["nho"] = {"points": pts.to_dict("records"), "kmeans_k": 3, "silhouette": detail, "silhouette_tb": float(sil.mean()),
                  "purity": pur, "entropy": ent, "bang_cheo": tab.to_dict(), "H_cum": hk.to_dict(), "centers": km.cluster_centers_.round(2).tolist()}
    # PSI tay: tỷ lệ 4 kiểu bán giữa mốc 1 (02/01/2023) và mốc 4 (02/10/2023), trên chuỗi đủ điều kiện
    groups = ["smooth", "erratic", "intermittent", "lumpy"]
    e_ = f1[f1["eligibility"] == "eligible"]["label_A"].value_counts(normalize=True).reindex(groups)
    a_ = f4[f4["eligibility"] == "eligible"]["label_A"].value_counts(normalize=True).reindex(groups)
    p, terms = psi(e_.values, a_.values)
    out["psi_kieu_ban"] = {"nhom": groups, "E_moc1": e_.round(4).tolist(), "A_moc4": a_.round(4).tolist(), "thanh_phan": terms, "psi": p}
    # PSI của cụm K-means BT5 giữa mốc 1 và mốc 4
    eb = f1[f1["eligibility"] == "eligible"]["label_B"].value_counts(normalize=True)
    ab = f4[f4["eligibility"] == "eligible"]["label_B"].value_counts(normalize=True).reindex(eb.index).fillna(1e-4)
    out["psi_cum_kmeans"] = {"psi": psi(eb.values, ab.values)[0], "E": eb.round(4).to_dict(), "A": ab.round(4).to_dict()}

    # ---------- (2) K-means và DBSCAN trên 6.954 chuỗi của đồ án ----------
    e = f1[f1["eligibility"] == "eligible"].reset_index(drop=True)
    Z = e[FEATS11].astype(float)
    Z = Z.fillna(Z.median()).clip(Z.quantile(0.01), Z.quantile(0.99), axis=1)
    Z = ((Z - Z.mean()) / Z.std()).to_numpy()
    rows = {}
    for name, fn in (("K-means, k = 5", lambda: KMeans(n_clusters=5, n_init=10, random_state=0).fit_predict(Z)),
                     ("K-means, k = 3", lambda: KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(Z)),
                     (f"DBSCAN, eps = {R['dbscan']['eps']:.2f}, minPts = {R['dbscan']['min_pts']}",
                      lambda: DBSCAN(eps=R["dbscan"]["eps"], min_samples=R["dbscan"]["min_pts"]).fit_predict(Z)),
                     (f"DBSCAN, eps = {R['dbscan']['scan'][0]['eps']:.2f}, minPts = {R['dbscan']['min_pts']}",
                      lambda: DBSCAN(eps=R["dbscan"]["scan"][0]["eps"], min_samples=R["dbscan"]["min_pts"]).fit_predict(Z))):
        t0 = time.time()
        L = fn()
        sec = time.time() - t0
        core = L >= 0
        k = len(set(L[core]))
        r = {"thoi_gian_s": sec, "so_cum": k, "ty_le_nhieu": float((~core).mean())}
        if k >= 2:
            r.update({"silhouette": float(silhouette_score(Z[core], L[core], sample_size=4000, random_state=0)),
                      "davies_bouldin": float(davies_bouldin_score(Z[core], L[core])), "calinski_harabasz": float(calinski_harabasz_score(Z[core], L[core]))})
        pu, en, _, _ = purity_entropy(L[core], e.loc[core, "label_A"])
        r.update({"purity_vs_kieu_ban": pu, "entropy_vs_kieu_ban": en, "ari_vs_kieu_ban": float(adjusted_rand_score(e.loc[core, "label_A"], L[core]))})
        rows[name] = r
    out["so_sanh"] = rows
    with open(os.path.join(OUT, "bo_sung.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
