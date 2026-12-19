"""Chương 7 – Hệ thống phân loại trên dữ liệu VN1: quý tới chuỗi có bán không (nhị phân) và kết cục quý tới (4 lớp).

Chạy:  python scripts/15_phan_loai.py      (2-4 phút, CPU; cần 01 đã chạy)
Ghi:   reports/phan_loai/results.json, loi_mau.csv, fig01..fig04 *.png

Mỗi mẫu là một (chuỗi, mốc dự báo); đặc trưng chỉ dùng các tuần trước mốc; nhãn đo trên 13 tuần sau mốc.
  Lớp dương (nhị phân): "quý tới không bán gì". Đúng lớp này thì nhà bán hàng không nhập hàng cho chuỗi đó.
  4 lớp: không bán / giảm từ 50% / ổn định / tăng từ 50% (so với 13 tuần trước mốc).
Chia theo thời gian: huấn luyện 6 mốc 2021-2022 (kết cục trước mốc 105), xác thực mốc 118 (chọn siêu tham số, ngưỡng),
kiểm tra 4 mốc 2023 (chấm một lần).
Mô hình: baseline luật (ngừng bán >= 13 tuần), hồi quy logistic, cây quyết định, rừng ngẫu nhiên, HistGradientBoosting.
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN = os.path.join(ROOT, "clean")
OUT = os.path.join(ROOT, "reports", "phan_loai")
H = 13
TRAIN_O, VAL_O, TEST_O = [40, 53, 66, 79, 92, 105], [118], [131, 144, 157, 170]
C_FP, C_FN_RATE = 0.30, 0.70 * (0.0625 + 0.25)   # đoán sai "không bán": mất lãi gộp 30%; nhập hàng mà cả quý không bán: giá vốn × (giữ hàng 1 quý + 25% rủi ro thanh lý)
CLASSES4 = ["không bán", "giảm ≥50%", "ổn định", "tăng ≥50%"]
FEATS = ["age", "zero_run", "nz4", "nz13", "nz52", "log_last", "log_m4", "log_m13", "log_m52", "ratio_13_52", "log_max13", "adi", "cv2",
         "price_rel", "q4_share", "q_next", "seller0", "log_client_size"]


def load():
    df = pd.read_parquet(os.path.join(CLEAN, "vn1_long.parquet"))
    weeks = pd.DatetimeIndex(sorted(df["week"].unique()))
    ids = np.sort(df["unique_id"].unique())
    piv = lambda col: df.pivot(index="unique_id", columns="week", values=col).reindex(index=ids, columns=weeks)
    meta = df.groupby("unique_id").agg(client=("client", "first"), start=("history_start_week", "first")).loc[ids]
    start = np.searchsorted(weeks.values, meta["start"].values)
    R = piv("revenue").fillna(0.0).to_numpy()
    hist = np.arange(len(weeks))[None, :] >= start[:, None]
    return {"R": R, "Rh": np.where(hist, R, 0.0), "Q": np.where(hist, piv("sales").fillna(0.0).to_numpy(), 0.0), "P": piv("price").to_numpy(),
            "start": start, "weeks": weeks, "ids": ids, "client": meta["client"].to_numpy()}


def samples(D, o):
    Rh, Q = D["Rh"], D["Q"]
    ex = D["start"] < o
    age = np.where(ex, o - D["start"], 0)
    nzq = Q[:, :o] > 0
    n_nz = nzq.sum(axis=1)
    last = np.where(n_nz > 0, o - 1 - np.argmax(nzq[:, ::-1], axis=1), -1)
    zr = np.where(n_nz > 0, o - 1 - last, age)
    win = lambda w: Rh[:, max(0, o - w):o]
    with np.errstate(all="ignore"):
        mean_nz = Q[:, :o].sum(axis=1) / n_nz
        cv2 = np.nan_to_num(((Q[:, :o] ** 2).sum(axis=1) / n_nz - mean_nz ** 2) / mean_nz ** 2, nan=0.0)
        adi = np.nan_to_num(age / n_nz, nan=age.astype(float), posinf=age.astype(float))
        m4, m13 = win(4).sum(1) / np.maximum(np.minimum(4, age), 1), win(13).sum(1) / np.maximum(np.minimum(13, age), 1)
        m52 = win(52).sum(1) / np.maximum(np.minimum(52, age), 1)
        pr = np.nan_to_num(D["P"][:, o - 1] / np.nanmedian(D["P"][:, max(0, o - 52):o], axis=1), nan=1.0)
        q4 = np.isin(D["weeks"][max(0, o - 52):o].month, [10, 11, 12])
        q4s = np.nan_to_num(win(52)[:, q4].sum(1) / win(52).sum(1), nan=0.0)
    cs = pd.Series(m52).groupby(D["client"]).transform("sum").to_numpy()
    X = pd.DataFrame({"age": age, "zero_run": zr, "nz4": (Q[:, o - 4:o] > 0).sum(1), "nz13": (Q[:, o - 13:o] > 0).sum(1),
                      "nz52": (Q[:, max(0, o - 52):o] > 0).sum(1), "log_last": np.log1p(Rh[:, o - 1]), "log_m4": np.log1p(m4),
                      "log_m13": np.log1p(m13), "log_m52": np.log1p(m52), "ratio_13_52": np.where(m52 > 0, m13 / np.maximum(m52, 1e-9), 0),
                      "log_max13": np.log1p(win(13).max(1)), "adi": np.minimum(adi, 60), "cv2": np.minimum(cv2, 20), "price_rel": np.clip(pr, 0, 5),
                      "q4_share": q4s, "q_next": (D["weeks"][min(o + 6, len(D["weeks"]) - 1)].month - 1) // 3 + 1,
                      "seller0": (D["client"] == 0).astype(int), "log_client_size": np.log1p(cs)})
    nxt = D["R"][:, o:o + H].sum(1)
    last13 = Rh[:, o - 13:o].sum(1)
    y4 = np.where(nxt <= 0, 0, np.where((last13 > 0) & (nxt <= 0.5 * last13), 1, np.where((last13 > 0) & (nxt >= 1.5 * last13), 3,
                                                                                         np.where(last13 > 0, 2, 3))))
    X["avg_hist"] = Rh[:, :o].sum(1) / np.maximum(age, 1)
    X["y"], X["y4"], X["rev_next"], X["unique_id"], X["origin"] = (nxt <= 0).astype(int), y4, nxt, D["ids"], str(D["weeks"][o].date())
    return X[ex & (age >= 1)].reset_index(drop=True)


def metrics(y, p, prob):
    return {"accuracy": accuracy_score(y, p), "balanced_acc": balanced_accuracy_score(y, p), "precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p), "f1": f1_score(y, p), "roc_auc": roc_auc_score(y, prob) if prob is not None else None,
            "pr_auc": average_precision_score(y, prob) if prob is not None else None, "mcc": matthews_corrcoef(y, p), "kappa": cohen_kappa_score(y, p)}


def biz_cost(d, p):
    """FP: đoán không bán nhưng có bán -> không nhập hàng, mất lãi gộp trên doanh thu quý tới.
       FN: đoán có bán nhưng không bán -> vẫn nhập hàng theo mức bán thường (13 × doanh thu tuần trung bình của lịch sử), hàng đọng cả quý."""
    fp = (p == 1) & (d["y"] == 0)
    fn = (p == 0) & (d["y"] == 1)
    order = d["avg_hist"] * H
    return float((d.loc[fp, "rev_next"] * C_FP).sum() + (order[fn] * C_FN_RATE).sum())


def main():
    os.makedirs(OUT, exist_ok=True)
    D = load()
    tr = pd.concat([samples(D, o) for o in TRAIN_O], ignore_index=True)
    va = pd.concat([samples(D, o) for o in VAL_O], ignore_index=True)
    te = pd.concat([samples(D, o) for o in TEST_O], ignore_index=True)
    res = {"n": {"train": len(tr), "val": len(va), "test": len(te)},
           "ty_le_lop_duong": {"train": float(tr["y"].mean()), "val": float(va["y"].mean()), "test": float(te["y"].mean())}}
    Xtr, Xva, Xte = tr[FEATS], va[FEATS], te[FEATS]

    # ---- tinh chỉnh siêu tham số trên mốc xác thực (PR-AUC) ----
    grids = {"Hồi quy logistic": [{"C": c} for c in (0.01, 0.1, 1.0)],
             "Cây quyết định": [{"max_depth": d, "min_samples_leaf": 50} for d in (4, 6, 8, 12)],
             "Rừng ngẫu nhiên": [{"n_estimators": 200, "max_depth": d, "min_samples_leaf": 20} for d in (8, 14)],
             "HistGradientBoosting": [{"learning_rate": lr, "max_leaf_nodes": l} for lr in (0.05, 0.1) for l in (15, 63)]}
    make = {"Hồi quy logistic": lambda p: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", **p)),
            "Cây quyết định": lambda p: DecisionTreeClassifier(class_weight="balanced", random_state=0, **p),
            "Rừng ngẫu nhiên": lambda p: RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=0, **p),
            "HistGradientBoosting": lambda p: HistGradientBoostingClassifier(max_iter=300, class_weight="balanced", random_state=0, **p)}
    tuned, models = {}, {}
    for name, grid in grids.items():
        best = None
        for prm in grid:
            m = make[name](prm).fit(Xtr, tr["y"])
            s = average_precision_score(va["y"], m.predict_proba(Xva)[:, 1])
            tuned.setdefault(name, []).append({"params": prm, "pr_auc_val": float(s)})
            if best is None or s > best[0]:
                best = (s, prm)
        t0 = time.time()
        models[name] = make[name](best[1]).fit(pd.concat([Xtr, Xva]), pd.concat([tr["y"], va["y"]]))
        tuned[name] = {"luoi": tuned[name], "chon": best[1], "thoi_gian_huan_luyen_s": time.time() - t0}
        print(name, best, flush=True)
    res["tinh_chinh"] = tuned

    # ---- chấm trên kiểm tra ----
    table, probs = {}, {}
    base_pred = (te["zero_run"] >= 13).astype(int)
    table["Baseline: ngừng bán ≥ 13 tuần"] = metrics(te["y"], base_pred, None) | {"chi_phi": biz_cost(te, base_pred.to_numpy())}
    table["Baseline: luôn đoán có bán"] = metrics(te["y"], np.zeros(len(te), int), None) | {"chi_phi": biz_cost(te, np.zeros(len(te), int))}
    for name, m in models.items():
        pr = m.predict_proba(Xte)[:, 1]
        probs[name] = pr
        table[name] = metrics(te["y"], (pr >= 0.5).astype(int), pr) | {"chi_phi": biz_cost(te, (pr >= 0.5).astype(int))}
    res["bang_do_do_test"] = table
    best_name = max(models, key=lambda k: table[k]["pr_auc"])
    res["mo_hinh_tot_nhat"] = best_name
    # độ ổn định: F1 và PR-AUC từng quý
    res["on_dinh_theo_quy"] = {n: {o: {"f1": float(f1_score(d["y"], (probs[n][d.index] >= 0.5).astype(int))),
                                       "pr_auc": float(average_precision_score(d["y"], probs[n][d.index]))} for o, d in te.groupby("origin")}
                               for n in models}
    # ngưỡng theo chi phí: chọn trên mốc xác thực bằng mô hình huấn luyện trên tập huấn luyện
    mv = make[best_name](tuned[best_name]["chon"]).fit(Xtr, tr["y"])
    pv = mv.predict_proba(Xva)[:, 1]
    ths = np.round(np.arange(0.05, 0.96, 0.05), 2)
    cv = [biz_cost(va, (pv >= t).astype(int)) for t in ths]
    t_star = float(ths[int(np.argmin(cv))])
    t_f1 = float(ths[int(np.argmax([f1_score(va["y"], (pv >= t).astype(int)) for t in ths]))])
    pb = probs[best_name]
    res["nguong"] = {"chon_theo_chi_phi_tren_val": t_star, "chon_theo_f1_tren_val": t_f1,
                     "test_0.5": table[best_name] | {"nguong": 0.5},
                     "test_chi_phi": metrics(te["y"], (pb >= t_star).astype(int), pb) | {"chi_phi": biz_cost(te, (pb >= t_star).astype(int)), "nguong": t_star},
                     "test_f1": metrics(te["y"], (pb >= t_f1).astype(int), pb) | {"chi_phi": biz_cost(te, (pb >= t_f1).astype(int)), "nguong": t_f1},
                     "duong_chi_phi_val": dict(zip(map(str, ths), cv)),
                     "doanh_thu_quy_toi_test": float(te["rev_next"].sum())}
    pred = (pb >= t_star).astype(int)
    res["ma_tran_nham_lan"] = confusion_matrix(te["y"], pred).tolist()
    # mức quan trọng (permutation, nhanh) của mô hình tốt nhất
    from sklearn.inspection import permutation_importance
    sub = te.sample(20000, random_state=0)
    pi = permutation_importance(models[best_name], sub[FEATS], sub["y"], scoring="average_precision", n_repeats=3, random_state=0, n_jobs=-1)
    res["muc_quan_trong"] = dict(sorted(zip(FEATS, pi.importances_mean.round(4).tolist()), key=lambda kv: -kv[1]))

    # ---- 10 mẫu sai: tốn nhiều tiền nhất ----
    te["prob"], te["pred"] = pb, pred
    te["chi_phi_mau"] = np.where((pred == 1) & (te["y"] == 0), te["rev_next"] * C_FP, np.where((pred == 0) & (te["y"] == 1), te["avg_hist"] * H * C_FN_RATE, 0))
    wrong = te[te["pred"] != te["y"]].sort_values("chi_phi_mau", ascending=False).head(10)
    cols = ["unique_id", "origin", "y", "prob", "zero_run", "age", "nz13", "nz52", "log_m13", "log_m52", "ratio_13_52", "q4_share", "avg_hist", "rev_next", "chi_phi_mau"]
    w = wrong[cols].copy()
    w["m13_tuan"], w["m52_tuan"] = np.expm1(w["log_m13"]), np.expm1(w["log_m52"])
    w.to_csv(os.path.join(OUT, "loi_mau.csv"), index=False, encoding="utf-8-sig")
    res["muoi_mau_sai"] = w.drop(columns=["log_m13", "log_m52"]).to_dict("records")
    res["loai_loi"] = {"FP": int(((pred == 1) & (te["y"] == 0)).sum()), "FN": int(((pred == 0) & (te["y"] == 1)).sum())}

    # ---- 4 lớp ----
    m4 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, class_weight="balanced", random_state=0)
    m4.fit(pd.concat([Xtr, Xva]), pd.concat([tr["y4"], va["y4"]]))
    p4 = m4.predict(Xte)
    lr4 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(pd.concat([Xtr, Xva]), pd.concat([tr["y4"], va["y4"]]))
    pl4 = lr4.predict(Xte)
    b4 = np.where(te["zero_run"] >= 13, 0, 2)
    mc = lambda yp: {"macro_f1": f1_score(te["y4"], yp, average="macro"), "balanced_acc": balanced_accuracy_score(te["y4"], yp),
                     "mcc": matthews_corrcoef(te["y4"], yp), "kappa": cohen_kappa_score(te["y4"], yp), "accuracy": accuracy_score(te["y4"], yp),
                     "f1_tung_lop": dict(zip(CLASSES4, f1_score(te["y4"], yp, average=None).round(3).tolist()))}
    res["bon_lop"] = {"phan_bo_test": dict(zip(CLASSES4, np.bincount(te["y4"], minlength=4) / len(te))),
                      "Baseline: ngừng bán ≥ 13 tuần → không bán, còn lại ổn định": mc(b4), "Hồi quy logistic": mc(pl4), "HistGradientBoosting": mc(p4),
                      "ma_tran": confusion_matrix(te["y4"], p4).tolist()}

    # ---- hình ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for n, c in zip(models, ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]):
        f_, t_, _ = roc_curve(te["y"], probs[n]); ax[0].plot(f_, t_, color=c, label=f"{n} (AUC {table[n]['roc_auc']:.3f})")
        p_, r_, _ = precision_recall_curve(te["y"], probs[n]); ax[1].plot(r_, p_, color=c, label=f"{n} (AP {table[n]['pr_auc']:.3f})")
    bt = table["Baseline: ngừng bán ≥ 13 tuần"]
    ax[0].plot(1 - recall_score(1 - te["y"], 1 - base_pred), bt["recall"], "k*", ms=12, label="Baseline luật")
    ax[1].plot(bt["recall"], bt["precision"], "k*", ms=12, label="Baseline luật")
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8); ax[1].axhline(te["y"].mean(), color="k", ls=":", lw=0.8)
    ax[0].set_xlabel("Tỷ lệ dương giả (FPR)"); ax[0].set_ylabel("Recall (TPR)"); ax[0].set_title("ROC, 4 quý 2023")
    ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("Precision–Recall, lớp dương = quý tới không bán")
    for a in ax: a.legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig01_roc_pr.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    cm = np.array(res["ma_tran_nham_lan"])
    ax[0].imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, f"{cm[i, j]:,}".replace(",", "."), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax[0].set_xticks([0, 1], ["Đoán: có bán", "Đoán: không bán"]); ax[0].set_yticks([0, 1], ["Thật: có bán", "Thật: không bán"])
    ax[0].set_title(f"{best_name}, ngưỡng {t_star:.2f}")
    cm4 = np.array(res["bon_lop"]["ma_tran"]); cmn = cm4 / cm4.sum(1, keepdims=True)
    ax[1].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax[1].text(j, i, f"{cmn[i, j] * 100:.0f}%", ha="center", va="center", color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    ax[1].set_xticks(range(4), CLASSES4, fontsize=8, rotation=20); ax[1].set_yticks(range(4), CLASSES4, fontsize=8)
    ax[1].set_title("4 lớp, HistGradientBoosting (tỷ lệ theo hàng)")
    ax[2].plot(ths, np.array(cv) / va["rev_next"].sum() * 100, "o-"); ax[2].axvline(t_star, color="#c44e52", ls="--")
    ax[2].set_xlabel("Ngưỡng xác suất"); ax[2].set_ylabel("Chi phí, % doanh thu quý tới"); ax[2].set_title("Chọn ngưỡng theo chi phí (mốc xác thực)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig02_ma_tran_va_nguong.png"), dpi=130); plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print(json.dumps({k: res[k] for k in ("n", "ty_le_lop_duong", "bang_do_do_test", "nguong", "loai_loi", "bon_lop")}, ensure_ascii=False, indent=1, default=str)[:7000])


if __name__ == "__main__":
    main()
