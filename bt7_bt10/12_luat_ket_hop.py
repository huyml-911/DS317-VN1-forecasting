"""Chương 9 – Luật kết hợp trên dữ liệu VN1, cách lưu luật và kế hoạch cập nhật.

Chạy:  python scripts/12_luat_ket_hop.py      (1-3 phút; cần 01 đã chạy; phần A3 cần 07 đã chạy)
Ghi:   reports/luat_ket_hop/results.json, luat_trang_thai.csv, luat_san_pham.csv, rules_schema.sql, fig01..fig03 *.png

Hai bài toán khai phá luật (Apriori tự viết, tập mục tối đa 3 phần tử ở vế trái):
  A. Luật trạng thái -> kết cục: mỗi giao dịch là một (chuỗi, mốc dự báo). Mục là trạng thái của chuỗi tại mốc
     (kiểu bán, số tuần ngừng bán, tuổi, xu hướng, giá, mùa vụ, quý tới) và kết cục trong 13 tuần sau mốc
     (không bán gì / tăng từ 50% / giảm từ 50%). Khai phá trên 6 mốc đến hết 2022, kiểm lại trên 4 mốc 2023.
     A3: dùng các luật "-> không bán" có độ tin cậy cao để đặt dự báo bằng 0, đo điểm VN1 trên 2023.
  B. Luật sản phẩm đi kèm: giỏ = một kho trong một tuần, mục = sản phẩm có bán. Khai phá trong từng kho
     (độ hỗ trợ và lift tính theo các tuần của chính kho đó, để không bị lift ảo do sản phẩm chỉ có ở một kho).
"""
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN = os.path.join(ROOT, "clean")
OUT = os.path.join(ROOT, "reports", "luat_ket_hop")
H = 13
MINE_ORIGINS = [53, 66, 79, 92, 105, 118]      # kết cục của mốc 118 kết thúc ở tuần 130 < mốc kiểm tra đầu tiên 131
TEST_ORIGINS = [131, 144, 157, 170]
MIN_SUP, MIN_CONF, MIN_LIFT, MAX_LEN = 0.01, 0.3, 1.5, 3
OUTCOMES = ["KQ: không bán", "KQ: tăng ≥50%", "KQ: giảm ≥50%"]


# ---------------------------------------------------------------- dữ liệu dạng ma trận
def load():
    df = pd.read_parquet(os.path.join(CLEAN, "vn1_long.parquet"))
    weeks = pd.DatetimeIndex(sorted(df["week"].unique()))
    ids = np.sort(df["unique_id"].unique())
    piv = lambda col: df.pivot(index="unique_id", columns="week", values=col).reindex(index=ids, columns=weeks)
    meta = df.groupby("unique_id").agg(client=("client", "first"), warehouse=("warehouse", "first"), product=("product", "first"),
                                       start=("history_start_week", "first")).loc[ids]
    start = np.searchsorted(weeks.values, meta["start"].values)
    R = piv("revenue").fillna(0.0).to_numpy()
    hist = np.arange(len(weeks))[None, :] >= start[:, None]
    return {"R": R, "Rh": np.where(hist, R, 0.0), "Q": np.where(hist, piv("sales").fillna(0.0).to_numpy(), 0.0),
            "P": piv("price").to_numpy(), "F": piv("is_flat_period").fillna(False).to_numpy(dtype=bool),
            "spike": piv("is_spike").fillna(False).to_numpy(dtype=bool), "start": start, "weeks": weeks, "ids": ids, "meta": meta}


def transactions(D, o):
    """Một dòng cho mỗi chuỗi đã ra mắt trước mốc o: các mục trạng thái (bool) và kết cục."""
    Rh, Q = D["Rh"], D["Q"]
    ex = D["start"] < o
    age = np.where(ex, o - D["start"], 0)
    nzq = Q[:, :o] > 0
    n_nz = nzq.sum(axis=1)
    last = np.where(n_nz > 0, o - 1 - np.argmax(nzq[:, ::-1], axis=1), -1)
    zr = np.where(n_nz > 0, o - 1 - last, age)
    with np.errstate(all="ignore"):
        mean_nz = Q[:, :o].sum(axis=1) / n_nz
        cv2 = ((Q[:, :o] ** 2).sum(axis=1) / n_nz - mean_nz ** 2) / mean_nz ** 2
        adi = age / n_nz
        m13 = Rh[:, o - 13:o].sum(axis=1)
        m52 = Rh[:, max(0, o - 52):o].sum(axis=1) / np.maximum(np.minimum(52, age), 1) * 13
        p_now = D["P"][:, o - 1]
        p_med = np.nanmedian(D["P"][:, max(0, o - 52):o], axis=1)
        q4 = np.isin(D["weeks"][max(0, o - 52):o].month, [10, 11, 12])
        r52 = Rh[:, max(0, o - 52):o]
        q4s = r52[:, q4].sum(axis=1) / r52.sum(axis=1)
    sb = np.where(adi < 1.32, np.where(cv2 < 0.49, "smooth", "erratic"), np.where(cv2 < 0.49, "intermittent", "lumpy"))
    grp = np.where(age < 26, "hàng mới", np.where(zr >= 26, "ngừng bán", sb))
    nxt = D["R"][:, o:o + H].sum(axis=1)
    q_next = (D["weeks"][o + 6].month - 1) // 3 + 1 if o + 6 < len(D["weeks"]) else 4
    it = {}
    for g in ("smooth", "erratic", "intermittent", "lumpy", "hàng mới", "ngừng bán"):
        it[f"Kiểu: {g}"] = grp == g
    for lo, hi, nm in ((0, 0, "0"), (1, 3, "1–3"), (4, 12, "4–12"), (13, 25, "13–25")):      # ≥26 tuần trùng với "Kiểu: ngừng bán"
        it[f"Ngừng bán {nm} tuần"] = (zr >= lo) & (zr <= hi)
    it["Tuổi 26–52 tuần"], it["Tuổi >52 tuần"] = (age >= 26) & (age <= 52), age > 52       # <26 tuần trùng với "Kiểu: hàng mới"
    ratio = np.where(m52 > 0, m13 / m52, np.nan)
    it["Xu hướng: tăng"] = ratio > 1.25
    it["Xu hướng: giảm"] = ratio < 0.8
    it["Xu hướng: đi ngang"] = (ratio >= 0.8) & (ratio <= 1.25)
    pr = p_now / p_med
    it["Giá: đang giảm ≥10%"] = pr < 0.9
    it["Giá: đang tăng ≥10%"] = pr > 1.1
    it["Mùa vụ Q4 (≥40% doanh thu ở Q4)"] = (age >= 52) & (q4s >= 0.4)
    it["Có tuần đột biến trong 52 tuần"] = D["spike"][:, max(0, o - 52):o].any(axis=1)
    it["Nhà bán hàng 0"] = (D["meta"]["client"] == 0).to_numpy()
    it["Quy mô: top 20% doanh thu"] = m52 >= np.nanquantile(m52[ex & (m52 > 0)], 0.8)
    it[f"Quý tới: Q{q_next}"] = np.ones(len(ex), dtype=bool)
    it["KQ: không bán"] = nxt <= 0
    it["KQ: tăng ≥50%"] = (m13 > 0) & (nxt >= 1.5 * m13)
    it["KQ: giảm ≥50%"] = (m13 > 0) & (nxt > 0) & (nxt <= 0.5 * m13)
    T = pd.DataFrame({k: np.asarray(v, dtype=bool) for k, v in it.items()})
    T["_row"], T["_origin"] = np.arange(len(ex)), o
    return T[ex].reset_index(drop=True)


# ---------------------------------------------------------------- Apriori
def apriori_rules(T, items, consequents, min_sup=MIN_SUP, min_conf=MIN_CONF, min_lift=MIN_LIFT, max_len=MAX_LEN):
    """Tập mục phổ biến theo Apriori (cấp k chỉ sinh từ cấp k-1 phổ biến), rồi sinh luật X -> y với y là một kết cục."""
    B = T[items].to_numpy()
    n = len(B)
    col = {c: i for i, c in enumerate(items)}
    sup1 = B.mean(axis=0)
    level = [frozenset([c]) for c in items if sup1[col[c]] >= min_sup and c not in consequents]
    freq = {s: sup1[col[next(iter(s))]] for s in level}
    allfreq = dict(freq)
    stats = {"n_transactions": int(n), "frequent_by_size": {1: len(level)}}
    for k in range(2, max_len + 1):
        cand = set()
        for a, b in itertools.combinations(level, 2):
            u = a | b
            if len(u) == k and all(frozenset(s) in freq for s in itertools.combinations(u, k - 1)):
                cand.add(u)
        level, freq = [], {}
        for c in cand:
            s = B[:, [col[x] for x in c]].all(axis=1).mean()
            if s >= min_sup:
                level.append(c); freq[c] = s
        allfreq.update(freq)
        stats["frequent_by_size"][k] = len(level)
        if not level:
            break
    rows = []
    for X, sx in allfreq.items():
        mx = B[:, [col[x] for x in X]].all(axis=1)
        for y in consequents:
            my = B[:, col[y]]
            sxy = (mx & my).mean()
            if sxy < min_sup:
                continue
            conf = sxy / sx
            lift = conf / my.mean()
            if conf >= min_conf and lift >= min_lift:
                rows.append({"antecedent": " & ".join(sorted(X)), "consequent": y, "len": len(X), "support": sxy, "confidence": conf,
                             "lift": lift, "n_match": int(mx.sum())})
    R = pd.DataFrame(rows)
    if len(R):
        R = prune_redundant(R)
    return R.sort_values(["consequent", "lift"], ascending=[True, False]).reset_index(drop=True) if len(R) else R, stats


def prune_redundant(R):
    """Bỏ luật dài hơn mà không tăng độ tin cậy quá 2 điểm % so với một luật con cùng vế phải."""
    keep = []
    best = {(r.antecedent, r.consequent): r.confidence for r in R.itertuples()}
    for r in R.itertuples():
        parts = r.antecedent.split(" & ")
        sub = [" & ".join(sorted(s)) for k in range(1, len(parts)) for s in itertools.combinations(parts, k)]
        if any((s, r.consequent) in best and r.confidence <= best[(s, r.consequent)] + 0.02 for s in sub):
            continue
        keep.append(r.Index)
    return R.loc[keep]


def evaluate_rules(R, T):
    """Độ hỗ trợ, độ tin cậy, lift của các luật đã khai phá, đo lại trên tập giao dịch T (không khai phá lại)."""
    out = []
    for r in R.itertuples():
        mx = T[r.antecedent.split(" & ")].all(axis=1).to_numpy()
        my = T[r.consequent].to_numpy()
        conf = (mx & my).sum() / mx.sum() if mx.sum() else np.nan
        out.append({"support_new": float((mx & my).mean()), "confidence_new": float(conf), "lift_new": float(conf / my.mean()) if my.mean() else np.nan,
                    "n_match_new": int(mx.sum())})
    return pd.concat([R.reset_index(drop=True), pd.DataFrame(out)], axis=1)


# ---------------------------------------------------------------- B: sản phẩm đi kèm trong từng kho
def product_rules(D, week_lo, week_hi, min_sup=0.2, min_conf=0.8, min_lift=1.5, min_weeks=26):
    """Luật cặp sản phẩm A -> B trong cùng kho, theo tuần. Chỉ đếm các tuần CẢ HAI sản phẩm đã ra mắt, để hai sản phẩm
    cùng ra mắt một lúc không tạo luật ảo (trước ngày ra mắt thì đương nhiên cùng không bán)."""
    meta = D["meta"]
    rows = []
    wk = np.arange(week_lo, week_hi)
    sold = D["Q"][:, week_lo:week_hi] > 0
    alive = wk[None, :] >= D["start"][:, None]
    for wh, idx in meta.reset_index().groupby("warehouse").indices.items():
        if len(idx) < 2:
            continue
        S, A = sold[idx].astype(np.int32), alive[idx].astype(np.int32)
        N = A @ A.T                                  # số tuần cả hai cùng đã ra mắt
        co = S @ S.T                                 # số tuần cả hai cùng bán
        SA = S @ A.T                                 # SA[a, b]: số tuần a bán trong lúc b đã ra mắt
        with np.errstate(all="ignore"):
            sa, sb, sab = SA / N, SA.T / N, co / N
            conf = sab / sa
            lift = conf / sb
        ok = (N >= min_weeks) & (sab >= min_sup) & (conf >= min_conf) & (lift >= min_lift) & (sa <= 0.9) & (sb <= 0.9)
        np.fill_diagonal(ok, False)
        for a, b in zip(*np.nonzero(ok)):
            rows.append({"warehouse": int(wh), "client": int(meta["client"].iloc[idx[a]]), "A": D["ids"][idx[a]], "B": D["ids"][idx[b]],
                         "support": float(sab[a, b]), "confidence": float(conf[a, b]), "lift": float(lift[a, b]), "n_weeks": int(N[a, b])})
    return pd.DataFrame(rows)


def recheck_product_rules(P, D, week_lo, week_hi):
    pos = {u: i for i, u in enumerate(D["ids"])}
    sold = D["Q"][:, week_lo:week_hi] > 0
    out = []
    for r in P.itertuples():
        a, b = sold[pos[r.A]], sold[pos[r.B]]
        conf = (a & b).sum() / a.sum() if a.sum() else np.nan
        out.append({"confidence_new": conf, "lift_new": conf / b.mean() if b.mean() else np.nan, "support_new": (a & b).mean()})
    return pd.concat([P.reset_index(drop=True), pd.DataFrame(out)], axis=1)


SCHEMA_SQL = """-- Lưu luật kết hợp: một bảng chiều cho luật (mỗi phiên bản một dòng), một bảng sự kiện cho kết quả theo dõi.
-- Nối vào lược đồ hình sao của kho dữ liệu dự báo (dim_tuan, dim_chuoi, dim_phien_ban_mo_hinh).
CREATE TABLE dim_luat (
    luat_id          VARCHAR(40) PRIMARY KEY,      -- băm của (vế trái, vế phải, loại luật)
    phien_ban        INTEGER     NOT NULL,         -- tăng 1 mỗi lần khai phá lại
    loai             VARCHAR(20) NOT NULL,         -- 'trang_thai' | 'san_pham'
    ve_trai          TEXT        NOT NULL,         -- danh sách mục, nối bằng ' & ', sắp xếp chữ cái
    ve_phai          VARCHAR(60) NOT NULL,
    so_muc_ve_trai   SMALLINT    NOT NULL,
    do_ho_tro        DECIMAL(6,4) NOT NULL,        -- trên cửa sổ khai phá
    do_tin_cay       DECIMAL(6,4) NOT NULL,
    lift             DECIMAL(8,3) NOT NULL,
    so_giao_dich     INTEGER     NOT NULL,
    cua_so_tu        DATE        NOT NULL,         -- cửa sổ dữ liệu dùng để khai phá
    cua_so_den       DATE        NOT NULL,
    hieu_luc_tu      DATE        NOT NULL,         -- ngày luật bắt đầu được dùng
    hieu_luc_den     DATE,                         -- NULL = còn hiệu lực
    trang_thai       VARCHAR(12) NOT NULL,         -- 'dang_dung' | 'theo_doi' | 'loai_bo'
    tham_so          JSON                          -- min_sup, min_conf, min_lift, max_len
);

CREATE TABLE fact_luat_theo_doi (                  -- một dòng cho mỗi luật x kỳ kiểm tra
    luat_id          VARCHAR(40) REFERENCES dim_luat(luat_id),
    tuan_id          INTEGER     NOT NULL,         -- khóa tới dim_tuan (tuần đầu của kỳ)
    so_khop          INTEGER,                      -- số giao dịch khớp vế trái
    so_dung          INTEGER,                      -- số giao dịch khớp cả hai vế
    do_tin_cay_ky    DECIMAL(6,4),
    lift_ky          DECIMAL(8,3),
    PRIMARY KEY (luat_id, tuan_id)
);

CREATE TABLE bridge_chuoi_luat (                   -- chuỗi nào đang khớp luật nào tại mốc nào (dùng làm đặc trưng / giải thích dự báo)
    chuoi_id         VARCHAR(40),
    luat_id          VARCHAR(40) REFERENCES dim_luat(luat_id),
    moc_tuan_id      INTEGER,
    PRIMARY KEY (chuoi_id, luat_id, moc_tuan_id)
);
"""


def main():
    os.makedirs(OUT, exist_ok=True)
    D = load()
    weeks = D["weeks"]
    res = {"params": {"min_support": MIN_SUP, "min_confidence": MIN_CONF, "min_lift": MIN_LIFT, "max_len": MAX_LEN,
                      "mine_origins": [str(weeks[o].date()) for o in MINE_ORIGINS], "test_origins": [str(weeks[o].date()) for o in TEST_ORIGINS]}}

    # ---- A. trạng thái -> kết cục ----
    Tm = pd.concat([transactions(D, o) for o in MINE_ORIGINS], ignore_index=True)
    Tt = pd.concat([transactions(D, o) for o in TEST_ORIGINS], ignore_index=True)
    items = [c for c in Tm.columns if not c.startswith("_")]
    res["A_base_rates"] = {"khai_pha": {y: float(Tm[y].mean()) for y in OUTCOMES}, "kiem_tra": {y: float(Tt[y].mean()) for y in OUTCOMES},
                           "n_khai_pha": int(len(Tm)), "n_kiem_tra": int(len(Tt)), "n_items": len(items) - len(OUTCOMES)}
    R, stats = apriori_rules(Tm, items, OUTCOMES)
    res["A_stats"] = stats
    E = evaluate_rules(R, Tt)
    E["sup_A"] = E["support"] / E["confidence"]
    E["sup_B"] = E["consequent"].map(lambda y: float(Tm[y].mean()))
    E["kulc"] = 0.5 * (E["confidence"] + E["support"] / E["sup_B"])
    E["ir"] = (E["sup_A"] - E["sup_B"]).abs() / (E["sup_A"] + E["sup_B"] - E["support"])
    E["conf_drop"] = E["confidence"] - E["confidence_new"]
    E["giu"] = (E["conf_drop"] <= 0.10) & (E["lift_new"] >= 1.2)
    E["luat_id"] = [f"TT-{i:04d}" for i in range(len(E))]
    E.to_csv(os.path.join(OUT, "luat_trang_thai.csv"), index=False, encoding="utf-8-sig")
    res["A_n_rules"] = {y: int((E["consequent"] == y).sum()) for y in OUTCOMES}
    res["A_stability"] = {"share_kept": float(E["giu"].mean()), "median_conf_drop": float(E["conf_drop"].median()),
                          "corr_conf": float(np.corrcoef(E["confidence"], E["confidence_new"])[0, 1]) if len(E) > 2 else None,
                          "by_consequent": {y: {"n": int((d := E[E["consequent"] == y]).shape[0]), "kept": float(d["giu"].mean()) if len(d) else None,
                                                "median_conf": float(d["confidence"].median()) if len(d) else None,
                                                "median_conf_new": float(d["confidence_new"].median()) if len(d) else None}
                                            for y in OUTCOMES}}
    top = {}
    for y in OUTCOMES:
        d = E[E["consequent"] == y].sort_values(["confidence", "support"], ascending=False).head(6)
        top[y] = d[["luat_id", "antecedent", "support", "confidence", "lift", "kulc", "ir", "n_match", "confidence_new", "lift_new", "giu"]].to_dict("records")
    res["A_top_rules"] = top

    # ---- A2. Apriori (tự viết, mlxtend) và FP-Growth (mlxtend): thời gian, số tập phổ biến, số luật theo minsup ----
    import time
    from mlxtend.frequent_patterns import apriori as mx_apriori, fpgrowth as mx_fpgrowth, association_rules
    bool_df = Tm[items].astype(bool)
    comp = []
    for ms in (0.10, 0.05, 0.02, 0.01, 0.005):
        row = {"minsup": ms}
        t0 = time.time(); Rr, _ = apriori_rules(Tm, items, OUTCOMES, min_sup=ms); row["apriori_tu_viet_s"] = time.time() - t0
        row["so_luat_kq_tu_viet"] = int(len(Rr))
        for nm, fn in (("apriori_mlxtend", mx_apriori), ("fpgrowth_mlxtend", mx_fpgrowth)):
            t0 = time.time(); fi_ = fn(bool_df, min_support=ms, use_colnames=True, max_len=MAX_LEN + 1); row[nm + "_s"] = time.time() - t0
            row[nm + "_so_tap"] = int(len(fi_))
        ar = association_rules(fi_, metric="confidence", min_threshold=MIN_CONF)
        row["so_luat_moi_ve_phai"] = int((ar["lift"] >= MIN_LIFT).sum())
        comp.append(row)
        print(row, flush=True)
    res["A2_so_sanh_thuat_toan"] = comp

    # ---- A3. dùng luật "-> không bán" để sửa dự báo của bản cuối ----
    fc_path = os.path.join(ROOT, "reports", "forecast_v2", "forecasts_test_v2.parquet")
    if os.path.exists(fc_path):
        fc = pd.read_parquet(fc_path)
        strong = E[(E["consequent"] == "KQ: không bán") & (E["confidence"] >= 0.6)]
        res["A3_rule_override"] = {"n_rules_used": int(len(strong)), "rules": strong["antecedent"].tolist()}
        per = {"truoc": [], "sau": []}
        pos = {u: i for i, u in enumerate(D["ids"])}
        n_zeroed = []
        for o in TEST_ORIGINS:
            T = transactions(D, o)
            hit = np.zeros(len(T), dtype=bool)
            for a in strong["antecedent"]:
                hit |= T[a.split(" & ")].all(axis=1).to_numpy()
            zero_ids = set(D["ids"][T.loc[hit, "_row"]])
            d = fc[fc["origin"] == weeks[o]].copy()
            valid = ~D["F"][[pos[u] for u in d["unique_id"]], (o + d["h"].to_numpy() - 1)]
            d = d[valid]
            after = np.where(d["unique_id"].isin(zero_ids), 0.0, d["forecast"])
            for k, f_ in (("truoc", d["forecast"].to_numpy()), ("sau", after)):
                e = f_ - d["actual"].to_numpy()
                a = d["actual"].sum()
                per[k].append(np.abs(e).sum() / a + abs(e.sum()) / a)
            n_zeroed.append({"moc": str(weeks[o].date()), "so_chuoi_dat_0": int(len(zero_ids)),
                             "du_bao_bi_xoa_pct": float(d.loc[d["unique_id"].isin(zero_ids), "forecast"].sum() / d["forecast"].sum()),
                             "doanh_thu_that_cua_chuoi_bi_xoa_pct": float(d.loc[d["unique_id"].isin(zero_ids), "actual"].sum() / d["actual"].sum())})
        res["A3_rule_override"].update({"vn1_truoc": float(np.mean(per["truoc"])), "vn1_sau": float(np.mean(per["sau"])),
                                        "theo_moc_truoc": per["truoc"], "theo_moc_sau": per["sau"], "chi_tiet": n_zeroed})

    # ---- B. sản phẩm đi kèm ----
    cut = int(np.searchsorted(weeks.values, np.datetime64("2023-01-02")))
    P = product_rules(D, 0, cut)
    if len(P):
        P = recheck_product_rules(P, D, cut, len(weeks))
        P["conf_drop"] = P["confidence"] - P["confidence_new"]
        P["giu"] = (P["conf_drop"] <= 0.10) & (P["lift_new"] >= 1.2)
        P["luat_id"] = [f"SP-{i:05d}" for i in range(len(P))]
        P.sort_values("lift", ascending=False).to_csv(os.path.join(OUT, "luat_san_pham.csv"), index=False, encoding="utf-8-sig")
        res["B"] = {"n_rules": int(len(P)), "n_warehouses": int(P["warehouse"].nunique()), "n_clients": int(P["client"].nunique()),
                    "n_products_in_rules": int(pd.concat([P["A"], P["B"]]).nunique()),
                    "median_support": float(P["support"].median()), "median_conf": float(P["confidence"].median()), "median_lift": float(P["lift"].median()),
                    "share_kept_2023": float(P["giu"].mean()), "median_conf_new": float(P["confidence_new"].median()),
                    "share_same_product_other_wh": None,
                    "top": P.sort_values(["lift", "confidence"], ascending=False).head(8)[["luat_id", "warehouse", "client", "A", "B", "support", "confidence", "lift", "confidence_new", "lift_new"]].to_dict("records"),
                    "rules_per_client": P["client"].value_counts().head(5).to_dict()}
    with open(os.path.join(OUT, "rules_schema.sql"), "w", encoding="utf-8") as f:
        f.write(SCHEMA_SQL)

    # ---- hình ----
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for y, c in zip(OUTCOMES, ["#c44e52", "#55a868", "#4c72b0"]):
        d = E[E["consequent"] == y]
        ax.scatter(d["confidence"], d["confidence_new"], s=12 + 300 * d["support"], alpha=0.6, label=f"{y} ({len(d)})", color=c)
    ax.plot([0.4, 1], [0.4, 1], "k--", lw=0.8); ax.plot([0.4, 1], [0.3, 0.9], ":", color="grey", lw=0.8)
    ax.set_xlabel("Độ tin cậy khi khai phá (2021–2022)"); ax.set_ylabel("Độ tin cậy kiểm lại trên 2023")
    ax.set_title("Luật trạng thái → kết cục: có giữ được sang năm sau?"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig01_on_dinh_luat.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    d = E.sort_values("lift", ascending=False).groupby("consequent").head(4)
    lab = [f"{a}  ⇒  {c.replace('KQ: ', '')}" for a, c in zip(d["antecedent"], d["consequent"])]
    ax.barh(range(len(d)), d["lift"], color="#8172b3"); ax.set_yticks(range(len(d)), lab, fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("Lift"); ax.set_title("Luật có lift cao nhất theo từng kết cục")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig02_top_lift.png"), dpi=130); plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print(json.dumps({k: res[k] for k in res if k not in ("A_top_rules",)}, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
