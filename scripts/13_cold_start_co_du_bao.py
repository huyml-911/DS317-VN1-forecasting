"""Bước 2 cold-start: co dự báo của chuỗi mới về mức bán của (nhà bán hàng, kho) theo tuổi chuỗi.

Chạy:  python scripts/13_cold_start_co_du_bao.py     (lần đầu khoảng 8 phút để huấn luyện cây cho 4 mốc xác thực; sau đó vài giây)
Ghi vào reports/cold_start/:  co_du_bao.json, co_du_bao.md

Phương pháp (đơn giản, dự báo phẳng 13 tuần cho chuỗi mới thật có tuổi 1-25 tuần, không gồm nhà bán hàng 0):
    dự báo = w x (mức của chính chuỗi) + (1 - w) x c x (mức của nhóm),   w = tuổi / (tuổi + k)
  mức của chính chuỗi : trung bình doanh thu tuần trên các tuần đã có (tối đa 13 tuần gần nhất)
  mức của nhóm        : trung bình mức 13 tuần của các chuỗi đã từ 26 tuần cùng (nhà bán hàng, kho); thiếu thì lấy theo nhà bán hàng, rồi toàn bộ
  k, c                : chọn trên 4 mốc XÁC THỰC 2022 (lưới nhỏ), rồi chấm 4 mốc KIỂM TRA 2023 đúng một lần
Hai biến thể được đăng ký trước: "co" (chỉ dùng công thức trên) và "co + cây" (trung bình 0,5/0,5 với dự báo của cây trộn);
biến thể nào tốt hơn trên xác thực thì là biến thể được chọn. Chuỗi khác giữ nguyên dự báo của cây trộn.
Điều kiện dừng đã đặt trước: nếu trên xác thực, ở tuổi 1-12, phương pháp được chọn không hơn naive ít nhất 3 điểm VN1 thì coi là không đạt.
"""
import importlib.util
import itertools
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("s12", os.path.join(ROOT, "scripts", "12_cold_start_danh_gia.py"))
s12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s12)
v2, base, H, OUT, fmt = s12.v2, s12.base, s12.H, s12.OUT, s12.fmt
GRID_K = [0, 1, 2, 3, 4, 6, 8, 12, 16]
GRID_C = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25]


def blend_tree(T, tag, weights):
    comp_map = {"moi": "gbm_mean", "trung_vi": "gbm_median", "naive": "naive", "mean13": "mean13", "tsb_a0.2": "tsb_a0.2"}
    GR = ["smooth", "erratic", "intermittent", "lumpy", "new"]
    b = np.zeros_like(T[f"{tag}|actual"])
    for code, name in enumerate(GR):
        m = T[f"{tag}|group"] == code
        for comp, w in weights[name].items():
            if w > 0:
                b[m] += w * T[f"{tag}|{comp_map[comp]}"][m]
    return b


def own_and_prior(o, D):
    """Mức của chính chuỗi và mức của nhóm (nhà bán hàng, kho) tại mốc o, chỉ dùng tuần < o."""
    st = base.series_state(o, D)
    age, exists = st["age"], st["exists"]
    lvl = base.wmean(D["Rh"], o, 13, age)
    est = exists & (age >= 26)
    n_wh = D["wh"].max() + 1
    cw = D["client"] * n_wh + D["wh"]

    def mean_by(code):
        n = code.max() + 1
        s = np.bincount(code[est], weights=lvl[est], minlength=n); c = np.bincount(code[est], minlength=n)
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)
    p = mean_by(cw)[cw]
    p = np.where(np.isnan(p), mean_by(D["client"])[D["client"]], p)
    p = np.where(np.isnan(p), lvl[est].mean(), p)
    return age, exists, lvl, p


def vn1_pair(f, a, mask):
    f = np.where(mask, f, 0.0); a = np.where(mask, a, 0.0)
    tot = a.sum()
    if tot <= 0:
        return None
    e = f - a
    return float(np.abs(e).sum() / tot), float(e.sum() / tot)


def main():
    D, ids, weeks, seller0 = base.load_data()
    n = len(ids)
    res = json.load(open(os.path.join(ROOT, "reports", "forecast_v2", "results.json"), encoding="utf-8"))
    weights = res["chosen"]["blend_weights"]
    VAL, TEST = v2.VAL_ORIGINS, v2.TEST_ORIGINS
    sets = {}
    for name, origins, fname in (("val", VAL, "du_bao_cay_val.npz"), ("test", TEST, "du_bao_cay.npz")):
        T = s12.tree_forecasts(D, ids, weeks, origins, fname)
        tags = [str(weeks[o].date()) for o in origins]
        rows = []
        for o, tag in zip(origins, tags):
            age, exists, lvl, prior = own_and_prior(o, D)
            young = exists & ~seller0 & (age >= 1) & (age <= 25)
            rows.append({"o": o, "tag": tag, "A": T[f"{tag}|actual"], "V": T[f"{tag}|valid"], "age": age, "exists": exists, "lvl": lvl, "prior": prior,
                         "young": young, "tree": blend_tree(T, tag, weights), "naive": T[f"{tag}|naive"]})
        sets[name] = rows

    def shrink_fc(r, k, c, variant):
        w = r["age"] / (r["age"] + k) if k > 0 else np.ones(n)
        flat = w * r["lvl"] + (1 - w) * c * r["prior"]
        f = np.repeat(flat[:, None], H, axis=1)
        if variant == "co_cay":
            f = 0.5 * f + 0.5 * r["tree"]
        return f

    def forecasts(r, k, c, variant):
        """Dự báo đầy đủ: cây trộn, thay phần chuỗi mới thật bằng dự báo co."""
        return np.where(r["young"][:, None], shrink_fc(r, k, c, variant), r["tree"])

    def seg_scores(rows, fn, mask_fn):
        out = []
        for r in rows:
            p = vn1_pair(fn(r), r["A"], mask_fn(r)[:, None] & r["V"])
            if p:
                out.append(p[0] + abs(p[1]))
        return float(np.mean(out))

    union = lambda r: r["young"]
    b12 = lambda r: r["young"] & (r["age"] <= 12)
    b1325 = lambda r: r["young"] & (r["age"] >= 13)

    # ---------------- GIAI ĐOẠN 1: chọn tham số trên xác thực 2022 ----------------
    val = sets["val"]
    grid = []
    for k, c in itertools.product(GRID_K, GRID_C):
        if k == 0 and c != GRID_C[0]:
            continue
        for variant in ("co", "co_cay"):
            s = seg_scores(val, lambda r: forecasts(r, k, c, variant), union)
            grid.append({"k": k, "c": c, "bien_the": variant, "diem_xac_thuc_1_25": s})
    grid.sort(key=lambda g: g["diem_xac_thuc_1_25"])
    best = grid[0]
    val_base = {"naive": seg_scores(val, lambda r: r["naive"], union), "cay_tron": seg_scores(val, lambda r: r["tree"], union)}
    val_own = min((g for g in grid if g["k"] == 0), key=lambda g: g["diem_xac_thuc_1_25"])   # chỉ dùng mức của chính chuỗi
    best_f = lambda r: forecasts(r, best["k"], best["c"], best["bien_the"])
    val_12 = {"naive": seg_scores(val, lambda r: r["naive"], b12), "cay_tron": seg_scores(val, lambda r: r["tree"], b12),
              "chon": seg_scores(val, best_f, b12)}
    gate_ok = val_12["chon"] <= val_12["naive"] - 0.03

    # ---------------- GIAI ĐOẠN 2: chấm kiểm tra 2023 một lần ----------------
    test = sets["test"]
    k, c, variant = best["k"], best["c"], best["bien_the"]
    F_new = lambda r: forecasts(r, k, c, variant)
    out = {"chon": best, "xac_thuc": {"co_so": val_base, "tuoi_1_12": val_12, "chi_dung_muc_chinh_chuoi": val_own, "dat_dieu_kien_dung": bool(gate_ok)},
           "top5_xac_thuc": grid[:5]}
    seg_res = {}
    for name, mf in (("moi_1_12", b12), ("moi_13_25", b1325), ("moi_1_25", union)):
        rec = {}
        for label, fn in (("naive", lambda r: r["naive"]), ("cay_tron", lambda r: r["tree"]), ("co_du_bao", F_new)):
            avg = seg_scores(test, fn, mf)
            sa = se = sae = 0.0
            for r in test:
                mk = mf(r)[:, None] & r["V"]
                a_ = np.where(mk, r["A"], 0.0); e_ = np.where(mk, fn(r), 0.0) - a_
                sa += a_.sum(); se += e_.sum(); sae += np.abs(e_).sum()
            rec[label] = {"vn1_tb_moc": avg, "vn1_gop": sae / sa + abs(se / sa), "mae_gop": sae / sa, "bias_gop": se / sa}
        seg_res[name] = rec
    out["kiem_tra_theo_nhom"] = seg_res
    # tổng thể
    def overall(fn):
        s = []
        for r in test:
            a_ = np.where(r["V"], r["A"], 0.0); e = np.where(r["V"], fn(r), 0.0) - a_
            s.append((np.abs(e).sum() + abs(e.sum())) / a_.sum())
        return float(np.mean(s))
    out["kiem_tra_tong"] = {"cay_tron": overall(lambda r: r["tree"]), "co_du_bao": overall(F_new)}
    # theo từng mốc (nhóm 1-25)
    per = []
    for r in test:
        a = vn1_pair(r["tree"], r["A"], r["young"][:, None] & r["V"]); b = vn1_pair(F_new(r), r["A"], r["young"][:, None] & r["V"])
        per.append({"moc": r["tag"], "so_chuoi": int(r["young"].sum()), "cay_tron": a[0] + abs(a[1]), "co_du_bao": b[0] + abs(b[1])})
    out["kiem_tra_theo_moc_1_25"] = per
    # các biến thể khác (chỉ để tham khảo, KHÔNG dùng để chọn)
    alt = {}
    for v_ in ("co", "co_cay"):
        alt[v_] = {"nhom_1_25": seg_scores(test, lambda r: forecasts(r, k, c, v_), union), "tong": overall(lambda r: forecasts(r, k, c, v_))}
    out["bien_the_tham_khao_kiem_tra"] = alt
    json.dump(out, open(os.path.join(OUT, "co_du_bao.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_md(out)
    print(open(os.path.join(OUT, "co_du_bao.md"), encoding="utf-8").read())


def pc(new, old):
    return f"{(new - old) / old * 100:+.1f}%".replace(".", ",")


def pts(new, old):
    return f"{(new - old) * 100:+.1f}".replace(".", ",")


def write_md(o):
    b = o["chon"]; xv = o["xac_thuc"]; t = o["kiem_tra_theo_nhom"]; tot = o["kiem_tra_tong"]
    vname = "co + cây (0,5/0,5)" if b["bien_the"] == "co_cay" else "chỉ co"
    md = ["# Bước 2 cold-start: co dự báo về mức của nhóm (nhà bán hàng, kho)", "",
          "Sinh bởi `scripts/13_cold_start_co_du_bao.py`. Điểm VN1 x 100, thấp hơn là tốt hơn. Áp dụng cho chuỗi mới thật tuổi 1-25 tuần (không gồm nhà bán hàng 0).", "",
          "## 1. Chọn trên xác thực 2022", "",
          "| | Giá trị |", "|---|---|", f"| Biến thể được chọn | {vname} |", f"| k (tuổi nào thì tin chính chuỗi một nửa) | {b['k']} |", f"| c (hệ số mức nhóm) | {fmt(b['c'], 2)} |",
          f"| Điểm xác thực nhóm 1-25 tuần: naive / cây trộn / được chọn | {fmt(xv['co_so']['naive']*100)} / {fmt(xv['co_so']['cay_tron']*100)} / {fmt(b['diem_xac_thuc_1_25']*100)} |",
          f"| Chỉ dùng mức của chính chuỗi (k = 0) | {fmt(xv['chi_dung_muc_chinh_chuoi']['diem_xac_thuc_1_25']*100)} |",
          f"| Điều kiện dừng: tuổi 1-12 hơn naive ít nhất 3 điểm trên xác thực | {'ĐẠT' if xv['dat_dieu_kien_dung'] else 'KHÔNG ĐẠT'} ({fmt(xv['tuoi_1_12']['chon']*100)} so với naive {fmt(xv['tuoi_1_12']['naive']*100)}) |", "",
          "## 2. Kết quả kiểm tra 2023 (chấm một lần)", "",
          "Trung bình 4 mốc (cách chấm chính thức):", "",
          "| Nhóm | Naive | Cây trộn (hiện tại) | Co dự báo | Đổi (điểm) | Đổi (%) |", "|---|---:|---:|---:|---:|---:|"]
    for key, name in (("moi_1_12", "Mới 1-12 tuần"), ("moi_13_25", "Mới 13-25 tuần"), ("moi_1_25", "Mới 1-25 tuần")):
        r = t[key]
        md.append(f"| {name} | {fmt(r['naive']['vn1_tb_moc']*100)} | {fmt(r['cay_tron']['vn1_tb_moc']*100)} | {fmt(r['co_du_bao']['vn1_tb_moc']*100)} | "
                  f"{pts(r['co_du_bao']['vn1_tb_moc'], r['cay_tron']['vn1_tb_moc'])} | {pc(r['co_du_bao']['vn1_tb_moc'], r['cay_tron']['vn1_tb_moc'])} |")
    md += ["", "Gộp 4 mốc theo doanh thu (ổn định hơn):", "", "| Nhóm | Naive | Cây trộn (hiện tại) | Co dự báo | Đổi (điểm) | Đổi (%) | Bias cây trộn | Bias co dự báo |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, name in (("moi_1_12", "Mới 1-12 tuần"), ("moi_13_25", "Mới 13-25 tuần"), ("moi_1_25", "Mới 1-25 tuần")):
        r = t[key]
        md.append(f"| {name} | {fmt(r['naive']['vn1_gop']*100)} | {fmt(r['cay_tron']['vn1_gop']*100)} | {fmt(r['co_du_bao']['vn1_gop']*100)} | "
                  f"{pts(r['co_du_bao']['vn1_gop'], r['cay_tron']['vn1_gop'])} | {pc(r['co_du_bao']['vn1_gop'], r['cay_tron']['vn1_gop'])} | "
                  f"{fmt(r['cay_tron']['bias_gop']*100)}% | {fmt(r['co_du_bao']['bias_gop']*100)}% |")
    md += ["", "## 3. Điểm tổng 2023", "", "| | Điểm tổng | Đổi (điểm) | Đổi (%) |", "|---|---:|---:|---:|",
           f"| Cây trộn (hiện tại) | {fmt(tot['cay_tron']*100, 2)} | | |",
           f"| Thay chuỗi mới 1-25 tuần bằng co dự báo | {fmt(tot['co_du_bao']*100, 2)} | {pts(tot['co_du_bao'], tot['cay_tron'])} | {pc(tot['co_du_bao'], tot['cay_tron'])} |", "",
           "## 4. Có ổn định giữa các mốc không (nhóm mới 1-25 tuần)", "", "| Mốc | Chuỗi | Cây trộn | Co dự báo | Đổi (điểm) |", "|---|---:|---:|---:|---:|"]
    for r in o["kiem_tra_theo_moc_1_25"]:
        md.append(f"| {r['moc']} | {r['so_chuoi']} | {fmt(r['cay_tron']*100)} | {fmt(r['co_du_bao']*100)} | {pts(r['co_du_bao'], r['cay_tron'])} |")
    a = o["bien_the_tham_khao_kiem_tra"]
    md += ["", "## 5. Biến thể khác (chỉ tham khảo, không dùng để chọn)", "", "| Biến thể | Nhóm 1-25 tuần | Điểm tổng |", "|---|---:|---:|",
           f"| Chỉ co | {fmt(a['co']['nhom_1_25']*100)} | {fmt(a['co']['tong']*100, 2)} |", f"| Co + cây (0,5/0,5) | {fmt(a['co_cay']['nhom_1_25']*100)} | {fmt(a['co_cay']['tong']*100, 2)} |", ""]
    open(os.path.join(OUT, "co_du_bao.md"), "w", encoding="utf-8").write("\n".join(md))


if __name__ == "__main__":
    main()
