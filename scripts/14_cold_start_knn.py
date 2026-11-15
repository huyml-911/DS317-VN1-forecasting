"""Bước 3 cold-start: dự báo analog kNN cho chuỗi mới thật tuổi 2-25 tuần (ý tưởng từ RAFT, ICML 2025 và TS-RAG, NeurIPS 2025).

Chạy:  python scripts/14_cold_start_knn.py        (cần cache cây của scripts/12 và 13; nếu chưa có sẽ huấn luyện lại, khoảng 8 phút)
Ghi vào reports/cold_start/:  knn.json, knn.md

Phương pháp, với chuỗi mới thật (không gồm nhà bán hàng 0) có tuổi a tuần tại mốc o (2 <= a <= 25):
  truy vấn   : doanh thu a tuần đầu của chính chuỗi, tính từ lần bán đầu tiên
  ứng viên   : chuỗi khác (không phải nhà bán hàng 0, không bị cụt trái) có ít nhất a + 13 tuần lịch sử trước o, nên đã biết 13 tuần
               ngay sau a tuần đầu của chúng (không dùng tuần nào từ o trở đi)
  độ giống   : khoảng cách Euclid giữa log(1 + doanh thu) của a tuần đầu, căn theo tuổi
  dự báo     : trung bình 13 tuần kế tiếp của K ứng viên gần nhất (tùy chọn: nhân tỷ lệ mức bán của chính chuỗi so với ứng viên)
  trộn       : dự báo cuối = lam x dự báo cây trộn + (1 - lam) x dự báo kNN
K, tùy chọn nhân tỷ lệ và lam chọn trên 4 mốc XÁC THỰC 2022. Chuỗi tuổi 1 và các nhóm khác giữ nguyên dự báo của cây trộn.
Điều kiện đặt trước: trên xác thực, nhóm tuổi 2-25 phải tốt hơn cây trộn ít nhất 2 điểm VN1; nếu không đạt thì KHÔNG chấm kiểm tra 2023.
"""
import importlib.util
import itertools
import json
import os

import numpy as np
from scipy.spatial.distance import cdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("s13", os.path.join(ROOT, "scripts", "13_cold_start_co_du_bao.py"))
s13 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s13)
s12, v2, base, H, OUT, fmt = s13.s12, s13.v2, s13.base, s13.H, s13.OUT, s13.fmt
AMIN, AMAX, KMAX, DELTA = 2, 25, 300, 5.0
GRID_K, GRID_LAM = [10, 30, 100, 300], [0.0, 0.25, 0.5, 0.75]
GATE = 0.02


def neighbours(o, D, seller0, age, exists):
    """Với mỗi tuổi a: chỉ số truy vấn, và với mỗi truy vấn là KMAX ứng viên gần nhất cùng 13 tuần kế tiếp của họ. Chỉ dùng tuần < o."""
    Rh, start = D["Rh"], D["start"]
    cand_ok = ~seller0 & (start > 0) & (start < o)
    info = {}
    for a in range(AMIN, AMAX + 1):
        q = np.flatnonzero(exists & ~seller0 & (age == a))
        c = np.flatnonzero(cand_ok & (o - start >= a + H))
        if len(q) == 0 or len(c) == 0:
            continue
        cols = np.arange(a)
        early_q = Rh[q[:, None], start[q][:, None] + cols]
        early_c = Rh[c[:, None], start[c][:, None] + cols]
        fut_idx = start[c][:, None] + a + np.arange(H)
        assert fut_idx.max() < o, "ứng viên không được dùng tuần từ mốc dự báo trở đi"
        fut = Rh[c[:, None], fut_idx]
        d = cdist(np.log1p(np.maximum(early_q, 0)), np.log1p(np.maximum(early_c, 0)))
        k = min(KMAX, len(c))
        top = np.argpartition(d, k - 1, axis=1)[:, :k]
        order = np.take_along_axis(d, top, axis=1).argsort(axis=1)
        top = np.take_along_axis(top, order, axis=1)
        info[a] = {"q": q, "top": top, "fut": fut, "mean_q": early_q.mean(axis=1), "mean_c": early_c.mean(axis=1)}
    return info


def knn_forecast(info, n, K, adjust):
    out = np.zeros((n, H)); covered = np.zeros(n, bool)
    for a, g in info.items():
        top = g["top"][:, :K]
        F = g["fut"][top]                                           # [nq, K, H]
        if adjust:
            r = np.clip((g["mean_q"][:, None] + DELTA) / (g["mean_c"][top] + DELTA), 0.25, 4.0)
            F = F * r[:, :, None]
        out[g["q"]] = F.mean(axis=1); covered[g["q"]] = True
    return out, covered


def main():
    D, ids, weeks, seller0 = base.load_data()
    n = len(ids)
    res = json.load(open(os.path.join(ROOT, "reports", "forecast_v2", "results.json"), encoding="utf-8"))
    W = res["chosen"]["blend_weights"]

    def make_rows(T, origins):
        rows = []
        for o in origins:
            tag = str(weeks[o].date())
            age, ex = T[f"{tag}|age"], T[f"{tag}|exists"]
            seg = ex & ~seller0 & (age >= AMIN) & (age <= AMAX)
            rows.append({"o": o, "tag": tag, "A": T[f"{tag}|actual"], "V": T[f"{tag}|valid"], "age": age, "seg": seg, "tree": s13.blend_tree(T, tag, W),
                         "naive": T[f"{tag}|naive"], "nb": neighbours(o, D, seller0, age, ex)})
        return rows
    val = make_rows(s12.tree_forecasts(D, ids, weeks, v2.VAL_ORIGINS, "du_bao_cay_val.npz"), v2.VAL_ORIGINS)

    def final(r, K, adjust, lam):
        kf, cov = knn_forecast(r["nb"], n, K, adjust)
        mix = lam * r["tree"] + (1 - lam) * kf
        return np.where((r["seg"] & cov)[:, None], mix, r["tree"])

    def seg_score(rows, fn, mask_fn=lambda r: r["seg"]):
        s = []
        for r in rows:
            p = s13.vn1_pair(fn(r), r["A"], mask_fn(r)[:, None] & r["V"])
            if p:
                s.append(p[0] + abs(p[1]))
        return float(np.mean(s))

    base_val = {"cay_tron": seg_score(val, lambda r: r["tree"]), "naive": seg_score(val, lambda r: r["naive"])}
    grid = []
    for K, adj, lam in itertools.product(GRID_K, (False, True), GRID_LAM):
        grid.append({"K": K, "nhan_ty_le": adj, "lam_cay": lam, "diem_xac_thuc": seg_score(val, lambda r: final(r, K, adj, lam))})
    grid.sort(key=lambda g: g["diem_xac_thuc"])
    best = grid[0]
    knn_only = min((g for g in grid if g["lam_cay"] == 0.0), key=lambda g: g["diem_xac_thuc"])
    gain = base_val["cay_tron"] - best["diem_xac_thuc"]
    out = {"chon": best, "top5_xac_thuc": grid[:5], "chi_knn_tot_nhat_xac_thuc": knn_only, "xac_thuc_co_so": base_val,
           "chenh_voi_cay_xac_thuc": gain, "dat_dieu_kien": bool(gain >= GATE), "da_cham_kiem_tra": False}

    if gain >= GATE:
        test = make_rows(s12.tree_forecasts(D, ids, weeks, v2.TEST_ORIGINS, "du_bao_cay.npz"), v2.TEST_ORIGINS)
        K, adj, lam = best["K"], best["nhan_ty_le"], best["lam_cay"]
        fn = lambda r: final(r, K, adj, lam)
        bins = (("2-4 tuần", 2, 4), ("5-12 tuần", 5, 12), ("13-25 tuần", 13, 25), ("2-25 tuần", 2, 25))
        t = {}
        for name, lo, hi in bins:
            mf = lambda r, lo=lo, hi=hi: r["seg"] & (r["age"] >= lo) & (r["age"] <= hi)
            rec = {}
            for label, f in (("naive", lambda r: r["naive"]), ("cay_tron", lambda r: r["tree"]), ("knn_mix", fn)):
                avg = seg_score(test, f, mf)
                sa = se = sae = 0.0
                for r in test:
                    mk = mf(r)[:, None] & r["V"]; a_ = np.where(mk, r["A"], 0.0); e_ = np.where(mk, f(r), 0.0) - a_
                    sa += a_.sum(); se += e_.sum(); sae += np.abs(e_).sum()
                rec[label] = {"vn1_tb_moc": avg, "vn1_gop": sae / sa + abs(se / sa), "bias_gop": se / sa}
            t[name] = rec
        def overall(f):
            s = []
            for r in test:
                a_ = np.where(r["V"], r["A"], 0.0); e = np.where(r["V"], f(r), 0.0) - a_
                s.append((np.abs(e).sum() + abs(e.sum())) / a_.sum())
            return float(np.mean(s))
        per = []
        for r in test:
            p0 = s13.vn1_pair(r["tree"], r["A"], r["seg"][:, None] & r["V"]); p1 = s13.vn1_pair(fn(r), r["A"], r["seg"][:, None] & r["V"])
            per.append({"moc": r["tag"], "so_chuoi": int(r["seg"].sum()), "cay_tron": p0[0] + abs(p0[1]), "knn_mix": p1[0] + abs(p1[1])})
        out.update({"da_cham_kiem_tra": True, "kiem_tra_theo_tuoi": t, "kiem_tra_tong": {"cay_tron": overall(lambda r: r["tree"]), "knn_mix": overall(fn)},
                    "kiem_tra_theo_moc": per})
    json.dump(out, open(os.path.join(OUT, "knn.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_md(out)
    print(open(os.path.join(OUT, "knn.md"), encoding="utf-8").read())


def write_md(o):
    pts, pc = s13.pts, s13.pc
    b, bv = o["chon"], o["xac_thuc_co_so"]
    md = ["# Bước 3 cold-start: analog kNN cho chuỗi mới thật tuổi 2-25 tuần", "",
          "Sinh bởi `scripts/14_cold_start_knn.py`. Điểm VN1 x 100, thấp hơn là tốt hơn. Không gồm nhà bán hàng 0 và chuỗi tuổi 1.", "",
          "## 1. Chọn trên xác thực 2022", "", "| | Giá trị |", "|---|---|",
          f"| K (số chuỗi giống nhất) | {b['K']} |", f"| Nhân tỷ lệ mức bán | {'có' if b['nhan_ty_le'] else 'không'} |",
          f"| Tỷ trọng cây trộn (phần còn lại là kNN) | {fmt(b['lam_cay'], 2)} |",
          f"| Điểm xác thực nhóm 2-25 tuần: naive / cây trộn / được chọn | {fmt(bv['naive']*100)} / {fmt(bv['cay_tron']*100)} / {fmt(b['diem_xac_thuc']*100)} |",
          f"| Chỉ dùng kNN (không trộn cây), tốt nhất trên xác thực | {fmt(o['chi_knn_tot_nhat_xac_thuc']['diem_xac_thuc']*100)} (K = {o['chi_knn_tot_nhat_xac_thuc']['K']}) |",
          f"| Điều kiện đặt trước: tốt hơn cây trộn ít nhất 2 điểm trên xác thực | **{'ĐẠT' if o['dat_dieu_kien'] else 'KHÔNG ĐẠT'}** (chênh {fmt(o['chenh_voi_cay_xac_thuc']*100)} điểm) |", ""]
    if not o["da_cham_kiem_tra"]:
        md += ["Theo quy tắc đặt trước, **không chấm kiểm tra 2023** vì điều kiện không đạt.", ""]
    else:
        md += ["## 2. Kết quả kiểm tra 2023 (chấm một lần)", "", "Trung bình 4 mốc (cách chấm chính thức):", "",
               "| Tuổi | Naive | Cây trộn (hiện tại) | kNN + cây | Đổi (điểm) | Đổi (%) |", "|---|---:|---:|---:|---:|---:|"]
        for name, r in o["kiem_tra_theo_tuoi"].items():
            md.append(f"| {name} | {fmt(r['naive']['vn1_tb_moc']*100)} | {fmt(r['cay_tron']['vn1_tb_moc']*100)} | {fmt(r['knn_mix']['vn1_tb_moc']*100)} | "
                      f"{pts(r['knn_mix']['vn1_tb_moc'], r['cay_tron']['vn1_tb_moc'])} | {pc(r['knn_mix']['vn1_tb_moc'], r['cay_tron']['vn1_tb_moc'])} |")
        md += ["", "Gộp 4 mốc theo doanh thu:", "", "| Tuổi | Naive | Cây trộn (hiện tại) | kNN + cây | Đổi (điểm) | Đổi (%) |", "|---|---:|---:|---:|---:|---:|"]
        for name, r in o["kiem_tra_theo_tuoi"].items():
            md.append(f"| {name} | {fmt(r['naive']['vn1_gop']*100)} | {fmt(r['cay_tron']['vn1_gop']*100)} | {fmt(r['knn_mix']['vn1_gop']*100)} | "
                      f"{pts(r['knn_mix']['vn1_gop'], r['cay_tron']['vn1_gop'])} | {pc(r['knn_mix']['vn1_gop'], r['cay_tron']['vn1_gop'])} |")
        t = o["kiem_tra_tong"]
        md += ["", "## 3. Điểm tổng 2023", "", "| | Điểm tổng | Đổi (điểm) | Đổi (%) |", "|---|---:|---:|---:|", f"| Cây trộn (hiện tại) | {fmt(t['cay_tron']*100, 2)} | | |",
               f"| Thay nhóm 2-25 tuần bằng kNN + cây | {fmt(t['knn_mix']*100, 2)} | {pts(t['knn_mix'], t['cay_tron'])} | {pc(t['knn_mix'], t['cay_tron'])} |", "",
               "## 4. Ổn định giữa các mốc (nhóm 2-25 tuần)", "", "| Mốc | Chuỗi | Cây trộn | kNN + cây | Đổi (điểm) |", "|---|---:|---:|---:|---:|"]
        for r in o["kiem_tra_theo_moc"]:
            md.append(f"| {r['moc']} | {r['so_chuoi']} | {fmt(r['cay_tron']*100)} | {fmt(r['knn_mix']*100)} | {pts(r['knn_mix'], r['cay_tron'])} |")
        md.append("")
    md += ["## Top 5 trên xác thực", "", "| K | Nhân tỷ lệ | Tỷ trọng cây | Điểm xác thực |", "|---:|---|---:|---:|"]
    for g in o["top5_xac_thuc"]:
        md.append(f"| {g['K']} | {'có' if g['nhan_ty_le'] else 'không'} | {fmt(g['lam_cay'], 2)} | {fmt(g['diem_xac_thuc']*100)} |")
    open(os.path.join(OUT, "knn.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
