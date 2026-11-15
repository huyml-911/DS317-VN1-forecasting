"""Bước 3c cold-start: kNN có chuẩn hóa mức kiểu RAFT (ICML 2025) cho chuỗi mới thật tuổi 2-25 tuần.

Chạy:  python scripts/16_cold_start_knn_chuan_hoa.py      (dùng cache cây của scripts/12; nếu chưa có sẽ huấn luyện lại)
Ghi vào reports/cold_start/:  knn_chuan_hoa.json, knn_chuan_hoa.md

Khác kNN của scripts/14 (đã thất bại trên xác thực: 79,2 so với cây trộn 77,9):
  1. So hình dạng, không so mức: mỗi đoạn a tuần đầu chia cho trung bình của chính nó trước khi đo khoảng cách
     (metric = "hinh_dang"); bản cũ so log(1 + doanh thu) (metric = "log").
  2. Chuẩn hóa giá trị theo mức: tương lai 13 tuần của láng giềng x (mức truy vấn / mức láng giềng); mức lấy theo
     cả a tuần đầu ("ca_doan") hoặc tối đa 4 tuần gần nhất ("gan_day").
  3. Hiệu chỉnh mùa vụ (tùy chọn): láng giềng ra mắt vào mùa khác truy vấn. Lấy đường doanh thu trung bình mỗi chuỗi
     đang bán (chỉ tuần < mốc, không gồm nhà bán hàng 0); nhân tương lai của láng giềng với
     (mùa của tuần truy vấn, lấy theo cùng tuần năm trước) / (mùa thực tế mà láng giềng đã gặp), mỗi bên so với 4 tuần trước điểm neo.
  4. Trọng số theo độ giống kiểu RAFT (tùy chọn): w = exp(-d / tau), tau = khoảng cách trung bình của K láng giềng.
  Trộn: dự báo cuối = lam x cây trộn + (1 - lam) x kNN.
Mọi tham số chọn trên 4 mốc XÁC THỰC 2022. Điều kiện đặt trước giữ như scripts/14: nhóm tuổi 2-25 phải tốt hơn cây trộn
ít nhất 2 điểm VN1 trên xác thực; không đạt thì KHÔNG chấm kiểm tra 2023.
Kiểm tra tái lập: cấu hình (log, ca_doan, không mùa vụ, trọng số đều) phải ra đúng số của scripts/14 khi nhân tỷ lệ.
"""
import importlib.util
import itertools
import json
import os

import numpy as np
from scipy.spatial.distance import cdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s13 = _load("s13", "13_cold_start_co_du_bao.py")
s14 = _load("s14", "14_cold_start_knn.py")
s12, v2, base, H, OUT, fmt = s13.s12, s13.v2, s13.base, s13.H, s13.OUT, s13.fmt
AMIN, AMAX, KMAX, DELTA = s14.AMIN, s14.AMAX, s14.KMAX, s14.DELTA
GRID_K, GRID_LAM = [10, 30, 100, 300], [0.0, 0.25, 0.5, 0.75, 0.9]
METRICS, ANCHORS = ("log", "hinh_dang"), ("ca_doan", "gan_day")
GATE = 0.02
EPS = 1e-9


def season_curve(o, D, seller0):
    """Doanh thu trung bình mỗi chuỗi đang có lịch sử, theo tuần, chỉ dùng tuần < o."""
    Rh, start = D["Rh"][:, :o], D["start"]
    keep = ~seller0
    tot = Rh[keep].sum(axis=0)
    cnt = (np.arange(o)[None, :] >= start[keep][:, None]).sum(axis=0)
    return tot / np.maximum(cnt, 1)


def rel(m, t0, hs):
    """Mùa vụ tương đối: m[t0 + h] so với trung bình 4 tuần trước t0."""
    t0 = np.atleast_1d(t0)
    lo = np.maximum(t0 - 4, 0)
    cs = np.concatenate([[0.0], np.cumsum(m)])
    ref = (cs[t0] - cs[lo]) / np.maximum(t0 - lo, 1)
    return m[t0[:, None] + hs[None, :]] / np.maximum(ref, EPS)[:, None]


def neighbours(o, D, seller0, age, exists, metric, m):
    Rh, start = D["Rh"], D["start"]
    cand_ok = ~seller0 & (start > 0) & (start < o)
    hs = np.arange(H)
    sq = rel(m, np.array([o - 52]), hs)[0]                          # mùa vụ dự kiến của truy vấn: cùng kỳ năm trước
    info = {}
    for a in range(AMIN, AMAX + 1):
        q = np.flatnonzero(exists & ~seller0 & (age == a))
        c = np.flatnonzero(cand_ok & (o - start >= a + H))
        if len(q) == 0 or len(c) == 0:
            continue
        cols = np.arange(a)
        eq = np.maximum(Rh[q[:, None], start[q][:, None] + cols], 0)
        ec = np.maximum(Rh[c[:, None], start[c][:, None] + cols], 0)
        tc = start[c] + a                                           # "mốc" của láng giềng
        fut_idx = tc[:, None] + hs
        assert fut_idx.max() < o, "láng giềng không được dùng tuần từ mốc dự báo trở đi"
        fut = Rh[c[:, None], fut_idx]
        if metric == "log":
            d = cdist(np.log1p(eq), np.log1p(ec))
        else:
            d = cdist(eq / (eq.mean(axis=1, keepdims=True) + EPS), ec / (ec.mean(axis=1, keepdims=True) + EPS))
        k = min(KMAX, len(c))
        top = np.argpartition(d, k - 1, axis=1)[:, :k]
        order = np.take_along_axis(d, top, axis=1).argsort(axis=1)
        top = np.take_along_axis(top, order, axis=1)
        r = min(4, a)
        sc = rel(m, tc, hs)
        info[a] = {"q": q, "top": top, "dist": np.take_along_axis(d, top, axis=1), "fut": fut,
                   "lq": {"ca_doan": eq.mean(axis=1), "gan_day": eq[:, -r:].mean(axis=1)},
                   "lc": {"ca_doan": ec.mean(axis=1), "gan_day": ec[:, -r:].mean(axis=1)},
                   "sfac": np.clip(sq[None, :] / np.maximum(sc, EPS), 0.5, 2.0)}
    return info


def knn_forecast(info, n, K, anchor, season, weight):
    out = np.zeros((n, H)); covered = np.zeros(n, bool)
    for a, g in info.items():
        top = g["top"][:, :K]
        F = g["fut"][top]                                           # [nq, K, H]
        if season:
            F = F * g["sfac"][top]
        ratio = np.clip((g["lq"][anchor][:, None] + DELTA) / (g["lc"][anchor][top] + DELTA), 0.25, 4.0)
        F = F * ratio[:, :, None]
        if weight == "raft":
            dd = g["dist"][:, :K]
            w = np.exp(-dd / (dd.mean(axis=1, keepdims=True) + EPS))
        else:
            w = np.ones(top.shape)
        w = w / w.sum(axis=1, keepdims=True)
        out[g["q"]] = (F * w[:, :, None]).sum(axis=1); covered[g["q"]] = True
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
            m = season_curve(o, D, seller0)
            rows.append({"o": o, "tag": tag, "A": T[f"{tag}|actual"], "V": T[f"{tag}|valid"], "age": age,
                         "seg": ex & ~seller0 & (age >= AMIN) & (age <= AMAX), "tree": s13.blend_tree(T, tag, W), "naive": T[f"{tag}|naive"],
                         "nb": {mt: neighbours(o, D, seller0, age, ex, mt, m) for mt in METRICS}})
            print("xong mốc", tag, flush=True)
        return rows

    def final(r, cfg):
        kf, cov = knn_forecast(r["nb"][cfg["metric"]], n, cfg["K"], cfg["anchor"], cfg["season"], cfg["weight"])
        mix = cfg["lam"] * r["tree"] + (1 - cfg["lam"]) * kf
        return np.where((r["seg"] & cov)[:, None], mix, r["tree"])

    def seg_score(rows, fn, mask_fn=lambda r: r["seg"]):
        s = []
        for r in rows:
            p = s13.vn1_pair(fn(r), r["A"], mask_fn(r)[:, None] & r["V"])
            if p:
                s.append(p[0] + abs(p[1]))
        return float(np.mean(s))

    val = make_rows(s12.tree_forecasts(D, ids, weeks, v2.VAL_ORIGINS, "du_bao_cay_val.npz"), v2.VAL_ORIGINS)
    base_val = {"cay_tron": seg_score(val, lambda r: r["tree"]), "naive": seg_score(val, lambda r: r["naive"])}

    old = json.load(open(os.path.join(OUT, "knn.json"), encoding="utf-8"))
    repro_cfg = {"metric": "log", "anchor": "ca_doan", "season": False, "weight": "deu", "K": old["chon"]["K"], "lam": old["chon"]["lam_cay"]}
    repro = {"scripts_14": old["chon"]["diem_xac_thuc"], "chay_lai": seg_score(val, lambda r: final(r, repro_cfg))}
    print("tái lập kNN cũ:", repro, flush=True)

    grid = []
    for mt, an, se, wt, K, lam in itertools.product(METRICS, ANCHORS, (False, True), ("deu", "raft"), GRID_K, GRID_LAM):
        cfg = {"metric": mt, "anchor": an, "season": se, "weight": wt, "K": K, "lam": lam}
        grid.append({**cfg, "diem_xac_thuc": seg_score(val, lambda r: final(r, cfg))})
    grid.sort(key=lambda g: g["diem_xac_thuc"])
    best = grid[0]
    knn_only = min((g for g in grid if g["lam"] == 0.0), key=lambda g: g["diem_xac_thuc"])

    # đóng góp từng bước: tốt nhất khi bật / tắt từng tùy chọn (giữ K, lam tối ưu riêng)
    def best_where(pred):
        return min((g for g in grid if pred(g)), key=lambda g: g["diem_xac_thuc"])["diem_xac_thuc"]
    ablation = {
        "so_hinh_dang": (best_where(lambda g: g["metric"] == "log"), best_where(lambda g: g["metric"] == "hinh_dang")),
        "muc_gan_day": (best_where(lambda g: g["anchor"] == "ca_doan"), best_where(lambda g: g["anchor"] == "gan_day")),
        "mua_vu": (best_where(lambda g: not g["season"]), best_where(lambda g: g["season"])),
        "trong_so_raft": (best_where(lambda g: g["weight"] == "deu"), best_where(lambda g: g["weight"] == "raft")),
    }
    ablation_alone = {
        "so_hinh_dang": (best_where(lambda g: g["metric"] == "log" and g["lam"] == 0), best_where(lambda g: g["metric"] == "hinh_dang" and g["lam"] == 0)),
        "muc_gan_day": (best_where(lambda g: g["anchor"] == "ca_doan" and g["lam"] == 0), best_where(lambda g: g["anchor"] == "gan_day" and g["lam"] == 0)),
        "mua_vu": (best_where(lambda g: not g["season"] and g["lam"] == 0), best_where(lambda g: g["season"] and g["lam"] == 0)),
        "trong_so_raft": (best_where(lambda g: g["weight"] == "deu" and g["lam"] == 0), best_where(lambda g: g["weight"] == "raft" and g["lam"] == 0)),
    }
    # độ lệch của kNN một mình (cấu hình tốt nhất) theo mốc
    cfg0 = {k: knn_only[k] for k in ("metric", "anchor", "season", "weight", "K", "lam")}
    per_val = []
    for r in val:
        mk = r["seg"][:, None] & r["V"]
        row = {"moc": r["tag"], "so_chuoi": int(r["seg"].sum())}
        for label, f in (("cay_tron", r["tree"]), ("knn_mot_minh", final(r, cfg0)), ("ket_hop", final(r, best))):
            p = s13.vn1_pair(f, r["A"], mk)
            row[label] = None if p is None else {"vn1": p[0] + abs(p[1]), "bias": p[1]}
        per_val.append(row)

    gain = base_val["cay_tron"] - best["diem_xac_thuc"]
    out = {"chon": best, "top10_xac_thuc": grid[:10], "chi_knn_tot_nhat_xac_thuc": knn_only, "xac_thuc_co_so": base_val,
           "knn_cu_tot_nhat": old["chon"]["diem_xac_thuc"], "tai_lap": repro, "dong_gop_tron_cay": ablation, "dong_gop_mot_minh": ablation_alone,
           "theo_moc_xac_thuc": per_val, "so_cau_hinh": len(grid), "chenh_voi_cay_xac_thuc": gain, "dat_dieu_kien": bool(gain >= GATE),
           "da_cham_kiem_tra": False}
    json.dump(out, open(os.path.join(OUT, "knn_chuan_hoa.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_md(out)
    print(open(os.path.join(OUT, "knn_chuan_hoa.md"), encoding="utf-8").read())


NAME = {"log": "log mức", "hinh_dang": "hình dạng", "ca_doan": "cả đoạn", "gan_day": "4 tuần gần nhất", "deu": "đều", "raft": "RAFT"}


def write_md(o):
    b, bv = o["chon"], o["xac_thuc_co_so"]
    cfg = lambda g: f"{NAME[g['metric']]}, mức {NAME[g['anchor']]}, {'có' if g['season'] else 'không'} mùa vụ, trọng số {NAME[g['weight']]}, K = {g['K']}"
    md = ["# Bước 3c cold-start: kNN có chuẩn hóa mức kiểu RAFT, chuỗi mới thật tuổi 2-25 tuần", "",
          "Sinh bởi `scripts/16_cold_start_knn_chuan_hoa.py`. Điểm VN1 x 100, thấp hơn là tốt hơn. Chỉ xác thực 2022 (4 mốc).", "",
          "## 1. Kết quả trên xác thực 2022", "", "| Phương pháp | Điểm VN1 |", "|---|---:|",
          f"| Naive | {fmt(bv['naive']*100)} |", f"| **Cây trộn (hiện tại)** | **{fmt(bv['cay_tron']*100)}** |",
          f"| kNN cũ tốt nhất (scripts/14) | {fmt(o['knn_cu_tot_nhat']*100)} |",
          f"| kNN chuẩn hóa một mình, tốt nhất ({cfg(o['chi_knn_tot_nhat_xac_thuc'])}) | {fmt(o['chi_knn_tot_nhat_xac_thuc']['diem_xac_thuc']*100)} |",
          f"| kNN chuẩn hóa + cây, tốt nhất ({cfg(b)}, tỷ trọng cây {fmt(b['lam'], 2)}) | {fmt(b['diem_xac_thuc']*100)} |", "",
          f"Điều kiện đặt trước (tốt hơn cây trộn ít nhất 2 điểm): **{'ĐẠT' if o['dat_dieu_kien'] else 'KHÔNG ĐẠT'}** (chênh {fmt(o['chenh_voi_cay_xac_thuc']*100)} điểm).",
          f"Đã thử {o['so_cau_hinh']} cấu hình trên xác thực.", ""]
    if not o["da_cham_kiem_tra"]:
        md += ["Theo quy tắc đặt trước, **không chấm kiểm tra 2023**.", ""]
    md += ["## 2. Tái lập kNN cũ", "", f"Cấu hình cũ chạy lại: {fmt(o['tai_lap']['chay_lai']*100, 2)}; scripts/14 ghi: {fmt(o['tai_lap']['scripts_14']*100, 2)}.", "",
           "## 3. Từng bước chuẩn hóa giúp bao nhiêu (tốt nhất khi tắt / bật, các tham số khác tự tối ưu)", "",
           "| Bước | kNN + cây: tắt | bật | kNN một mình: tắt | bật |", "|---|---:|---:|---:|---:|"]
    lab = {"so_hinh_dang": "So hình dạng thay vì log mức", "muc_gan_day": "Mức theo 4 tuần gần nhất", "mua_vu": "Hiệu chỉnh mùa vụ", "trong_so_raft": "Trọng số theo độ giống (RAFT)"}
    for k, v in o["dong_gop_tron_cay"].items():
        a = o["dong_gop_mot_minh"][k]
        md.append(f"| {lab[k]} | {fmt(v[0]*100)} | {fmt(v[1]*100)} | {fmt(a[0]*100)} | {fmt(a[1]*100)} |")
    md += ["", "## 4. Theo mốc xác thực (điểm VN1 / bias %)", "", "| Mốc | Chuỗi | Cây trộn | kNN một mình | kNN + cây |", "|---|---:|---:|---:|---:|"]
    for r in o["theo_moc_xac_thuc"]:
        c = lambda x: "" if x is None else f"{fmt(x['vn1']*100)} / {fmt(x['bias']*100)}%"
        md.append(f"| {r['moc']} | {r['so_chuoi']} | {c(r['cay_tron'])} | {c(r['knn_mot_minh'])} | {c(r['ket_hop'])} |")
    md += ["", "## 5. Top 10 trên xác thực", "", "| Cấu hình | Tỷ trọng cây | Điểm |", "|---|---:|---:|"]
    for g in o["top10_xac_thuc"]:
        md.append(f"| {cfg(g)} | {fmt(g['lam'], 2)} | {fmt(g['diem_xac_thuc']*100)} |")
    open(os.path.join(OUT, "knn_chuan_hoa.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
