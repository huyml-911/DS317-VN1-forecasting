"""Bước 4 cold-start: Chronos-2 cho chuỗi mới thật tuổi 2-25 tuần.

Chạy:  python scripts/15_cold_start_chronos2.py      (cần GPU; khoảng 5 phút cho 8 mốc; cần cache cây của scripts/12)
Ghi vào reports/cold_start/:  chronos2.json, chronos2.md

Bốn biến thể Chronos-2 (mô hình nền tảng, không huấn luyện; trung bình 9 phân vị hoặc trung vị làm dự báo điểm):
  c2_trung_vi_gia, c2_trung_binh : dự báo có sẵn từ ket_qua/Quyen (chạy từng chuỗi riêng, có hoặc không có giá quá khứ)
  cl_trung_vi, cl_trung_binh     : MỚI. cross_learning=True; mỗi lô 256 chuỗi gồm 128 chuỗi mới tuổi 2-25 xen kẽ với 128 chuỗi
                                    lâu năm (>= 52 tuần, lấy ngẫu nhiên, hạt giống cố định), để chuỗi mới "mượn" ngữ cảnh chung (mùa vụ, mặt bằng)
Dự báo cuối cho chuỗi mới = lam_c x Chronos-2 + (1 - lam_c) x cây trộn; lam_c chọn trên 4 mốc XÁC THỰC 2022.
Điều kiện đặt trước: trên xác thực, nhóm tuổi 2-25 phải tốt hơn cây trộn ít nhất 2 điểm VN1; nếu không đạt thì KHÔNG chấm kiểm tra 2023.
Lưu ý minh bạch: dự báo c2_* có sẵn trên 2023 đã được xem ở bảng của scripts/12 (theo nhóm tuổi 1-12 và 13-25), nên với hai biến thể này
phần kiểm tra 2023 không còn là lần nhìn đầu tiên.
"""
import importlib.util
import itertools
import json
import os
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
s13 = _load("s13", "13_cold_start_co_du_bao.py")
s10 = _load("s10", "10_hoc_sau.py")
s12, v2, base, H, OUT, fmt = s13.s12, s13.v2, s13.base, s13.H, s13.OUT, s13.fmt
AMIN, AMAX, GATE, SEED = 2, 25, 0.02, 0
LAMS = [0.25, 0.5, 0.75, 1.0]
Q = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def cached_chronos(model, tap, tags, ids):
    p = os.path.join(ROOT, "ket_qua", "Quyen", f"du_bao_{model}.parquet")
    f = pd.read_parquet(p, columns=["unique_id", "tap", "origin", "h", "forecast"])
    f = f[f["tap"] == tap]
    out = {}
    for tag in tags:
        s = f[f["origin"] == pd.Timestamp(tag)].set_index(["unique_id", "h"])["forecast"].unstack("h").reindex(ids)
        out[tag] = np.nan_to_num(s.to_numpy())
    return out


def chronos_cross(pipe, data, o, seg, seller0):
    """Chronos-2 với cross_learning: lô xen kẽ chuỗi mới (seg) và chuỗi lâu năm. Trả về (trung vị, trung bình) dạng [n, H], chỉ điền cho chuỗi seg."""
    D, ids = data["D"], data["ids"]
    n = len(ids)
    age = o - D["start"]
    y_idx = np.flatnonzero(seg)
    pool = np.flatnonzero(~seller0 & (D["start"] > 0) & (age >= 52))
    rng = np.random.default_rng(SEED + o)
    e_idx = rng.choice(pool, size=len(y_idx), replace=False)
    order = np.empty(2 * len(y_idx), dtype=int); order[0::2] = y_idx; order[1::2] = e_idx
    new_id = {ids[j]: f"s{k:06d}" for k, j in enumerate(order)}
    back = {v: j for (_, v), j in zip(new_id.items(), order)}
    df = s10.panel(data, o, False)
    df = df[df["unique_id"].isin(new_id)].copy()
    df["unique_id"] = df["unique_id"].map(new_id)
    assert df["ds"].max() < data["weeks"][o], "không được dùng tuần từ mốc dự báo trở đi"
    fc = pipe.predict_df(df, id_column="unique_id", timestamp_column="ds", target="y", prediction_length=H, quantile_levels=Q,
                         batch_size=256, cross_learning=True)
    fc = fc.rename(columns={c: str(c) for c in fc.columns}).sort_values(["unique_id", "ds"])
    fc["mean_q"] = fc[[str(x) for x in Q]].mean(axis=1)
    rows = np.array([back[u] for u in fc["unique_id"].to_numpy()[::H]])
    med, mean = np.zeros((n, H)), np.zeros((n, H))
    med[rows] = np.clip(fc["0.5"].to_numpy().reshape(-1, H), 0, None)
    mean[rows] = np.clip(fc["mean_q"].to_numpy().reshape(-1, H), 0, None)
    return med, mean


def main():
    data = s10.load()
    D, ids, weeks, seller0 = data["D"], data["ids"], data["weeks"], data["seller0"]
    n = len(ids)
    res = json.load(open(os.path.join(ROOT, "reports", "forecast_v2", "results.json"), encoding="utf-8"))
    W = res["chosen"]["blend_weights"]
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda")

    def make_rows(origins, tap, cache_name):
        T = s12.tree_forecasts(D, ids, weeks, origins, cache_name)
        tags = [str(weeks[o].date()) for o in origins]
        c_gia = cached_chronos("chronos2_gia", tap, tags, ids); c_plain = cached_chronos("chronos2", tap, tags, ids)
        rows = []
        for o, tag in zip(origins, tags):
            age, ex = T[f"{tag}|age"], T[f"{tag}|exists"]
            seg = ex & ~seller0 & (age >= AMIN) & (age <= AMAX)
            t0 = time.time()
            med, mean = chronos_cross(pipe, data, o, seg, seller0)
            print(f"{tap} {tag}: Chronos-2 cross_learning cho {int(seg.sum())} chuỗi mới, {time.time() - t0:.0f}s", flush=True)
            rows.append({"o": o, "tag": tag, "A": T[f"{tag}|actual"], "V": T[f"{tag}|valid"], "age": age, "seg": seg, "tree": s13.blend_tree(T, tag, W),
                         "naive": T[f"{tag}|naive"], "c2_trung_vi_gia": c_gia[tag], "c2_trung_binh": c_plain[tag], "cl_trung_vi": med, "cl_trung_binh": mean})
        return rows
    VARS = ["c2_trung_vi_gia", "c2_trung_binh", "cl_trung_vi", "cl_trung_binh"]

    def final(r, var, lam):
        return np.where(r["seg"][:, None], lam * r[var] + (1 - lam) * r["tree"], r["tree"])

    def seg_score(rows, fn, mask_fn=lambda r: r["seg"]):
        s = []
        for r in rows:
            p = s13.vn1_pair(fn(r), r["A"], mask_fn(r)[:, None] & r["V"])
            if p:
                s.append(p[0] + abs(p[1]))
        return float(np.mean(s))

    val = make_rows(v2.VAL_ORIGINS, "val", "du_bao_cay_val.npz")
    base_val = {"cay_tron": seg_score(val, lambda r: r["tree"]), "naive": seg_score(val, lambda r: r["naive"])}
    alone = {v: seg_score(val, lambda r, v=v: final(r, v, 1.0)) for v in VARS}
    bias_val = {}
    for v in VARS:
        sa = se = 0.0
        for r in val:
            mk = r["seg"][:, None] & r["V"]; a_ = np.where(mk, r["A"], 0.0); sa += a_.sum(); se += (np.where(mk, r[v], 0.0) - a_).sum()
        bias_val[v] = se / sa
    grid = sorted(({"bien_the": v, "lam_chronos": lam, "diem_xac_thuc": seg_score(val, lambda r, v=v, lam=lam: final(r, v, lam))}
                   for v, lam in itertools.product(VARS, LAMS)), key=lambda g: g["diem_xac_thuc"])
    best = grid[0]
    gain = base_val["cay_tron"] - best["diem_xac_thuc"]
    out = {"xac_thuc_co_so": base_val, "xac_thuc_chi_chronos": alone, "bias_xac_thuc_chi_chronos": bias_val, "chon": best, "top5": grid[:5],
           "chenh_voi_cay_xac_thuc": gain, "dat_dieu_kien": bool(gain >= GATE), "da_cham_kiem_tra": False}

    if gain >= GATE:
        test = make_rows(v2.TEST_ORIGINS, "test", "du_bao_cay.npz")
        v, lam = best["bien_the"], best["lam_chronos"]
        fn = lambda r: final(r, v, lam)
        t = {}
        for name, lo, hi in (("2-4 tuần", 2, 4), ("5-12 tuần", 5, 12), ("13-25 tuần", 13, 25), ("2-25 tuần", 2, 25)):
            mf = lambda r, lo=lo, hi=hi: r["seg"] & (r["age"] >= lo) & (r["age"] <= hi)
            rec = {}
            for label, f in (("naive", lambda r: r["naive"]), ("cay_tron", lambda r: r["tree"]), ("chronos_mix", fn)):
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
            per.append({"moc": r["tag"], "so_chuoi": int(r["seg"].sum()), "cay_tron": p0[0] + abs(p0[1]), "chronos_mix": p1[0] + abs(p1[1])})
        out.update({"da_cham_kiem_tra": True, "kiem_tra_theo_tuoi": t, "kiem_tra_tong": {"cay_tron": overall(lambda r: r["tree"]), "chronos_mix": overall(fn)},
                    "kiem_tra_theo_moc": per})
    json.dump(out, open(os.path.join(OUT, "chronos2.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_md(out)
    print(open(os.path.join(OUT, "chronos2.md"), encoding="utf-8").read())


LABEL = {"c2_trung_vi_gia": "Chronos-2 có sẵn, trung vị + giá", "c2_trung_binh": "Chronos-2 có sẵn, trung bình", "cl_trung_vi": "Chronos-2 học chéo, trung vị", "cl_trung_binh": "Chronos-2 học chéo, trung bình"}


def write_md(o):
    pts, pc = s13.pts, s13.pc
    bv, b = o["xac_thuc_co_so"], o["chon"]
    md = ["# Bước 4 cold-start: Chronos-2 cho chuỗi mới thật tuổi 2-25 tuần", "",
          "Sinh bởi `scripts/15_cold_start_chronos2.py`. Điểm VN1 x 100, thấp hơn là tốt hơn. Không gồm nhà bán hàng 0 và chuỗi tuổi 1.", "",
          "## 1. Xác thực 2022", "", "| Phương pháp | Điểm VN1 | Bias (gộp) |", "|---|---:|---:|",
          f"| Naive | {fmt(bv['naive']*100)} | |", f"| **Cây trộn (hiện tại)** | **{fmt(bv['cay_tron']*100)}** | |"]
    for v, s in o["xac_thuc_chi_chronos"].items():
        md.append(f"| {LABEL[v]} (một mình) | {fmt(s*100)} | {fmt(o['bias_xac_thuc_chi_chronos'][v]*100)}% |")
    md += ["", f"Tốt nhất khi trộn với cây: **{LABEL[b['bien_the']]}**, tỷ trọng Chronos-2 {fmt(b['lam_chronos'], 2)}, điểm {fmt(b['diem_xac_thuc']*100)}.", "",
           f"Điều kiện đặt trước (tốt hơn cây trộn ít nhất 2 điểm trên xác thực): **{'ĐẠT' if o['dat_dieu_kien'] else 'KHÔNG ĐẠT'}** (chênh {fmt(o['chenh_voi_cay_xac_thuc']*100)} điểm).", ""]
    if not o["da_cham_kiem_tra"]:
        md += ["Theo quy tắc đặt trước, **không chấm kiểm tra 2023**.", ""]
    else:
        md += ["## 2. Kiểm tra 2023", "", "Trung bình 4 mốc (cách chấm chính thức):", "", "| Tuổi | Naive | Cây trộn (hiện tại) | Chronos-2 + cây | Đổi (điểm) | Đổi (%) |", "|---|---:|---:|---:|---:|---:|"]
        for name, r in o["kiem_tra_theo_tuoi"].items():
            md.append(f"| {name} | {fmt(r['naive']['vn1_tb_moc']*100)} | {fmt(r['cay_tron']['vn1_tb_moc']*100)} | {fmt(r['chronos_mix']['vn1_tb_moc']*100)} | "
                      f"{pts(r['chronos_mix']['vn1_tb_moc'], r['cay_tron']['vn1_tb_moc'])} | {pc(r['chronos_mix']['vn1_tb_moc'], r['cay_tron']['vn1_tb_moc'])} |")
        t = o["kiem_tra_tong"]
        md += ["", "## 3. Điểm tổng 2023", "", "| | Điểm tổng | Đổi (điểm) | Đổi (%) |", "|---|---:|---:|---:|", f"| Cây trộn (hiện tại) | {fmt(t['cay_tron']*100, 2)} | | |",
               f"| Thay nhóm 2-25 tuần bằng Chronos-2 + cây | {fmt(t['chronos_mix']*100, 2)} | {pts(t['chronos_mix'], t['cay_tron'])} | {pc(t['chronos_mix'], t['cay_tron'])} |", "",
               "## 4. Ổn định giữa các mốc", "", "| Mốc | Chuỗi | Cây trộn | Chronos-2 + cây | Đổi (điểm) |", "|---|---:|---:|---:|---:|"]
        for r in o["kiem_tra_theo_moc"]:
            md.append(f"| {r['moc']} | {r['so_chuoi']} | {fmt(r['cay_tron']*100)} | {fmt(r['chronos_mix']*100)} | {pts(r['chronos_mix'], r['cay_tron'])} |")
        md.append("")
    md += ["## Top 5 trên xác thực", "", "| Biến thể | Tỷ trọng Chronos-2 | Điểm xác thực |", "|---|---:|---:|"]
    for g in o["top5"]:
        md.append(f"| {LABEL[g['bien_the']]} | {fmt(g['lam_chronos'], 2)} | {fmt(g['diem_xac_thuc']*100)} |")
    open(os.path.join(OUT, "chronos2.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
