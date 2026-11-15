"""Đánh giá cold-start: tách điểm VN1 theo "tuổi" của chuỗi tại mốc dự báo (bước 1 của hướng xử lý cold-start).

Chạy:  python scripts/12_cold_start_danh_gia.py            (khoảng 8 phút: huấn luyện lại cây cho 4 mốc kiểm tra)
Ghi vào reports/cold_start/:  danh_gia_theo_tuoi.json, danh_gia_theo_tuoi.md   (cache dự báo ở _cache/, không đưa lên kho)

Script này chỉ ĐO, không đổi dự báo nào, nên điểm tổng không thay đổi. Nó trả lời: sai số của từng mô hình nằm ở nhóm chuỗi nào.

Tuổi = số tuần lịch sử dùng được trước mốc (tính từ history_start_week). Các nhóm (loại trừ nhau):
  chua_ra_mat       tuổi 0: chưa có lần bán đầu; mọi mô hình dự báo 0
  nha_ban_hang_0    nhà bán hàng 0 có dưới 26 tuần lịch sử dùng được (lịch sử bị cắt trước 2022-08-29, không phải chuỗi mới thật)
  moi_1_12          chuỗi mới thật, tuổi 1-12 tuần
  moi_13_25         chuỗi mới thật, tuổi 13-25 tuần
  tu_26_51, tu_52   chuỗi từ 26 tuần trở lên (kể cả nhà bán hàng 0 khi đã đủ 26 tuần)

Mô hình cây: chạy lại đúng cấu hình cuối của scripts/07_forecast_v2.py (đọc từ reports/forecast_v2/results.json, mục "chosen").
Lưu ý: ở môi trường khác, điểm của cây có thể lệch vài điểm so với results.json (kết quả lặp lại được trong cùng môi trường);
điểm của naive phải khớp chính xác và được in ra để kiểm tra. Mô hình học sâu và Chronos-2 đọc từ ket_qua/Quyen/du_bao_*.parquet nếu có.
"""
import importlib.util
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "cold_start")
CACHE = os.path.join(OUT, "_cache")
_spec = importlib.util.spec_from_file_location("v2", os.path.join(ROOT, "scripts", "07_forecast_v2.py"))
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)
base = v2.base
H = v2.H
TEST_ORIGINS = v2.TEST_ORIGINS
DL_MODELS = ["moderntcn", "tide", "tide_gia", "timexer", "timexer_gia", "xlstm", "chronos2", "chronos2_gia"]
SEG_NAMES = [("chua_ra_mat", "Chưa ra mắt (tuổi 0)"), ("nha_ban_hang_0", "Nhà bán hàng 0, dưới 26 tuần (lịch sử bị cắt)"),
             ("moi_1_12", "Mới 1-12 tuần"), ("moi_13_25", "Mới 13-25 tuần"), ("tu_26_51", "26-51 tuần"), ("tu_52", "52 tuần trở lên")]


# ---------------------------------------------------------------- dự báo của cây (có cache)
def tree_forecasts(D, ids, weeks, origins=None, name="du_bao_cay.npz"):
    """Huấn luyện lại cây (cấu hình cuối) cho các mốc `origins` (mặc định 4 mốc kiểm tra); có cache theo `name`."""
    origins = list(TEST_ORIGINS if origins is None else origins)
    path = os.path.join(CACHE, name)
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files}
    res = json.load(open(os.path.join(ROOT, "reports", "forecast_v2", "results.json"), encoding="utf-8"))
    cfg_mean = res["chosen"]["mean_model_cfg"]
    cfg_med = cfg_mean | {"loss": "absolute_error"}
    fcache = os.path.join(CACHE, "dac_trung")
    os.makedirs(fcache, exist_ok=True)
    v2.CACHE = fcache
    n = len(ids)
    t0 = time.time()
    for t in sorted(set(range(v2.TRAIN_MIN, max(v2.VAL_ORIGINS + TEST_ORIGINS) - H + 1, v2.TRAIN_STEP)) | set(origins)):
        v2.cache_origin(t, D, True)
    print(f"đặc trưng: {len(v2.ALL)} cột, {time.time() - t0:.0f}s", flush=True)
    out = {}
    for o in origins:
        t1 = time.time()
        tag = str(weeks[o].date())
        st = v2.init_store(o, D)
        state = base.series_state(o, D)
        out[f"{tag}|gbm_mean"] = v2.fit_predict(o, v2.ALL, cfg_mean, n)
        out[f"{tag}|gbm_median"] = v2.fit_predict(o, v2.ALL, cfg_med, n)
        for k in ("naive", "mean13", "tsb_a0.2"):
            out[f"{tag}|{k}"] = st["fc"][k]
        out[f"{tag}|actual"] = st["actual"]; out[f"{tag}|valid"] = st["valid"]
        out[f"{tag}|group"] = st["group"]; out[f"{tag}|age"] = state["age"]; out[f"{tag}|exists"] = state["exists"]
        print(f"mốc {tag}: huấn luyện cây xong sau {time.time() - t1:.0f}s", flush=True)
    np.savez_compressed(path, **out)
    shutil.rmtree(fcache, ignore_errors=True)
    return out


def dl_forecasts(ids, tags):
    """Dự báo của họ học sâu (ket_qua/Quyen) -> mảng [số chuỗi, H] theo mốc kiểm tra. Bỏ qua mô hình chưa có file."""
    out = {}
    for m in DL_MODELS:
        p = os.path.join(ROOT, "ket_qua", "Quyen", f"du_bao_{m}.parquet")
        if not os.path.exists(p):
            continue
        f = pd.read_parquet(p, columns=["unique_id", "tap", "origin", "h", "forecast"])
        f = f[f["tap"] == "test"]
        for tag in tags:
            s = f[f["origin"] == pd.Timestamp(tag)].set_index(["unique_id", "h"])["forecast"].unstack("h").reindex(ids)
            out[(m, tag)] = np.nan_to_num(s.to_numpy())
    return out


# ---------------------------------------------------------------- chấm điểm
def vn1_origin(f, a, mask):
    """MAE% và Bias% (có dấu) trên tập con, mẫu số = tổng thực tế của chính tập con. None nếu tập con không có doanh thu."""
    f = np.where(mask, f, 0.0); a = np.where(mask, a, 0.0)
    tot = a.sum()
    if tot <= 0:
        return None
    e = f - a
    return float(np.abs(e).sum() / tot), float(e.sum() / tot)


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
    D, ids, weeks, seller0 = base.load_data()
    tags = [str(weeks[o].date()) for o in TEST_ORIGINS]
    T = tree_forecasts(D, ids, weeks)
    res = json.load(open(os.path.join(ROOT, "reports", "forecast_v2", "results.json"), encoding="utf-8"))
    comp_map = {"moi": "gbm_mean", "trung_vi": "gbm_median", "naive": "naive", "mean13": "mean13", "tsb_a0.2": "tsb_a0.2"}
    GR = ["smooth", "erratic", "intermittent", "lumpy", "new"]
    weights = res["chosen"]["blend_weights"]

    F = {}                                   # F[(mô hình, mốc)] -> [n, H]
    for tag in tags:
        for k in ("gbm_mean", "gbm_median", "naive", "mean13", "tsb_a0.2"):
            F[(k, tag)] = T[f"{tag}|{k}"]
        b = np.zeros_like(T[f"{tag}|actual"])
        for code, name in enumerate(GR):
            m = T[f"{tag}|group"] == code
            for comp, w in weights[name].items():
                if w > 0:
                    b[m] += w * T[f"{tag}|{comp_map[comp]}"][m]
        F[("cay_tron", tag)] = b
    for (m, tag), v in dl_forecasts(ids, tags).items():
        F[(m, tag)] = v
    models = ["naive", "mean13", "gbm_mean", "cay_tron"] + [m for m in DL_MODELS if (m, tags[0]) in F]
    A = {t: T[f"{t}|actual"] for t in tags}; V = {t: T[f"{t}|valid"] for t in tags}
    age = {t: T[f"{t}|age"] for t in tags}; ex = {t: T[f"{t}|exists"] for t in tags}

    def seg_masks(t):
        a, e = age[t], ex[t]
        return {"chua_ra_mat": ~e, "nha_ban_hang_0": e & seller0 & (a < 26),
                "moi_1_12": e & ~seller0 & (a >= 1) & (a <= 12), "moi_13_25": e & ~seller0 & (a >= 13) & (a <= 25),
                "tu_26_51": e & (a >= 26) & (a <= 51), "tu_52": e & (a >= 52)}
    masks = {t: seg_masks(t) for t in tags}
    assert all(sum(int(m.sum()) for m in masks[t].values()) == len(ids) for t in tags), "các nhóm phải phủ đủ mọi chuỗi"

    out = {"models": models, "origins": tags, "ghi_chu": "điểm VN1 x 100; thấp hơn là tốt hơn"}
    # --- kiểm tra tái lập ---
    chk = {}
    for m in ("naive", "gbm_mean", "cay_tron") + tuple(x for x in ("chronos2", "chronos2_gia") if x in models):
        sc = []
        for t in tags:
            r = vn1_origin(F[(m, t)], A[t], V[t]); sc.append(r[0] + abs(r[1]))
        chk[m] = float(np.mean(sc))
    out["diem_tong"] = chk
    out["doi_chieu_results_json"] = {"naive": res["test"]["naive"]["toan_bo"]["diem_vn1"], "gbm_mean": res["test"]["v2_mo_hinh_trung_binh"]["toan_bo"]["diem_vn1"],
                                     "cay_tron": res["test"]["v2_tron_theo_nhom"]["toan_bo"]["diem_vn1"]}
    # --- theo nhóm: trung bình 4 mốc (cách chấm chính thức) và gộp 4 mốc theo doanh thu ---
    avg, pooled, info = {}, {}, {}
    for key, _ in SEG_NAMES:
        avg[key], pooled[key] = {}, {}
        info[key] = {"so_chuoi_moi_moc": [int(masks[t][key].sum()) for t in tags],
                     "ty_trong_doanh_thu_moi_moc": [float(np.where(masks[t][key][:, None] & V[t], A[t], 0).sum() / np.where(V[t], A[t], 0).sum()) for t in tags]}
        for m in models:
            rs = [vn1_origin(F[(m, t)], A[t], masks[t][key][:, None] & V[t]) for t in tags]
            rs = [r for r in rs if r]
            if rs:
                avg[key][m] = {"mae": float(np.mean([r[0] for r in rs])), "bias": float(np.mean([r[1] for r in rs])),
                               "vn1": float(np.mean([r[0] + abs(r[1]) for r in rs])), "n_moc": len(rs)}
            sa = se = sae = 0.0
            for t in tags:
                mk = masks[t][key][:, None] & V[t]
                a_ = np.where(mk, A[t], 0.0); e_ = np.where(mk, F[(m, t)], 0.0) - a_
                sa += a_.sum(); se += e_.sum(); sae += np.abs(e_).sum()
            if sa > 0:
                pooled[key][m] = {"mae": sae / sa, "bias": se / sa, "vn1": sae / sa + abs(se / sa)}
    out["theo_nhom_trung_binh_moc"], out["theo_nhom_gop"], out["nhom"] = avg, pooled, info
    # --- đóng góp vào MAE tổng của cây trộn ---
    contrib = {}
    for key, _ in SEG_NAMES:
        c = []
        for t in tags:
            all_a = np.where(V[t], A[t], 0).sum()
            mk = masks[t][key][:, None] & V[t]
            c.append(np.abs(np.where(mk, F[("cay_tron", t)], 0) - np.where(mk, A[t], 0)).sum() / all_a)
        contrib[key] = float(np.mean(c))
    out["dong_gop_mae_cay_tron"] = contrib
    # --- trần: nếu biết đúng mức bán thật của 13 tuần nhưng dự báo phẳng (không đạt được, chỉ để biết còn chỗ cải thiện bao nhiêu) ---
    def total_with(replace_keys):
        sc = []
        for t in tags:
            a_ = np.where(V[t], A[t], 0.0)
            f = F[("cay_tron", t)].copy()
            m = np.zeros(len(ids), bool)
            for k in replace_keys:
                m |= masks[t][k]
            flat = np.repeat(a_.mean(axis=1, keepdims=True), H, axis=1)
            f = np.where(m[:, None] & V[t], flat, f)
            e = np.where(V[t], f, 0) - a_
            sc.append((np.abs(e).sum() + abs(e.sum())) / a_.sum())
        return float(np.mean(sc))
    out["tran_du_bao_phang_dung_muc"] = {"co_so_cay_tron": chk["cay_tron"], "moi_1_12": total_with(["moi_1_12"]),
                                          "moi_1_25": total_with(["moi_1_12", "moi_13_25"])}
    json.dump(out, open(os.path.join(OUT, "danh_gia_theo_tuoi.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_md(out)
    print(open(os.path.join(OUT, "danh_gia_theo_tuoi.md"), encoding="utf-8").read())


LABEL = {"naive": "Naive", "mean13": "TB 13 tuần", "gbm_mean": "Cây (1 mô hình)", "cay_tron": "Cây (trộn)", "moderntcn": "ModernTCN", "tide": "TiDE",
         "tide_gia": "TiDE+giá", "timexer": "TimeXer", "timexer_gia": "TimeXer+giá", "xlstm": "xLSTM", "chronos2": "Chronos-2", "chronos2_gia": "Chronos-2+giá"}


def fmt(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def table(block, out, which):
    models = out["models"]
    L = ["| Nhóm | Chuỗi/mốc | % doanh thu | " + " | ".join(LABEL[m] for m in models) + " |", "|---|---:|---:|" + "---:|" * len(models)]
    for key, name in SEG_NAMES:
        info = out["nhom"][key]
        n = np.mean(info["so_chuoi_moi_moc"]); r = np.mean(info["ty_trong_doanh_thu_moi_moc"]) * 100
        row = []
        for m in models:
            d = block[key].get(m)
            row.append("-" if d is None else (fmt(d[which] * 100) if which == "vn1" else fmt(d[which] * 100)))
        L.append(f"| {name} | {fmt(n, 0)} | {fmt(r)}% | " + " | ".join(row) + " |")
    return "\n".join(L)


def write_md(out):
    d = out["diem_tong"]; r = out["doi_chieu_results_json"]; t = out["tran_du_bao_phang_dung_muc"]
    md = ["# Đánh giá cold-start theo tuổi chuỗi (4 mốc kiểm tra 2023)", "",
          "Sinh bởi `scripts/12_cold_start_danh_gia.py`. Chỉ đo, không đổi dự báo. Điểm VN1 x 100, thấp hơn là tốt hơn.", "",
          "## Kiểm tra tái lập", "",
          "| | Chạy lại | results.json |", "|---|---:|---:|",
          f"| Naive | {fmt(d['naive']*100,2)} | {fmt(r['naive']*100,2)} |",
          f"| Cây (1 mô hình) | {fmt(d['gbm_mean']*100,2)} | {fmt(r['gbm_mean']*100,2)} |",
          f"| Cây (trộn) | {fmt(d['cay_tron']*100,2)} | {fmt(r['cay_tron']*100,2)} |", "",
          "Naive phải khớp. Nếu cây lệch thì mọi số bên dưới là của lần chạy lại, không phải của results.json.", "",
          "## Điểm VN1 theo nhóm, trung bình 4 mốc (cách chấm chính thức)", "", table(out["theo_nhom_trung_binh_moc"], out, "vn1"), "",
          "## Điểm VN1 theo nhóm, gộp 4 mốc theo doanh thu (ổn định hơn cho nhóm nhỏ)", "", table(out["theo_nhom_gop"], out, "vn1"), "",
          "Chưa ra mắt luôn là 200 (MAE 100%, Bias -100%) vì dự báo 0. Nhà bán hàng 0 chỉ lớn ở mốc 2023-01-09 nên nên đọc bảng gộp.", "",
          "## Bias theo nhóm (%, gộp 4 mốc; âm là dự báo thấp)", "", table(out["theo_nhom_gop"], out, "bias"), "",
          "## Đóng góp vào MAE tổng của cây trộn", "", "| Nhóm | Điểm MAE | % |", "|---|---:|---:|"]
    tot = sum(out["dong_gop_mae_cay_tron"].values())
    for key, name in SEG_NAMES:
        c = out["dong_gop_mae_cay_tron"][key]
        md.append(f"| {name} | {fmt(c*100)} | {fmt(c/tot*100,0)}% |")
    md += ["", "## Trần cải thiện của điểm tổng (cây trộn)", "",
           "Giả sử biết đúng mức bán thật của 13 tuần nhưng dự báo phẳng (không đạt được, chỉ để biết còn bao nhiêu chỗ):", "",
           "| | Điểm tổng |", "|---|---:|", f"| Hiện tại | {fmt(t['co_so_cay_tron']*100)} |",
           f"| Biết đúng mức cho chuỗi mới 1-12 tuần | {fmt(t['moi_1_12']*100)} |", f"| Biết đúng mức cho chuỗi mới 1-25 tuần | {fmt(t['moi_1_25']*100)} |", ""]
    open(os.path.join(OUT, "danh_gia_theo_tuoi.md"), "w", encoding="utf-8").write("\n".join(md))


if __name__ == "__main__":
    main()
