"""Bước 2-4: tìm cách trộn tốt nhất, MỌI lựa chọn chỉ dựa trên 4 mốc xác thực; tập kiểm tra chỉ chấm sau khi đã chốt.

Chạy:  python thu_nghiem_toi_uu/b2_toi_uu.py

Đầu vào: thanh_phan/*.npy (bước 1) và dự báo mô hình nền tảng ở 8 mốc
(huy_mo_hinh_nen_tang/ket_qua_kaggle/ket_qua/Huy/du_bao_*.parquet; nếu có thêm
huy_mo_hinh_nen_tang/ket_qua_kaggle_thu_nghiem/ket_qua/Huy_thu_nghiem/thu_nghiem_*.parquet thì dùng cả các phân vị).
Điểm: vn1() của scripts/07_forecast_v2.py. Nhóm kiểu nhu cầu: series_state() ở từng mốc.
Ghi: ketqua.csv, trong_so_chon.json, du_bao/du_bao_<model>.parquet (id, origin, week, yhat; 8 mốc).
"""
import glob
import importlib.util
import itertools
import json
import os
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TP = os.path.join(HERE, "thanh_phan")
NT = os.path.join(ROOT, "huy_mo_hinh_nen_tang", "ket_qua_kaggle", "ket_qua", "Huy")
NT2 = os.path.join(ROOT, "huy_mo_hinh_nen_tang", "ket_qua_kaggle_thu_nghiem", "ket_qua", "Huy_thu_nghiem")
_spec = importlib.util.spec_from_file_location("forecast_v2", os.path.join(ROOT, "scripts", "07_forecast_v2.py"))
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)
base, H = v2.base, v2.H
VAL, TEST = v2.VAL_ORIGINS, v2.TEST_ORIGINS
ORIGINS = VAL + TEST
GROUPS5 = ["smooth", "erratic", "intermittent", "lumpy", "new"]
K_GRID = np.round(np.arange(0.90, 1.3001, 0.02), 2)

D, ids, weeks, seller0 = base.load_data()
store = {o: v2.init_store(o, D) for o in ORIGINS}
assert np.array_equal(np.load(os.path.join(TP, "ids.npy"), allow_pickle=True), ids)
assert list(np.load(os.path.join(TP, "origins.npy"))) == ORIGINS

# ---------------------------------------------------------------- thành phần
comp, phut, phan_cung = {}, {}, {}
tg = json.load(open(os.path.join(TP, "thoi_gian.json"), encoding="utf-8"))
for p in sorted(glob.glob(os.path.join(TP, "*.npy"))):
    k = os.path.basename(p)[:-4]
    if k in ("ids", "origins"):
        continue
    comp[k] = {o: m for o, m in zip(ORIGINS, np.load(p))}
    phut[k], phan_cung[k] = tg.get(k, 0.0), "CPU (PC)"


def doc_parquet(path, cot):
    d = pd.read_parquet(path, columns=["id", "origin", "week", cot])
    out = {}
    for o in ORIGINS:
        x = d[d["origin"] == weeks[o]]
        assert np.array_equal(x["id"].to_numpy()[::H], ids) and len(x) == len(ids) * H
        out[o] = x[cot].to_numpy(dtype=float).reshape(len(ids), H)
    return out


tg_nt = json.load(open(os.path.join(NT, "thoi_gian.json"), encoding="utf-8"))["thoi_gian_phut"]
for name in ["Chronos2", "Chronos2_co_gia"]:
    comp[name] = doc_parquet(os.path.join(NT, f"du_bao_{name}.parquet"), "yhat")
    phut[name], phan_cung[name] = tg_nt[name], "Kaggle T4"
if os.path.isdir(NT2):
    tg2 = json.load(open(os.path.join(NT2, "thoi_gian_thu_nghiem.json"), encoding="utf-8"))
    for p in sorted(glob.glob(os.path.join(NT2, "thu_nghiem_*.parquet"))):
        name = os.path.basename(p)[len("thu_nghiem_"):-len(".parquet")]
        cols = pd.read_parquet(p).columns
        for c in [c for c in cols if c == "yhat" or c.startswith("q")]:
            key = f"{name}" if c == "yhat" else f"{name}_{c}"
            comp[key] = doc_parquet(p, c)
            phut[key], phan_cung[key] = tg2["thoi_gian_phut"][name], "Kaggle T4"
print("thành phần:", sorted(comp), flush=True)


# ---------------------------------------------------------------- chấm điểm
def vn1_of(fc, origins, mask=None):
    st = {o: store[o] for o in origins}
    return v2.vn1(st, origins, lambda o: fc[o], mask) * 100


def hang(ho, nhanh, model, fc, thanh_phan_dung):
    per = [base.score(store, [o], lambda o: fc[o]) for o in TEST]
    row = {"ho": ho, "nhanh": nhanh, "model": model, "vn1_val": vn1_of(fc, VAL), "vn1_test": vn1_of(fc, TEST),
           "mae_test": np.mean([s["wmape"] for s in per]) * 100, "bias_test": np.mean([s["bias"] for s in per]) * 100}
    for g in ["smooth", "erratic", "intermittent", "lumpy"]:
        c = base.GROUPS.index(g)
        row[f"vn1_{g}"] = vn1_of(fc, TEST, lambda o, c=c: store[o]["group"] == c)
    row["thoi_gian_phut"] = round(sum(phut.get(k, 0.0) for k in thanh_phan_dung), 2)
    hc = sorted({phan_cung.get(k, "CPU (PC)") for k in thanh_phan_dung})
    row["phan_cung"] = " + ".join(hc)
    return row


# ---------------------------------------------------------------- tối ưu trên mốc xác thực
def chuan_bi(names, mask_fn=None):
    """Cho mỗi mốc xác thực: P (số thành phần, số ô), a (số ô) chỉ trên ô hợp lệ (và thuộc nhóm nếu có mask)."""
    out = []
    for o in VAL:
        s = store[o]
        m = s["valid"] if mask_fn is None else s["valid"] & mask_fn(o)[:, None]
        if m.sum() == 0:
            continue
        a = s["actual"][m]
        if a.sum() <= 0:
            continue
        out.append((np.stack([comp[n][o][m] for n in names]), a))
    return out


def diem(w, data, k=1.0):
    per = []
    for P, a in data:
        e = k * (w @ P) - a
        per.append((np.abs(e).sum() + abs(e.sum())) / a.sum())
    return float(np.mean(per))


def luoi(n, step):
    q = int(round(1 / step))
    return np.array([c for c in itertools.product(range(q + 1), repeat=n) if sum(c) == q], dtype=float) / q


def tim_trong_so(names, data, step):
    """Tìm trọng số không âm, tổng 1 trên lưới bước `step`; với nhiều thành phần dùng lưới thô rồi tinh chỉnh quanh điểm tốt nhất."""
    if len(names) == 1:
        return np.array([1.0]), diem(np.array([1.0]), data)
    g = luoi(len(names), step if len(names) <= 5 else 0.1)
    vals = [diem(w, data) for w in g]
    w = g[int(np.argmin(vals))]
    best = min(vals)
    if len(names) > 5 and step < 0.1:                       # tinh chỉnh: dời từng cặp thành phần một bước nhỏ
        cai_thien = True
        while cai_thien:
            cai_thien = False
            for i, j in itertools.permutations(range(len(names)), 2):
                if w[i] >= step - 1e-9:
                    w2 = w.copy(); w2[i] -= step; w2[j] += step
                    v = diem(w2, data)
                    if v < best - 1e-12:
                        w, best, cai_thien = w2, v, True
    return np.round(w, 4), best


def tim_k(w, data):
    vals = [diem(w, data, k) for k in K_GRID]
    return float(K_GRID[int(np.argmin(vals))]), min(vals)


def ap_dung_toan_cuc(names, w, k=1.0):
    return {o: k * sum(x * comp[n][o] for n, x in zip(names, w) if x > 0) for o in ORIGINS}


def ap_dung_theo_nhom(chon):
    """chon: {mã nhóm: (names, w, k)}; nhóm khác (dormant, no_price, chua_ra_mat) giữ dự báo 0 như v2."""
    out = {}
    for o in ORIGINS:
        g = store[o]["group"]
        f = np.zeros((len(ids), H))
        for code, (names, w, k) in chon.items():
            m = g == code
            f[m] = k * sum(x * comp[n][o][m] for n, x in zip(names, w) if x > 0)
        out[o] = f
    return out


rows, chosen, du_bao = [], {}, {}


def ghi(ho, nhanh, model, fc, dung, info=None):
    rows.append(hang(ho, nhanh, model, fc, dung))
    du_bao[model] = fc
    if info is not None:
        chosen[model] = info
    r = rows[-1]
    print(f"{model:40s} val {r['vn1_val']:.2f}  test {r['vn1_test']:.2f}", flush=True)


t0 = time.time()
# Mốc so sánh và từng thành phần (không chia nhóm)
ghi("moc_so_sanh", "naive", "naive", comp["naive"], ["naive"])
v2_cu = json.load(open(os.path.join(ROOT, "reports", "forecast_v2", "results.json"), encoding="utf-8"))["chosen"]["blend_weights"]
ten_cu = {"moi": "gbm", "trung_vi": "gbm_trung_vi", "naive": "naive", "mean13": "mean13", "tsb_a0.2": "tsb_a0.2"}
chon_cu = {GROUPS5.index(g): ([ten_cu[c] for c in w], np.array(list(w.values())), 1.0) for g, w in v2_cu.items()}
ghi("to_hop", "co_nhom", "v2_trong_so_cu", ap_dung_theo_nhom(chon_cu), list(ten_cu.values()),
    {"theo_nhom": {g: {ten_cu[c]: x for c, x in w.items() if x > 0} for g, w in v2_cu.items()}})

GBMS = [k for k in ("gbm", "gbm_p0", "gbm_p1", "gbm_trung_vi") if k in comp]
for k in GBMS:
    ghi("cay", "khong_nhom", k, comp[k], [k])
NEN = [k for k in comp if k.startswith("Chronos2") or k.startswith("C2") or k.startswith("BoltBase")]
for k in NEN:
    rows.append(hang("nen_tang", "khong_nhom", k, comp[k], [k]))
best_gbm = min(GBMS, key=lambda k: vn1_of(comp[k], VAL))
best_nen = min(NEN, key=lambda k: vn1_of(comp[k], VAL))
print("GBM tốt nhất theo val:", best_gbm, "| nền tảng tốt nhất theo val:", best_nen, flush=True)

# (b), (d): một mô hình + hệ số k chung
for k_name, ho in [(best_gbm, "cay"), (best_nen, "nen_tang")]:
    data = chuan_bi([k_name])
    k, _ = tim_k(np.array([1.0]), data)
    ghi(ho, "khong_nhom", f"{k_name}_k", ap_dung_toan_cuc([k_name], [1.0], k), [k_name], {"thanh_phan": {k_name: 1.0}, "k": k})

# (c): trộn toàn cục một bộ trọng số chung (+ k)
CO_BAN = [best_gbm, "gbm_trung_vi", "naive", "mean13", "tsb_a0.2"]
CO_BAN = list(dict.fromkeys(CO_BAN))
for ten, names in [("tron_toan_cuc_v2", CO_BAN), ("tron_toan_cuc_v2_nen_tang", CO_BAN + [best_nen])]:
    data = chuan_bi(names)
    w, _ = tim_trong_so(names, data, 0.05)
    ghi("to_hop", "khong_nhom", ten, ap_dung_toan_cuc(names, w), names, {"thanh_phan": dict(zip(names, w.tolist())), "k": 1.0})
    k, _ = tim_k(w, data)
    ghi("to_hop", "khong_nhom", ten + "_k", ap_dung_toan_cuc(names, w, k), names,
        {"thanh_phan": dict(zip(names, w.tolist())), "k": k})

# Bước 2: trộn theo nhóm (+ k theo nhóm)
for ten, names in [("tron_theo_nhom_v2", CO_BAN), ("tron_theo_nhom_v2_nen_tang", CO_BAN + [best_nen])]:
    chon, chon_k, info, info_k = {}, {}, {}, {}
    for code, g in enumerate(GROUPS5):
        data = chuan_bi(names, lambda o, code=code: store[o]["group"] == code)
        w, _ = tim_trong_so(names, data, 0.05)
        k, _ = tim_k(w, data)
        chon[code], chon_k[code] = (names, w, 1.0), (names, w, k)
        info[g] = {n: x for n, x in zip(names, w.tolist()) if x > 0}
        info_k[g] = {"trong_so": info[g], "k": k}
    ghi("to_hop", "co_nhom", ten, ap_dung_theo_nhom(chon), names, {"theo_nhom": info})
    ghi("to_hop", "co_nhom", ten + "_k", ap_dung_theo_nhom(chon_k), names, {"theo_nhom": info_k})

bang = pd.DataFrame(rows).round(2)
bang.to_csv(os.path.join(HERE, "ketqua.csv"), index=False)
best = bang[bang["ho"] != "moc_so_sanh"].sort_values("vn1_val").iloc[0]
chosen["_tot_nhat_theo_val"] = {"model": best["model"], "vn1_val": float(best["vn1_val"]), "vn1_test": float(best["vn1_test"])}
# Hệ số k chọn trên 2022 không chuyển được sang 2023 (độ lệch đổi chiều giữa hai năm), nên chọn thêm bản tốt nhất không dùng k
best_nk = bang[(bang["ho"] != "moc_so_sanh") & ~bang["model"].str.endswith("_k")].sort_values("vn1_val").iloc[0]
chosen["_tot_nhat_theo_val_khong_k"] = {"model": best_nk["model"], "vn1_val": float(best_nk["vn1_val"]),
                                        "vn1_test": float(best_nk["vn1_test"])}
json.dump(chosen, open(os.path.join(HERE, "trong_so_chon.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
os.makedirs(os.path.join(HERE, "du_bao"), exist_ok=True)
for name, fc in du_bao.items():
    pd.concat([pd.DataFrame({"id": np.repeat(ids, H), "origin": weeks[o], "week": np.tile(weeks[o:o + H].values, len(ids)),
                             "yhat": np.clip(fc[o], 0, None).ravel()}) for o in ORIGINS]).to_parquet(
        os.path.join(HERE, "du_bao", f"du_bao_{name}.parquet"), index=False)
pd.set_option("display.width", 250)
print(bang.sort_values("vn1_val").to_string(index=False))
print(f"Tốt nhất theo val: {best['model']} (val {best['vn1_val']}, test {best['vn1_test']}); "
      f"không dùng k: {best_nk['model']} (val {best_nk['vn1_val']}, test {best_nk['vn1_test']}); {time.time() - t0:.0f}s")
