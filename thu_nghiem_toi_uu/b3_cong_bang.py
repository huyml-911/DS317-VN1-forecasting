"""So sánh công bằng giữa các họ phương pháp. Quy tắc chung cho mọi phương pháp:

* cùng 8 mốc (xác thực 2022, kiểm tra 2023), cùng tập chuỗi, cùng ô chấm (bỏ ô giai đoạn phẳng), cùng vn1();
  ở mỗi mốc chỉ dùng dữ liệu trước mốc (GBM học lại, mô hình nền tảng nhận lại ngữ cảnh hoặc tinh chỉnh lại);
* mỗi phương pháp chạy với cả hai cách lấy lịch sử: từ history_start_week ("tu_history_start") và từ tuần bán đầu tiên
  ("tu_tuan_ban_dau", giữ cả giai đoạn phẳng);
* không hệ số k, không chỉnh hậu kỳ; cắt âm về 0, chuỗi chưa có lịch sử trước mốc dự báo 0;
* mỗi họ chọn MỘT cấu hình trên 4 mốc xác thực trong lưới khai báo trước (bảng ghi số cấu hình đã thử);
* bản trộn chỉ dùng: 3 phương pháp thống kê + GBM đã chọn + mô hình nền tảng đã chọn, cùng cách lấy lịch sử,
  lưới trọng số bước 0,05 (không âm, tổng 1); có nhóm = 5 bộ trọng số theo nhóm Syntetos-Boylan, không nhóm = 1 bộ chung.
* nhãn nhóm để chấm và để trộn theo nhóm lấy từ series_state() với lịch sử chuẩn, giống nhau cho mọi phương pháp.

Chạy:  python thu_nghiem_toi_uu/b3_cong_bang.py      Ghi: so_sanh_cong_bang.csv, so_sanh_cong_bang_chi_tiet.csv,
       so_sanh_cong_bang.json, du_bao_cong_bang/du_bao_<model>.parquet
"""
import importlib.util
import itertools
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NT = os.path.join(ROOT, "huy_mo_hinh_nen_tang")
_spec = importlib.util.spec_from_file_location("forecast_v2", os.path.join(ROOT, "scripts", "07_forecast_v2.py"))
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)
base, H = v2.base, v2.H
VAL, TEST = v2.VAL_ORIGINS, v2.TEST_ORIGINS
ORIGINS = VAL + TEST
GROUPS5 = ["smooth", "erratic", "intermittent", "lumpy", "new"]

D, ids, weeks, _ = base.load_data()
store = {o: v2.init_store(o, D) for o in ORIGINS}
NAIVE_KY = [v2.vn1({o: store[o]}, [o], lambda o: store[o]["fc"]["naive"]) * 100 for o in TEST]


def doc_npy(thu_muc, name):
    return {o: m for o, m in zip(ORIGINS, np.load(os.path.join(thu_muc, f"{name}.npy")))}


def doc_parquet(path, cot):
    d = pd.read_parquet(path, columns=["id", "origin", "week", cot])
    out = {}
    for o in ORIGINS:
        x = d[d["origin"] == weeks[o]]
        assert np.array_equal(x["id"].to_numpy()[::H], ids) and len(x) == len(ids) * H
        out[o] = x[cot].to_numpy(dtype=float).reshape(len(ids), H)
    return out


TN = os.path.join(NT, "ket_qua_kaggle_thu_nghiem", "ket_qua", "Huy_thu_nghiem")
tg_tn = json.load(open(os.path.join(TN, "thoi_gian_thu_nghiem.json"), encoding="utf-8"))["thoi_gian_phut"]
tg_bolt = json.load(open(os.path.join(NT, "ket_qua_kaggle", "ket_qua", "Huy", "thoi_gian.json"), encoding="utf-8"))["thoi_gian_phut"]

# Lưới ứng viên khai báo trước cho từng họ, theo từng cách lấy lịch sử: tên -> (hàm đọc, phút, phần cứng)
LICH_SU = {"tu_history_start": os.path.join(HERE, "thanh_phan"), "tu_tuan_ban_dau": os.path.join(HERE, "thanh_phan_tu_tuan_ban_dau")}
NEN_TANG = {
    "tu_history_start": [("C2", "C2"), ("C2_khong_cheo", "C2_khong_cheo"), ("C2_so_luong", "C2_so_luong"),
                         ("C2_co_gia", "C2_co_gia"), ("BoltBase", "BoltBase"), ("C2_tc1000", "C2_tc1000"), ("C2_tc300", "C2_tc300")],
    "tu_tuan_ban_dau": [("C2", "C2_tu_tuan_ban_dau")],
}


def ung_vien(ls):
    tp = LICH_SU[ls]
    tg = json.load(open(os.path.join(tp, "thoi_gian.json"), encoding="utf-8"))
    ho = {"thong_ke": {}, "cay": {}, "nen_tang": {}}
    for k in ("naive", "mean13", "tsb_a0.2"):
        ho["thong_ke"][k] = (doc_npy(tp, k), 0.0, "CPU (PC)")
    for k in ("gbm", "gbm_p0", "gbm_p1", "gbm_trung_vi"):
        ho["cay"][k] = (doc_npy(tp, k), tg[k], "CPU (PC)")
    for ten, tep in NEN_TANG[ls]:                     # chỉ phân vị 0,5: chọn phân vị cao hơn là một kiểu hậu chỉnh như k
        ho["nen_tang"][ten] = (doc_parquet(os.path.join(TN, f"thu_nghiem_{tep}.parquet"), "yhat"), tg_tn[tep], "Kaggle T4")
    return ho


def vn1_of(fc, origins, mask=None):
    return v2.vn1({o: store[o] for o in origins}, origins, lambda o: fc[o], mask) * 100


def hang(ho, nhanh, ls, model, fc, phut, phan_cung, n_thu):
    per = [base.score(store, [o], lambda o: fc[o]) for o in TEST]
    row = {"ho": ho, "nhanh": nhanh, "lich_su": ls, "model": model, "so_cau_hinh": n_thu,
           "vn1_val": vn1_of(fc, VAL), "vn1_test": vn1_of(fc, TEST),
           "mae_test": np.mean([s["wmape"] for s in per]) * 100, "bias_test": np.mean([s["bias"] for s in per]) * 100}
    ky = [vn1_of(fc, [o]) for o in TEST]
    for i, v in enumerate(ky, 1):
        row[f"vn1_test_ky{i}"] = v
    row["so_ky_thang_naive"] = int(sum(v < n for v, n in zip(ky, NAIVE_KY)))
    for g in ["smooth", "erratic", "intermittent", "lumpy"]:
        c = base.GROUPS.index(g)
        row[f"vn1_{g}"] = vn1_of(fc, TEST, lambda o, c=c: store[o]["group"] == c)
    row["thoi_gian_phut"], row["phan_cung"] = round(phut, 2), phan_cung
    return row


def chuan_bi(fcs, mask_fn=None):
    out = []
    for o in VAL:
        s = store[o]
        m = s["valid"] if mask_fn is None else s["valid"] & mask_fn(o)[:, None]
        a = s["actual"][m]
        if a.sum() > 0:
            out.append((np.stack([f[o][m] for f in fcs]), a))
    return out


def diem(w, data):
    return float(np.mean([(np.abs(w @ P - a).sum() + abs((w @ P - a).sum())) / a.sum() for P, a in data]))


LUOI5 = np.array([c for c in itertools.product(range(21), repeat=5) if sum(c) == 20], dtype=float) / 20


def tim_trong_so(fcs, mask_fn=None):
    data = chuan_bi(fcs, mask_fn)
    vals = [diem(w, data) for w in LUOI5]
    return LUOI5[int(np.argmin(vals))]


def tong_theo_chuoi(fc):
    """Mỗi kỳ kiểm tra: tổng |sai số|, tổng sai số, tổng thực tế của TỪNG chuỗi (chỉ ô hợp lệ) -> mảng (4, số chuỗi, 3)."""
    out = []
    for o in TEST:
        s = store[o]
        e = np.where(s["valid"], fc[o] - s["actual"], 0.0)
        out.append(np.stack([np.abs(e).sum(axis=1), e.sum(axis=1), np.where(s["valid"], s["actual"], 0.0).sum(axis=1)], axis=1))
    return np.stack(out)


def bootstrap(fc_a, fc_b, n=1000, seed=0):
    """Khoảng tin cậy 95% của (vn1_test A - vn1_test B), lấy mẫu lại chuỗi có hoàn lại, cùng một mẫu cho cả hai."""
    ta, tb = tong_theo_chuoi(fc_a), tong_theo_chuoi(fc_b)
    rng = np.random.default_rng(seed)
    N = len(ids)
    diffs = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
        sa = [(w @ t[:, 0] + abs(w @ t[:, 1])) / (w @ t[:, 2]) for t in ta]
        sb = [(w @ t[:, 0] + abs(w @ t[:, 1])) / (w @ t[:, 2]) for t in tb]
        diffs.append((np.mean(sa) - np.mean(sb)) * 100)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    goc = vn1_of(fc_a, TEST) - vn1_of(fc_b, TEST)
    return {"chenh_lech": round(goc, 2), "ci95": [round(lo, 2), round(hi, 2)],
            "ket_luan": "không khác biệt rõ" if lo <= 0 <= hi else ("A tốt hơn rõ" if hi < 0 else "B tốt hơn rõ")}


# ---------------------------------------------------------------- chạy
rows, rows_tron, chi_tiet, chon, du_bao, tat_ca = [], [], [], {}, {}, {}
ho_all = {ls: ung_vien(ls) for ls in LICH_SU}
SO_CAU_HINH = {h: sum(len(ho_all[ls][h]) for ls in LICH_SU) for h in ("thong_ke", "cay", "nen_tang")}
assert all(v <= 8 for v in SO_CAU_HINH.values()), SO_CAU_HINH
for ls in LICH_SU:
    ho = ho_all[ls]
    chon[ls], da_chon = {}, {}
    for h, cands in ho.items():
        scores = {k: vn1_of(v[0], VAL) for k, v in cands.items()}
        for k, (fc, phut, hc) in cands.items():
            chi_tiet.append(hang(h, "ung_vien", ls, k, fc, phut, hc, SO_CAU_HINH[h]))
            tat_ca[(h, ls, k)] = (scores[k], fc)
        best = min(scores, key=scores.get)
        fc, phut, hc = cands[best]
        da_chon[h] = (best, fc, phut, hc)
        chon[ls][h] = {"model": best, "vn1_val": round(scores[best], 2)}
        rows.append(hang(h, "tot_nhat_theo_val", ls, best, fc, phut, hc, SO_CAU_HINH[h]))
        du_bao[f"{h}_{ls}_{best}"] = fc
    # Bản trộn: 3 thống kê + GBM đã chọn + nền tảng đã chọn (cùng cách lấy lịch sử)
    names = ["naive", "mean13", "tsb_a0.2", da_chon["cay"][0], da_chon["nen_tang"][0]]
    fcs = [ho["thong_ke"][k][0] for k in ("naive", "mean13", "tsb_a0.2")] + [da_chon["cay"][1], da_chon["nen_tang"][1]]
    phut = da_chon["cay"][2] + da_chon["nen_tang"][2]
    w = tim_trong_so(fcs)
    fc_kn = {o: sum(x * f[o] for x, f in zip(w, fcs)) for o in ORIGINS}
    rows_tron.append(hang("to_hop", "khong_nhom", ls, "tron_toan_cuc", fc_kn, phut, "CPU (PC) + Kaggle T4", 1))
    chon[ls]["tron_toan_cuc"] = {n: float(x) for n, x in zip(names, w) if x > 0}
    wg = {code: tim_trong_so(fcs, lambda o, code=code: store[o]["group"] == code) for code in range(5)}
    fc_cn = {}
    for o in ORIGINS:     # nhóm ngoài 5 nhóm chính (dormant, no_price, chưa ra mắt) dùng bộ trọng số chung, không ép về 0
        grp, f = store[o]["group"], fc_kn[o].copy()
        for code, wc in wg.items():
            m = grp == code
            f[m] = sum(x * ff[o][m] for x, ff in zip(wc, fcs))
        fc_cn[o] = f
    rows_tron.append(hang("to_hop", "co_nhom", ls, "tron_theo_nhom", fc_cn, phut, "CPU (PC) + Kaggle T4", 5))
    chon[ls]["tron_theo_nhom"] = {GROUPS5[c]: {n: float(x) for n, x in zip(names, wc) if x > 0} for c, wc in wg.items()}
    du_bao[f"to_hop_khong_nhom_{ls}"], du_bao[f"to_hop_co_nhom_{ls}"] = fc_kn, fc_cn
    tat_ca[("to_hop_khong_nhom", ls, "tron_toan_cuc")] = (vn1_of(fc_kn, VAL), fc_kn)
    tat_ca[("to_hop_co_nhom", ls, "tron_theo_nhom")] = (vn1_of(fc_cn, VAL), fc_cn)
    print(ls, json.dumps(chon[ls], ensure_ascii=False), flush=True)

# Lựa chọn cuối của mỗi họ: tốt nhất theo val trong toàn bộ lưới (cả hai cách lấy lịch sử)
cuoi = {}
for h in ("thong_ke", "cay", "nen_tang", "to_hop_khong_nhom", "to_hop_co_nhom"):
    k = min((key for key in tat_ca if key[0] == h), key=lambda key: tat_ca[key][0])
    cuoi[h] = k
chon["lua_chon_cuoi_moi_ho"] = {h: {"lich_su": k[1], "model": k[2], "vn1_val": round(tat_ca[k][0], 2)} for h, k in cuoi.items()}
naive_fc = {o: store[o]["fc"]["naive"] for o in ORIGINS}
cap = {f"{h}_vs_naive": (tat_ca[cuoi[h]][1], naive_fc) for h in cuoi}
cap["cay_vs_nen_tang"] = (tat_ca[cuoi["cay"]][1], tat_ca[cuoi["nen_tang"]][1])
for ls in LICH_SU:
    cap[f"tron_co_nhom_vs_khong_nhom_{ls}"] = (tat_ca[("to_hop_co_nhom", ls, "tron_theo_nhom")][1],
                                               tat_ca[("to_hop_khong_nhom", ls, "tron_toan_cuc")][1])
    cap[f"nen_tang_vs_cay_cung_lich_su_{ls}"] = (du_bao[f"nen_tang_{ls}_{chon[ls]['nen_tang']['model']}"],
                                                 du_bao[f"cay_{ls}_{chon[ls]['cay']['model']}"])
chon["bootstrap_test"] = {k: bootstrap(a, b) for k, (a, b) in cap.items()}
print(json.dumps(chon["bootstrap_test"], ensure_ascii=False, indent=1), flush=True)

bang = pd.concat([pd.DataFrame(rows), pd.DataFrame(rows_tron)]).round(2)
bang.to_csv(os.path.join(HERE, "so_sanh_cong_bang.csv"), index=False)
pd.DataFrame(chi_tiet).round(2).to_csv(os.path.join(HERE, "so_sanh_cong_bang_chi_tiet.csv"), index=False)
json.dump(chon, open(os.path.join(HERE, "so_sanh_cong_bang.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
os.makedirs(os.path.join(HERE, "du_bao_cong_bang"), exist_ok=True)
for name, fc in du_bao.items():
    pd.concat([pd.DataFrame({"id": np.repeat(ids, H), "origin": weeks[o], "week": np.tile(weeks[o:o + H].values, len(ids)),
                             "yhat": np.clip(fc[o], 0, None).ravel()}) for o in ORIGINS]).to_parquet(
        os.path.join(HERE, "du_bao_cong_bang", f"du_bao_{name}.parquet"), index=False)
pd.set_option("display.width", 300)
print(bang.to_string(index=False))
print("Lựa chọn cuối:", json.dumps(chon["lua_chon_cuoi_moi_ho"], ensure_ascii=False))

