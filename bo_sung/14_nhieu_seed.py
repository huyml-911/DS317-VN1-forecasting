"""Độ ổn định của bản cải tiến qua nhiều seed, mức quan trọng đặc trưng, và trước/sau của bước làm giàu đặc trưng.

Dùng đúng các hàm và cấu hình đã chọn của scripts/07_forecast_v2.py (mô hình "moi" + mô hình trung vị + trộn theo nhóm).
Seed tác động lên việc lấy mẫu dòng huấn luyện và lên random_state của HistGradientBoosting.
Seed 0 chính là lần chạy của 07_forecast_v2.py nên không chạy lại ở đây.

Các phần (ghi kết quả ngay sau mỗi phần, nên dừng giữa chừng vẫn giữ được phần đã xong):
  1. Mức quan trọng đặc trưng: hoán vị từng đặc trưng và từng họ đặc trưng tại mốc kiểm tra 2023-10-09, đo mức tăng MAE% doanh thu.
  2. Trước/sau làm giàu: mô hình trung bình với 23 đặc trưng cũ (trọng số mũ 0,5) chấm trên 4 mốc kiểm tra.
  3. Seed 1..4: chạy lại toàn bộ trên mốc xác thực (chọn tỷ lệ trộn) rồi mốc kiểm tra.

Đầu ra: reports/bo_sung/nhieu_seed/ (muc_quan_trong.csv, truoc_sau_lam_giau.json, seed_<k>.json, tong_hop_seed.csv)
Chạy: python bo_sung/14_nhieu_seed.py [--seeds 1 2 3 4] [--skip-importance] [--skip-old]
"""
import argparse
import importlib.util
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "bo_sung", "nhieu_seed")
spec = importlib.util.spec_from_file_location("v2", os.path.join(ROOT, "scripts", "07_forecast_v2.py"))
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
v2.OUT, v2.CACHE = OUT, os.path.join(OUT, "_cache")
H, VAL, TEST, GROUPS = v2.H, v2.VAL_ORIGINS, v2.TEST_ORIGINS, v2.GROUPS
CFG = {"loss": "poisson", "iters": 250, "lr": 0.07, "leaves": 63, "min_leaf": 100, "p": 0.5}   # cấu hình "moi" đã chọn
COMPS = ["moi", "trung_vi", "naive", "mean13", "tsb_a0.2"]
FAMILY = {
    "Lịch sử doanh thu của chuỗi": ["last", "lag2", "lag3", "lag4", "m4", "m8", "m13", "m26", "m52", "max13", "max52", "std13",
                                    "trend_4_13", "trend_13_52", "log_scale"],
    "Trạng thái bán (tần suất, tuổi, nhóm)": ["age", "zero_run", "nz4", "nz13", "nz26", "nz52", "adi", "cv2", "group"],
    "Mùa vụ và lịch": ["q4_share", "flag_q4", "woy", "is_bf", "season_global", "season_client", "season_own", "season_own_h13", "season_global_2y"],
    "Nhà bán hàng, kho, sản phẩm": [f"{a}_{b}" for a in ("client", "wh", "prod") for b in ("log13", "mom_4_13", "mom_13_52", "n", "share")]
                                   + ["prod_sibling_level", "client"],
    "Giá": ["log_price", "price_rel", "price_chg"],
    "Tầm dự báo": ["h"],
}


def dump(obj, name):
    json.dump(obj, open(os.path.join(OUT, name), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def importance(D, n_series, o=170, repeats=3):
    """Hoán vị đặc trưng trên các dòng của mốc o; thước đo là MAE% của doanh thu (dự báo x mức chuẩn hóa)."""
    v2.SEED = 0
    X, y, w = v2.training_set(o, 0)
    cat = [v2.ALL.index(c) for c in ("group", "client")]
    weight = w ** CFG["p"]
    m = HistGradientBoostingRegressor(loss="poisson", max_iter=CFG["iters"], learning_rate=CFG["lr"], max_leaf_nodes=CFG["leaves"],
                                      min_samples_leaf=CFG["min_leaf"], l2_regularization=1.0, categorical_features=cat, random_state=0)
    m.fit(X, np.clip(y, 0, 30), sample_weight=weight / weight.mean())
    del X, y, w
    Xo, yo = np.load(os.path.join(v2.CACHE, f"X_{o}.npy")), np.load(os.path.join(v2.CACHE, f"y_{o}.npy"))
    s = np.repeat(np.load(os.path.join(v2.CACHE, f"s_{o}.npy")), H)
    act = yo * s
    wape = lambda Z: float(np.abs(np.clip(m.predict(Z), 0, None) * s - act).sum() / act.sum())
    base_w = wape(Xo)
    rng = np.random.default_rng(0)
    rows = []
    for c in v2.ALL:
        j = v2.ALL.index(c)
        inc = []
        for _ in range(repeats):
            Z = Xo.copy(); Z[:, j] = Z[rng.permutation(len(Z)), j]
            inc.append(wape(Z) - base_w)
        rows.append({"loai": "đặc trưng", "ten": c, "tang_mae_pct": float(np.mean(inc) * 100)})
    for fam, cols in FAMILY.items():
        idx = [v2.ALL.index(c) for c in cols]
        inc = []
        for _ in range(repeats):
            Z = Xo.copy(); perm = rng.permutation(len(Z))
            Z[:, idx] = Z[perm][:, idx]
            inc.append(wape(Z) - base_w)
        rows.append({"loai": "họ đặc trưng", "ten": fam, "tang_mae_pct": float(np.mean(inc) * 100)})
    t = pd.DataFrame(rows).sort_values(["loai", "tang_mae_pct"], ascending=[True, False])
    t.insert(0, "mae_pct_goc", base_w * 100)
    t.to_csv(os.path.join(OUT, "muc_quan_trong.csv"), index=False, encoding="utf-8-sig")
    print(t.head(25).to_string(index=False), flush=True)


def run_seed(seed, D, ids, weeks, seller0, n_series):
    v2.SEED = seed
    t0 = time.time()
    val = {o: v2.init_store(o, D) for o in VAL}
    for o in VAL:
        val[o]["fc"]["moi"] = v2.fit_predict(o, v2.ALL, CFG, n_series)
        val[o]["fc"]["trung_vi"] = v2.fit_predict(o, v2.ALL, CFG | {"loss": "absolute_error"}, n_series)
    weights = v2.blend_weights(val, VAL, COMPS)
    res = {"seed": seed,
           "xac_thuc": {"tron": v2.summarize(val, VAL, lambda o: v2.blended(val, o, weights)),
                        "moi": v2.summarize(val, VAL, lambda o: val[o]["fc"]["moi"])},
           "ty_le_tron": {GROUPS[c]: {k: x for k, x in w.items() if x > 0} for c, w in weights.items()}}
    del val
    test = {o: v2.init_store(o, D) for o in TEST}
    for o in TEST:
        test[o]["fc"]["moi"] = v2.fit_predict(o, v2.ALL, CFG, n_series)
        test[o]["fc"]["trung_vi"] = v2.fit_predict(o, v2.ALL, CFG | {"loss": "absolute_error"}, n_series)
    res["kiem_tra"] = {"tron": v2.full_scores(test, TEST, lambda o: v2.blended(test, o, weights), seller0, weeks),
                       "moi": v2.full_scores(test, TEST, lambda o: test[o]["fc"]["moi"], seller0, weeks),
                       "trung_vi": v2.full_scores(test, TEST, lambda o: test[o]["fc"]["trung_vi"], seller0, weeks)}
    res["giay"] = round(time.time() - t0)
    dump(res, f"seed_{seed}.json")
    print(f"seed {seed}: xác thực trộn {res['xac_thuc']['tron']['diem_vn1']:.4f}, kiểm tra trộn {res['kiem_tra']['tron']['toan_bo']['diem_vn1']:.4f} "
          f"({res['giay']}s)", flush=True)


def summarize_seeds():
    rows = []
    s0 = json.load(open(os.path.join(ROOT, "reports", "forecast_v2", "results.json"), encoding="utf-8"))
    rows.append({"seed": 0, "xac_thuc_tron": s0["validation_study"]["tron"]["diem_vn1"], "xac_thuc_moi": s0["validation_study"]["moi"]["diem_vn1"],
                 "kiem_tra_tron": s0["test"]["v2_tron_theo_nhom"]["toan_bo"]["diem_vn1"], "kiem_tra_moi": s0["test"]["v2_mo_hinh_trung_binh"]["toan_bo"]["diem_vn1"],
                 "kiem_tra_trung_vi": s0["test"]["v2_mo_hinh_trung_vi"]["toan_bo"]["diem_vn1"],
                 **{f"kiem_tra_tron_{k}": v["diem_vn1"] for k, v in s0["test"]["v2_tron_theo_nhom"]["theo_moc"].items()}})
    for f in sorted(os.listdir(OUT)):
        if f.startswith("seed_") and f.endswith(".json"):
            r = json.load(open(os.path.join(OUT, f), encoding="utf-8"))
            rows.append({"seed": r["seed"], "xac_thuc_tron": r["xac_thuc"]["tron"]["diem_vn1"], "xac_thuc_moi": r["xac_thuc"]["moi"]["diem_vn1"],
                         "kiem_tra_tron": r["kiem_tra"]["tron"]["toan_bo"]["diem_vn1"], "kiem_tra_moi": r["kiem_tra"]["moi"]["toan_bo"]["diem_vn1"],
                         "kiem_tra_trung_vi": r["kiem_tra"]["trung_vi"]["toan_bo"]["diem_vn1"],
                         **{f"kiem_tra_tron_{k}": v["diem_vn1"] for k, v in r["kiem_tra"]["tron"]["theo_moc"].items()}})
    t = pd.DataFrame(rows).drop_duplicates("seed").sort_values("seed")
    num = t.drop(columns="seed") * 100
    t = pd.concat([t[["seed"]].astype(str), num], axis=1)
    agg = pd.DataFrame([["trung bình", *num.mean()], ["nhỏ nhất", *num.min()], ["lớn nhất", *num.max()], ["độ lệch chuẩn", *num.std()]], columns=t.columns)
    out = pd.concat([t, agg], ignore_index=True)
    out.to_csv(os.path.join(OUT, "tong_hop_seed.csv"), index=False, encoding="utf-8-sig")
    print(out.round(2).to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--skip-importance", action="store_true")
    ap.add_argument("--skip-old", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(v2.CACHE, exist_ok=True)
    if a.summary_only:
        summarize_seeds(); return
    D, ids, weeks, seller0 = v2.base.load_data()
    n_series = len(ids)
    t0 = time.time()
    tr = list(range(v2.TRAIN_MIN, max(VAL + TEST) - H + 1, v2.TRAIN_STEP))
    for t in sorted(set(tr) | set(VAL) | set(TEST)):
        v2.cache_origin(t, D, True)
    print(f"đặc trưng: {len(v2.ALL)} cột, {time.time() - t0:.0f}s", flush=True)
    if not a.skip_importance:
        importance(D, n_series)
    if not a.skip_old:
        v2.SEED = 0
        test = {o: v2.init_store(o, D) for o in TEST}
        for o in TEST:
            test[o]["fc"]["cu"] = v2.fit_predict(o, v2.OLD, CFG, n_series)
        dump({"kiem_tra_mo_hinh_trung_binh_23_dac_trung": v2.full_scores(test, TEST, lambda o: test[o]["fc"]["cu"], seller0, weeks)},
             "truoc_sau_lam_giau.json")
        print("trước làm giàu (23 đặc trưng), kiểm tra:", round(v2.vn1(test, TEST, lambda o: test[o]["fc"]["cu"]) * 100, 2), flush=True)
        del test
    for seed in a.seeds:
        run_seed(seed, D, ids, weeks, seller0, n_series)
        summarize_seeds()
    shutil.rmtree(v2.CACHE, ignore_errors=True)


if __name__ == "__main__":
    main()
