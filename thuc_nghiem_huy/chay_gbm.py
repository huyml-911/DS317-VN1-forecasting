"""Chạy cột GBM cho một hoặc nhiều hàng của bảng thực nghiệm VN1, 3 seed mỗi ô, 8 mốc.

Chạy:  python thuc_nghiem_huy/chay_gbm.py V2 L1 Z1 ...  [--seeds 0 1 2] [--threads 6]
Ghi:   du_bao/{hàng}_GBM_{mốc}_{seed}.csv     (id, origin, week, yhat; mốc dạng 2022Q1 ... 2023Q4)
       trung_gian/{hàng}.npz                  dự báo GBM từng seed + Naive, TSB của cùng pipeline (để Trộn)
       ket_qua/{hàng}_GBM.json                điểm từng seed, từng quý, trung bình (và trên tập con † cho S3, T2)
"""
import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("rows", nargs="+")
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--threads", type=int, default=0)
args = ap.parse_args()
if args.threads:
    os.environ["OMP_NUM_THREADS"] = str(args.threads)

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as pl       # noqa: E402

HERE = pl.HERE
for d in ("du_bao", "trung_gian", "ket_qua", "_cache"):
    os.makedirs(os.path.join(HERE, d), exist_ok=True)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def ghi_csv(g, row, model, o, seed, fc):
    df = pd.DataFrame({"id": np.repeat(g.ids, pl.H), "origin": g.weeks[o].date(),
                       "week": np.tile(g.weeks[o:o + pl.H].date if o + pl.H <= len(g.weeks) else
                                       pd.date_range(g.weeks[o], periods=pl.H, freq="7D").date, len(g.ids)),
                       "yhat": np.clip(fc, 0, None).ravel()})
    df.to_csv(os.path.join(HERE, "du_bao", f"{row}_{model}_{pl.ten_moc(g, o)}_{seed}.csv"), index=False, float_format="%.4f")


def diem(g, fcs, subset=None):
    """fcs: {seed: {o: fc}}. Trả về điểm trung bình seed của kiểm tra, xác thực, từng quý (và trên tập con)."""
    out = {"theo_seed": {}, "theo_quy": {}}
    for s, fc in fcs.items():
        out["theo_seed"][s] = {"kiem_tra": pl.vn1(g, fc, pl.TEST), "xac_thuc": pl.vn1(g, fc, pl.VAL)}
    for o in pl.ORIGINS:
        out["theo_quy"][pl.ten_moc(g, o)] = float(np.mean([pl.vn1(g, fc, [o]) for fc in fcs.values()]))
    out["kiem_tra"] = float(np.mean([v["kiem_tra"] for v in out["theo_seed"].values()]))
    out["xac_thuc"] = float(np.mean([v["xac_thuc"] for v in out["theo_seed"].values()]))
    out["do_lech_seed_kiem_tra"] = float(np.std([v["kiem_tra"] for v in out["theo_seed"].values()]))
    if subset is not None:
        m = lambda o: subset[o]
        out["tap_con"] = {"kiem_tra": float(np.mean([pl.vn1(g, fc, pl.TEST, m) for fc in fcs.values()])),
                          "xac_thuc": float(np.mean([pl.vn1(g, fc, pl.VAL, m) for fc in fcs.values()]))}
    return out


def main():
    log("nạp dữ liệu")
    g = pl.Goc()
    Dv2 = g.D_v2()
    subset = {o: pl.tap_con(g, Dv2, o) for o in pl.ORIGINS}       # tập con † theo dữ liệu chuẩn trước mốc
    np.savez_compressed(os.path.join(HERE, "trung_gian", "tap_con.npz"),
                        **{str(o): subset[o] for o in pl.ORIGINS}, ids=g.ids)
    for row in args.rows:
        c = pl.cfg_of(row)
        log(f"== {row}: {c}")
        t0 = time.time()
        fcs, don_gian = pl.chay_gbm(g, c, args.seeds, os.path.join(HERE, "_cache", row), log)
        for s in args.seeds:
            for o in pl.ORIGINS:
                ghi_csv(g, row, "GBM", o, s, fcs[s][o])
        np.savez_compressed(os.path.join(HERE, "trung_gian", f"{row}.npz"),
                            **{f"gbm_{s}_{o}": fcs[s][o] for s in args.seeds for o in pl.ORIGINS},
                            **{f"naive_{o}": don_gian[o][0] for o in pl.ORIGINS},
                            **{f"tsb_{o}": don_gian[o][1] for o in pl.ORIGINS})
        res = diem(g, fcs, subset)
        res.update({"hang": row, "mo_hinh": "GBM", "cau_hinh": c, "seeds": args.seeds,
                    "phut": round((time.time() - t0) / 60, 1),
                    "naive": {"kiem_tra": pl.vn1(g, {o: don_gian[o][0] for o in pl.ORIGINS}, pl.TEST),
                              "xac_thuc": pl.vn1(g, {o: don_gian[o][0] for o in pl.ORIGINS}, pl.VAL)},
                    "tsb": {"kiem_tra": pl.vn1(g, {o: don_gian[o][1] for o in pl.ORIGINS}, pl.TEST),
                            "xac_thuc": pl.vn1(g, {o: don_gian[o][1] for o in pl.ORIGINS}, pl.VAL)}})
        json.dump(res, open(os.path.join(HERE, "ket_qua", f"{row}_GBM.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        log(f"== {row} xong ({res['phut']} phút): kiểm tra {res['kiem_tra']:.2f} (xác thực {res['xac_thuc']:.2f}); "
            f"theo seed {json.dumps({s: round(v['kiem_tra'], 2) for s, v in res['theo_seed'].items()})}")


if __name__ == "__main__":
    main()
