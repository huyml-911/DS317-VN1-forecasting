"""Export the V2-row forecasts of the final old-split run to team-format CSVs (id, origin, week, yhat revenue).

Source: kaggle_final_old_split/pulled/final_old_split/du_bao (V0 control run of scripts/final_old_split_run.py; the team sheet "V2 row" equals it).
Rows written as <ROW>_V2_<YYYYQn>_<seed>.csv:
  NAIVE, TSB (tsb_a0.2), C2 (Chronos-2): seed 0 only (deterministic, stored in the static file).
  GBM: gbm_v0 for seeds 0, 1, 2 (scored per seed, scores averaged like the team sheet).
  TRON: group blend (weights from trong_so_tron.json) applied to the seed-averaged GBM forecast, written as seed 0.
Only forecast arrays and calendar metadata are read here; no actuals are touched.
"""
import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle_final_old_split", "pulled", "final_old_split")
ORIGINS = (79, 92, 105, 118, 131, 144, 157, 170)
H = 13
GROUP_NAMES = ["smooth", "erratic", "intermittent", "lumpy", "new"]  # codes 5..7 use the "chung" weights


def blend(group, gbm, c2, naive, tsb, w):
    parts = {"gbm": gbm, "C2": c2, "naive": naive, "tsb_a0.2": tsb}
    pred = sum(v * parts[k] for k, v in w["chung"].items())
    for code, name in enumerate(GROUP_NAMES):
        take = group == code
        pred[take] = sum(v * parts[k][take] for k, v in w["theo_nhom"][name].items())
    return pred


def quarter_token(date):
    return f"{date[:4]}Q{(int(date[5:7]) - 1) // 3 + 1}"


def write(path, ids, origin, dates, mat):
    with open(path, "w", newline="") as f:
        f.write("id,origin,week,yhat\n")
        for u, row in zip(ids, mat):
            for d, y in zip(dates, row):
                f.write(f"{u},{origin},{d},{float(y):.6f}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    meta = np.load(os.path.join(SRC, "meta.npz"), allow_pickle=True)
    ids, all_dates = [str(x) for x in meta["ids"]], [str(x) for x in meta["dates"]]
    w = json.load(open(os.path.join(SRC, "trong_so_tron.json"), encoding="utf-8"))
    for o in ORIGINS:
        dates = all_dates[o:o + H]
        q = quarter_token(dates[0])
        st = np.load(os.path.join(SRC, "du_bao", f"o{o}_static.npz"))
        c2, naive, tsb = (st[k].astype(np.float64) for k in ("c2", "naive", "tsb"))
        group = st["group"]
        gbm = [np.load(os.path.join(SRC, "du_bao", f"o{o}_s{s}.npz"))["gbm_v0"].astype(np.float64) for s in range(3)]
        out = {("NAIVE", 0): naive, ("TSB", 0): tsb, ("C2", 0): c2,
               ("TRON", 0): blend(group, np.mean(gbm, axis=0), c2, naive, tsb, w)}
        for s, g in enumerate(gbm):
            out[("GBM", s)] = g
        for (row, seed), mat in out.items():
            assert mat.shape == (len(ids), H) and np.isfinite(mat).all(), (row, seed, o)
            write(os.path.join(a.out_dir, f"{row}_V2_{q}_{seed}.csv"), ids, o, dates, mat)
        print(f"origin {o}: wrote {len(out)} files, quarter token {q}, {len(ids)} series", flush=True)


if __name__ == "__main__":
    main()
