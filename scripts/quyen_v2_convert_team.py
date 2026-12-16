"""Validate and convert teammates' V2-row forecast files (data only, never executed) to the scorer's team format.

Inputs (read as plain CSV data): wide (unique_id + 13 date columns) or long (id, origin(date), week, yhat).
Output: <out_dir>/V2_<MODEL>_<YYYYQn>_0.csv with columns id, origin (integer index), week, yhat (revenue).
Checks per origin: series set equals meta.npz ids (15053), the 13 dates equal origin..origin+12 of the meta calendar,
yhat finite and non-negative. A JSON coverage report is written next to the converted files.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META = os.path.join(ROOT, "kaggle_final_old_split", "pulled", "final_old_split", "meta.npz")
ORIGINS = (79, 92, 105, 118, 131, 144, 157, 170)
H = 13


def quarter_token(date):
    return f"{date[:4]}Q{(int(date[5:7]) - 1) // 3 + 1}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_dir")
    ap.add_argument("src_pattern", help="e.g. V2_TiRex_{q}_0.csv")
    ap.add_argument("out_dir")
    ap.add_argument("model", help="model token for the output name")
    ap.add_argument("--fmt", choices=("wide", "long"), required=True)
    a = ap.parse_args()
    meta = np.load(META, allow_pickle=True)
    ids, dates = [str(x) for x in meta["ids"]], [str(x) for x in meta["dates"]]
    idset = set(ids)
    os.makedirs(a.out_dir, exist_ok=True)
    report = {}
    for o in ORIGINS:
        exp = dates[o:o + H]
        q = quarter_token(exp[0])
        path = os.path.join(a.src_dir, a.src_pattern.format(q=q))
        df = pd.read_csv(path)
        if a.fmt == "wide":
            df = df.rename(columns={"unique_id": "id"}).set_index("id")
            cols = [str(c) for c in df.columns]
            got_dates = cols
            mat = df.to_numpy(dtype=float)
            got_ids = [str(i) for i in df.index]
            origin_label = got_dates[0]
        else:
            if df["id"].nunique() * H != len(df):
                raise SystemExit(f"{path}: rows are not 13 per series")
            origin_label = str(df["origin"].iloc[0])
            piv = df.pivot(index="id", columns="week", values="yhat")
            got_dates = [str(c) for c in piv.columns]
            mat = piv.to_numpy(dtype=float)
            got_ids = [str(i) for i in piv.index]
        info = {"file": os.path.basename(path), "n_series": len(got_ids), "dates_ok": got_dates == exp,
                "origin_label": origin_label, "ids_equal_meta": set(got_ids) == idset and len(got_ids) == len(idset),
                "finite": bool(np.isfinite(mat).all()), "min": float(np.nanmin(mat)), "n_negative": int((mat < 0).sum()),
                "n_missing_vs_meta": len(idset - set(got_ids)), "n_extra_vs_meta": len(set(got_ids) - idset)}
        report[str(o)] = info
        if not (info["dates_ok"] and info["ids_equal_meta"] and info["finite"] and info["n_negative"] == 0):
            print(f"origin {o}: VALIDATION FAILED {info}", flush=True)
            continue
        order = {u: i for i, u in enumerate(got_ids)}
        mat = mat[[order[u] for u in ids]]
        with open(os.path.join(a.out_dir, f"V2_{a.model}_{q}_0.csv"), "w", newline="") as f:
            f.write("id,origin,week,yhat\n")
            for u, row in zip(ids, mat):
                for d, y in zip(exp, row):
                    f.write(f"{u},{o},{d},{float(y):.6f}\n")
        print(f"origin {o} ({q}): OK {info['n_series']} series", flush=True)
    with open(os.path.join(a.out_dir, f"coverage_{a.model}.json"), "w") as f:
        json.dump(report, f, indent=1)
    if any(not (r["dates_ok"] and r["ids_equal_meta"] and r["finite"] and r["n_negative"] == 0) for r in report.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
