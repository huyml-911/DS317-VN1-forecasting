"""Merge per-chunk checkpoints of the TweedieGP VN1 run into team-format forecast CSVs. No scoring.

Usage (after pulling kernel outputs into one folder that contains ckpt/*.npz):
  python kaggle_tweediegp/runner/assemble.py --root <extracted bundle or repo with data/> --ckpt <dir>/ckpt --out <dir>
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta

import numpy as np

CHUNK = 250
H = 13


def load_context(root):
    """Return weeks, ids, and {origin: sorted unique_ids} of the old-protocol subset."""
    with np.load(os.path.join(root, "data", "vn1_arrays.npz"), allow_pickle=False) as z:
        weeks, ids = [str(w) for w in z["weeks"]], [str(i) for i in z["ids"]]
    per_origin = defaultdict(set)
    with open(os.path.join(root, "data", "subset_old.csv"), newline="") as f:
        for r in csv.DictReader(f):
            per_origin[int(r["origin_index"])].add(r["unique_id"])
    return weeks, ids, {o: sorted(v) for o, v in per_origin.items()}


def quarter_label(weeks, origin):
    d = date.fromisoformat(weeks[origin]) if origin < len(weeks) else date.fromisoformat(weeks[-1]) + timedelta(days=7 * (origin - len(weeks) + 1))
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def target_dates(weeks, origin):
    last = date.fromisoformat(weeks[-1])
    out = []
    for h in range(H):
        k = origin + h
        out.append(weeks[k] if k < len(weeks) else (last + timedelta(days=7 * (k - len(weeks) + 1))).isoformat())
    return out


def ckpt_name(row, origin, seed, chunk):
    return f"{row}_o{origin}_s{seed}_c{chunk:03d}.npz"


def n_chunks(n):
    return -(-n // CHUNK)


def assemble(root, ckpt_dir, out_dir, rows, seeds, origins):
    weeks, _ids, per_origin = load_context(root)
    du_bao = os.path.join(out_dir, "du_bao")
    os.makedirs(du_bao, exist_ok=True)
    status_rows, timing, written, incomplete = [], {}, [], []
    for row in rows:
        for seed in seeds:
            for o in origins:
                uids = per_origin[o]
                paths = [os.path.join(ckpt_dir, ckpt_name(row, o, seed, c)) for c in range(n_chunks(len(uids)))]
                if not all(os.path.exists(p) for p in paths):
                    incomplete.append(f"{row}/o{o}/s{seed}: {sum(os.path.exists(p) for p in paths)}/{len(paths)} chunks")
                    continue
                rev, status, secs = [], [], []
                for p in paths:
                    with np.load(p, allow_pickle=False) as z:
                        rev.append(z["rev"]); status += [str(s) for s in z["status"]]; secs.append(z["secs"])
                rev, secs = np.concatenate(rev), np.concatenate(secs)
                assert len(rev) == len(uids) == len(status)
                dates = target_dates(weeks, o)
                path = os.path.join(du_bao, f"{row}_TweedieGP_{quarter_label(weeks, o)}_{seed}.csv")
                with open(path, "w", newline="") as f:
                    f.write("id,origin,week,yhat\n")
                    for uid, series in zip(uids, rev):
                        for d, v in zip(dates, series):
                            f.write(f"{uid},{o},{d},{v:.4f}\n")
                written.append(path)
                for s, n in sorted(Counter(status).items()):
                    status_rows.append((row, o, seed, s, n))
                timing[f"{row}/o{o}/s{seed}"] = {"fits": int(len(secs)), "fit_seconds_sum": float(secs.sum()),
                                                 "fit_seconds_mean": float(secs.mean())}
    with open(os.path.join(out_dir, "status_counts.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["row", "origin", "seed", "status", "count"]); w.writerows(status_rows)
    with open(os.path.join(out_dir, "timing.json"), "w") as f:
        json.dump(timing, f, indent=1)
    return written, incomplete


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="S3,V2,S2,S1")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--origins", default="79,92,105,118,131,144,157,170")
    a = ap.parse_args()
    ints = lambda s: [int(x) for x in s.split(",")]
    wr, inc = assemble(a.root, a.ckpt, a.out, a.rows.split(","), ints(a.seeds), ints(a.origins))
    print(f"wrote {len(wr)} csv files; incomplete groups: {len(inc)}")
    for line in inc:
        print("  incomplete", line)
