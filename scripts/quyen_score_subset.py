"""Score TweedieGP team-format forecast CSVs on the origin-specific ADI subset (old split only).

Forecast files: <dir>/<ROW>_TweedieGP_<YYYYQn>_<seed>.csv with columns id, origin, week, yhat (revenue).
VN1 per origin = MAE% + |Bias%| on revenue (MAE% = sum|f-a| / sum a, Bias% = sum(f-a) / sum a, same cells), averaged over origins
(an origin without revenue in the scored cells is skipped), then averaged over seeds. This is the same semantics as
base.score in scripts/06_forecast.py and vn1() in scripts/07_forecast_v2.py applied per origin.
Scored cells = subset-manifest series of that origin x target weeks with valid = ~is_flat_period.
Reports: full subset, Client 0, other clients, and target-calendar-quarter MAE / VN1 with origin counts and partial-horizon flags.

Holdout guard: the default split is val (origins 79, 92, 105, 118). Test (131, 144, 157, 170) needs `--split test --i-understand-holdout`.
In val mode the labels of weeks beyond the last validation horizon are never loaded.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = 13
SPLITS = {"val": (79, 92, 105, 118), "test": (131, 144, 157, 170)}
PROTOCOL = {"val": "old_validation", "test": "old_test"}


def name_pattern(model):
    return re.compile(r"^(?P<row>[A-Za-z0-9]+)_" + re.escape(model) + r"_(?P<q>\d{4}Q[1-4])_(?P<seed>\d+)\.csv$")


NAME = name_pattern("TweedieGP")
GROUPS = ("full", "client0", "other")


def metrics(err_abs, err_sum, actual):
    """(MAE%, Bias%, VN1) in percent, or None when the cells carry no revenue."""
    if actual <= 0:
        return None
    mae, bias = 100 * err_abs / actual, 100 * err_sum / actual
    return mae, bias, mae + abs(bias)


def load_actuals(long_path, max_week_index):
    cols = ["unique_id", "week", "revenue", "is_flat_period"]
    df = pd.read_parquet(long_path, columns=cols)
    weeks = pd.DatetimeIndex(sorted(df["week"].unique()))
    keep = weeks[:max_week_index + 1]
    df = df[df["week"].isin(keep)]
    ids = np.sort(df["unique_id"].unique())
    rev = df.pivot(index="unique_id", columns="week", values="revenue").reindex(index=ids, columns=keep).fillna(0.0)
    flat = df.pivot(index="unique_id", columns="week", values="is_flat_period").reindex(index=ids, columns=keep).fillna(False).astype(bool)
    return keep, {u: i for i, u in enumerate(ids)}, rev.to_numpy(), flat.to_numpy()


def load_manifest(path, protocol):
    out = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["protocol"] == protocol:
                out[int(r["origin_index"])].append(r["unique_id"])
    return out


def score_origin(fc, ids, origin, weeks, index, rev, flat):
    """fc: dict unique_id -> 13 forecasts. Returns {group: (abs_err, err, actual)} and per-quarter sums {(quarter, group): (...)}."""
    tgt = weeks[origin:origin + H]
    if len(tgt) != H:
        raise ValueError(f"labels for origin {origin} are not fully available")
    quarters = [f"{d.year}Q{(d.month - 1) // 3 + 1}" for d in tgt]
    tot = {g: np.zeros(3) for g in GROUPS}
    qtot = defaultdict(lambda: np.zeros(3))
    for uid in ids:
        f = np.asarray(fc[uid], dtype=float)
        rows = index[uid]
        a = rev[rows, origin:origin + H]
        valid = ~flat[rows, origin:origin + H]
        e = np.where(valid, f - a, 0.0)
        a = np.where(valid, a, 0.0)
        grp = ("full", "client0" if uid.split("_")[0] == "0" else "other")
        for g in grp:
            tot[g] += (np.abs(e).sum(), e.sum(), a.sum())
        for q in set(quarters):
            m = np.array([x == q for x in quarters])
            for g in grp:
                qtot[(q, g)] += (np.abs(e[m]).sum(), e[m].sum(), a[m].sum())
    return tot, dict(qtot), {q: quarters.count(q) for q in set(quarters)}


def read_forecast(path):
    out, origin, dates = {}, None, {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            origin = int(r["origin"])
            out.setdefault(r["id"], []).append(float(r["yhat"]))
            dates.setdefault(r["id"], []).append(r["week"])
    for uid, v in out.items():
        if len(v) != H:
            raise ValueError(f"{path}: {uid} has {len(v)} rows, expected {H}")
    return origin, out, dates


def run(forecast_dir, split, manifest_path, long_path, model="TweedieGP", no_subset=False):
    """no_subset=True scores every series of the long table at every origin (full-set reproduction check) instead of the manifest subset."""
    origins = SPLITS[split]
    weeks, index, rev, flat = load_actuals(long_path, max(origins) + H - 1)
    manifest = {o: sorted(index) for o in origins} if no_subset else load_manifest(manifest_path, PROTOCOL[split])
    name_re = name_pattern(model)
    files = defaultdict(dict)  # (row, seed) -> {origin: path}
    for p in sorted(glob.glob(os.path.join(forecast_dir, "*.csv"))):
        m = name_re.match(os.path.basename(p))
        if not m:
            continue
        with open(p, newline="") as f:
            o = int(next(csv.DictReader(f))["origin"])
        if o in origins:
            files[(m["row"], int(m["seed"]))][o] = p
    per = {}  # (row, seed) -> {"origin": {o: {group: metrics}}, "quarter": {(q, group): list of metrics + partial info}}
    for (row, seed), by_origin in files.items():
        res = {"origin": {}, "quarter": defaultdict(list)}
        for o, p in by_origin.items():
            origin, fc, dates = read_forecast(p)
            assert origin == o
            ids = manifest[o]
            missing = [u for u in ids if u not in fc]
            if missing:
                raise ValueError(f"{p}: {len(missing)} manifest series missing, e.g. {missing[0]}")
            exp = [str(d.date()) for d in weeks[o:o + H]]
            if dates[ids[0]] != exp:
                raise ValueError(f"{p}: week column {dates[ids[0]]} does not match the origin weeks {exp}")
            tot, qtot, qcount = score_origin(fc, ids, o, weeks, index, rev, flat)
            res["origin"][o] = {g: metrics(*tot[g]) for g in GROUPS}
            for (q, g), v in qtot.items():
                res["quarter"][(q, g)].append((o, metrics(*v), qcount[q] < H))
        per[(row, seed)] = res
    return origins, per


def per_origin_table(per):
    """{"<ROW>_<seed>": {origin: {group: [mae, bias, vn1] or None}}} for the per-origin json."""
    return {f"{row}_{seed}": {str(o): {g: (None if m is None else list(m)) for g, m in groups.items()} for o, groups in res["origin"].items()}
            for (row, seed), res in per.items()}


def mean_valid(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def summarize(origins, per):
    """Average over origins within seed, then over seeds. Quarter table averages origins per quarter within seed, then seeds."""
    out = {}
    for row in sorted({r for r, _ in per}):
        seeds = sorted(s for r, s in per if r == row)
        entry = {"seeds": seeds, "origins_present": {s: sorted(per[(row, s)]["origin"]) for s in seeds}, "groups": {}, "quarters": {}}
        for g in GROUPS:
            seed_vals = []
            for s in seeds:
                mm = [per[(row, s)]["origin"][o][g] for o in per[(row, s)]["origin"]]
                mm = [m for m in mm if m is not None]
                seed_vals.append(tuple(float(np.mean([m[k] for m in mm])) for k in range(3)) if mm else None)
            ok = [v for v in seed_vals if v is not None]
            entry["groups"][g] = {"per_seed_vn1": [None if v is None else v[2] for v in seed_vals],
                                  "mae": mean_valid([v[0] for v in ok]), "bias": mean_valid([v[1] for v in ok]),
                                  "vn1": mean_valid([v[2] for v in ok])}
        quarters = sorted({q for s in seeds for (q, g) in per[(row, s)]["quarter"] if g == "full"})
        for q in quarters:
            for g in GROUPS:
                seed_vals, n_orig, partial = [], 0, 0
                for s in seeds:
                    items = [i for i in per[(row, s)]["quarter"].get((q, g), []) if i[1] is not None]
                    if items:
                        seed_vals.append(tuple(float(np.mean([i[1][k] for i in items])) for k in range(3)))
                        n_orig, partial = len(items), sum(1 for i in items if i[2])
                entry["quarters"][f"{q}/{g}"] = {"n_origins": n_orig, "n_partial": partial, "low_n_flag": n_orig < 3,
                                                 "mae": mean_valid([v[0] for v in seed_vals]), "vn1": mean_valid([v[2] for v in seed_vals])}
        out[row] = entry
    return out


def fmt(x):
    return "  n/a " if x is None else f"{x:6.2f}"


def print_vi(split, summary):
    print(f"Chấm điểm tập con ADI (chia cũ, tách {split})")
    for row, e in summary.items():
        print(f"\nHàng {row}: seeds {e['seeds']}, số mốc theo seed {({s: len(o) for s, o in e['origins_present'].items()})}")
        print("| Nhóm | MAE% | Bias% | VN1 | VN1 theo seed |")
        print("| --- | ---: | ---: | ---: | --- |")
        names = {"full": "Toàn bộ tập con", "client0": "Client 0", "other": "Các client còn lại"}
        for g in GROUPS:
            d = e["groups"][g]
            print(f"| {names[g]} | {fmt(d['mae'])} | {fmt(d['bias'])} | {fmt(d['vn1'])} | {[None if v is None else round(v, 2) for v in d['per_seed_vn1']]} |")
        print("| Quý mục tiêu | Nhóm | Số mốc | Mốc cắt ngang quý | MAE% | VN1 | Cảnh báo |")
        print("| --- | --- | ---: | ---: | ---: | ---: | --- |")
        for key, d in e["quarters"].items():
            q, g = key.split("/")
            flag = "ít hơn 3 mốc" if d["low_n_flag"] else ""
            print(f"| {q} | {g} | {d['n_origins']} | {d['n_partial']} | {fmt(d['mae'])} | {fmt(d['vn1'])} | {flag} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("forecast_dir")
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--i-understand-holdout", action="store_true", help="required for --split test")
    ap.add_argument("--manifest", default=os.path.join(ROOT, "results", "quyen_tweediegp_subset", "t2_eligible_by_origin.csv"))
    ap.add_argument("--long", default=os.path.join(ROOT, "clean", "vn1_long.parquet"))
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--per-origin-out", default=None, help="optional json with MAE%%, Bias%%, VN1 per row/seed/origin/group")
    ap.add_argument("--model", default="TweedieGP", help="model token in <ROW>_<MODEL>_<YYYYQn>_<seed>.csv")
    ap.add_argument("--no-subset", action="store_true", help="score all series instead of the ADI subset manifest (reproduction check)")
    a = ap.parse_args()
    if a.split == "test" and not a.i_understand_holdout:
        sys.exit("Refusing to score the 2023 test origins without --i-understand-holdout.")
    origins, per = run(a.forecast_dir, a.split, a.manifest, a.long, a.model, a.no_subset)
    if not per:
        sys.exit("No forecast files matched <ROW>_<MODEL>_<YYYYQn>_<seed>.csv for this split.")
    summary = summarize(origins, per)
    print_vi(a.split, summary)
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(summary, f, indent=1)
    if a.per_origin_out:
        with open(a.per_origin_out, "w") as f:
            json.dump(per_origin_table(per), f, indent=1)


if __name__ == "__main__":
    main()
