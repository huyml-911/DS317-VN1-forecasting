"""E9.11 dense recent training origins for the global GBM (train-side only: selection and old validation origins).

Extends E9.1 (fresh partial-horizon rows). Modes:
  selftest (local, light): synthetic checks of the row rule.
         .venv/Scripts/python.exe -I scripts/e9_11_fresh_rows_extension.py selftest
  train  (Kaggle CPU): per-origin GBM with the published rule, the E9.1 rule (Before) and the E9.11 rule (After); saves forecasts.
         python e9_11_fresh_rows_extension.py train --root <bundle dir> --out <output dir>
  report (local, light): scores the saved forecasts and writes English markdown tables and a JSON file.
         .venv/Scripts/python.exe -I scripts/e9_11_fresh_rows_extension.py report --pulled <dir> --tables-out <md> --json-out <json>

Single changed factor (relative to the E9.1-on pipeline): the grid of training origins inside the partial window.
E9.1 rows: grid origins t (30, 33, ...) with t <= o - 1, rows with h <= o - t.
E9.11 rows: the E9.1 rows plus every off-grid integer t with o - 13 <= t <= o - 1, rows with h <= o - t.
Then for every h the newest training example has feature age exactly h and target age exactly 1 (E9.1: age h to h + 2, target age 1 to 3).
Leakage guard: the bundle holds the long table bounded to week index 130 (2023-01-02); only the 29 selection origins are processed.
Pre-registration: reports/2026-11-30_e9_11_fresh_rows_extension.md.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e9_1_fresh_rows import (BUCKETS, CONTROL_TARGET, H, OLD_VAL, SELECT, Pulled, blend, d2, f2, load_module,  # noqa: E402
                             make_training_set_fresh, md_table)

E91_TARGET = {"old_val": 57.23, "selection": 62.91}   # E9.1 After (full VN1), the Before of this pair
EXTRA_STREAM = 911                                      # separate random stream id for the added off-grid origins


# ------------------------------------------------------------------ row rule
def off_grid_origins(v2, o):
    """Integer origins t in [o - 13, o - 1] that are not on the 3-week grid (the rows added by E9.11)."""
    return [t for t in range(max(v2.TRAIN_MIN, o - H), o) if (t - v2.TRAIN_MIN) % v2.TRAIN_STEP != 0]


def select_rows(v2, o, seed, dense):
    """Return ([(t, kept row positions)], cap fraction) for forecast origin o. dense=False is exactly the E9.1 rule."""
    grid = list(range(v2.TRAIN_MIN, o, v2.TRAIN_STEP))                  # grid origins t <= o - 1
    extra = off_grid_origins(v2, o) if dense else []
    extra_set = set(extra)
    ts = sorted(grid + extra)
    hidx = v2.ALL.index("h")
    masks = {}
    for t in ts:
        hcol = np.load(os.path.join(v2.CACHE, f"X_{t}.npy"), mmap_mode="r")[:, hidx]
        m = np.asarray(hcol) <= (o - t)                                  # target week t + h - 1 <= o - 1
        if t <= o - H:
            assert m.all()
        masks[t] = m
    frac = min(1.0, v2.MAX_ROWS / sum(int(m.sum()) for m in masks.values()))
    rng = np.random.default_rng(seed + o)                                # grid rows: same stream as E9.1, so kept grid rows nest
    rng_x = np.random.default_rng([seed + o, EXTRA_STREAM])              # added rows: their own stream
    keeps = []
    for t in ts:
        m = masks[t]
        r = rng_x if t in extra_set else rng
        keeps.append((t, np.flatnonzero((r.random(m.size) < frac) & m) if frac < 1 else np.flatnonzero(m)))
    return keeps, frac


def eligible_rows(v2, o, dense):
    """Number of eligible rows (h <= o - t) before the cap, for the E9.1 set (dense=False) or the E9.11 set (dense=True)."""
    ts = sorted(set(range(v2.TRAIN_MIN, o, v2.TRAIN_STEP)) | (set(off_grid_origins(v2, o)) if dense else set()))
    hidx = v2.ALL.index("h")
    return sum(int((np.load(os.path.join(v2.CACHE, f"X_{t}.npy"), mmap_mode="r")[:, hidx] <= (o - t)).sum()) for t in ts)


def row_rule_check(v2, e91_ts, dense_ts, o, seed):
    """The E9.1 selector equals the E9.1 function row for row; the E9.11 eligible set is strictly larger (before the cap).
    Under a binding cap both kept sets hold about MAX_ROWS rows by design, so kept counts are not compared."""
    keeps, _ = select_rows(v2, o, seed, False)
    X1, y1, _ = e91_ts(o, seed)
    Xs = np.concatenate([np.load(os.path.join(v2.CACHE, f"X_{t}.npy"), mmap_mode="r")[k] for t, k in keeps])
    assert np.array_equal(X1, Xs, equal_nan=True), o   # features hold NaN (lags), so NaN must compare equal
    _, yd, _ = dense_ts(o, seed)
    n1, nd = eligible_rows(v2, o, False), eligible_rows(v2, o, True)
    print(f"row rule check origin {o}: eligible rows E9.1 {n1}, E9.11 {nd}; kept rows E9.1 {len(y1)}, E9.11 {len(yd)}", flush=True)
    assert nd > n1, o
    return n1, nd, len(y1), len(yd)


def make_training_set_dense(v2):
    def training_set_dense(o, seed):
        keeps, _ = select_rows(v2, o, seed, True)
        Xs, ys, ws = [], [], []
        for t, keep in keeps:
            Xs.append(np.load(os.path.join(v2.CACHE, f"X_{t}.npy"), mmap_mode="r")[keep])
            ys.append(np.load(os.path.join(v2.CACHE, f"y_{t}.npy"), mmap_mode="r")[keep])
            ws.append(np.repeat(np.load(os.path.join(v2.CACHE, f"s_{t}.npy")), H)[keep])
        return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws)
    return training_set_dense


# ------------------------------------------------------------------ tests
def selftest():
    """Synthetic cache: row identity is encoded in y = series * 1e5 + t * 100 + h, so ages can be read back from the labels."""
    n_series = 4
    with tempfile.TemporaryDirectory() as tmp:
        for max_rows in (10 ** 9, 600):                                   # no cap, then a binding cap
            v2 = SimpleNamespace(TRAIN_MIN=30, TRAIN_STEP=3, MAX_ROWS=max_rows, CACHE=tmp, ALL=["a", "h"])
            for t in range(30, 118):
                hh = np.tile(np.arange(1, H + 1), n_series).astype(np.float32)
                X = np.stack([np.full_like(hh, np.nan), hh], axis=1)   # NaN feature column, as in the real cache
                y = (np.repeat(np.arange(n_series), H) * 1e5 + t * 100 + hh).astype(np.float32)
                np.save(os.path.join(tmp, f"X_{t}.npy"), X)
                np.save(os.path.join(tmp, f"y_{t}.npy"), y)
                np.save(os.path.join(tmp, f"s_{t}.npy"), np.ones(n_series))
            fresh_ts, dense_ts = make_training_set_fresh(v2), make_training_set_dense(v2)
            for o in (66, 67, 68, 100, 118):
                kd, frac_d = select_rows(v2, o, 0, True)
                ke, frac_e = select_rows(v2, o, 0, False)
                # (1) the E9.1 selector reproduces the E9.1 training set exactly
                X1, y1, w1 = fresh_ts(o, 0)
                Xe = np.concatenate([np.load(os.path.join(tmp, f"X_{t}.npy"))[k] for t, k in ke])
                ye = np.concatenate([np.load(os.path.join(tmp, f"y_{t}.npy"))[k] for t, k in ke])
                assert np.array_equal(X1, Xe, equal_nan=True) and np.array_equal(y1, ye), (o, max_rows)
                # (1b) the in-kernel row-rule check itself (NaN features, with and without a binding cap)
                n1, nd, k1, kd_rows = row_rule_check(v2, fresh_ts, dense_ts, o, 0)
                assert n1 == len(y1) or max_rows < 10 ** 9
                # (2) every row of the dense set has its label observed before o
                Xd, yd, _ = dense_ts(o, 0)
                t_of = ((yd % 1e5) // 100).astype(int)
                h_of = (yd % 100).astype(int)
                assert (t_of + h_of - 1 <= o - 1).all() and (h_of >= 1).all()
                # (3) added origins are exactly the off-grid integers in [o - 13, o - 1]
                added = sorted(set(t for t, k in kd if len(k)) - set(t for t, k in ke))
                assert added == sorted(off_grid_origins(v2, o)) or max_rows < 10 ** 9, (o, added)
                # (4) grid rows of the dense set are a subset of the E9.1 grid rows (nested draws, frac_d <= frac_e)
                assert frac_d <= frac_e + 1e-15
                e91 = {t: set(k.tolist()) for t, k in ke}
                for t, k in kd:
                    if (t - 30) % 3 == 0:
                        assert set(k.tolist()) <= e91[t], (o, t)
                if max_rows == 10 ** 9:
                    assert frac_d == 1.0
                    # (5) newest training example per horizon: E9.11 feature age exactly h, target age exactly 1
                    for h in range(1, H + 1):
                        newest = max(t for t, k in kd if ((h_of[(t_of == t)] == h).any()))
                        assert o - newest == h, (o, h, newest)
                    newest_e91 = {h: max(t for t, k in ke if len(k) and h in ((np.load(os.path.join(tmp, f'y_{t}.npy'))[k] % 100).astype(int))) for h in range(1, H + 1)}
                    assert all(h <= o - newest_e91[h] <= h + 2 for h in range(1, H + 1))   # E9.1: age h to h + 2
                    # (6) dense rows = E9.1 rows plus the added rows only
                    assert len(yd) == len(y1) + sum(int(((np.load(os.path.join(tmp, f'X_{t}.npy'))[:, 1]) <= o - t).sum()) for t in off_grid_origins(v2, o))
            print(f"selftest ok (MAX_ROWS={max_rows})", flush=True)
    print("selftest passed")


def leakage_test(v2, D, origins=(66, 100, 118)):
    """Eligible training rows (grid and off-grid origins) at origin o must not change when every value at weeks >= o is replaced."""
    report = {}
    for o in origins:
        rng = np.random.default_rng(12345 + o)
        Dm = dict(D)
        for k in ("Rh", "Qh", "R", "P", "Praw"):
            a = np.array(D[k], dtype=np.float64, copy=True)
            a[:, o:] = rng.uniform(0.0, 500.0, size=a[:, o:].shape)
            Dm[k] = a
        n_rows, n_added, n_excluded_changed = 0, 0, 0
        extra = set(off_grid_origins(v2, o))
        for t in sorted(set(range(v2.TRAIN_MIN, o, v2.TRAIN_STEP)) | extra):
            c0, X0, y0, i0, s0 = v2.features(t, D, True)
            c1, X1, y1, i1, s1 = v2.features(t, Dm, True)
            elig = X0[:, c0.index("h")] <= (o - t)
            assert np.array_equal(i0, i1) and np.array_equal(s0, s1), f"index or scale changed at origin {o}, t {t}"
            assert np.array_equal(X0, X1, equal_nan=True), f"features changed at origin {o}, t {t}"
            assert np.array_equal(y0[elig], y1[elig]), f"eligible labels changed at origin {o}, t {t}"
            n_rows += int(elig.sum())
            n_added += int(elig.sum()) if t in extra else 0
            n_excluded_changed += int((y0[~elig] != y1[~elig]).sum())
        assert n_added > 0 and n_excluded_changed > 0, "the test is insensitive"
        report[o] = {"eligible_rows_checked": n_rows, "added_rows_checked": n_added, "excluded_labels_changed": n_excluded_changed}
        print(f"leakage test origin {o}: {n_rows} eligible rows ({n_added} added) unchanged; {n_excluded_changed} excluded labels changed (sensitivity)", flush=True)
    return report


# ------------------------------------------------------------------ train mode (Kaggle)
def train(root: Path, out: Path):
    import sklearn
    assert sklearn.__version__ == "1.8.0", sklearn.__version__
    sys.path.insert(0, str(root / "scripts"))
    b1 = load_module("b1_thanh_phan", root / "thu_nghiem_toi_uu" / "b1_thanh_phan.py")
    v2 = b1.v2
    base = v2.base
    cfg = dict(b1.GBM["gbm"])
    assert cfg == {"loss": "poisson", "iters": 250, "lr": 0.07, "leaves": 63, "min_leaf": 100, "p": 0.5}, cfg
    weights = json.loads((root / "mo_hinh" / "trong_so_tron.json").read_text(encoding="utf-8"))
    info = json.loads((root / "mo_hinh" / "thong_tin_mo_hinh.json").read_text(encoding="utf-8"))
    (out / "du_bao").mkdir(parents=True, exist_ok=True)
    v2.SEED = 0
    v2.CACHE = str(out / "cache")
    Path(v2.CACHE).mkdir(exist_ok=True)

    D_cut, ids, weeks, _ = base.load_data()
    D = b1.lich_su_tu_tuan_ban_dau(D_cut, ids, weeks)
    keep = np.load(root / "meta" / "keep_idx.npy")
    N = len(ids)
    assert N == len(keep) and len(weeks) == 131 and weeks[-1] == pd.Timestamp("2023-01-02"), (N, len(weeks))
    assert tuple(base.VAL_ORIGINS) == OLD_VAL
    parts = [str(x).split("_") for x in ids]
    client = np.array([int(p[0]) for p in parts])
    wh_id = np.array([int(p[1]) for p in parts])
    print(f"E9.11: {N} series, {len(weeks)} weeks, seed 0, sklearn {sklearn.__version__}", flush=True)
    np.savez_compressed(out / "meta.npz", ids=ids, client=client, wh_id=wh_id, revenue_le130=D["R"].sum(axis=1), keep=keep,
                        dates=np.array([str(d.date()) for d in pd.date_range(weeks[0], periods=len(weeks) + H, freq="7D")]))
    (out / "trong_so_tron.json").write_text(json.dumps(weights), encoding="utf-8")

    leak = leakage_test(v2, D)
    (out / "leakage_test.json").write_text(json.dumps(leak, indent=1), encoding="utf-8")

    t0 = time.time()
    needed = set(range(v2.TRAIN_MIN, max(SELECT), v2.TRAIN_STEP)) | set(SELECT)
    for o in SELECT:
        needed |= set(off_grid_origins(v2, o))
    needed = sorted(needed)
    for i, t in enumerate(needed, 1):
        v2.cache_origin(t, D, t + H <= len(weeks))
        if i % 20 == 0 or i == len(needed):
            print(f"features {i}/{len(needed)} origins, {time.time() - t0:.0f}s", flush=True)
    assert v2.ALL == info["dac_trung"], "feature list differs from the published model"

    original_ts = v2.training_set
    e91_ts = make_training_set_fresh(v2)
    dense_ts = make_training_set_dense(v2)
    # In-kernel check on real cached rows: the E9.1 selector equals the E9.1 function, the dense set only adds rows.
    for o in (66, 118):
        row_rule_check(v2, e91_ts, dense_ts, o, v2.SEED)

    def make_row(o):
        store = v2.init_store(o, D)
        group = base.series_state(o, D_cut)["group"]
        c2 = np.load(root / "c2" / f"o{o}.npy").astype(np.float64)
        return store, group, c2

    def vn1_of(store, group, c2, gbm):
        pred = blend(group, gbm, c2, store["fc"]["naive"], store["fc"]["tsb_a0.2"], weights)
        sc = base.score({0: store}, [0], lambda _: pred)
        return float(100 * (sc["wmape"] + abs(sc["bias"])))

    def stage(name, ts_fn, targets):
        v2.training_set = ts_fn
        fc, vn1 = {}, {}
        for i, o in enumerate(SELECT, 1):
            s0 = time.time()
            store, group, c2 = make_row(o)
            fc[o] = v2.fit_predict(o, v2.ALL, cfg, N).astype(np.float32)
            vn1[o] = vn1_of(store, group, c2, fc[o].astype(np.float64))
            print(f"{name} {i:02d}/29 origin {o}: full VN1 {vn1[o]:.2f}, {time.time() - s0:.0f}s", flush=True)
            del store
            gc.collect()
        if targets:
            repro = {"old_val": float(np.mean([vn1[o] for o in OLD_VAL])), "selection": float(np.mean([vn1[o] for o in SELECT]))}
            (out / f"repro_{name}.json").write_text(json.dumps({"measured": repro, "target": targets, "per_origin": vn1}, indent=1), encoding="utf-8")
            print(f"{name} reproduction: old validation {repro['old_val']:.4f} (target {targets['old_val']}), selection {repro['selection']:.4f} (target {targets['selection']})", flush=True)
            assert all(abs(repro[k] - targets[k]) < 0.006 for k in repro), f"{name} does not reproduce its target"
        return fc, vn1

    # Stage 1: published baseline (reference only). Stage 2: E9.1-on control (Before). Stage 3: E9.11 (After).
    base_fc, _ = stage("baseline", original_ts, CONTROL_TARGET)
    e91_fc, e91_vn1 = stage("e91", e91_ts, E91_TARGET)
    dense_fc, dense_vn1 = stage("dense", dense_ts, None)
    for o in SELECT:
        store, group, c2 = make_row(o)
        np.savez_compressed(out / "du_bao" / f"o{o}.npz", gbm_base=base_fc[o], gbm_e91=e91_fc[o], gbm_dense=dense_fc[o], c2=c2.astype(np.float32),
                            naive=store["fc"]["naive"].astype(np.float32), tsb=store["fc"]["tsb_a0.2"].astype(np.float32),
                            group=group.astype(np.uint8), actual=store["actual"].astype(np.float32), valid=store["valid"])
        print(f"origin {o}: E9.1-on {e91_vn1[o]:.2f} -> E9.11 {dense_vn1[o]:.2f}", flush=True)
        del store
        gc.collect()
    print("DONE", flush=True)


# ------------------------------------------------------------------ report mode (local, light)
class Pulled3(Pulled):
    """Before = E9.1-on control (key 'control'), After = E9.11 (key 'after'), reference = published baseline (key 'base')."""
    def __init__(self, folder: Path):
        self.meta = np.load(folder / "meta.npz", allow_pickle=True)
        self.weights = json.loads((folder / "trong_so_tron.json").read_text(encoding="utf-8"))
        self.dates = pd.DatetimeIndex(self.meta["dates"])
        self.client, self.wh_id = self.meta["client"], self.meta["wh_id"]
        self.rev = self.meta["revenue_le130"]
        self.data, self.pred = {}, {}
        for o in SELECT:
            with np.load(folder / "du_bao" / f"o{o}.npz") as z:
                d = {k: z[k] for k in z.files}
            self.data[o] = d
            for var, key in (("base", "gbm_base"), ("control", "gbm_e91"), ("after", "gbm_dense")):
                self.pred[(var, o)] = blend(d["group"], d[key].astype(np.float64), d["c2"].astype(np.float64),
                                            d["naive"].astype(np.float64), d["tsb"].astype(np.float64), self.weights)


def report(folder: Path, tables_out: Path, json_out: Path):
    P = Pulled3(folder)
    client, wh = P.client, P.wh_id
    rev = np.bincount(client, weights=P.rev, minlength=client.max() + 1)
    top = [int(c) for c in np.argsort(-rev)[:10]]
    scopes = {"Full": np.ones(len(client), bool), "Client 0 (labels not trusted)": client == 0, "Other 45 clients": client != 0,
              "Top 10 pooled": np.isin(client, top), "Client 14": client == 14, "Client 18": client == 18, "Client 22": client == 22,
              "Client 30": client == 30, "WH177": (client == 18) & (wh == 177)}
    splits = {"old validation (4 origins)": OLD_VAL, "selection (29 origins)": SELECT}
    res, md = {}, []
    rep = {var: {k: P.agg(var, origins, scopes["Full"])["vn1"] for k, origins in (("old_val", OLD_VAL), ("selection", SELECT))} for var in ("base", "control", "after")}
    res["reproduction"] = rep
    md.append("### Control reproduction\n\n" + md_table(["Split", "Published baseline", "Baseline recomputed", "E9.1 After (published)", "E9.1-on control recomputed (Before)", "E9.11 (After)"],
              [["Full VN1, old validation", "58.12", f"{rep['base']['old_val']:.4f}", "57.23", f"{rep['control']['old_val']:.4f}", f"{rep['after']['old_val']:.4f}"],
               ["Full VN1, selection", "64.05", f"{rep['base']['selection']:.4f}", "62.91", f"{rep['control']['selection']:.4f}", f"{rep['after']['selection']:.4f}"]]))
    for sname, origins in splits.items():
        rows = []
        for scope, mask in scopes.items():
            r, b, a = P.agg("base", origins, mask), P.agg("control", origins, mask), P.agg("after", origins, mask)
            res[f"{sname}|{scope}"] = {"baseline": r, "before": b, "after": a}
            for metric, key in (("VN1", "vn1"), ("MAE", "mae"), ("Bias", "bias")):
                rows.append([f"{scope} {metric}", f2(b[key]), f2(a[key]), d2(b[key], a[key]), f2(r[key])])
        md.append(f"\n### Before and After, {sname}\n\nBefore is the E9.1-on pipeline (fresh partial-horizon rows on the 3-week grid) inside the final group blend, After adds the off-grid recent origins (percent).\nThe last column is the published baseline without fresh rows, for reference only.\n\n" +
                  md_table(["Metric", "Before", "After", "After minus Before", "Published baseline (reference)"], rows))
    rows = []
    for c in top:
        m = client == c
        row = [f"Client {c}", f"{100 * rev[c] / rev.sum():.1f}%"]
        for origins in (OLD_VAL, SELECT):
            b, a = P.agg("control", origins, m), P.agg("after", origins, m)
            row += [f2(b["vn1"]), f2(a["vn1"]), d2(b["vn1"], a["vn1"]), f2(b["bias"]), f2(a["bias"])]
        rows.append(row)
    md.append("\n### Top 10 contributors by revenue share (weeks up to 130)\n\n" +
              md_table(["Client", "Share", "Old val VN1 B", "A", "delta", "bias B", "bias A", "Sel VN1 B", "A", "delta", "bias B", "bias A"], rows))
    rows, bres = [], {}
    for sname, origins in splits.items():
        for scope in ("Full", "Other 45 clients", "Client 18", "Client 14"):
            for b_, cols in BUCKETS.items():
                b, a = P.agg("control", origins, scopes[scope], cols), P.agg("after", origins, scopes[scope], cols)
                bres[f"{sname}|{scope}|{b_}"] = {"before": b, "after": a}
                rows.append([sname.split(" (")[0], scope, b_, f2(b["bias"]), f2(a["bias"]), f2(b["mae"]), f2(a["mae"]), f2(b["vn1"]), f2(a["vn1"]), d2(b["vn1"], a["vn1"])])
    res["buckets"] = bres
    md.append("\n### By horizon bucket\n\nSlice VN1 (MAE + |bias| of the slice, averaged over origins) is only comparable between slices.\n\n" +
              md_table(["Split", "Scope", "Bucket", "bias B", "bias A", "MAE B", "MAE A", "VN1 B", "VN1 A", "delta"], rows))

    def quarter_table(origins, label):
        tq = {}
        for o in origins:
            for q in sorted(set(zip(P.cells(o).year, P.cells(o).quarter))):
                tq.setdefault(q, []).append(o)
        rows = []
        for (y, q), os_ in sorted(tq.items()):
            def wm(o, y=y, q=q):
                return np.array([(d.year == y and d.quarter == q) for d in P.cells(o)])
            partial = sum(1 for o in os_ if wm(o).sum() < H)
            for scope in ("Full", "Client 18", "Client 14"):
                b, a = P.agg("control", os_, scopes[scope], None, wm), P.agg("after", os_, scopes[scope], None, wm)
                if b is None:
                    continue
                flag = " (fewer than 3 origins)" if len(os_) < 3 else ""
                rows.append([f"{y}Q{q}", scope, f"{len(os_)}{flag}", partial, f2(b["mae"]), f2(a["mae"]), f2(b["bias"]), f2(a["bias"]), f2(b["vn1"]), f2(a["vn1"]), d2(b["vn1"], a["vn1"])])
                res[f"quarter|{label}|{y}Q{q}|{scope}"] = {"n": len(os_), "before": b, "after": a}
        return md_table(["Target quarter", "Scope", "Origins", "Partial-horizon origins", "MAE B", "MAE A", "bias B", "bias A", "VN1 B", "VN1 A", "delta"], rows)
    md.append("\n### Quarterly (selection)\n\nWeekly errors are aggregated within origin and quarter with actual-revenue weights, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.\n\n" + quarter_table(SELECT, "selection"))
    md.append("\n### Quarterly (old validation)\n\n" + quarter_table(OLD_VAL, "oldval"))
    rows, wins = [], {}
    for sname, origins in splits.items():
        diffs = []
        for o in origins:
            b, a = P.stats("control", o, scopes["Full"]), P.stats("after", o, scopes["Full"])
            diffs.append((a[0] + abs(a[1])) - (b[0] + abs(b[1])))
        wins[sname] = {"improved": int(sum(d < 0 for d in diffs)), "origins": len(diffs), "mean_delta": float(np.mean(diffs))}
        rows.append([sname, wins[sname]["improved"], len(diffs), f"{wins[sname]['mean_delta']:+.2f}"])
    res["origin_wins_full"] = wins
    md.append("\n### Origin-level paired outcomes (full VN1)\n\n" + md_table(["Split", "Origins improved", "Origins scored", "Mean delta VN1"], rows))

    def vn1d(origins, scope):
        return P.agg("after", origins, scopes[scope])["vn1"] - P.agg("control", origins, scopes[scope])["vn1"]
    g1s, g1o, g2 = vn1d(SELECT, "Full"), vn1d(OLD_VAL, "Full"), vn1d(SELECT, "Full")
    g3s, g3o = vn1d(SELECT, "Other 45 clients"), vn1d(OLD_VAL, "Other 45 clients")
    no21 = tuple(o for o in SELECT if o >= 78)
    no22 = tuple(o for o in SELECT if o <= 76)
    g4a, g4b = vn1d(no21, "Full"), vn1d(no22, "Full")
    mech = {}
    for b_, cols in [("h1-6", (0, 1, 2, 3, 4, 5)), ("h1-3", (0, 1, 2)), ("h4-6", (3, 4, 5))]:
        b, a = P.agg("control", SELECT, scopes["Full"], cols), P.agg("after", SELECT, scopes["Full"], cols)
        mech[b_] = {"before": b["bias"], "after": a["bias"], "toward_zero": abs(a["bias"]) < abs(b["bias"])}
    passes = {"G1 full VN1 improves by at least 0.10 pp on selection": g1s <= -0.10, "G1 full VN1 improves by at least 0.10 pp on old validation": g1o <= -0.10,
              "G2 full VN1 on selection not worse (tolerance 0.005 pp)": g2 <= 0.005,
              "G3 other 45 clients not worse by more than 0.10 pp (selection)": g3s <= 0.10,
              "G3 other 45 clients not worse by more than 0.10 pp (old validation)": g3o <= 0.10,
              "G4 improvement of at least 0.10 pp without the 2021 origins (66 to 76 removed)": g4a <= -0.10,
              "G4 improvement of at least 0.10 pp without the 2022 origins (78 to 118 removed)": g4b <= -0.10,
              "G5 not applicable (not a calendar factor)": True}
    mech_ok = mech["h1-6"]["toward_zero"]                              # the registered mechanism check is pooled h1-6; h1-3 and h4-6 are shown
    rows = [[k, "pass" if v else "fail"] for k, v in passes.items()]
    rows += [[f"Mechanism ({'registered' if k == 'h1-6' else 'shown'}): |bias| {k} falls on selection ({v['before']:+.2f} to {v['after']:+.2f})", "pass" if v["toward_zero"] else "fail"] for k, v in mech.items()]
    res["gate"] = {"checks": passes, "mechanism": mech, "mechanism_ok": mech_ok, "all_pass": all(passes.values()),
                   "deltas": {"g1_sel": g1s, "g1_old": g1o, "g3_sel": g3s, "g3_old": g3o, "g4_without_2021": g4a, "g4_without_2022": g4b}}
    md.append("\n### Pre-registered gate\n\n" + md_table(["Check", "Result"], rows) +
              f"\n\nDeltas (After minus Before, pp): full VN1 {g1s:+.2f} (selection), {g1o:+.2f} (old validation); other 45 clients {g3s:+.2f} / {g3o:+.2f}; without 2021 origins {g4a:+.2f}; without 2022 origins {g4b:+.2f}.\n\nAll gated checks pass: {'yes' if res['gate']['all_pass'] else 'no'}. Registered mechanism check passes: {'yes' if mech_ok else 'no'}.")
    tables_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Tái lập: nền {rep['base']['old_val']:.4f}/{rep['base']['selection']:.4f} (58,12/64,05); đối chứng E9.1 {rep['control']['old_val']:.4f}/{rep['control']['selection']:.4f} (57,23/62,91)")
    print(f"Toàn bộ VN1: {g1s:+.2f} (chọn mốc), {g1o:+.2f} (kiểm tra cũ); 45 client khác {g3s:+.2f}/{g3o:+.2f}; bỏ 2021 {g4a:+.2f}; bỏ 2022 {g4b:+.2f}")
    print("Cơ chế (độ lệch về 0):", {k: v["toward_zero"] for k, v in mech.items()})
    print("Tất cả điều kiện cổng đạt:", "có" if res["gate"]["all_pass"] else "không")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selftest", "train", "report"])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--pulled", type=Path)
    ap.add_argument("--tables-out", type=Path)
    ap.add_argument("--json-out", type=Path)
    a = ap.parse_args()
    if a.mode == "selftest":
        selftest()
    elif a.mode == "train":
        a.out.mkdir(parents=True, exist_ok=True)
        train(a.root, a.out)
    else:
        report(a.pulled, a.tables_out, a.json_out)


if __name__ == "__main__":
    main()
