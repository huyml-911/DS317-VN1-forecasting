"""E9.3 stronger leaf regularization for the global GBM (train-side only: selection and old validation origins).

Two modes.
  train  (Kaggle CPU): per-origin GBM with min_samples_leaf 100 (control) and 400 (treated), saves forecasts and in-sample aggregates.
         python e9_3_leaf_regularization.py train --root <bundle dir> --out <output dir>
  report (local, light): scores the saved forecasts and writes English markdown tables and a JSON file.
         .venv/Scripts/python.exe -I scripts/e9_3_leaf_regularization.py report --pulled <dir> --tables-out <md> --json-out <json>

Single changed factor: min_samples_leaf of the global HistGradientBoostingRegressor, 100 -> 400. Training rows, features, loss, seed and the
blend are identical. The GBM is the only scikit-learn component of the final blend (Chronos-2, naive and TSB use no min_samples_leaf).
Leakage guard: the bundle holds the long table bounded to week index 130 (2023-01-02); only the 29 selection origins are processed.
Pre-registration: reports/2026-11-30_e9_3_leaf_regularization.md.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

H = 13
SELECT = (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107,
          109, 111, 113, 115, 117, 118)
OLD_VAL = (79, 92, 105, 118)
assert len(SELECT) == 29 and max(SELECT) + H - 1 == 130
CONTROL_TARGET = {"old_val": 58.12, "selection": 64.05}
GROUP_NAMES = ("smooth", "erratic", "intermittent", "lumpy", "new")
BUCKETS = {"h1-3": (0, 1, 2), "h4-6": (3, 4, 5), "h7-9": (6, 7, 8), "h10-13": (9, 10, 11, 12)}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def blend(group, gbm, c2, naive, tsb, weights):
    parts = {"gbm": gbm, "C2": c2, "naive": naive, "tsb_a0.2": tsb}
    result = sum(w * parts[k] for k, w in weights["chung"].items())
    for code, name in enumerate(GROUP_NAMES):
        take = group == code
        result[take] = sum(w * parts[k][take] for k, w in weights["theo_nhom"][name].items())
    return result


# ------------------------------------------------------------------ leakage test
def leakage_test(v2, D, origins=(66, 100, 118)):
    """Training rows of origin o (grid origins t <= o - 13) must not change when every value at weeks >= o is replaced by random numbers."""
    report = {}
    for o in origins:
        rng = np.random.default_rng(12345 + o)
        Dm = dict(D)
        for k in ("Rh", "Qh", "R", "P", "Praw"):
            a = np.array(D[k], dtype=np.float64, copy=True)
            a[:, o:] = rng.uniform(0.0, 500.0, size=a[:, o:].shape)
            Dm[k] = a
        n_rows, n_excluded_changed = 0, 0
        for t in range(v2.TRAIN_MIN, o, v2.TRAIN_STEP):
            c0, X0, y0, i0, s0 = v2.features(t, D, True)
            c1, X1, y1, i1, s1 = v2.features(t, Dm, True)
            eligible = t <= o - H                                      # the control row rule, used unchanged by both variants
            assert np.array_equal(i0, i1) and np.array_equal(s0, s1), f"index or scale changed at origin {o}, t {t}"
            assert np.array_equal(X0, X1, equal_nan=True), f"features changed at origin {o}, t {t}"
            if eligible:
                assert np.array_equal(y0, y1), f"training labels changed at origin {o}, t {t}"
                n_rows += int(y0.size)
            else:
                n_excluded_changed += int((y0 != y1).sum())
        assert n_excluded_changed > 0, "the test is insensitive: labels of non-training origins did not change"
        report[o] = {"training_rows_checked": n_rows, "excluded_labels_changed": n_excluded_changed}
        print(f"leakage test origin {o}: {n_rows} training rows unchanged; {n_excluded_changed} excluded labels changed (sensitivity)", flush=True)
    return report


# ------------------------------------------------------------------ train mode (Kaggle)
def train(root: Path, out: Path):
    import sklearn
    from sklearn.ensemble import HistGradientBoostingRegressor
    assert sklearn.__version__ == "1.8.0", sklearn.__version__
    sys.path.insert(0, str(root / "scripts"))
    b1 = load_module("b1_thanh_phan", root / "thu_nghiem_toi_uu" / "b1_thanh_phan.py")
    v2 = b1.v2
    base = v2.base
    cfg_control = dict(b1.GBM["gbm"])
    assert cfg_control == {"loss": "poisson", "iters": 250, "lr": 0.07, "leaves": 63, "min_leaf": 100, "p": 0.5}, cfg_control
    cfg_treated = {**cfg_control, "min_leaf": 400}                    # the single changed factor
    assert {k for k in cfg_control if cfg_control[k] != cfg_treated[k]} == {"min_leaf"}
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
    print(f"E9.3: {N} series, {len(weeks)} weeks, seed 0, sklearn {sklearn.__version__}", flush=True)
    np.savez_compressed(out / "meta.npz", ids=ids, client=client, wh_id=wh_id, revenue_le130=D["R"].sum(axis=1), keep=keep,
                        dates=np.array([str(d.date()) for d in pd.date_range(weeks[0], periods=len(weeks) + H, freq="7D")]))
    (out / "trong_so_tron.json").write_text(json.dumps(weights), encoding="utf-8")

    leak = leakage_test(v2, D)
    (out / "leakage_test.json").write_text(json.dumps(leak, indent=1), encoding="utf-8")

    t0 = time.time()
    needed = sorted(set(range(v2.TRAIN_MIN, max(SELECT) - H + 1, v2.TRAIN_STEP)) | set(SELECT))      # control grid up to o - 13 and the origins
    for i, t in enumerate(needed, 1):
        v2.cache_origin(t, D, t + H <= len(weeks))
        if i % 10 == 0 or i == len(needed):
            print(f"features {i}/{len(needed)} origins, {time.time() - t0:.0f}s", flush=True)
    assert v2.ALL == info["dac_trung"], "feature list differs from the published model"
    ALL = v2.ALL
    print(f"features {len(ALL)}", flush=True)

    def make_row(o):
        store = v2.init_store(o, D)
        group = base.series_state(o, D_cut)["group"]
        c2 = np.load(root / "c2" / f"o{o}.npy").astype(np.float64)
        return store, group, c2

    def vn1_of(store, group, c2, gbm):
        pred = blend(group, gbm, c2, store["fc"]["naive"], store["fc"]["tsb_a0.2"], weights)
        sc = base.score({0: store}, [0], lambda _: pred)
        return float(100 * (sc["wmape"] + abs(sc["bias"])))

    def fit_origin(o, cfg, tag):
        """Same fit as v2.fit_predict (same rows, seed, weights) plus in-sample aggregates of the fitted model on its own training rows."""
        X, y, w = v2.training_set(o, v2.SEED)
        cat = [ALL.index(c) for c in ("group", "client")]
        weight = w ** cfg["p"]
        model = HistGradientBoostingRegressor(loss=cfg["loss"], max_iter=cfg["iters"], learning_rate=cfg["lr"], max_leaf_nodes=cfg["leaves"],
                                              min_samples_leaf=cfg["min_leaf"], l2_regularization=1.0, categorical_features=cat, random_state=v2.SEED)
        model.fit(X, np.clip(y, 0, 30), sample_weight=weight / weight.mean())
        Xo = np.load(os.path.join(v2.CACHE, f"X_{o}.npy"))
        idx, s = np.load(os.path.join(v2.CACHE, f"idx_{o}.npy")), np.load(os.path.join(v2.CACHE, f"s_{o}.npy"))
        oos = np.zeros((N, H))
        oos[idx] = np.clip(model.predict(Xo), 0, None).reshape(len(idx), H) * s[:, None]
        # Rebuild the (training origin, series, horizon) identity of every sampled training row (same rng stream as v2.training_set).
        ts = list(range(v2.TRAIN_MIN, o - H + 1, v2.TRAIN_STEP))
        rng = np.random.default_rng(v2.SEED + o)
        sizes = [np.load(os.path.join(v2.CACHE, f"y_{t}.npy"), mmap_mode="r").shape[0] for t in ts]
        frac = min(1.0, v2.MAX_ROWS / sum(sizes))
        tl, pos_l, h_l, s_l = [], [], [], []
        for t, m in zip(ts, sizes):
            kp = np.flatnonzero(rng.random(m) < frac) if frac < 1 else np.arange(m)
            idx_t, s_t = np.load(os.path.join(v2.CACHE, f"idx_{t}.npy")), np.load(os.path.join(v2.CACHE, f"s_{t}.npy"))
            tl.append(np.full(len(kp), t))
            pos_l.append(idx_t[kp // H])
            h_l.append(kp % H)
            s_l.append(s_t[kp // H])
        tl, pos, hh, srow = map(np.concatenate, (tl, pos_l, h_l, s_l))
        assert len(tl) == len(y), (len(tl), len(y))
        pred = np.clip(model.predict(X), 0, None)
        valid = ~D["F"][pos, tl + hh]
        act, pr = y.astype(np.float64) * srow, pred.astype(np.float64) * srow
        df = pd.DataFrame({"t": tl, "client": client[pos], "wh177": wh_id[pos] == 177, "h": hh, "act": act, "ae": np.abs(pr - act), "err": pr - act})[valid]
        g = df.groupby(["t", "client", "wh177", "h"], sort=False).agg(n=("act", "size"), act=("act", "sum"), ae=("ae", "sum"), err=("err", "sum")).reset_index()
        g.insert(0, "o", o)
        g.insert(0, "variant", tag)
        info_row = {"variant": tag, "o": o, "rows": int(len(y)), "frac": float(frac), "n_iter": int(model.n_iter_), "n_train_origins": len(ts)}
        del X, y, w, df, pred, model
        gc.collect()
        return oos, g, info_row

    # Stage 1: control (min_samples_leaf 100) for all selection origins, with the reproduction check before any treated fit.
    control, control_vn1, is_parts, meta_rows = {}, {}, [], []
    for i, o in enumerate(SELECT, 1):
        s0 = time.time()
        store, group, c2 = make_row(o)
        control[o], g, info_row = fit_origin(o, cfg_control, "control")
        is_parts.append(g)
        meta_rows.append(info_row)
        control_vn1[o] = vn1_of(store, group, c2, control[o])
        print(f"control {i:02d}/29 origin {o}: full VN1 {control_vn1[o]:.2f}, {time.time() - s0:.0f}s", flush=True)
        del store
        gc.collect()
    repro = {"old_val": float(np.mean([control_vn1[o] for o in OLD_VAL])), "selection": float(np.mean([control_vn1[o] for o in SELECT]))}
    (out / "control_repro.json").write_text(json.dumps({"measured": repro, "target": CONTROL_TARGET, "per_origin": control_vn1}, indent=1), encoding="utf-8")
    print(f"control reproduction: old validation {repro['old_val']:.4f} (target 58.12), selection {repro['selection']:.4f} (target 64.05)", flush=True)
    assert all(abs(repro[k] - CONTROL_TARGET[k]) < 0.006 for k in repro), "control does not reproduce the published scores"
    pd.concat(is_parts).to_parquet(out / "insample_control.parquet", index=False)

    # Stage 2: treated (min_samples_leaf 400). Only that hyperparameter differs.
    is_parts = []
    for i, o in enumerate(SELECT, 1):
        s0 = time.time()
        store, group, c2 = make_row(o)
        treated, g, info_row = fit_origin(o, cfg_treated, "leaf400")
        is_parts.append(g)
        meta_rows.append(info_row)
        np.savez_compressed(out / "du_bao" / f"o{o}.npz", gbm_control=control[o].astype(np.float32), gbm_leaf400=treated.astype(np.float32),
                            c2=c2.astype(np.float32), naive=store["fc"]["naive"].astype(np.float32), tsb=store["fc"]["tsb_a0.2"].astype(np.float32),
                            group=group.astype(np.uint8), actual=store["actual"].astype(np.float32), valid=store["valid"])
        v = vn1_of(store, group, c2, treated)
        print(f"treated {i:02d}/29 origin {o}: control {control_vn1[o]:.2f} -> leaf400 {v:.2f}, {time.time() - s0:.0f}s", flush=True)
        del store, treated
        gc.collect()
    pd.concat(is_parts).to_parquet(out / "insample_leaf400.parquet", index=False)
    (out / "fit_meta.json").write_text(json.dumps({"sklearn": sklearn.__version__, "seed": 0, "control": cfg_control, "treated": cfg_treated, "fits": meta_rows}, indent=1), encoding="utf-8")
    print("DONE", flush=True)


# ------------------------------------------------------------------ report mode (local, light)
TARGET_CLIENTS = (14, 22, 30)                                  # plus WH177 (Client 18, warehouse 177)


class Pulled:
    def __init__(self, folder: Path, after_key: str):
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
            for var, key in (("control", "gbm_control"), ("after", after_key)):
                g = d[key].astype(np.float64)
                self.pred[("gbm_" + var, o)] = g                      # the GBM component alone (mechanism check)
                self.pred[(var, o)] = blend(d["group"], g, d["c2"].astype(np.float64), d["naive"].astype(np.float64),
                                            d["tsb"].astype(np.float64), self.weights)

    def cells(self, o):
        return self.dates[o:o + H]

    def stats(self, var, o, scope, cols=None):
        d = self.data[o]
        m = d["valid"] & scope[:, None]
        if cols is not None:
            c = np.zeros(H, bool)
            c[list(cols)] = True
            m = m & c[None, :]
        a = float(d["actual"][m].sum())
        if a <= 0:
            return None
        e = self.pred[(var, o)] - d["actual"].astype(np.float64)
        return float(np.abs(e[m]).sum() / a * 100), float(e[m].sum() / a * 100)

    def agg(self, var, origins, scope, cols=None, week_mask_fn=None):
        rows = []
        for o in origins:
            if week_mask_fn is not None:
                wm = week_mask_fn(o)
                if not wm.any():
                    continue
                c = [j for j in range(H) if wm[j] and (cols is None or j in cols)]
                if not c:
                    continue
                r = self.stats(var, o, scope, c)
            else:
                r = self.stats(var, o, scope, cols)
            if r is not None:
                rows.append(r)
        if not rows:
            return None
        return {"mae": float(np.mean([r[0] for r in rows])), "bias": float(np.mean([r[1] for r in rows])),
                "vn1": float(np.mean([r[0] + abs(r[1]) for r in rows])), "n": len(rows)}


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def f2(x):
    return "n/a" if x is None else f"{x:.2f}"


def d2(a, b):
    return "n/a" if a is None or b is None else f"{b - a:+.2f}"


def insample_summary(A, target_mask_fn, origins):
    """In-sample VN1 of the GBM on its own training cells: per (o, t) unit MAE + |bias|, mean over t, then over origins (E8-style aggregation)."""
    d = A[A["o"].isin(origins)]
    d = d[target_mask_fn(d)]
    g = d.groupby(["o", "t"])[["act", "ae", "err"]].sum().reset_index()
    g = g[g["act"] > 0]
    g["mae"], g["bias"] = g["ae"] / g["act"] * 100, g["err"] / g["act"] * 100
    g["vn1"] = g["mae"] + g["bias"].abs()
    per_o = g.groupby("o")[["mae", "bias", "vn1"]].mean()
    return {"mae": float(per_o["mae"].mean()), "bias": float(per_o["bias"].mean()), "vn1": float(per_o["vn1"].mean()), "n": len(per_o)}


def report(folder: Path, tables_out: Path, json_out: Path, after_key: str):
    P = Pulled(folder, after_key)
    client, wh = P.client, P.wh_id
    rev = np.bincount(client, weights=P.rev, minlength=client.max() + 1)
    top = [int(c) for c in np.argsort(-rev)[:10]]
    target = np.isin(client, TARGET_CLIENTS) | ((client == 18) & (wh == 177))
    scopes = {"Full": np.ones(len(client), bool), "Client 0 (labels not trusted)": client == 0, "Other 45 clients": client != 0,
              "Top 10 pooled": np.isin(client, top), "Target pooled (14, 22, 30, WH177)": target, "Client 14": client == 14,
              "Client 18": client == 18, "Client 22": client == 22, "Client 30": client == 30, "WH177": (client == 18) & (wh == 177)}
    TGT = "Target pooled (14, 22, 30, WH177)"
    splits = {"old validation (4 origins)": OLD_VAL, "selection (29 origins)": SELECT}
    res, md = {}, []
    ctrl = {k: P.agg("control", origins, scopes["Full"])["vn1"] for k, origins in (("old_val", OLD_VAL), ("selection", SELECT))}
    res["control_repro"] = ctrl
    md.append("### Control reproduction\n\n" + md_table(["Split", "Published", "Recomputed control (same kernel)"],
              [["Full VN1, old validation", "58.12", f"{ctrl['old_val']:.4f}"], ["Full VN1, selection", "64.05", f"{ctrl['selection']:.4f}"]]))
    for sname, origins in splits.items():
        rows = []
        for scope, mask in scopes.items():
            b, a = P.agg("control", origins, mask), P.agg("after", origins, mask)
            res[f"{sname}|{scope}"] = {"before": b, "after": a}
            for metric, key in (("VN1", "vn1"), ("MAE", "mae"), ("Bias", "bias")):
                rows.append([f"{scope} {metric}", f2(b[key]), f2(a[key]), d2(b[key], a[key])])
        md.append(f"\n### Before and After, {sname}\n\nBefore is the control GBM (min_samples_leaf 100) inside the final group blend, After uses min_samples_leaf 400 (percent).\n\n" +
                  md_table(["Metric", "Before", "After", "After minus Before"], rows))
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
    # horizon buckets
    rows, bres = [], {}
    for sname, origins in splits.items():
        for scope in ("Full", "Other 45 clients", TGT, "Client 14", "WH177"):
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
            for scope in ("Full", TGT, "Client 14"):
                b, a = P.agg("control", os_, scopes[scope], None, wm), P.agg("after", os_, scopes[scope], None, wm)
                if b is None:
                    continue
                flag = " (fewer than 3 origins)" if len(os_) < 3 else ""
                rows.append([f"{y}Q{q}", scope, f"{len(os_)}{flag}", partial, f2(b["mae"]), f2(a["mae"]), f2(b["bias"]), f2(a["bias"]), f2(b["vn1"]), f2(a["vn1"]), d2(b["vn1"], a["vn1"])])
                res[f"quarter|{label}|{y}Q{q}|{scope}"] = {"n": len(os_), "before": b, "after": a}
        return md_table(["Target quarter", "Scope", "Origins", "Partial-horizon origins", "MAE B", "MAE A", "bias B", "bias A", "VN1 B", "VN1 A", "delta"], rows)
    md.append("\n### Quarterly (selection)\n\nWeekly errors are aggregated within origin and quarter with actual-revenue weights, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.\n\n" + quarter_table(SELECT, "selection"))
    md.append("\n### Quarterly (old validation)\n\n" + quarter_table(OLD_VAL, "oldval"))
    # origin-level paired
    rows, wins = [], {}
    for sname, origins in splits.items():
        for scope in ("Full", TGT):
            diffs = []
            for o in origins:
                b, a = P.stats("control", o, scopes[scope]), P.stats("after", o, scopes[scope])
                diffs.append((a[0] + abs(a[1])) - (b[0] + abs(b[1])))
            wins[f"{sname}|{scope}"] = {"improved": int(sum(d < 0 for d in diffs)), "origins": len(diffs), "mean_delta": float(np.mean(diffs))}
            rows.append([sname, scope, wins[f"{sname}|{scope}"]["improved"], len(diffs), f"{wins[f'{sname}|{scope}']['mean_delta']:+.2f}"])
    res["origin_wins"] = wins
    md.append("\n### Origin-level paired outcomes (VN1)\n\n" + md_table(["Split", "Scope", "Origins improved", "Origins scored", "Mean delta VN1"], rows))

    # mechanism check: in-sample versus out-of-sample, GBM component, target scope
    mech = None
    is_files = (folder / "insample_control.parquet", folder / "insample_leaf400.parquet")
    if all(p.exists() for p in is_files):
        Ab, Aa = (pd.read_parquet(p) for p in is_files)

        def tmask(d):
            return (d["client"].isin(TARGET_CLIENTS) | ((d["client"] == 18) & d["wh177"])).to_numpy()
        rows, mech = [], {}
        for sname, origins in splits.items():
            isb, isa = insample_summary(Ab, tmask, origins), insample_summary(Aa, tmask, origins)
            ob, oa = P.agg("gbm_control", origins, target), P.agg("gbm_after", origins, target)
            blb, bla = P.agg("control", origins, target), P.agg("after", origins, target)
            mech[sname] = {"is_before": isb, "is_after": isa, "oos_gbm_before": ob, "oos_gbm_after": oa, "oos_blend_before": blb, "oos_blend_after": bla,
                           "is_delta": isa["vn1"] - isb["vn1"], "oos_gbm_delta": oa["vn1"] - ob["vn1"]}
            rows.append([sname, f2(isb["vn1"]), f2(isa["vn1"]), d2(isb["vn1"], isa["vn1"]), f2(ob["vn1"]), f2(oa["vn1"]), d2(ob["vn1"], oa["vn1"]),
                         f2(isb["bias"]), f2(isa["bias"]), f2(blb["vn1"]), f2(bla["vn1"])])
        md.append("\n### Mechanism check: in-sample versus out-of-sample VN1 of the GBM component, target scope\n\n"
                  "In-sample is the GBM on its own training cells (per training origin, then averaged over fit origins); out-of-sample is the same GBM at the origin (all valid cells). "
                  "The pre-registered check compares the selection in-sample VN1 change with the selection out-of-sample VN1 change of the GBM component.\n\n" +
                  md_table(["Split", "IS VN1 B", "IS VN1 A", "IS delta", "OOS GBM VN1 B", "OOS GBM VN1 A", "OOS GBM delta", "IS bias B", "IS bias A", "OOS blend VN1 B", "OOS blend VN1 A"], rows))

    # gate
    def vn1d(origins, scope):
        return P.agg("after", origins, scopes[scope])["vn1"] - P.agg("control", origins, scopes[scope])["vn1"]
    g1s, g1o = vn1d(SELECT, TGT), vn1d(OLD_VAL, TGT)
    g2 = vn1d(SELECT, "Full")
    g2o = vn1d(OLD_VAL, "Full")
    g3s, g3o = vn1d(SELECT, "Other 45 clients"), vn1d(OLD_VAL, "Other 45 clients")
    no21 = tuple(o for o in SELECT if o >= 78)
    no22 = tuple(o for o in SELECT if o <= 76)
    g4a, g4b = vn1d(no21, TGT), vn1d(no22, TGT)
    passes = {"G1 target-scope VN1 improves by at least 0.10 pp on selection": g1s <= -0.10,
              "G1 target-scope VN1 improves by at least 0.10 pp on old validation": g1o <= -0.10,
              "G2 full VN1 on selection not worse (tolerance 0.005 pp)": g2 <= 0.005,
              "G3 other 45 clients not worse by more than 0.10 pp (selection)": g3s <= 0.10,
              "G3 other 45 clients not worse by more than 0.10 pp (old validation)": g3o <= 0.10,
              "G4 target-scope improvement of at least 0.10 pp without the 2021 origins (66 to 76 removed)": g4a <= -0.10,
              "G4 target-scope improvement of at least 0.10 pp without the 2022 origins (78 to 118 removed)": g4b <= -0.10,
              "G5 not applicable (not a calendar factor)": True}
    rows = [[k, "pass" if v else "fail"] for k, v in passes.items()]
    mech_ok, kill_mech = None, None
    if mech is not None:
        ms = mech["selection (29 origins)"]
        mech_ok = bool(ms["oos_gbm_delta"] < 0 and ms["is_delta"] < -ms["oos_gbm_delta"])
        kill_mech = bool(ms["is_delta"] > 0 and ms["oos_gbm_delta"] >= 0)
        rows.append([f"Mechanism (not gated): IS VN1 rises by {ms['is_delta']:+.2f}, less than OOS GBM VN1 falls ({ms['oos_gbm_delta']:+.2f})", "pass" if mech_ok else "fail"])
        rows.append([f"Kill: IS error rises ({ms['is_delta']:+.2f}) without an OOS gain ({ms['oos_gbm_delta']:+.2f})", "triggered" if kill_mech else "not triggered"])
    res["gate"] = {"checks": passes, "mechanism_ok": mech_ok, "kill_is_up_without_oos_gain": kill_mech, "all_pass": all(passes.values()),
                   "deltas": {"g1_sel": g1s, "g1_old": g1o, "g2_full_sel": g2, "full_old": g2o, "g3_sel": g3s, "g3_old": g3o, "g4_without_2021": g4a, "g4_without_2022": g4b}}
    res["mechanism"] = mech
    md.append("\n### Pre-registered gate\n\n" + md_table(["Check", "Result"], rows) +
              f"\n\nDeltas (After minus Before, pp): target scope VN1 {g1s:+.2f} (selection), {g1o:+.2f} (old validation); full VN1 {g2:+.2f} (selection), {g2o:+.2f} (old validation); "
              f"other 45 clients {g3s:+.2f} / {g3o:+.2f}; target scope without 2021 origins {g4a:+.2f}; without 2022 origins {g4b:+.2f}.\n\n"
              f"All gated checks pass: {'yes' if res['gate']['all_pass'] else 'no'}. Mechanism check passes: {'yes' if mech_ok else ('no' if mech_ok is not None else 'not computed')}.")
    tables_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Tái lập bản đối chứng: kiểm tra cũ {ctrl['old_val']:.4f}, chọn mốc {ctrl['selection']:.4f}")
    print(f"Nhóm mục tiêu VN1: {g1s:+.2f} (chọn mốc), {g1o:+.2f} (kiểm tra cũ); toàn bộ VN1 chọn mốc {g2:+.2f}; 45 client khác {g3s:+.2f}/{g3o:+.2f}; bỏ 2021 {g4a:+.2f}; bỏ 2022 {g4b:+.2f}")
    if mech is not None:
        print(f"Cơ chế: VN1 trong mẫu {ms['is_delta']:+.2f}, VN1 ngoài mẫu của GBM {ms['oos_gbm_delta']:+.2f}, đạt: {'có' if mech_ok else 'không'}")
    print("Tất cả điều kiện cổng đạt:", "có" if res["gate"]["all_pass"] else "không")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "report"])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--pulled", type=Path)
    ap.add_argument("--tables-out", type=Path)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--after-key", default="gbm_leaf400")
    a = ap.parse_args()
    if a.mode == "train":
        a.out.mkdir(parents=True, exist_ok=True)
        train(a.root, a.out)
    else:
        report(a.pulled, a.tables_out, a.json_out, a.after_key)


if __name__ == "__main__":
    main()
