"""E9.2 global hurdle component for the GBM (train-side only: selection and old validation origins).

Two modes.
  train  (Kaggle CPU): per-origin control GBM and hurdle GBM (classifier for y > 0 times Poisson regressor on y > 0), saves forecasts.
         python e9_2_hurdle.py train --root <bundle dir> --out <output dir>
  report (local, light): scores the saved forecasts and writes English markdown tables and a JSON file.
         .venv/Scripts/python.exe -I scripts/e9_2_hurdle.py report --pulled <dir> --tables-out <md> --json-out <json>

Single changed factor: the GBM component estimator. Control: one HistGradientBoostingRegressor(poisson) on y clipped to [0, 30].
Treated: p x mu, with p from a HistGradientBoostingClassifier (label y > 0, all rows) and mu from a HistGradientBoostingRegressor(poisson)
trained only on rows with y > 0 (y clipped to 30). Rows, features, per-row sample weights, hyperparameters and seed are identical.
Leakage guard: the bundle holds the long table bounded to week index 130 (2023-01-02); only the 29 selection origins are processed.
Pre-registration: reports/2026-11-30_e9_2_hurdle_component.md.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e9_1_fresh_rows import (BUCKETS, CONTROL_TARGET, H, OLD_VAL, SELECT, Pulled, blend, d2, f2, load_module,  # noqa: E402
                             md_table)
from e9_4_recency_weight import leakage_test  # noqa: E402

AFTER_KEY = "gbm_hurdle"
PART_NAMES = ("not-launched", "dormant or zero-scale", "modelled actual-zero", "modelled lump", "modelled other")


# ------------------------------------------------------------------ hurdle estimator
def fit_predict_hurdle(v2, o, colnames, cfg, n_series, sk, record=None):
    """Drop-in analogue of v2.fit_predict. Same training_set call, same columns, same per-row weights w ** p / mean(w ** p) over all rows.
    Classifier: label (y > 0), all rows. Regressor: Poisson on rows with y > 0 only, y clipped to 30, the same per-row weight values
    (not renormalised on the subset). Forecast: clip(p x mu, 0) x s."""
    X, y, w = v2.training_set(o, v2.SEED)
    ci = [v2.ALL.index(c) for c in colnames]
    cat = [colnames.index(c) for c in ("group", "client")]
    weight = w ** cfg["p"]
    weight = weight / weight.mean()
    Xc = X[:, ci]
    del X
    pos = y > 0                                                       # identical to np.clip(y, 0, 30) > 0
    common = dict(max_iter=cfg["iters"], learning_rate=cfg["lr"], max_leaf_nodes=cfg["leaves"], min_samples_leaf=cfg["min_leaf"],
                  l2_regularization=1.0, categorical_features=cat, random_state=v2.SEED)
    t0 = time.time()
    clf = sk.HistGradientBoostingClassifier(**common)
    clf.fit(Xc, pos, sample_weight=weight)
    t1 = time.time()
    reg = sk.HistGradientBoostingRegressor(loss=cfg["loss"], **common)
    reg.fit(Xc[pos], np.clip(y[pos], 0, 30), sample_weight=weight[pos])
    t2 = time.time()
    if record is not None:
        record.update({"o": o, "rows": int(len(y)), "positive_rows": int(pos.sum()), "positive_share": float(pos.mean()),
                       "n_iter_clf": int(clf.n_iter_), "n_iter_reg": int(reg.n_iter_), "sec_clf": round(t1 - t0, 1), "sec_reg": round(t2 - t1, 1)})
    del Xc, y, w, weight, pos
    Xo = np.load(f"{v2.CACHE}/X_{o}.npy")[:, ci]
    idx, s = np.load(f"{v2.CACHE}/idx_{o}.npy"), np.load(f"{v2.CACHE}/s_{o}.npy")
    p = clf.predict_proba(Xo)[:, 1]
    mu = np.clip(reg.predict(Xo), 0, None)
    out, p_full, mu_full = np.zeros((n_series, H)), np.zeros((n_series, H)), np.zeros((n_series, H))
    out[idx] = np.clip(p * mu, 0, None).reshape(len(idx), H) * s[:, None]
    p_full[idx] = p.reshape(len(idx), H)
    mu_full[idx] = mu.reshape(len(idx), H) * s[:, None]
    return out, p_full, mu_full


def label_unit_test(v2, origins=(66, 118)):
    """The training rows are deterministic (identical on a second call) and the hurdle labels are exactly the clipped control labels' support."""
    out = {}
    for o in origins:
        X0, y0, w0 = v2.training_set(o, v2.SEED)
        X1, y1, w1 = v2.training_set(o, v2.SEED)
        assert np.array_equal(X0, X1, equal_nan=True) and np.array_equal(y0, y1) and np.array_equal(w0, w1), f"training set not deterministic at {o}"
        assert not np.isnan(y0).any(), "NaN labels"
        pos = y0 > 0
        assert np.array_equal(pos, np.clip(y0, 0, 30) > 0)
        out[o] = {"rows": int(len(y0)), "positive_rows": int(pos.sum()), "positive_share": float(pos.mean()),
                  "min_label": float(y0.min()), "clipped_at_30": int((y0 > 30).sum())}
        print(f"label unit test origin {o}: {out[o]}", flush=True)
        del X0, X1, y0, y1, w0, w1, pos
        gc.collect()
    return out


# ------------------------------------------------------------------ train mode (Kaggle)
def train(root: Path, out: Path):
    import sklearn
    import sklearn.ensemble as sk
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
    print(f"E9.2: {N} series, {len(weeks)} weeks, seed 0, sklearn {sklearn.__version__}", flush=True)
    np.savez_compressed(out / "meta.npz", ids=ids, client=client, wh_id=wh_id, revenue_le130=D["R"].sum(axis=1), keep=keep,
                        dates=np.array([str(d.date()) for d in pd.date_range(weeks[0], periods=len(weeks) + H, freq="7D")]))
    (out / "trong_so_tron.json").write_text(json.dumps(weights), encoding="utf-8")

    leak = leakage_test(v2, D)                                         # control grid rows; the hurdle uses the same rows
    (out / "leakage_test.json").write_text(json.dumps(leak, indent=1), encoding="utf-8")

    t0 = time.time()
    needed = sorted(set(range(v2.TRAIN_MIN, max(SELECT) - H + 1, v2.TRAIN_STEP)) | set(SELECT))
    for i, t in enumerate(needed, 1):
        v2.cache_origin(t, D, t + H <= len(weeks))
        if i % 10 == 0 or i == len(needed):
            print(f"features {i}/{len(needed)} origins, {time.time() - t0:.0f}s", flush=True)
    assert v2.ALL == info["dac_trung"], "feature list differs from the published model"
    (out / "label_test.json").write_text(json.dumps(label_unit_test(v2), indent=1), encoding="utf-8")

    def make_row(o):
        store = v2.init_store(o, D)
        group = base.series_state(o, D_cut)["group"]
        c2 = np.load(root / "c2" / f"o{o}.npy").astype(np.float64)
        age = np.where(D["start"] < o, o - D["start"], 0)             # E9.0 scale definition (13-week mean, else 52-week mean)
        m13, m52 = base.wmean(D["Rh"], o, 13, age), base.wmean(D["Rh"], o, 52, age)
        s_scale = np.where(m13 > 0, m13, m52)
        return store, group, c2, s_scale

    def vn1_of(store, group, c2, gbm):
        pred = blend(group, gbm, c2, store["fc"]["naive"], store["fc"]["tsb_a0.2"], weights)
        sc = base.score({0: store}, [0], lambda _: pred)
        return float(100 * (sc["wmape"] + abs(sc["bias"])))

    # Stage 1: control (single Poisson regressor) with the reproduction check before any treated fit.
    control, control_vn1 = {}, {}
    for i, o in enumerate(SELECT, 1):
        s0 = time.time()
        store, group, c2, _ = make_row(o)
        control[o] = v2.fit_predict(o, v2.ALL, cfg, N).astype(np.float32)
        control_vn1[o] = vn1_of(store, group, c2, control[o].astype(np.float64))
        print(f"control {i:02d}/29 origin {o}: full VN1 {control_vn1[o]:.2f}, {time.time() - s0:.0f}s", flush=True)
        del store
        gc.collect()
    repro = {"old_val": float(np.mean([control_vn1[o] for o in OLD_VAL])), "selection": float(np.mean([control_vn1[o] for o in SELECT]))}
    (out / "control_repro.json").write_text(json.dumps({"measured": repro, "target": CONTROL_TARGET, "per_origin": control_vn1}, indent=1), encoding="utf-8")
    print(f"control reproduction: old validation {repro['old_val']:.4f} (target 58.12), selection {repro['selection']:.4f} (target 64.05)", flush=True)
    assert all(abs(repro[k] - CONTROL_TARGET[k]) < 0.006 for k in repro), "control does not reproduce the published scores"

    # Stage 2: treated (hurdle). Only the component estimator differs.
    fits = []
    for i, o in enumerate(SELECT, 1):
        s0 = time.time()
        store, group, c2, s_scale = make_row(o)
        sidx, s_cached = np.load(Path(v2.CACHE) / f"idx_{o}.npy"), np.load(Path(v2.CACHE) / f"s_{o}.npy")
        assert np.allclose(s_scale[sidx], s_cached, rtol=1e-5), f"scale definition differs from the model scale at origin {o}"
        rec = {}
        hur, p_full, mu_full = fit_predict_hurdle(v2, o, v2.ALL, cfg, N, sk, rec)
        fits.append(rec)
        np.savez_compressed(out / "du_bao" / f"o{o}.npz", gbm_control=control[o], gbm_hurdle=hur.astype(np.float32), p_pos=p_full.astype(np.float32),
                            mu_pos=mu_full.astype(np.float32), s_scale=s_scale.astype(np.float32), c2=c2.astype(np.float32),
                            naive=store["fc"]["naive"].astype(np.float32), tsb=store["fc"]["tsb_a0.2"].astype(np.float32),
                            group=group.astype(np.uint8), actual=store["actual"].astype(np.float32), valid=store["valid"])
        v = vn1_of(store, group, c2, hur.astype(np.float32).astype(np.float64))
        print(f"treated {i:02d}/29 origin {o}: control {control_vn1[o]:.2f} -> hurdle {v:.2f}, {time.time() - s0:.0f}s, {rec}", flush=True)
        del store, hur, p_full, mu_full
        gc.collect()
    (out / "fit_meta.json").write_text(json.dumps({"sklearn": sklearn.__version__, "seed": 0, "cfg": cfg, "fits": fits}, indent=1), encoding="utf-8")
    print("DONE", flush=True)


# ------------------------------------------------------------------ report mode (local, light)
def partition(P, var, origins, scope, cols=None, week_mask_fn=None):
    """E9.0 partition of the blend absolute error (mean over origins of percent of actual revenue). Parts: not-launched (group 7),
    dormant or zero-scale (group 5, or s <= 0), modelled actual-zero, modelled lump (y >= 2 s), modelled other."""
    per = []
    for o in origins:
        d = P.data[o]
        c = list(range(H)) if cols is None else list(cols)
        if week_mask_fn is not None:
            wm = week_mask_fn(o)
            c = [j for j in c if wm[j]]
        if not c:
            continue
        f = P.pred[(var, o)][scope][:, c]
        y = d["actual"].astype(np.float64)[scope][:, c]
        v = d["valid"][scope][:, c]
        g = d["group"][scope]
        s = d["s_scale"].astype(np.float64)[scope][:, None]
        e = (f - y) * v
        act = (y * v).sum()
        if act <= 0:
            continue
        nl = (g == 7)[:, None] & v
        dm = ((g == 5) | ((g != 7) & (s[:, 0] <= 0)))[:, None] & v & ~nl
        mod = v & ~nl & ~dm
        az = mod & (y == 0)
        lump = mod & (y > 0) & (y >= 2 * s)
        oth = mod & ~az & ~lump
        row = {n: (float(np.abs(e[m]).sum() / act * 100), float(e[m].sum() / act * 100)) for n, m in zip(PART_NAMES, (nl, dm, az, lump, oth))}
        row["Total"] = (float(np.abs(e).sum() / act * 100), float(e.sum() / act * 100))
        per.append(row)
    if not per:
        return None
    res = {k: (float(np.mean([r[k][0] for r in per])), float(np.mean([r[k][1] for r in per]))) for k in per[0]}
    res["n"] = len(per)
    return res


def report(folder: Path, tables_out: Path, json_out: Path, after_key: str):
    P = Pulled(folder, after_key)
    client, wh = P.client, P.wh_id
    rev = np.bincount(client, weights=P.rev, minlength=client.max() + 1)
    top = [int(c) for c in np.argsort(-rev)[:10]]
    scopes = {"Full": np.ones(len(client), bool), "Client 0 (labels not trusted)": client == 0, "Other 45 clients": client != 0,
              "Top 10 pooled": np.isin(client, top), "Client 14": client == 14, "Client 18": client == 18,
              "Client 18 excluding WH177": (client == 18) & (wh != 177), "WH177": (client == 18) & (wh == 177),
              "Client 22": client == 22, "Client 30": client == 30}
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
        md.append(f"\n### Before and After, {sname}\n\nBefore is the control GBM (single Poisson regressor) inside the final group blend, After uses the hurdle GBM (classifier for y > 0 times Poisson regressor on y > 0). Percent.\n\n" +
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
    rows, bres = [], {}
    for sname, origins in splits.items():
        for scope in ("Full", "Other 45 clients", "Client 14", "Client 18 excluding WH177", "Client 30"):
            for b_, cols in BUCKETS.items():
                b, a = P.agg("control", origins, scopes[scope], cols), P.agg("after", origins, scopes[scope], cols)
                bres[f"{sname}|{scope}|{b_}"] = {"before": b, "after": a}
                rows.append([sname.split(" (")[0], scope, b_, f2(b["bias"]), f2(a["bias"]), f2(b["mae"]), f2(a["mae"]), f2(b["vn1"]), f2(a["vn1"]), d2(b["vn1"], a["vn1"])])
    res["buckets"] = bres
    md.append("\n### By horizon bucket\n\nSlice VN1 (MAE + |bias| of the slice, averaged over origins) is only comparable between slices.\n\n" +
              md_table(["Split", "Scope", "Bucket", "bias B", "bias A", "MAE B", "MAE A", "VN1 B", "VN1 A", "delta"], rows))

    # ---- zero-actual / lump / cold-start error shares (E9.0 partition)
    shares, rows_s, rows_b = {}, [], []
    for sname, origins in splits.items():
        for scope in ("Full", "Other 45 clients", "Client 14", "Client 30", "Client 18 excluding WH177"):
            pb, pa = partition(P, "control", origins, scopes[scope]), partition(P, "after", origins, scopes[scope])
            shares[f"{sname}|{scope}"] = {"before": pb, "after": pa}
            row = [sname.split(" (")[0], scope]
            for n in ("modelled actual-zero", "modelled lump", "not-launched"):
                row += [f"{100 * pb[n][0] / pb['Total'][0]:.1f}%", f"{100 * pa[n][0] / pa['Total'][0]:.1f}%"]
            row += [f"{pb['modelled actual-zero'][0]:.2f}", f"{pa['modelled actual-zero'][0]:.2f}", f"{pb['modelled actual-zero'][1]:+.2f}", f"{pa['modelled actual-zero'][1]:+.2f}"]
            rows_s.append(row)
    res["error_shares"] = shares
    md.append("\n### Error shares by cell type (E9.0 definition)\n\nShare of blend absolute error (mean over origins of the part in percent of actual revenue, over the mean total), then the modelled actual-zero contribution in pp of actual revenue (MAE part and signed bias part). Not-launched cells are not touched by the GBM; they are a stability check.\n\n" +
              md_table(["Split", "Scope", "Actual-zero B", "A", "Lump B", "A", "Not-launched B", "A", "Zero MAE pp B", "A", "Zero bias pp B", "A"], rows_s))
    for b_, cols in BUCKETS.items():
        for sname, origins in splits.items():
            pb, pa = partition(P, "control", origins, scopes["Full"], cols), partition(P, "after", origins, scopes["Full"], cols)
            rows_b.append([b_, sname.split(" (")[0]] + [f"{100 * pb[n][0] / pb['Total'][0]:.1f}% / {100 * pa[n][0] / pa['Total'][0]:.1f}%" for n in ("modelled actual-zero", "modelled lump", "not-launched")])
    md.append("\n### Error shares by horizon bucket (Full, Before / After)\n\n" + md_table(["Bucket", "Split", "Actual-zero", "Lump", "Not-launched"], rows_b))

    # ---- occurrence calibration (selection, modelled cells with a forecast row)
    cal = {}
    for sname, origins in splits.items():
        pr, ac, n = 0.0, 0.0, 0
        for o in origins:
            d = P.data[o]
            m = d["valid"] & (d["group"][:, None] != 7) & (d["group"][:, None] != 5) & (d["s_scale"][:, None] > 0)
            pr += float(d["p_pos"][m].astype(np.float64).sum())
            ac += float((d["actual"][m] > 0).sum())
            n += int(m.sum())
        cal[sname] = {"mean_p": pr / n, "realised_positive_share": ac / n, "cells": n}
    res["occurrence_calibration"] = cal
    md.append("\n### Occurrence calibration (modelled valid cells)\n\n" + md_table(["Split", "Cells", "Mean predicted P(y > 0)", "Realised share y > 0"],
              [[k, v["cells"], f"{v['mean_p']:.4f}", f"{v['realised_positive_share']:.4f}"] for k, v in cal.items()]))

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
            for scope in ("Full", "Client 14", "Client 18 excluding WH177", "Client 30"):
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

    def delta(origins, scope, key):
        return P.agg("after", origins, scopes[scope])[key] - P.agg("control", origins, scopes[scope])[key]
    g1s, g1o = delta(SELECT, "Full", "vn1"), delta(OLD_VAL, "Full", "vn1")
    g3s, g3o = delta(SELECT, "Other 45 clients", "vn1"), delta(OLD_VAL, "Other 45 clients", "vn1")
    g6s, g6o = delta(SELECT, "Full", "mae"), delta(OLD_VAL, "Full", "mae")
    no21 = tuple(o for o in SELECT if o >= 78)
    no22 = tuple(o for o in SELECT if o <= 76)
    g4a, g4b = delta(no21, "Full", "vn1"), delta(no22, "Full", "vn1")
    zb, za = shares["selection (29 origins)|Full"]["before"], shares["selection (29 origins)|Full"]["after"]
    zshare_b, zshare_a = zb["modelled actual-zero"][0] / zb["Total"][0], za["modelled actual-zero"][0] / za["Total"][0]
    passes = {"G1 full VN1 improves by at least 0.10 pp on selection": g1s <= -0.10, "G1 full VN1 improves by at least 0.10 pp on old validation": g1o <= -0.10,
              "G2 full VN1 on selection not worse (tolerance 0.005 pp)": g1s <= 0.005,
              "G3 other 45 clients not worse by more than 0.10 pp (selection)": g3s <= 0.10,
              "G3 other 45 clients not worse by more than 0.10 pp (old validation)": g3o <= 0.10,
              "G4 improvement of at least 0.10 pp without the 2021 origins (66 to 76 removed)": g4a <= -0.10,
              "G4 improvement of at least 0.10 pp without the 2022 origins (78 to 118 removed)": g4b <= -0.10,
              "G5 not applicable (not a calendar factor)": True,
              "G6 full MAE on selection does not worsen (tolerance 0.005 pp)": g6s <= 0.005}
    mech_ok = zshare_a < zshare_b
    all_pass = all(passes.values())
    rows = [[k, "pass" if v else "fail"] for k, v in passes.items()]
    rows.append([f"Mechanism: modelled actual-zero share of absolute error falls on selection, Full ({100 * zshare_b:.2f}% to {100 * zshare_a:.2f}%)", "pass" if mech_ok else "fail"])
    verdict = "did not help (kill criterion: gate failure)" if not all_pass else ("did not help (kill criterion: zero-actual error share did not fall)" if not mech_ok else "helped (all gated checks and the mechanism check pass)")
    res["gate"] = {"checks": passes, "mechanism_zero_share": {"before": zshare_b, "after": zshare_a, "falls": mech_ok}, "all_pass": all_pass, "verdict": verdict,
                   "deltas": {"g1_sel": g1s, "g1_old": g1o, "g3_sel": g3s, "g3_old": g3o, "g4_without_2021": g4a, "g4_without_2022": g4b, "g6_mae_sel": g6s, "mae_old": g6o}}
    md.append("\n### Pre-registered gate\n\n" + md_table(["Check", "Result"], rows) +
              f"\n\nDeltas (After minus Before, pp): full VN1 {g1s:+.2f} (selection), {g1o:+.2f} (old validation); full MAE {g6s:+.2f} (selection), {g6o:+.2f} (old validation); other 45 clients {g3s:+.2f} / {g3o:+.2f}; without 2021 origins {g4a:+.2f}; without 2022 origins {g4b:+.2f}.\n\nAll gated checks pass: {'yes' if all_pass else 'no'}. Mechanism check passes: {'yes' if mech_ok else 'no'}.\n\nVerdict: {verdict}.")
    tables_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Tái lập bản đối chứng: kiểm tra cũ {ctrl['old_val']:.4f}, chọn mốc {ctrl['selection']:.4f}")
    print(f"Toàn bộ VN1: {g1s:+.2f} (chọn mốc), {g1o:+.2f} (kiểm tra cũ); MAE toàn bộ {g6s:+.2f} (chọn mốc); 45 client khác {g3s:+.2f}/{g3o:+.2f}; bỏ 2021 {g4a:+.2f}; bỏ 2022 {g4b:+.2f}")
    print(f"Tỷ trọng sai số ô thực tế bằng 0 (chọn mốc, toàn bộ): {100 * zshare_b:.2f}% -> {100 * zshare_a:.2f}%")
    print("Kết luận:", verdict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "report"])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--pulled", type=Path)
    ap.add_argument("--tables-out", type=Path)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--after-key", default=AFTER_KEY)
    a = ap.parse_args()
    if a.mode == "train":
        a.out.mkdir(parents=True, exist_ok=True)
        train(a.root, a.out)
    else:
        report(a.pulled, a.tables_out, a.json_out, a.after_key)


if __name__ == "__main__":
    main()
