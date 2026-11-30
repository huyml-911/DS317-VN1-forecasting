"""E9.8-POP Client 18 population route (train-side only: 29 selection origins and the 4 old validation origins, target weeks <= 130).

Modes.
  selftest (local, light): synthetic checks of the row selection, the client filter, the construction asserts and the report code.
         .venv/Scripts/python.exe -I scripts/e9_8_client18_branch.py selftest
  train  (Kaggle CPU): E9.1-on control GBM per origin (recomputed), plus a Client 18 only GBM per origin; saves forecasts.
         python e9_8_client18_branch.py train --root <bundle dir> --out <output dir>
  report (local, light): scores the saved forecasts and writes English markdown tables and a JSON file.
         .venv/Scripts/python.exe -I scripts/e9_8_client18_branch.py report --pulled <dir> --tables-out <md> --json-out <json>

Single changed factor: the training population of the GBM that produces the Client 18 GBM component.
Control: one GBM per origin fitted on the E9.1-on training sample (all clients).
Treated: a second GBM per origin fitted on exactly the rows of that same sample (same uniform draws, same cap fraction) whose series
belongs to Client 18; its predictions replace the control GBM component for Client 18 series only. Everything else is unchanged.
Pre-registration: reports/2026-11-30_e9_8_e12_branch_designs.md (section 2).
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
from e9_1_fresh_rows import (BUCKETS, H, OLD_VAL, SELECT, Pulled, blend, d2, f2, leakage_test, load_module,  # noqa: E402
                             make_training_set_fresh, md_table)

CONTROL_TARGET = {"old_val": 57.23, "selection": 62.91}      # E9.1-on control (full VN1), the reproduction gate of this pair
PUBLISHED_BASELINE = {"old_val": 58.12, "selection": 64.05}  # published group blend, reference only
TOL = 0.006
TARGET_CLIENT = 18
WH177 = 177
SEL_2021 = tuple(o for o in SELECT if o <= 76)
SEL_2022 = tuple(o for o in SELECT if o >= 78)
POP_KEY = "gbm_pop"


# ------------------------------------------------------------------ row selection (same draws as the E9.1 row rule)
def e91_keeps(v2, o, seed):
    """Return ([(t, kept row positions)], cap fraction) of the E9.1-on training sample at forecast origin o.
    The code mirrors e9_1_fresh_rows.make_training_set_fresh draw for draw (same RNG, same order, same cap)."""
    rng = np.random.default_rng(seed + o)
    ts = list(range(v2.TRAIN_MIN, o, v2.TRAIN_STEP))
    hidx = v2.ALL.index("h")
    masks = []
    for t in ts:
        hcol = np.load(os.path.join(v2.CACHE, f"X_{t}.npy"), mmap_mode="r")[:, hidx]
        m = np.asarray(hcol) <= (o - t)
        if t <= o - H:
            assert m.all()
        masks.append(m)
    frac = min(1.0, v2.MAX_ROWS / sum(int(m.sum()) for m in masks))
    keeps = []
    for t, m in zip(ts, masks):
        keeps.append((t, np.flatnonzero((rng.random(m.size) < frac) & m) if frac < 1 else np.flatnonzero(m)))
    return keeps, frac


def load_rows(v2, keeps):
    Xs, ys, ws = [], [], []
    for t, keep in keeps:
        Xs.append(np.load(os.path.join(v2.CACHE, f"X_{t}.npy"), mmap_mode="r")[keep])
        ys.append(np.load(os.path.join(v2.CACHE, f"y_{t}.npy"), mmap_mode="r")[keep])
        ws.append(np.repeat(np.load(os.path.join(v2.CACHE, f"s_{t}.npy")), H)[keep])
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws)


def filter_client(v2, keeps, is_target):
    """Keep only the rows whose series belongs to the target client. Row r of origin t belongs to series idx_t[r // H].
    Only the static client id is used, so no label or future value enters the filter."""
    out = []
    for t, keep in keeps:
        idx = np.load(os.path.join(v2.CACHE, f"idx_{t}.npy"))
        out.append((t, keep[is_target[idx[keep // H]]]))
    return out


def assert_subset(sub, full):
    """Every treated row position must be a control row position of the same origin."""
    for (t, a), (t2, b) in zip(sub, full):
        assert t == t2
        assert np.isin(a, b).all(), f"treated rows not a subset of control rows at grid origin {t}"


def fit_client_only(v2, o, cfg, keeps_c18, code18, is_target, out_control):
    """Fit the Client 18 only GBM (global feature set, same hyper-parameters) and return a copy of out_control
    whose Client 18 series carry the treated predictions."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    X, y, w = load_rows(v2, keeps_c18)
    cl = v2.ALL.index("client")
    assert len(y) > 0 and (X[:, cl] == code18).all(), "treated rows must all belong to Client 18"
    cat = [v2.ALL.index(c) for c in ("group", "client")]
    weight = w ** cfg["p"]
    model = HistGradientBoostingRegressor(loss=cfg["loss"], max_iter=cfg["iters"], learning_rate=cfg["lr"], max_leaf_nodes=cfg["leaves"],
                                          min_samples_leaf=cfg["min_leaf"], l2_regularization=1.0, categorical_features=cat, random_state=v2.SEED)
    model.fit(X, np.clip(y, 0, 30), sample_weight=weight / weight.mean())
    n_rows = len(y)
    del X, y, w
    Xo = np.load(os.path.join(v2.CACHE, f"X_{o}.npy"))
    idx, s = np.load(os.path.join(v2.CACHE, f"idx_{o}.npy")), np.load(os.path.join(v2.CACHE, f"s_{o}.npy"))
    sel = is_target[idx]                                           # positions j in idx that are Client 18 series
    rows = (np.flatnonzero(sel)[:, None] * H + np.arange(H)[None, :]).ravel()
    assert (Xo[rows, cl] == code18).all()
    pred = np.clip(model.predict(Xo[rows]), 0, None).reshape(-1, H) * s[sel][:, None]
    out = out_control.copy()
    out[idx[sel]] = pred
    return out, n_rows


def assert_identical_outside(control_blend, treated_blend, is_target):
    """Final blend forecasts of every series outside the target client must be byte-identical to the control."""
    a, b = np.ascontiguousarray(control_blend[~is_target]), np.ascontiguousarray(treated_blend[~is_target])
    assert a.tobytes() == b.tobytes(), "a series outside Client 18 changed"


# ------------------------------------------------------------------ train mode (Kaggle)
def client_vn1(pred, store, scope):
    m = store["valid"] & scope[:, None]
    a = float(store["actual"][m].sum())
    e = pred - store["actual"].astype(np.float64)
    return float(100 * (np.abs(e[m]).sum() / a + abs(e[m].sum() / a)))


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
    is18 = client == TARGET_CLIENT
    codes = np.unique(D["client"][is18])
    assert is18.sum() > 0 and len(codes) == 1, codes             # the feature column holds a factorized client code
    code18 = float(codes[0])
    assert not (D["client"][~is18] == code18).any()
    print(f"E9.8-POP: {N} series, {int(is18.sum())} Client 18 series (feature code {code18:.0f}), seed 0, sklearn {sklearn.__version__}", flush=True)
    np.savez_compressed(out / "meta.npz", ids=ids, client=client, wh_id=wh_id, revenue_le130=D["R"].sum(axis=1), keep=keep,
                        dates=np.array([str(d.date()) for d in pd.date_range(weeks[0], periods=len(weeks) + H, freq="7D")]))
    (out / "trong_so_tron.json").write_text(json.dumps(weights), encoding="utf-8")

    leak = leakage_test(v2, D)
    (out / "leakage_test.json").write_text(json.dumps(leak, indent=1), encoding="utf-8")

    t0 = time.time()
    needed = sorted(set(range(v2.TRAIN_MIN, max(SELECT), v2.TRAIN_STEP)) | set(SELECT))
    for i, t in enumerate(needed, 1):
        v2.cache_origin(t, D, t + H <= len(weeks))
        if i % 10 == 0 or i == len(needed):
            print(f"features {i}/{len(needed)} origins, {time.time() - t0:.0f}s", flush=True)
    assert v2.ALL == info["dac_trung"] and len(v2.ALL) == 54, len(v2.ALL)

    # Leakage unit test on the treated matrix: static client filter, every kept row has its label observed before the origin.
    hidx = v2.ALL.index("h")
    treated_leak = {}
    for o in (66, 100, 118):
        keeps, _ = e91_keeps(v2, o, 0)
        sub = filter_client(v2, keeps, is18)
        assert_subset(sub, keeps)
        n = 0
        for t, k in sub:
            Xt = np.load(os.path.join(v2.CACHE, f"X_{t}.npy"), mmap_mode="r")
            h = np.asarray(Xt[:, hidx])[k]
            assert (t + h - 1 <= o - 1).all(), (o, t)
            assert (np.asarray(Xt[:, v2.ALL.index("client")])[k] == code18).all(), (o, t)      # row to series mapping is correct
            full_keep = dict(keeps)[t]
            n_code = int((np.asarray(Xt[:, v2.ALL.index("client")])[full_keep] == code18).sum())
            assert n_code == len(k), (o, t, n_code, len(k))                                  # the filter misses no Client 18 row
            n += len(k)
        treated_leak[o] = {"treated_rows": n}
        print(f"treated-matrix label-date check origin {o}: {n} Client 18 rows, all labels observed before the origin", flush=True)
    (out / "leakage_test_treated.json").write_text(json.dumps(treated_leak, indent=1), encoding="utf-8")

    fresh_ts = make_training_set_fresh(v2)
    v2.training_set = fresh_ts                                    # the E9.1-on pipeline is the control

    def make_row(o):
        store = v2.init_store(o, D)
        group = base.series_state(o, D_cut)["group"]
        c2 = np.load(root / "c2" / f"o{o}.npy").astype(np.float64)
        return store, group, c2

    # Stage 1: control (E9.1-on) for all selection origins, with the reproduction gate before any treated fit.
    full = np.ones(N, bool)
    control, control_vn1 = {}, {}
    for i, o in enumerate(SELECT, 1):
        s0 = time.time()
        store, group, c2 = make_row(o)
        if o in (66, 100, 118):                                   # the draw-for-draw selector equals the E9.1 training set exactly
            keeps, _ = e91_keeps(v2, o, 0)
            X1, y1, w1 = load_rows(v2, keeps)
            X0, y0, w0 = fresh_ts(o, 0)
            assert np.array_equal(X1, X0, equal_nan=True) and np.array_equal(y1, y0) and np.array_equal(w1, w0), o
            del X1, y1, w1, X0, y0, w0
        control[o] = v2.fit_predict(o, v2.ALL, cfg, N).astype(np.float32)
        pred = blend(group, control[o].astype(np.float64), c2, store["fc"]["naive"], store["fc"]["tsb_a0.2"], weights)
        control_vn1[o] = client_vn1(pred, store, full)
        print(f"control {i:02d}/29 origin {o}: full VN1 {control_vn1[o]:.2f}, {time.time() - s0:.0f}s", flush=True)
        del store
        gc.collect()
    repro = {"old_val": float(np.mean([control_vn1[o] for o in OLD_VAL])), "selection": float(np.mean([control_vn1[o] for o in SELECT]))}
    (out / "control_repro.json").write_text(json.dumps({"measured": repro, "target": CONTROL_TARGET, "published_baseline": PUBLISHED_BASELINE,
                                                         "per_origin": control_vn1}, indent=1), encoding="utf-8")
    print(f"control reproduction: old validation {repro['old_val']:.4f} (target 57.23, published baseline 58.12), "
          f"selection {repro['selection']:.4f} (target 62.91, published baseline 64.05)", flush=True)
    assert all(abs(repro[k] - CONTROL_TARGET[k]) < TOL for k in repro), "control does not reproduce the E9.1-on scores"

    # Stage 2: treated (Client 18 only GBM replaces the control GBM component for Client 18 series).
    for i, o in enumerate(SELECT, 1):
        s0 = time.time()
        store, group, c2 = make_row(o)
        keeps, _ = e91_keeps(v2, o, 0)
        sub = filter_client(v2, keeps, is18)
        assert_subset(sub, keeps)
        pop, n_rows = fit_client_only(v2, o, cfg, sub, code18, is18, control[o])
        naive, tsb = store["fc"]["naive"], store["fc"]["tsb_a0.2"]
        b_ctrl = blend(group, control[o].astype(np.float64), c2, naive, tsb, weights)
        b_pop = blend(group, pop.astype(np.float64), c2, naive, tsb, weights)
        assert_identical_outside(b_ctrl, b_pop, is18)
        np.savez_compressed(out / "du_bao" / f"o{o}.npz", gbm_control=control[o], gbm_pop=pop.astype(np.float32), c2=c2.astype(np.float32),
                            naive=naive.astype(np.float32), tsb=tsb.astype(np.float32), group=group.astype(np.uint8),
                            actual=store["actual"].astype(np.float32), valid=store["valid"])
        print(f"treated {i:02d}/29 origin {o}: Client 18 VN1 {client_vn1(b_ctrl, store, is18):.2f} -> {client_vn1(b_pop, store, is18):.2f}; "
              f"full {control_vn1[o]:.2f} -> {client_vn1(b_pop, store, full):.2f}; Client 18 fit rows {n_rows}; byte-identical outside Client 18 OK; "
              f"{time.time() - s0:.0f}s", flush=True)
        del store, pop
        gc.collect()
    print("DONE", flush=True)


# ------------------------------------------------------------------ report mode (local, light)
def build_scopes(client, wh, rev):
    top = [int(c) for c in np.argsort(-rev)[:10]]
    c18 = client == TARGET_CLIENT
    return top, {"Full VN1": np.ones(len(client), bool), "Client 18": c18, "WH177 (Client 18)": c18 & (wh == WH177),
                 "Client 18 excluding WH177": c18 & (wh != WH177), "Other 45 clients (all except Client 0)": client != 0,
                 "Top 10 pooled": np.isin(client, top), "Client 14": client == 14, "Client 22": client == 22, "Client 30": client == 30}


def report(folder: Path, tables_out: Path, json_out: Path):
    P = Pulled(folder, POP_KEY)
    client, wh = P.client, P.wh_id
    rev = np.bincount(client, weights=P.rev, minlength=client.max() + 1)
    top, scopes = build_scopes(client, wh, rev)
    is18 = scopes["Client 18"]
    splits = {"old validation (4 origins)": OLD_VAL, "selection (29 origins)": SELECT}
    res, md = {}, []

    ctrl = {k: P.agg("control", o_, scopes["Full VN1"])["vn1"] for k, o_ in (("old_val", OLD_VAL), ("selection", SELECT))}
    res["control_repro"] = ctrl
    repro_ok = all(abs(ctrl[k] - CONTROL_TARGET[k]) < TOL for k in ctrl)
    md.append("### Control reproduction\n\n" + md_table(["Split", "Published baseline (reference)", "E9.1-on target", "Recomputed control (same kernel)"],
              [["Full VN1, old validation", "58.12", "57.23", f"{ctrl['old_val']:.4f}"], ["Full VN1, selection", "64.05", "62.91", f"{ctrl['selection']:.4f}"]])
              + f"\n\nReproduction within {TOL}: {'yes' if repro_ok else 'NO (run invalid)'}.")

    # G3a: byte-identical forecasts outside Client 18 (re-checked from the saved arrays)
    same = True
    for o in SELECT:
        same &= np.ascontiguousarray(P.pred[("control", o)][~is18]).tobytes() == np.ascontiguousarray(P.pred[("after", o)][~is18]).tobytes()
    res["g3a_byte_identical_outside_client18"] = bool(same)

    for sname, origins in splits.items():
        rows = []
        for scope, mask in scopes.items():
            b, a = P.agg("control", origins, mask), P.agg("after", origins, mask)
            res[f"{sname}|{scope}"] = {"before": b, "after": a}
            for metric, key in (("VN1", "vn1"), ("MAE", "mae"), ("Bias", "bias")):
                rows.append([f"{scope} {metric}", f2(b[key]), f2(a[key]), d2(b[key], a[key])])
        md.append(f"\n### Before and After, {sname}\n\nBefore is the E9.1-on control GBM inside the final group blend, After replaces the Client 18 GBM component by the Client 18 only GBM (percent).\n\n"
                  + md_table(["Metric", "Before", "After", "After minus Before"], rows))

    rows = []
    for c in top:
        m = client == c
        row = [f"Client {c}", f"{100 * rev[c] / rev.sum():.1f}%"]
        for origins in (OLD_VAL, SELECT):
            b, a = P.agg("control", origins, m), P.agg("after", origins, m)
            if b is None:
                row += ["n/a"] * 3
                continue
            row += [f2(b["vn1"]), f2(a["vn1"]), d2(b["vn1"], a["vn1"])]
        rows.append(row)
    md.append("\n### Top 10 contributors by revenue share (weeks up to 130)\n\n"
              + md_table(["Client", "Share", "Old val VN1 B", "A", "delta", "Sel VN1 B", "A", "delta"], rows))

    rows, bres = [], {}
    for sname, origins in splits.items():
        for scope in ("Client 18", "WH177 (Client 18)", "Client 18 excluding WH177", "Full VN1"):
            for b_, cols in BUCKETS.items():
                b, a = P.agg("control", origins, scopes[scope], cols), P.agg("after", origins, scopes[scope], cols)
                bres[f"{sname}|{scope}|{b_}"] = {"before": b, "after": a}
                rows.append([sname.split(" (")[0], scope, b_, f2(b["bias"]), f2(a["bias"]), f2(b["mae"]), f2(a["mae"]), f2(b["vn1"]), f2(a["vn1"]), d2(b["vn1"], a["vn1"])])
    res["buckets"] = bres
    md.append("\n### By horizon bucket\n\nSlice VN1 (MAE + |bias| of the slice, averaged over origins) is only comparable between slices.\n\n"
              + md_table(["Split", "Scope", "Bucket", "bias B", "bias A", "MAE B", "MAE A", "VN1 B", "VN1 A", "delta"], rows))

    qdelta = {}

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
            for scope in ("Client 18", "WH177 (Client 18)", "Client 18 excluding WH177", "Full VN1"):
                b, a = P.agg("control", os_, scopes[scope], None, wm), P.agg("after", os_, scopes[scope], None, wm)
                if b is None:
                    continue
                flag = " (fewer than 3 origins)" if len(os_) < 3 else ""
                rows.append([f"{y}Q{q}", scope, f"{len(os_)}{flag}", partial, f2(b["mae"]), f2(a["mae"]), f2(b["bias"]), f2(a["bias"]), f2(b["vn1"]), f2(a["vn1"]), d2(b["vn1"], a["vn1"])])
                res[f"quarter|{label}|{y}Q{q}|{scope}"] = {"n": len(os_), "partial": partial, "before": b, "after": a}
                if scope == "Client 18":
                    qdelta[(label, f"{y}Q{q}")] = (len(os_), a["vn1"] - b["vn1"], partial)
        return md_table(["Target quarter", "Scope", "Origins", "Partial-horizon origins", "MAE B", "MAE A", "bias B", "bias A", "VN1 B", "VN1 A", "delta"], rows)
    md.append("\n### Quarterly (selection)\n\nWeekly errors are aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE + |quarterly bias|, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.\n\n" + quarter_table(SELECT, "selection"))
    md.append("\n### Quarterly (old validation)\n\nAll quarters have fewer than 3 origins; reported only.\n\n" + quarter_table(OLD_VAL, "oldval"))

    rows = []
    wins = {}
    for sname, origins in splits.items():
        diffs = []
        for o in origins:
            b, a = P.stats("control", o, is18), P.stats("after", o, is18)
            if b is not None:
                diffs.append((a[0] + abs(a[1])) - (b[0] + abs(b[1])))
        wins[sname] = {"improved": int(sum(d < 0 for d in diffs)), "origins": len(diffs), "mean_delta": float(np.mean(diffs))}
        rows.append([sname, wins[sname]["improved"], len(diffs), f"{wins[sname]['mean_delta']:+.2f}"])
    res["origin_wins_client18"] = wins
    md.append("\n### Origin-level paired outcomes (Client 18 VN1)\n\n" + md_table(["Split", "Origins improved", "Origins scored", "Mean delta VN1"], rows))

    # ---- gate (fixed in the pre-registration, section 2.3)
    def vn1d(origins, scope):
        return P.agg("after", origins, scopes[scope])["vn1"] - P.agg("control", origins, scopes[scope])["vn1"]
    g1s, g1o = vn1d(SELECT, "Client 18"), vn1d(OLD_VAL, "Client 18")
    g2 = vn1d(SELECT, "Full VN1")
    g3s, g3o = vn1d(SELECT, "Other 45 clients (all except Client 0)"), vn1d(OLD_VAL, "Other 45 clients (all except Client 0)")
    g4a, g4b = vn1d(SEL_2022, "Client 18"), vn1d(SEL_2021, "Client 18")          # without 2021 origins, without 2022 origins
    sign_viol = {k[1]: v[1] for k, v in qdelta.items() if k[0] == "selection" and v[0] >= 3 and v[1] > 5.0}
    bb, ba = P.agg("control", SELECT, is18), P.agg("after", SELECT, is18)
    mech = {"Client 18 |bias| falls on selection": abs(ba["bias"]) < abs(bb["bias"]),
            "Client 18 VN1 falls in 2021Q4": qdelta.get(("selection", "2021Q4"), (0, 1.0, 0))[1] < 0,
            "Client 18 VN1 falls in 2022Q4": qdelta.get(("selection", "2022Q4"), (0, 1.0, 0))[1] < 0}
    mid_year = {q: qdelta[("selection", q)][1] for q in ("2022Q2", "2022Q3") if ("selection", q) in qdelta and qdelta[("selection", q)][1] > 3.0}
    passes = {"G1 Client 18 VN1 improves by at least 0.10 pp on selection": g1s <= -0.10,
              "G1 Client 18 VN1 improves by at least 0.10 pp on old validation": g1o <= -0.10,
              "G2 full VN1 on selection not worse (tolerance 0.005 pp)": g2 <= 0.005,
              "G3a forecasts of the 45 other clients byte-identical to control": bool(same),
              "G3b other 45 clients not worse by more than 0.10 pp (selection)": g3s <= 0.10,
              "G3b other 45 clients not worse by more than 0.10 pp (old validation)": g3o <= 0.10,
              "G4 Client 18 improves by at least 0.10 pp on selection without the 2021 origins (66 to 76 removed)": g4a <= -0.10,
              "G4 Client 18 improves by at least 0.10 pp on selection without the 2022 origins (78 to 118 removed)": g4b <= -0.10,
              "Quarterly sign rule: no selection quarter with at least 3 origins worsens Client 18 VN1 by more than 5 pp": not sign_viol}
    mech_ok = all(mech.values())
    all_pass = all(passes.values())
    kills = {"Reproduction gate missed": not repro_ok, "Any gate failure": not all_pass,
             "2022Q2 or 2022Q3 Client 18 VN1 worsens by more than 3 pp on selection": bool(mid_year), "Mechanism check fails": not mech_ok}
    rows = [[k, "pass" if v else "fail"] for k, v in passes.items()]
    rows += [[f"Mechanism (not gated): {k}", "pass" if v else "fail"] for k, v in mech.items()]
    res["gate"] = {"checks": passes, "mechanism": mech, "mechanism_ok": mech_ok, "all_pass": all_pass, "kill": kills,
                   "deltas": {"g1_sel": g1s, "g1_old": g1o, "g2_full_sel": g2, "g3b_sel": g3s, "g3b_old": g3o, "g4_without_2021": g4a, "g4_without_2022": g4b,
                              "sign_violations": sign_viol, "mid_year_worsening": mid_year}}
    verdict = "helped on the train side" if (all_pass and not any(kills.values())) else "did not help, rejected at the train-side gate (holdout deliberately not scored)"
    md.append("\n### Pre-registered gate checklist\n\n" + md_table(["Check", "Result"], rows)
              + f"\n\nDeltas (After minus Before, pp): Client 18 {g1s:+.2f} (selection), {g1o:+.2f} (old validation); full VN1 selection {g2:+.3f}; other 45 clients {g3s:+.2f} / {g3o:+.2f}; "
                f"Client 18 without 2021 origins {g4a:+.2f}; without 2022 origins {g4b:+.2f}."
              + "\n\n" + md_table(["Kill criterion", "Triggered"], [[k, "yes" if v else "no"] for k, v in kills.items()])
              + f"\n\nAll gated checks pass: {'yes' if all_pass else 'no'}. Mechanism check passes: {'yes' if mech_ok else 'no'}.\n\nVerdict: {verdict}.")
    res["verdict"] = verdict
    tables_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Tái lập bản đối chứng: kiểm tra cũ {ctrl['old_val']:.4f}, chọn mốc {ctrl['selection']:.4f}")
    print(f"Client 18 VN1: {g1s:+.2f} (chọn mốc), {g1o:+.2f} (kiểm tra cũ); toàn bộ chọn mốc {g2:+.3f}; 45 client khác {g3s:+.2f}/{g3o:+.2f}")
    print(f"Bỏ 2021: {g4a:+.2f}; bỏ 2022: {g4b:+.2f}; quý vi phạm quy tắc dấu: {sign_viol or 'không'}")
    print("Cơ chế:", mech)
    print("Điều kiện cổng đạt hết:", "có" if all_pass else "không", "| Kết luận:", verdict)


# ------------------------------------------------------------------ self test (synthetic, local)
def selftest():
    """Synthetic cache with NaN feature columns. Row identity is encoded in y so ages and series can be read back."""
    from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: F401  (fail early if unavailable)
    n_series, code18, n_feat = 6, 3.0, 5
    client_of = np.array([0, 18, 18, 7, 18, 9])
    is18 = client_of == 18
    ALL = ["group", "client", "nanf", "f1", "h"] if n_feat == 5 else None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        rng = np.random.default_rng(1)
        for max_rows in (10 ** 9, 500):                              # no cap, then a binding cap
            v2 = SimpleNamespace(TRAIN_MIN=30, TRAIN_STEP=3, MAX_ROWS=max_rows, CACHE=tmp, ALL=ALL, SEED=0)
            o = None
            for t in range(30, 119):
                idx = np.array([j for j in range(n_series) if not (j == 5 and t < 60)])     # series 5 appears late
                hh = np.tile(np.arange(1, H + 1), len(idx)).astype(np.float32)
                code = np.repeat(np.where(is18[idx], code18, 1.0), H).astype(np.float32)
                X = np.stack([np.zeros_like(hh), code, np.where(rng.random(hh.size) < 0.5, np.nan, rng.normal(size=hh.size)).astype(np.float32), rng.normal(size=hh.size).astype(np.float32), hh], axis=1)
                y = (np.repeat(idx, H) * 1e5 + t * 100 + hh).astype(np.float32)
                np.save(os.path.join(tmp, f"X_{t}.npy"), X)
                np.save(os.path.join(tmp, f"y_{t}.npy"), y)
                np.save(os.path.join(tmp, f"s_{t}.npy"), np.ones(len(idx)))
                np.save(os.path.join(tmp, f"idx_{t}.npy"), idx)
            fresh_ts = make_training_set_fresh(v2)
            for o in (66, 68, 100, 118):
                keeps, frac = e91_keeps(v2, o, 0)
                # (1) the selector equals the E9.1 training set exactly
                X1, y1, w1 = load_rows(v2, keeps)
                X0, y0, w0 = fresh_ts(o, 0)
                assert np.array_equal(X1, X0, equal_nan=True) and np.array_equal(y1, y0) and np.array_equal(w1, w0), (o, max_rows)
                # (2) the treated rows are the Client 18 rows of the control sample, nothing else
                sub = filter_client(v2, keeps, is18)
                assert_subset(sub, keeps)
                Xc, yc, _ = load_rows(v2, sub)
                assert len(yc) > 0 and (Xc[:, 1] == code18).all()
                series_of = (yc // 1e5).astype(int)
                assert is18[series_of].all()
                expected = int(sum(int((client_of[(y_ // 1e5).astype(int)] == 18).sum()) for y_ in
                                   [np.load(os.path.join(tmp, f"y_{t}.npy"))[k] for t, k in keeps]))
                assert expected == len(yc), (expected, len(yc))
                # (3) every treated label is observed before the origin
                t_of, h_of = ((yc % 1e5) // 100).astype(int), (yc % 100).astype(int)
                assert (t_of + h_of - 1 <= o - 1).all()
                # (4) cross-check: the factorized code column marks exactly the Client 18 rows
                for t, k in keeps:
                    Xt = np.load(os.path.join(tmp, f"X_{t}.npy"))[k]
                    idx = np.load(os.path.join(tmp, f"idx_{t}.npy"))
                    assert ((Xt[:, 1] == code18) == is18[idx[k // H]]).all()
            # (5) end-to-end fit on the synthetic origin 118 plus construction asserts
            o = 118
            keeps, _ = e91_keeps(v2, o, 0)
            sub = filter_client(v2, keeps, is18)
            cfg = {"loss": "poisson", "iters": 5, "lr": 0.07, "leaves": 7, "min_leaf": 5, "p": 0.5}
            out_control = np.full((n_series, H), 2.0)
            pop, n_rows = fit_client_only(v2, o, cfg, sub, code18, is18, out_control)
            assert pop.shape == out_control.shape and n_rows > 0
            assert np.array_equal(pop[~is18], out_control[~is18]) and not np.array_equal(pop[is18], out_control[is18])
            assert np.isfinite(pop).all() and (pop >= 0).all()
            weights = {"chung": {"gbm": 0.5, "C2": 0.3, "naive": 0.1, "tsb_a0.2": 0.1},
                       "theo_nhom": {n: {"gbm": 0.5, "C2": 0.3, "naive": 0.1, "tsb_a0.2": 0.1} for n in ("smooth", "erratic", "intermittent", "lumpy", "new")}}
            grp = np.arange(n_series) % 5
            c2, nv, ts_ = (rng.uniform(1, 3, (n_series, H)) for _ in range(3))
            bc, bp = blend(grp, out_control, c2, nv, ts_, weights), blend(grp, pop, c2, nv, ts_, weights)
            assert_identical_outside(bc, bp, is18)
            bad = bp.copy()
            bad[np.flatnonzero(~is18)[0], 0] += 1e-9                  # sensitivity: a one-cell change outside Client 18 must be caught
            try:
                assert_identical_outside(bc, bad, is18)
                raise RuntimeError("byte-identity assert is insensitive")
            except AssertionError:
                pass
            print(f"selftest cap {max_rows}: selector, client filter, subset, label dates, fit and byte-identity asserts OK ({n_rows} treated rows)", flush=True)

        # (6) the report code runs end to end on a synthetic pulled folder
        n = 40
        client = np.array([0] * 8 + [18] * 12 + [14] * 8 + [22] * 6 + [30] * 6)
        wh = np.array([5] * 8 + [177] * 6 + [9] * 6 + [1] * 20)
        pulled = Path(tmp) / "pulled"
        (pulled / "du_bao").mkdir(parents=True)
        dates = np.array([str(d.date()) for d in pd.date_range("2020-01-06", periods=131 + H, freq="7D")])
        np.savez_compressed(pulled / "meta.npz", ids=np.arange(n), client=client, wh_id=wh, revenue_le130=rng.uniform(1, 100, n), dates=dates)
        (pulled / "trong_so_tron.json").write_text(json.dumps(weights), encoding="utf-8")
        for o in SELECT:
            ctrl = rng.uniform(0, 5, (n, H))
            pop = ctrl.copy()
            pop[client == 18] *= rng.uniform(0.9, 1.3)
            np.savez_compressed(pulled / "du_bao" / f"o{o}.npz", gbm_control=ctrl.astype(np.float32), gbm_pop=pop.astype(np.float32),
                                c2=rng.uniform(0, 5, (n, H)).astype(np.float32), naive=rng.uniform(0, 5, (n, H)).astype(np.float32),
                                tsb=rng.uniform(0, 5, (n, H)).astype(np.float32), group=(np.arange(n) % 5).astype(np.uint8),
                                actual=rng.uniform(0, 5, (n, H)).astype(np.float32), valid=rng.random((n, H)) > 0.1)
        report(pulled, Path(tmp) / "t.md", Path(tmp) / "r.json")
        text = (Path(tmp) / "t.md").read_text(encoding="utf-8")
        for needle in ("Client 18 excluding WH177", "Quarterly sign rule", "Verdict:", "fewer than 3 origins", "Kill criterion"):
            assert needle in text, needle
        assert json.loads((Path(tmp) / "r.json").read_text())["g3a_byte_identical_outside_client18"] is True
        print("selftest report: tables and gate checklist generated on synthetic forecasts", flush=True)
    print("SELFTEST OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "report", "selftest"])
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
