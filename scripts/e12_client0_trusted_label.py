"""E12-TL trusted-label route for Client 0 (train-side only: 29 selection origins and the 4 old validation origins, target weeks <= 130).

Modes.
  selftest (local, light): synthetic checks of the boundary rule, the row dropping, the construction asserts and the report code.
         .venv/Scripts/python.exe -I scripts/e12_client0_trusted_label.py selftest
  train  (Kaggle CPU): E9.1-on control GBM per origin (recomputed), plus a GBM fitted without the flat-period Client 0 rows; saves forecasts.
         python e12_client0_trusted_label.py train --root <bundle dir> --out <output dir>
  report (local, light): scores the saved forecasts and writes English markdown tables and a JSON file.
         .venv/Scripts/python.exe -I scripts/e12_client0_trusted_label.py report --pulled <dir> --tables-out <md> --json-out <json>

Single changed factor: the training rows of the GBM that produces the Client 0 GBM component.
Control: one GBM per origin fitted on the E9.1-on training sample (all clients, flat-period Client 0 rows included).
Treated: a second GBM per origin fitted on exactly that sample minus the Client 0 rows whose target week t + h - 1 is below the causal
boundary B_o; its predictions replace the control GBM component for Client 0 series only. Everything else is unchanged.
Pre-registration: reports/2026-11-30_e9_8_e12_branch_designs.md (section 3 and the execution notes of section 7).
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
from e9_8_client18_branch import assert_subset, client_vn1, e91_keeps, load_rows  # noqa: E402

CONTROL_TARGET = {"old_val": 57.23, "selection": 62.91}      # E9.1-on control (full VN1), the reproduction gate of this pair
PUBLISHED_BASELINE = {"old_val": 58.12, "selection": 64.05}  # published group blend, reference only
TOL = 0.006
TARGET_CLIENT = 0
MIN_SERIES = 50          # artifact week: at least this many Client 0 series selling (repository cleaner value, not tuned)
SHARE_NUM = 1            # artifact week: positive cells that are exact multiples of 7 at least 1/2 of the selling cells
SHARE_DEN = 2
E40_BOUNDARY = 112       # E4.0 boundary from weeks up to 130; used only for labels in tables and the consistency assert
E12_KEY = "gbm_e12"
STABLE_RANGE = (0.5, 2.0)
LATE_ORIGINS = tuple(o for o in SELECT if o >= 113)


# ------------------------------------------------------------------ causal boundary (reads weeks below o only)
def artifact_flags(sales0, upto):
    """Boolean vector over weeks 0..upto-1: at least MIN_SERIES selling series and at least half of the selling cells are multiples of 7."""
    x = np.asarray(sales0)[:, :upto]
    pos = x > 0
    n_sale = pos.sum(axis=0)
    mult = (pos & (x % 7 == 0)).sum(axis=0)
    return (n_sale >= MIN_SERIES) & (SHARE_DEN * mult >= SHARE_NUM * n_sale)


def boundary(sales0, o):
    """B_o = 1 + last artifact week among weeks below o, 0 if none."""
    a = np.flatnonzero(artifact_flags(sales0, o))
    return int(a[-1]) + 1 if len(a) else 0


# ------------------------------------------------------------------ row selection
def row_info(v2, t, keep):
    """Series position, horizon and target week of the kept rows of training origin t."""
    idx = np.load(os.path.join(v2.CACHE, f"idx_{t}.npy"))
    hcol = np.asarray(np.load(os.path.join(v2.CACHE, f"X_{t}.npy"), mmap_mode="r")[:, v2.ALL.index("h")])[keep].astype(np.int64)
    return idx[keep // H], hcol, t + hcol - 1


def drop_flat_client0(v2, keeps, is0, B):
    """Remove the Client 0 rows whose target week is below B. Only the static client id, h and t enter the rule.
    Returns the kept row positions, the number of Client 0 rows in the control sample and the number dropped."""
    out, n_c0, n_drop = [], 0, 0
    for t, keep in keeps:
        ser, _, tw = row_info(v2, t, keep)
        c0 = is0[ser]
        drop = c0 & (tw < B)
        out.append((t, keep[~drop]))
        n_c0 += int(c0.sum())
        n_drop += int(drop.sum())
    return out, n_c0, n_drop


def assert_dropped_equals_flagged(v2, keeps, is0, B, F):
    """On weeks up to 130 the dropped Client 0 rows must be exactly the rows whose target cell is flagged is_flat_period."""
    n = 0
    for t, keep in keeps:
        ser, _, tw = row_info(v2, t, keep)
        c0 = is0[ser]
        flagged = F[ser[c0], tw[c0]]
        assert np.array_equal(flagged, tw[c0] < B), f"dropped set differs from the flagged flat cells at grid origin {t}"
        n += int(c0.sum())
    return n


def assert_identical_outside(control_blend, treated_blend, is_target):
    a, b = np.ascontiguousarray(control_blend[~is_target]), np.ascontiguousarray(treated_blend[~is_target])
    assert a.tobytes() == b.tobytes(), "a series outside Client 0 changed"


def fit_treated(v2, o, cfg, keeps_t, is0, out_control):
    """Fit the GBM on the reduced sample (global feature set, same hyper-parameters) and return a copy of out_control
    whose Client 0 series carry the treated predictions."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    X, y, w = load_rows(v2, keeps_t)
    assert len(y) > 0
    cat = [v2.ALL.index(c) for c in ("group", "client")]
    weight = w ** cfg["p"]
    model = HistGradientBoostingRegressor(loss=cfg["loss"], max_iter=cfg["iters"], learning_rate=cfg["lr"], max_leaf_nodes=cfg["leaves"],
                                          min_samples_leaf=cfg["min_leaf"], l2_regularization=1.0, categorical_features=cat, random_state=v2.SEED)
    model.fit(X, np.clip(y, 0, 30), sample_weight=weight / weight.mean())
    n_rows = len(y)
    del X, y, w
    Xo = np.load(os.path.join(v2.CACHE, f"X_{o}.npy"))
    idx, s = np.load(os.path.join(v2.CACHE, f"idx_{o}.npy")), np.load(os.path.join(v2.CACHE, f"s_{o}.npy"))
    sel = is0[idx]
    rows = (np.flatnonzero(sel)[:, None] * H + np.arange(H)[None, :]).ravel()
    pred = np.clip(model.predict(Xo[rows]), 0, None).reshape(-1, H) * s[sel][:, None]
    out = out_control.copy()
    out[idx[sel]] = pred
    return out, n_rows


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
    is0 = client == TARGET_CLIENT
    codes = np.unique(D["client"][is0])
    assert is0.sum() > 0 and len(codes) == 1 and not (D["client"][~is0] == codes[0]).any(), codes
    print(f"E12-TL: {N} series, {int(is0.sum())} Client 0 series (feature code {codes[0]}), seed 0, sklearn {sklearn.__version__}", flush=True)
    np.savez_compressed(out / "meta.npz", ids=ids, client=client, wh_id=wh_id, revenue_le130=D["R"].sum(axis=1), keep=keep,
                        dates=np.array([str(d.date()) for d in pd.date_range(weeks[0], periods=len(weeks) + H, freq="7D")]))
    (out / "trong_so_tron.json").write_text(json.dumps(weights), encoding="utf-8")
    sales0 = np.asarray(D["Qh"])[is0]

    leak = leakage_test(v2, D)                                    # E9.1 control matrix unchanged under future randomisation
    (out / "leakage_test.json").write_text(json.dumps(leak, indent=1), encoding="utf-8")

    t0 = time.time()
    needed = sorted(set(range(v2.TRAIN_MIN, max(SELECT), v2.TRAIN_STEP)) | set(SELECT))
    for i, t in enumerate(needed, 1):
        v2.cache_origin(t, D, t + H <= len(weeks))
        if i % 10 == 0 or i == len(needed):
            print(f"features {i}/{len(needed)} origins, {time.time() - t0:.0f}s", flush=True)
    assert v2.ALL == info["dac_trung"] and len(v2.ALL) == 54, len(v2.ALL)

    # Leakage tests of the boundary rule and of the treated matrix at origins 66, 100 and 118.
    leak12 = {}
    for o in (66, 100, 118):
        rng = np.random.default_rng(777 + o)
        Dm_q = np.array(D["Qh"], dtype=np.float64, copy=True)
        Dm_q[:, o:] = rng.uniform(0.0, 500.0, size=Dm_q[:, o:].shape)
        B, B_future = boundary(sales0, o), boundary(Dm_q[is0], o)
        assert B == B_future, (o, B, B_future)
        keeps, _ = e91_keeps(v2, o, 0)
        a, _, _ = drop_flat_client0(v2, keeps, is0, B)
        b, _, _ = drop_flat_client0(v2, keeps, is0, B_future)
        assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))
        sens = None
        if o == 118:                                              # sensitivity: changing week 111 (an artifact week) must change B_o
            Dm_s = sales0.copy()
            Dm_s[:, 111] = rng.uniform(0.0, 500.0, size=Dm_s.shape[0])
            sens = boundary(Dm_s, o)
            assert sens != B, "the boundary test is insensitive"
        leak12[o] = {"B_o": B, "B_o_after_future_randomisation": B_future, "B_o_after_randomising_week_111": sens}
        print(f"boundary leakage test origin {o}: B_o {B} unchanged by randomising weeks >= {o}; treated row sets identical"
              + (f"; sensitivity (week 111 randomised) gives B_o {sens}" if sens is not None else ""), flush=True)
    (out / "leakage_test_e12.json").write_text(json.dumps(leak12, indent=1), encoding="utf-8")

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

    # Stage 2: treated (Client 0 GBM component fitted without the flat-period Client 0 rows).
    diag = {}
    for i, o in enumerate(SELECT, 1):
        s0 = time.time()
        store, group, c2 = make_row(o)
        B = boundary(sales0, o)
        keeps, _ = e91_keeps(v2, o, 0)
        sub, n_c0, n_drop = drop_flat_client0(v2, keeps, is0, B)
        assert_subset(sub, keeps)
        if o in LATE_ORIGINS:
            n_chk = assert_dropped_equals_flagged(v2, keeps, is0, B, D["F"])
            assert B == E40_BOUNDARY, (o, B)
            print(f"  origin {o}: B_o {B} equals the E4.0 boundary; dropped set equals the flagged flat cells ({n_chk} Client 0 rows checked)", flush=True)
        for t, k in sub:                                          # every kept Client 0 row has its target week at or after B_o
            ser, _, tw = row_info(v2, t, k)
            assert (tw[is0[ser]] >= B).all()
        n_ctrl = int(sum(len(k) for _, k in keeps))
        n_tr = int(sum(len(k) for _, k in sub))
        assert n_ctrl - n_tr == n_drop
        e12, n_rows = fit_treated(v2, o, cfg, sub, is0, control[o])
        assert n_rows == n_tr
        naive, tsb = store["fc"]["naive"], store["fc"]["tsb_a0.2"]
        b_ctrl = blend(group, control[o].astype(np.float64), c2, naive, tsb, weights)
        b_e12 = blend(group, e12.astype(np.float64), c2, naive, tsb, weights)
        assert_identical_outside(b_ctrl, b_e12, is0)
        assert np.array_equal(control[o][~is0], e12[~is0])        # GBM component outside Client 0 is the control array itself
        g_c, g_t = float(control[o][is0].sum()), float(e12[is0].sum())
        bl_c, bl_t = float(b_ctrl[is0].sum()), float(b_e12[is0].sum())
        diag[o] = {"B_o": B, "control_rows": n_ctrl, "client0_rows_in_control": n_c0, "dropped_rows": n_drop, "treated_rows": n_tr,
                   "gbm_client0_total_control": g_c, "gbm_client0_total_treated": g_t, "ratio_gbm_component": g_t / g_c if g_c > 0 else None,
                   "blend_client0_total_control": bl_c, "blend_client0_total_treated": bl_t, "ratio_blend": bl_t / bl_c if bl_c > 0 else None}
        np.savez_compressed(out / "du_bao" / f"o{o}.npz", gbm_control=control[o], gbm_e12=e12.astype(np.float32), c2=c2.astype(np.float32),
                            naive=naive.astype(np.float32), tsb=tsb.astype(np.float32), group=group.astype(np.uint8),
                            actual=store["actual"].astype(np.float32), valid=store["valid"])
        (out / "diag.json").write_text(json.dumps(diag, indent=1), encoding="utf-8")
        print(f"treated {i:02d}/29 origin {o}: B_o {B}, Client 0 rows {n_c0} of {n_ctrl}, dropped {n_drop}; Client 0 GBM total ratio "
              f"{diag[o]['ratio_gbm_component']}; Client 0 VN1 {client_vn1(b_ctrl, store, is0):.2f} -> {client_vn1(b_e12, store, is0):.2f}; "
              f"full {control_vn1[o]:.2f} -> {client_vn1(b_e12, store, full):.2f}; byte-identical outside Client 0 OK; {time.time() - s0:.0f}s", flush=True)
        del store, e12
        gc.collect()
    print("DONE", flush=True)


# ------------------------------------------------------------------ report mode (local, light)
def build_scopes(client, wh, rev):
    return {"Full VN1": np.ones(len(client), bool), "Other 45 clients (all except Client 0)": client != 0, "Client 0": client == 0}


def fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


def report(folder: Path, tables_out: Path, json_out: Path):
    P = Pulled(folder, E12_KEY)
    client, wh = P.client, P.wh_id
    rev = np.bincount(client, weights=P.rev, minlength=client.max() + 1)
    scopes = build_scopes(client, wh, rev)
    is0, other = scopes["Client 0"], scopes["Other 45 clients (all except Client 0)"]
    splits = {"old validation (4 origins)": OLD_VAL, "selection (29 origins)": SELECT}
    diag = {int(k): v for k, v in json.loads((folder / "diag.json").read_text(encoding="utf-8")).items()}
    res, md = {}, []

    ctrl = {k: P.agg("control", o_, scopes["Full VN1"])["vn1"] for k, o_ in (("old_val", OLD_VAL), ("selection", SELECT))}
    res["control_repro"] = ctrl
    repro_ok = all(abs(ctrl[k] - CONTROL_TARGET[k]) < TOL for k in ctrl)
    md.append("### Control reproduction\n\n" + md_table(["Split", "Published baseline (reference)", "E9.1-on target", "Recomputed control (same kernel)"],
              [["Full VN1, old validation", "58.12", "57.23", f"{ctrl['old_val']:.4f}"], ["Full VN1, selection", "64.05", "62.91", f"{ctrl['selection']:.4f}"]])
              + f"\n\nReproduction within {TOL}: {'yes' if repro_ok else 'NO (run invalid)'}.")

    same = True
    for o in SELECT:
        same &= np.ascontiguousarray(P.pred[("control", o)][~is0]).tobytes() == np.ascontiguousarray(P.pred[("after", o)][~is0]).tobytes()
    res["byte_identical_outside_client0"] = bool(same)

    c0_origins = {s: [o for o in origins if P.stats("control", o, is0) is not None] for s, origins in splits.items()}
    res["client0_scored_origins"] = {s: list(map(int, v)) for s, v in c0_origins.items()}
    for sname, origins in splits.items():
        rows = []
        blocks = [("Full VN1", origins, scopes["Full VN1"]), ("Other 45 clients", origins, other),
                  (f"Client 0 (descriptive, {len(c0_origins[sname])} origins with a scored target, weeks 112 to 130 only)", c0_origins[sname], is0),
                  (f"Full VN1 on the same {len(c0_origins[sname])} origins", c0_origins[sname], scopes["Full VN1"])]
        for label, os_, mask in blocks:
            b, a = (P.agg("control", os_, mask), P.agg("after", os_, mask)) if os_ else (None, None)
            res[f"{sname}|{label}"] = {"before": b, "after": a}
            for metric, key in (("VN1", "vn1"), ("MAE", "mae"), ("Bias", "bias")):
                rows.append([f"{label} {metric}", f2(b[key]) if b else "n/a", f2(a[key]) if a else "n/a", d2(b[key], a[key]) if b else "n/a"])
        md.append(f"\n### Before and After, {sname}\n\nBefore is the E9.1-on control GBM inside the final group blend, After replaces the Client 0 GBM component by the GBM fitted without the flat-period Client 0 rows (percent).\n"
                  "Client 0 numbers are descriptive only: its labels are not trusted before week 112 and the scoring mask removes every flat cell.\n\n" + md_table(["Metric", "Before", "After", "After minus Before"], rows))

    rows = []
    for o in SELECT:
        d = diag[o]
        cb, ca = P.stats("control", o, is0), P.stats("after", o, is0)
        fb, fa = P.stats("control", o, scopes["Full VN1"]), P.stats("after", o, scopes["Full VN1"])
        clean_weeks = int(min(max(o + H - E40_BOUNDARY, 0), H))
        rows.append([o, "yes" if o in OLD_VAL else "", d["B_o"], clean_weeks, d["control_rows"], d["client0_rows_in_control"], d["dropped_rows"],
                     f"{100 * d['client0_rows_in_control'] / d['control_rows']:.2f}%", fmt(d["ratio_gbm_component"]), fmt(d["ratio_blend"]),
                     f2(cb[0] + abs(cb[1])) if cb else "n/a", f2(ca[0] + abs(ca[1])) if ca else "n/a", f2(fb[0] + abs(fb[1])), f2(fa[0] + abs(fa[1]))])
    res["per_origin"] = {str(o): diag[o] for o in SELECT}
    md.append("\n### Per-origin diagnostics (label-free columns first)\n\nClean target weeks are those at or above the E4.0 boundary 112. Ratio is After over Before of the Client 0 forecast total (GBM component, then final blend).\n\n"
              + md_table(["Origin", "Old val", "B_o", "Clean target weeks", "Control fit rows", "Client 0 rows in control", "Dropped Client 0 rows", "Client 0 share of control rows",
                          "GBM total ratio", "Blend total ratio", "Client 0 VN1 B", "A", "Full VN1 B", "A"], rows))

    rows, bres = [], {}
    for sname, origins in splits.items():
        for scope in ("Full VN1", "Other 45 clients (all except Client 0)", "Client 0"):
            for b_, cols in BUCKETS.items():
                b, a = P.agg("control", origins, scopes[scope], cols), P.agg("after", origins, scopes[scope], cols)
                bres[f"{sname}|{scope}|{b_}"] = {"before": b, "after": a}
                if b is None:
                    continue
                rows.append([sname.split(" (")[0], scope, b_, f2(b["bias"]), f2(a["bias"]), f2(b["mae"]), f2(a["mae"]), f2(b["vn1"]), f2(a["vn1"]), d2(b["vn1"], a["vn1"])])
    res["buckets"] = bres
    md.append("\n### By horizon bucket\n\nSlice VN1 (MAE + |bias| of the slice, averaged over origins) is only comparable between slices.\n\n"
              + md_table(["Split", "Scope", "Bucket", "bias B", "bias A", "MAE B", "MAE A", "VN1 B", "VN1 A", "delta"], rows))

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
            for scope in ("Full VN1", "Other 45 clients (all except Client 0)", "Client 0"):
                b, a = P.agg("control", os_, scopes[scope], None, wm), P.agg("after", os_, scopes[scope], None, wm)
                if b is None:
                    continue
                flag = " (fewer than 3 origins)" if b["n"] < 3 else ""
                rows.append([f"{y}Q{q}", scope, f"{b['n']}{flag}", partial, f2(b["mae"]), f2(a["mae"]), f2(b["bias"]), f2(a["bias"]), f2(b["vn1"]), f2(a["vn1"]), d2(b["vn1"], a["vn1"])])
                res[f"quarter|{label}|{y}Q{q}|{scope}"] = {"n": b["n"], "partial": partial, "before": b, "after": a}
        return md_table(["Target quarter", "Scope", "Contributing origins", "Partial-horizon origins (all origins touching the quarter)", "MAE B", "MAE A", "bias B", "bias A", "VN1 B", "VN1 A", "delta"], rows)
    md.append("\n### Quarterly (selection)\n\nWeekly errors are aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE + |quarterly bias|, then averaged over the contributing origins "
              "(origins with a positive scored actual in that quarter). Partial means the origin horizon crosses a quarter boundary.\n\n" + quarter_table(SELECT, "selection"))
    md.append("\n### Quarterly (old validation)\n\n" + quarter_table(OLD_VAL, "oldval"))

    rows, wins = [], {}
    for sname, origins in splits.items():
        for label, mask in (("Full VN1", scopes["Full VN1"]), ("Client 0 (descriptive)", is0)):
            diffs = []
            for o in origins:
                b, a = P.stats("control", o, mask), P.stats("after", o, mask)
                if b is not None:
                    diffs.append((a[0] + abs(a[1])) - (b[0] + abs(b[1])))
            wins[f"{sname}|{label}"] = {"improved": int(sum(d < 0 for d in diffs)), "origins": len(diffs), "mean_delta": float(np.mean(diffs)) if diffs else None}
            rows.append([sname, label, wins[f"{sname}|{label}"]["improved"], len(diffs), f"{np.mean(diffs):+.2f}" if diffs else "n/a"])
    res["origin_wins"] = wins
    md.append("\n### Origin-level paired outcomes\n\n" + md_table(["Split", "Scope", "Origins improved", "Origins scored", "Mean delta VN1"], rows))

    # ---- label-free train-side stop criteria (design section 3.5 and execution notes)
    ratios = {o: diag[o]["ratio_gbm_component"] for o in LATE_ORIGINS}
    med = float(np.median([r for r in ratios.values() if r is not None] or [np.inf]))
    unstable = {o: r for o, r in ratios.items() if r is None or not (STABLE_RANGE[0] <= r <= STABLE_RANGE[1])}
    d45 = {"selection": P.agg("after", SELECT, other)["vn1"] - P.agg("control", SELECT, other)["vn1"],
           "old_val": P.agg("after", OLD_VAL, other)["vn1"] - P.agg("control", OLD_VAL, other)["vn1"]}

    def read_json(name):
        p = folder / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    leak_c, leak_e = read_json("leakage_test.json"), read_json("leakage_test_e12.json")
    checks = {"Reproduction gate: control reproduces 57.23 and 62.91 within 0.006": repro_ok,
              "Construction asserts and leakage tests passed (kernel reached DONE with all 29 treated origins saved, leakage files present)": bool(leak_c and leak_e and len(diag) == len(SELECT)),
              "Forecasts of the 45 other clients byte-identical to control (re-checked from the saved arrays)": bool(same),
              "Mechanism: median over selection origins 113 to 118 of the Client 0 GBM-total ratio After/Before is below 1.0": med < 1.0,
              "Stability: ratio inside [0.5, 2.0] at every selection origin from 113 on": not unstable,
              "No worsening of the 45 other clients on either protocol (After minus Before at most 0)": all(v <= 1e-9 for v in d45.values())}
    kills = {k: not v for k, v in checks.items()}
    closed = any(kills.values())
    verdict = ("closed before holdout scoring (a label-free kill criterion fired); not complete" if closed else
               "no label-free kill criterion fired; E12-TL may proceed to the one-time exploratory stage-F scoring (outside the headline gate)")
    res["stop_criteria"] = {"checks": checks, "median_ratio_origins_113_118": med, "ratios_from_113": ratios, "unstable": unstable, "other45_delta": d45, "verdict": verdict}
    rows = [[k, "pass" if v else "FAIL"] for k, v in checks.items()]
    rows.append(["E12.0 clause (multiples-of-7 signature does not mark artifact labels)", "not triggered (E12.0 verdict was inconclusive, not a rejection)"])
    allr = [[o, fmt(diag[o]["ratio_gbm_component"]), fmt(diag[o]["ratio_blend"])] for o in SELECT]
    md.append("\n### Train-side stop criteria (label-free)\n\n" + md_table(["Check", "Result"], rows)
              + f"\n\nMedian GBM-total ratio at origins 113, 115, 117, 118: {med:.3f}. Other 45 clients After minus Before full-scope VN1: {d45['selection']:+.4f} (selection), {d45['old_val']:+.4f} (old validation).\n\n"
              + md_table(["Origin", "Client 0 GBM-total ratio", "Client 0 blend-total ratio"], allr)
              + f"\n\nVerdict: {verdict}.\n\nCaveat: on selection the E9.1-on Client 0 bias and the other-45 bias have opposite signs, so lowering the Client 0 level can raise the pooled |bias| of full VN1 even when Client 0 improves.")
    tables_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Tái lập bản đối chứng: kiểm tra cũ {ctrl['old_val']:.4f}, chọn mốc {ctrl['selection']:.4f}")
    print(f"45 client khác không đổi (byte-identical): {'có' if same else 'KHÔNG'}; chênh VN1 {d45['selection']:+.4f}/{d45['old_val']:+.4f}")
    print(f"Tỷ lệ tổng dự báo GBM của Client 0 (sau/trước) tại các mốc 113-118: trung vị {med:.3f}; ngoài [0.5, 2.0]: {unstable or 'không'}")
    for k, v in checks.items():
        print(("ĐẠT  " if v else "TRƯỢT ") + k)
    print("Kết luận:", verdict)


# ------------------------------------------------------------------ self test (synthetic, local)
def selftest():
    """Synthetic cache with NaN feature columns. Row identity is encoded in y so series, age and horizon can be read back."""
    from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: F401  (fail early if unavailable)
    # (1) boundary rule
    rng = np.random.default_rng(3)
    n0, W = 60, 40
    s = np.zeros((n0, W))
    s[:, :20] = 7 * rng.integers(1, 4, size=(n0, 20))                # artifact weeks 0..19
    s[:, 20:] = rng.integers(1, 20, size=(n0, 20)) * 1.0
    s[:, 20:][s[:, 20:] % 7 == 0] += 1                               # clean weeks contain no multiple of 7
    assert boundary(s, 30) == 20 and boundary(s, 10) == 10 and boundary(s, 20) == 20 and boundary(s, 21) == 20
    assert boundary(np.where(s > 0, 1.0, 0.0), 30) == 0              # no multiples of 7 anywhere: no artifact week
    few = s.copy()
    few[:, 5] = 0
    few[:49, 5] = 7                                                  # 49 selling series: below the 50 series minimum
    assert not artifact_flags(few, 30)[5] and artifact_flags(s, 30)[5]
    half = s.copy()
    half[:, 25] = 0
    half[:30, 25] = 7
    half[30:, 25] = 3                                                # exactly half of the selling cells are multiples of 7: counts
    assert artifact_flags(half, 30)[25]
    half[29, 25] = 3                                                 # slightly below half: does not count
    assert not artifact_flags(half, 30)[25]
    fut = s.copy()
    fut[:, 30:] = rng.uniform(0, 500, size=(n0, 10))
    assert boundary(fut, 30) == boundary(s, 30)                      # weeks at or after o never matter
    sens = s.copy()
    sens[:, 19] = rng.uniform(0, 500, size=n0)
    assert boundary(sens, 30) != boundary(s, 30)                     # sensitivity: the last artifact week matters
    print("selftest boundary rule: causal, sensitive, thresholds at 50 series and one half OK", flush=True)

    n_series, n_feat = 6, 5
    client_of = np.array([0, 18, 0, 7, 18, 0])
    code_of = np.array([0.0, 1.0, 0.0, 2.0, 1.0, 0.0])              # factorized client code, Client 0 is code 0
    is0 = client_of == 0
    ALL = ["group", "client", "nanf", "f1", "h"]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for max_rows in (10 ** 9, 500):                              # no cap, then a binding cap
            v2 = SimpleNamespace(TRAIN_MIN=30, TRAIN_STEP=3, MAX_ROWS=max_rows, CACHE=tmp, ALL=ALL, SEED=0)
            for t in range(30, 119):
                idx = np.array([j for j in range(n_series) if not (j == 5 and t < 60)])     # series 5 appears late
                hh = np.tile(np.arange(1, H + 1), len(idx)).astype(np.float32)
                code = np.repeat(code_of[idx], H).astype(np.float32)
                X = np.stack([np.zeros_like(hh), code, np.where(rng.random(hh.size) < 0.5, np.nan, rng.normal(size=hh.size)).astype(np.float32),
                              rng.normal(size=hh.size).astype(np.float32), hh], axis=1)
                y = (np.repeat(idx, H) * 1e5 + t * 100 + hh).astype(np.float32)
                np.save(os.path.join(tmp, f"X_{t}.npy"), X)
                np.save(os.path.join(tmp, f"y_{t}.npy"), y)
                np.save(os.path.join(tmp, f"s_{t}.npy"), np.ones(len(idx)))
                np.save(os.path.join(tmp, f"idx_{t}.npy"), idx)
            fresh_ts = make_training_set_fresh(v2)
            F = np.zeros((n_series, 131), bool)
            F[is0, :112] = True                                      # Client 0 flagged flat cells up to week 111
            for o in (66, 68, 100, 118):
                keeps, _ = e91_keeps(v2, o, 0)
                X1, y1, w1 = load_rows(v2, keeps)
                X0, y0, w0 = fresh_ts(o, 0)
                assert np.array_equal(X1, X0, equal_nan=True) and np.array_equal(y1, y0) and np.array_equal(w1, w0), (o, max_rows)
                for B in (0, 50, 112):
                    sub, n_c0, n_drop = drop_flat_client0(v2, keeps, is0, B)
                    assert_subset(sub, keeps)
                    Xs, ys, _ = load_rows(v2, sub)
                    ser, t_of, h_of = (ys // 1e5).astype(int), ((ys % 1e5) // 100).astype(int), (ys % 100).astype(int)
                    tw = t_of + h_of - 1
                    assert not (is0[ser] & (tw < B)).any()                                   # no flat Client 0 row survives
                    assert (tw <= o - 1).all()                                               # labels observed before the origin
                    assert len(ys) == sum(len(k) for _, k in keeps) - n_drop
                    # rows of other clients are untouched, row for row
                    other_ctrl = np.concatenate([np.load(os.path.join(tmp, f"y_{t}.npy"))[k] for t, k in keeps])
                    other_ctrl = other_ctrl[~is0[(other_ctrl // 1e5).astype(int)]]
                    assert np.array_equal(np.sort(ys[~is0[ser]]), np.sort(other_ctrl))
                    assert n_c0 >= n_drop and (B != 0 or n_drop == 0)
                    if B == 112:                                                             # at B = 112 every Client 0 row of these origins is flat
                        assert not is0[ser].any() or o > 112
                if o <= 112:
                    sub, n_c0, n_drop = drop_flat_client0(v2, keeps, is0, 112)
                    assert n_c0 == n_drop and n_c0 > 0               # no Client 0 rows remain: the client code is unseen at fit time
                if o == 118:
                    try:                                              # sensitivity: a wrong boundary must be caught by the flagged-cell assert
                        assert_dropped_equals_flagged(v2, keeps, is0, 100, F)
                        raise RuntimeError("flagged-cell assert is insensitive")
                    except AssertionError:
                        pass
                assert assert_dropped_equals_flagged(v2, keeps, is0, 112, F) > 0
            # (end-to-end) fit with and without Client 0 rows, including a Client 0 code unseen at fit time
            cfg = {"loss": "poisson", "iters": 5, "lr": 0.07, "leaves": 7, "min_leaf": 5, "p": 0.5}
            out_control = np.full((n_series, H), 2.0)
            np.save(os.path.join(tmp, "X_118.npy"), np.load(os.path.join(tmp, "X_118.npy")))   # origin 118 features double as the prediction matrix
            for o_, B in ((118, 112), (118, 118), (118, 0)):
                keeps, _ = e91_keeps(v2, o_, 0)
                sub, n_c0, n_drop = drop_flat_client0(v2, keeps, is0, B)
                e12, n_rows = fit_treated(v2, o_, cfg, sub, is0, out_control)
                assert e12.shape == out_control.shape and n_rows > 0
                assert np.array_equal(e12[~is0], out_control[~is0]) and not np.array_equal(e12[is0], out_control[is0])
                assert np.isfinite(e12).all() and (e12 >= 0).all()
                if B == 118:
                    assert n_c0 == n_drop                               # unseen Client 0 code: scikit-learn routes it as missing
            weights = {"chung": {"gbm": 0.5, "C2": 0.3, "naive": 0.1, "tsb_a0.2": 0.1},
                       "theo_nhom": {n: {"gbm": 0.5, "C2": 0.3, "naive": 0.1, "tsb_a0.2": 0.1} for n in ("smooth", "erratic", "intermittent", "lumpy", "new")}}
            grp = np.arange(n_series) % 5
            c2, nv, ts_ = (rng.uniform(1, 3, (n_series, H)) for _ in range(3))
            bc, bp = blend(grp, out_control, c2, nv, ts_, weights), blend(grp, e12, c2, nv, ts_, weights)
            assert_identical_outside(bc, bp, is0)
            bad = bp.copy()
            bad[np.flatnonzero(~is0)[0], 0] += 1e-9                  # sensitivity: a one-cell change outside Client 0 must be caught
            try:
                assert_identical_outside(bc, bad, is0)
                raise RuntimeError("byte-identity assert is insensitive")
            except AssertionError:
                pass
            print(f"selftest cap {max_rows}: selector, row dropping, subset, label dates, flagged-cell assert, fits (seen and unseen client code) and byte-identity OK", flush=True)

        # (report) the report code runs end to end on a synthetic pulled folder
        n = 60
        client = np.array([0] * 20 + [18] * 12 + [14] * 8 + [22] * 10 + [30] * 10)
        wh = np.array([5] * 20 + [177] * 6 + [9] * 6 + [1] * 28)
        pulled = Path(tmp) / "pulled"
        (pulled / "du_bao").mkdir(parents=True)
        dates = np.array([str(d.date()) for d in pd.date_range("2020-07-06", periods=131 + H, freq="7D")])
        np.savez_compressed(pulled / "meta.npz", ids=np.arange(n), client=client, wh_id=wh, revenue_le130=rng.uniform(1, 100, n), dates=dates)
        (pulled / "trong_so_tron.json").write_text(json.dumps(weights), encoding="utf-8")
        diag = {}
        for o in SELECT:
            ctrl = rng.uniform(0, 5, (n, H))
            e12 = ctrl.copy()
            e12[client == 0] *= 0.8
            valid = rng.random((n, H)) > 0.1
            actual = rng.uniform(0, 5, (n, H))
            clean = np.arange(o, o + H) >= E40_BOUNDARY
            actual[client == 0] *= clean[None, :]                    # Client 0 has no scored actual in flat target weeks
            np.savez_compressed(pulled / "du_bao" / f"o{o}.npz", gbm_control=ctrl.astype(np.float32), gbm_e12=e12.astype(np.float32),
                                c2=rng.uniform(0, 5, (n, H)).astype(np.float32), naive=rng.uniform(0, 5, (n, H)).astype(np.float32),
                                tsb=rng.uniform(0, 5, (n, H)).astype(np.float32), group=(np.arange(n) % 5).astype(np.uint8),
                                actual=actual.astype(np.float32), valid=valid)
            diag[o] = {"B_o": min(o, 112), "control_rows": 1000, "client0_rows_in_control": 300, "dropped_rows": 250, "treated_rows": 750,
                       "gbm_client0_total_control": 10.0, "gbm_client0_total_treated": 8.0, "ratio_gbm_component": 0.8,
                       "blend_client0_total_control": 12.0, "blend_client0_total_treated": 10.0, "ratio_blend": 10 / 12}
        (pulled / "diag.json").write_text(json.dumps(diag), encoding="utf-8")
        (pulled / "leakage_test.json").write_text("{}", encoding="utf-8")
        (pulled / "leakage_test_e12.json").write_text("{}", encoding="utf-8")
        report(pulled, Path(tmp) / "t.md", Path(tmp) / "r.json")
        text = (Path(tmp) / "t.md").read_text(encoding="utf-8")
        for needle in ("Train-side stop criteria", "Verdict:", "fewer than 3 origins", "Per-origin diagnostics", "Origin-level paired", "Quarterly (selection)"):
            assert needle in text, needle
        r = json.loads((Path(tmp) / "r.json").read_text())
        assert r["byte_identical_outside_client0"] is True and r["stop_criteria"]["median_ratio_origins_113_118"] == 0.8
        # a ratio outside the stable range must fire a kill criterion
        diag[115]["ratio_gbm_component"] = 2.5
        (pulled / "diag.json").write_text(json.dumps(diag), encoding="utf-8")
        report(pulled, Path(tmp) / "t2.md", Path(tmp) / "r2.json")
        assert "closed before holdout scoring" in (Path(tmp) / "t2.md").read_text(encoding="utf-8")
        print("selftest report: tables, stop-criteria checklist and kill logic generated on synthetic forecasts", flush=True)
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
