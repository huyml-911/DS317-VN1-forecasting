"""E13 pair A: engine swap (XGBoost matched against sklearn HGB), both with E9.1 fresh partial-horizon rows. Train side only.

Three modes.
  selftest (local, CPU XGBoost, synthetic data): tests of the fit paths, switches, checks, report and decision rule.
         python e13_pair_a.py selftest
  train    (Kaggle GPU or CPU): per-origin forecasts of the selected engines and seeds.
         python e13_pair_a.py train --root <bundle dir> --out <output dir> --engines xgb sklearn --seeds 0 1 2 --reuse-rows off --device cuda
  report   (local, light): scores the saved forecasts, writes English tables and JSON, applies the pre-registered decision rule.
         python e13_pair_a.py report --dirs <kernel output folders> --tables-out <md> --json-out <json>

Single changed factor: the boosting engine (XGBoost matched, After, against sklearn HGB, Before); rows, features, early-stopping rows,
stopping rule, blend weights and scorer are shared. Pre-registration: reports/2026-12-01_e13_pair_a.md.
Leakage guard: the bundle holds target weeks <= 130 only; only the 29 selection origins are processed; no holdout label is loaded.
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


E91 = load_module("e9_1_fresh_rows", HERE / "e9_1_fresh_rows.py")
P0 = load_module("e13_p0_probe", HERE / "e13_p0_probe.py")

H, SELECT, OLD_VAL = E91.H, E91.SELECT, E91.OLD_VAL
ORDER = tuple(OLD_VAL) + tuple(o for o in SELECT if o not in OLD_VAL)      # old validation first, so the control gate can fire early
SEEDS = (0, 1, 2)
ENGINES = ("xgb", "sklearn")
GATE_TARGET = {"old_val": 57.23, "selection": 62.91}                          # seed 0 control reproduction (pre-registered)
GATE_TOL = 0.006
E91S_AFTER = {0: {"old_val": 57.2293, "selection": 62.9056},                   # E9.1-S After values (train-side reports), seeds 0 to 2
              1: {"old_val": 56.9452, "selection": 62.9683},
              2: {"old_val": 57.3086, "selection": 62.8592}}
REF_ORIGINS = (66, 79)
TOL_SEL, TOL_OLD = 0.30, 0.50                                                  # pair A tolerance on the 3-seed mean (protocol 5.3)
G2_TOL, G3_TOL, G4_MIN = 0.005, 0.10, -0.10
EPS = 1e-9


# ------------------------------------------------------------------ context shared by the fit paths
class RowSource:
    """Training rows for both engines. With reuse on, the rows of the current origin are kept while the 1.2M-row cap does not bind
    (then the row function does not depend on the seed), so later engines and seeds at the same origin skip the rebuild."""

    def __init__(self, v2, fresh_ts, reuse):
        self.v2, self.fresh_ts, self.reuse = v2, fresh_ts, reuse
        self.last, self.hits, self.misses, self._uncapped = None, 0, 0, {}

    def uncapped(self, o):
        if o not in self._uncapped:
            self._uncapped[o] = P0.row_count_independent(self.v2, o) <= self.v2.MAX_ROWS
        return self._uncapped[o]

    def __call__(self, o, seed):
        if self.reuse and self.last is not None and self.last[0] == o and self.uncapped(o):
            self.hits += 1
            return self.last[1]
        arrays = self.fresh_ts(o, seed)
        self.misses += 1
        self.last = (o, arrays) if (self.reuse and self.uncapped(o)) else None
        return arrays


class Ctx:
    def __init__(self, v2, cfg, n_series, make_row, vn1_of, device, reuse, rec=None):
        self.v2, self.cfg, self.N, self.make_row, self.vn1_of, self.device = v2, cfg, n_series, make_row, vn1_of, device
        self.ci = list(range(len(v2.ALL)))
        self.cat_idx = [v2.ALL.index(c) for c in P0.CAT_NAMES]
        self.rows = RowSource(v2, E91.make_training_set_fresh(v2), reuse)
        self.rec = rec if rec is not None else {}
        self.infos = {}                      # (engine, seed, origin) -> info dict
        assert cfg["p"] == 0.5 and cfg["loss"] == "poisson" and cfg["lr"] == 0.07 and cfg["leaves"] == 63 and cfg["min_leaf"] == 100


def install_recorder(v2):
    """Replace HistGradientBoostingRegressor inside v2 by a subclass that records what reaches fit; nothing else changes."""
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    rec = {}

    class RecordingHGB(HGB):
        def fit(self, X, y, sample_weight=None):
            rec.clear()
            rec["hash"] = {"X": P0.sha(X), "y": P0.sha(y), "w": P0.sha(sample_weight), "n": int(len(y))}
            t0 = time.perf_counter()
            super().fit(X, y, sample_weight=sample_weight)
            rec["t_fit"] = time.perf_counter() - t0
            rec["n_iter"] = int(self.n_iter_)
            vs = getattr(self, "validation_score_", None)
            rec["val0"] = None if vs is None else float(vs[0])
            return self

    v2.HistGradientBoostingRegressor = RecordingHGB
    return rec


# ------------------------------------------------------------------ the two engine paths
def fit_sklearn(ctx, o, seed):
    """Control: the unmodified v2.fit_predict with the E9.1 row function."""
    v2 = ctx.v2
    v2.SEED = seed
    v2.training_set = ctx.rows
    ctx.rec.clear()
    t0 = time.perf_counter()
    out = v2.fit_predict(o, v2.ALL, ctx.cfg, ctx.N).astype(np.float32)
    total = time.perf_counter() - t0
    r = dict(ctx.rec)
    info = {"engine": "sklearn", "seed": seed, "origin": o, "t_total": total, "t_fit": r["t_fit"], "n_iter": r["n_iter"], "hash": r["hash"],
            "val0": r["val0"], "rows": r["hash"]["n"], "finite_nonneg": bool(np.isfinite(out).all() and (out >= 0).all()),
            "mean_forecast": float(out.mean())}
    return out, info


def fit_xgb(ctx, o, seed):
    """After: XGBoost matched on the same rows; forecast placed at the origin's series indices as v2.fit_predict does."""
    v2 = ctx.v2
    t0 = time.perf_counter()
    prep = P0.prepare(ctx.rows, o, seed, ctx.ci)
    t_rows = time.perf_counter() - t0
    hashes = P0.prep_hashes(prep)
    data = P0.XgbData(prep, seed, ctx.cat_idx)
    del prep
    Xo = np.load(os.path.join(v2.CACHE, f"X_{o}.npy"))
    idx, s = np.load(os.path.join(v2.CACHE, f"idx_{o}.npy")), np.load(os.path.join(v2.CACHE, f"s_{o}.npy"))
    mds, fallback = 0.0, False
    t0 = time.perf_counter()
    bst, fit = P0.xgb_fit(data, P0.MATCHED, seed, ctx.device, ctx.cfg["iters"], P0.A_PATIENCE, mds)
    fc, t_pred, unseen = P0.xgb_predict(bst, data, Xo[:, ctx.ci], s)
    if not (np.isfinite(fc).all() and (fc >= 0).all()):
        mds, fallback = 0.7, True                                        # label-free fallback of the protocol, flagged
        print(f"origin {o} seed {seed}: non-finite XGBoost forecast with max_delta_step 0, repeating with 0.7 (flagged)", flush=True)
        bst, fit = P0.xgb_fit(data, P0.MATCHED, seed, ctx.device, ctx.cfg["iters"], P0.A_PATIENCE, mds)
        fc, t_pred, unseen = P0.xgb_predict(bst, data, Xo[:, ctx.ci], s)
    total = t_rows + data.t_build + (time.perf_counter() - t0)
    out = np.zeros((ctx.N, H))
    out[idx] = fc
    out = out.astype(np.float32)
    info = {"engine": "xgb", "seed": seed, "origin": o, "t_total": total, "t_rows": t_rows, "t_build": data.t_build, "t_boost": fit["t_boost"],
            "t_callback": fit["t_callback"], "t_predict": t_pred, "n_trees": fit["n_trees"], "stopped_early": fit["stopped_early"], "hash": hashes,
            "val0": -data.baseline_loss(), "rows": hashes["n"], "finite_nonneg": bool(np.isfinite(out).all() and (out >= 0).all()),
            "max_delta_step_used": mds, "fallback_used": fallback, "unseen_category_cells": unseen,
            "max_delta_step_config": P0.config_mds(bst), "mean_forecast": float(out.mean())}
    del data, bst, Xo
    return out, info


def cross_check(ctx, seed, o):
    """Identical rows and identical early-stopping rows between the engines, when both ran in this process."""
    a, b = ctx.infos.get(("sklearn", seed, o)), ctx.infos.get(("xgb", seed, o))
    if a is None or b is None:
        return None
    for k in ("X", "y", "w", "n"):
        assert a["hash"][k] == b["hash"][k], f"rows differ between engines at origin {o} seed {seed} ({k})"
    if a["val0"] is not None:
        assert abs(a["val0"] - b["val0"]) < 1e-9, f"early-stopping set differs at origin {o} seed {seed}: {a['val0']} vs {b['val0']}"
    return True


def do_fit(ctx, out, engine, seed, o, log):
    path = out / f"seed{seed}" / engine / f"o{o}.npz"
    if path.exists() and (engine, seed, o) in ctx.infos:
        return
    store, group, c2 = ctx.make_row(o)
    s0 = time.time()
    gbm, info = (fit_xgb if engine == "xgb" else fit_sklearn)(ctx, o, seed)
    info["vn1_blend"] = ctx.vn1_of(store, group, c2, gbm.astype(np.float64))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, gbm=gbm, c2=c2.astype(np.float32), naive=store["fc"]["naive"].astype(np.float32), tsb=store["fc"]["tsb_a0.2"].astype(np.float32),
                        group=np.asarray(group).astype(np.uint8), actual=store["actual"].astype(np.float32), valid=store["valid"])
    ctx.infos[(engine, seed, o)] = info
    ck = out / f"seed{seed}" / f"checks_{engine}.json"
    cur = json.loads(ck.read_text(encoding="utf-8")) if ck.exists() else {}
    cur[str(o)] = info
    ck.write_text(json.dumps(cur, indent=1, default=float), encoding="utf-8")
    cross_check(ctx, seed, o)
    extra = f"trees {info['n_trees']}" if engine == "xgb" else f"n_iter {info['n_iter']}"
    log(f"{engine:7s} seed {seed} origin {o:3d}: full VN1 {info['vn1_blend']:.2f}, rows {info['rows']}, {extra}, {time.time() - s0:.0f}s "
        f"(row cache hits {ctx.rows.hits}, misses {ctx.rows.misses})", flush=True)
    del store, gbm
    gc.collect()


def load_infos(ctx, out):
    for ck in sorted(out.glob("seed*/checks_*.json")):
        engine = ck.stem.split("_", 1)[1]
        seed = int(ck.parent.name[4:])
        for o, info in json.loads(ck.read_text(encoding="utf-8")).items():
            ctx.infos[(engine, seed, int(o))] = info


def control_gate(ctx, out, final):
    """Seed 0 sklearn + E9.1 control must reproduce 57.23 (old validation) and 62.91 (selection) within 0.006."""
    vn = {o: ctx.infos[("sklearn", 0, o)]["vn1_blend"] for o in SELECT if ("sklearn", 0, o) in ctx.infos}
    res = {}
    if all(o in vn for o in OLD_VAL):
        res["old_val"] = float(np.mean([vn[o] for o in OLD_VAL]))
    if final and all(o in vn for o in SELECT):
        res["selection"] = float(np.mean([vn[o] for o in SELECT]))
    ok = all(abs(res[k] - GATE_TARGET[k]) < GATE_TOL for k in res)
    (out / "control_repro.json").write_text(json.dumps({"measured": res, "target": GATE_TARGET, "tolerance": GATE_TOL, "ok": ok}, indent=1), encoding="utf-8")
    print(f"control gate (seed 0): {res} against {GATE_TARGET}, tolerance {GATE_TOL}: {'ok' if ok else 'FAILED'}", flush=True)
    if not ok:
        raise SystemExit(f"E13 pair A STOP: the seed 0 sklearn + E9.1 control does not reproduce the published scores ({res}).")
    return res


def run(ctx, out, seeds, engines, reuse_rows, order=ORDER, gate=True, log=print):
    load_infos(ctx, out)
    if "sklearn" in engines and 0 in seeds:
        for i, o in enumerate(order):
            do_fit(ctx, out, "sklearn", 0, o, log)
            if gate and i + 1 == len(OLD_VAL):
                control_gate(ctx, out, final=False)
        if gate:
            control_gate(ctx, out, final=True)
    if reuse_rows:
        tasks = [(e, s, o) for o in order for e in engines for s in seeds]            # origin-major: rows of one origin are reused
    else:
        tasks = [(e, s, o) for e in ENGINES if e in engines for s in seeds for o in order]
    for e, s, o in tasks:
        do_fit(ctx, out, e, s, o, log)
    log("fits done", flush=True)


def reference_check(out):
    """Seed 0 control against the saved E9.1 forecasts at two selection origins (reported, never asserted)."""
    res = {}
    for o in REF_ORIGINS:
        ref, mine = out / "ref_o{}.npz".format(o), out / "seed0" / "sklearn" / f"o{o}.npz"
        if mine.exists() and ref.exists():
            with np.load(ref) as r, np.load(mine) as m:
                res[str(o)] = {"max_abs_diff": float(np.abs(m["gbm"] - r["gbm_fresh"]).max()), "exactly_equal": bool(np.array_equal(m["gbm"], r["gbm_fresh"]))}
    (out / "seed0_reproduction.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


# ------------------------------------------------------------------ train mode (Kaggle)
def train(root: Path, out: Path, seeds, engines, reuse_rows, device, only_origins=None):
    import sklearn
    assert sklearn.__version__ == "1.8.0", sklearn.__version__
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"seeds": list(seeds), "engines": list(engines), "reuse_rows": bool(reuse_rows), "device": device}
    manifest["env"] = P0.env_record()
    if "xgb" in engines and device == "cuda":
        manifest["gpu"] = P0.gpu_gate()                                                               # stops the kernel without a usable GPU
    sys.path.insert(0, str(root / "scripts"))
    b1 = load_module("b1_thanh_phan", root / "thu_nghiem_toi_uu" / "b1_thanh_phan.py")
    v2 = b1.v2
    base = v2.base
    cfg = dict(b1.GBM["gbm"])
    assert cfg == {"loss": "poisson", "iters": 250, "lr": 0.07, "leaves": 63, "min_leaf": 100, "p": 0.5}, cfg
    weights = json.loads((root / "mo_hinh" / "trong_so_tron.json").read_text(encoding="utf-8"))
    info = json.loads((root / "mo_hinh" / "thong_tin_mo_hinh.json").read_text(encoding="utf-8"))
    v2.CACHE = str(out / "cache")
    Path(v2.CACHE).mkdir(exist_ok=True)

    D_cut, ids, weeks, _ = base.load_data()
    D = b1.lich_su_tu_tuan_ban_dau(D_cut, ids, weeks)
    keep = np.load(root / "meta" / "keep_idx.npy")
    N = len(ids)
    assert N == len(keep) and len(weeks) == 131 and weeks[-1] == pd.Timestamp("2023-01-02"), (N, len(weeks))
    assert tuple(base.VAL_ORIGINS) == OLD_VAL and max(SELECT) == 118 and tuple(SELECT) == tuple(E91.SELECT)
    parts = [str(x).split("_") for x in ids]
    client = np.array([int(p[0]) for p in parts])
    wh_id = np.array([int(p[1]) for p in parts])
    write_meta(out, ids, client, wh_id, D["R"].sum(axis=1), keep, np.array([str(d.date()) for d in pd.date_range(weeks[0], periods=len(weeks) + H, freq="7D")]), weights)
    for o in REF_ORIGINS:
        if (root / "ref" / f"o{o}.npz").exists():
            (out / f"ref_o{o}.npz").write_bytes((root / "ref" / f"o{o}.npz").read_bytes())
    print(f"E13 pair A: {N} series, {len(weeks)} weeks, seeds {list(seeds)}, engines {list(engines)}, reuse rows {reuse_rows}, device {device}", flush=True)

    leak = E91.leakage_test(v2, D)
    (out / "leakage_test.json").write_text(json.dumps(leak, indent=1), encoding="utf-8")

    t0 = time.time()
    needed = sorted(set(range(v2.TRAIN_MIN, max(SELECT), v2.TRAIN_STEP)) | set(SELECT))
    for i, t in enumerate(needed, 1):
        v2.cache_origin(t, D, t + H <= len(weeks))
        if i % 10 == 0 or i == len(needed):
            print(f"features {i}/{len(needed)} origins, {time.time() - t0:.0f}s", flush=True)
    assert v2.ALL == info["dac_trung"], "feature list differs from the published model"
    manifest["t_features"] = time.time() - t0
    rec = install_recorder(v2) if "sklearn" in engines else None

    def make_row(o):
        store = v2.init_store(o, D)
        group = base.series_state(o, D_cut)["group"]
        c2 = np.load(root / "c2" / f"o{o}.npy").astype(np.float64)
        return store, group, c2

    def vn1_of(store, group, c2, gbm):
        pred = E91.blend(group, gbm, c2, store["fc"]["naive"], store["fc"]["tsb_a0.2"], weights)
        sc = base.score({0: store}, [0], lambda _: pred)
        return float(100 * (sc["wmape"] + abs(sc["bias"])))

    ctx = Ctx(v2, cfg, N, make_row, vn1_of, device, reuse_rows, rec)
    t0 = time.time()
    order = ORDER if only_origins is None else tuple(o for o in ORDER if o in only_origins)
    manifest["only_origins"] = None if only_origins is None else list(only_origins)       # debug smoke runs only; never set in a kernel
    run(ctx, out, seeds, engines, reuse_rows, order=order, gate=only_origins is None)
    manifest["t_fits"] = time.time() - t0
    manifest["row_cache"] = {"hits": ctx.rows.hits, "misses": ctx.rows.misses}
    manifest["script_sha256"] = {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in ("e13_pair_a.py", "e13_p0_probe.py", "e9_1_fresh_rows.py")}
    manifest["seed0_reproduction"] = reference_check(out)
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=1, default=float), encoding="utf-8")
    print("DONE", flush=True)


def write_meta(out, ids, client, wh_id, revenue, keep, dates, weights):
    np.savez_compressed(out / "meta.npz", ids=ids, client=client, wh_id=wh_id, revenue_le130=revenue, keep=keep, dates=dates)
    (out / "trong_so_tron.json").write_text(json.dumps(weights), encoding="utf-8")


# ------------------------------------------------------------------ report mode (local, light)
def find_runs(dirs):
    runs, meta_dir = {}, None
    for d in dirs:
        d = Path(d)
        if meta_dir is None:
            for m in sorted(d.rglob("meta.npz")):
                meta_dir = m.parent
                break
        for sd in sorted(p for p in d.rglob("seed[0-9]*") if p.is_dir()):
            for e in ("sklearn", "xgb"):
                if (sd / e).is_dir() and any((sd / e).glob("o*.npz")):
                    runs[(int(sd.name[4:]), e)] = sd / e
    return runs, meta_dir


class PulledA(E91.Pulled):
    """Before = the sklearn GBM forecast, After = the XGBoost GBM forecast, both inside the published group blend."""

    def __init__(self, meta_dir, sk_dir, xg_dir):
        self.meta = np.load(meta_dir / "meta.npz", allow_pickle=True)
        self.weights = json.loads((meta_dir / "trong_so_tron.json").read_text(encoding="utf-8"))
        self.dates = pd.DatetimeIndex(self.meta["dates"])
        self.client, self.wh_id, self.rev = self.meta["client"], self.meta["wh_id"], self.meta["revenue_le130"]
        self.data, self.pred, self.cmp = {}, {}, {}
        for o in SELECT:
            with np.load(sk_dir / f"o{o}.npz") as z:
                d = {k: z[k] for k in z.files}
            with np.load(xg_dir / f"o{o}.npz") as z:
                x = {k: z[k] for k in z.files}
            for k in ("c2", "naive", "tsb", "group", "actual", "valid"):
                assert np.array_equal(d[k], x[k], equal_nan=True), f"shared array {k} differs between the engines at origin {o}"
            self.data[o] = d
            for var, g in (("control", d["gbm"]), ("after", x["gbm"])):
                self.pred[(var, o)] = E91.blend(d["group"], g.astype(np.float64), d["c2"].astype(np.float64), d["naive"].astype(np.float64),
                                                d["tsb"].astype(np.float64), self.weights)
            a, b = x["gbm"].ravel().astype(np.float64), d["gbm"].ravel().astype(np.float64)
            self.cmp[o] = {"ratio": float(a.mean() / b.mean()) if b.mean() > 0 else float("nan"), "pearson": float(np.corrcoef(a, b)[0, 1])}


def mean_agg(Ps, origins, scope, cols=None, wm=None):
    rs = [P.agg("control", origins, scope, cols, wm) for P in Ps], [P.agg("after", origins, scope, cols, wm) for P in Ps]
    if any(r is None for r in rs[0] + rs[1]):
        return None, None
    avg = lambda L: {k: float(np.mean([r[k] for r in L])) for k in ("mae", "bias", "vn1")} | {"n": L[0]["n"]}
    return avg(rs[0]), avg(rs[1])


def decide(dS, dO, gates_ok):
    """Pre-registered decision rule of pair A (section 6 of the pre-registration)."""
    if dS > TOL_SEL + EPS or dO > TOL_OLD + EPS:
        return "CLOSED"
    sel_better, old_better = dS <= -TOL_SEL + EPS, dO <= -TOL_OLD + EPS
    if sel_better and old_better:
        return "BETTER, accepted" if gates_ok else "BETTER, not accepted (a gate failed, treated as EQUIVALENT with a flag)"
    if sel_better or old_better:
        return "ONE-SIDED BETTER (treated as EQUIVALENT with a flag)"
    return "EQUIVALENT"


def quarter_rows(Ps, origins, scope):
    P0_ = Ps[0]
    tq = {}
    for o in origins:
        for q in sorted(set(zip(P0_.cells(o).year, P0_.cells(o).quarter))):
            tq.setdefault(q, []).append(o)
    rows = []
    for (y, q), os_ in sorted(tq.items()):
        def wm(o, y=y, q=q):
            return np.array([(d.year == y and d.quarter == q) for d in P0_.cells(o)])
        partial = sum(1 for o in os_ if wm(o).sum() < H)
        b, a = mean_agg(Ps, os_, scope, None, wm)
        if b is None:
            continue
        flag = " (fewer than 3 origins)" if len(os_) < 3 else ""
        rows.append([f"{y}Q{q}", f"{len(os_)}{flag}", partial, E91.f2(b["mae"]), E91.f2(a["mae"]), E91.f2(b["bias"]), E91.f2(a["bias"]),
                     E91.f2(b["vn1"]), E91.f2(a["vn1"]), E91.d2(b["vn1"], a["vn1"])])
    return rows


def label_free_table(runs, seeds, Pmap):
    rows = []
    for seed in seeds:
        ck = {e: json.loads((runs[(seed, e)].parent / f"checks_{e}.json").read_text(encoding="utf-8")) for e in ("sklearn", "xgb")}
        os_ = [str(o) for o in SELECT]
        eq = sum(all(ck["sklearn"][o]["hash"][k] == ck["xgb"][o]["hash"][k] for k in ("X", "y", "w", "n")) for o in os_)
        t1 = max(abs(ck["sklearn"][o]["val0"] - ck["xgb"][o]["val0"]) for o in os_ if ck["sklearn"][o]["val0"] is not None)
        trees = np.mean([ck["xgb"][o]["n_trees"] for o in os_])
        iters = np.mean([ck["sklearn"][o]["n_iter"] for o in os_])
        fin = all(ck[e][o]["finite_nonneg"] for e in ck for o in os_)
        fb = sum(bool(ck["xgb"][o]["fallback_used"]) for o in os_)
        unseen = sum(int(ck["xgb"][o]["unseen_category_cells"]) for o in os_)
        ratios = [Pmap[seed].cmp[o]["ratio"] for o in SELECT]
        corr = [Pmap[seed].cmp[o]["pearson"] for o in SELECT]
        flag = " (flagged)" if min(ratios) < 0.8 or max(ratios) > 1.25 else ""
        rows.append([seed, f"{eq}/29", f"{t1:.1e}", f"{trees:.1f}", f"{iters:.1f}", "yes" if fin else "NO", fb, unseen,
                     f"{min(ratios):.3f} to {max(ratios):.3f}{flag}", f"{min(corr):.3f}"])
    return E91.md_table(["Seed", "Origins with identical rows", "Max T1 difference", "Mean XGBoost rounds", "Mean sklearn n_iter", "All forecasts finite and non-negative",
                         "max_delta_step fallbacks", "Unseen category cells", "Mean forecast ratio xgb/sk (informational)", "Min Pearson (informational)"], rows)


def report(dirs, tables_out: Path, json_out: Path):
    runs, meta_dir = find_runs(dirs)
    assert meta_dir is not None, "no meta.npz found in the given folders"
    seeds = sorted({s for s, _ in runs if (s, "sklearn") in runs and (s, "xgb") in runs})
    assert seeds, "no seed has both engines"
    complete = {}
    for s in seeds:
        complete[s] = all((runs[(s, e)] / f"o{o}.npz").exists() for e in ("sklearn", "xgb") for o in SELECT)
    seeds = [s for s in seeds if complete[s]]
    assert seeds, "no seed has all 29 origins for both engines"
    Pmap = {s: PulledA(meta_dir, runs[(s, "sklearn")], runs[(s, "xgb")]) for s in seeds}
    Ps = [Pmap[s] for s in seeds]
    client, rev = Ps[0].client, np.bincount(Ps[0].client, weights=Ps[0].rev, minlength=Ps[0].client.max() + 1)
    top = [int(c) for c in np.argsort(-rev)[:10]]
    scopes = {"Full": np.ones(len(client), bool), "Client 0 (labels not trusted)": client == 0, "Other 45 clients": client != 0, "Top 10 clients pooled": np.isin(client, top)}
    splits = {"old validation (4 origins)": OLD_VAL, "selection (29 origins)": SELECT}
    full_seeds = seeds == list(SEEDS)
    res, md = {"seeds": seeds}, []

    # control reproduction and label-free matching checks
    rows = []
    for s in seeds:
        c_old, c_sel = Pmap[s].agg("control", OLD_VAL, scopes["Full"])["vn1"], Pmap[s].agg("control", SELECT, scopes["Full"])["vn1"]
        ref = E91S_AFTER[s]
        tgt = (f"{GATE_TARGET['old_val']:.2f} / {GATE_TARGET['selection']:.2f} (gate, tolerance {GATE_TOL})" if s == 0 else "no gate")
        rows.append([s, f"{c_old:.4f}", f"{c_sel:.4f}", f"{ref['old_val']:.4f} / {ref['selection']:.4f}",
                     f"{c_old - ref['old_val']:+.4f} / {c_sel - ref['selection']:+.4f}", "flag" if max(abs(c_old - ref["old_val"]), abs(c_sel - ref["selection"])) > GATE_TOL else "ok", tgt])
        res.setdefault("control_repro", {})[str(s)] = {"old_val": c_old, "selection": c_sel}
    md.append("### Control reproduction (sklearn + E9.1, recomputed)\n\n" + E91.md_table(
        ["Seed", "Control full VN1 old validation", "Control full VN1 selection", "E9.1-S After (old validation / selection)", "Difference", "Within 0.006", "Pre-registered target"], rows))
    md.append("\n### Label-free matching checks per seed\n\n" + label_free_table(runs, seeds, Pmap))

    # Before and After per split, 3-seed mean
    def vn1d(origins, scope):
        b, a = mean_agg(Ps, origins, scopes[scope])
        return a["vn1"] - b["vn1"]

    for sname, origins in splits.items():
        rows = []
        for scope, mask in scopes.items():
            b, a = mean_agg(Ps, origins, mask)
            res[f"{sname}|{scope}"] = {"before": b, "after": a}
            for metric, key in (("VN1", "vn1"), ("MAE", "mae"), ("Bias", "bias")):
                rows.append([f"{scope} {metric} ({sname.split(' (')[0]})", E91.f2(b[key]), E91.f2(a[key]), E91.d2(b[key], a[key])])
        md.append(f"\n### Before and After, {sname}, mean over seeds {seeds}\n\nBefore is sklearn HGB + E9.1 and After is XGBoost matched + E9.1, each as the GBM component of the published group blend (percent).\n\n" +
                  E91.md_table(["Metric", "Before", "After", "After minus Before"], rows))

    # per seed
    rows, per_seed = [], {"selection": [], "old_val": []}
    for s in seeds:
        row = [s]
        for key, origins in (("old_val", OLD_VAL), ("selection", SELECT)):
            b, a = Pmap[s].agg("control", origins, scopes["Full"]), Pmap[s].agg("after", origins, scopes["Full"])
            diffs = [(lambda x, y: (y[0] + abs(y[1])) - (x[0] + abs(x[1])))(Pmap[s].stats("control", o, scopes["Full"]), Pmap[s].stats("after", o, scopes["Full"])) for o in origins]
            row += [E91.f2(b["vn1"]), E91.f2(a["vn1"]), E91.d2(b["vn1"], a["vn1"]), f"{sum(d < 0 for d in diffs)}/{len(diffs)}"]
            per_seed[key].append(a["vn1"] - b["vn1"])
        rows.append(row)
    gS, gO = np.array(per_seed["selection"]), np.array(per_seed["old_val"])
    sd = lambda g: float(g.std(ddof=1)) if len(g) > 1 else float("nan")
    rows.append(["mean", "", "", f"{gO.mean():+.2f}", "", "", "", f"{gS.mean():+.2f}", ""])
    rows.append(["std (n-1)", "", "", f"{sd(gO):.2f}", "", "", "", f"{sd(gS):.2f}", ""])
    md.append("\n### Full VN1 per seed\n\n" + E91.md_table(["Seed", "Old val Before", "After", "delta", "Origins improved", "Selection Before", "After", "delta", "Origins improved"], rows))
    res["per_seed_delta"] = {"selection": gS.tolist(), "old_val": gO.tolist()}

    # per client
    rows = []
    for c in top:
        m = client == c
        row = [f"Client {c}", f"{100 * rev[c] / rev.sum():.1f}%"]
        for origins in (OLD_VAL, SELECT):
            b, a = mean_agg(Ps, origins, m)
            row += [E91.f2(b["vn1"]), E91.f2(a["vn1"]), E91.d2(b["vn1"], a["vn1"]), E91.f2(b["bias"]), E91.f2(a["bias"])]
        rows.append(row)
    md.append(f"\n### Top 10 clients by revenue share (weeks at most 130), mean over seeds {seeds}\n\n" +
              E91.md_table(["Client", "Share", "Old val VN1 B", "A", "delta", "bias B", "bias A", "Sel VN1 B", "A", "delta", "bias B", "bias A"], rows))

    # horizon buckets
    rows = []
    for sname, origins in splits.items():
        for scope in ("Full", "Other 45 clients"):
            for bname, cols in E91.BUCKETS.items():
                b, a = mean_agg(Ps, origins, scopes[scope], cols)
                res[f"bucket|{sname}|{scope}|{bname}"] = {"before": b, "after": a}
                rows.append([sname.split(" (")[0], scope, bname, E91.f2(b["bias"]), E91.f2(a["bias"]), E91.f2(b["mae"]), E91.f2(a["mae"]), E91.f2(b["vn1"]), E91.f2(a["vn1"]), E91.d2(b["vn1"], a["vn1"])])
    md.append(f"\n### By horizon bucket, mean over seeds {seeds}\n\nSlice VN1 (MAE + |bias| of the slice, averaged over origins) is only comparable between slices.\n\n" +
              E91.md_table(["Split", "Scope", "Bucket", "bias B", "bias A", "MAE B", "MAE A", "VN1 B", "VN1 A", "delta"], rows))

    # quarters
    qh = ["Target quarter", "Origins", "Partial-horizon origins", "MAE B", "MAE A", "bias B", "bias A", "VN1 B", "VN1 A", "delta"]
    for sname, origins in (("selection", SELECT), ("old validation", OLD_VAL)):
        for scope in ("Full", "Other 45 clients"):
            md.append(f"\n### Quarterly by target quarter, {scope}, {sname}, mean over seeds {seeds}\n\nWeekly errors are aggregated within origin and quarter with actual-revenue weights, VN1 is quarterly MAE plus the absolute quarterly bias, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.\n\n" +
                      E91.md_table(qh, quarter_rows(Ps, origins, scopes[scope])))

    # gates and decision
    dS, dO = vn1d(SELECT, "Full"), vn1d(OLD_VAL, "Full")
    g3s, g3o = vn1d(SELECT, "Other 45 clients"), vn1d(OLD_VAL, "Other 45 clients")
    g4a, g4b = vn1d(tuple(o for o in SELECT if o >= 78), "Full"), vn1d(tuple(o for o in SELECT if o <= 76), "Full")
    checks = {"G2 full VN1 on selection not worse (tolerance 0.005 pp)": dS <= G2_TOL,
              "G3 other 45 clients not worse by more than 0.10 pp (selection)": g3s <= G3_TOL, "G3 other 45 clients not worse by more than 0.10 pp (old validation)": g3o <= G3_TOL,
              "G4 improvement of at least 0.10 pp without the 2021 origins (66 to 76 removed)": g4a <= G4_MIN,
              "G4 improvement of at least 0.10 pp without the 2022 origins (78 to 118 removed)": g4b <= G4_MIN}
    gates_ok = all(checks.values())
    verdict = decide(dS, dO, gates_ok) if full_seeds else "INCOMPLETE (not all of seeds 0, 1, 2 are present; no verdict)"
    s_sel, s_old = max(0.30, sd(gS) if len(gS) > 1 else 0.30), max(0.30, sd(gO) if len(gO) > 1 else 0.30)
    rows = [[k, "pass" if v else "fail"] for k, v in checks.items()]
    md.append("\n### Decision (pre-registered)\n\n" + E91.md_table(["Quantity", "Value"], [
        ["dS, 3-seed mean full VN1 After minus Before, selection (pp)", f"{dS:+.3f}"], ["dO, same, old validation (pp)", f"{dO:+.3f}"],
        [f"Tolerance equivalent: absolute dS at most {TOL_SEL}, absolute dO at most {TOL_OLD}", "yes" if abs(dS) <= TOL_SEL + EPS and abs(dO) <= TOL_OLD + EPS else "no"],
        ["Noise floor s (larger of 0.30 and the seed standard deviation) selection / old validation", f"{s_sel:.2f} / {s_old:.2f}"],
        ["Verdict", verdict]]) + "\n\nGates (used only for the BETTER row):\n\n" + E91.md_table(["Check", "Result"], rows))
    res["decision"] = {"dS": dS, "dO": dO, "gates": checks, "gates_ok": gates_ok, "verdict": verdict, "noise_floor": {"selection": s_sel, "old_val": s_old}}
    tables_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    for s, o_, c_ in zip(seeds, gO, gS):
        print(f"Hạt {s}: XGBoost trừ sklearn, VN1 toàn bộ {c_:+.2f} (chọn mốc), {o_:+.2f} (kiểm tra cũ)")
    print(f"Trung bình {len(seeds)} hạt: {dS:+.3f} (chọn mốc, ngưỡng ±{TOL_SEL}), {dO:+.3f} (kiểm tra cũ, ngưỡng ±{TOL_OLD}); sàn nhiễu {s_sel:.2f}/{s_old:.2f}")
    print(f"Cổng G2-G4: đạt {sum(checks.values())}/{len(checks)}; không đạt: {[k.split(' ')[0] for k, v in checks.items() if not v] or 'không có'}")
    print("Kết luận theo quy tắc đã đăng ký:", verdict)
    return res


# ------------------------------------------------------------------ self-test (local, synthetic)
def fake_fit_predict_source():
    """The real v2.fit_predict, extracted from the repository source without importing the heavy module."""
    src = (HERE / "07_forecast_v2.py").read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name == "fit_predict":
            return ast.get_source_segment(src, node)
    raise AssertionError("fit_predict not found")


def make_fake_ctx(tmp, n_series, origins, max_rows, iters, reuse, seed_data=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    ns = P0.make_fake_v2(tmp, n_series, origins, max_rows, seed=seed_data)
    ns.H, ns.np, ns.os, ns.SEED, ns.HistGradientBoostingRegressor = H, np, os, 0, HistGradientBoostingRegressor
    exec(fake_fit_predict_source(), vars(ns))                                         # defines ns.fit_predict with ns as its globals
    rec = install_recorder(ns)
    cfg = {"loss": "poisson", "iters": iters, "lr": 0.07, "leaves": 63, "min_leaf": 100, "p": 0.5}
    weights = {"theo_nhom": {"smooth": {"gbm": 0.8, "C2": 0.2}, "erratic": {"gbm": 0.65, "C2": 0.35}, "intermittent": {"tsb_a0.2": 0.55, "gbm": 0.45},
                             "lumpy": {"naive": 0.2, "gbm": 0.65, "C2": 0.15}, "new": {"naive": 0.2, "gbm": 0.4, "C2": 0.4}}, "chung": {"gbm": 0.8, "C2": 0.2}}
    rng = np.random.default_rng(99)
    actual = rng.gamma(2.0, 30.0, size=(n_series, H))
    valid = rng.random((n_series, H)) > 0.05
    group = rng.integers(0, 5, n_series)

    def make_row(o):
        r = np.random.default_rng(o)
        store = {"fc": {"naive": r.gamma(2.0, 25.0, (n_series, H)), "tsb_a0.2": r.gamma(2.0, 25.0, (n_series, H))}, "actual": actual, "valid": valid}
        return store, group, r.gamma(2.0, 25.0, (n_series, H))

    def vn1_of(store, group_, c2, gbm):
        pred = E91.blend(group_, gbm, c2, store["fc"]["naive"], store["fc"]["tsb_a0.2"], weights)
        m = store["valid"]
        a = store["actual"][m].sum()
        e = (pred - store["actual"])[m]
        return float(100 * (np.abs(e).sum() / a + abs(e.sum() / a)))

    ctx = Ctx(ns, cfg, n_series, make_row, vn1_of, "cpu", reuse, rec)
    return ctx, weights


def selftest():
    import tempfile
    import sklearn
    import xgboost as xgb
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Tự kiểm tra: sklearn {sklearn.__version__}, xgboost {xgb.__version__}", flush=True)
    st = P0.stopping_rule_unit_test()
    print(f"T5 quy tắc dừng sớm trùng scikit-learn trên {st['sequences_checked']} chuỗi ngẫu nhiên", flush=True)

    # decision rule unit cases
    cases = [(0.0, 0.0, True, "EQUIVALENT"), (0.30, -0.50, True, "ONE-SIDED"), (-0.31, -0.51, True, "BETTER, accepted"), (-0.31, -0.51, False, "BETTER, not accepted"),
             (-0.40, 0.10, True, "ONE-SIDED"), (0.31, 0.0, True, "CLOSED"), (-1.0, 0.51, True, "CLOSED"), (0.0, 0.50, True, "EQUIVALENT")]
    for dS, dO, g, want in cases:
        got = decide(dS, dO, g)
        assert got.startswith(want), (dS, dO, g, got, want)
    print(f"Quy tắc quyết định: {len(cases)} tình huống đúng", flush=True)

    origins = list(range(30, 78, 3)) + [78]
    for label, max_rows in (("trần dòng không ràng buộc", 10 ** 9), ("trần dòng ràng buộc", 30000)):
        outs = {}
        for reuse in (False, True):
            with tempfile.TemporaryDirectory() as td:
                tmp, out = Path(td) / "cache", Path(td) / "out"
                tmp.mkdir()
                ctx, _ = make_fake_ctx(tmp, 400, origins, max_rows, iters=250, reuse=reuse)
                run(ctx, out, (0, 1), ENGINES, reuse, order=(78,), gate=False, log=lambda *a, **k: None)
                capped = not ctx.rows.uncapped(78)
                assert capped == (max_rows < 10 ** 9)
                if reuse:
                    assert (ctx.rows.hits == 3 and not capped) or (ctx.rows.hits == 0 and capped), (ctx.rows.hits, capped)
                else:
                    assert ctx.rows.hits == 0
                for seed in (0, 1):
                    a, b = ctx.infos[("sklearn", seed, 78)], ctx.infos[("xgb", seed, 78)]
                    assert cross_check(ctx, seed, 78) and a["hash"] == b["hash"] and a["finite_nonneg"] and b["finite_nonneg"]
                    assert abs(a["val0"] - b["val0"]) < 1e-9 and b["max_delta_step_config"] and all(v == 0.0 for v in b["max_delta_step_config"]) and not b["fallback_used"]
                outs[reuse] = {(e, s): np.load(out / f"seed{s}" / e / "o78.npz")["gbm"] for e in ENGINES for s in (0, 1)}
                hs = {s: ctx.infos[("sklearn", s, 78)]["hash"]["y"] for s in (0, 1)}
                assert (hs[0] == hs[1]) == (not capped), "rows must be seed independent exactly when the cap does not bind"
                assert ctx.rec["n_iter"] >= 1
        for k in outs[False]:
            assert np.array_equal(outs[False][k], outs[True][k]), f"forecasts differ with row reuse on and off for {k}"
        print(f"[{label}] hash khớp giữa hai bộ máy, T1 khớp, bộ nhớ đệm dòng bật/tắt cho dự báo giống hệt từng bit, "
              f"hạt đổi thì {'dòng giữ nguyên' if not capped else 'dòng đổi'}", flush=True)

    # gate failure path: a seed 0 control that does not reproduce the published scores must stop the kernel
    with tempfile.TemporaryDirectory() as td:
        tmp, out = Path(td) / "cache", Path(td) / "out"
        tmp.mkdir()
        ctx, _ = make_fake_ctx(tmp, 400, origins, 30000, iters=20, reuse=False)
        out.mkdir()
        ctx.infos.update({("sklearn", 0, o): {"vn1_blend": 57.23} for o in SELECT})
        try:
            control_gate(ctx, out, final=False)
        except SystemExit:
            raise AssertionError("the gate stopped a control that matches the old validation target")
        ctx.infos.update({("sklearn", 0, o): {"vn1_blend": 57.30} for o in SELECT})
        try:
            control_gate(ctx, out, final=False)
        except SystemExit as e:
            print("Cổng đối chứng dừng đúng khi điểm lệch quá 0,006:", str(e)[:60], flush=True)
        else:
            raise AssertionError("the control gate did not stop the run")

    # end-to-end: all 29 selection origins, 3 seeds, both engines, then the report
    grid = sorted(set(range(30, 118, 3)) | set(SELECT))
    with tempfile.TemporaryDirectory() as td:
        tmp, out = Path(td) / "cache", Path(td) / "out"
        tmp.mkdir()
        n = 300
        ctx, weights = make_fake_ctx(tmp, n, grid, 15000, iters=12, reuse=True)
        t0 = time.time()
        run(ctx, out, SEEDS, ENGINES, True, gate=False, log=lambda *a, **k: None)
        print(f"Chạy đủ 174 lần khớp mô hình trên dữ liệu giả trong {time.time() - t0:.0f} giây (bộ nhớ đệm dòng: {ctx.rows.hits} lần dùng lại)", flush=True)
        rng = np.random.default_rng(5)
        client = rng.integers(0, 46, n)
        client[:5] = 0
        write_meta(out, np.array([f"{c}_{i}" for i, c in enumerate(client)]), client, rng.integers(0, 200, n), rng.gamma(2.0, 1000.0, n), np.arange(n),
                   np.array([str(d.date()) for d in pd.date_range(pd.Timestamp("2023-01-02") - pd.Timedelta(weeks=130), periods=144, freq="7D")]), weights)
        res = report([out], Path(td) / "t.md", Path(td) / "t.json")
        md = (Path(td) / "t.md").read_text(encoding="utf-8")
        for head in ("Control reproduction", "Label-free matching checks", "Before and After, selection", "Before and After, old validation", "Full VN1 per seed",
                     "Top 10 clients", "By horizon bucket", "Quarterly by target quarter", "Decision (pre-registered)"):
            assert head in md, head
        assert res["decision"]["verdict"].split(" ")[0] in ("EQUIVALENT", "BETTER,", "ONE-SIDED", "CLOSED"), res["decision"]["verdict"]
        assert "fewer than 3 origins" in md or "Partial" in md
    print("Tự kiểm tra: tất cả kiểm tra đều đạt", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selftest", "train", "report"])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--engines", nargs="+", choices=list(ENGINES), default=list(ENGINES))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--reuse-rows", choices=["on", "off"], default="off")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--only-origins", type=int, nargs="+", default=None, help="debug smoke runs only; the kernels never set it")
    ap.add_argument("--dirs", nargs="+")
    ap.add_argument("--tables-out", type=Path)
    ap.add_argument("--json-out", type=Path)
    a = ap.parse_args()
    if a.mode == "selftest":
        selftest()
    elif a.mode == "train":
        train(a.root, a.out, a.seeds, a.engines, a.reuse_rows == "on", a.device, a.only_origins)
    else:
        report(a.dirs, a.tables_out, a.json_out)


if __name__ == "__main__":
    main()
