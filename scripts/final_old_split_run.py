"""Final run on the OLD split: report GBM (sklearn HistGradientBoosting inside the final group blend) with the best findings.

Pre-registration: reports/2026-12-02_final_old_split_run.md (frozen before this file existed).
Variants (frozen, no tuning): V0 published control, V1 = V0 + E9.1 fresh partial-horizon rows, V2 = V1 + E12 Client 0 trusted-label rows.
Origins: validation 79, 92, 105, 118 and test 131, 144, 157, 170 only. Any other origin fails a guard.

Modes
  selftest (local): tiny synthetic data, end to end (train + report) plus guard and gate unit checks.
         .venv/Scripts/python.exe -I scripts/final_old_split_run.py selftest
  train    (Kaggle CPU): python final_old_split_run.py train --root <bundle dir> --out <output dir>
  report   (local, light, after the kernel is COMPLETE): python final_old_split_run.py report --pulled <dir> --tables-out <md> --json-out <json>
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e12_client0_trusted_label as E12  # noqa: E402
import e9_1_fresh_rows as E91  # noqa: E402
import e9_8_client18_branch as E98  # noqa: E402

H = 13
OLD_VAL = (79, 92, 105, 118)
OLD_TEST = (131, 144, 157, 170)
ORIGINS = OLD_VAL + OLD_TEST
SEEDS = (0, 1, 2)
GATE = {"validation": 58.12, "test": 52.14}
GATE_TOL = 0.01
TRUST_WEEK = 112          # Client 0 labels are trusted from week index 112 (2022-08-29)
NOISE = 0.30              # seed-noise threshold in pp (pre-registered)
CFG = {"loss": "poisson", "iters": 250, "lr": 0.07, "leaves": 63, "min_leaf": 100, "p": 0.5}
BLEND_KEYS = ("c2", "naive", "tsb")


# ------------------------------------------------------------------ guards and gates
def guard(o):
    """Fail if an origin outside the eight allowed ones is requested."""
    if int(o) not in ORIGINS:
        raise RuntimeError(f"origin {o} is outside the eight allowed origins {ORIGINS}")
    return int(o)


def install_guards(v2):
    init, fit, cache = v2.init_store, v2.fit_predict, v2.cache_origin
    grid = set(range(v2.TRAIN_MIN, max(ORIGINS), v2.TRAIN_STEP))
    v2.init_store = lambda o, D: (guard(o), init(o, D))[1]
    v2.fit_predict = lambda o, *a, **k: (guard(o), fit(o, *a, **k))[1]

    def cache_guarded(o, D, with_target):
        if o not in grid and o not in ORIGINS:
            raise RuntimeError(f"cache origin {o} is neither a training grid origin nor an allowed origin")
        return cache(o, D, with_target)
    v2.cache_origin = cache_guarded


def check_gate(name, value, target, tol=GATE_TOL):
    ok = abs(value - target) < tol
    print(f"GATE {name}: full VN1 {value:.4f} versus published {target} (tolerance {tol}): {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def van_tay(a):
    import hashlib
    return hashlib.sha1(np.ascontiguousarray(np.nan_to_num(np.asarray(a, dtype=np.float64), nan=-9.99e9)).tobytes()).hexdigest()[:16]


def wjson(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


# ------------------------------------------------------------------ train mode (Kaggle)
def train(root: Path, out: Path, strict=True, small=None):
    import sklearn
    if strict:
        assert sklearn.__version__ == "1.8.0", sklearn.__version__
    sys.path.insert(0, str(root / "scripts"))
    b1 = E91.load_module("b1_thanh_phan", root / "thu_nghiem_toi_uu" / "b1_thanh_phan.py")
    v2 = b1.v2
    base = v2.base
    cfg = dict(b1.GBM["gbm"])
    assert cfg == CFG, cfg
    if small:
        cfg.update(small["cfg"])
        v2.MAX_ROWS = small["max_rows"]
    weights = json.loads((root / "mo_hinh" / "trong_so_tron.json").read_text(encoding="utf-8"))
    info = json.loads((root / "mo_hinh" / "thong_tin_mo_hinh.json").read_text(encoding="utf-8"))
    (out / "du_bao").mkdir(parents=True, exist_ok=True)
    v2.CACHE = str(out / "cache")
    Path(v2.CACHE).mkdir(exist_ok=True)
    install_guards(v2)
    assert tuple(base.VAL_ORIGINS) == OLD_VAL and tuple(base.TEST_ORIGINS) == OLD_TEST

    D_cut, ids, weeks, _ = base.load_data()
    D = b1.lich_su_tu_tuan_ban_dau(D_cut, ids, weeks)
    N = len(ids)
    assert len(weeks) == 183 and weeks[-1] == pd.Timestamp("2024-01-01"), len(weeks)
    if strict:
        assert N == info["so_chuoi"] == 15053, N
        assert van_tay(D["Rh"]) == info["van_tay_doanh_thu"], "revenue fingerprint differs from the published model"
        print("GATE data fingerprint: PASS", flush=True)
    parts = [str(x).split("_") for x in ids]
    client = np.array([int(p[0]) for p in parts])
    wh_id = np.array([int(p[1]) for p in parts])
    is0 = client == 0
    codes = np.unique(D["client"][is0])
    assert is0.sum() > 0 and len(codes) == 1 and not (D["client"][~is0] == codes[0]).any(), codes
    sales0 = np.asarray(D["Qh"])[is0]
    np.savez_compressed(out / "meta.npz", ids=ids, client=client, wh_id=wh_id, revenue_le130=D["R"][:, :131].sum(axis=1),
                        dates=np.array([str(d.date()) for d in pd.date_range(weeks[0], periods=len(weeks) + H, freq="7D")]))
    wjson(out / "trong_so_tron.json", weights)
    print(f"Final old split: {N} series, {len(weeks)} weeks, origins {ORIGINS}, seeds {SEEDS}, sklearn {sklearn.__version__}", flush=True)

    grid = list(range(v2.TRAIN_MIN, max(ORIGINS), v2.TRAIN_STEP))
    grid_set = set(grid)
    t0 = time.time()

    def cache_many(ts):
        for t in sorted(ts):
            v2.cache_origin(t, D, t in grid_set)          # labels are stored for training grid origins only
        print(f"cached {len(ts)} origins, {time.time() - t0:.0f}s", flush=True)

    original_ts, fresh_ts = v2.training_set, E91.make_training_set_fresh(v2)
    full = np.ones(N, bool)

    def make_row(o):
        store = v2.init_store(o, D)
        group = base.series_state(o, D_cut)["group"]
        c2 = np.load(root / "c2" / f"o{o}.npy").astype(np.float64)
        d = out / "du_bao" / f"o{o}_static.npz"
        if not d.exists():
            np.savez_compressed(d, c2=c2.astype(np.float32), naive=store["fc"]["naive"].astype(np.float32),
                                tsb=store["fc"]["tsb_a0.2"].astype(np.float32), group=group.astype(np.uint8),
                                actual=store["actual"].astype(np.float32), valid=store["valid"])
        return store, group, c2

    def fit(o, seed, rule):
        v2.SEED = seed
        v2.training_set = original_ts if rule == "v0" else fresh_ts
        return v2.fit_predict(o, v2.ALL, cfg, N).astype(np.float32)

    def vn1(o, gbm, store, group, c2):
        pred = E91.blend(group, gbm.astype(np.float64), c2, store["fc"]["naive"], store["fc"]["tsb_a0.2"], weights)
        return E98.client_vn1(pred, store, full)

    # ---- stage A: validation features, V0 seed 0 on validation, gate before any test work
    cache_many({t for t in grid if t < max(OLD_VAL)} | set(OLD_VAL))
    if strict:
        assert v2.ALL == info["dac_trung"] and len(v2.ALL) == 54, len(v2.ALL)
    v0s0, gate = {}, {}
    scores = []
    for o in OLD_VAL:
        store, group, c2 = make_row(o)
        v0s0[o] = fit(o, 0, "v0")
        scores.append(vn1(o, v0s0[o], store, group, c2))
        del store
        gc.collect()
    gate["validation"] = {"value": float(np.mean(scores)), "target": GATE["validation"]}
    ok_val = check_gate("validation", gate["validation"]["value"], GATE["validation"])
    gate["validation"]["pass"] = ok_val
    wjson(out / "gate.json", gate)
    if strict and not ok_val:
        raise SystemExit("validation gate failed, stop")
    leak = {"e91_row_rule": E91.leakage_test(v2, D, (118,))}

    # ---- stage B: remaining features, leakage tests, V0 seed 0 on test, gate
    cache_many({t for t in grid if t >= max(OLD_VAL)} | set(OLD_TEST))
    leak["e91_row_rule"].update(E91.leakage_test(v2, D, (131, 170)))
    leak["e12_boundary"] = {}
    for o in (118, 131, 170):
        rng = np.random.default_rng(777 + o)
        Dm_q = np.array(D["Qh"], dtype=np.float64, copy=True)
        Dm_q[:, o:] = rng.uniform(0.0, 500.0, size=Dm_q[:, o:].shape)
        B, B_future = E12.boundary(sales0, o), E12.boundary(Dm_q[is0], o)
        assert B == B_future, (o, B, B_future)
        keeps, _ = E98.e91_keeps(v2, o, 0)
        a, _, _ = E12.drop_flat_client0(v2, keeps, is0, B)
        b, _, _ = E12.drop_flat_client0(v2, keeps, is0, B_future)
        assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))
        sens = None
        if o == 118:
            Dm_s = sales0.copy()
            Dm_s[:, 111] = rng.uniform(0.0, 500.0, size=Dm_s.shape[0])
            sens = E12.boundary(Dm_s, o)
            assert sens != B, "the boundary test is insensitive"
        leak["e12_boundary"][o] = {"B_o": B, "B_o_after_future_randomisation": B_future, "B_o_after_randomising_week_111": sens}
        print(f"boundary leakage test origin {o}: B_o {B} unchanged by randomising weeks >= {o}", flush=True)
    wjson(out / "leakage_tests.json", leak)
    scores = []
    for o in OLD_TEST:
        store, group, c2 = make_row(o)
        v0s0[o] = fit(o, 0, "v0")
        scores.append(vn1(o, v0s0[o], store, group, c2))
        del store
        gc.collect()
    gate["test"] = {"value": float(np.mean(scores)), "target": GATE["test"]}
    ok_test = check_gate("test", gate["test"]["value"], GATE["test"])
    gate["test"]["pass"] = ok_test
    wjson(out / "gate.json", gate)
    if strict and not ok_test:
        raise SystemExit("test gate failed, stop and report without interpretation")

    # ---- all seeds, all variants
    diag = {}
    for seed in SEEDS:
        diag[str(seed)] = {}
        for i, o in enumerate(ORIGINS, 1):
            s0 = time.time()
            store, group, c2 = make_row(o)
            g0 = v0s0[o] if seed == 0 else fit(o, seed, "v0")
            g1 = fit(o, seed, "v1")
            naive, tsb = store["fc"]["naive"], store["fc"]["tsb_a0.2"]
            # E12 treated GBM: same E9.1 sample (same draws for this seed) minus the flat-period Client 0 rows
            B = E12.boundary(sales0, o)
            keeps, _ = E98.e91_keeps(v2, o, seed)
            if seed == 0 and o in (118, 131, 170):          # draw-for-draw equality of the selector with the E9.1 training set
                X1, y1, w1 = E98.load_rows(v2, keeps)
                v2.SEED = seed
                X0, y0, w0 = fresh_ts(o, seed)
                assert np.array_equal(X1, X0, equal_nan=True) and np.array_equal(y1, y0) and np.array_equal(w1, w0), o
                del X1, y1, w1, X0, y0, w0
            sub, n_c0, n_drop = E12.drop_flat_client0(v2, keeps, is0, B)
            E98.assert_subset(sub, keeps)
            try:
                n_chk = E12.assert_dropped_equals_flagged(v2, keeps, is0, B, D["F"])
                consistent = True
            except AssertionError:
                n_chk, consistent = 0, False
                if o in OLD_VAL:
                    raise
            for t, k in sub:
                ser, _, tw = E12.row_info(v2, t, k)
                assert (tw[is0[ser]] >= B).all()
            n_ctrl, n_tr = int(sum(len(k) for _, k in keeps)), int(sum(len(k) for _, k in sub))
            assert n_ctrl - n_tr == n_drop
            v2.SEED = seed
            g2, n_rows = E12.fit_treated(v2, o, cfg, sub, is0, g1)
            g2 = g2.astype(np.float32)
            assert n_rows == n_tr
            b1_, b2_ = (E91.blend(group, g.astype(np.float64), c2, naive, tsb, weights) for g in (g1, g2))
            E12.assert_identical_outside(b1_, b2_, is0)               # V2 byte-identical to V1 outside Client 0
            assert np.array_equal(g1[~is0], g2[~is0])
            np.savez_compressed(out / "du_bao" / f"o{o}_s{seed}.npz", gbm_v0=g0, gbm_v1=g1, gbm_v2=g2)
            diag[str(seed)][str(o)] = {"B_o": B, "dropped_equals_flagged": consistent, "flag_rows_checked": n_chk, "control_rows": n_ctrl,
                                       "client0_rows": n_c0, "dropped_rows": n_drop, "treated_rows": n_tr,
                                       "gbm_client0_total_v1": float(g1[is0].sum()), "gbm_client0_total_v2": float(g2[is0].sum())}
            wjson(out / "diag.json", diag)
            print(f"seed {seed} origin {o} ({i}/{len(ORIGINS)}): V0, V1, V2 saved; byte-identical outside Client 0 OK; {time.time() - s0:.0f}s", flush=True)
            del store
            gc.collect()
        print(f"SEED {seed} DONE", flush=True)
    wjson(out / "complete.json", {"status": "complete", "seeds": list(SEEDS), "origins": list(ORIGINS)})
    print("DONE", flush=True)


# ------------------------------------------------------------------ report mode (local, light)
class Run:
    def __init__(self, folder: Path):
        meta = np.load(folder / "meta.npz", allow_pickle=True)
        self.client, self.wh = meta["client"], meta["wh_id"]
        self.rev = meta["revenue_le130"]
        self.dates = pd.DatetimeIndex(meta["dates"])
        self.weights = json.loads((folder / "trong_so_tron.json").read_text(encoding="utf-8"))
        self.static, self.pred, self.seeds = {}, {}, []
        for o in ORIGINS:
            with np.load(folder / "du_bao" / f"o{o}_static.npz") as z:
                self.static[o] = {k: z[k] for k in z.files}
        for s in SEEDS:
            if all((folder / "du_bao" / f"o{o}_s{s}.npz").exists() for o in ORIGINS):
                self.seeds.append(s)
        assert self.seeds, "no complete seed found"
        for s in self.seeds:
            for o in ORIGINS:
                d = self.static[o]
                with np.load(folder / "du_bao" / f"o{o}_s{s}.npz") as z:
                    for v in ("v0", "v1", "v2"):
                        self.pred[(v, s, o)] = E91.blend(d["group"], z["gbm_" + v].astype(np.float64), d["c2"].astype(np.float64),
                                                         d["naive"].astype(np.float64), d["tsb"].astype(np.float64), self.weights)
        c = self.client
        rev = np.bincount(c, weights=self.rev, minlength=c.max() + 1)
        self.rev_by_client = rev
        self.top = [int(x) for x in np.argsort(-rev)[:10]]
        one = np.ones(len(c), bool)
        self.scopes = {"Full VN1": (one, 0), "Client 0 (trusted labels, weeks >= 112)": (c == 0, TRUST_WEEK), "Other 45 clients": (c != 0, 0),
                       "Top 10 revenue share": (np.isin(c, self.top), 0), "Client 18 WH177": ((c == 18) & (self.wh == 177), 0),
                       "Client 18 rest": ((c == 18) & (self.wh != 177), 0), "Client 14": (c == 14, 0), "Client 22": (c == 22, 0),
                       "Client 30": (c == 30, 0)}
        for o in ORIGINS:                                  # the scoring mask must already exclude Client 0 flat cells
            d = self.static[o]
            assert not (d["valid"][c == 0][:, o + np.arange(H) < TRUST_WEEK]).any(), "Client 0 untrusted cell is scored"

    def stats(self, v, s, o, scope, cols=None):
        d = self.static[o]
        mask, minw = self.scopes[scope] if isinstance(scope, str) else scope
        keepcol = (o + np.arange(H)) >= minw
        if cols is not None:
            keepcol &= np.isin(np.arange(H), list(cols))
        m = d["valid"] & mask[:, None] & keepcol[None, :]
        a = float(d["actual"][m].sum())
        if a <= 0:
            return None
        e = self.pred[(v, s, o)] - d["actual"].astype(np.float64)
        return float(np.abs(e[m]).sum() / a * 100), float(e[m].sum() / a * 100)

    def agg(self, v, s, origins, scope, cols=None, wm=None):
        rows = []
        for o in origins:
            c = cols
            if wm is not None:
                w = wm(o)
                c = [j for j in range(H) if w[j] and (cols is None or j in cols)]
                if not c:
                    continue
            r = self.stats(v, s, o, scope, c)
            if r is not None:
                rows.append(r)
        if not rows:
            return None
        return {"mae": float(np.mean([r[0] for r in rows])), "bias": float(np.mean([r[1] for r in rows])),
                "vn1": float(np.mean([r[0] + abs(r[1]) for r in rows])), "n": len(rows)}

    def mean_agg(self, v, origins, scope, cols=None, wm=None):
        per = [self.agg(v, s, origins, scope, cols, wm) for s in self.seeds]
        if per[0] is None:
            return None
        return {k: float(np.mean([p[k] for p in per])) for k in ("mae", "bias", "vn1")} | {"n": per[0]["n"], "per_seed_vn1": [p["vn1"] for p in per]}


def report(folder: Path, tables_out: Path, json_out: Path):
    R = Run(folder)
    splits = {"validation (origins 79, 92, 105, 118)": OLD_VAL, "test (origins 131, 144, 157, 170)": OLD_TEST}
    pairs = {"Pair 1: V1 versus V0 (E9.1 fresh partial-horizon rows)": ("v0", "v1"),
             "Pair 2: V2 versus V1 (E12 Client 0 trusted-label rows, exploratory)": ("v1", "v2")}
    res, md = {"seeds": R.seeds}, []
    f2, d2, mt = E91.f2, E91.d2, E91.md_table
    gate = {sn: R.agg("v0", 0, o_, "Full VN1")["vn1"] for sn, o_ in (("validation", OLD_VAL), ("test", OLD_TEST))}
    gate_ok = {k: abs(gate[k] - GATE[k]) < GATE_TOL for k in gate}
    res["v0_gate"] = {"measured": gate, "published": GATE, "pass": gate_ok}
    md.append("### Control reproduction (V0 seed 0)\n\n" + mt(["Split", "Published", "Recomputed"], [["Full VN1, validation", GATE["validation"], f"{gate['validation']:.4f}"],
              ["Full VN1, test", GATE["test"], f"{gate['test']:.4f}"]]) + f"\n\nReproduction within {GATE_TOL}: {'yes' if all(gate_ok.values()) else 'NO (run invalid, do not interpret)'}.")
    byte_same = all(np.ascontiguousarray(R.pred[("v1", s, o)][R.client != 0]).tobytes() == np.ascontiguousarray(R.pred[("v2", s, o)][R.client != 0]).tobytes()
                    for s in R.seeds for o in ORIGINS)
    res["v2_identical_to_v1_outside_client0"] = bool(byte_same)
    md.append(f"\nV2 byte-identical to V1 outside Client 0 (re-checked from saved arrays): {'yes' if byte_same else 'NO'}.")
    sc_names = list(R.scopes)

    def quarter_map(origins):
        tq = {}
        for o in origins:
            for q in sorted(set(zip(R.dates[o:o + H].year, R.dates[o:o + H].quarter))):
                tq.setdefault(q, []).append(o)
        return tq

    for ptitle, (bv, av) in pairs.items():
        md.append(f"\n## {ptitle}\n")
        for sname, origins in splits.items():
            key = f"{ptitle}|{sname}"
            rows, rows3 = [], []
            for scope in sc_names:
                b, a = R.agg(bv, 0, origins, scope), R.agg(av, 0, origins, scope)
                mb, ma = R.mean_agg(bv, origins, scope), R.mean_agg(av, origins, scope)
                for metric, k in (("VN1", "vn1"), ("MAE", "mae"), ("Bias", "bias")):
                    rows.append([f"{scope} {metric}", f2(b[k]) if b else "n/a", f2(a[k]) if a else "n/a", d2(b[k], a[k]) if b else "n/a"])
                    if mb:
                        deltas = [R.agg(av, s, origins, scope)[k] - R.agg(bv, s, origins, scope)[k] for s in R.seeds]
                        rows3.append([f"{scope} {metric}", f2(mb[k]), f2(ma[k]), f"{ma[k] - mb[k]:+.2f}",
                                      " / ".join(f"{x:+.2f}" for x in deltas), f"{min(deltas):+.2f} to {max(deltas):+.2f}"])
                    else:
                        rows3.append([f"{scope} {metric}", "n/a", "n/a", "n/a", "n/a", "n/a"])
                res[f"{key}|{scope}"] = {"seed0": {"before": b, "after": a}, "mean": {"before": mb, "after": ma}}
            n_c0 = R.agg(bv, 0, origins, "Client 0 (trusted labels, weeks >= 112)")
            md.append(f"### {sname}: seed 0, Before = {bv.upper()}, After = {av.upper()} (percent)\n\nClient 0 contributing origins: {n_c0['n'] if n_c0 else 0}.\n\n"
                      + mt(["Metric", "Before", "After", "After minus Before"], rows))
            md.append(f"\n### {sname}: mean of seeds {R.seeds}, per-seed deltas (After minus Before, pp) and their range\n\n"
                      + mt(["Metric", "Before (mean)", "After (mean)", "Delta (mean)", "Delta per seed", "Delta range"], rows3))
            # seed spread of the full VN1 of each variant and decision
            spread = {}
            for v in (bv, av):
                vals = [R.agg(v, s, origins, "Full VN1")["vn1"] for s in R.seeds]
                spread[v] = {"per_seed": vals, "range": max(vals) - min(vals)}
            deltas = [spread[av]["per_seed"][i] - spread[bv]["per_seed"][i] for i in range(len(R.seeds))]
            dm = float(np.mean(deltas))
            if dm <= -NOISE and all(x < 0 for x in deltas):
                verdict = "helped"
            elif dm >= NOISE and all(x > 0 for x in deltas):
                verdict = "did not help"
            else:
                verdict = "no conclusion (within seed noise or mixed signs)"
            res[f"{key}|decision"] = {"deltas": deltas, "mean_delta": dm, "verdict": verdict, "spread": spread}
            md.append(f"\nFull VN1 per seed: {bv.upper()} {', '.join(f'{x:.2f}' for x in spread[bv]['per_seed'])} (range {spread[bv]['range']:.2f}); "
                      f"{av.upper()} {', '.join(f'{x:.2f}' for x in spread[av]['per_seed'])} (range {spread[av]['range']:.2f}).\n"
                      f"Decision (rule of section 5 of the pre-registration, threshold {NOISE} pp): mean delta {dm:+.2f} pp, verdict **{verdict}**.")
            # per-origin
            rows = []
            for o in origins:
                b, a = R.stats(bv, 0, o, "Full VN1"), R.stats(av, 0, o, "Full VN1")
                rows.append([o, str(R.dates[o].date()), f2(b[0] + abs(b[1])), f2(a[0] + abs(a[1])), d2(b[0] + abs(b[1]), a[0] + abs(a[1]))])
            md.append(f"\n### {sname}: full VN1 per origin, seed 0\n\n" + mt(["Origin", "Date", "Before", "After", "After minus Before"], rows))
            # top 10
            rows = []
            for c in R.top:
                sc = (R.client == c, 0)
                b, a = R.mean_agg(bv, origins, sc), R.mean_agg(av, origins, sc)
                if b:
                    rows.append([f"Client {c}", f"{100 * R.rev_by_client[c] / R.rev_by_client.sum():.1f}%", f2(b["vn1"]), f2(a["vn1"]), d2(b["vn1"], a["vn1"]), f2(b["bias"]), f2(a["bias"])])
            md.append(f"\n### {sname}: top 10 revenue-share clients (shares from weeks up to 130), mean of seeds\n\n"
                      + mt(["Client", "Share", "VN1 Before", "VN1 After", "Delta", "Bias Before", "Bias After"], rows))
            # horizon buckets
            rows = []
            for scope in ("Full VN1", "Client 0 (trusted labels, weeks >= 112)", "Other 45 clients", "Top 10 revenue share"):
                for bk, cols in E91.BUCKETS.items():
                    b, a = R.mean_agg(bv, origins, scope, cols), R.mean_agg(av, origins, scope, cols)
                    if b:
                        rows.append([scope, bk, f2(b["bias"]), f2(a["bias"]), f2(b["mae"]), f2(a["mae"]), f2(b["vn1"]), f2(a["vn1"]), d2(b["vn1"], a["vn1"])])
            md.append(f"\n### {sname}: by horizon bucket, mean of seeds\n\nSlice VN1 is comparable between Before and After of the same slice only.\n\n"
                      + mt(["Scope", "Bucket", "bias B", "bias A", "MAE B", "MAE A", "VN1 B", "VN1 A", "delta"], rows))
            # quarters
            rows = []
            for (y, q), os_ in sorted(quarter_map(origins).items()):
                def wm(o, y=y, q=q):
                    return np.array([(d.year == y and d.quarter == q) for d in R.dates[o:o + H]])
                partial = sum(1 for o in os_ if 0 < wm(o).sum() < H)
                for scope in ("Full VN1", "Client 0 (trusted labels, weeks >= 112)", "Other 45 clients"):
                    b, a = R.mean_agg(bv, os_, scope, None, wm), R.mean_agg(av, os_, scope, None, wm)
                    if b is None:
                        continue
                    flag = " (fewer than 3 origins)" if b["n"] < 3 else ""
                    rows.append([f"{y}Q{q}", scope, f"{b['n']}{flag}", partial, f2(b["mae"]), f2(a["mae"]), f2(b["bias"]), f2(a["bias"]), f2(b["vn1"]), f2(a["vn1"]), d2(b["vn1"], a["vn1"])])
                    res[f"{key}|quarter|{y}Q{q}|{scope}"] = {"n": b["n"], "partial": partial, "before": b, "after": a}
            md.append(f"\n### {sname}: by target calendar quarter, mean of seeds\n\nWeeks are labelled by their Monday. Weekly errors are aggregated within origin and quarter with actual-revenue weights, VN1 = quarterly MAE + |quarterly bias|, averaged over contributing origins. "
                      "Partial origins have a horizon that crosses a quarter boundary (counted among origins touching the quarter).\n\n"
                      + mt(["Target quarter", "Scope", "Contributing origins", "Partial-horizon origins", "MAE B", "MAE A", "bias B", "bias A", "VN1 B", "VN1 A", "delta"], rows))
    md.append("\n## Scope statement\n\nOld split only (validation 79, 92, 105, 118; test 131, 144, 157, 170). The new-split protocol (29 selection and 22 confirmation origins) was not run for lack of time, "
              "so the experiment is incomplete under AGENTS.md. Nothing was tuned after the test look.")
    tables_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Tái lập V0 seed 0: xác thực {gate['validation']:.4f} (58.12), kiểm tra {gate['test']:.4f} (52.14); đạt: {'có' if all(gate_ok.values()) else 'KHÔNG'}")
    print(f"V2 giống hệt V1 ngoài Client 0: {'có' if byte_same else 'KHÔNG'}")
    for k, v in res.items():
        if k.endswith("|decision"):
            print(f"{k}: chênh trung bình {v['mean_delta']:+.2f} pp, kết luận: {v['verdict']}")


# ------------------------------------------------------------------ selftest (synthetic, local)
def make_synthetic_root(tmp: Path):
    """Build a tiny bundle: demo scripts from the committed bundle zip, a synthetic long table, c2 arrays, weights."""
    root = tmp / "root"
    repo = HERE.parent
    with zipfile.ZipFile(repo / "kaggle_final_baseline" / "dataset" / "bundle.zip") as z:
        for name in ("scripts/06_forecast.py", "scripts/07_forecast_v2.py", "thu_nghiem_toi_uu/b1_thanh_phan.py", "mo_hinh/trong_so_tron.json"):
            z.extract(name, root)
    (root / "clean").mkdir()
    rng = np.random.default_rng(5)
    weeks = pd.date_range("2020-07-06", periods=183, freq="7D")
    series = [(0, 5, p) for p in range(60)] + [(18, 177, p) for p in range(10)] + [(18, 3, p) for p in range(10)] + \
             [(c, 1 + p % 3, p) for c in (7, 14, 22, 30) for p in range(15)]
    rows = []
    for c, wh, p in series:
        first = int(rng.integers(0, 10)) if c == 0 else int(rng.integers(0, 120))
        level = rng.uniform(2, 30)
        price = rng.uniform(1, 9)
        for w in range(183):
            if w < first:
                sales = 0
            else:
                sales = int(rng.poisson(level * (1 + 0.3 * np.sin(w / 8))))
                if c == 0:
                    sales = 7 * max(1, sales // 7) if w < 112 else sales + (1 if sales % 7 == 0 else 0)
            rows.append((f"{c}_{wh}_{p}", weeks[w], sales * price, sales, price, price, bool(c == 0 and w < 112), c, wh, p,
                         weeks[first], weeks[first]))
    df = pd.DataFrame(rows, columns=["unique_id", "week", "revenue", "sales", "price", "price_raw", "is_flat_period", "client", "warehouse",
                                     "product", "history_start_week", "first_sale_week"])
    df.to_parquet(root / "clean" / "vn1_long.parquet", index=False)
    n = len(series)
    (root / "c2").mkdir()
    for o in ORIGINS:
        np.save(root / "c2" / f"o{o}.npy", rng.uniform(0, 30, (n, H)).astype(np.float32))
    (root / "mo_hinh" / "thong_tin_mo_hinh.json").write_text(json.dumps({"so_chuoi": n, "dac_trung": None}), encoding="utf-8")
    return root


def selftest():
    # guards and gates
    guard(79)
    for bad in (66, 100, 120, 183):
        try:
            guard(bad)
            raise RuntimeError("guard is insensitive")
        except RuntimeError as e:
            assert "outside the eight" in str(e)
    v2 = SimpleNamespace(TRAIN_MIN=30, TRAIN_STEP=3, init_store=lambda o, D: o, fit_predict=lambda o, *a: o, cache_origin=lambda o, D, w: o)
    install_guards(v2)
    assert v2.init_store(79, None) == 79 and v2.cache_origin(33, None, True) == 33
    for call in (lambda: v2.init_store(100, None), lambda: v2.fit_predict(66, None), lambda: v2.cache_origin(79 + 1, None, True)):
        try:
            call()
            raise RuntimeError("guard is insensitive")
        except RuntimeError as e:
            assert "outside" in str(e) or "neither" in str(e)
    assert check_gate("t", 58.115, 58.12) and not check_gate("t", 58.14, 58.12)
    print("selftest guards and gates OK", flush=True)
    import sklearn
    print("sklearn", sklearn.__version__, flush=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        root = make_synthetic_root(tmp)
        out = tmp / "out"
        out.mkdir()
        train(root, out, strict=False, small={"cfg": {"iters": 6, "leaves": 7, "min_leaf": 5}, "max_rows": 30000})
        for need in ("gate.json", "leakage_tests.json", "diag.json", "complete.json", "meta.npz"):
            assert (out / need).exists(), need
        assert len(list((out / "du_bao").glob("o*_s[0-9].npz"))) == 3 * len(ORIGINS)
        report(out, tmp / "t.md", tmp / "r.json")
        text = (tmp / "t.md").read_text(encoding="utf-8")
        for needle in ("Control reproduction", "Pair 1", "Pair 2", "Decision", "by target calendar quarter", "fewer than 3 origins", "top 10", "Client 18 WH177",
                       "not run for lack of time"):
            assert needle in text, needle
        r = json.loads((tmp / "r.json").read_text())
        assert r["v2_identical_to_v1_outside_client0"] is True and r["seeds"] == [0, 1, 2]
        # the guard must also block a direct request of a confirmation origin through the installed wrappers
        b1 = sys.modules["b1_thanh_phan"]
        try:
            b1.v2.fit_predict(66, b1.v2.ALL, CFG, 10)
            raise RuntimeError("guard is insensitive after train")
        except RuntimeError as e:
            assert "outside" in str(e)
    print("SELFTEST OK")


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
