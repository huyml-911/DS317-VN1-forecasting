"""E8.1 momentum 13/52 feature for the global GBM (train-side only: selection origins and old validation origins).

Two modes.
  train  (Kaggle CPU): per-origin GBM training with and without one extra momentum column, saves forecasts.
         python e8_1_momentum.py train --root <bundle dir> --out <output dir>
  report (local, light): scores the saved forecasts and writes English markdown tables and a JSON file.
         .venv/Scripts/python.exe -I scripts/e8_1_momentum.py report --pulled <dir> --tables-out <md> --json-out <json>

Leakage guard: the bundle holds the long table bounded to week index 130 (2023-01-02) and only the 29 selection
origins are processed. Confirmation (22 origins) and old-test (2023) labels never enter this script.
Pre-registration: reports/2026-11-29_e8_1_momentum_feature.md.
Reuses helpers of scripts/e7_1_event_flag.py (same bundle layout, blend, scorer cell statistics).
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
import e7_1_event_flag as e7  # noqa: E402

H, SELECT, OLD_VAL = e7.H, e7.SELECT, e7.OLD_VAL
CLIP_MAX = 10.0                                   # ratio clip before log1p
VARIANTS = ("full", "no21", "no22")               # momentum feature: all seasons, hidden in 2021 Q4, hidden in 2022 Q4
SEASON_YEAR = {"no21": 2021, "no22": 2022}
YEAR_OF_ORIGIN = {2021: tuple(o for o in SELECT if o <= 77), 2022: tuple(o for o in SELECT if o >= 78)}
TARGET_CLIENTS = (22, 30)
HORIZON_BUCKETS = ((1, 3), (4, 6), (7, 9), (10, 13))
NOISE = 0.10
REDUNDANCY = {}


# ------------------------------------------------------------------ feature (weeks < origin only)
def momentum(wmean, R, age, o):
    """log1p(clip(mean of last 13 known weeks / mean of last 52 known weeks, 0, 10)); NaN when the 52-week mean is 0."""
    m13, m52 = wmean(R, o, 13, age), wmean(R, o, 52, age)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(m52 > 0, m13 / m52, np.nan)
    return np.log1p(np.clip(ratio, 0.0, CLIP_MAX)).astype(np.float32)


# ------------------------------------------------------------------ train mode (Kaggle)
def train(root: Path, out: Path):
    import sklearn
    from scipy.stats import spearmanr
    assert sklearn.__version__ == "1.8.0", sklearn.__version__
    sys.path.insert(0, str(root / "scripts"))
    b1 = e7.load_module("b1_thanh_phan", root / "thu_nghiem_toi_uu" / "b1_thanh_phan.py")
    v2 = b1.v2
    base = v2.base
    cfg = dict(b1.GBM["gbm"])
    assert cfg == {"loss": "poisson", "iters": 250, "lr": 0.07, "leaves": 63, "min_leaf": 100, "p": 0.5}, cfg
    weights = json.loads((root / "mo_hinh" / "trong_so_tron.json").read_text(encoding="utf-8"))
    info = json.loads((root / "mo_hinh" / "thong_tin_mo_hinh.json").read_text(encoding="utf-8"))
    (out / "du_bao").mkdir(parents=True, exist_ok=True)
    v2.SEED = 0
    v2.CACHE = "/tmp/e8_1_cache"                                   # keep the 1 GB feature cache out of the kernel output
    Path(v2.CACHE).mkdir(parents=True, exist_ok=True)

    D_cut, ids, weeks, _ = base.load_data()
    D = b1.lich_su_tu_tuan_ban_dau(D_cut, ids, weeks)
    keep = np.load(root / "meta" / "keep_idx.npy")
    N = len(ids)
    assert N == len(keep) and len(weeks) == 131 and weeks[-1] == pd.Timestamp("2023-01-02"), (N, len(weeks))
    assert tuple(base.VAL_ORIGINS) == OLD_VAL
    parts = [str(x).split("_") for x in ids]
    client = np.array([int(p[0]) for p in parts])
    wh_id = np.array([int(p[1]) for p in parts])
    product = np.array([int(p[2]) for p in parts])
    print(f"E8.1: {N} series, {len(weeks)} weeks, seed 0, sklearn {sklearn.__version__}", flush=True)

    # Causality unit test: the feature must not change when every label at weeks >= o is replaced by noise.
    rng = np.random.default_rng(0)
    for o in (66, 100, 118):
        age = base.series_state(o, D)["age"]
        R2 = D["Rh"].copy()
        R2[:, o:] = rng.random(R2[:, o:].shape) * 1e6
        a, b = momentum(base.wmean, D["Rh"], age, o), momentum(base.wmean, R2, age, o)
        assert np.array_equal(a, b, equal_nan=True), f"momentum leaks future labels at origin {o}"
    print("causality test passed at origins 66, 100, 118", flush=True)

    dates = pd.date_range(weeks[0], periods=len(weeks) + H, freq="7D")
    hide_mask = {"full": np.zeros(len(dates), bool)}
    for name, year in SEASON_YEAR.items():
        hide_mask[name] = e7.season_mask(dates, year)
    np.savez_compressed(out / "meta.npz", ids=ids, client=client, wh_id=wh_id, product=product,
                        dates=np.array([str(d.date()) for d in dates]), revenue_le130=D["R"].sum(axis=1), keep=keep)
    (out / "trong_so_tron.json").write_text(json.dumps(weights), encoding="utf-8")

    original = v2.features

    def with_momentum(o, Dd, with_target):
        cols, X, y, idx, s = original(o, Dd, with_target)
        age = base.series_state(o, Dd)["age"][idx]
        mom = momentum(base.wmean, Dd["Rh"][idx], age, o)
        tau = o + np.arange(H)
        mats, names = [], []
        for name in VARIANTS:
            m = np.repeat(mom[:, None], H, axis=1)
            m[:, hide_mask[name][tau]] = np.nan                    # season removed: feature NaN for target weeks in the season
            names.append(f"mom_{name}")
            mats.append(m.reshape(-1))
        if o in (66, 118):                                         # feature-only redundancy check (no labels involved)
            sub = np.random.default_rng(o).choice(len(X), size=min(200_000, len(X)), replace=False)
            REDUNDANCY[str(o)] = {c: float(spearmanr(mats[0][sub], X[sub, cols.index(c)], nan_policy="omit")[0])
                                  for c in ("m52", "trend_13_52", "client_mom_13_52", "m13")}
        return cols + names, np.column_stack([X] + mats).astype(np.float32), y, idx, s

    v2.features = with_momentum
    t0 = time.time()
    needed = sorted(set(range(v2.TRAIN_MIN, max(SELECT) - H + 1, v2.TRAIN_STEP)) | set(SELECT))
    for i, t in enumerate(needed, 1):
        v2.cache_origin(t, D, t + H <= len(weeks))
        if i % 10 == 0 or i == len(needed):
            print(f"features {i}/{len(needed)} origins, {time.time() - t0:.0f}s", flush=True)
    mom_cols = {v: f"mom_{v}" for v in VARIANTS}
    base_cols = [c for c in v2.ALL if c not in mom_cols.values()]
    assert base_cols == info["dac_trung"], "baseline feature list differs from the published model"
    assert v2.ALL == base_cols + list(mom_cols.values())
    (out / "redundancy.json").write_text(json.dumps(REDUNDANCY, indent=1), encoding="utf-8")
    print(f"baseline features {len(base_cols)}; momentum columns {len(mom_cols)}; Spearman with existing columns {REDUNDANCY}", flush=True)

    def make_row(o):
        store = v2.init_store(o, D)
        group = base.series_state(o, D_cut)["group"]
        c2 = np.load(root / "c2" / f"o{o}.npy").astype(np.float64)
        return store, group, c2

    def vn1_of(store, group, c2, gbm):
        pred = e7.blend(group, gbm, c2, store["fc"]["naive"], store["fc"]["tsb_a0.2"], weights)
        sc = base.score({0: store}, [0], lambda _: pred)
        return float(100 * (sc["wmape"] + abs(sc["bias"])))

    # Stage 1: control for all selection origins, with the reproduction check before any treated fit.
    control, control_vn1 = {}, {}
    for i, o in enumerate(SELECT, 1):
        s0 = time.time()
        store, group, c2 = make_row(o)
        control[o] = v2.fit_predict(o, base_cols, cfg, N).astype(np.float32)
        control_vn1[o] = vn1_of(store, group, c2, control[o].astype(np.float64))
        print(f"control {i:02d}/29 origin {o}: full VN1 {control_vn1[o]:.2f}, {time.time() - s0:.0f}s", flush=True)
        del store
        gc.collect()
    repro = {"old_val": float(np.mean([control_vn1[o] for o in OLD_VAL])),
             "selection": float(np.mean([control_vn1[o] for o in SELECT]))}
    (out / "control_repro.json").write_text(json.dumps({"measured": repro, "target": e7.CONTROL_TARGET,
                                                         "per_origin": control_vn1}, indent=1), encoding="utf-8")
    print(f"control reproduction: old validation {repro['old_val']:.4f} (target 58.12), selection {repro['selection']:.4f} (target 64.05)", flush=True)
    assert all(abs(repro[k] - e7.CONTROL_TARGET[k]) < 0.006 for k in repro), "control does not reproduce the published scores"

    # Stage 2: treated variants. The only change is the one extra column (same code path, same rows, same seed).
    for i, o in enumerate(SELECT, 1):
        s0 = time.time()
        store, group, c2 = make_row(o)
        fits = {v: v2.fit_predict(o, base_cols + [mom_cols[v]], cfg, N).astype(np.float32) for v in VARIANTS}
        np.savez_compressed(out / "du_bao" / f"o{o}.npz", gbm_control=control[o], gbm_full=fits["full"],
                            gbm_no21=fits["no21"], gbm_no22=fits["no22"], c2=c2.astype(np.float32),
                            naive=store["fc"]["naive"].astype(np.float32), tsb=store["fc"]["tsb_a0.2"].astype(np.float32),
                            group=group.astype(np.uint8), actual=store["actual"].astype(np.float32), valid=store["valid"])
        full_v = vn1_of(store, group, c2, fits["full"].astype(np.float64))
        print(f"treated {i:02d}/29 origin {o}: control {control_vn1[o]:.2f} -> momentum {full_v:.2f}, {time.time() - s0:.0f}s", flush=True)
        del store, fits
        gc.collect()
    print("DONE", flush=True)


# ------------------------------------------------------------------ report mode (local, light)
class Pulled:
    def __init__(self, folder: Path):
        self.meta = np.load(folder / "meta.npz", allow_pickle=True)
        self.weights = json.loads((folder / "trong_so_tron.json").read_text(encoding="utf-8"))
        self.dates = pd.DatetimeIndex(self.meta["dates"])
        self.client, self.wh_id, self.rev = self.meta["client"], self.meta["wh_id"], self.meta["revenue_le130"]
        self.data, self.pred = {}, {}
        for o in SELECT:
            with np.load(folder / "du_bao" / f"o{o}.npz") as z:
                self.data[o] = {k: z[k] for k in z.files}
            d = self.data[o]
            for var in ("control", "full", "no21", "no22"):
                self.pred[(var, o)] = e7.blend(d["group"], d[f"gbm_{var}"].astype(np.float64), d["c2"].astype(np.float64),
                                               d["naive"].astype(np.float64), d["tsb"].astype(np.float64), self.weights)

    def cells(self, o):
        return self.dates[o:o + H]

    def stats(self, var, o, scope, week_mask=None):
        d = self.data[o]
        m = d["valid"] & scope[:, None]
        if week_mask is not None:
            m = m & week_mask[None, :]
        act = d["actual"].astype(np.float64)
        return e7.cell_stats(self.pred[(var, o)] - act, act, m)

    def agg(self, var, origins, scope, week_mask_fn=None):
        rows = [r for r in (self.stats(var, o, scope, None if week_mask_fn is None else week_mask_fn(o)) for o in origins) if r is not None]
        if not rows:
            return None
        return {"mae": float(np.mean([r[0] for r in rows])), "bias": float(np.mean([r[1] for r in rows])),
                "vn1": float(np.mean([r[0] + abs(r[1]) for r in rows])), "n": len(rows)}


def f2(x):
    return "n/a" if x is None else f"{x:.2f}"


def dn(a, b):
    """After minus Before, with a noise marker for differences below 0.10 pp."""
    if a is None or b is None:
        return "n/a"
    d = b - a
    return f"{d:+.2f}" + (" (noise)" if abs(d) < NOISE else "")


def report(folder: Path, tables_out: Path, json_out: Path, redundancy_path: Path | None):
    P = Pulled(folder)
    client, wh = P.client, P.wh_id
    rev = np.bincount(client, weights=P.rev, minlength=client.max() + 1)
    share = rev / rev.sum()
    top = [int(c) for c in np.argsort(-rev)[:10]]
    scopes = {"Full": np.ones(len(client), bool), "Client 0 (labels not trusted, informational)": client == 0,
              "Other 45 clients": client != 0, "Target scope (Client 22 + Client 30)": np.isin(client, TARGET_CLIENTS),
              "Client 22": client == 22, "Client 30": client == 30,
              "Non-target 43 clients (informational)": (client != 0) & ~np.isin(client, TARGET_CLIENTS),
              "Top 10 contributors pooled": np.isin(client, top)}
    TS = "Target scope (Client 22 + Client 30)"
    splits = {"old validation (4 origins)": OLD_VAL, "selection (29 origins)": SELECT}
    res, md = {}, []
    ctrl = {k: P.agg("control", o_, scopes["Full"])["vn1"] for k, o_ in (("old_val", OLD_VAL), ("selection", SELECT))}
    res["control_repro"] = ctrl
    md.append("### Control reproduction\n\n" + e7.md_table(["Split", "Published", "Recomputed control (same kernel)"],
              [["Full VN1, old validation", "58.12", f"{ctrl['old_val']:.4f}"], ["Full VN1, selection", "64.05", f"{ctrl['selection']:.4f}"]]))
    if redundancy_path is not None and redundancy_path.exists():
        red = json.loads(redundancy_path.read_text(encoding="utf-8"))
        rows = [[f"origin {o}"] + [f"{v[c]:.3f}" for c in ("m52", "m13", "trend_13_52", "client_mom_13_52")] for o, v in red.items()]
        res["redundancy"] = red
        md.append("\n### Redundancy of the new column with existing columns (feature-only, Spearman)\n\n" +
                  e7.md_table(["Origin", "m52", "m13", "trend_13_52", "client_mom_13_52"], rows))

    for sname, origins in splits.items():
        rows = []
        for scope, mask in scopes.items():
            b, a = P.agg("control", origins, mask), P.agg("full", origins, mask)
            res[f"{sname}|{scope}"] = {"before": b, "after": a}
            for metric, key in (("VN1", "vn1"), ("MAE", "mae"), ("Bias", "bias")):
                rows.append([f"{scope} {metric} ({sname.split(' (')[0]})", f2(b[key]), f2(a[key]), dn(b[key], a[key])])
        md.append(f"\n### Before and After, {sname}\n\nBefore is the control GBM inside the final group blend, After adds the momentum column (percent). Differences below 0.10 pp are marked noise.\n\n" +
                  e7.md_table(["Metric", "Before", "After", "After minus Before"], rows))

    rows = []
    for c in top:
        m = client == c
        row = [f"Client {c}" + (" (labels not trusted)" if c == 0 else ""), f"{100 * share[c]:.1f}%"]
        for origins in (OLD_VAL, SELECT):
            b, a = P.agg("control", origins, m), P.agg("full", origins, m)
            row += [f2(b["vn1"]), f2(a["vn1"]), dn(b["vn1"], a["vn1"]), f2(b["bias"]), f2(a["bias"])]
        rows.append(row)
        res[f"top10|{c}"] = row
    md.append("\n### Top 10 contributors by revenue share (weeks up to 130)\n\nColumns per split: VN1 Before, VN1 After, delta, bias Before, bias After.\n\n" +
              e7.md_table(["Client", "Revenue share", "Old val VN1 B", "A", "delta", "bias B", "bias A", "Sel VN1 B", "A", "delta", "bias B", "bias A"], rows))

    rows = []
    for sname, origins in splits.items():
        for scope in ("Full", TS, "Client 22", "Client 30"):
            for lo, hi in HORIZON_BUCKETS:
                hm = np.array([lo <= h + 1 <= hi for h in range(H)])
                b, a = P.agg("control", origins, scopes[scope], lambda o, hm=hm: hm), P.agg("full", origins, scopes[scope], lambda o, hm=hm: hm)
                rows.append([sname.split(" (")[0], scope, f"h{lo}-{hi}", f2(b["vn1"]), f2(a["vn1"]), dn(b["vn1"], a["vn1"]), f2(b["bias"]), f2(a["bias"])])
                res[f"horizon|{sname}|{scope}|h{lo}-{hi}"] = {"before": b, "after": a}
    md.append("\n### By horizon bucket\n\n" + e7.md_table(["Split", "Scope", "Horizon", "VN1 Before", "VN1 After", "delta", "Bias Before", "Bias After"], rows))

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
            for scope in ("Full", TS, "Client 22", "Client 30"):
                b, a = P.agg("control", os_, scopes[scope], wm), P.agg("full", os_, scopes[scope], wm)
                if b is None:
                    continue
                flag = " (fewer than 3 origins)" if len(os_) < 3 else ""
                rows.append([f"{y}Q{q}", scope, f"{len(os_)}{flag}", partial, f2(b["mae"]), f2(a["mae"]), f2(b["vn1"]), f2(a["vn1"]), dn(b["vn1"], a["vn1"])])
                res[f"quarter|{label}|{y}Q{q}|{scope}"] = {"n": len(os_), "before": b, "after": a}
        return e7.md_table(["Target quarter", "Scope", "Origins", "Partial-horizon origins", "MAE Before", "MAE After", "VN1 Before", "VN1 After", "delta"], rows)
    md.append("\n### Quarterly (selection, 29 origins)\n\nWeekly errors are aggregated within origin and quarter with actual-revenue weights, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.\n\n" + quarter_table(SELECT, "selection"))
    md.append("\n### Quarterly (old validation, 4 origins)\n\n" + quarter_table(OLD_VAL, "oldval"))

    rows = []
    for sname, origins in splits.items():
        for scope in (TS, "Client 22", "Client 30", "Full", "Other 45 clients"):
            b = P.agg("control", origins, scopes[scope])
            row = [sname.split(" (")[0], scope, f2(b["vn1"])]
            for var in ("full", "no21", "no22"):
                a = P.agg(var, origins, scopes[scope])
                row += [f2(a["vn1"]), dn(b["vn1"], a["vn1"])]
                res[f"loso|{sname}|{scope}|{var}"] = a
            rows.append(row)
    md.append("\n### Leave-one-season-out (momentum column hidden for target weeks of one Q4 season)\n\nColumns: VN1 with the feature in all seasons, without 2021 Q4 target weeks, without 2022 Q4 target weeks, each with its delta to the control.\n\n" +
              e7.md_table(["Split", "Scope", "Control VN1", "All seasons", "delta", "No 2021 Q4", "delta", "No 2022 Q4", "delta"], rows))

    rows = []
    year_delta = {}
    for ylabel, drop in (("excluding 2021 origins (origins 78 to 118, 23 origins)", 2021), ("excluding 2022 origins (origins 66 to 76, 6 origins)", 2022)):
        origins = YEAR_OF_ORIGIN[2022 if drop == 2021 else 2021]
        for scope in (TS, "Client 22", "Client 30", "Full", "Other 45 clients"):
            b, a = P.agg("control", origins, scopes[scope]), P.agg("full", origins, scopes[scope])
            rows.append([ylabel, scope, len(origins), f2(b["vn1"]), f2(a["vn1"]), dn(b["vn1"], a["vn1"])])
            if scope == TS:
                year_delta[drop] = a["vn1"] - b["vn1"]
    res["year_of_origins_delta"] = year_delta
    md.append("\n### Leave-one-year-of-origins (selection, evaluation-side exclusion of origins by calendar year of the origin date)\n\n" +
              e7.md_table(["Subset", "Scope", "Origins", "Control VN1", "After VN1", "delta"], rows))

    wins = {}
    rows = []
    for sname, origins in splits.items():
        for scope in (TS, "Client 22", "Client 30"):
            diffs = []
            for o in origins:
                b, a = P.stats("control", o, scopes[scope]), P.stats("full", o, scopes[scope])
                if b and a:
                    diffs.append((a[0] + abs(a[1])) - (b[0] + abs(b[1])))
            rows.append([sname.split(" (")[0], scope, int(sum(d < 0 for d in diffs)), len(diffs), f"{np.mean(diffs):+.2f}"])
            wins[f"{sname}|{scope}"] = {"improved": int(sum(d < 0 for d in diffs)), "origins": len(diffs), "mean_delta": float(np.mean(diffs))}
    res["origin_wins"] = wins
    md.append("\n### Origin-level paired outcomes\n\n" + e7.md_table(["Split", "Scope", "Origins improved", "Origins scored", "Mean delta VN1"], rows))

    def delta(split, scope, var="full", origins=None):
        origins = splits[split] if origins is None else origins
        return P.agg(var, origins, scopes[scope])["vn1"] - P.agg("control", origins, scopes[scope])["vn1"]
    ov, sel = "old validation (4 origins)", "selection (29 origins)"
    g1s, g1o, g2 = delta(sel, TS), delta(ov, TS), delta(sel, "Full")
    g3 = (delta(sel, "Other 45 clients"), delta(ov, "Other 45 clients"))
    g4 = {v: delta(sel, TS, v) for v in ("no21", "no22")}
    full_gain = -g1s
    g5 = {y: year_delta[y] for y in (2021, 2022)}
    passes = {"G1 target scope VN1 improves by at least 0.10 pp on selection": g1s <= -NOISE,
              "G1 target scope VN1 improves by at least 0.10 pp on old validation": g1o <= -NOISE,
              "G2 full VN1 not worse on selection (tolerance 0.005 pp)": g2 <= 0.005,
              "G3 other 45 clients not worse by more than 0.10 pp (selection)": g3[0] <= 0.10,
              "G3 other 45 clients not worse by more than 0.10 pp (old validation)": g3[1] <= 0.10}
    for var, lab in (("no21", "2021 Q4"), ("no22", "2022 Q4")):
        passes[f"G4 gain survives without {lab} (delta < 0 and at least 25% of the full gain, selection)"] = bool(g4[var] < 0 and full_gain > 0 and -g4[var] >= 0.25 * full_gain)
    for y in (2021, 2022):
        passes[f"G5 gain survives excluding {y} origins (target scope delta at most -0.10 pp, selection)"] = bool(g5[y] <= -NOISE)
    rows = [[k, "pass" if v else "fail"] for k, v in passes.items()]
    single = {c: delta(sel, c) for c in ("Client 22", "Client 30")}
    both = all(v < 0 for v in single.values())
    res["gate"] = {"checks": passes, "g1_sel": g1s, "g1_old": g1o, "g2": g2, "g3": g3, "g4": g4, "g5": g5,
                   "single_client_selection_delta": single, "both_clients_improve_selection": both, "all_pass": all(passes.values())}
    md.append("\n### Pre-registered gate\n\n" + e7.md_table(["Check", "Result"], rows) +
              f"\n\nDeltas are After minus Before in percentage points: target scope {g1s:+.2f} (selection), {g1o:+.2f} (old validation); full VN1 selection {g2:+.2f}; other 45 clients {g3[0]:+.2f} (selection), {g3[1]:+.2f} (old validation); without 2021 Q4 {g4['no21']:+.2f}; without 2022 Q4 {g4['no22']:+.2f}; excluding 2021 origins {g5[2021]:+.2f}; excluding 2022 origins {g5[2022]:+.2f}."
              f"\n\nSingle-client check on selection (informational): Client 22 {single['Client 22']:+.2f}, Client 30 {single['Client 30']:+.2f}; both improve: {'yes' if both else 'no'}."
              f"\n\nAll checks pass: {'yes' if res['gate']['all_pass'] else 'no'}.")
    tables_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Kiểm tra tái lập bản đối chứng: kiểm tra cũ {ctrl['old_val']:.4f}, chọn mốc {ctrl['selection']:.4f}")
    print(f"Cổng: nhóm mục tiêu {g1s:+.2f} (chọn), {g1o:+.2f} (kiểm tra cũ); toàn bộ {g2:+.2f}; 45 client khác {g3[0]:+.2f}/{g3[1]:+.2f}")
    print("Tất cả điều kiện đạt:", "có" if res["gate"]["all_pass"] else "không")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "report"])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--pulled", type=Path)
    ap.add_argument("--tables-out", type=Path)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--redundancy", type=Path, default=None)
    a = ap.parse_args()
    if a.mode == "train":
        a.out.mkdir(parents=True, exist_ok=True)
        train(a.root, a.out)
    else:
        report(a.pulled, a.tables_out, a.json_out, a.redundancy)


if __name__ == "__main__":
    main()
