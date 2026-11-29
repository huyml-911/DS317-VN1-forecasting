"""E7.1 event-week flag for the global GBM (train-side only: selection origins and old validation origins).

Two modes.
  train  (Kaggle CPU): per-origin GBM training with and without the event-feature group, saves forecasts.
         python e7_1_event_flag.py train --root <bundle dir> --out <output dir>
  report (local, light): scores the saved forecasts and writes the English markdown tables and a JSON file.
         .venv/Scripts/python.exe -I scripts/e7_1_event_flag.py report --pulled <dir> --tables-out <md> --json-out <json>

Leakage guard: the bundle holds the long table bounded to week index 130 (2023-01-02) and only the 29 selection
origins are processed. Confirmation (22 origins) and old-test (2023) labels never enter this script.
Pre-registration: reports/2026-11-29_e7_1_event_week_flag.md.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

H = 13
LAG = 52                      # same calendar week one year earlier, in weekly steps
LUMP_X = 2.0                  # lump cell: revenue > 0 and at least 2 times the previous 13-week mean
EVENT_SHARE = 0.40            # event week: at least 40 percent of the active series of a warehouse lump together
EVENT_MIN_ACTIVE = 10         # and at least 10 active series
MAX_NEXT = 26                 # cap of weeks_to_next_event is MAX_NEXT + 1 (no event known inside 26 weeks)
SELECT = (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107,
          109, 111, 113, 115, 117, 118)
OLD_VAL = (79, 92, 105, 118)
assert len(SELECT) == 29 and max(SELECT) + H - 1 == 130
CONTROL_TARGET = {"old_val": 58.12, "selection": 64.05}
GROUP_NAMES = ("smooth", "erratic", "intermittent", "lumpy", "new")
START = pd.Timestamp("2020-07-06")
VARIANTS = ("full", "no21", "no22")                 # event info: all seasons, without 2021 Q4, without 2022 Q4
SEASON_YEAR = {"no21": 2021, "no22": 2022}
EV_FEATS = ("is_event", "wk_next", "prev_int", "q4")
# WH177 event weeks listed in reports/2026-11-29_train_era_client18_14_eda.md (sanity check of the rule).
WH177_EVENTS_EDA = ["2020-10-12", "2020-11-16", "2020-11-23", "2020-11-30", "2020-12-07", "2020-12-14", "2021-06-21",
                    "2021-11-22", "2021-11-29", "2021-12-06", "2021-12-13", "2022-07-11", "2022-11-21", "2022-11-28",
                    "2022-12-05", "2022-12-12"]


# ------------------------------------------------------------------ event rule (labels of week s and earlier only)
def compute_events(R: np.ndarray, wh: np.ndarray):
    """Per warehouse and week: event indicator EV (bool) and lump intensity (share of active series that lump)."""
    n, T = R.shape
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(R, axis=1)], axis=1)
    m13 = np.full((n, T), np.nan)
    m13[:, 13:] = (cs[:, 13:T] - cs[:, :T - 13]) / 13.0       # mean of weeks s-13 .. s-1
    with np.errstate(invalid="ignore"):
        lump = (R > 0) & (R >= LUMP_X * m13)
    n_wh = int(wh.max()) + 1
    act = np.zeros((n_wh, T))
    nl = np.zeros((n_wh, T))
    for s in range(T):
        act[:, s] = np.bincount(wh, weights=(R[:, s] > 0).astype(float), minlength=n_wh)
        nl[:, s] = np.bincount(wh, weights=lump[:, s].astype(float), minlength=n_wh)
    ok = (act >= EVENT_MIN_ACTIVE) & (np.arange(T)[None, :] >= 13)
    ev = ok & (nl >= EVENT_SHARE * np.maximum(act, 1))
    inten = np.where(ok, nl / np.maximum(act, 1), 0.0)
    return ev, inten


def season_mask(dates: pd.DatetimeIndex, year: int) -> np.ndarray:
    return np.asarray((dates.year == year) & (dates.month >= 10))


def make_tables(ev, inten, dates):
    """Event tables per variant: (EV, intensity, target mask over weeks 0 .. T+H-1)."""
    T = ev.shape[1]
    out = {"full": (ev, inten, np.zeros(len(dates), bool))}
    for name, year in SEASON_YEAR.items():
        win = season_mask(dates, year)
        e2, i2 = ev.copy(), inten.copy()
        e2[:, win[:T]] = False
        i2[:, win[:T]] = 0.0
        out[name] = (e2, i2, win)
    return out


def event_block(o, idx, wcode, tables, dates):
    """Features of the target weeks o .. o+H-1 for the series idx. Uses only EV/intensity at weeks < o."""
    n = len(idx)
    w = wcode[idx]
    tau = o + np.arange(H)
    L = tau - LAG
    ok = L >= 13
    Lc = np.where(ok, L, 0)
    q4 = np.asarray(dates[tau].month >= 10, dtype=np.float32)
    cols, mats = [], []
    for name, (ev, inten, target_mask) in tables.items():
        evw = ev[w]
        f_is = evw[:, Lc].astype(np.float32)
        f_int = inten[w][:, Lc].astype(np.float32)
        nxt = np.full((n, H), MAX_NEXT + 1.0, dtype=np.float32)
        for k in range(MAX_NEXT, -1, -1):
            s = L + k
            assert (s < o).all(), "event lookup must stay before the origin"
            valid_s = s >= 13
            hit = evw[:, np.where(valid_s, s, 0)] & valid_s[None, :]
            nxt = np.where(hit, np.float32(k), nxt)
        f_q4 = np.broadcast_to(q4[None, :], (n, H)).copy()
        for f in (f_is, f_int, nxt):
            f[:, ~ok] = np.nan
        hide = target_mask[tau]
        for f in (f_is, f_int, nxt, f_q4):
            f[:, hide] = np.nan
        for feat, f in zip(EV_FEATS, (f_is, nxt, f_int, f_q4)):
            cols.append(f"ev_{name}_{feat}")
            mats.append(f.reshape(-1))
    return cols, np.stack(mats, axis=1).astype(np.float32)


# ------------------------------------------------------------------ train mode (Kaggle)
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
    product = np.array([int(p[2]) for p in parts])
    print(f"E7.1: {N} series, {len(weeks)} weeks, seed 0, sklearn {sklearn.__version__}", flush=True)

    # Event tables from weeks <= 130 only; every lookup inside a feature stays before the origin.
    dates = pd.date_range(weeks[0], periods=len(weeks) + H, freq="7D")
    ev, inten = compute_events(D["R"], D["wh"])
    for o in (66, 100, 118):                                       # causality: events at weeks < o do not depend on later weeks
        ev_o, _ = compute_events(D["R"][:, :o], D["wh"])
        assert np.array_equal(ev_o[:, :o], ev[:, :o]), f"event rule leaks future labels at origin {o}"
    code_wh177 = np.unique(D["wh"][wh_id == 177])
    assert len(code_wh177) == 1
    got = [str(dates[s].date()) for s in np.flatnonzero(ev[code_wh177[0]])]
    assert got == WH177_EVENTS_EDA, got
    print(f"events: {int(ev.sum())} warehouse-weeks in {int(ev.any(axis=1).sum())} warehouses; WH177 rule matches the EDA list", flush=True)
    tables = make_tables(ev, inten, dates)
    np.savez_compressed(out / "meta.npz", ids=ids, client=client, wh_id=wh_id, product=product, wh_code=D["wh"],
                        ev=ev, inten=inten, dates=np.array([str(d.date()) for d in dates]),
                        revenue_le130=D["R"].sum(axis=1), keep=keep)
    (out / "trong_so_tron.json").write_text(json.dumps(weights), encoding="utf-8")

    original = v2.features

    def with_events(o, Dd, with_target):
        cols, X, y, idx, s = original(o, Dd, with_target)
        ecols, emat = event_block(o, idx, Dd["wh"], tables, dates)
        return cols + ecols, np.column_stack([X, emat]).astype(np.float32), y, idx, s

    v2.features = with_events
    t0 = time.time()
    needed = sorted(set(range(v2.TRAIN_MIN, max(SELECT) - H + 1, v2.TRAIN_STEP)) | set(SELECT))
    for i, t in enumerate(needed, 1):
        v2.cache_origin(t, D, t + H <= len(weeks))
        if i % 10 == 0 or i == len(needed):
            print(f"features {i}/{len(needed)} origins, {time.time() - t0:.0f}s", flush=True)
    event_cols = {name: [f"ev_{name}_{f}" for f in EV_FEATS] for name in VARIANTS}
    all_event = [c for cs in event_cols.values() for c in cs]
    base_cols = [c for c in v2.ALL if c not in all_event]
    assert base_cols == info["dac_trung"], "baseline feature list differs from the published model"
    assert v2.ALL == base_cols + all_event
    print(f"baseline features {len(base_cols)}; event columns {len(all_event)}", flush=True)

    def make_row(o):
        store = v2.init_store(o, D)
        group = base.series_state(o, D_cut)["group"]
        c2 = np.load(root / "c2" / f"o{o}.npy").astype(np.float64)
        return store, group, c2

    def vn1_of(store, group, c2, gbm):
        pred = blend(group, gbm, c2, store["fc"]["naive"], store["fc"]["tsb_a0.2"], weights)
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
    (out / "control_repro.json").write_text(json.dumps({"measured": repro, "target": CONTROL_TARGET,
                                                         "per_origin": control_vn1}, indent=1), encoding="utf-8")
    print(f"control reproduction: old validation {repro['old_val']:.4f} (target 58.12), selection {repro['selection']:.4f} (target 64.05)", flush=True)
    assert all(abs(repro[k] - CONTROL_TARGET[k]) < 0.006 for k in repro), "control does not reproduce the published scores"

    # Stage 2: treated variants. The only change is the extra column group (same code path, same rows, same seed).
    for i, o in enumerate(SELECT, 1):
        s0 = time.time()
        store, group, c2 = make_row(o)
        fits = {v: v2.fit_predict(o, base_cols + event_cols[v], cfg, N).astype(np.float32) for v in VARIANTS}
        np.savez_compressed(out / "du_bao" / f"o{o}.npz", gbm_control=control[o], gbm_full=fits["full"],
                            gbm_no21=fits["no21"], gbm_no22=fits["no22"], c2=c2.astype(np.float32),
                            naive=store["fc"]["naive"].astype(np.float32), tsb=store["fc"]["tsb_a0.2"].astype(np.float32),
                            group=group.astype(np.uint8), actual=store["actual"].astype(np.float32), valid=store["valid"])
        full_v = vn1_of(store, group, c2, fits["full"].astype(np.float64))
        print(f"treated {i:02d}/29 origin {o}: control {control_vn1[o]:.2f} -> full-event {full_v:.2f}, {time.time() - s0:.0f}s", flush=True)
        del store, fits
        gc.collect()
    print("DONE", flush=True)


# ------------------------------------------------------------------ report mode (local, light)
def cell_stats(err, act, mask):
    a = float(act[mask].sum())
    if a <= 0:
        return None
    e = err[mask]
    return float(np.abs(e).sum() / a * 100), float(e.sum() / a * 100)


class Pulled:
    def __init__(self, folder: Path):
        self.meta = np.load(folder / "meta.npz", allow_pickle=True)
        self.weights = json.loads((folder / "trong_so_tron.json").read_text(encoding="utf-8"))
        self.dates = pd.DatetimeIndex(self.meta["dates"])
        self.client, self.wh_id = self.meta["client"], self.meta["wh_id"]
        self.ev, self.wh_code = self.meta["ev"], self.meta["wh_code"]
        self.rev = self.meta["revenue_le130"]
        self.data = {}
        for o in SELECT:
            with np.load(folder / "du_bao" / f"o{o}.npz") as z:
                self.data[o] = {k: z[k] for k in z.files}
        self.pred = {}
        for o in SELECT:
            d = self.data[o]
            for var, key in (("control", "gbm_control"), ("full", "gbm_full"), ("no21", "gbm_no21"), ("no22", "gbm_no22")):
                self.pred[(var, o)] = blend(d["group"], d[key].astype(np.float64), d["c2"].astype(np.float64),
                                            d["naive"].astype(np.float64), d["tsb"].astype(np.float64), self.weights)

    def cells(self, o):
        return self.dates[o:o + H]

    def event_cells(self, o):
        """(N, H) bool: the target week was an event week of the series' warehouse (retrospective, evaluation strata only)."""
        return self.ev[self.wh_code][:, o:o + H]

    def stats(self, var, o, scope, week_mask=None, cell_mask=None):
        d = self.data[o]
        m = d["valid"] & scope[:, None]
        if week_mask is not None:
            m = m & week_mask[None, :]
        if cell_mask is not None:
            m = m & cell_mask
        err = self.pred[(var, o)] - d["actual"].astype(np.float64)
        return cell_stats(err, d["actual"].astype(np.float64), m)

    def agg(self, var, origins, scope, week_mask_fn=None, cell_mask_fn=None):
        rows = []
        for o in origins:
            r = self.stats(var, o, scope, None if week_mask_fn is None else week_mask_fn(o),
                           None if cell_mask_fn is None else cell_mask_fn(o))
            if r is not None:
                rows.append(r)
        if not rows:
            return None
        mae = float(np.mean([r[0] for r in rows]))
        bias = float(np.mean([r[1] for r in rows]))
        vn1 = float(np.mean([r[0] + abs(r[1]) for r in rows]))
        return {"mae": mae, "bias": bias, "vn1": vn1, "n": len(rows)}


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def f2(x):
    return "n/a" if x is None else f"{x:.2f}"


def d2(a, b):
    return "n/a" if a is None or b is None else f"{b - a:+.2f}"


def report(folder: Path, tables_out: Path, json_out: Path, saved_dir: Path | None):
    P = Pulled(folder)
    client, wh = P.client, P.wh_id
    rev = np.bincount(client, weights=P.rev, minlength=client.max() + 1)
    share = rev / rev.sum()
    top = [int(c) for c in np.argsort(-rev)[:10]]
    scopes = {"Full": np.ones(len(client), bool), "Other 45 clients": client != 0, "WH177": (client == 18) & (wh == 177),
              "Client 18 excl. WH177": (client == 18) & (wh != 177), "Client 18 (target scope)": client == 18,
              "Client 14": client == 14, "Top 10 contributors pooled": np.isin(client, top)}
    splits = {"old validation (4 origins)": OLD_VAL, "selection (29 origins)": SELECT}
    res, md = {}, []

    # reproduction check
    ctrl = {k: P.agg("control", origins, scopes["Full"])["vn1"] for k, origins in (("old_val", OLD_VAL), ("selection", SELECT))}
    res["control_repro"] = ctrl
    md.append("### Control reproduction\n\n" + md_table(["Split", "Published", "Recomputed control (same kernel)"],
                                                      [["Full VN1, old validation", "58.12", f"{ctrl['old_val']:.4f}"],
                                                       ["Full VN1, selection", "64.05", f"{ctrl['selection']:.4f}"]]))
    if saved_dir is not None:
        diffs = []
        keep = P.meta["keep"]
        for o in SELECT:
            with np.load(saved_dir / f"o{o}.npz") as z:
                saved = z["gbm"][keep].astype(np.float64)
            mine = P.data[o]["gbm_control"].astype(np.float64)
            diffs.append(float(np.abs(saved - mine).max() / max(np.abs(saved).max(), 1e-9)))
        res["control_gbm_vs_saved_max_rel_diff"] = max(diffs)
        md.append(f"\nMaximum relative difference between the recomputed control GBM and the saved baseline GBM (all 29 origins, bounded series): {max(diffs):.2e}.")

    # headline Before/After per split
    for sname, origins in splits.items():
        rows = []
        for scope, mask in scopes.items():
            b, a = P.agg("control", origins, mask), P.agg("full", origins, mask)
            res[f"{sname}|{scope}"] = {"before": b, "after": a}
            for metric, key in (("VN1", "vn1"), ("MAE", "mae"), ("Bias", "bias")):
                rows.append([f"{scope} {metric} ({sname.split(' (')[0]})", f2(b[key]), f2(a[key]), d2(b[key], a[key])])
        md.append(f"\n### Before and After, {sname}\n\nBefore is the control GBM inside the final group blend, After adds the event group (all values in percent). Client 0 is not scored: its labels are not trusted at these origins.\n\n" +
                  md_table(["Metric", "Before", "After", "After minus Before"], rows))

    # top 10 per client
    rows = []
    for c in top:
        m = client == c
        row = [f"Client {c}", f"{100 * share[c]:.1f}%"]
        for origins in (OLD_VAL, SELECT):
            b, a = P.agg("control", origins, m), P.agg("full", origins, m)
            row += [f2(b["vn1"]), f2(a["vn1"]), d2(b["vn1"], a["vn1"]), f2(b["bias"]), f2(a["bias"])]
        rows.append(row)
        res[f"top10|{c}"] = row
    md.append("\n### Top 10 contributors by revenue share (weeks up to 130)\n\nColumns per split: VN1 Before, VN1 After, delta, bias Before, bias After.\n\n" +
              md_table(["Client", "Revenue share", "Old val VN1 B", "A", "delta", "bias B", "bias A", "Sel VN1 B", "A", "delta", "bias B", "bias A"], rows))

    # quarterly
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
            for scope in ("Full", "Client 18 (target scope)", "WH177", "Client 14"):
                b = P.agg("control", os_, scopes[scope], wm)
                a = P.agg("full", os_, scopes[scope], wm)
                if b is None:
                    continue
                flag = " (fewer than 3 origins)" if len(os_) < 3 else ""
                rows.append([f"{y}Q{q}", scope, f"{len(os_)}{flag}", partial, f2(b["mae"]), f2(a["mae"]), f2(b["vn1"]), f2(a["vn1"]), d2(b["vn1"], a["vn1"])])
                res[f"quarter|{label}|{y}Q{q}|{scope}"] = {"n": len(os_), "before": b, "after": a}
        return md_table(["Target quarter", "Scope", "Origins", "Partial-horizon origins", "MAE Before", "MAE After", "VN1 Before", "VN1 After", "delta"], rows)
    md.append("\n### Quarterly (selection, 29 origins)\n\nWeekly errors are aggregated within origin and quarter with actual-revenue weights, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.\n\n" + quarter_table(SELECT, "selection"))
    md.append("\n### Quarterly (old validation, 4 origins)\n\n" + quarter_table(OLD_VAL, "oldval"))

    # event vs non-event
    rows = []
    for sname, origins in splits.items():
        for scope in ("Full", "Client 18 (target scope)", "WH177", "Client 18 excl. WH177", "Client 14"):
            for label, fn in (("event weeks", lambda o: P.event_cells(o)), ("non-event weeks", lambda o: ~P.event_cells(o))):
                b = P.agg("control", origins, scopes[scope], None, fn)
                a = P.agg("full", origins, scopes[scope], None, fn)
                if b is None:
                    continue
                rows.append([sname.split(" (")[0], scope, label, b["n"], f2(b["mae"]), f2(a["mae"]), f2(b["bias"]), f2(a["bias"]), f2(b["vn1"]), f2(a["vn1"]), d2(b["vn1"], a["vn1"])])
                res[f"event|{sname}|{scope}|{label}"] = {"before": b, "after": a}
    md.append("\n### Event versus non-event target weeks\n\nEvent cells are target weeks that are event weeks of the series' warehouse under the pre-registered rule (retrospective labelling for evaluation only). Each stratum is aggregated within origin, then averaged over the origins that contain it.\n\n" +
              md_table(["Split", "Scope", "Stratum", "Origins", "MAE B", "MAE A", "bias B", "bias A", "VN1 B", "VN1 A", "delta"], rows))

    # leave-one-season-out
    rows = []
    for sname, origins in splits.items():
        for scope in ("Client 18 (target scope)", "WH177", "Client 18 excl. WH177", "Client 14", "Full", "Other 45 clients"):
            b = P.agg("control", origins, scopes[scope])
            row = [sname.split(" (")[0], scope, f2(b["vn1"])]
            for var in ("full", "no21", "no22"):
                a = P.agg(var, origins, scopes[scope])
                row += [f2(a["vn1"]), d2(b["vn1"], a["vn1"])]
                res[f"loso|{sname}|{scope}|{var}"] = a
            rows.append(row)
    md.append("\n### Leave-one-season-out\n\nControl is unchanged. Columns: VN1 with all event info, without 2021 Q4 event info, without 2022 Q4 event info, each with its delta to the control.\n\n" +
              md_table(["Split", "Scope", "Control VN1", "All seasons", "delta", "No 2021 Q4", "delta", "No 2022 Q4", "delta"], rows))

    # origin-level wins for the target scope
    tgt = scopes["Client 18 (target scope)"]
    wins = {}
    for sname, origins in splits.items():
        diffs = []
        for o in origins:
            b, a = P.stats("control", o, tgt), P.stats("full", o, tgt)
            if b and a:
                diffs.append((a[0] + abs(a[1])) - (b[0] + abs(b[1])))
        wins[sname] = {"improved": int(sum(d < 0 for d in diffs)), "origins": len(diffs), "mean_delta": float(np.mean(diffs))}
    res["origin_wins_target"] = wins
    md.append("\n### Origin-level paired outcomes for the target scope (Client 18)\n\n" +
              md_table(["Split", "Origins improved", "Origins scored", "Mean delta VN1"],
                       [[k, v["improved"], v["origins"], f"{v['mean_delta']:+.2f}"] for k, v in wins.items()]))

    # gate
    def delta(split, scope, var="full"):
        origins = splits[split]
        b, a = P.agg("control", origins, scopes[scope]), P.agg(var, origins, scopes[scope])
        return a["vn1"] - b["vn1"]
    ov, sel = "old validation (4 origins)", "selection (29 origins)"
    g1_sel, g1_old = delta(sel, "Client 18 (target scope)"), delta(ov, "Client 18 (target scope)")
    g2 = delta(sel, "Full")
    g3 = (delta(sel, "Other 45 clients"), delta(ov, "Other 45 clients"))
    g4 = {}
    full_gain = -g1_sel
    for var in ("no21", "no22"):
        d = delta(sel, "Client 18 (target scope)", var)
        g4[var] = {"delta": d, "share_of_full_gain": (-d / full_gain) if full_gain > 0 else None}
    passes = {"G1 target scope VN1 improves on selection": g1_sel < 0, "G1 target scope VN1 improves on old validation": g1_old < 0,
              "G2 full VN1 not worse on selection (tolerance 0.005 pp)": g2 <= 0.005,
              "G3 other 45 clients not worse by more than 0.10 pp (selection)": g3[0] <= 0.10,
              "G3 other 45 clients not worse by more than 0.10 pp (old validation)": g3[1] <= 0.10}
    for var, lab in (("no21", "2021 Q4"), ("no22", "2022 Q4")):
        share_ = g4[var]["share_of_full_gain"]
        passes[f"G4 gain survives without {lab} event info (delta < 0 and at least 25% of the full gain, selection)"] = bool(g4[var]["delta"] < 0 and share_ is not None and share_ >= 0.25)
    rows = [[k, "pass" if v else "fail"] for k, v in passes.items()]
    res["gate"] = {"checks": passes, "g1_sel": g1_sel, "g1_old": g1_old, "g2": g2, "g3": g3, "g4": g4, "all_pass": all(passes.values())}
    md.append("\n### Pre-registered gate\n\n" + md_table(["Check", "Result"], rows) +
              f"\n\nDeltas are After minus Before in percentage points: target scope {g1_sel:+.2f} (selection), {g1_old:+.2f} (old validation); full VN1 selection {g2:+.2f}; other 45 clients {g3[0]:+.2f} (selection), {g3[1]:+.2f} (old validation); without 2021 Q4 {g4['no21']['delta']:+.2f}; without 2022 Q4 {g4['no22']['delta']:+.2f}.\n\nAll checks pass: {'yes' if res['gate']['all_pass'] else 'no'}.")
    tables_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Kiểm tra tái lập bản đối chứng: kiểm tra cũ {ctrl['old_val']:.4f}, chọn mốc {ctrl['selection']:.4f}")
    print(f"Cổng: nhóm mục tiêu {g1_sel:+.2f} (chọn), {g1_old:+.2f} (kiểm tra cũ); toàn bộ {g2:+.2f}; 45 client khác {g3[0]:+.2f}/{g3[1]:+.2f}")
    print("Tất cả điều kiện đạt:", "có" if res["gate"]["all_pass"] else "không")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "report"])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--pulled", type=Path)
    ap.add_argument("--tables-out", type=Path)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--saved", type=Path, default=None)
    a = ap.parse_args()
    if a.mode == "train":
        a.out.mkdir(parents=True, exist_ok=True)
        train(a.root, a.out)
    else:
        report(a.pulled, a.tables_out, a.json_out, a.saved)


if __name__ == "__main__":
    main()
