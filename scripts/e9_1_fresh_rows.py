"""E9.1 fresh partial-horizon training rows for the global GBM (train-side only: selection and old validation origins).

Two modes.
  train  (Kaggle CPU): per-origin GBM with the control row rule and with the fresh-row rule, saves forecasts.
         python e9_1_fresh_rows.py train --root <bundle dir> --out <output dir>
  report (local, light): scores the saved forecasts and writes English markdown tables and a JSON file.
         .venv/Scripts/python.exe -I scripts/e9_1_fresh_rows.py report --pulled <dir> --tables-out <md> --json-out <json>

Single changed factor: training-row eligibility. Control uses grid origins t <= o - 13 (all 13 horizons); the treated run also uses
grid origins o - 13 < t <= o - 1 restricted to horizons h <= o - t, so every label is observed before the origin.
Leakage guard: the bundle holds the long table bounded to week index 130 (2023-01-02); only the 29 selection origins are processed.
Pre-registration: reports/2026-11-30_e9_1_fresh_partial_horizon_rows.md.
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


# ------------------------------------------------------------------ fresh-row training set
def make_training_set_fresh(v2):
    """Return a drop-in replacement of v2.training_set that adds partial-horizon rows of grid origins in (o-13, o-1]."""
    def training_set_fresh(o, seed):
        rng = np.random.default_rng(seed + o)
        ts = list(range(v2.TRAIN_MIN, o, v2.TRAIN_STEP))               # grid origins t <= o - 1
        hidx = v2.ALL.index("h")
        masks, sizes = [], []
        for t in ts:
            hcol = np.load(os.path.join(v2.CACHE, f"X_{t}.npy"), mmap_mode="r")[:, hidx]
            m = np.asarray(hcol) <= (o - t)                            # h <= o - t: target week t + h - 1 <= o - 1
            if t <= o - H:
                assert m.all()                                         # full origins keep every horizon
            masks.append(m)
            sizes.append(m.size)
        frac = min(1.0, v2.MAX_ROWS / sum(int(m.sum()) for m in masks))
        Xs, ys, ws = [], [], []
        for t, m, size in zip(ts, masks, sizes):
            keep = np.flatnonzero((rng.random(size) < frac) & m) if frac < 1 else np.flatnonzero(m)
            Xs.append(np.load(os.path.join(v2.CACHE, f"X_{t}.npy"), mmap_mode="r")[keep])
            ys.append(np.load(os.path.join(v2.CACHE, f"y_{t}.npy"), mmap_mode="r")[keep])
            ws.append(np.repeat(np.load(os.path.join(v2.CACHE, f"s_{t}.npy")), H)[keep])
        return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws)
    return training_set_fresh


def leakage_test(v2, D, origins=(66, 100, 118)):
    """Eligible training rows at origin o must not change when every value at weeks >= o is replaced by random numbers."""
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
            h = X0[:, c0.index("h")]
            elig = h <= (o - t)
            assert np.array_equal(i0, i1) and np.array_equal(s0, s1), f"index or scale changed at origin {o}, t {t}"
            assert np.array_equal(X0, X1, equal_nan=True), f"features changed at origin {o}, t {t}"
            assert np.array_equal(y0[elig], y1[elig]), f"eligible labels changed at origin {o}, t {t}"
            n_rows += int(elig.sum())
            n_excluded_changed += int((y0[~elig] != y1[~elig]).sum())
        assert n_excluded_changed > 0, "the test is insensitive: excluded labels did not change"
        report[o] = {"eligible_rows_checked": n_rows, "excluded_labels_changed": n_excluded_changed}
        print(f"leakage test origin {o}: {n_rows} eligible rows unchanged; {n_excluded_changed} excluded labels changed (sensitivity)", flush=True)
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
    print(f"E9.1: {N} series, {len(weeks)} weeks, seed 0, sklearn {sklearn.__version__}", flush=True)
    np.savez_compressed(out / "meta.npz", ids=ids, client=client, wh_id=wh_id, revenue_le130=D["R"].sum(axis=1), keep=keep,
                        dates=np.array([str(d.date()) for d in pd.date_range(weeks[0], periods=len(weeks) + H, freq="7D")]))
    (out / "trong_so_tron.json").write_text(json.dumps(weights), encoding="utf-8")

    leak = leakage_test(v2, D)
    (out / "leakage_test.json").write_text(json.dumps(leak, indent=1), encoding="utf-8")

    t0 = time.time()
    needed = sorted(set(range(v2.TRAIN_MIN, max(SELECT), v2.TRAIN_STEP)) | set(SELECT))      # grid up to o - 1 and the origins
    for i, t in enumerate(needed, 1):
        v2.cache_origin(t, D, t + H <= len(weeks))
        if i % 10 == 0 or i == len(needed):
            print(f"features {i}/{len(needed)} origins, {time.time() - t0:.0f}s", flush=True)
    assert v2.ALL == info["dac_trung"], "feature list differs from the published model"
    print(f"features {len(v2.ALL)}", flush=True)

    original_ts = v2.training_set
    fresh_ts = make_training_set_fresh(v2)

    def make_row(o):
        store = v2.init_store(o, D)
        group = base.series_state(o, D_cut)["group"]
        c2 = np.load(root / "c2" / f"o{o}.npy").astype(np.float64)
        return store, group, c2

    def vn1_of(store, group, c2, gbm):
        pred = blend(group, gbm, c2, store["fc"]["naive"], store["fc"]["tsb_a0.2"], weights)
        sc = base.score({0: store}, [0], lambda _: pred)
        return float(100 * (sc["wmape"] + abs(sc["bias"])))

    # Stage 1: control (original row rule) for all selection origins, with the reproduction check before any treated fit.
    v2.training_set = original_ts
    control, control_vn1 = {}, {}
    for i, o in enumerate(SELECT, 1):
        s0 = time.time()
        store, group, c2 = make_row(o)
        control[o] = v2.fit_predict(o, v2.ALL, cfg, N).astype(np.float32)
        control_vn1[o] = vn1_of(store, group, c2, control[o].astype(np.float64))
        print(f"control {i:02d}/29 origin {o}: full VN1 {control_vn1[o]:.2f}, {time.time() - s0:.0f}s", flush=True)
        del store
        gc.collect()
    repro = {"old_val": float(np.mean([control_vn1[o] for o in OLD_VAL])), "selection": float(np.mean([control_vn1[o] for o in SELECT]))}
    (out / "control_repro.json").write_text(json.dumps({"measured": repro, "target": CONTROL_TARGET, "per_origin": control_vn1}, indent=1), encoding="utf-8")
    print(f"control reproduction: old validation {repro['old_val']:.4f} (target 58.12), selection {repro['selection']:.4f} (target 64.05)", flush=True)
    assert all(abs(repro[k] - CONTROL_TARGET[k]) < 0.006 for k in repro), "control does not reproduce the published scores"

    # Stage 2: treated (fresh-row rule). Only the training-row eligibility differs.
    v2.training_set = fresh_ts
    for i, o in enumerate(SELECT, 1):
        s0 = time.time()
        store, group, c2 = make_row(o)
        fresh = v2.fit_predict(o, v2.ALL, cfg, N).astype(np.float32)
        np.savez_compressed(out / "du_bao" / f"o{o}.npz", gbm_control=control[o], gbm_fresh=fresh, c2=c2.astype(np.float32),
                            naive=store["fc"]["naive"].astype(np.float32), tsb=store["fc"]["tsb_a0.2"].astype(np.float32),
                            group=group.astype(np.uint8), actual=store["actual"].astype(np.float32), valid=store["valid"])
        v = vn1_of(store, group, c2, fresh.astype(np.float64))
        print(f"treated {i:02d}/29 origin {o}: control {control_vn1[o]:.2f} -> fresh {v:.2f}, {time.time() - s0:.0f}s", flush=True)
        del store, fresh
        gc.collect()
    print("DONE", flush=True)


# ------------------------------------------------------------------ report mode (local, light)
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
                self.pred[(var, o)] = blend(d["group"], d[key].astype(np.float64), d["c2"].astype(np.float64),
                                            d["naive"].astype(np.float64), d["tsb"].astype(np.float64), self.weights)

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


def report(folder: Path, tables_out: Path, json_out: Path, after_key: str):
    P = Pulled(folder, after_key)
    client, wh = P.client, P.wh_id
    rev = np.bincount(client, weights=P.rev, minlength=client.max() + 1)
    top = [int(c) for c in np.argsort(-rev)[:10]]
    scopes = {"Full": np.ones(len(client), bool), "Client 0 (labels not trusted)": client == 0, "Other 45 clients": client != 0,
              "Top 10 pooled": np.isin(client, top), "Client 18": client == 18, "Client 22": client == 22, "Client 30": client == 30,
              "Client 14": client == 14, "WH177": (client == 18) & (wh == 177)}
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
        md.append(f"\n### Before and After, {sname}\n\nBefore is the control GBM inside the final group blend, After adds the fresh partial-horizon rows (percent).\n\n" +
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
    # origin-level paired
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

    # gate
    def vn1d(origins, scope):
        return P.agg("after", origins, scopes[scope])["vn1"] - P.agg("control", origins, scopes[scope])["vn1"]
    g1s, g1o, g2 = vn1d(SELECT, "Full"), vn1d(OLD_VAL, "Full"), vn1d(SELECT, "Full")
    g3s, g3o = vn1d(SELECT, "Other 45 clients"), vn1d(OLD_VAL, "Other 45 clients")
    no21 = tuple(o for o in SELECT if o >= 78)
    no22 = tuple(o for o in SELECT if o <= 76)
    g4a, g4b = vn1d(no21, "Full"), vn1d(no22, "Full")
    mech = {}
    for b_, cols in list(BUCKETS.items())[:2] + [("h1-6", (0, 1, 2, 3, 4, 5))]:
        b, a = P.agg("control", SELECT, scopes["Full"], cols), P.agg("after", SELECT, scopes["Full"], cols)
        mech[b_] = {"before": b["bias"], "after": a["bias"], "toward_zero": abs(a["bias"]) < abs(b["bias"])}
    passes = {"G1 full VN1 improves by at least 0.10 pp on selection": g1s <= -0.10, "G1 full VN1 improves by at least 0.10 pp on old validation": g1o <= -0.10,
              "G2 full VN1 on selection not worse (tolerance 0.005 pp)": g2 <= 0.005,
              "G3 other 45 clients not worse by more than 0.10 pp (selection)": g3s <= 0.10,
              "G3 other 45 clients not worse by more than 0.10 pp (old validation)": g3o <= 0.10,
              "G4 improvement of at least 0.10 pp without the 2021 origins (66 to 76 removed)": g4a <= -0.10,
              "G4 improvement of at least 0.10 pp without the 2022 origins (78 to 118 removed)": g4b <= -0.10,
              "G5 not applicable (not a calendar factor)": True}
    mech_ok = all(m["toward_zero"] for m in mech.values())
    rows = [[k, "pass" if v else "fail"] for k, v in passes.items()]
    rows += [[f"Mechanism (not gated): |bias| {k} falls on selection ({v['before']:+.2f} to {v['after']:+.2f})", "pass" if v["toward_zero"] else "fail"] for k, v in mech.items()]
    res["gate"] = {"checks": passes, "mechanism": mech, "mechanism_ok": mech_ok, "all_pass": all(passes.values()),
                   "deltas": {"g1_sel": g1s, "g1_old": g1o, "g3_sel": g3s, "g3_old": g3o, "g4_without_2021": g4a, "g4_without_2022": g4b}}
    md.append("\n### Pre-registered gate\n\n" + md_table(["Check", "Result"], rows) +
              f"\n\nDeltas (After minus Before, pp): full VN1 {g1s:+.2f} (selection), {g1o:+.2f} (old validation); other 45 clients {g3s:+.2f} / {g3o:+.2f}; without 2021 origins {g4a:+.2f}; without 2022 origins {g4b:+.2f}.\n\nAll gated checks pass: {'yes' if res['gate']['all_pass'] else 'no'}. Mechanism check passes: {'yes' if mech_ok else 'no'}.")
    tables_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Tái lập bản đối chứng: kiểm tra cũ {ctrl['old_val']:.4f}, chọn mốc {ctrl['selection']:.4f}")
    print(f"Toàn bộ VN1: {g1s:+.2f} (chọn mốc), {g1o:+.2f} (kiểm tra cũ); 45 client khác {g3s:+.2f}/{g3o:+.2f}; bỏ 2021 {g4a:+.2f}; bỏ 2022 {g4b:+.2f}")
    print("Cơ chế (độ lệch về 0):", {k: v["toward_zero"] for k, v in mech.items()})
    print("Tất cả điều kiện cổng đạt:", "có" if res["gate"]["all_pass"] else "không")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "report"])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--pulled", type=Path)
    ap.add_argument("--tables-out", type=Path)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--after-key", default="gbm_fresh")
    a = ap.parse_args()
    if a.mode == "train":
        a.out.mkdir(parents=True, exist_ok=True)
        train(a.root, a.out)
    else:
        report(a.pulled, a.tables_out, a.json_out, a.after_key)


if __name__ == "__main__":
    main()
