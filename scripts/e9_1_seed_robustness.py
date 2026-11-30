"""E9.1-S: seed robustness of E9.1 (fresh partial-horizon training rows). Train-side only: selection and old validation origins.

Two modes.
  train  (Kaggle CPU): for each seed, per-origin GBM with the control row rule and with the fresh-row rule, saves forecasts.
         python e9_1_seed_robustness.py train --root <bundle dir> --out <output dir> --seeds 1 2
  report (local, light): scores the saved forecasts of every seed and applies the pre-registered decision rule.
         .venv/Scripts/python.exe -I scripts/e9_1_seed_robustness.py report --seed-dirs 0=<dir> 1=<dir> 2=<dir> --tables-out <md> --json-out <json>

Single changed factor: the GBM seed v2.SEED. It feeds HistGradientBoostingRegressor(random_state) (validation split of the automatic
early stopping, histogram bin subsampling) and the per-origin row subsample default_rng(seed + o) when the 1.2M row cap binds.
Everything else is the same code path as scripts/e9_1_fresh_rows.py (imported, not copied).
Pre-registration: reports/2026-11-30_e9_1_seed_robustness.md.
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


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


E91 = _load("e9_1_fresh_rows", Path(__file__).resolve().parent / "e9_1_fresh_rows.py")
H, SELECT, OLD_VAL = E91.H, E91.SELECT, E91.OLD_VAL
REF_ORIGINS = (66, 79)          # cheap seed-0 reproduction check against the saved E9.1 forecasts

# Pre-registered decision rule (fixed before any seed 1 or 2 result exists).
RULE_EVERY_SEED_SEL = -0.10
RULE_MEAN_SEL = -0.50


# ------------------------------------------------------------------ train mode (Kaggle)
def train(root: Path, out: Path, seeds):
    import sklearn
    assert sklearn.__version__ == "1.8.0", sklearn.__version__
    sys.path.insert(0, str(root / "scripts"))
    b1 = E91.load_module("b1_thanh_phan", root / "thu_nghiem_toi_uu" / "b1_thanh_phan.py")
    v2 = b1.v2
    base = v2.base
    cfg = dict(b1.GBM["gbm"])
    assert cfg == {"loss": "poisson", "iters": 250, "lr": 0.07, "leaves": 63, "min_leaf": 100, "p": 0.5}, cfg
    weights = json.loads((root / "mo_hinh" / "trong_so_tron.json").read_text(encoding="utf-8"))
    info = json.loads((root / "mo_hinh" / "thong_tin_mo_hinh.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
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
    dates = np.array([str(d.date()) for d in pd.date_range(weeks[0], periods=len(weeks) + H, freq="7D")])
    print(f"E9.1-S: {N} series, {len(weeks)} weeks, seeds {list(seeds)}, sklearn {sklearn.__version__}", flush=True)

    t0 = time.time()
    needed = sorted(set(range(v2.TRAIN_MIN, max(SELECT), v2.TRAIN_STEP)) | set(SELECT))
    for i, t in enumerate(needed, 1):
        v2.cache_origin(t, D, t + H <= len(weeks))
        if i % 10 == 0 or i == len(needed):
            print(f"features {i}/{len(needed)} origins, {time.time() - t0:.0f}s", flush=True)
    assert v2.ALL == info["dac_trung"], "feature list differs from the published model"

    original_ts = v2.training_set
    fresh_ts = E91.make_training_set_fresh(v2)

    def make_row(o):
        store = v2.init_store(o, D)
        group = base.series_state(o, D_cut)["group"]
        c2 = np.load(root / "c2" / f"o{o}.npy").astype(np.float64)
        return store, group, c2

    def vn1_of(store, group, c2, gbm):
        pred = E91.blend(group, gbm, c2, store["fc"]["naive"], store["fc"]["tsb_a0.2"], weights)
        sc = base.score({0: store}, [0], lambda _: pred)
        return float(100 * (sc["wmape"] + abs(sc["bias"])))

    def fit_pair(o, seed):
        """Control and treated GBM forecasts at origin o for one seed (the only thing that changes between calls)."""
        v2.SEED = seed
        v2.training_set = original_ts
        c = v2.fit_predict(o, v2.ALL, cfg, N).astype(np.float32)
        v2.training_set = fresh_ts
        f = v2.fit_predict(o, v2.ALL, cfg, N).astype(np.float32)
        return c, f

    # Seed 0 reproduction check on two origins against the saved E9.1 forecasts (reported, never asserted).
    repro = {}
    for o in REF_ORIGINS:
        ref_path = root / "ref" / f"o{o}.npz"
        if not ref_path.exists():
            continue
        c, f = fit_pair(o, 0)
        with np.load(ref_path) as z:
            repro[str(o)] = {"max_abs_diff_control": float(np.abs(c - z["gbm_control"]).max()),
                             "max_abs_diff_fresh": float(np.abs(f - z["gbm_fresh"]).max()),
                             "exactly_equal": bool(np.array_equal(c, z["gbm_control"]) and np.array_equal(f, z["gbm_fresh"]))}
        print(f"seed 0 reproduction origin {o}: {repro[str(o)]}", flush=True)
    (out / "seed0_reproduction.json").write_text(json.dumps(repro, indent=1), encoding="utf-8")

    for seed in seeds:
        sdir = out / f"seed{seed}"
        (sdir / "du_bao").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(sdir / "meta.npz", ids=ids, client=client, wh_id=wh_id, revenue_le130=D["R"].sum(axis=1), keep=keep, dates=dates)
        (sdir / "trong_so_tron.json").write_text(json.dumps(weights), encoding="utf-8")
        for i, o in enumerate(SELECT, 1):
            s0 = time.time()
            store, group, c2 = make_row(o)
            c, f = fit_pair(o, seed)
            np.savez_compressed(sdir / "du_bao" / f"o{o}.npz", gbm_control=c, gbm_fresh=f, c2=c2.astype(np.float32),
                                naive=store["fc"]["naive"].astype(np.float32), tsb=store["fc"]["tsb_a0.2"].astype(np.float32),
                                group=group.astype(np.uint8), actual=store["actual"].astype(np.float32), valid=store["valid"])
            vc, vf = vn1_of(store, group, c2, c.astype(np.float64)), vn1_of(store, group, c2, f.astype(np.float64))
            print(f"seed {seed} {i:02d}/29 origin {o}: control {vc:.2f} -> fresh {vf:.2f}, {time.time() - s0:.0f}s", flush=True)
            del store, c, f
            gc.collect()
        print(f"SEED {seed} DONE", flush=True)
    print("DONE", flush=True)


# ------------------------------------------------------------------ report mode (local, light)
def quarter_rows(P, origins, scope):
    tq = {}
    for o in origins:
        for q in sorted(set(zip(P.cells(o).year, P.cells(o).quarter))):
            tq.setdefault(q, []).append(o)
    rows = []
    for (y, q), os_ in sorted(tq.items()):
        def wm(o, y=y, q=q):
            return np.array([(d.year == y and d.quarter == q) for d in P.cells(o)])
        partial = sum(1 for o in os_ if wm(o).sum() < H)
        b, a = P.agg("control", os_, scope, None, wm), P.agg("after", os_, scope, None, wm)
        if b is None:
            continue
        flag = " (fewer than 3 origins)" if len(os_) < 3 else ""
        rows.append([f"{y}Q{q}", f"{len(os_)}{flag}", partial, E91.f2(b["mae"]), E91.f2(a["mae"]), E91.f2(b["bias"]), E91.f2(a["bias"]),
                     E91.f2(b["vn1"]), E91.f2(a["vn1"]), E91.d2(b["vn1"], a["vn1"])])
    return rows


def report(seed_dirs: dict, tables_out: Path, json_out: Path):
    md, res = [], {"seeds": {}}
    summary = {}
    for seed, folder in sorted(seed_dirs.items()):
        P = E91.Pulled(folder, "gbm_fresh")
        client = P.client
        scopes = {"Full": np.ones(len(client), bool), "Client 0 (labels not trusted)": client == 0, "Other 45 clients": client != 0}
        r = {}
        for sname, origins in (("old validation (4 origins)", OLD_VAL), ("selection (29 origins)", SELECT)):
            rows = []
            for scope, mask in scopes.items():
                b, a = P.agg("control", origins, mask), P.agg("after", origins, mask)
                for metric, key in (("VN1", "vn1"), ("MAE", "mae"), ("Bias", "bias")):
                    rows.append([f"{scope} {metric}", E91.f2(b[key]), E91.f2(a[key]), E91.d2(b[key], a[key])])
                r[(sname, scope)] = (b, a)
            for scope in ("Full", "Other 45 clients"):
                b, a = P.agg("control", origins, scopes[scope], range(6)), P.agg("after", origins, scopes[scope], range(6))
                rows.append([f"{scope} bias h1-6", E91.f2(b["bias"]), E91.f2(a["bias"]), E91.d2(b["bias"], a["bias"])])
                r[(sname, scope + " h1-6")] = (b, a)
            diffs = []
            for o in origins:
                b, a = P.stats("control", o, scopes["Full"]), P.stats("after", o, scopes["Full"])
                diffs.append((a[0] + abs(a[1])) - (b[0] + abs(b[1])))
            r[(sname, "wins")] = (int(sum(d < 0 for d in diffs)), len(diffs))
            md.append(f"### Seed {seed}, {sname}\n\nBefore is the control GBM inside the final group blend, After adds the fresh partial-horizon rows (percent).\n"
                      f"Origins improved (full VN1): {r[(sname, 'wins')][0]} of {r[(sname, 'wins')][1]}.\n\n" +
                      E91.md_table(["Metric", "Before", "After", "After minus Before"], rows) + "\n")
        for sname, origins in (("selection", SELECT), ("old validation", OLD_VAL)):
            rows = quarter_rows(P, origins, scopes["Full"])
            md.append(f"#### Seed {seed}, quarterly by target quarter, full scope, {sname}\n\n" +
                      E91.md_table(["Target quarter", "Origins", "Partial-horizon origins", "MAE B", "MAE A", "bias B", "bias A", "VN1 B", "VN1 A", "delta"], rows) + "\n")
        summary[seed] = r
        res["seeds"][str(seed)] = {f"{k[0]}|{k[1]}": v for k, v in r.items()}

    S, O = "selection (29 origins)", "old validation (4 origins)"
    seeds = sorted(summary)
    def gain(seed, split, scope):
        b, a = summary[seed][(split, scope)]
        return a["vn1"] - b["vn1"]
    rows = []
    for seed in seeds:
        sr = summary[seed]
        rows.append([seed, E91.f2(sr[(S, "Full")][0]["vn1"]), E91.f2(sr[(S, "Full")][1]["vn1"]), f"{gain(seed, S, 'Full'):+.2f}",
                     f"{gain(seed, S, 'Other 45 clients'):+.2f}", f"{sr[(S, 'wins')][0]}/{sr[(S, 'wins')][1]}",
                     E91.f2(sr[(S, "Full h1-6")][0]["bias"]), E91.f2(sr[(S, "Full h1-6")][1]["bias"]),
                     E91.f2(sr[(S, "Other 45 clients h1-6")][0]["bias"]), E91.f2(sr[(S, "Other 45 clients h1-6")][1]["bias"])])
    sel_table = E91.md_table(["Seed", "Full VN1 Before (sel)", "Full VN1 After (sel)", "Gain full (sel)", "Gain other 45 (sel)", "Origins improved",
                              "Bias h1-6 full B", "A", "Bias h1-6 other 45 B", "A"], rows)
    rows = []
    for seed in seeds:
        sr = summary[seed]
        rows.append([seed, E91.f2(sr[(O, "Full")][0]["vn1"]), E91.f2(sr[(O, "Full")][1]["vn1"]), f"{gain(seed, O, 'Full'):+.2f}",
                     f"{gain(seed, O, 'Other 45 clients'):+.2f}", f"{sr[(O, 'wins')][0]}/{sr[(O, 'wins')][1]}",
                     E91.f2(sr[(O, "Full h1-6")][0]["bias"]), E91.f2(sr[(O, "Full h1-6")][1]["bias"]),
                     E91.f2(sr[(O, "Other 45 clients h1-6")][0]["bias"]), E91.f2(sr[(O, "Other 45 clients h1-6")][1]["bias"])])
    old_table = E91.md_table(["Seed", "Full VN1 Before (old val)", "Full VN1 After (old val)", "Gain full (old val)", "Gain other 45 (old val)", "Origins improved",
                              "Bias h1-6 full B", "A", "Bias h1-6 other 45 B", "A"], rows)

    g_sel = np.array([gain(s, S, "Full") for s in seeds])
    g_old = np.array([gain(s, O, "Full") for s in seeds])
    o45_sel = np.array([gain(s, S, "Other 45 clients") for s in seeds])
    o45_old = np.array([gain(s, O, "Other 45 clients") for s in seeds])
    stat_rows = []
    for name, g in (("Full VN1 gain, selection", g_sel), ("Full VN1 gain, old validation", g_old),
                    ("Other 45 gain, selection", o45_sel), ("Other 45 gain, old validation", o45_old)):
        stat_rows.append([name, f"{g.mean():+.2f}", f"{g.min():+.2f}", f"{g.max():+.2f}", f"{g.max() - g.min():.2f}", f"{g.std(ddof=1):.2f}" if len(g) > 1 else "n/a"])
    stats_table = E91.md_table(["Quantity (pp, After minus Before)", "Mean", "Min", "Max", "Range", "Std (n-1)"], stat_rows)

    full_seeds = seeds == [0, 1, 2]
    c1 = bool((g_sel <= RULE_EVERY_SEED_SEL).all())
    c2 = bool(g_sel.mean() <= RULE_MEAN_SEL)
    c3 = bool(g_old.mean() < 0)
    stable = full_seeds and c1 and c2 and c3
    rule_rows = [[f"Selection full-VN1 gain at most {RULE_EVERY_SEED_SEL:+.2f} for every seed " + str(list(zip(seeds, [f'{x:+.2f}' for x in g_sel]))), "pass" if c1 else "fail"],
                 [f"Selection mean gain over seeds at most {RULE_MEAN_SEL:+.2f} (mean {g_sel.mean():+.2f})", "pass" if c2 else "fail"],
                 [f"Old validation mean gain negative (mean {g_old.mean():+.2f})", "pass" if c3 else "fail"]]
    verdict = ("seed-stable" if stable else ("seed-unstable" if full_seeds else "incomplete (not all of seeds 0, 1, 2 present; no verdict)"))
    md.append("## Three-seed summary\n\n### Selection (29 origins)\n\n" + sel_table + "\n\n### Old validation (4 origins)\n\n" + old_table +
              "\n\n### Spread of the gain across seeds\n\n" + stats_table +
              "\n\n### Pre-registered decision rule\n\n" + E91.md_table(["Check", "Result"], rule_rows) + f"\n\nVerdict: **{verdict}**.\n")
    res["summary"] = {"seeds": seeds, "gain_sel_full": g_sel.tolist(), "gain_old_full": g_old.tolist(), "gain_sel_other45": o45_sel.tolist(),
                      "gain_old_other45": o45_old.tolist(), "rule": {"every_seed_sel": c1, "mean_sel": c2, "mean_old_negative": c3}, "verdict": verdict}
    tables_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    for s, gs, go in zip(seeds, g_sel, g_old):
        print(f"Hạt {s}: lợi ích VN1 toàn bộ {gs:+.2f} (chọn mốc), {go:+.2f} (kiểm tra cũ)")
    print(f"Trung bình chọn mốc {g_sel.mean():+.2f}, kiểm tra cũ {g_old.mean():+.2f}; khoảng dao động chọn mốc {g_sel.max() - g_sel.min():.2f}")
    print("Kết luận theo quy tắc đã đăng ký:", {"seed-stable": "ổn định theo hạt", "seed-unstable": "không ổn định theo hạt"}.get(verdict, verdict))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "report"])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--seed-dirs", nargs="+", help="seed=folder pairs, for example 0=dir0 1=dir1")
    ap.add_argument("--tables-out", type=Path)
    ap.add_argument("--json-out", type=Path)
    a = ap.parse_args()
    if a.mode == "train":
        train(a.root, a.out, a.seeds)
    else:
        report({int(p.split("=", 1)[0]): Path(p.split("=", 1)[1]) for p in a.seed_dirs}, a.tables_out, a.json_out)


if __name__ == "__main__":
    main()
