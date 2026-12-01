"""E13 pair B1: Bayesian hyperparameter tuning of the XGBoost engine (E9.1 rows on). Train side only.

Four modes.
  selftest (local, CPU XGBoost, synthetic data): tests of the label-access rule, the study mechanics, the evaluation, the report and the rules.
         python e13_pair_b1.py selftest
  tune     (Kaggle GPU): one Optuna study for one time-split fold (F: tune early block, check late block; R: the reverse).
         python e13_pair_b1.py tune --root <bundle dir> --out <output dir> --cache <cache dir> --fold F --device cuda
  evaluate (Kaggle GPU): Before (matched config file), fold F winner and fold R winner, seeds 0 to 2, per-origin forecasts.
         python e13_pair_b1.py evaluate --root <bundle dir> --out <output dir> --cache <cache dir> --configs-dir <dir> --device cuda
  report   (local, light): scores the saved forecasts, writes English tables and JSON, applies the pre-registered rules R1 to R4.
         python e13_pair_b1.py report --dirs <pulled output folders> --tables-out <md> --json-out <json>

Single changed factor: the hyperparameter set of the XGBoost GBM component. Pre-registration: reports/2026-12-01_e13_pair_b1.md.
Leakage guard: the bundle holds target weeks <= 130 only; only the 29 selection origins are processed; the tuning objective is computed from
the labels of the tuning block only, because labels reach the optimisation process only through a LabelVault that refuses other origins.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import importlib.util
import json
import os
import sys
import time
import warnings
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


A = load_module("e13_pair_a", HERE / "e13_pair_a.py")
P0, E91 = A.P0, A.E91

H, SELECT, OLD_VAL = E91.H, E91.SELECT, E91.OLD_VAL
SEEDS = (0, 1, 2)

# ------------------------------------------------------------------ pre-registered design (section 2 and 3 of the pre-registration)
EARLY = (66, 68, 70, 72, 74, 76, 78, 79)
LATE = (105, 107, 109, 111, 113, 115, 117, 118)
FOLDS = {"F": {"tune": EARLY, "check": LATE}, "R": {"tune": LATE, "check": EARLY}}
CARRIED_FOLD = "R"
N_TRIALS, N_STARTUP, SAMPLER_SEED = 30, 10, 20261201
OPTUNA_PIN = "4.5.0"
TUNE_ROUNDS, TUNE_PATIENCE = P0.B_ROUNDS, P0.B_PATIENCE                 # 1000 rounds, patience 20 (protocol 6.3)
SPACE = {"eta": ("float", 0.02, 0.20, True), "leaves": ("int", 15, 255, True), "m": ("int", 20, 2000, True),
         "lambda": ("float", 0.1, 100.0, True), "colsample": ("float", 0.5, 1.0, False)}
HP_KEYS = tuple(SPACE)
G2_TOL, G3_TOL, G4_MIN = A.G2_TOL, A.G3_TOL, A.G4_MIN
NOISE_FLOOR, R1_KEEP, R2_MULT, R4_MIN_SEEDS = 0.30, 0.5, 2.0, 2
EPS = 1e-9
DEFAULT_BUDGET_H = 8.0
LEAK_ORIGINS = {"F": (66,), "R": (66, 100, 118), "evaluate": (66, 100, 118)}


class CheckFoldAccess(AssertionError):
    """Raised when the tuning process asks for a label outside its tuning block."""


def needed_origins(tune_origins, extra=()):
    """Feature cache origins: the training grid below the largest tuning origin plus the tuning origins."""
    return sorted(set(range(30, max(tune_origins), 3)) | set(tune_origins) | set(extra))


def check_design():
    """Static consistency of the folds (fold blocks inside selection, disjoint, 13-week target gap)."""
    assert set(EARLY) | set(LATE) <= set(SELECT) and not set(EARLY) & set(LATE)
    gap_weeks = min(LATE) - (max(EARLY) + H - 1) - 1
    assert gap_weeks == 13, gap_weeks
    assert FOLDS["F"]["tune"] == FOLDS["R"]["check"] and FOLDS["R"]["tune"] == FOLDS["F"]["check"]
    assert max(SELECT) + H - 1 <= 130


# ------------------------------------------------------------------ matched configuration file
def load_matched(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    assert cfg["engine"] == "xgboost" and set(cfg["hp"]) == set(HP_KEYS), cfg
    for k, (kind, lo, hi, _) in SPACE.items():
        assert lo <= cfg["hp"][k] <= hi, f"matched {k}={cfg['hp'][k]} is outside the search range {lo} to {hi}"
    assert int(cfg["rounds"]) >= 1 and int(cfg["patience"]) >= 1 and float(cfg["max_delta_step"]) >= 0
    cfg["hp"] = {k: (int(v) if SPACE[k][0] == "int" else float(v)) for k, v in cfg["hp"].items()}
    return cfg


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------ labels reach the optimisation only through this vault
class LabelVault:
    def __init__(self, make_row, allowed, name):
        self._make_row, self.allowed, self.name, self.requested = make_row, frozenset(allowed), name, []

    def row(self, o):
        if o not in self.allowed:
            raise CheckFoldAccess(f"{self.name}: origin {o} is outside the allowed block {sorted(self.allowed)}")
        self.requested.append(o)
        return self._make_row(o)


def _no_labels(*a, **k):
    raise CheckFoldAccess("the fit context holds no label source; labels come only from the LabelVault")


class BCtx:
    """Fit context (rows, features, XGBoost) plus label-free scorers; it has no direct access to labels."""

    def __init__(self, fit_ctx, vn1_blend, vn1_gbm):
        self.fit, self.vn1_blend, self.vn1_gbm = fit_ctx, vn1_blend, vn1_gbm


# ------------------------------------------------------------------ host memory: release after every fit, log RSS, pause before the container kills the process
RSS_PAUSE_FRACTION = 0.85                                                      # pause (state PAUSED, journal kept) above this share of the container RAM limit


class MemoryPause(Exception):
    """Raised between fits when the process RSS passes the pause threshold; the study is paused and can be resumed from its journal."""


def mem_limit_mb():
    """Container RAM limit in MB: E13_RSS_LIMIT_MB if set, else the cgroup limit (v2 then v1), capped by the machine RAM."""
    env = os.environ.get("E13_RSS_LIMIT_MB")
    if env:
        return float(env)
    limit = float("inf")
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(path).read_text().strip()
            if raw.isdigit():
                limit = min(limit, int(raw) / 2 ** 20)
        except OSError:
            pass
    try:
        import psutil
        limit = min(limit, psutil.virtual_memory().total / 2 ** 20)
    except Exception:
        pass
    return limit


def release_memory():
    """Collect the reference cycles that keep each fit's Booster and DMatrix alive, then hand freed heap pages back to the OS (glibc)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def check_memory(where, limit_mb=None, fraction=RSS_PAUSE_FRACTION):
    """Return the current RSS in MB; raise MemoryPause when it exceeds fraction of the limit even after a release."""
    rss = P0.rss_mb()
    limit = mem_limit_mb() if limit_mb is None else limit_mb
    if rss > fraction * limit:
        release_memory()
        rss = P0.rss_mb()
        if rss > fraction * limit:
            raise MemoryPause(f"{where}: RSS {rss:.0f} MB above {fraction:.0%} of the {limit:.0f} MB limit")
    return rss


# ------------------------------------------------------------------ one XGBoost fit and forecast
def fit_forecast(bctx, o, seed, hp, rounds, patience, mds0, with_hash=False):
    """Forecast of the GBM component at origin o (same path as pair A fit_xgb, hyperparameters as arguments)."""
    ctx = bctx.fit
    t0 = time.perf_counter()
    prep = P0.prepare(ctx.rows, o, seed, ctx.ci)
    t_rows = time.perf_counter() - t0
    hashes = P0.prep_hashes(prep) if with_hash else {"n": int(len(prep.y))}
    data = P0.XgbData(prep, seed, ctx.cat_idx)
    del prep
    Xo = np.load(os.path.join(ctx.v2.CACHE, f"X_{o}.npy"))
    idx, s = np.load(os.path.join(ctx.v2.CACHE, f"idx_{o}.npy")), np.load(os.path.join(ctx.v2.CACHE, f"s_{o}.npy"))
    mds, fallback = float(mds0), False
    t0 = time.perf_counter()
    bst, fit = P0.xgb_fit(data, hp, seed, ctx.device, rounds, patience, mds)
    fc, t_pred, unseen = P0.xgb_predict(bst, data, Xo[:, ctx.ci], s)
    if not (np.isfinite(fc).all() and (fc >= 0).all()) and mds == 0.0:
        mds, fallback = 0.7, True                                              # label-free fallback of the protocol, flagged
        bst, fit = P0.xgb_fit(data, hp, seed, ctx.device, rounds, patience, mds)
        fc, t_pred, unseen = P0.xgb_predict(bst, data, Xo[:, ctx.ci], s)
    ok = bool(np.isfinite(fc).all() and (fc >= 0).all())
    total = t_rows + data.t_build + (time.perf_counter() - t0)
    out = np.zeros((ctx.N, H))
    out[idx] = fc
    info = {"seed": seed, "origin": o, "t_total": total, "t_rows": t_rows, "t_build": data.t_build, "t_boost": fit["t_boost"], "n_trees": fit["n_trees"],
            "stopped_early": fit["stopped_early"], "hash": hashes, "rows": hashes["n"], "finite_nonneg": ok, "max_delta_step_used": mds,
            "fallback_used": fallback, "unseen_category_cells": unseen, "max_delta_step_config": P0.config_mds(bst)}
    del data, bst, Xo
    release_memory()                                                           # the Booster and DMatrix sit in reference cycles; free them now
    return out.astype(np.float32), info


def trial_objective(bctx, vault, hp, origins, rounds, patience, mds0, seed=0):
    """Mean over the tuning origins of the full VN1 of the published-weight blend (and, for logging only, of the GBM alone)."""
    per, gper, trees, secs, fallbacks = [], [], [], [], 0
    t0 = time.time()
    rss_max = 0.0
    for o in origins:
        gbm, info = fit_forecast(bctx, o, seed, hp, rounds, patience, mds0)
        rss_max = max(rss_max, check_memory(f"after the fit at origin {o}"))
        if not info["finite_nonneg"]:
            return {"value": float("nan"), "reason": f"non-finite forecast at origin {o}", "seconds": time.time() - t0}
        store, group, c2 = vault.row(o)
        per.append(bctx.vn1_blend(store, group, c2, gbm.astype(np.float64)))
        gper.append(bctx.vn1_gbm(store, gbm.astype(np.float64)))
        trees.append(info["n_trees"])
        fallbacks += int(info["fallback_used"])
        del store, gbm
    return {"value": float(np.mean(per)), "per_origin": [float(x) for x in per], "gbm_alone_mean": float(np.mean(gper)), "trees_mean": float(np.mean(trees)),
            "fallbacks": fallbacks, "seconds": time.time() - t0, "rss_mb_max": rss_max}


# ------------------------------------------------------------------ the Optuna study (resumable)
def suggest_hp(trial):
    hp = {}
    for k, (kind, lo, hi, log) in SPACE.items():
        hp[k] = trial.suggest_int(k, lo, hi, log=log) if kind == "int" else trial.suggest_float(k, lo, hi, log=log)
    return hp


def make_storage(path):
    from optuna.storages import JournalStorage
    try:
        from optuna.storages.journal import JournalFileBackend
    except ImportError:                                                         # older Optuna releases
        from optuna.storages import JournalFileStorage as JournalFileBackend
    return JournalStorage(JournalFileBackend(str(path)))


def jdump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def run_study(fold, bctx, vault, out, matched, n_trials=N_TRIALS, rounds=TUNE_ROUNDS, patience=TUNE_PATIENCE, time_budget_s=None, t_start=None,
              log=print, objective_fn=None):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    TS = optuna.trial.TrialState
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tune_origins = FOLDS[fold]["tune"]
    assert tuple(sorted(vault.allowed)) == tuple(sorted(tune_origins)), "the label vault must hold exactly the tuning block"
    t_start = time.time() if t_start is None else t_start
    sampler = optuna.samplers.TPESampler(seed=SAMPLER_SEED, n_startup_trials=N_STARTUP, multivariate=True)
    study = optuna.create_study(study_name=f"e13_b1_fold{fold}", storage=make_storage(out / f"study_fold_{fold}.journal"), sampler=sampler,
                                direction="minimize", load_if_exists=True)
    rlog_path = out / f"resume_log_fold_{fold}.json"
    rlog = json.loads(rlog_path.read_text(encoding="utf-8")) if rlog_path.exists() else {"crashed_trials": [], "sessions": []}
    session = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "counted_at_start": None, "stale_running": []}
    for t in study.get_trials(deepcopy=True):                                   # a trial left running by an ended session
        if t.state == TS.RUNNING:
            study.tell(t.number, state=TS.FAIL)
            rlog["crashed_trials"].append(t.number)
            session["stale_running"].append({"number": t.number, "params": t.params})
            if len(t.params) == len(SPACE):
                study.enqueue_trial(t.params)
    if not study.get_trials(deepcopy=False):
        study.enqueue_trial(dict(matched["hp"]))                                # trial 0 is the control point
    counted = lambda: sum(1 for t in study.get_trials(deepcopy=False) if t.state in (TS.COMPLETE, TS.FAIL) and t.number not in rlog["crashed_trials"])
    session["counted_at_start"] = counted()
    rlog["sessions"].append(session)
    jdump(rlog_path, rlog)
    log(f"fold {fold}: study with {session['counted_at_start']} counted trials, stale running {len(session['stale_running'])}, optuna {optuna.__version__}", flush=True)
    longest = 0.0
    objective_fn = objective_fn or trial_objective
    paused = mem_paused = False
    while counted() < n_trials:
        if time_budget_s is not None and longest > 0 and (time.time() - t_start) + 1.25 * longest > time_budget_s:
            paused = True
            log(f"fold {fold}: time guard, pausing after {counted()} counted trials (longest trial {longest:.0f}s)", flush=True)
            break
        try:
            check_memory("before a trial")
        except MemoryPause as e:
            paused = mem_paused = True
            log(f"fold {fold}: memory guard, pausing after {counted()} counted trials ({e})", flush=True)
            break
        trial = study.ask()
        hp = suggest_hp(trial)
        try:
            res = objective_fn(bctx, vault, hp, tune_origins, rounds, patience, matched["max_delta_step"])
        except MemoryPause as e:                                                # the trial stays RUNNING in the journal; the next session re-runs it
            paused = mem_paused = True
            log(f"fold {fold}: memory guard, pausing inside trial {trial.number} ({e}); the trial will be re-run on resume", flush=True)
            break
        longest = max(longest, res["seconds"])
        trial.set_user_attr("detail", res)
        if np.isfinite(res["value"]):
            study.tell(trial, res["value"])
        else:
            study.tell(trial, state=TS.FAIL)
        log(f"fold {fold} trial {trial.number:2d}: objective {res['value']:.3f}, GBM alone {res.get('gbm_alone_mean', float('nan')):.3f}, "
            f"trees {res.get('trees_mean', float('nan')):.0f}, {res['seconds']:.0f}s, RSS {P0.rss_mb():.0f} MB (max in trial {res.get('rss_mb_max', float('nan')):.0f}), {hp}", flush=True)
        release_memory()
    return finish_study(fold, study, out, n_trials, paused, rlog, t_start, vault, TS, mem_paused)


def finish_study(fold, study, out, n_trials, paused, rlog, t_start, vault, TS, mem_paused=False):
    trials = []
    for t in study.get_trials(deepcopy=True):
        trials.append({"number": t.number, "state": t.state.name, "value": t.value, "params": t.params, "detail": t.user_attrs.get("detail"),
                       "crashed": t.number in rlog["crashed_trials"]})
    n_counted = sum(1 for t in trials if t["state"] in ("COMPLETE", "FAIL") and not t["crashed"])
    done = [t for t in trials if t["state"] == "COMPLETE"]
    status = "COMPLETE" if n_counted >= n_trials else "PAUSED"
    state = {"fold": fold, "status": status, "n_counted": n_counted, "n_complete": len(done), "n_failed": n_counted - len(done), "paused_by_time_guard": paused and not mem_paused, "paused_by_memory_guard": mem_paused,
             "elapsed_s": time.time() - t_start, "tuning_origins": list(FOLDS[fold]["tune"]), "labels_requested_origins": sorted(set(vault.requested)),
             "sampler": {"seed": SAMPLER_SEED, "n_startup_trials": N_STARTUP, "multivariate": True}, "n_trials": n_trials}
    jdump(out / f"trials_fold_{fold}.json", trials)
    jdump(out / f"tune_state_fold_{fold}.json", state)
    if status == "COMPLETE":
        best = min(done, key=lambda t: (t["value"], t["number"]))
        rand_best = min((t for t in done if t["number"] < N_STARTUP), key=lambda t: (t["value"], t["number"]), default=None)
        tpe_best = min((t for t in done if t["number"] >= N_STARTUP), key=lambda t: (t["value"], t["number"]), default=None)
        jdump(out / f"best_fold_{fold}.json", {"fold": fold, "trial_number": best["number"], "value": best["value"], "params": best["params"],
                                              "best_random_start": rand_best and {"number": rand_best["number"], "value": rand_best["value"]},
                                              "best_tpe": tpe_best and {"number": tpe_best["number"], "value": tpe_best["value"]},
                                              "trial0_value": next((t["value"] for t in trials if t["number"] == 0), None),
                                              "journal_sha256": sha_file(out / f"study_fold_{fold}.journal"), "n_counted": n_counted})
    return state


# ------------------------------------------------------------------ evaluation stage (Before, fold F winner, fold R winner)
def load_configs(configs_dir):
    cfgs = {}
    for fold in ("F", "R"):
        found = sorted(Path(configs_dir).rglob(f"best_fold_{fold}.json"))
        assert len(found) == 1, f"expected one best_fold_{fold}.json under {configs_dir}, found {found}"
        c = json.loads(found[0].read_text(encoding="utf-8"))
        assert c["fold"] == fold and c["n_counted"] >= N_TRIALS and set(c["params"]) == set(HP_KEYS), f"fold {fold} study is not complete"
        c["hp"] = {k: (int(c["params"][k]) if SPACE[k][0] == "int" else float(c["params"][k])) for k in HP_KEYS}
        c["sha256"] = sha_file(found[0])
        cfgs[fold] = c
    return cfgs


def variant_plan(matched, cfgs, rounds=TUNE_ROUNDS, patience=TUNE_PATIENCE):
    return {"before": {"hp": matched["hp"], "rounds": int(matched["rounds"]), "patience": int(matched["patience"]), "origins": tuple(SELECT)},
            "R": {"hp": cfgs["R"]["hp"], "rounds": rounds, "patience": patience, "origins": tuple(SELECT)},
            "F": {"hp": cfgs["F"]["hp"], "rounds": rounds, "patience": patience, "origins": tuple(EARLY) + tuple(LATE)}}


def run_evaluate(bctx, vault, out, matched, plan, seeds=SEEDS, log=print):
    out = Path(out)
    row_hash = {}
    for name, v in plan.items():
        for seed in seeds:
            d = out / "variants" / name / f"seed{seed}"
            d.mkdir(parents=True, exist_ok=True)
            ck = d / "checks.json"
            infos = json.loads(ck.read_text(encoding="utf-8")) if ck.exists() else {}
            for o in v["origins"]:
                if str(o) in infos and (d / f"o{o}.npz").exists():
                    row_hash.setdefault((seed, o), infos[str(o)]["hash"])
                    continue
                s0 = time.time()
                gbm, info = fit_forecast(bctx, o, seed, v["hp"], v["rounds"], v["patience"], matched["max_delta_step"], with_hash=True)
                if not info["finite_nonneg"]:
                    raise SystemExit(f"E13 B1 STOP: non-finite forecast of variant {name} at origin {o} seed {seed} after the label-free fallback.")
                h = row_hash.setdefault((seed, o), info["hash"])
                assert h == info["hash"], f"training rows differ between variants at origin {o} seed {seed}"
                store, group, c2 = vault.row(o)
                info["vn1_blend"] = bctx.vn1_blend(store, group, c2, gbm.astype(np.float64))
                sh = out / "shared" / f"o{o}.npz"
                if not sh.exists():
                    sh.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(sh, c2=c2.astype(np.float32), naive=store["fc"]["naive"].astype(np.float32), tsb=store["fc"]["tsb_a0.2"].astype(np.float32),
                                        group=np.asarray(group).astype(np.uint8), actual=store["actual"].astype(np.float32), valid=store["valid"])
                np.savez_compressed(d / f"o{o}.npz", gbm=gbm)
                infos[str(o)] = info
                jdump(ck, infos)
                log(f"{name:6s} seed {seed} origin {o:3d}: full VN1 {info['vn1_blend']:.2f}, rows {info['rows']}, trees {info['n_trees']}, {time.time() - s0:.0f}s", flush=True)
                del store, gbm
    log("evaluation fits done", flush=True)


# ------------------------------------------------------------------ real-data contexts (Kaggle)
def real_setup(root: Path, cache: Path, device, needed, leak_origins, out: Path):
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
    v2.CACHE = str(cache)
    Path(v2.CACHE).mkdir(parents=True, exist_ok=True)
    D_cut, ids, weeks, _ = base.load_data()
    D = b1.lich_su_tu_tuan_ban_dau(D_cut, ids, weeks)
    keep = np.load(root / "meta" / "keep_idx.npy")
    N = len(ids)
    assert N == len(keep) and len(weeks) == 131 and weeks[-1] == pd.Timestamp("2023-01-02"), (N, len(weeks))
    assert tuple(base.VAL_ORIGINS) == OLD_VAL and max(SELECT) == 118 and tuple(SELECT) == tuple(E91.SELECT)
    leak = E91.leakage_test(v2, D, origins=leak_origins)
    jdump(out / "leakage_test.json", leak)
    t0 = time.time()
    for i, t in enumerate(needed, 1):
        v2.cache_origin(t, D, t + H <= len(weeks))
        if i % 10 == 0 or i == len(needed):
            print(f"features {i}/{len(needed)} origins, {time.time() - t0:.0f}s", flush=True)
    assert v2.ALL == info["dac_trung"], "feature list differs from the published model"

    def make_row(o):
        store = v2.init_store(o, D)
        group = base.series_state(o, D_cut)["group"]
        c2 = np.load(root / "c2" / f"o{o}.npy").astype(np.float64)
        return store, group, c2

    def vn1_blend(store, group, c2, gbm):
        pred = E91.blend(group, gbm, c2, store["fc"]["naive"], store["fc"]["tsb_a0.2"], weights)
        sc = base.score({0: store}, [0], lambda _: pred)
        return float(100 * (sc["wmape"] + abs(sc["bias"])))

    def vn1_gbm(store, gbm):
        sc = base.score({0: store}, [0], lambda _: gbm)
        return float(100 * (sc["wmape"] + abs(sc["bias"])))

    fit_ctx = A.Ctx(v2, cfg, N, _no_labels, _no_labels, device, False, {})
    parts = [str(x).split("_") for x in ids]
    meta = (ids, np.array([int(p[0]) for p in parts]), np.array([int(p[1]) for p in parts]), D["R"].sum(axis=1), keep,
            np.array([str(d.date()) for d in pd.date_range(weeks[0], periods=len(weeks) + H, freq="7D")]), weights)
    return BCtx(fit_ctx, vn1_blend, vn1_gbm), make_row, meta


def tune_real(root, out, cache, fold, device, time_budget_h):
    import optuna
    assert optuna.__version__ == OPTUNA_PIN, f"Optuna {optuna.__version__} differs from the pinned {OPTUNA_PIN}"
    t_start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"fold": fold, "device": device, "env": P0.env_record(), "optuna": optuna.__version__, "tuning_origins": list(FOLDS[fold]["tune"])}
    if device == "cuda":
        manifest["gpu"] = P0.gpu_gate()
    matched = load_matched(root / "config" / "matched_config.json")
    manifest["matched"] = matched
    tune_o = FOLDS[fold]["tune"]
    bctx, make_row, _ = real_setup(root, cache, device, needed_origins(tune_o), LEAK_ORIGINS[fold], out)
    assert max(needed_origins(tune_o)) <= max(tune_o), "the tuning cache must not reach beyond the tuning block"
    vault = LabelVault(make_row, tune_o, f"fold {fold} tuning block")
    state = run_study(fold, bctx, vault, out, matched, time_budget_s=time_budget_h * 3600.0, t_start=t_start)
    manifest["state"] = state
    manifest["script_sha256"] = {n: sha_file(HERE / n) for n in ("e13_pair_b1.py", "e13_pair_a.py", "e13_p0_probe.py", "e9_1_fresh_rows.py")}
    jdump(out / f"run_manifest_tune_{fold}.json", manifest)
    print(f"DONE {state['status']}", flush=True)


def evaluate_real(root, out, cache, configs_dir, device):
    t_start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"device": device, "env": P0.env_record()}
    if device == "cuda":
        manifest["gpu"] = P0.gpu_gate()
    matched = load_matched(root / "config" / "matched_config.json")
    cfgs = load_configs(configs_dir)
    bctx, make_row, meta = real_setup(root, cache, device, needed_origins(SELECT), LEAK_ORIGINS["evaluate"], out)
    A.write_meta(out, *meta)
    vault = LabelVault(make_row, SELECT, "evaluation (selection origins)")
    plan = variant_plan(matched, cfgs)
    manifest.update({"matched": matched, "configs": {f: {"hp": c["hp"], "trial_number": c["trial_number"], "sha256": c["sha256"]} for f, c in cfgs.items()},
                     "plan": {k: {"hp": v["hp"], "rounds": v["rounds"], "patience": v["patience"], "origins": list(v["origins"])} for k, v in plan.items()}})
    run_evaluate(bctx, vault, out, matched, plan)
    manifest["t_total"] = time.time() - t_start
    manifest["script_sha256"] = {n: sha_file(HERE / n) for n in ("e13_pair_b1.py", "e13_pair_a.py", "e13_p0_probe.py", "e9_1_fresh_rows.py")}
    jdump(out / "run_manifest_evaluate.json", manifest)
    print("DONE", flush=True)


# ------------------------------------------------------------------ report mode (local, light)
class PulledB(E91.Pulled):
    """One seed: shared per-origin arrays plus the GBM forecast of each variant, each blended with the published weights."""

    def __init__(self, meta, weights, shared, variant_dirs):
        self.meta, self.weights = meta, weights
        self.dates = pd.DatetimeIndex(meta["dates"])
        self.client, self.wh_id, self.rev = meta["client"], meta["wh_id"], meta["revenue_le130"]
        self.data, self.pred = shared, {}
        for var, d in variant_dirs.items():
            for f in sorted(Path(d).glob("o*.npz")):
                o = int(f.stem[1:])
                with np.load(f) as z:
                    g = z["gbm"].astype(np.float64)
                s = shared[o]
                self.pred[(var, o)] = E91.blend(s["group"], g, s["c2"].astype(np.float64), s["naive"].astype(np.float64), s["tsb"].astype(np.float64), weights)


def mean_agg_v(Ps, bv, av, origins, scope, cols=None, wm=None):
    rb = [P.agg(bv, origins, scope, cols, wm) for P in Ps]
    ra = [P.agg(av, origins, scope, cols, wm) for P in Ps]
    if any(r is None for r in rb + ra):
        return None, None
    avg = lambda L: {k: float(np.mean([r[k] for r in L])) for k in ("mae", "bias", "vn1")} | {"n": L[0]["n"]}
    return avg(rb), avg(ra)


def gain_v(Ps, bv, av, origins, scope):
    """Per-seed paired full-VN1 gain (After minus Before) and its mean over the seeds."""
    per = []
    for P in Ps:
        b, a = P.agg(bv, origins, scope), P.agg(av, origins, scope)
        per.append(a["vn1"] - b["vn1"])
    return float(np.mean(per)), per


def sd(g):
    return float(np.std(g, ddof=1)) if len(g) > 1 else float("nan")


def noise_floor(per_seed):
    return max(NOISE_FLOOR, sd(per_seed) if len(per_seed) > 1 else NOISE_FLOOR)


def decide_b1(TF, CF, TR, CR, sF, sR, gates_ok, n_seeds_improved):
    """Pre-registered rules R1 to R4 (section 5.3 of the pre-registration)."""
    r1 = {"F": TF < 0 and CF <= R1_KEEP * TF + EPS, "R": TR < 0 and CR <= R1_KEEP * TR + EPS}
    r2 = {"F": CF <= -R2_MULT * sF + EPS, "R": CR <= -R2_MULT * sR + EPS}
    rules = {"R1": all(r1.values()), "R2": all(r2.values()), "R3": bool(gates_ok), "R4": n_seeds_improved >= R4_MIN_SEEDS}
    failed = [k for k, v in rules.items() if not v]
    verdict = "PASS (carry the fold R configuration to stage E)" if not failed else f"DID NOT HELP (failed: {', '.join(failed)})"
    return {"R1_by_fold": r1, "R2_by_fold": r2, "rules": rules, "failed": failed, "verdict": verdict}


def quarter_rows_v(Ps, bv, av, origins, scope):
    P_ = Ps[0]
    tq = {}
    for o in origins:
        for q in sorted(set(zip(P_.cells(o).year, P_.cells(o).quarter))):
            tq.setdefault(q, []).append(o)
    rows = []
    for (y, q), os_ in sorted(tq.items()):
        def wm(o, y=y, q=q):
            return np.array([(d.year == y and d.quarter == q) for d in P_.cells(o)])
        partial = sum(1 for o in os_ if wm(o).sum() < H)
        b, a = mean_agg_v(Ps, bv, av, os_, scope, None, wm)
        if b is None:
            continue
        flag = " (fewer than 3 origins)" if len(os_) < 3 else ""
        rows.append([f"{y}Q{q}", f"{len(os_)}{flag}", partial, E91.f2(b["mae"]), E91.f2(a["mae"]), E91.f2(b["bias"]), E91.f2(a["bias"]),
                     E91.f2(b["vn1"]), E91.f2(a["vn1"]), E91.d2(b["vn1"], a["vn1"])])
    return rows


def find_one(dirs, pattern):
    for d in dirs:
        for f in sorted(Path(d).rglob(pattern)):
            return f
    return None


def report(dirs, tables_out: Path, json_out: Path, pair_a_dirs=None):
    meta_file = find_one(dirs, "meta.npz")
    assert meta_file is not None, "no meta.npz found (the evaluation output is missing)"
    base_dir = meta_file.parent
    meta = np.load(meta_file, allow_pickle=True)
    weights = json.loads((base_dir / "trong_so_tron.json").read_text(encoding="utf-8"))
    shared = {}
    for o in SELECT:
        with np.load(base_dir / "shared" / f"o{o}.npz") as z:
            shared[o] = {k: z[k] for k in z.files}
    seeds = []
    for s in SEEDS:
        ok = all((base_dir / "variants" / v / f"seed{s}" / f"o{o}.npz").exists() for v, os_ in (("before", SELECT), ("R", SELECT), ("F", EARLY + LATE)) for o in os_)
        if ok:
            seeds.append(s)
    assert seeds, "no seed has all variants and origins"
    Ps = [PulledB(meta, weights, shared, {v: base_dir / "variants" / v / f"seed{s}" for v in ("before", "R", "F")}) for s in seeds]
    client, rev = Ps[0].client, np.bincount(Ps[0].client, weights=Ps[0].rev, minlength=Ps[0].client.max() + 1)
    top = [int(c) for c in np.argsort(-rev)[:10]]
    scopes = {"Full": np.ones(len(client), bool), "Client 0 (labels not trusted)": client == 0, "Other 45 clients": client != 0, "Top 10 clients pooled": np.isin(client, top)}
    full, other = scopes["Full"], scopes["Other 45 clients"]
    res, md = {"seeds": seeds}, []
    best = {f: json.loads(p.read_text(encoding="utf-8")) for f in ("F", "R") if (p := find_one(dirs, f"best_fold_{f}.json")) is not None}
    trials = {f: json.loads(p.read_text(encoding="utf-8")) for f in ("F", "R") if (p := find_one(dirs, f"trials_fold_{f}.json")) is not None}
    states = {f: json.loads(p.read_text(encoding="utf-8")) for f in ("F", "R") if (p := find_one(dirs, f"tune_state_fold_{f}.json")) is not None}
    rlogs = {f: json.loads(p.read_text(encoding="utf-8")) for f in ("F", "R") if (p := find_one(dirs, f"resume_log_fold_{f}.json")) is not None}

    # block gains and rules
    TF, perTF = gain_v(Ps, "before", "F", EARLY, full)
    CF, perCF = gain_v(Ps, "before", "F", LATE, full)
    TR, perTR = gain_v(Ps, "before", "R", LATE, full)
    CR, perCR = gain_v(Ps, "before", "R", EARLY, full)
    sF, sR = noise_floor(perCF), noise_floor(perCR)
    dS, perS = gain_v(Ps, "before", "R", SELECT, full)
    dO, perO = gain_v(Ps, "before", "R", OLD_VAL, full)
    g3s, _ = gain_v(Ps, "before", "R", SELECT, other)
    g3o, _ = gain_v(Ps, "before", "R", OLD_VAL, other)
    g4a, _ = gain_v(Ps, "before", "R", tuple(o for o in SELECT if o >= 78), full)
    g4b, _ = gain_v(Ps, "before", "R", tuple(o for o in SELECT if o <= 76), full)
    gates = {"G2 full VN1 on selection not worse (tolerance 0.005 pp)": dS <= G2_TOL,
             "G3 other 45 clients not worse by more than 0.10 pp (selection)": g3s <= G3_TOL, "G3 other 45 clients not worse by more than 0.10 pp (old validation)": g3o <= G3_TOL,
             "G4 improvement of at least 0.10 pp without the 2021 origins (66 to 76 removed)": g4a <= G4_MIN,
             "G4 improvement of at least 0.10 pp without the 2022 origins (78 to 118 removed)": g4b <= G4_MIN}
    n_impr = int(sum(g < 0 for g in perS))
    full_seeds = seeds == list(SEEDS)
    dec = decide_b1(TF, CF, TR, CR, sF, sR, all(gates.values()), n_impr)
    if not full_seeds:
        dec["verdict"] = "INCOMPLETE (not all of seeds 0, 1, 2 are present; no verdict)"
    rows = [["Fold F (tune early, check late), variant F", f"{TF:+.3f}", f"{CF:+.3f}", f"{CF / TF:.2f}" if TF != 0 else "n/a", f"{sF:.2f}", f"{-2 * sF:+.2f}",
             "pass" if dec["R1_by_fold"]["F"] else "fail", "pass" if dec["R2_by_fold"]["F"] else "fail"],
            ["Fold R (tune late, check early), variant R", f"{TR:+.3f}", f"{CR:+.3f}", f"{CR / TR:.2f}" if TR != 0 else "n/a", f"{sR:.2f}", f"{-2 * sR:+.2f}",
             "pass" if dec["R1_by_fold"]["R"] else "fail", "pass" if dec["R2_by_fold"]["R"] else "fail"]]
    md.append("### Decision (pre-registered)\n\nGains are After minus Before in pp of full VN1, 3-seed means from unrounded values (negative is better). T is the tuning-block gain and C the check-block gain.\n\n" +
              E91.md_table(["Fold", "T", "C", "C / T", "Noise floor s (check block)", "Required C (-2 s)", "R1 retention", "R2 size"], rows) +
              "\n\n" + E91.md_table(["Rule", "Result"], [["R1 retention in both folds (T < 0 and C <= 0.5 T)", "pass" if dec["rules"]["R1"] else "fail"],
                                                          ["R2 size in both folds (C <= -2 s)", "pass" if dec["rules"]["R2"] else "fail"],
                                                          ["R3 no harm (G2, G3, G4 for the fold R configuration)", "pass" if dec["rules"]["R3"] else "fail"],
                                                          [f"R4 consistency (seeds improved on selection: {n_impr} of {len(seeds)}, need {R4_MIN_SEEDS})", "pass" if dec["rules"]["R4"] else "fail"],
                                                          ["Verdict", dec["verdict"]]]) +
              "\n\nR3 gate quantities (fold R configuration, 3-seed mean):\n\n" + E91.md_table(["Check", "Value", "Result"], [
                  [k, f"{v:+.3f}", "pass" if ok else "fail"] for (k, ok), v in zip(gates.items(), (dS, g3s, g3o, g4a, g4b))]))
    res["decision"] = {"T_F": TF, "C_F": CF, "T_R": TR, "C_R": CR, "s_F": sF, "s_R": sR, "dS": dS, "dO_partly_in_sample": dO, "gates": gates, "seeds_improved_selection": n_impr,
                       "per_seed": {"T_F": perTF, "C_F": perCF, "T_R": perTR, "C_R": perCR, "selection_R": perS, "old_validation_R": perO}, **dec}

    # studies
    for f in ("F", "R"):
        if f not in trials:
            continue
        st, b = states.get(f, {}), best.get(f, {})
        rows = []
        for t in trials[f]:
            p, d = t["params"], t.get("detail") or {}
            rows.append([t["number"], t["state"] + (" (crashed, not counted)" if t["crashed"] else ""), "n/a" if t["value"] is None else f"{t['value']:.3f}",
                         f"{d['gbm_alone_mean']:.3f}" if "gbm_alone_mean" in d else "n/a", f"{d['trees_mean']:.0f}" if "trees_mean" in d else "n/a", f"{d.get('seconds', float('nan')):.0f}",
                         f"{p.get('eta', float('nan')):.4f}", p.get("leaves", ""), p.get("m", ""), f"{p.get('lambda', float('nan')):.3f}", f"{p.get('colsample', float('nan')):.3f}"])
        tune_block = "early block" if f == "F" else "late block"
        s0 = lambda var: float(np.mean([Ps[0].agg(var, FOLDS[f]["tune"], full)["vn1"]]))
        extra = ""
        if b:
            extra = (f"\n\nBest trial {b['trial_number']} (objective {b['value']:.3f}); best random-start trial {b['best_random_start']}; best TPE trial {b['best_tpe']}; trial 0 (control point at the study's rounds and patience) {b['trial0_value']:.3f}.\n"
                     f"Decomposition at seed 0 on the {tune_block} (objective, full VN1): Before (matched, 250 rounds, patience 10) {s0('before'):.3f}, trial 0 {b['trial0_value']:.3f}, best trial {b['value']:.3f}.\n"
                     f"Trial 0 against Before isolates the round-cap and patience policy; the best trial against trial 0 is the effect of the five tuned parameters (descriptive, gates nothing).")
            res.setdefault("studies", {})[f] = {"best": b, "state": st}
        md.append(f"\n### Study fold {f} (tuned on the {tune_block}, seed 0, objective = mean full VN1 of the blend over the tuning origins)\n\nStatus: {st.get('status', 'n/a')}, counted trials {st.get('n_counted', 'n/a')}, sessions {len(rlogs.get(f, {}).get('sessions', []))}, crashed trials {len(rlogs.get(f, {}).get('crashed_trials', []))}, origins whose labels were requested by the study: {st.get('labels_requested_origins', 'n/a')}.\n\n" +
                  E91.md_table(["Trial", "State", "Objective", "GBM alone", "Mean rounds", "Seconds", "eta", "leaves", "m", "lambda", "colsample"], rows) + extra)

    # Before and After tables
    def ba_table(title, var, origins, label):
        rows = []
        for scope, mask in scopes.items():
            b, a = mean_agg_v(Ps, "before", var, origins, mask)
            res[f"{label}|{scope}"] = {"before": b, "after": a}
            for metric, key in (("VN1", "vn1"), ("MAE", "mae"), ("Bias", "bias")):
                rows.append([f"{scope} {metric}", E91.f2(b[key]), E91.f2(a[key]), E91.d2(b[key], a[key])])
        md.append(f"\n### {title}, mean over seeds {seeds}\n\nBefore is XGBoost matched + E9.1 and After the tuned configuration, each as the GBM component of the published group blend (percent).\n\n" +
                  E91.md_table(["Metric", "Before", "After", "After minus Before"], rows))

    ba_table("Before and After, carried configuration (fold R), selection (29 origins)", "R", SELECT, "R|selection")
    ba_table("Before and After, carried configuration (fold R), old validation (4 origins, partly in-sample for the late block and origin 79)", "R", OLD_VAL, "R|old validation")
    ba_table("Before and After, fold R configuration, late block (its tuning block)", "R", LATE, "R|late")
    ba_table("Before and After, fold R configuration, early block (its check block)", "R", EARLY, "R|early")
    ba_table("Before and After, fold F configuration, early block (its tuning block)", "F", EARLY, "F|early")
    ba_table("Before and After, fold F configuration, late block (its check block)", "F", LATE, "F|late")

    # per seed
    rows = []
    for i, s in enumerate(seeds):
        P = Ps[i]
        row = [s]
        for var, os_ in (("R", SELECT), ("R", OLD_VAL), ("F", EARLY), ("F", LATE)):
            b, a = P.agg("before", os_, full), P.agg(var, os_, full)
            diffs = [(lambda x, y: (y[0] + abs(y[1])) - (x[0] + abs(x[1])))(P.stats("before", o, full), P.stats(var, o, full)) for o in os_]
            row += [E91.d2(b["vn1"], a["vn1"]), f"{sum(d < 0 for d in diffs)}/{len(diffs)}"]
        rows.append(row)
    md.append("\n### Full VN1 gain per seed (After minus Before; origins improved)\n\n" + E91.md_table(
        ["Seed", "R selection", "improved", "R old validation", "improved", "F early", "improved", "F late", "improved"], rows) +
        f"\n\nStandard deviation over seeds (n minus 1): R selection {sd(perS):.2f}, R old validation {sd(perO):.2f}, F early {sd(perTF):.2f}, F late {sd(perCF):.2f}, R late {sd(perTR):.2f}, R early {sd(perCR):.2f}.")

    # per client
    rows = []
    for c in top:
        m = client == c
        row = [f"Client {c}", f"{100 * rev[c] / rev.sum():.1f}%"]
        for origins in (OLD_VAL, SELECT):
            b, a = mean_agg_v(Ps, "before", "R", origins, m)
            row += [E91.f2(b["vn1"]), E91.f2(a["vn1"]), E91.d2(b["vn1"], a["vn1"]), E91.f2(b["bias"]), E91.f2(a["bias"])]
        rows.append(row)
    md.append(f"\n### Top 10 clients by revenue share (weeks at most 130), fold R configuration, mean over seeds {seeds}\n\n" + E91.md_table(
        ["Client", "Share", "Old val VN1 B", "A", "delta", "bias B", "bias A", "Sel VN1 B", "A", "delta", "bias B", "bias A"], rows))

    # horizon buckets
    rows = []
    for sname, origins in (("old validation", OLD_VAL), ("selection", SELECT)):
        for scope in ("Full", "Other 45 clients"):
            for bname, cols in E91.BUCKETS.items():
                b, a = mean_agg_v(Ps, "before", "R", origins, scopes[scope], cols)
                res[f"bucket|{sname}|{scope}|{bname}"] = {"before": b, "after": a}
                rows.append([sname, scope, bname, E91.f2(b["bias"]), E91.f2(a["bias"]), E91.f2(b["mae"]), E91.f2(a["mae"]), E91.f2(b["vn1"]), E91.f2(a["vn1"]), E91.d2(b["vn1"], a["vn1"])])
    md.append(f"\n### By horizon bucket, fold R configuration, mean over seeds {seeds}\n\nSlice VN1 (MAE + |bias| of the slice, averaged over origins) is only comparable between slices.\n\n" +
              E91.md_table(["Split", "Scope", "Bucket", "bias B", "bias A", "MAE B", "MAE A", "VN1 B", "VN1 A", "delta"], rows))

    # quarters
    qh = ["Target quarter", "Origins", "Partial-horizon origins", "MAE B", "MAE A", "bias B", "bias A", "VN1 B", "VN1 A", "delta"]
    for sname, origins in (("selection", SELECT), ("old validation", OLD_VAL)):
        for scope in ("Full", "Other 45 clients"):
            md.append(f"\n### Quarterly by target quarter, {scope}, {sname}, fold R configuration, mean over seeds {seeds}\n\nWeekly errors are aggregated within origin and quarter with actual-revenue weights, VN1 is quarterly MAE plus the absolute quarterly bias, then averaged over origins. Partial means the origin horizon crosses a quarter boundary.\n\n" +
                      E91.md_table(qh, quarter_rows_v(Ps, "before", "R", origins, scopes[scope])))

    # label-free checks
    rows = []
    for s in seeds:
        cks = {v: json.loads((base_dir / "variants" / v / f"seed{s}" / "checks.json").read_text(encoding="utf-8")) for v in ("before", "R", "F")}
        eq = sum(all(cks["before"][str(o)]["hash"][k] == cks[v][str(o)]["hash"][k] for k in ("X", "y", "w", "n") for v in ("R", "F") if str(o) in cks[v]) for o in SELECT)
        fb = sum(bool(i["fallback_used"]) for c in cks.values() for i in c.values())
        fin = all(i["finite_nonneg"] for c in cks.values() for i in c.values())
        trees = {v: np.mean([i["n_trees"] for i in cks[v].values()]) for v in cks}
        rows.append([s, f"{eq}/29", "yes" if fin else "NO", fb, f"{trees['before']:.0f} / {trees['R']:.0f} / {trees['F']:.0f}"])
    md.append("\n### Label-free checks\n\n" + E91.md_table(["Seed", "Origins with identical training rows across variants", "All forecasts finite and non-negative", "max_delta_step fallbacks",
                                                           "Mean rounds before / R / F"], rows))
    if pair_a_dirs:
        from_a = A.find_runs(pair_a_dirs)[0]
        rows = []
        for s in seeds:
            if (s, "xgb") in from_a:
                diffs = []
                for o in SELECT:
                    with np.load(from_a[(s, "xgb")] / f"o{o}.npz") as za, np.load(base_dir / "variants" / "before" / f"seed{s}" / f"o{o}.npz") as zb:
                        diffs.append(float(np.abs(za["gbm"] - zb["gbm"]).max()))
                rows.append([s, f"{max(diffs):.3g}", "yes" if max(diffs) == 0 else "no"])
        md.append("\n### Before against the pair A XGBoost forecasts (informational, never asserted)\n\n" + E91.md_table(["Seed", "Max absolute forecast difference over the 29 origins", "Bit-identical"], rows))
    md.append("\n### Split coverage\n\nThe old split is covered on the train side by its four 2022 validation origins and the new split by its 29 selection origins.\n"
              "The 2023 test origins and the 22 confirmation origins are not scored here by design; they are scored once at stage F, so B1 is not complete as a holdout experiment until then.")
    tables_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Hạt đã có: {seeds}")
    print(f"Fold F: T {TF:+.3f}, C {CF:+.3f}, sàn nhiễu {sF:.2f}; Fold R: T {TR:+.3f}, C {CR:+.3f}, sàn nhiễu {sR:.2f}")
    print(f"Cấu hình mang theo (fold R) trên 29 mốc chọn: {dS:+.3f}; kiểm tra cũ (một phần trong mẫu): {dO:+.3f}; số hạt cải thiện: {n_impr}/{len(seeds)}")
    print(f"Quy tắc: " + ", ".join(f"{k} {'đạt' if v else 'không đạt'}" for k, v in dec["rules"].items()))
    print("Kết luận theo quy tắc đã đăng ký:", dec["verdict"])
    return res


# ------------------------------------------------------------------ self-test (local, synthetic)
def make_fake_b1(tmp, n_series, cache_origins, max_rows, check_origins=(), poison=0, record=None, forbid=False):
    """Synthetic fit context. Labels of origins in check_origins can be poisoned (replaced) or forbidden (raise on access)."""
    ns = P0.make_fake_v2(tmp, n_series, cache_origins, max_rows, seed=0)
    weights = {"theo_nhom": {"smooth": {"gbm": 0.8, "C2": 0.2}, "erratic": {"gbm": 0.65, "C2": 0.35}, "intermittent": {"tsb_a0.2": 0.55, "gbm": 0.45},
                             "lumpy": {"naive": 0.2, "gbm": 0.65, "C2": 0.15}, "new": {"naive": 0.2, "gbm": 0.4, "C2": 0.4}}, "chung": {"gbm": 0.8, "C2": 0.2}}
    group = np.random.default_rng(99).integers(0, 5, n_series)
    cfg = {"loss": "poisson", "iters": 250, "lr": 0.07, "leaves": 63, "min_leaf": 100, "p": 0.5}

    def make_row(o):
        if record is not None:
            record.append(o)
        if forbid and o in check_origins:
            raise AssertionError(f"check-block label of origin {o} was read")
        r = np.random.default_rng(o)
        pr = np.random.default_rng(o + 77 * poison) if o in check_origins else r                          # poisoned labels differ only at check origins
        actual = pr.gamma(2.0, 30.0, size=(n_series, H))
        valid = np.random.default_rng(o + 5).random((n_series, H)) > 0.05
        store = {"fc": {"naive": r.gamma(2.0, 25.0, (n_series, H)), "tsb_a0.2": r.gamma(2.0, 25.0, (n_series, H))}, "actual": actual, "valid": valid}
        return store, group, r.gamma(2.0, 25.0, (n_series, H))

    def score(pred, store):
        m = store["valid"]
        a = store["actual"][m].sum()
        e = (pred - store["actual"])[m]
        return float(100 * (np.abs(e).sum() / a + abs(e.sum() / a)))

    def vn1_blend(store, group_, c2, gbm):
        return score(E91.blend(group_, gbm, c2, store["fc"]["naive"], store["fc"]["tsb_a0.2"], weights), store)

    fit_ctx = A.Ctx(ns, cfg, n_series, _no_labels, _no_labels, "cpu", False, {})
    return BCtx(fit_ctx, vn1_blend, lambda store, gbm: score(gbm, store)), make_row, weights


def selftest():
    import tempfile
    import optuna
    import sklearn
    import xgboost as xgb
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Tự kiểm tra B1: sklearn {sklearn.__version__}, xgboost {xgb.__version__}, optuna {optuna.__version__}", flush=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore")

    # 1. pre-registered constants and the matched configuration file
    check_design()
    assert (N_TRIALS, N_STARTUP, SAMPLER_SEED, TUNE_ROUNDS, TUNE_PATIENCE, OPTUNA_PIN) == (30, 10, 20261201, 1000, 20, "4.5.0")
    assert SPACE == {"eta": ("float", 0.02, 0.20, True), "leaves": ("int", 15, 255, True), "m": ("int", 20, 2000, True),
                     "lambda": ("float", 0.1, 100.0, True), "colsample": ("float", 0.5, 1.0, False)}
    assert (R1_KEEP, R2_MULT, NOISE_FLOOR, R4_MIN_SEEDS, G2_TOL, G3_TOL, G4_MIN) == (0.5, 2.0, 0.30, 2, 0.005, 0.10, -0.10) and CARRIED_FOLD == "R"
    assert EARLY == (66, 68, 70, 72, 74, 76, 78, 79) and LATE == (105, 107, 109, 111, 113, 115, 117, 118)
    matched = load_matched(HERE.parent / "kaggle_e13_b1" / "matched_config.json")
    assert matched["hp"] == P0.MATCHED and (matched["rounds"], matched["patience"], matched["max_delta_step"]) == (P0.A_ROUNDS, P0.A_PATIENCE, 0.0), matched
    print("Hằng số đã đăng ký, thiết kế fold (khoảng cách 13 tuần) và tệp cấu hình khớp: đạt", flush=True)

    # 2. hyperparameter to XGBoost parameter mapping
    class Dm:
        mu0 = 2.5
    p = P0.xgb_params(Dm, {"eta": 0.11, "leaves": 31, "m": 40, "lambda": 3.0, "colsample": 0.7}, 5, "cpu", 0.0)
    assert (p["eta"], p["max_leaves"], p["min_child_weight"], p["reg_lambda"], p["colsample_bynode"]) == (0.11, 31, 40 * 2.5, 3.0, 0.7)
    assert (p["reg_alpha"], p["gamma"], p["subsample"], p["max_depth"], p["grow_policy"], p["max_bin"], p["max_delta_step"], p["objective"]) == \
           (0.0, 0.0, 1.0, 0, "lossguide", 256, 0.0, "count:poisson")
    print("Ánh xạ siêu tham số sang XGBoost (min_child_weight = m * mu0, tham số cố định): đạt", flush=True)

    ROUNDS, PAT, NTR = 12, 5, 6
    # 3. label access: tuning runs with a cache that stops at the tuning block, with check-block labels raising on access
    for fold in ("F", "R"):
        tune_o, check_o = FOLDS[fold]["tune"], FOLDS[fold]["check"]
        needed = needed_origins(tune_o)
        if fold == "F":
            assert max(needed) <= 79 and not set(needed) & set(LATE)
        results = {}
        for mode in ("forbid", "poison1", "poison2"):
            with tempfile.TemporaryDirectory() as td:
                tmp, out = Path(td) / "cache", Path(td) / "out"
                tmp.mkdir()
                rec = []
                bctx, make_row, _ = make_fake_b1(tmp, 220, needed, 15000, check_origins=set(check_o), poison={"forbid": 0, "poison1": 1, "poison2": 2}[mode],
                                                 record=rec, forbid=(mode == "forbid"))
                vault = LabelVault(make_row, tune_o, "test")
                state = run_study(fold, bctx, vault, out, matched, n_trials=NTR, rounds=ROUNDS, patience=PAT, log=lambda *a, **k: None)
                assert set(rec) == set(tune_o) and not set(rec) & set(check_o) and set(vault.requested) == set(tune_o), (rec, fold)
                assert state["status"] == "COMPLETE" and state["n_counted"] == NTR
                tr = json.loads((out / f"trials_fold_{fold}.json").read_text(encoding="utf-8"))
                results[mode] = [t["value"] for t in tr]
                assert tr[0]["params"] == matched["hp"], "trial 0 must be the control point"
                bst = json.loads((out / f"best_fold_{fold}.json").read_text(encoding="utf-8"))
                assert bst["value"] == min(t["value"] for t in tr if t["state"] == "COMPLETE")
        assert results["forbid"] == results["poison1"] == results["poison2"], "study depends on check-block labels"
        # the vault refuses the check block, and a leaky objective makes the study depend on the poisoned labels (the test is sensitive)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / "cache"
            tmp.mkdir()
            bctx, make_row, _ = make_fake_b1(tmp, 220, sorted(set(needed) | set(check_o)), 15000, check_origins=set(check_o), poison=1)
            vault = LabelVault(make_row, tune_o, "test")
            try:
                vault.row(check_o[0])
            except CheckFoldAccess:
                pass
            else:
                raise AssertionError("the vault let a check-block origin through")
            leaky_vals = []
            for poison in (1, 2):
                bctx_p, mr_p, _ = make_fake_b1(tmp, 220, sorted(set(needed) | set(check_o)), 15000, check_origins=set(check_o), poison=poison)
                open_vault = LabelVault(mr_p, set(tune_o) | set(check_o), "leaky")

                def leaky(bc, vt, hp, origins, rounds, patience, mds, seed=0, ov=open_vault):
                    r = trial_objective(bc, vt, hp, origins, rounds, patience, mds, seed)
                    r["value"] += bc.vn1_blend(*(lambda s, g, c: (s, g, c, np.zeros((220, H))))(*ov.row(check_o[0])))        # a leak through a second vault
                    return r

                with tempfile.TemporaryDirectory() as td2:
                    run_study(fold, bctx_p, LabelVault(mr_p, tune_o, "test"), Path(td2), matched, n_trials=3, rounds=ROUNDS, patience=PAT, log=lambda *a, **k: None, objective_fn=leaky)
                    leaky_vals.append([t["value"] for t in json.loads((Path(td2) / f"trials_fold_{fold}.json").read_text(encoding="utf-8"))])
            assert leaky_vals[0] != leaky_vals[1], "the invariance test would not detect a check-block leak"
        print(f"Fold {fold}: nhãn khối kiểm tra không bị đọc (bộ nhớ đệm chỉ tới mốc {max(needed)}), nghiên cứu bất biến khi thay nhãn kiểm tra, "
              f"phát hiện đúng khi cố tình rò rỉ: đạt", flush=True)

    # 4. study mechanics: pause by the time guard, resume, crash handling
    tune_o = FOLDS["F"]["tune"]
    with tempfile.TemporaryDirectory() as td:
        tmp, out = Path(td) / "cache", Path(td) / "out"
        tmp.mkdir()
        bctx, make_row, _ = make_fake_b1(tmp, 220, needed_origins(tune_o), 15000)
        mk = lambda: LabelVault(make_row, tune_o, "test")
        s1 = run_study("F", bctx, mk(), out, matched, n_trials=NTR, rounds=ROUNDS, patience=PAT, time_budget_s=0.001, log=lambda *a, **k: None)
        assert s1["status"] == "PAUSED" and s1["n_counted"] == 1 and s1["paused_by_time_guard"], s1
        study = optuna.load_study(study_name="e13_b1_foldF", storage=make_storage(out / "study_fold_F.journal"))      # simulate a crashed session
        study.enqueue_trial({"eta": 0.05, "leaves": 40, "m": 50, "lambda": 2.0, "colsample": 0.9})
        t = study.ask()
        suggest_hp(t)                                                                                              # left running, never told
        del study
        s2 = run_study("F", bctx, mk(), out, matched, n_trials=NTR, rounds=ROUNDS, patience=PAT, log=lambda *a, **k: None)
        assert s2["status"] == "COMPLETE" and s2["n_counted"] == NTR, s2
        tr = json.loads((out / "trials_fold_F.json").read_text(encoding="utf-8"))
        rl = json.loads((out / "resume_log_fold_F.json").read_text(encoding="utf-8"))
        assert rl["crashed_trials"] == [1] and len(rl["sessions"]) == 2 and tr[1]["crashed"] and tr[1]["state"] == "FAIL", rl
        assert any(x["params"] == tr[1]["params"] and x["state"] == "COMPLETE" for x in tr[2:]), "the crashed trial was not re-run with its own parameters"
        assert sum(x["state"] == "COMPLETE" for x in tr) == NTR and len(tr) == NTR + 1
        s3 = run_study("F", bctx, mk(), out, matched, n_trials=NTR, rounds=ROUNDS, patience=PAT, log=lambda *a, **k: None)
        assert s3["n_counted"] == NTR and len(json.loads((out / "trials_fold_F.json").read_text(encoding="utf-8"))) == NTR + 1, "a finished study must not add trials"
    # 4b. memory guard: a trial that trips it leaves the study PAUSED and resumable; release_memory frees fit garbage
    with tempfile.TemporaryDirectory() as td:
        tmp, out = Path(td) / "cache", Path(td) / "out"
        tmp.mkdir()
        bctx, make_row, _ = make_fake_b1(tmp, 220, needed_origins(tune_o), 15000)
        mk = lambda: LabelVault(make_row, tune_o, "test")
        os.environ["E13_RSS_LIMIT_MB"] = "1"                                    # every process is above 85 percent of 1 MB
        try:
            m1 = run_study("F", bctx, mk(), out, matched, n_trials=NTR, rounds=ROUNDS, patience=PAT, log=lambda *a, **k: None)
        finally:
            del os.environ["E13_RSS_LIMIT_MB"]
        assert m1["status"] == "PAUSED" and m1["paused_by_memory_guard"] and not m1["paused_by_time_guard"] and m1["n_counted"] == 0, m1
        os.environ["E13_RSS_LIMIT_MB"] = str(P0.rss_mb() + 100000)             # trips only inside a trial: plain objective that raises
        try:
            def pausing(bc, vt, hp, origins, rounds, patience, mds, seed=0):
                raise MemoryPause("test")
            m2 = run_study("F", bctx, mk(), out, matched, n_trials=NTR, rounds=ROUNDS, patience=PAT, log=lambda *a, **k: None, objective_fn=pausing)
            assert m2["status"] == "PAUSED" and m2["paused_by_memory_guard"] and m2["n_counted"] == 0, m2
            m3 = run_study("F", bctx, mk(), out, matched, n_trials=NTR, rounds=ROUNDS, patience=PAT, log=lambda *a, **k: None)
        finally:
            del os.environ["E13_RSS_LIMIT_MB"]
        rl = json.loads((out / "resume_log_fold_F.json").read_text(encoding="utf-8"))
        assert m3["status"] == "COMPLETE" and m3["n_counted"] == NTR and len(rl["sessions"]) == 3 and rl["crashed_trials"], (m3, rl)
        assert all("rss_mb_max" in (t["detail"] or {}) for t in json.loads((out / "trials_fold_F.json").read_text(encoding="utf-8")) if t["state"] == "COMPLETE")
        gc.disable()
        try:
            r0 = P0.rss_mb()
            for _ in range(4):
                fit_forecast(bctx, tune_o[0], 0, matched["hp"], ROUNDS, PAT, 0.0)
            leaked = P0.rss_mb() - r0
        finally:
            gc.enable()
        print(f"Bảo vệ bộ nhớ: tạm dừng PAUSED giữ nhật ký, tiếp tục chạy lại đúng lần thử đang dở; RSS tăng {leaked:.0f} MB sau 4 lần khớp khi tắt gc tự động", flush=True)
    print("Cơ chế nghiên cứu: dừng theo thời gian, tiếp tục từ nhật ký, phiên bị ngắt được chạy lại đúng tham số, không thêm lần thử quá 30: đạt", flush=True)

    # 5. evaluation end to end on synthetic data, then the report and the decision function
    hp_f = {"eta": 0.10, "leaves": 31, "m": 60, "lambda": 2.0, "colsample": 0.8}
    hp_r = {"eta": 0.05, "leaves": 100, "m": 30, "lambda": 5.0, "colsample": 0.6}
    grid = sorted(set(range(30, 118, 3)) | set(SELECT))
    with tempfile.TemporaryDirectory() as td:
        tmp, out = Path(td) / "cache", Path(td) / "out"
        tmp.mkdir()
        bctx, make_row, weights = make_fake_b1(tmp, 220, grid, 15000)
        vault = LabelVault(make_row, SELECT, "evaluation")
        plan = {"before": {"hp": matched["hp"], "rounds": 10, "patience": 4, "origins": tuple(SELECT)},
                "R": {"hp": hp_r, "rounds": ROUNDS, "patience": PAT, "origins": tuple(SELECT)},
                "F": {"hp": hp_f, "rounds": ROUNDS, "patience": PAT, "origins": tuple(EARLY) + tuple(LATE)}}
        t0 = time.time()
        run_evaluate(bctx, vault, out, matched, plan, log=lambda *a, **k: None)
        n_fits = sum(len(v["origins"]) for v in plan.values()) * len(SEEDS)
        assert n_fits == 222 and sorted(f.name for f in (out / "variants").iterdir()) == ["F", "R", "before"]
        print(f"Chạy đủ {n_fits} lần khớp mô hình trên dữ liệu giả trong {time.time() - t0:.0f} giây; hash dòng huấn luyện giống nhau giữa các biến thể", flush=True)
        n = 220
        rng = np.random.default_rng(5)
        client = rng.integers(0, 46, n)
        client[:5] = 0
        A.write_meta(out, np.array([f"{c}_{i}" for i, c in enumerate(client)]), client, rng.integers(0, 200, n), rng.gamma(2.0, 1000.0, n), np.arange(n),
                     np.array([str(d.date()) for d in pd.date_range(pd.Timestamp("2023-01-02") - pd.Timedelta(weeks=130), periods=144, freq="7D")]), weights)
        cfg_dir = Path(td) / "cfg"
        cfg_dir.mkdir()
        for f, hp in (("F", hp_f), ("R", hp_r)):
            jdump(cfg_dir / f"best_fold_{f}.json", {"fold": f, "trial_number": 3, "value": 50.0, "params": hp, "n_counted": N_TRIALS, "best_random_start": None, "best_tpe": None, "trial0_value": 51.0})
            jdump(out / f"best_fold_{f}.json", json.loads((cfg_dir / f"best_fold_{f}.json").read_text(encoding="utf-8")))
            jdump(out / f"tune_state_fold_{f}.json", {"status": "COMPLETE", "n_counted": N_TRIALS, "labels_requested_origins": list(FOLDS[f]["tune"])})
            jdump(out / f"trials_fold_{f}.json", [{"number": i, "state": "COMPLETE", "value": 50.0 + i, "params": dict(hp), "detail": {"gbm_alone_mean": 55.0, "trees_mean": 10, "seconds": 5},
                                                   "crashed": False} for i in range(3)])
        cfgs = load_configs(cfg_dir)
        assert cfgs["F"]["hp"] == hp_f and cfgs["R"]["hp"] == hp_r
        res = report([out], Path(td) / "t.md", Path(td) / "t.json")
        md = (Path(td) / "t.md").read_text(encoding="utf-8")
        for head in ("Decision (pre-registered)", "Study fold F", "Study fold R", "Before and After, carried configuration (fold R), selection", "Before and After, carried configuration (fold R), old validation",
                     "fold F configuration, late block", "Full VN1 gain per seed", "Top 10 clients", "By horizon bucket", "Quarterly by target quarter", "Label-free checks", "Split coverage"):
            assert head in md, head
        assert res["decision"]["verdict"].startswith(("PASS", "DID NOT HELP")), res["decision"]["verdict"]
        assert "fewer than 3 origins" in md or "Partial" in md
        ck = json.loads((out / "variants" / "before" / "seed0" / "checks.json").read_text(encoding="utf-8"))
        assert all(i["finite_nonneg"] and i["max_delta_step_used"] == 0.0 for i in ck.values())
        # an incomplete configuration set must be refused
        jdump(cfg_dir / "best_fold_R.json", {"fold": "R", "trial_number": 1, "value": 1.0, "params": hp_r, "n_counted": 12})
        try:
            load_configs(cfg_dir)
        except AssertionError:
            pass
        else:
            raise AssertionError("an incomplete study was accepted by the evaluation")
    cases = [  # (TF, CF, TR, CR, sF, sR, gates_ok, seeds_improved, expected failed rules)
        (-1.5, -0.9, -1.4, -0.8, 0.30, 0.30, True, 3, []),
        (-1.5, -0.75, -1.4, -0.8, 0.30, 0.30, True, 3, []),               # C exactly half of T and below -0.60: R1 and R2 hold
        (-1.5, -0.5, -1.4, -0.8, 0.30, 0.30, True, 3, ["R1", "R2"]),
        (-1.0, -0.55, -1.4, -0.8, 0.30, 0.30, True, 3, ["R2"]),           # R1 holds (-0.55 <= -0.5) but C is above -0.60
        (-1.5, -0.8, -1.4, -0.8, 0.30, 0.30, False, 3, ["R3"]),
        (-1.5, -0.8, -1.4, -0.8, 0.30, 0.30, True, 1, ["R4"]),
        (0.2, -0.8, -1.4, -0.8, 0.30, 0.30, True, 3, ["R1"]),             # no gain on the tuning block of fold F
        (-1.5, -0.8, -1.4, -0.8, 0.50, 0.30, True, 3, ["R2"])]            # s of fold F is 0.50, so C must be at most -1.00
    for TF_, CF_, TR_, CR_, sF_, sR_, g_, k_, want in cases:
        got = decide_b1(TF_, CF_, TR_, CR_, sF_, sR_, g_, k_)["failed"]
        assert got == want, (TF_, CF_, TR_, CR_, got, want)
    print(f"Quy tắc R1 đến R4: {len(cases)} tình huống đúng; báo cáo đầy đủ các bảng: đạt", flush=True)
    print("Tự kiểm tra B1: tất cả kiểm tra đều đạt", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selftest", "tune", "evaluate", "report"])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--fold", choices=["F", "R"])
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--time-budget-h", type=float, default=DEFAULT_BUDGET_H)
    ap.add_argument("--configs-dir", type=Path)
    ap.add_argument("--dirs", nargs="+")
    ap.add_argument("--pair-a-dirs", nargs="+", default=None)
    ap.add_argument("--tables-out", type=Path)
    ap.add_argument("--json-out", type=Path)
    a = ap.parse_args()
    if a.mode == "selftest":
        selftest()
    elif a.mode == "tune":
        tune_real(a.root, a.out, a.cache, a.fold, a.device, a.time_budget_h)
    elif a.mode == "evaluate":
        evaluate_real(a.root, a.out, a.cache, a.configs_dir, a.device)
    else:
        report(a.dirs, a.tables_out, a.json_out, a.pair_a_dirs)


if __name__ == "__main__":
    main()
