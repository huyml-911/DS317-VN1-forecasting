"""E13 stage P0: XGBoost engine feasibility and timing probe (train side only, no VN1 scoring against labels).

Three modes.
  selftest (local, CPU XGBoost, synthetic data): shape and rule tests of the engine code.
         python e13_p0_probe.py selftest
  train    (Kaggle T4 GPU): label-free checks and timings at origins 66, 92, 118 for sklearn HGB and XGBoost on identical rows.
         python e13_p0_probe.py train --root <bundle dir> --out <output dir>
  report   (local, light): renders English tables, applies the pre-registered decision rules and prints a Vietnamese summary.
         python e13_p0_probe.py report --results <p0_results.json> --md-out <md>

Pre-registration: reports/2026-12-01_e13_p0_probe.md (checks T0 to T6, projection formulas and decision rules D1 to D5).
Leakage guard: the bundle holds target weeks <= 130 only; the probe origins are selection origins; no label is compared with a forecast.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np

H = 13
PROBE = (66, 92, 118)
SELECT = (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107,
          109, 111, 113, 115, 117, 118)
SEED = 0
VAL_FRACTION = 0.1
# Matched configuration of section 5.1 of the protocol (pair A) and the study stopping rule of section 6.3 (pair B).
MATCHED = {"eta": 0.07, "leaves": 63, "m": 100, "lambda": 1.0, "colsample": 1.0}
A_ROUNDS, A_PATIENCE = 250, 10
B_ROUNDS, B_PATIENCE = 1000, 20
TOL = 1e-7
SETTINGS = {"small": {"eta": 0.20, "leaves": 15, "m": 2000, "lambda": 100.0, "colsample": 0.5},
            "default_matched": dict(MATCHED),
            "large": {"eta": 0.02, "leaves": 255, "m": 20, "lambda": 0.1, "colsample": 1.0}}
TUNING_ORIGINS = (66, 118)
CAT_NAMES = ("group", "client")


# ------------------------------------------------------------------ small helpers
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(f"{a.dtype}|{a.shape}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def rss_mb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except Exception:
        return float("nan")


def nvidia_used_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        return float(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


class GpuPeak:
    """Samples nvidia-smi memory every 0.2 s while active; peak is reported relative to the level before entering."""

    def __init__(self):
        self.base, self.peak, self._stop, self._thread = None, None, threading.Event(), None

    def _loop(self):
        while not self._stop.is_set():
            v = nvidia_used_mb()
            if v is not None:
                self.peak = v if self.peak is None else max(self.peak, v)
            self._stop.wait(0.2)

    def __enter__(self):
        self.base = nvidia_used_mb()
        self.peak = self.base
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        return False

    @property
    def peak_mb(self):
        return None if self.base is None or self.peak is None else max(0.0, self.peak - self.base)


def find_keys(obj, key, out=None):
    """Collect every value stored under `key` anywhere inside a nested dict or list (used on the XGBoost saved config)."""
    out = [] if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                out.append(v)
            find_keys(v, key, out)
    elif isinstance(obj, list):
        for v in obj:
            find_keys(v, key, out)
    return out


# ------------------------------------------------------------------ early-stopping rule of scikit-learn HGB
def should_stop(scores, patience, tol):
    """Copy of HistGradientBoosting._should_stop: higher score is better; stop when no recent score beats the reference."""
    ref_pos = patience + 1
    if len(scores) < ref_pos:
        return False
    ref = scores[-ref_pos] + tol
    return not any(s > ref for s in scores[-ref_pos + 1:])


def hgb_seed(random_state):
    from sklearn.utils import check_random_state
    return check_random_state(random_state).randint(np.iinfo(np.uint32).max, dtype="u8")


def split_indices(n, random_state):
    """The 10 percent early-stopping rows exactly as HGB draws them (same seed derivation, same train_test_split call)."""
    from sklearn.model_selection import train_test_split
    tr, va = train_test_split(np.arange(n), test_size=VAL_FRACTION, random_state=hgb_seed(random_state))
    return tr, va


# ------------------------------------------------------------------ shared preparation (one function feeds both engines)
class Prep:
    def __init__(self, X, y, w):
        self.X, self.y, self.w = X, y, w


def prepare(fresh_ts, o, seed, ci):
    """Rows from make_training_set_fresh, then the preprocessing of v2.fit_predict (clip 30, weight ** 0.5 over its mean)."""
    X, y, w = fresh_ts(o, seed)
    weight = w ** 0.5
    return Prep(X[:, ci], np.clip(y, 0, 30), weight / weight.mean())


def prep_hashes(p):
    return {"X": sha(p.X), "y": sha(p.y), "w": sha(p.w), "n": int(len(p.y))}


# ------------------------------------------------------------------ XGBoost engine
def feature_types(n_cols, cat_idx):
    return ["c" if j in cat_idx else "q" for j in range(n_cols)]


class XgbData:
    """Training matrix, validation matrix and the quantities derived from the boosting rows; reusable across fits."""

    def __init__(self, prep, seed, cat_idx):
        import xgboost as xgb
        self.cat_idx = list(cat_idx)
        self.ft = feature_types(prep.X.shape[1], self.cat_idx)
        tr, va = split_indices(len(prep.y), seed)
        t0 = time.perf_counter()
        ytr, wtr = prep.y[tr], prep.w[tr]
        self.mu0 = float(np.average(ytr.astype(np.float64), weights=wtr))
        Xtr = prep.X[tr]
        self.known = {j: np.unique(Xtr[:, j][~np.isnan(Xtr[:, j])]) for j in self.cat_idx}
        self.dtrain = xgb.QuantileDMatrix(Xtr, label=ytr, weight=wtr, feature_types=self.ft, enable_categorical=True, max_bin=256)
        self.y_val, self.w_val = prep.y[va].astype(np.float64), prep.w[va].astype(np.float64)
        self.dval = xgb.DMatrix(prep.X[va], label=prep.y[va], weight=prep.w[va], feature_types=self.ft, enable_categorical=True)
        self.n_train, self.n_val = int(len(tr)), int(len(va))
        self.t_build = time.perf_counter() - t0
        del Xtr

    def baseline_loss(self):
        from sklearn._loss.loss import HalfPoissonLoss
        loss = HalfPoissonLoss()
        raw = np.full(self.n_val, np.log(self.mu0))
        return float(loss(y_true=self.y_val, raw_prediction=raw, sample_weight=self.w_val))


def make_callback(data, patience, tol):
    import xgboost as xgb
    from sklearn._loss.loss import HalfPoissonLoss

    class SklearnStop(xgb.callback.TrainingCallback):
        """Stops with scikit-learn's rule on scikit-learn's own validation loss; every built tree is kept (no rollback)."""

        def __init__(self):
            super().__init__()
            self.loss = HalfPoissonLoss()
            self.scores = [-data.baseline_loss()]          # score of the constant model before the first tree, as in HGB
            self.seconds = 0.0

        def after_iteration(self, model, epoch, evals_log):
            t0 = time.perf_counter()
            raw = model.predict(data.dval, output_margin=True).astype(np.float64)
            self.scores.append(-float(self.loss(y_true=data.y_val, raw_prediction=raw, sample_weight=data.w_val)))
            stop = should_stop(self.scores, patience, tol)
            self.seconds += time.perf_counter() - t0
            return stop

    return SklearnStop()


def xgb_params(data, hp, seed, device, mds):
    return {"objective": "count:poisson", "base_score": data.mu0, "max_delta_step": mds, "eta": hp["eta"], "grow_policy": "lossguide",
            "max_leaves": int(hp["leaves"]), "max_depth": 0, "min_child_weight": hp["m"] * data.mu0, "reg_lambda": hp["lambda"],
            "reg_alpha": 0.0, "gamma": 0.0, "subsample": 1.0, "colsample_bynode": hp["colsample"], "max_bin": 256, "max_cat_to_onehot": 1,
            "tree_method": "hist", "device": device, "seed": seed, "verbosity": 1}


def xgb_fit(data, hp, seed, device, rounds, patience, mds=0.0, tol=TOL):
    import xgboost as xgb
    cb = make_callback(data, patience, tol)
    t0 = time.perf_counter()
    bst = xgb.train(xgb_params(data, hp, seed, device, mds), data.dtrain, num_boost_round=rounds, callbacks=[cb], verbose_eval=False)
    return bst, {"t_boost": time.perf_counter() - t0, "t_callback": cb.seconds, "n_trees": int(bst.num_boosted_rounds()),
                 "stopped_early": int(bst.num_boosted_rounds()) < rounds, "score_first": cb.scores[0], "score_last": cb.scores[-1]}


def xgb_predict(bst, data, Xo, series_scale):
    """Forecast for the origin rows. Category codes unseen in the boosting rows become NaN (HGB routes them as missing)."""
    import xgboost as xgb
    Xo = np.array(Xo, dtype=np.float32, copy=True)
    unseen = 0
    for j, known in data.known.items():
        bad = ~np.isnan(Xo[:, j]) & ~np.isin(Xo[:, j], known)
        unseen += int(bad.sum())
        Xo[bad, j] = np.nan
    t0 = time.perf_counter()
    mu = bst.predict(xgb.DMatrix(Xo, feature_types=data.ft, enable_categorical=True))
    fc = np.clip(mu.astype(np.float64), 0, None).reshape(-1, H) * series_scale[:, None]
    return fc, time.perf_counter() - t0, unseen


def config_mds(bst):
    return [float(v) for v in find_keys(json.loads(bst.save_config()), "max_delta_step")]


# ------------------------------------------------------------------ sklearn engine
def sk_fit(prep, cfg, cat_idx, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    model = HistGradientBoostingRegressor(loss=cfg["loss"], max_iter=cfg["iters"], learning_rate=cfg["lr"], max_leaf_nodes=cfg["leaves"],
                                          min_samples_leaf=cfg["min_leaf"], l2_regularization=1.0, categorical_features=list(cat_idx), random_state=seed)
    t0 = time.perf_counter()
    model.fit(prep.X, prep.y, sample_weight=prep.w)
    return model, time.perf_counter() - t0


def t1_split_reproduction(model, data):
    """Loss of the constant baseline on the regenerated early-stopping rows against the first HGB validation score."""
    ours = -data.baseline_loss()
    theirs = float(model.validation_score_[0])
    return {"ours": ours, "hgb_first_validation_score": theirs, "abs_diff": abs(ours - theirs)}


# ------------------------------------------------------------------ GPU gate (T0)
def gpu_gate():
    import xgboost as xgb
    info = {"nvidia_smi": None, "ran_on_cuda": False}
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30)
        info["nvidia_smi"] = out.stdout
        print(out.stdout, flush=True)
        name = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
        info["gpu"] = name
    except Exception as e:
        raise SystemExit(f"E13 P0 STOP: no GPU visible (nvidia-smi failed: {e}). Check enable_gpu and the accelerator.")
    if not info.get("gpu"):
        raise SystemExit("E13 P0 STOP: nvidia-smi lists no GPU.")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20000, 6)).astype(np.float32)
    y = rng.poisson(np.exp(0.3 * X[:, 0])).astype(np.float32)
    d = xgb.QuantileDMatrix(X, label=y)
    peak = GpuPeak()
    with peak:
        bst = xgb.train({"objective": "count:poisson", "device": "cuda", "tree_method": "hist", "max_depth": 6}, d, num_boost_round=200)
        bst.predict(xgb.DMatrix(X))
    devices = [str(v) for v in find_keys(json.loads(bst.save_config()), "device")]
    info["config_devices"] = devices
    info["tiny_fit_peak_gpu_mb"] = peak.peak_mb
    info["ran_on_cuda"] = any(v.startswith("cuda") for v in devices)
    print(f"T0 GPU gate: {info['gpu']}; XGBoost config devices {devices}; tiny fit peak GPU memory {peak.peak_mb} MB", flush=True)
    if not info["ran_on_cuda"]:
        raise SystemExit(f"E13 P0 STOP: XGBoost did not run on cuda (config devices {devices}).")
    return info


def env_record():
    import platform
    rec = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count()}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "xgboost", "torch", "psutil"):
        try:
            m = __import__(mod)
            rec[mod] = m.__version__
            if mod == "torch":
                rec["torch_cuda"] = bool(m.cuda.is_available())
                rec["torch_cuda_version"] = m.version.cuda
        except Exception:
            rec[mod] = None
    print("environment:", json.dumps(rec), flush=True)
    return rec


# ------------------------------------------------------------------ shared per-origin probe (also used by the self-test)
def probe_origin(o, fresh_ts, ci, cat_idx, cfg, device, load_origin, run_tuning, run_determinism, log=print):
    r = {"origin": o}
    # sklearn path: rows, fit, forecast
    t0 = time.perf_counter()
    p_sk = prepare(fresh_ts, o, SEED, ci)
    r["t_rows_sk"] = time.perf_counter() - t0
    r["hash_sk"] = prep_hashes(p_sk)
    model, t_fit = sk_fit(p_sk, cfg, cat_idx, SEED)
    Xo, s = load_origin(o)
    t0 = time.perf_counter()
    fc_sk = np.clip(model.predict(Xo[:, ci]), 0, None).reshape(-1, H) * s[:, None]
    r["sk"] = {"t_fit": t_fit, "t_predict": time.perf_counter() - t0, "n_iter": int(model.n_iter_), "rows": int(len(p_sk.y)),
               "finite_nonneg": bool(np.isfinite(fc_sk).all() and (fc_sk >= 0).all()), "mean_forecast": float(fc_sk.mean())}
    log(f"origin {o} sklearn: rows {r['sk']['rows']}, fit {t_fit:.1f}s, n_iter {r['sk']['n_iter']}", flush=True)

    # XGBoost path: rows rebuilt independently by the same shared function
    t0 = time.perf_counter()
    p_xg = prepare(fresh_ts, o, SEED, ci)
    r["t_rows_xgb"] = time.perf_counter() - t0
    r["hash_xgb"] = prep_hashes(p_xg)
    r["hash_equal"] = all(r["hash_sk"][k] == r["hash_xgb"][k] for k in ("X", "y", "w", "n"))
    rss0 = rss_mb()
    gpu = GpuPeak()
    with gpu:
        data = XgbData(p_xg, SEED, cat_idx)
        r["rss_growth_mb_matrices"] = rss_mb() - rss0
        r["t1"] = t1_split_reproduction(model, data)
        t_before = time.perf_counter()
        mds = 0.0
        bst, fit = xgb_fit(data, MATCHED, SEED, device, A_ROUNDS, A_PATIENCE, mds)
        fc_xg, t_pred, unseen = xgb_predict(bst, data, Xo[:, ci], s)
        if not (np.isfinite(fc_xg).all() and (fc_xg >= 0).all()):
            log(f"origin {o}: non-finite XGBoost forecast with max_delta_step 0, repeating with 0.7 (flagged)", flush=True)
            mds = 0.7
            bst, fit = xgb_fit(data, MATCHED, SEED, device, A_ROUNDS, A_PATIENCE, mds)
            fc_xg, t_pred, unseen = xgb_predict(bst, data, Xo[:, ci], s)
    r["xgb"] = {"t_build": data.t_build, **fit, "t_predict": t_pred, "rows": int(len(p_xg.y)), "n_train_rows": data.n_train, "n_val_rows": data.n_val,
                "peak_gpu_mb": gpu.peak_mb, "mu0": data.mu0, "max_delta_step_used": mds, "max_delta_step_config": config_mds(bst),
                "unseen_category_cells": unseen, "finite_nonneg": bool(np.isfinite(fc_xg).all() and (fc_xg >= 0).all()),
                "mean_forecast": float(fc_xg.mean()), "uses_all_built_trees": bool(np.array_equal(
                    bst.predict(data.dval, iteration_range=(0, fit["n_trees"])), bst.predict(data.dval)))}
    a, b = fc_xg.ravel(), fc_sk.ravel()
    r["engine_comparison_label_free"] = {"mean_ratio_xgb_over_sk": float(a.mean() / b.mean()) if b.mean() > 0 else None,
                                         "pearson": float(np.corrcoef(a, b)[0, 1])}
    log(f"origin {o} xgboost: build {data.t_build:.1f}s boost {fit['t_boost']:.1f}s (callback {fit['t_callback']:.1f}s) trees {fit['n_trees']} "
        f"predict {t_pred:.2f}s peak GPU {gpu.peak_mb} MB; hashes equal {r['hash_equal']}; T1 diff {r['t1']['abs_diff']:.2e}", flush=True)

    if run_determinism:
        pa = bst.predict(data.dval)
        bst2, _ = xgb_fit(data, MATCHED, SEED, device, A_ROUNDS, A_PATIENCE, mds)                    # same matrices
        data3 = XgbData(p_xg, SEED, cat_idx)                                                          # rebuilt matrices
        bst3, _ = xgb_fit(data3, MATCHED, SEED, device, A_ROUNDS, A_PATIENCE, mds)
        f2, _, _ = xgb_predict(bst2, data, Xo[:, ci], s)
        f3, _, _ = xgb_predict(bst3, data3, Xo[:, ci], s)
        r["determinism"] = {"max_abs_diff_same_matrices": float(np.abs(fc_xg - f2).max()), "max_abs_diff_rebuilt_matrices": float(np.abs(fc_xg - f3).max()),
                            "val_margin_equal_same": bool(np.array_equal(pa, bst2.predict(data.dval))), "trees": [int(bst.num_boosted_rounds()), int(bst2.num_boosted_rounds()), int(bst3.num_boosted_rounds())]}
        log(f"origin {o} determinism: {r['determinism']}", flush=True)
        del data3, bst2, bst3

    if run_tuning:
        r["tuning"] = {}
        for name, hp in SETTINGS.items():
            g2 = GpuPeak()
            with g2:
                bst_s, fit_s = xgb_fit(data, hp, SEED, device, B_ROUNDS, B_PATIENCE, mds)
                _, t_p, _ = xgb_predict(bst_s, data, Xo[:, ci], s)
            r["tuning"][name] = {**fit_s, "t_predict": t_p, "peak_gpu_mb": g2.peak_mb, "hp": hp}
            log(f"origin {o} setting {name}: boost {fit_s['t_boost']:.1f}s trees {fit_s['n_trees']} stopped early {fit_s['stopped_early']} peak GPU {g2.peak_mb} MB", flush=True)
            del bst_s
    del data, bst, p_sk, p_xg, model
    return r


def row_count_independent(v2, o):
    """Eligible rows of the E9.1 rule counted straight from the cached horizon columns (check T4)."""
    hidx = v2.ALL.index("h")
    total = 0
    for t in range(v2.TRAIN_MIN, o, v2.TRAIN_STEP):
        total += int(np.count_nonzero(np.load(os.path.join(v2.CACHE, f"X_{t}.npy"), mmap_mode="r")[:, hidx] <= (o - t)))
    return total


# ------------------------------------------------------------------ train mode (Kaggle GPU)
def train(root: Path, out: Path):
    import pandas as pd
    import sklearn
    import xgboost as xgb
    out.mkdir(parents=True, exist_ok=True)
    results = {"env": env_record()}
    assert sklearn.__version__ == "1.8.0", sklearn.__version__
    results["gpu"] = gpu_gate()                                                                       # T0, stops the kernel without a GPU
    assert max(PROBE) <= 118
    sys.path.insert(0, str(root / "scripts"))
    e91 = load_module("e9_1_fresh_rows", root / "scripts" / "e9_1_fresh_rows.py")
    b1 = load_module("b1_thanh_phan", root / "thu_nghiem_toi_uu" / "b1_thanh_phan.py")
    v2 = b1.v2
    base = v2.base
    cfg = dict(b1.GBM["gbm"])
    assert cfg == {"loss": "poisson", "iters": 250, "lr": 0.07, "leaves": 63, "min_leaf": 100, "p": 0.5}, cfg
    info = json.loads((root / "mo_hinh" / "thong_tin_mo_hinh.json").read_text(encoding="utf-8"))
    v2.SEED = SEED
    v2.CACHE = str(out / "cache")
    Path(v2.CACHE).mkdir(exist_ok=True)

    t0 = time.time()
    D_cut, ids, weeks, _ = base.load_data()
    D = b1.lich_su_tu_tuan_ban_dau(D_cut, ids, weeks)
    assert len(weeks) == 131 and weeks[-1] == pd.Timestamp("2023-01-02"), len(weeks)
    assert tuple(base.VAL_ORIGINS) == e91.OLD_VAL and tuple(e91.SELECT) == SELECT
    results["setup"] = {"t_load": time.time() - t0}
    print(f"E13 P0: {len(ids)} series, {len(weeks)} weeks, xgboost {xgb.__version__}, sklearn {sklearn.__version__}", flush=True)

    leak = e91.leakage_test(v2, D)
    (out / "leakage_test.json").write_text(json.dumps(leak, indent=1), encoding="utf-8")
    results["leakage"] = leak

    t0 = time.time()
    needed = sorted(set(range(v2.TRAIN_MIN, max(PROBE), v2.TRAIN_STEP)) | set(PROBE))
    for t in needed:
        v2.cache_origin(t, D, t + H <= len(weeks))
    assert v2.ALL == info["dac_trung"], "feature list differs from the published model"
    needed_a = sorted(set(range(v2.TRAIN_MIN, max(SELECT), v2.TRAIN_STEP)) | set(SELECT))
    results["setup"].update({"t_features_total": time.time() - t0, "n_cached": len(needed), "n_cached_pair_a": len(needed_a), "n_columns": len(v2.ALL)})
    print(f"features {len(needed)} origins cached in {time.time() - t0:.0f}s, {len(v2.ALL)} columns", flush=True)

    ci = list(range(len(v2.ALL)))
    cat_idx = [v2.ALL.index(c) for c in CAT_NAMES]
    fresh_ts = e91.make_training_set_fresh(v2)

    def load_origin(o):
        return np.load(os.path.join(v2.CACHE, f"X_{o}.npy")), np.load(os.path.join(v2.CACHE, f"s_{o}.npy"))

    results["origins"] = {}
    for o in PROBE:
        r = probe_origin(o, fresh_ts, ci, cat_idx, cfg, "cuda", load_origin, o in TUNING_ORIGINS, o == 66)
        r["row_count_independent"] = row_count_independent(v2, o)
        results["origins"][str(o)] = r
        (out / "p0_results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    results["stopping_rule_unit_test"] = stopping_rule_unit_test()
    results["done"] = True
    (out / "p0_results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    print("DONE", flush=True)


def stopping_rule_unit_test():
    """T5 part 1: the copied rule equals scikit-learn's own _should_stop on random score sequences."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    rng = np.random.default_rng(7)
    checked = 0
    for patience in (10, 20):
        est = HistGradientBoostingRegressor(n_iter_no_change=patience, tol=TOL)
        for _ in range(400):
            n = int(rng.integers(1, 60))
            scores = list(np.cumsum(rng.normal(0.0, 1e-6, size=n)) + (rng.random() < 0.5) * np.linspace(0, 1e-5, n))
            assert should_stop(scores, patience, TOL) == est._should_stop(scores), (patience, scores)
            checked += 1
    return {"sequences_checked": checked, "equal": True}


# ------------------------------------------------------------------ self-test (local, synthetic)
def make_fake_v2(tmp: Path, n_series, origins, max_rows, seed=0):
    rng = np.random.default_rng(seed)
    n_cols = 54
    names = [f"f{j}" for j in range(n_cols)]
    names[0], names[1], names[2] = "h", "group", "client"
    ns = types.SimpleNamespace(TRAIN_MIN=30, TRAIN_STEP=3, MAX_ROWS=max_rows, CACHE=str(tmp), ALL=names)
    group = rng.integers(0, 5, n_series)
    client = rng.integers(0, 12, n_series)
    for t in origins:
        X = rng.normal(size=(n_series * H, n_cols)).astype(np.float32)
        X[:, 0] = np.tile(np.arange(1, H + 1), n_series)
        X[:, 1] = np.repeat(group, H)
        X[:, 2] = np.repeat(client, H)
        X[:, 3] = np.nan                                                       # an always-missing column (early-origin seasonal features)
        X[: n_series * H // 3, 4] = np.nan                                     # a partly missing column
        s = rng.uniform(0.5, 50.0, n_series)
        mu = np.exp(0.4 * X[:, 5] + 0.3 * (X[:, 1] == 2)) * 1.5
        y = rng.poisson(mu).astype(np.float32)
        np.save(tmp / f"X_{t}.npy", X)
        np.save(tmp / f"y_{t}.npy", y)
        np.save(tmp / f"s_{t}.npy", s)
        np.save(tmp / f"idx_{t}.npy", np.arange(n_series))
    return ns


def selftest():
    import tempfile
    import xgboost as xgb
    import sklearn
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    e91 = load_module("e9_1_fresh_rows", Path(__file__).resolve().parent / "e9_1_fresh_rows.py")
    print(f"selftest: sklearn {sklearn.__version__}, xgboost {xgb.__version__}", flush=True)
    st = stopping_rule_unit_test()
    print("T5 stopping rule equals scikit-learn on", st["sequences_checked"], "random sequences", flush=True)
    cfg = {"loss": "poisson", "iters": 250, "lr": 0.07, "leaves": 63, "min_leaf": 100, "p": 0.5}
    origins = list(range(30, 78, 3))
    for label, max_rows in (("cap not binding", 10 ** 9), ("cap binding", 30000)):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            v2 = make_fake_v2(tmp, 400, origins + [78], max_rows)
            fresh_ts = e91.make_training_set_fresh(v2)
            o = 78
            ci = list(range(54))
            cat_idx = [1, 2]
            elig = row_count_independent(v2, o)
            Xr, yr, wr = fresh_ts(o, SEED)
            if max_rows > elig:
                assert len(yr) == elig, (len(yr), elig)
            else:
                assert 0.9 * max_rows < len(yr) <= 1.1 * max_rows, (len(yr), max_rows)
            assert len(yr) > 10000, "HGB early stopping needs more than 10,000 rows"
            a, b = fresh_ts(o, SEED), fresh_ts(o, SEED)
            assert all(np.array_equal(x, y_, equal_nan=True) for x, y_ in zip(a, b)), "row function is not deterministic"
            assert not np.array_equal(fresh_ts(o, SEED + 1)[1], yr) or max_rows > elig, "seed has no effect on the capped rows"

            def load_origin(oo):
                return np.load(tmp / f"X_{oo}.npy"), np.load(tmp / f"s_{oo}.npy")

            r = probe_origin(o, fresh_ts, ci, cat_idx, cfg, "cpu", load_origin, run_tuning=True, run_determinism=True, log=print)
            assert r["hash_equal"], "row hashes differ between the engine paths"
            assert r["t1"]["abs_diff"] < 1e-9, r["t1"]
            assert r["sk"]["finite_nonneg"] and r["xgb"]["finite_nonneg"]
            assert r["xgb"]["uses_all_built_trees"]
            assert r["xgb"]["max_delta_step_used"] == 0.0 and all(v == 0.0 for v in r["xgb"]["max_delta_step_config"]), r["xgb"]["max_delta_step_config"]
            assert r["determinism"]["max_abs_diff_same_matrices"] == 0.0 and r["determinism"]["max_abs_diff_rebuilt_matrices"] == 0.0, r["determinism"]
            assert r["xgb"]["n_trees"] >= 1 and set(r["tuning"]) == set(SETTINGS)
            print(f"selftest [{label}]: rows {len(yr)}, eligible {elig}, hashes equal, T1 diff {r['t1']['abs_diff']:.1e}, "
                  f"trees xgb {r['xgb']['n_trees']} sklearn {r['sk']['n_iter']}, determinism ok, max_delta_step {r['xgb']['max_delta_step_config']}", flush=True)
    print("selftest: all checks passed", flush=True)


# ------------------------------------------------------------------ report mode (local, light)
def interp_cost(R, key_fn, origins):
    xs = [o for o in PROBE if str(o) in R["origins"]]
    ys = [key_fn(R["origins"][str(o)]) for o in xs]
    return float(np.mean(np.interp(list(origins), xs, ys)))


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def project(R):
    O = R["origins"]
    c_fit = lambda r: r["t_rows_xgb"] + r["xgb"]["t_build"] + r["xgb"]["t_boost"] + r["xgb"]["t_predict"]
    c_reuse = lambda r: r["xgb"]["t_boost"] + r["xgb"]["t_predict"]
    cbar = interp_cost(R, c_fit, SELECT)
    cbar_reuse = interp_cost(R, c_reuse, SELECT)
    s = R["setup"]
    per_origin = s["t_features_total"] / s["n_cached"]
    t_setup = s["t_load"] + per_origin * s["n_cached_pair_a"]
    H_A = (t_setup + 87 * cbar) / 3600
    P = {"cbar_fit": cbar, "cbar_reuse": cbar_reuse, "t_setup": t_setup, "H_A": H_A}
    study = {}
    m66, m118 = O["66"]["xgb"]["t_build"] + O["66"]["t_rows_xgb"], O["118"]["xgb"]["t_build"] + O["118"]["t_rows_xgb"]
    for name in SETTINGS:
        b66 = O["66"]["tuning"][name]["t_boost"] + O["66"]["tuning"][name]["t_predict"]
        b118 = O["118"]["tuning"][name]["t_boost"] + O["118"]["tuning"][name]["t_predict"]
        for scheme, (e_lo, e_hi, late) in {"rebuild": (b66 + m66, b118 + m118, b118 + m118), "reuse": (b66, b118, b118)}.items():
            study[(name, scheme)] = {"early_lo": 30 * 8 * e_lo / 3600, "early_hi": 30 * 8 * e_hi / 3600, "late": 30 * 8 * late / 3600,
                                     "fit_seconds_late": late}
    P["study"] = study
    reuse_saving = 1 - np.mean([study[(n, "reuse")]["fit_seconds_late"] for n in SETTINGS]) / np.mean([study[(n, "rebuild")]["fit_seconds_late"] for n in SETTINGS])
    P["reuse_saving_fraction"] = float(reuse_saving)
    rss_8 = 8 * max(O[str(o)]["rss_growth_mb_matrices"] for o in PROBE) / 1024
    P["cache_8_origins_gb"] = float(rss_8)
    use_reuse = reuse_saving >= 0.20 and rss_8 <= 8
    P["use_reuse"] = bool(use_reuse)
    scheme = "reuse" if use_reuse else "rebuild"
    P["scheme"] = scheme
    mean_setting = lambda key: float(np.mean([study[(n, scheme)][key] for n in SETTINGS]))
    P["study_hours_early_hi"], P["study_hours_early_lo"], P["study_hours_late"] = mean_setting("early_hi") + t_setup / 3600, mean_setting("early_lo") + t_setup / 3600, mean_setting("late") + t_setup / 3600
    rescoring = 135 * study[("default_matched", scheme)]["fit_seconds_late"] / 3600
    P["rescoring_hours"] = rescoring
    P["H_B1"] = (mean_setting("early_hi") + mean_setting("late")) + rescoring + t_setup / 3600
    P["D1"] = "one GPU session for all 87 fits" if H_A <= 6 else "one GPU session per seed"
    P["D2"] = ("each fold study in one session" if max(P["study_hours_early_hi"], P["study_hours_late"]) <= 9 else "split a study across sessions with the Optuna journal (N stays 30)")
    P["D3"] = f"build matrices once per origin and reuse (saving {100 * reuse_saving:.0f} percent, 8 cached origins {rss_8:.1f} GB)" if use_reuse else f"rebuild matrices per trial (saving {100 * reuse_saving:.0f} percent, 8 cached origins {rss_8:.1f} GB)"
    P["D4"] = "ask the project owner or spread B1 over two weeks" if H_A + P["H_B1"] + 2 > 24 else "within the assumed weekly quota"
    sk118 = O["118"]["sk"]["t_fit"] + O["118"]["t_rows_sk"]
    xg118 = c_fit(O["118"])
    P["speedup_118"] = float(sk118 / xg118)
    P["speedup_boost_only_118"] = float(O["118"]["sk"]["t_fit"] / O["118"]["xgb"]["t_boost"])
    return P


def tests(R):
    O = R["origins"]
    T = {}
    T["T0 GPU visible and used"] = bool(R["gpu"]["ran_on_cuda"])
    T["T1 early-stopping set reproduction (1e-9) at 66, 92, 118"] = all(O[str(o)]["t1"]["abs_diff"] < 1e-9 for o in PROBE)
    d = O["66"]["determinism"]
    T["T2 determinism at 66 (max difference exactly 0)"] = d["max_abs_diff_same_matrices"] == 0.0 and d["max_abs_diff_rebuilt_matrices"] == 0.0
    T["T3 finite and non-negative forecasts at 66, 92, 118"] = all(O[str(o)]["sk"]["finite_nonneg"] and O[str(o)]["xgb"]["finite_nonneg"] for o in PROBE)
    T["T4 identical rows (SHA-256 at 66 and 118, count checks)"] = (O["66"]["hash_equal"] and O["118"]["hash_equal"] and O["66"]["sk"]["rows"] == O["66"]["row_count_independent"]
                                                                  and 1_100_000 < O["118"]["sk"]["rows"] <= 1_200_000)
    T["T5 stopping rule and all built trees kept"] = bool(R["stopping_rule_unit_test"]["equal"]) and all(
        O[str(o)]["xgb"]["uses_all_built_trees"] for o in PROBE)
    T["T6 max_delta_step 0 in the saved config"] = all(all(v == 0.0 for v in O[str(o)]["xgb"]["max_delta_step_config"]) and O[str(o)]["xgb"]["max_delta_step_used"] == 0.0 for o in PROBE)
    return T


def report(results: Path, md_out: Path):
    R = json.loads(results.read_text(encoding="utf-8"))
    assert R.get("done"), "the results file is incomplete"
    O = R["origins"]
    T, P = tests(R), project(R)
    md = ["# E13 P0 results tables (generated by `scripts/e13_p0_probe.py report`)", ""]
    md.append("## Environment\n\n" + md_table(["Item", "Value"], [[k, v] for k, v in R["env"].items()]) + f"\n\nGPU: {R['gpu']['gpu']}; XGBoost config devices {R['gpu']['config_devices']}.")
    rows = []
    for o in PROBE:
        r = O[str(o)]
        rows.append([o, r["sk"]["rows"], f"{r['t_rows_sk']:.1f}", f"{r['sk']['t_fit']:.1f}", f"{r['sk']['t_predict']:.2f}", r["sk"]["n_iter"],
                     f"{r['t_rows_xgb']:.1f}", f"{r['xgb']['t_build']:.1f}", f"{r['xgb']['t_boost']:.1f}", f"{r['xgb']['t_callback']:.1f}", f"{r['xgb']['t_predict']:.2f}",
                     r["xgb"]["n_trees"], f"{r['xgb']['peak_gpu_mb']:.0f}", f"{r['rss_growth_mb_matrices']:.0f}"])
    md.append("\n## Timing and rounds (seconds)\n\n" + md_table(["Origin", "Rows", "sk rows s", "sk fit s", "sk predict s", "sk n_iter", "xgb rows s", "xgb matrix s", "xgb boost s", "of which callback s", "xgb predict s", "xgb trees", "peak GPU MB", "matrix RSS MB"], rows))
    md.append("\n## Label-free checks\n\n" + md_table(["Check", "Result"], [[k, "pass" if v else "FAIL"] for k, v in T.items()]))
    rows = [[o, O[str(o)]["t1"]["abs_diff"], O[str(o)]["hash_equal"], O[str(o)]["hash_xgb"]["X"][:12], O[str(o)]["hash_sk"]["X"][:12], O[str(o)]["row_count_independent"],
             f"{O[str(o)]['engine_comparison_label_free']['mean_ratio_xgb_over_sk']:.3f}", f"{O[str(o)]['engine_comparison_label_free']['pearson']:.3f}"] for o in PROBE]
    md.append("\n## Detail of checks\n\n" + md_table(["Origin", "T1 abs diff", "Hashes equal", "X hash xgb", "X hash sk", "Independent row count", "Mean forecast ratio xgb/sk (informational)", "Pearson (informational)"], rows))
    d = O["66"]["determinism"]
    md.append(f"\nDeterminism at origin 66: maximum absolute forecast difference {d['max_abs_diff_same_matrices']} (same matrices) and {d['max_abs_diff_rebuilt_matrices']} (rebuilt matrices); trees {d['trees']}.")
    rows = []
    for name in SETTINGS:
        for o in TUNING_ORIGINS:
            t = O[str(o)]["tuning"][name]
            rows.append([name, o, f"{t['t_boost']:.1f}", t["n_trees"], t["stopped_early"], f"{t['peak_gpu_mb']:.0f}"])
    md.append("\n## Tuning-cost settings (cap 1000 rounds, patience 20, matrices reused)\n\n" + md_table(["Setting", "Origin", "Boost s", "Trees", "Stopped early", "Peak GPU MB"], rows))
    rows = [[name, scheme, f"{v['early_lo']:.2f}", f"{v['early_hi']:.2f}", f"{v['late']:.2f}"] for (name, scheme), v in P["study"].items()]
    md.append("\n## Projected hours of one 30-trial study (8 fits per trial, setup excluded)\n\n" + md_table(["Setting", "Matrices", "Early block low", "Early block high", "Late block"], rows))
    rows = [["Pair A GPU hours H_A", f"{P['H_A']:.2f}", P["D1"]], ["B1 total GPU hours H_B1 (upper bound)", f"{P['H_B1']:.2f}", P["D4"]],
            ["Study hours incl. setup, early block (high), late block", f"{P['study_hours_early_hi']:.2f}, {P['study_hours_late']:.2f}", P["D2"]],
            ["Matrix reuse saving", f"{100 * P['reuse_saving_fraction']:.0f} percent", P["D3"]],
            ["XGBoost over sklearn speedup at 118 (incl. rows and matrices)", f"{P['speedup_118']:.1f}", f"boost only {P['speedup_boost_only_118']:.1f}"]]
    md.append("\n## Projections and decisions\n\n" + md_table(["Quantity", "Value", "Decision"], rows))
    all_pass = all(T.values())
    if not T["T0 GPU visible and used"] or not T["T2 determinism at 66 (max difference exactly 0)"] or not T["T3 finite and non-negative forecasts at 66, 92, 118"]:
        d5 = "NO-GO or REPEAT (see failed checks)"
    elif not all_pass:
        d5 = "REPEAT (repairable label-free check failed)"
    elif P["speedup_118"] >= 2:
        d5 = "GO"
    else:
        d5 = "GO WITH NOTE (speedup below 2, owner decides)"
    md.append(f"\nD5 XGBoost branch: {d5}.")
    md_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("Kiểm tra không dùng nhãn:", {k.split(" ")[0]: ("đạt" if v else "KHÔNG ĐẠT") for k, v in T.items()})
    print(f"Tốc độ gấp {P['speedup_118']:.1f} lần sklearn tại mốc 118 (chỉ phần boosting: {P['speedup_boost_only_118']:.1f})")
    print(f"Ước tính giờ GPU: cặp A {P['H_A']:.2f} h; B1 {P['H_B1']:.2f} h; mỗi nghiên cứu 30 lần thử: sớm tối đa {P['study_hours_early_hi']:.2f} h, muộn {P['study_hours_late']:.2f} h")
    print("Quyết định D1:", P["D1"], "| D2:", P["D2"], "| D3:", P["D3"], "| D4:", P["D4"])
    print("D5 nhánh XGBoost:", d5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selftest", "train", "report"])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--results", type=Path)
    ap.add_argument("--md-out", type=Path)
    a = ap.parse_args()
    if a.mode == "selftest":
        selftest()
    elif a.mode == "train":
        train(a.root, a.out)
    else:
        report(a.results, a.md_out)


if __name__ == "__main__":
    main()
