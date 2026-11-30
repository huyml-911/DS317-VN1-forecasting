"""E11 deep learning ladder on the train side (selection and old validation origins only).
Pre-registration: reports/2026-11-30_dl_v2_gpu_rerun.md

Modes
  train   (Kaggle GPU or local smoke):  python e11_dl_v2.py train --root <bundle dir> --out <dir> [--phase A|B] [--smoke]
  report  (local, light):                .venv/Scripts/python.exe -I scripts/e11_dl_v2.py report --pulled <dir> --e9 <e9_1 pulled dir> --tables-out <md> --json-out <json>

Leakage guard: the bundle holds the long table bounded to week index 130; only the 29 selection origins are processed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import torch  # noqa: E402

# neuralforecast imports the xlstm package, which reads CUDA_HOME at import time; only the pure PyTorch blocks are used here.
os.environ.setdefault("CUDA_HOME", os.path.dirname(torch.__file__))
H = 13
SELECT = (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107,
          109, 111, 113, 115, 117, 118)
OLD_VAL = (79, 92, 105, 118)
SUBSET = (66, 79, 92, 105, 118)
assert len(SELECT) == 29 and max(SELECT) + H - 1 == 130
CONTROL_TARGET = {"old_val": 58.12, "selection": 64.05}
GROUP_NAMES = ("smooth", "erratic", "intermittent", "lumpy", "new")
BUCKETS = {"h1-3": (0, 1, 2), "h4-6": (3, 4, 5), "h7-9": (6, 7, 8), "h10-13": (9, 10, 11, 12)}
INPUT_SIZE, LEVEL_LAG, MIN_TRAIN_LEN, WEIGHT_P, IS_LAG = 52, 13, 27, 1.0, 26
RUNGS = ("R0", "R1a", "R1b", "R2", "R3")
MODELS = ("moderntcn", "timexer")
ARMS = ("LSTM-D", "LSTM-R", "LSTM-F")
MAX_HOURS = 10.5
FREQ = "W-MON"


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


# ------------------------------------------------------------------ data and panels
class Ctx:
    def __init__(self, root: Path, n_series=None):
        sys.path.insert(0, str(root / "scripts"))
        self.v2 = load_module("forecast_v2", root / "scripts" / "07_forecast_v2.py")
        self.base = self.v2.base
        self.D, self.ids, self.weeks, self.seller0 = self.base.load_data()
        assert len(self.weeks) == 131 and self.weeks[-1] == pd.Timestamp("2023-01-02"), len(self.weeks)
        self.keep = np.ones(len(self.ids), dtype=bool)
        if n_series:                                                       # smoke subset
            self.keep[:] = False
            self.keep[np.random.default_rng(0).choice(len(self.ids), n_series, replace=False)] = True
        self.long = self.build_long(self.D)
        self.stores = {}
        self.cal = self.calendar_table(pd.date_range(self.weeks[0], periods=len(self.weeks) + H, freq="7D"))

    def build_long(self, D):
        n, T = D["Rh"].shape
        c = np.concatenate([np.zeros((n, 1)), np.cumsum(D["Rh"], axis=1)], axis=1)
        t = np.arange(T)
        hi, lo = np.clip(t - LEVEL_LAG, 0, T), np.clip(t - LEVEL_LAG - 13, 0, T)
        level = (c[:, hi] - c[:, lo]) / 13.0                               # mean of weeks [t-26, t-13): only looks before the cut
        rr, tt = np.nonzero((t[None, :] >= D["start"][:, None]) & self.keep[:, None])
        return pd.DataFrame({"unique_id": self.ids[rr], "ds": self.weeks.values[tt], "t": tt.astype(np.int32), "row": rr.astype(np.int32),
                             "y": D["Rh"][rr, tt], "level": level[rr, tt]})

    @staticmethod
    def calendar_table(dates):
        week = dates.isocalendar().week.to_numpy().astype(float)
        month = dates.month.to_numpy().astype(float)
        return pd.DataFrame({"ds": dates, "cal_woy_sin": np.sin(2 * np.pi * week / 52), "cal_woy_cos": np.cos(2 * np.pi * week / 52),
                             "cal_mon_sin": np.sin(2 * np.pi * month / 12), "cal_mon_cos": np.cos(2 * np.pi * month / 12)})

    def store(self, o):
        if o not in self.stores:
            self.stores[o] = self.v2.init_store(o, self.D)
        return self.stores[o]

    def scale(self, o, D=None):
        D = D or self.D
        st = self.base.series_state(o, D)
        m13, m52 = self.base.wmean(D["Rh"], o, 13, st["age"]), self.base.wmean(D["Rh"], o, 52, st["age"])
        return np.where(m13 > 0, m13, m52), st


def panel(ctx, o, rung, s, long=None):
    """Long frame for origin o: only weeks t < o. Scaled rungs divide by the series scalar s (s = 0 series are dropped)."""
    long = ctx.long if long is None else long
    d = long[long["t"] < o]
    row = d["row"].to_numpy()
    y = d["y"].to_numpy().copy()
    if rung != "R0":
        ok = s[row] > 0
        d, row, y = d[ok], row[ok], np.clip(y[ok] / s[row[ok]], 0, 30)
    w = np.power(d["level"].to_numpy() + 1e-9, WEIGHT_P)
    out = d[["unique_id", "ds"]].copy()
    out["y"] = y
    out["sample_weight"] = w / w.mean()
    if rung in ("R2", "R3"):
        out = out.merge(ctx.cal, on="ds", how="left")
    return out, row


def static_frame(ctx, df, row_of_uid):
    """Static codes per series. Products with fewer than 5 series in the panel share one bucket (no label is used)."""
    uid = df["unique_id"].unique()
    rows = row_of_uid.loc[uid].to_numpy()
    prod = ctx.D["prod"][rows]
    cnt = pd.Series(prod).value_counts()
    prod = np.where(pd.Series(prod).map(cnt).to_numpy() >= 5, prod, -1)
    return pd.DataFrame({"unique_id": uid, "client_ix": ctx.D["client"][rows], "wh_ix": ctx.D["wh"][rows], "prod_ix": prod})


def futr_frame(ctx, df):
    last = df["ds"].max()
    dates = pd.date_range(last + pd.Timedelta(days=7), periods=H, freq="7D")
    cal = ctx.calendar_table(dates)
    uid = df["unique_id"].unique()
    return pd.DataFrame({"unique_id": np.repeat(uid, H), "ds": np.tile(dates.values, len(uid))}).merge(cal, on="ds", how="left")


def to_matrix(fc, ids, col):
    pos = pd.Series(np.arange(len(ids)), index=ids)
    out = np.zeros((len(ids), H))
    fc = fc.sort_values(["unique_id", "ds"])
    r = pos.loc[fc["unique_id"].to_numpy()].to_numpy().reshape(-1, H)[:, 0]
    out[r] = fc[col].to_numpy().reshape(-1, H)
    return out


def postprocess(fc, group):
    return np.where(np.isin(group, [5, 6, 7])[:, None], 0.0, np.clip(np.nan_to_num(fc), 0, None))


# ------------------------------------------------------------------ models
def make_model(kind, rung, steps, device, seed, cards=None):
    from neuralforecast.losses.pytorch import MAE
    from e11_models import (INIT_BIAS, LSTMFinal, LSTMPos, ModernTCNX, PoissonDeviance, TimeXerX)  # noqa: F401
    from hoc_sau_mo_hinh import ModernTCN, TimeXer
    loss = PoissonDeviance() if (rung in ("R1b", "R2", "R3") or kind.startswith("LSTM")) else MAE()
    val_free = rung == "R3"
    common = dict(h=H, input_size=INPUT_SIZE, loss=loss, valid_loss=MAE(), max_steps=steps, learning_rate=1e-3, num_lr_decays=3,
                  early_stop_patience_steps=-1 if val_free else 5, val_check_steps=max(10, min(100, steps // 10)), batch_size=256,
                  windows_batch_size=1024, inference_windows_batch_size=-1, start_padding_enabled=True, scaler_type="identity",
                  random_seed=seed, alias="m", accelerator=device, devices=1, enable_progress_bar=False, enable_model_summary=False, logger=False)
    exog = {}
    if rung in ("R2", "R3"):
        exog = dict(stat_exog_list=["client_ix", "wh_ix", "prod_ix"], cat_exog_list=["client_ix", "wh_ix", "prod_ix"],
                    categorical_cardinalities=cards, futr_exog_list=["cal_woy_sin", "cal_woy_cos", "cal_mon_sin", "cal_mon_cos"])
    mtcn = dict(patch_size=8, patch_stride=4, d_model=64, num_blocks=2, large_size=13, small_size=5, ffn_ratio=2, dropout=0.2, head_dropout=0.1)
    tx = dict(patch_len=4, d_model=128, n_heads=4, e_layers=2, d_ff=256, dropout=0.1)
    if kind == "moderntcn":
        return ModernTCN(**mtcn, **common) if rung == "R0" else ModernTCNX(**mtcn, positive=True, **exog, **common)
    if kind == "timexer":
        return TimeXer(**tx, **common) if rung == "R0" else TimeXerX(**tx, positive=True, **exog, **common)
    if kind == "LSTM-F":
        return LSTMFinal(positive=True, hidden=128, dropout=0.1, **common)
    if kind in ("LSTM-D", "LSTM-R"):
        lstm_common = {k: v for k, v in common.items() if k != "scaler_type"}
        return LSTMPos(encoder_n_layers=2, encoder_hidden_size=128, encoder_dropout=0.1, decoder_hidden_size=128, decoder_layers=2,
                       recurrent=(kind == "LSTM-R"), scaler_type="identity", **lstm_common)
    raise ValueError(kind)


def fit_predict(ctx, kind, rung, o, seed, steps, device):
    """One model fit at origin o. Returns revenue forecasts for the origin and the in-sample forecast from cutoff o - 26."""
    from neuralforecast import NeuralForecast
    s, st = ctx.scale(o)
    eff_rung = "R1b" if kind.startswith("LSTM") else rung
    df, row = panel(ctx, o, eff_rung, s)
    n_len = df.groupby("unique_id").size()
    train_df = df[df["unique_id"].isin(n_len.index[n_len >= MIN_TRAIN_LEN])]
    row_of_uid = pd.Series(np.arange(len(ctx.ids)), index=ctx.ids)
    kw_fit, cards, sdf_all = {}, None, None
    if rung in ("R2", "R3") and not kind.startswith("LSTM"):
        sdf_all = static_frame(ctx, df, row_of_uid).set_index("unique_id", drop=False)      # codes fixed once per origin
        sdf_train = sdf_all.loc[train_df["unique_id"].unique()].reset_index(drop=True)
        cards = {c: int(sdf_train[c].nunique()) for c in ("client_ix", "wh_ix", "prod_ix")}
        kw_fit["static_df"] = sdf_train
    model = make_model(kind, eff_rung if not kind.startswith("LSTM") else "R1b", steps, device, seed, cards)
    nf = NeuralForecast(models=[model], freq=FREQ, local_scaler_type="standard" if rung == "R0" and not kind.startswith("LSTM") else None)
    t0 = time.time()
    nf.fit(train_df, val_size=0 if rung == "R3" else H, **kw_fit)
    fit_s = time.time() - t0
    fitted = nf.models[0]
    tr, va = getattr(fitted, "train_trajectories", None), getattr(fitted, "valid_trajectories", None)

    def predict(frame):
        kw = {}
        if "static_df" in kw_fit:
            kw["static_df"] = sdf_all.loc[frame["unique_id"].unique()].reset_index(drop=True)
        if rung in ("R2", "R3") and not kind.startswith("LSTM"):
            kw["futr_df"] = futr_frame(ctx, frame)
        fc = nf.predict(df=frame.drop(columns="sample_weight"), **kw)
        fc = fc.reset_index() if "unique_id" not in fc.columns else fc
        return to_matrix(fc, ctx.ids, "m")

    scale_back = (lambda m: m * s[:, None]) if eff_rung != "R0" else (lambda m: m)
    pred = postprocess(scale_back(predict(df)), st["group"])
    cut = ctx.weeks[o - IS_LAG]
    st_is = ctx.base.series_state(o - IS_LAG, ctx.D)
    ins = postprocess(scale_back(predict(df[df["ds"] < cut])), st_is["group"])
    info = {"fit_s": fit_s, "total_s": time.time() - t0, "n_params": int(sum(x.numel() for x in fitted.parameters())),
            "steps_done": int(tr[-1][0]) if tr else -1, "best_val_mae": float(min(v for _, v in va)) if va else None,
            "n_train_series": int(train_df["unique_id"].nunique()), "max_steps": steps}
    return pred, ins, info


# ------------------------------------------------------------------ train mode
def vn1_full(ctx, o, pred):
    sc = ctx.base.score({0: ctx.store(o)}, [0], lambda _: pred)
    return float(100 * (sc["wmape"] + abs(sc["bias"]))) if sc["wmape"] is not None else float("nan")


def reproduction_check(ctx, root: Path, out: Path):
    weights = json.loads((root / "e9_1_ref" / "trong_so_tron.json").read_text(encoding="utf-8"))
    meta = np.load(root / "e9_1_ref" / "meta.npz", allow_pickle=True)
    assert np.array_equal(meta["ids"], ctx.ids), "series order differs from the E9.1 run"
    per = {}
    for o in SELECT:
        with np.load(root / "e9_1_ref" / "du_bao" / f"o{o}.npz") as z:
            d = {k: z[k] for k in z.files}
        store = ctx.store(o)
        assert np.array_equal(d["group"], store["group"].astype(np.uint8)) and np.array_equal(d["valid"], store["valid"])
        assert np.allclose(d["actual"], store["actual"], atol=1e-3)
        pred = blend(d["group"], d["gbm_control"].astype(np.float64), d["c2"].astype(np.float64), d["naive"].astype(np.float64),
                     d["tsb"].astype(np.float64), weights)
        per[o] = vn1_full(ctx, o, pred)
    repro = {"old_val": float(np.mean([per[o] for o in OLD_VAL])), "selection": float(np.mean([per[o] for o in SELECT]))}
    (out / "control_repro.json").write_text(json.dumps({"measured": repro, "target": CONTROL_TARGET, "per_origin": per}, indent=1), encoding="utf-8")
    print(f"reproduction of the blend reference: old validation {repro['old_val']:.4f} (58.12), selection {repro['selection']:.4f} (64.05)", flush=True)
    assert all(abs(repro[k] - CONTROL_TARGET[k]) < 0.006 for k in repro), "the blend reference does not reproduce"


def leakage_test(ctx, origins=(66, 100, 118), n_series=300):
    """Replace every value at weeks >= o with random numbers: the training frames of every rung and the scale must not change."""
    rng0 = np.random.default_rng(7)
    sub = rng0.choice(len(ctx.ids), min(n_series, len(ctx.ids)), replace=False)
    report = {}
    for o in origins:
        rng = np.random.default_rng(12345 + o)
        Dm = dict(ctx.D)
        for k in ("Rh", "Qh", "R", "P", "Praw"):
            a = np.array(ctx.D[k], dtype=np.float64, copy=True)
            a[:, o:] = rng.uniform(0.0, 500.0, size=a[:, o:].shape)
            Dm[k] = a
        s0, _ = ctx.scale(o)
        s1, _ = ctx.scale(o, Dm)
        assert np.array_equal(s0[sub], s1[sub]), f"scale changed at origin {o}"
        long_m = ctx.build_long(Dm)
        for rung in ("R0", "R1b", "R2"):
            a, _ = panel(ctx, o, rung, s0)
            b, _ = panel(ctx, o, rung, s1, long=long_m)
            assert a.equals(b), f"training frame changed at origin {o}, rung {rung}"
        # sensitivity: weeks >= o do differ between the two long tables
        assert not ctx.long[ctx.long["t"] >= o]["y"].reset_index(drop=True).equals(long_m[long_m["t"] >= o]["y"].reset_index(drop=True))
        report[o] = "ok"
        print(f"leakage test origin {o}: frames and scale unchanged when weeks >= {o} are randomized", flush=True)
    return report


def save_ref(ctx, out: Path, o):
    p = out / "ref" / f"o{o}.npz"
    if p.exists():
        return
    st, st_is = ctx.store(o), ctx.store(o - IS_LAG)
    s, _ = ctx.scale(o)
    np.savez_compressed(p, actual=st["actual"].astype(np.float32), valid=st["valid"], group=st["group"].astype(np.uint8),
                        actual_is=st_is["actual"].astype(np.float32), valid_is=st_is["valid"], group_is=st_is["group"].astype(np.uint8),
                        scale=s.astype(np.float32))
    ctx.stores.pop(o - IS_LAG, None)


def run_fit(ctx, out: Path, kind, rung, seed, o, steps, device, t_start):
    f = out / "du_bao" / f"{kind}__{rung}__s{seed}__o{o}.npz"
    if f.exists():
        return json.loads(str(np.load(f, allow_pickle=True)["info"]))
    if (time.time() - t_start) / 3600 > MAX_HOURS:
        raise TimeoutError("wall clock guard reached")
    pred, ins, info = fit_predict(ctx, kind, rung, o, seed, steps, device)
    info.update(kind=kind, rung=rung, seed=seed, origin=o)
    save_ref(ctx, out, o)
    np.savez_compressed(f, pred=pred.astype(np.float32), ins=ins.astype(np.float32), info=json.dumps(info))
    print(f"{kind:10s} {rung:4s} s{seed} o{o:3d}: full VN1 {vn1_full(ctx, o, pred):7.2f}, fit {info['fit_s']:.0f}s, steps {info['steps_done']}/{info['max_steps']}, "
          f"series {info['n_train_series']}", flush=True)
    return info


def r3_steps_from(out: Path, kind):
    steps = [json.loads(str(np.load(out / "du_bao" / f"{kind}__R2__s0__o{o}.npz", allow_pickle=True)["info"]))["steps_done"] for o in OLD_VAL]
    return int(min(2000, max(100, math.ceil(float(np.median(steps)) / 100) * 100)))


def train(root: Path, out: Path, phase: str, smoke: bool, device: str, r3_json: str | None):
    (out / "du_bao").mkdir(parents=True, exist_ok=True)
    (out / "ref").mkdir(exist_ok=True)
    t_start = time.time()
    ctx = Ctx(root, n_series=300 if smoke else None)
    import torch
    print(f"E11 phase {phase}: {len(ctx.ids)} series, torch {torch.__version__}, cuda {torch.cuda.is_available()}, device {device}", flush=True)
    if not smoke:
        reproduction_check(ctx, root, out)
        (out / "leakage_test.json").write_text(json.dumps(leakage_test(ctx)), encoding="utf-8")
    origins = (SELECT[:1] + OLD_VAL[:1]) if smoke else SELECT
    max_steps = 30 if smoke else 2000
    r3 = json.loads(r3_json) if r3_json else {}
    try:
        if phase == "A":
            for kind in MODELS:
                for rung in RUNGS:
                    if rung == "R3":
                        r3[kind] = r3_steps_from(out, kind) if not smoke else 30
                        (out / "r3_steps.json").write_text(json.dumps(r3), encoding="utf-8")
                        print(f"R3 step count for {kind}: {r3[kind]} (median of R2 steps_done at old validation origins)", flush=True)
                    for o in (sorted(set(origins) | set(OLD_VAL)) if not smoke else origins):
                        run_fit(ctx, out, kind, rung, 0, o, r3.get(kind, max_steps) if rung == "R3" else max_steps, device, t_start)
            for seed in (0, 1, 2):
                for o in (SUBSET if not smoke else origins):
                    for arm in ARMS:
                        run_fit(ctx, out, arm, "R4", seed, o, max_steps, device, t_start)
        else:
            assert r3, "phase B needs --r3-steps"
            for seed in (1, 2):
                for o in (SUBSET if not smoke else origins):
                    for kind in MODELS:
                        for rung in RUNGS:
                            run_fit(ctx, out, kind, rung, seed, o, r3[kind] if rung == "R3" else max_steps, device, t_start)
    except TimeoutError as e:
        print(f"STOPPED EARLY: {e}", flush=True)
    (out / "DONE.json").write_text(json.dumps({"phase": phase, "hours": (time.time() - t_start) / 3600}), encoding="utf-8")
    print("DONE", flush=True)


# ------------------------------------------------------------------ report mode (local, light)
def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def f2(x):
    return "n/a" if x is None else f"{x:.2f}"


def dd(a, b):
    return "n/a" if a is None or b is None else f"{b - a:+.2f}"


class Rep:
    def __init__(self, pulled: Path, e9: Path):
        self.meta = np.load(e9 / "meta.npz", allow_pickle=True)
        self.client, self.wh = self.meta["client"], self.meta["wh_id"]
        self.rev = self.meta["revenue_le130"]
        self.dates = pd.DatetimeIndex(self.meta["dates"])
        weights = json.loads((e9 / "trong_so_tron.json").read_text(encoding="utf-8"))
        self.ref, self.pred, self.ins, self.info = {}, {}, {}, {}
        self.origins = tuple(o for o in SELECT if (pulled / "ref" / f"o{o}.npz").exists())
        for o in self.origins:
            with np.load(pulled / "ref" / f"o{o}.npz") as z:
                self.ref[o] = {k: z[k] for k in z.files}
            with np.load(e9 / "du_bao" / f"o{o}.npz") as z:
                d = {k: z[k] for k in z.files}
            assert np.array_equal(d["group"], self.ref[o]["group"]), "group differs from the E9.1 reference"
            self.pred[("GBM", o)] = d["gbm_control"].astype(np.float64)
            self.pred[("BLEND", o)] = blend(d["group"], d["gbm_control"].astype(np.float64), d["c2"].astype(np.float64),
                                            d["naive"].astype(np.float64), d["tsb"].astype(np.float64), weights)
        self.seeds = {}
        for f in sorted((pulled / "du_bao").glob("*.npz")):
            kind, rung, s, o = f.stem.split("__")
            seed, o = int(s[1:]), int(o[1:])
            with np.load(f, allow_pickle=True) as z:
                self.pred[(f"{kind}|{rung}|s{seed}", o)] = z["pred"].astype(np.float64)
                self.ins[(f"{kind}|{rung}|s{seed}", o)] = z["ins"].astype(np.float64)
                self.info[(f"{kind}|{rung}|s{seed}", o)] = json.loads(str(z["info"]))
            self.seeds.setdefault((kind, rung), set()).add(seed)
        for kind in MODELS:                                                   # seed 0 views and the 50/50 diagnostic
            for rung in RUNGS:
                for o in self.origins:
                    k = (f"{kind}|{rung}|s0", o)
                    if k in self.pred:
                        self.pred[(f"{kind}|{rung}", o)] = self.pred[k]
                        self.ins[(f"{kind}|{rung}", o)] = self.ins[k]
                        self.pred[(f"AVG50|{kind}|{rung}", o)] = 0.5 * self.pred[k] + 0.5 * self.pred[("GBM", o)]
        n = len(self.client)
        self.scopes = {"Full": np.ones(n, bool), "Client 0 (labels not trusted)": self.client == 0, "Other 45 clients": self.client != 0}
        revc = np.bincount(self.client, weights=self.rev, minlength=self.client.max() + 1)
        self.revc = revc
        self.top = [int(c) for c in np.argsort(-revc)[:10]]
        self.share = {c: 100 * revc[c] / revc.sum() for c in self.top}
        self.scopes["Top 10 pooled"] = np.isin(self.client, self.top)
        self.scopes["Rest (not top 10, not Client 0)"] = ~np.isin(self.client, self.top) & (self.client != 0)
        for c in self.top:
            self.scopes[f"Client {c}"] = self.client == c
        self.scopes["Client 18 WH177"] = (self.client == 18) & (self.wh == 177)
        self.scopes["Client 18 other warehouses"] = (self.client == 18) & (self.wh != 177)

    def has(self, var, origins):
        return len(origins) > 0 and all((var, o) in self.pred for o in origins)

    def stats(self, var, o, scope, cols=None, ins=False):
        r = self.ref[o]
        act, val = (r["actual_is"], r["valid_is"]) if ins else (r["actual"], r["valid"])
        pred = (self.ins if ins else self.pred)[(var, o)]
        m = val & scope[:, None]
        if cols is not None:
            c = np.zeros(H, bool)
            c[list(cols)] = True
            m = m & c[None, :]
        a = float(act[m].sum())
        if a <= 0:
            return None
        e = pred - act.astype(np.float64)
        return float(np.abs(e[m]).sum() / a * 100), float(e[m].sum() / a * 100)

    def agg(self, var, origins, scope, cols=None, wm=None, ins=False):
        rows = []
        for o in origins:
            c = cols
            if wm is not None:
                w = wm(o)
                c = [j for j in range(H) if w[j] and (cols is None or j in cols)]
                if not c:
                    continue
            r = self.stats(var, o, scope, c, ins)
            if r is not None:
                rows.append(r)
        if not rows:
            return None
        return {"mae": float(np.mean([r[0] for r in rows])), "bias": float(np.mean([r[1] for r in rows])),
                "vn1": float(np.mean([r[0] + abs(r[1]) for r in rows])), "n": len(rows)}

    def cells(self, o):
        return self.dates[o:o + H]


def report(pulled: Path, e9: Path, tables_out: Path, json_out: Path):
    R = Rep(pulled, e9)
    full = R.scopes["Full"]
    o45 = R.scopes["Other 45 clients"]
    splits = {"old validation": tuple(o for o in OLD_VAL if o in R.origins), "selection": R.origins}
    res, md = {}, []
    sys.stdout.reconfigure(encoding="utf-8")
    cell = lambda a, key="vn1": f2(a[key]) if a else "n/a"
    ctrl = {k: R.agg("BLEND", o_, full)["vn1"] for k, o_ in (("old_val", splits["old validation"]), ("selection", splits["selection"]))}
    res["control_repro"] = ctrl
    md.append("## Reference reproduction\n\n" + md_table(["Split", "Published", "Recomputed blend reference"],
              [["Full VN1, old validation", "58.12", f2(ctrl["old_val"])], ["Full VN1, selection", "64.05", f2(ctrl["selection"])]]))
    ladder_vars = {k: [(f"{k}|{r}", r) for r in RUNGS if R.has(f"{k}|{r}", R.origins)] for k in MODELS}
    # 1. ladder tables (one per model and split)
    for kind in MODELS:
        for sname, orgs in splits.items():
            rows, prev = [], None
            vars_ = [("GBM (single control)", "GBM"), ("Blend reference", "BLEND")] + [(f"{kind} {r}", v) for v, r in ladder_vars[kind]] + \
                    [(f"50/50 {kind} R3 and GBM (diagnostic)", f"AVG50|{kind}|R3")]
            for label, v in vars_:
                if not R.has(v, orgs):
                    continue
                a, b, c0 = R.agg(v, orgs, full), R.agg(v, orgs, o45), R.agg(v, orgs, R.scopes["Client 0 (labels not trusted)"])
                res[f"ladder|{kind}|{sname}|{v}"] = {"full": a, "other45": b, "client0": c0}
                delta = dd(prev["vn1"], a["vn1"]) if (prev and v.startswith(kind)) else ""
                rows.append([label, f2(a["vn1"]), f2(a["mae"]), f2(a["bias"]), cell(b), cell(b, "bias"), cell(c0), delta])
                if v.startswith(kind):
                    prev = a
            md.append(f"\n## Ladder, {kind}, {sname} ({len(orgs)} origins)\n\nPercent. Delta is the change of full VN1 relative to the previous rung.\n\n" +
                      md_table(["Variant", "Full VN1", "Full MAE", "Full bias", "Other 45 VN1", "Other 45 bias", "Client 0 VN1 (untrusted)", "Delta full VN1"], rows))
    # 2. pair verdicts
    pairs = [("R0", "R1a", "scale-free target"), ("R1a", "R1b", "Poisson loss"), ("R1b", "R2", "static and calendar features"), ("R2", "R3", "fresh 13 weeks")]
    rows = []
    for kind in MODELS:
        for p0, p1, name in pairs:
            v0, v1 = f"{kind}|{p0}", f"{kind}|{p1}"
            if not (R.has(v0, R.origins) and R.has(v1, R.origins)):
                continue
            d = {sn: (R.agg(v1, og, full)["vn1"] - R.agg(v0, og, full)["vn1"], R.agg(v1, og, o45)["vn1"] - R.agg(v0, og, o45)["vn1"]) for sn, og in splits.items()}
            sub = tuple(o for o in SUBSET if o in R.origins)
            signs = []
            for sd in sorted(R.seeds.get((kind, p0), set()) & R.seeds.get((kind, p1), set())):
                a0, a1 = f"{kind}|{p0}|s{sd}", f"{kind}|{p1}|s{sd}"
                if R.has(a0, sub) and R.has(a1, sub):
                    signs.append(R.agg(a1, sub, full)["vn1"] - R.agg(a0, sub, full)["vn1"])
            ok = (d["selection"][0] <= -0.10 and d["old validation"][0] <= -0.10 and d["selection"][1] <= 0.10 and d["old validation"][1] <= 0.10
                  and (len(signs) < 3 or sum(x < 0 for x in signs) >= 2))
            res[f"pair|{kind}|{p0}->{p1}"] = {"delta": d, "subset_seed_deltas": signs, "helped": bool(ok)}
            rows.append([kind, f"{p0} to {p1} ({name})", f"{d['selection'][0]:+.2f}", f"{d['old validation'][0]:+.2f}", f"{d['selection'][1]:+.2f}",
                         f"{d['old validation'][1]:+.2f}", ", ".join(f"{x:+.2f}" for x in signs) or "n/a", "helped" if ok else "did not help"])
    md.append("\n## Pair verdicts (pre-registered gate)\n\nPP change of VN1 (after minus before). Seed column: full VN1 delta on the subset {66, 79, 92, 105, 118} per available seed; the seed rule is applied only when 3 seeds exist.\n\n" +
              md_table(["Model", "Pair", "Full sel", "Full old val", "Other45 sel", "Other45 old val", "Subset seed deltas", "Verdict"], rows))
    # 3. DL against the blend reference
    rows = []
    for kind in MODELS:
        v = f"{kind}|R3"
        if not R.has(v, R.origins):
            continue
        dl = {(sn, sc): R.agg(v, og, R.scopes[sc])["vn1"] - R.agg("BLEND", og, R.scopes[sc])["vn1"] for sn, og in splits.items() for sc in ("Full", "Other 45 clients")}
        ok = dl[("selection", "Full")] <= -0.10 and dl[("old validation", "Full")] <= -0.10 and dl[("selection", "Other 45 clients")] <= 0.10 and dl[("old validation", "Other 45 clients")] <= 0.10
        res[f"dl_vs_blend|{kind}"] = {f"{k[0]}|{k[1]}": x for k, x in dl.items()} | {"passes": bool(ok)}
        rows.append([kind + " R3"] + [f"{dl[k]:+.2f}" for k in (("selection", "Full"), ("old validation", "Full"), ("selection", "Other 45 clients"), ("old validation", "Other 45 clients"))] + ["pass" if ok else "fail"])
    md.append("\n## DL (rung R3) against the blend reference\n\nPP change of VN1 (DL minus blend); negative is better for DL.\n\n" +
              md_table(["Variant", "Full sel", "Full old val", "Other45 sel", "Other45 old val", "Gate"], rows))
    key = ["GBM", "BLEND"] + [x for kind in MODELS for x in (f"{kind}|R0", f"{kind}|R3", f"AVG50|{kind}|R3")]
    key = [v for v in key if R.has(v, R.origins)]
    # 4. clients
    for sname, orgs in splits.items():
        rows = []
        names = [f"Client {c}" for c in R.top] + ["Client 18 WH177", "Client 18 other warehouses", "Top 10 pooled", "Rest (not top 10, not Client 0)", "Other 45 clients", "Full", "Client 0 (labels not trusted)"]
        for sc in names:
            tail = sc.split()[-1]
            c = int(tail) if sc.startswith("Client ") and tail.isdigit() else None
            row = [sc + (f" ({R.share[c]:.1f}%)" if c in R.share else "")]
            for v in key:
                a = R.agg(v, orgs, R.scopes[sc])
                res[f"client|{sname}|{sc}|{v}"] = a
                row.append("n/a" if a is None else f"{a['vn1']:.1f} ({a['bias']:+.1f})")
            rows.append(row)
        md.append(f"\n## VN1 (bias) by client, {sname}\n\nTop 10 by revenue share of weeks up to 130. Client 0 labels are not trusted.\n\n" + md_table(["Scope"] + key, rows))
    # 5. horizon buckets
    for sname, orgs in splits.items():
        rows = []
        for sc in ("Full", "Other 45 clients"):
            for b_, cols in BUCKETS.items():
                row = [sc, b_]
                for v in key:
                    a = R.agg(v, orgs, R.scopes[sc], cols)
                    res[f"bucket|{sname}|{sc}|{b_}|{v}"] = a
                    row.append("n/a" if a is None else f"{a['vn1']:.1f} ({a['mae']:.1f}/{a['bias']:+.1f})")
                rows.append(row)
        md.append(f"\n## By horizon bucket, {sname}\n\nCell: VN1 (MAE/bias) of the slice, comparable between slices only.\n\n" + md_table(["Scope", "Bucket"] + key, rows))

    # 6. quarters and years
    def period_table(orgs, label, keyfn, namefn):
        groups = {}
        for o in orgs:
            for p in sorted({keyfn(d) for d in R.cells(o)}):
                groups.setdefault(p, []).append(o)
        rows = []
        for p, os_ in sorted(groups.items()):
            wm = lambda o, p=p: np.array([keyfn(d) == p for d in R.cells(o)])
            partial = sum(1 for o in os_ if wm(o).sum() < H)
            for sc in ("Full", "Other 45 clients"):
                row = [namefn(p), sc, f"{len(os_)}" + (" (fewer than 3)" if len(os_) < 3 else ""), partial]
                for v in key:
                    a = R.agg(v, os_, R.scopes[sc], None, wm)
                    res[f"{label}|{namefn(p)}|{sc}|{v}"] = a
                    row.append("n/a" if a is None else f"{a['vn1']:.1f}")
                rows.append(row)
        return md_table(["Target period", "Scope", "Origins", "Partial-horizon origins"] + key, rows)
    md.append("\n## VN1 by target calendar quarter (selection)\n\nWeekly errors are aggregated within origin and quarter with actual-revenue weights, then averaged over origins. Partial means the horizon crosses a quarter boundary.\n\n" +
              period_table(R.origins, "quarter", lambda d: (d.year, d.quarter), lambda p: f"{p[0]}Q{p[1]}"))
    md.append("\n## VN1 by target calendar year (selection)\n\n" + period_table(R.origins, "year", lambda d: d.year, lambda p: str(p)))
    # 7. error shares by cell type
    rows = []
    for v in key:
        tot = {"zero actual": 0.0, "cold start (groups 4 and 5)": 0.0, "lumpy (group 3)": 0.0, "other": 0.0}
        for o in R.origins:
            r = R.ref[o]
            e = np.abs(R.pred[(v, o)] - r["actual"]) * r["valid"]
            zero = r["actual"] == 0
            cold = np.isin(r["group"], [4, 5])[:, None] & np.ones((1, H), bool)
            lump = (r["group"] == 3)[:, None] & np.ones((1, H), bool)
            tot["zero actual"] += e[zero].sum()
            tot["cold start (groups 4 and 5)"] += e[~zero & cold].sum()
            tot["lumpy (group 3)"] += e[~zero & ~cold & lump].sum()
            tot["other"] += e[~zero & ~cold & ~lump].sum()
        s = sum(tot.values())
        res[f"error_share|{v}"] = {k: x / s for k, x in tot.items()}
        rows.append([v] + [f"{100 * x / s:.1f}%" for x in tot.values()])
    md.append("\n## Share of absolute revenue error by cell type (selection, categories exclusive in the listed order)\n\n" +
              md_table(["Variant", "Zero-actual cells", "Cold start", "Lumpy series", "Other"], rows))
    # 8. in-sample gap
    rows = []
    for kind in MODELS:
        for v, r in ladder_vars[kind]:
            a_in, a_out = R.agg(v, R.origins, full, ins=True), R.agg(v, R.origins, full)
            res[f"gap|{v}"] = {"in": a_in, "out": a_out}
            rows.append([f"{kind} {r}", f2(a_in["vn1"]), f2(a_out["vn1"]), f"{a_in['vn1'] / a_out['vn1']:.2f}", f2(a_in["bias"]), f2(a_out["bias"])])
    md.append("\n## In-sample against out-of-sample gap (selection, DL only)\n\nIn-sample forecast comes from cutoff o - 26 (targets o - 26 to o - 14, trained on by every rung); the GBM in-sample is not recomputed here. The two windows differ in calendar position, so the ratio is indicative only.\n\n" +
              md_table(["Variant", "In-sample VN1", "Out-of-sample VN1", "Ratio", "In-sample bias", "Out-of-sample bias"], rows))
    # 9. rung 4
    sub = tuple(o for o in SUBSET if o in R.origins)
    rows, hrows, zrows = [], [], []
    seedset = sorted({int(k.split("|s")[1]) for (k, o) in R.pred if k.startswith("LSTM-D|R4|s")})
    for arm in ARMS:
        vs = [f"{arm}|R4|s{sd}" for sd in seedset if R.has(f"{arm}|R4|s{sd}", sub)]
        if not vs:
            continue
        per = [R.agg(v, sub, full) for v in vs]
        p45 = [R.agg(v, sub, o45) for v in vs]
        rows.append([arm, len(vs), f2(np.mean([a["vn1"] for a in per])), ", ".join(f"{a['vn1']:.2f}" for a in per), f2(np.mean([a["mae"] for a in per])),
                     f2(np.mean([a["bias"] for a in per])), f2(np.mean([a["vn1"] for a in p45]))])
        res[f"rung4|{arm}"] = {"seeds": vs, "full_vn1": [a["vn1"] for a in per]}
        for j in range(H):
            st = [R.agg(v, sub, full, (j,)) for v in vs]
            hrows.append([arm, f"h{j + 1}", f2(np.mean([a["mae"] for a in st])), f2(np.mean([a["bias"] for a in st])), f2(np.mean([a["vn1"] for a in st]))])
        near = {0: [], H - 1: []}
        for v in vs:
            for j in near:
                num = den = 0
                for o in sub:
                    r = R.ref[o]
                    ok = r["valid"][:, j] & (r["scale"] > 0) & ~np.isin(r["group"], [5, 6, 7])
                    num += int((R.pred[(v, o)][ok, j] < 0.05 * r["scale"][ok]).sum())
                    den += int(ok.sum())
                near[j].append(num / max(den, 1))
        zrows.append([arm, f"{100 * np.mean(near[0]):.1f}%", f"{100 * np.mean(near[H - 1]):.1f}%"])
    if rows:
        md.append("\n## Rung 4: direct against recursive LSTM (subset origins, all available seeds)\n\nPoint forecast: deterministic rollout of the Poisson mean for LSTM-R. LSTM-D is the stock direct LSTM, LSTM-F is the final-state direct diagnostic.\n\n" +
                  md_table(["Arm", "Seeds", "Mean full VN1", "Per-seed full VN1", "Mean MAE", "Mean bias", "Mean other 45 VN1"], rows))
        md.append("\n### Error by horizon (subset, mean over seeds)\n\n" + md_table(["Arm", "Horizon", "MAE", "Bias", "VN1"], hrows))
        md.append("\n### Share of near-zero forecasts (below 5 percent of the series scale, launched series only)\n\n" + md_table(["Arm", "h1", "h13"], zrows))
    # 10. ranked per-client comparison
    cands = [k for k in MODELS if R.has(f"{k}|R3", R.origins)]
    if cands:
        best = min(cands, key=lambda k: R.agg(f"{k}|R3", R.origins, full)["vn1"])
        v, deltas = f"{best}|R3", []
        for c in np.unique(R.client):
            if R.revc[c] < 0.005 * R.revc.sum():
                continue
            sc = R.client == c
            a, b = R.agg(v, R.origins, sc), R.agg("BLEND", R.origins, sc)
            if a and b:
                deltas.append((int(c), a["vn1"] - b["vn1"], 100 * R.revc[c] / R.revc.sum(), a["bias"], b["bias"], a["mae"], b["mae"]))
        deltas.sort(key=lambda x: x[1])
        res["ranking"] = deltas
        rows = [[f"Client {c}", f"{s:.1f}%", f"{d:+.1f}", f"{am:.1f} / {ab:+.1f}", f"{bm:.1f} / {bb:+.1f}"] for c, d, s, ab, bb, am, bm in deltas]
        md.append(f"\n## Ranked per-client comparison, {best} R3 against the blend (selection, clients with at least 0.5 percent of revenue)\n\nSorted from best for DL to worst. Client 0 labels are not trusted.\n\n" +
                  md_table(["Client", "Share", "VN1 DL minus blend", "DL MAE / bias", "Blend MAE / bias"], rows))
    tables_out.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(f"Tái lập bản đối chứng: kiểm tra cũ {ctrl['old_val']:.4f}, chọn mốc {ctrl['selection']:.4f}")
    for k, x in res.items():
        if k.startswith("dl_vs_blend") or k.startswith("pair|"):
            print(k, "->", x.get("passes", x.get("helped")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "report"])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--phase", default="A", choices=["A", "B"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--r3-steps", default=None, help="JSON like {\"moderntcn\": 600, \"timexer\": 800} (phase B)")
    ap.add_argument("--pulled", type=Path)
    ap.add_argument("--e9", type=Path)
    ap.add_argument("--tables-out", type=Path)
    ap.add_argument("--json-out", type=Path)
    a = ap.parse_args()
    if a.mode == "train":
        import torch
        device = a.device or ("gpu" if torch.cuda.is_available() else "cpu")
        a.out.mkdir(parents=True, exist_ok=True)
        train(a.root, a.out, a.phase, a.smoke, device, a.r3_steps)
    else:
        report(a.pulled, a.e9, a.tables_out, a.json_out)


if __name__ == "__main__":
    main()
