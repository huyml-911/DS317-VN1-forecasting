"""In-sample fitted values of the per-origin global GBM (final-blend protocol) for the 29 selection origins.

Only weeks <= 130 exist in the bundle. For each selection origin o the GBM is refit exactly as 07_forecast_v2.fit_predict
(seed 0, config b1.GBM['gbm']) on the same training rows, then predicts (a) its own training rows (in-sample) and (b) the
origin itself (out-of-sample, saved to check reproduction against the saved forecasts). In-sample errors are aggregated
in revenue units (prediction times series scale) over valid cells and written as small tables.
"""
import importlib.util, json, os, sys, time
import numpy as np, pandas as pd, sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

WORK = "/kaggle/working/src"
OUT = "/kaggle/working/underfit"
os.makedirs(OUT, exist_ok=True)
print("sklearn", sklearn.__version__, "numpy", np.__version__, "pandas", pd.__version__, flush=True)
assert sklearn.__version__ == "1.8.0"
SELECT = (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107, 109, 111, 113,
          115, 117, 118)
SMOKE = "--smoke" in sys.argv
if SMOKE:
    SELECT = SELECT[:1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


b1 = load("b1", f"{WORK}/thu_nghiem_toi_uu/b1_thanh_phan.py")
v2 = b1.v2
base, H = v2.base, v2.H
base.CLEAN = f"{WORK}/clean"
v2.SEED = 0
v2.CACHE = "/kaggle/working/cache"
os.makedirs(v2.CACHE, exist_ok=True)
CFG = b1.GBM["gbm"]
D, ids, weeks, seller0 = base.load_data()
D = b1.lich_su_tu_tuan_ban_dau(D, ids, weeks)
T = len(weeks)
assert T == 131 and weeks[-1] == pd.Timestamp("2023-01-02"), (T, weeks[-1])
long = pd.read_parquet(f"{WORK}/clean/vn1_long.parquet", columns=["unique_id", "client", "warehouse"]).drop_duplicates("unique_id").set_index("unique_id").loc[ids]
client_raw, wh_raw = long["client"].to_numpy(), long["warehouse"].to_numpy()
print("series", len(ids), "weeks", T, flush=True)

# ---- E7.1 event and lump labels (same rule as scripts/eda_train_error_analysis.py)
R = D["R"]
cs = np.concatenate([np.zeros((len(R), 1)), np.cumsum(R, axis=1)], axis=1)
m13 = np.full(R.shape, np.nan)
m13[:, 13:] = (cs[:, 13:T] - cs[:, :T - 13]) / 13.0
with np.errstate(invalid="ignore"):
    LUMP = (R > 0) & (R >= 2.0 * m13)
whs = np.unique(wh_raw)
wcode = np.searchsorted(whs, wh_raw)
act_n = np.stack([np.bincount(wcode, weights=(R[:, s] > 0).astype(float), minlength=len(whs)) for s in range(T)], axis=1)
lump_n = np.stack([np.bincount(wcode, weights=LUMP[:, s].astype(float), minlength=len(whs)) for s in range(T)], axis=1)
EV = (act_n >= 10) & (lump_n >= 0.4 * np.maximum(act_n, 1)) & (np.arange(T)[None, :] >= 13)
print("WH177 event weeks:", [str(weeks[s].date()) for s in np.flatnonzero(EV[np.searchsorted(whs, 177)])], flush=True)

needed = sorted(set(range(v2.TRAIN_MIN, max(SELECT) - H + 1, v2.TRAIN_STEP)) | set(SELECT))
for i, t in enumerate(needed, 1):
    if not os.path.exists(f"{v2.CACHE}/X_{t}.npy"):
        v2.cache_origin(t, D, t + H <= T)
    if i % 10 == 0 or i == len(needed):
        print(f"features {i}/{len(needed)}", flush=True)
ALL = v2.ALL
GI = ALL.index("group")
A_all, B_all, C_all, meta = [], [], [], []


def agg(df, keys):
    g = df.groupby(keys, sort=False).agg(n=("act", "size"), act=("act", "sum"), ae=("ae", "sum"), err=("err", "sum")).reset_index()
    return g


for o in SELECT:
    t0 = time.time()
    X, y, w = v2.training_set(o, v2.SEED)
    ts = list(range(v2.TRAIN_MIN, o - H + 1, v2.TRAIN_STEP))
    rng = np.random.default_rng(v2.SEED + o)
    sizes = [np.load(f"{v2.CACHE}/y_{t}.npy", mmap_mode="r").shape[0] for t in ts]
    frac = min(1.0, v2.MAX_ROWS / sum(sizes))
    tl, pos_l, h_l, s_l, re_l = [], [], [], [], []
    for t, m in zip(ts, sizes):
        keep = np.flatnonzero(rng.random(m) < frac) if frac < 1 else np.arange(m)
        idx_t, s_t = np.load(f"{v2.CACHE}/idx_{t}.npy"), np.load(f"{v2.CACHE}/s_{t}.npy")
        pos = idx_t[keep // H]
        tl.append(np.full(len(keep), t)); pos_l.append(pos); h_l.append(keep % H); s_l.append(s_t[keep // H])
        sold13 = D["Qh"][:, t - 13:t].sum(axis=1) > 0
        sold_before = D["Qh"][:, :t - 13].sum(axis=1) > 0
        re_l.append((~sold13 & sold_before)[pos])
    tl, pos, hh, srow, react = map(np.concatenate, (tl, pos_l, h_l, s_l, re_l))
    assert len(tl) == len(y), (len(tl), len(y))
    cfg = CFG
    cat = [ALL.index(c) for c in ("group", "client")]
    weight = w ** cfg["p"]
    model = HistGradientBoostingRegressor(loss=cfg["loss"], max_iter=cfg["iters"], learning_rate=cfg["lr"], max_leaf_nodes=cfg["leaves"],
                                          min_samples_leaf=cfg["min_leaf"], l2_regularization=1.0, categorical_features=cat, random_state=v2.SEED)
    model.fit(X, np.clip(y, 0, 30), sample_weight=weight / weight.mean())
    pred = np.clip(model.predict(X), 0, None)
    tw = tl + hh
    valid = ~D["F"][pos, tw]
    act, pr = y.astype(np.float64) * srow, pred.astype(np.float64) * srow
    df = pd.DataFrame({"t": tl, "h": hh, "pos": pos, "client": client_raw[pos], "wh177": wh_raw[pos] == 177, "group": X[:, GI].astype(int),
                       "ev": EV[wcode[pos], tw], "lump": LUMP[pos, tw], "zero": act == 0, "react": react, "act": act, "ae": np.abs(pr - act), "err": pr - act})
    df = df[valid]
    a = agg(df, ["t", "client", "wh177", "h"]); a.insert(0, "o", o)
    b = agg(df, ["client", "wh177", "group", "ev", "lump", "zero", "react"]); b.insert(0, "o", o)
    c = agg(df.assign(uid=ids[df["pos"].to_numpy()]), ["uid"]); c.insert(0, "o", o)
    A_all.append(a); B_all.append(b); C_all.append(c)
    # out-of-sample prediction at the origin itself (reproduction check against the saved forecasts)
    Xo, idx, s = np.load(f"{v2.CACHE}/X_{o}.npy"), np.load(f"{v2.CACHE}/idx_{o}.npy"), np.load(f"{v2.CACHE}/s_{o}.npy")
    oos = (np.clip(model.predict(Xo), 0, None).reshape(len(idx), H) * s[:, None]).astype(np.float32)
    np.savez_compressed(f"{OUT}/oos_o{o}.npz", ids=ids[idx], pred=oos, scale=s.astype(np.float32))
    meta.append({"o": o, "rows": int(len(y)), "frac": float(frac), "n_iter": int(model.n_iter_), "clipped_share": float((y > 30).mean()),
                 "invalid_share": float((~valid).mean()), "seconds": round(time.time() - t0, 1), "n_train_origins": len(ts)})
    print(meta[-1], flush=True)
    pd.concat(A_all).to_parquet(f"{OUT}/insample_A.parquet", index=False)
    pd.concat(B_all).to_parquet(f"{OUT}/insample_B.parquet", index=False)
    pd.concat(C_all).to_parquet(f"{OUT}/insample_C.parquet", index=False)
    json.dump({"sklearn": sklearn.__version__, "seed": 0, "config": CFG, "origins": meta}, open(f"{OUT}/meta.json", "w"), indent=1)
    del X, y, w, df, pred, model
print("DONE", flush=True)
