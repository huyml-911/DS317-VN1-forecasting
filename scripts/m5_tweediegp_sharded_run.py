"""Resumable, shardable M5 runner that calls upstream TweedieGP unmodified.

It replicates the per-series loop of third_party/TweedieGP/src/tweediegp/main.py
(build -> fit -> retry if fewer than min_iter iterations -> state-dict round trip -> predict -> quantiles)
with the paper's Appendix A setting num_inducing_points=200 (default 'log' initialisation).
Deviations from the stock CLI (all about restartability, none about the model):
  * the seed is reset to SEED + series_index before each series instead of once at start
    (a shared RNG stream cannot be reproduced across shards/restarts);
  * results are checkpointed every --flush series to <out>/shard_<start>_<end>.npz;
  * state dicts are round-tripped in memory and not written to disk.
Usage: python scripts/m5_tweediegp_sharded_run.py --start 0 --end 2000 --out OUTDIR [--data PATH] [--flush 25]
"""
import argparse
import io
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "third_party" / "TweedieGP"
sys.path.insert(0, str(UP / "src"))
from tweediegp.intermittent_gp import intermittentGP  # noqa: E402

SEED, H, MAX_ATTEMPTS = 42, 28, 100
QUANTILES = torch.tensor([0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99])


def forecast_one(model, y, train_x, test_x, T, seed):
    train_y = y[:T]
    for attempt in range(1, MAX_ATTEMPTS + 1):
        random.seed(seed + 1000 * (attempt - 1))
        torch.manual_seed(seed + 1000 * (attempt - 1))
        model.build(train_x=train_x, train_y=train_y)
        model.fit(train_x=train_x, train_y=train_y)
        if model._iter < model.min_iter:
            continue
        buf_gp, buf_lik = io.BytesIO(), io.BytesIO()
        torch.save(model._gp.state_dict(), buf_gp)
        torch.save(model._likelihood.state_dict(), buf_lik)
        model.build(train_x, train_y)
        buf_gp.seek(0), buf_lik.seek(0)
        model._gp.load_state_dict(torch.load(buf_gp))
        model._likelihood.load_state_dict(torch.load(buf_lik))
        try:
            mean_pred, samples = model.predict(test_x)
        except Exception:
            continue
        q = torch.quantile(samples, QUANTILES, dim=0).T.detach().numpy()
        return mean_pred.detach().numpy(), q, attempt, model._iter
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=UP / "data" / "M5" / "data.csv")
    ap.add_argument("--flush", type=int, default=25)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    shard = a.out / f"shard_{a.start}_{a.end}.npz"
    n = a.end - a.start
    mean = np.full((n, H), np.nan)
    quant = np.full((n, H, len(QUANTILES)), np.nan)
    secs = np.full(n, np.nan)
    attempts = np.zeros(n, dtype=np.int16)
    if shard.exists():
        with np.load(shard) as z:
            mean, quant, secs, attempts = z["mean"].copy(), z["quant"].copy(), z["secs"].copy(), z["attempts"].copy()
    df = pd.read_csv(a.data, skiprows=range(1, a.start + 1), nrows=n)
    data = torch.tensor(df.values, dtype=torch.float32)
    L = data.shape[1]
    T = L - H
    assert not torch.all(data[:, :T] == 0, dim=1).any(), "all-zero training series (stock CLI would drop them)"
    x = torch.arange(L, dtype=torch.float32) / 365  # daily period used by main.py
    train_x, test_x = x[:T], x[-H:]
    model = intermittentGP("tweedie", None, "median-demand", 1.0, 200, None, 5e04, 100, 25, 1, 1e-04, False)
    t_start, done = time.time(), 0

    def save():
        tmp = shard.with_suffix(".tmp.npz")
        np.savez(tmp, mean=mean, quant=quant, secs=secs, attempts=attempts)
        os.replace(tmp, shard)

    for k in range(n):
        if np.isfinite(secs[k]):
            continue
        t0 = time.time()
        res = forecast_one(model, data[k], train_x, test_x, T, SEED + a.start + k)
        secs[k] = time.time() - t0
        if res is None:
            attempts[k] = -1  # failed after all attempts; secs keeps a marker
        else:
            mean[k], quant[k], attempts[k] = res[0], res[1], res[2]
        done += 1
        if done % a.flush == 0:
            save()
            el = time.time() - t_start
            left = int((~np.isfinite(secs)).sum())
            print(f"[{a.start}-{a.end}] {k + 1}/{n} done this session {done}, {el / done:.2f}s/series, "
                  f"ETA {left * el / done / 3600:.2f} h", flush=True)
    save()
    print("shard complete", shard, "failed:", int((attempts == -1).sum()), flush=True)


if __name__ == "__main__":
    main()
