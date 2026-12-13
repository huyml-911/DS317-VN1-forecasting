"""Score sharded M5 TweedieGP forecasts with the paper's metrics, reusing upstream metric code.

Mirrors cell 22 of third_party/TweedieGP/src/plots_and_tables.ipynb: forecasts rounded for quantile losses,
series scaled by in-sample empirical-quantile loss, evaluation on the intermittent subset (ADI > 1),
approx_rps = sum_q QL_q / sum_q in-sample QL_q over the 11 levels, RMSSE from the (unrounded) mean forecast.
Usage: python scripts/m5_tweediegp_score.py SHARD_DIR [--data PATH]
Rows without a forecast (NaN) are reported and excluded; the run is only comparable to the paper if none are missing.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "third_party" / "TweedieGP"
sys.path.insert(0, str(UP / "src"))
from utils.dataloader import compute_intermittent_indicators  # noqa: E402
from utils.metrics import quantile_loss, rmsse  # noqa: E402

LEVELS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]
PAPER = {"q0.5": 1.75, "q0.8": 1.45, "q0.9": 1.26, "q0.95": 1.16, "q0.99": 1.16, "approx_rps": 1.47, "rmsse": 0.93}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard_dir", type=Path)
    ap.add_argument("--data", type=Path, default=UP / "data" / "M5" / "data.csv")
    a = ap.parse_args()
    import pandas as pd
    h = 28
    data = torch.tensor(pd.read_csv(a.data).values, dtype=torch.float32)
    data = data[~torch.all(data[:, :-h] == 0, axis=1)].numpy()
    N = data.shape[0]
    mean = np.full((N, h), np.nan)
    quant = np.full((N, h, len(LEVELS)), np.nan)
    for f in sorted(a.shard_dir.glob("shard_*_*.npz")):
        if ".tmp" in f.name:
            continue
        s, e = map(int, f.stem.split("_")[1:3])
        with np.load(f) as z:
            mean[s:e], quant[s:e] = z["mean"], z["quant"]
    have = np.isfinite(quant).all(axis=(1, 2)) & np.isfinite(mean).all(axis=1)
    print(f"series with forecasts: {have.sum()} / {N}")
    act, insample = data[:, -h:], data[:, :-h]
    adi, _ = compute_intermittent_indicators(data, h)
    sel = (adi > 1.0) & have
    print(f"evaluated intermittent (ADI>1) series: {sel.sum()} (cohort total {(adi > 1.0).sum()})")
    ql_in = {q: np.mean(2 * np.abs(insample - np.quantile(insample, q, axis=1)[:, None])
                        * np.where(insample > np.quantile(insample, q, axis=1)[:, None], q, 1 - q), axis=1) for q in LEVELS}
    res, num, den = {}, np.zeros(N), np.zeros(N)
    for k, q in enumerate(LEVELS):
        fore = np.round(quant[:, :, k])
        v = quantile_loss(act, fore, q)
        num += v
        den += ql_in[q]
        if q in (0.5, 0.8, 0.9, 0.95, 0.99):
            res[f"q{q}"] = float(np.mean((v / ql_in[q])[sel]))
    res["approx_rps"] = float(np.mean((num / den)[sel]))
    res["rmsse"] = float(np.mean(rmsse(act, mean, insample)[sel]))
    print(f"{'metric':<12}{'ours':>8}{'paper':>8}{'diff':>8}  within 0.02")
    for m, p in PAPER.items():
        print(f"{m:<12}{res[m]:>8.3f}{p:>8.2f}{res[m] - p:>+8.3f}  {abs(round(res[m], 2) - p) <= 0.02 + 1e-9}")


if __name__ == "__main__":
    main()
