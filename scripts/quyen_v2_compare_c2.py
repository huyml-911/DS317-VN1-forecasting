"""Compare converted Vi Chronos-2 V2 forecasts with the c2 forecasts of kaggle_final_old_split (data only)."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle_final_old_split", "pulled", "final_old_split")
meta = np.load(os.path.join(SRC, "meta.npz"), allow_pickle=True)
ids = [str(x) for x in meta["ids"]]
dates = [str(x) for x in meta["dates"]]
tot_a, tot_b = 0.0, 0.0
for o, q in zip((79, 92, 105, 118, 131, 144, 157, 170), ("2022Q1", "2022Q2", "2022Q3", "2022Q4", "2023Q1", "2023Q2", "2023Q3", "2023Q4")):
    c2 = np.load(os.path.join(SRC, "du_bao", f"o{o}_static.npz"))["c2"].astype(np.float64)
    df = pd.read_csv(os.path.join(sys.argv[1], f"V2_Chronos-2_{q}_0.csv"))
    vi = df["yhat"].to_numpy().reshape(len(ids), 13)
    d = np.abs(vi - c2)
    rel = d.sum() / np.abs(c2).sum()
    print(f"o{o} {q}: max abs diff {d.max():.4f}, mean abs diff {d.mean():.5f}, rel L1 {100*rel:.4f}%, identical(<1e-3 abs) {bool((d < 1e-3).all())}, share of cells differing >0.01: {(d > 0.01).mean():.4f}")
