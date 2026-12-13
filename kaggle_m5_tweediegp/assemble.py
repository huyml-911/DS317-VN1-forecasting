"""Merge pulled M5 TweedieGP block checkpoints into one directory consumable by scripts/m5_tweediegp_score.py.

  python kaggle_m5_tweediegp/assemble.py PULLED_DIR OUT_DIR
Finds every ckpt/shard_<start>_<end>.npz under PULLED_DIR; for duplicate blocks keeps the one with most finished series
(resumed runs). Output keeps the upstream format (arrays mean[n,28], quant[n,28,11], secs, attempts per block file)
and a coverage report; the score script excludes NaN rows and prints the number of series with forecasts.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan  # noqa: E402


def n_done(path):
    with np.load(path) as z:
        return int(np.isfinite(z["secs"]).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pulled", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    best = {}
    for f in a.pulled.rglob("shard_*_*.npz"):
        if ".tmp" in f.name or f.parent.name != "ckpt":
            continue
        s, e = map(int, f.stem.split("_")[1:3])
        assert (s, e) == plan.block_range(s // plan.BLOCK), f"unexpected block {f}"
        k = n_done(f)
        if (s, e) not in best or k > best[(s, e)][0]:
            best[(s, e)] = (k, f)
    a.out.mkdir(parents=True, exist_ok=True)
    cov = np.zeros(plan.N_SERIES, dtype=bool)
    failed = 0
    for (s, e), (k, f) in sorted(best.items()):
        shutil.copy(f, a.out / f"shard_{s}_{e}.npz")
        with np.load(f) as z:
            cov[s:e] = np.isfinite(z["quant"]).all(axis=(1, 2))
            failed += int((z["attempts"] == -1).sum())
    missing = [plan.block_range(b) for b in range(plan.n_blocks()) if plan.block_range(b) not in best]
    rep = {"blocks_found": len(best), "blocks_total": plan.n_blocks(), "series_with_forecasts": int(cov.sum()),
           "series_total": plan.N_SERIES, "failed_series": failed, "missing_blocks": missing}
    (a.out / "coverage.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "missing_blocks"}), "missing blocks:", len(missing))


if __name__ == "__main__":
    main()
