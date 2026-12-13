"""Resumable sharded TweedieGP VN1 forecaster (Kaggle CPU). Forecasts only; this module never scores anything.

Work unit: one checkpoint = (row, origin, seed, chunk of 250 subset series). Shard i of n handles chunks with
chunk_index % n == i. Existing checkpoints (in --out/ckpt or under --resume-glob) are skipped, so a timed-out session
can be resumed from pulled outputs.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import assemble as asm  # noqa: E402

SEED_STRIDE = 1_000_003  # fit seed = seed * stride + global series index (avoids cross-seed collisions of seed + i)
G = {}


def cpu_count():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def load_arrays(root):
    with np.load(os.path.join(root, "data", "vn1_arrays.npz"), allow_pickle=False) as z:
        G["ids"] = [str(i) for i in z["ids"]]
        G["sales"] = z["sales"].astype(float)
        G["price"] = z["price_raw"]
        G["start"] = z["history_start"].astype(int)
    G["index"] = {u: i for i, u in enumerate(G["ids"])}
    sys.path.insert(0, os.path.join(root, "scripts"))
    import tweediegp_vn1_rows
    G["rows"] = tweediegp_vn1_rows


def init_worker():
    import torch
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")


def run_chunk(task):
    row, origin, seed, chunk, gidx, n_samples = task
    rows = G["rows"]
    k = len(gidx)
    rev = np.zeros((k, rows.HORIZON))
    status, secs = [], np.zeros(k)
    for j, i in enumerate(gidx):
        t0 = time.perf_counter()
        r, _units, s = rows.forecast_series(row, G["sales"][i], G["price"][i], int(G["start"][i]), origin,
                                           seed * SEED_STRIDE + i, n_samples)
        secs[j] = time.perf_counter() - t0
        rev[j] = r
        status.append(s)
    return task[:4], rev, np.array(status), secs


def versions():
    import torch
    import gpytorch
    import linear_operator
    return {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__,
            "gpytorch": gpytorch.__version__, "linear_operator": linear_operator.__version__, "cpus": cpu_count()}


def save_ckpt(path, rev, status, secs):
    tmp = path + ".tmp.npz"
    np.savez(tmp, rev=rev, status=status, secs=secs)
    os.replace(tmp, path)


def bench(args):
    """Stage 0: sequential per-fit timing for n_samples 50000 vs 1 on the first 20 subset ids at origin 79, plus parallel throughput."""
    import torch
    rows = G["rows"]
    _w, _i, per_origin = asm.load_context(args.root)
    gidx = [G["index"][u] for u in per_origin[79][:20]]
    out = {"versions": versions(), "series": [G["ids"][i] for i in gidx], "row": "S3", "seed": 0, "origin": 79}
    means = {}
    for ns in (50000, 1):
        times, preds = [], []
        for i in gidx:
            inp = rows.build_input("S3", G["sales"][i], G["price"][i], int(G["start"][i]), 79)
            t0 = time.perf_counter()
            m = rows.upstream_predictor(inp.history / inp.scale, 13, seed=0 * SEED_STRIDE + i, n_samples=ns)
            times.append(time.perf_counter() - t0)
            preds.append(m * inp.scale)
        means[ns] = np.array(preds)
        out[f"seq_n{ns}"] = {"per_fit_seconds": [round(t, 4) for t in times], "mean": float(np.mean(times)), "median": float(np.median(times))}
        print(f"[bench] n_samples={ns} mean {np.mean(times):.3f}s per fit", flush=True)
    diff = np.abs(means[50000] - means[1])
    rel = diff / np.maximum(np.abs(means[50000]), 1e-12)
    out["max_abs_mean_diff"] = float(diff.max())
    out["max_rel_mean_diff"] = float(rel.max())
    print(f"[bench] max abs diff {diff.max():.3e} max rel diff {rel.max():.3e}", flush=True)
    # Parallel throughput on 100 series (first subset ids of origin 79), full pipeline incl. fallbacks.
    gp = [G["index"][u] for u in per_origin[79][:100]]
    for ns in (50000, 1):
        t0 = time.perf_counter()
        with mp.get_context("fork").Pool(cpu_count(), initializer=init_worker) as pool:
            res = pool.map(run_chunk, [("S3", 79, 0, c, gp[c * 25:(c + 1) * 25], ns) for c in range(4)])
        wall = time.perf_counter() - t0
        out[f"parallel100_n{ns}"] = {"wall_seconds": wall, "fits_per_second": 100 / wall,
                                      "mean_fit_seconds": float(np.mean(np.concatenate([r[3] for r in res])))}
        print(f"[bench] parallel n_samples={ns}: {wall:.1f}s wall for 100 fits with {cpu_count()} workers", flush=True)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "bench.json"), "w") as f:
        json.dump(out, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="S3,V2,S2,S1")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--origins", default="79,92,105,118,131,144,157,170")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--n-samples", type=int, default=50000)
    ap.add_argument("--deadline-hours", type=float, default=11.0)
    ap.add_argument("--resume-glob", default="/kaggle/input/**/ckpt/*.npz")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    load_arrays(args.root)
    print("versions", json.dumps(versions()), flush=True)
    print("args", json.dumps(vars(args)), flush=True)
    os.makedirs(args.out, exist_ok=True)
    if args.bench:
        return bench(args)
    ints = lambda s: [int(x) for x in s.split(",")]
    rows, seeds, origins = args.rows.split(","), ints(args.seeds), ints(args.origins)
    ck = os.path.join(args.out, "ckpt")
    os.makedirs(ck, exist_ok=True)
    resumed = 0
    for p in glob.glob(args.resume_glob, recursive=True):
        dst = os.path.join(ck, os.path.basename(p))
        if not os.path.exists(dst):
            shutil.copy(p, dst); resumed += 1
    print(f"resumed {resumed} checkpoints from inputs", flush=True)
    _w, _i, per_origin = asm.load_context(args.root)
    tasks = []
    for row in rows:
        for seed in seeds:
            for o in origins:
                gl = [G["index"][u] for u in per_origin[o]]
                for c in range(asm.n_chunks(len(gl))):
                    if c % args.nshards != args.shard:
                        continue
                    if os.path.exists(os.path.join(ck, asm.ckpt_name(row, o, seed, c))):
                        continue
                    tasks.append((row, o, seed, c, gl[c * asm.CHUNK:(c + 1) * asm.CHUNK], args.n_samples))
    total, done, fits, fit_secs = len(tasks), 0, 0, 0.0
    print(f"pending chunk tasks: {total}", flush=True)
    deadline = t_start + args.deadline_hours * 3600
    workers = cpu_count()
    stopped_early = False
    with mp.get_context("fork").Pool(workers, initializer=init_worker) as pool:
        pending, it = [], iter(tasks)
        exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < 2 * workers:
                if time.time() > deadline:
                    stopped_early, exhausted = True, True
                    break
                t = next(it, None)
                if t is None:
                    exhausted = True
                    break
                pending.append(pool.apply_async(run_chunk, (t,)))
            if not pending:
                break
            pending[0].wait()
            still = []
            for r in pending:
                if not r.ready():
                    still.append(r); continue
                (row, o, seed, c), rev, status, secs = r.get()
                save_ckpt(os.path.join(ck, asm.ckpt_name(row, o, seed, c)), rev, status, secs)
                done += 1; fits += len(secs); fit_secs += float(secs.sum())
                if done % 5 == 0 or done == total:
                    el = time.time() - t_start
                    print(f"[progress] {done}/{total} chunks, {fits} fits, mean {fit_secs / fits:.2f}s/fit, "
                          f"elapsed {el / 3600:.2f}h, last {row} o{o} s{seed} c{c}", flush=True)
            pending = still
    written, incomplete = asm.assemble(args.root, ck, args.out, rows, seeds, origins)
    meta = {"versions": versions(), "args": vars(args), "stopped_early_by_deadline": stopped_early, "chunks_done_this_session": done,
            "csv_written": len(written), "incomplete_groups": len(incomplete), "wall_hours": (time.time() - t_start) / 3600}
    with open(os.path.join(args.out, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("finished", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
