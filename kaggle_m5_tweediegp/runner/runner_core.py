"""M5 TweedieGP kernel driver (Kaggle CPU). Forecasts only; never scores.

Runs scripts/m5_tweediegp_sharded_run.py (upstream TweedieGP, unmodified, 200 inducing points) as one subprocess per
block of 100 series, with one worker per CPU core and single-threaded torch. Block checkpoints are written to
<out>/ckpt/shard_<start>_<end>.npz (the sharded runner flushes every 25 series). After the deadline no new block starts
and in-flight blocks are terminated (at most 25 series of work lost each); partial files are kept for resuming.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plan  # noqa: E402


def cpu_count():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def n_done(path):
    """Finished series in a block checkpoint (a series is finished when its secs entry is finite)."""
    try:
        with np.load(path) as z:
            return int(np.isfinite(z["secs"]).sum())
    except Exception:
        return -1


def versions():
    import gpytorch
    import linear_operator
    import torch
    return {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__,
            "gpytorch": gpytorch.__version__, "linear_operator": linear_operator.__version__, "cpus": cpu_count()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kernel", type=int, required=True)
    ap.add_argument("--nkernels", type=int, default=plan.NKERNELS)
    ap.add_argument("--deadline-hours", type=float, default=plan.DEADLINE_HOURS)
    ap.add_argument("--resume-glob", default="/kaggle/input/**/ckpt/shard_*_*.npz")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    t_start = time.time()
    print("versions", json.dumps(versions()), flush=True)
    print("args", json.dumps(vars(args)), flush=True)
    ck = os.path.join(args.out, "ckpt")
    os.makedirs(ck, exist_ok=True)
    resumed = 0
    for p in glob.glob(args.resume_glob, recursive=True):
        if ".tmp" in p:
            continue
        dst = os.path.join(ck, os.path.basename(p))
        if not os.path.exists(dst) or n_done(p) > n_done(dst):
            shutil.copy(p, dst)
            resumed += 1
    print(f"resumed {resumed} checkpoints from inputs", flush=True)

    todo = []
    for b in plan.kernel_blocks(args.kernel, args.nkernels):
        s, e = plan.block_range(b)
        if n_done(os.path.join(ck, f"shard_{s}_{e}.npz")) < e - s:
            todo.append((s, e))
    print(f"blocks to run: {len(todo)} of {len(plan.kernel_blocks(args.kernel, args.nkernels))}", flush=True)

    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONWARNINGS="ignore")
    script = os.path.join(args.root, "scripts", "m5_tweediegp_sharded_run.py")
    data = os.path.join(args.root, "third_party", "TweedieGP", "data", "M5", "data.csv")
    deadline = t_start + args.deadline_hours * 3600
    lock, procs, state = threading.Lock(), set(), {"done": 0, "stopped": False}
    queue = list(todo)

    def worker():
        while True:
            with lock:
                if not queue or time.time() > deadline:
                    if queue:
                        state["stopped"] = True
                    return
                s, e = queue.pop(0)
            p = subprocess.Popen([sys.executable, script, "--start", str(s), "--end", str(e), "--out", ck, "--data", data,
                                  "--flush", "25"], env=env)
            with lock:
                procs.add(p)
            p.wait()
            with lock:
                procs.discard(p)
                state["done"] += 1
            print(f"[progress] block {s}-{e} exit {p.returncode}; {state['done']}/{len(todo)} blocks, "
                  f"elapsed {(time.time() - t_start) / 3600:.2f} h", flush=True)

    threads = [threading.Thread(target=worker) for _ in range(args.workers or cpu_count())]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(20)
        if time.time() > deadline + 60:  # in-flight blocks are cut; their 25-series checkpoints are kept
            with lock:
                for p in procs:
                    p.terminate()
            state["stopped"] = True
    for t in threads:
        t.join()
    finished = sum(1 for b in plan.kernel_blocks(args.kernel, args.nkernels)
                   if n_done(os.path.join(ck, "shard_%d_%d.npz" % plan.block_range(b))) == plan.block_range(b)[1] - plan.block_range(b)[0])
    meta = {"versions": versions(), "args": vars(args), "stopped_early_by_deadline": state["stopped"],
            "blocks_finished": finished, "blocks_total": len(plan.kernel_blocks(args.kernel, args.nkernels)),
            "wall_hours": (time.time() - t_start) / 3600}
    with open(os.path.join(args.out, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("finished", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
