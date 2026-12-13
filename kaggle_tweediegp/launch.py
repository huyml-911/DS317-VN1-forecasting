"""Generate and push the full-run kernels (sharded per row). Re-run to push the kernels that were refused or not yet pushed.

  python kaggle_tweediegp/launch.py            # push every kernel not yet pushed; stop at the first concurrency refusal
  python kaggle_tweediegp/launch.py --status   # print the status of all planned kernels
State is kept in kaggle_tweediegp/launch_state.json (slugs pushed so far).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "kaggle_tweediegp" / "launch_state.json"
# Shards per row, sized from the smoke run (about 2.1-2.5 s per fit with 4 workers at origin 79) to give about 6 h per kernel.
NSHARDS = {"S3": 8, "V2": 4, "S2": 8, "S1": 6}
N_SAMPLES = 1  # stage 0: mean_pred is identical for n_samples 50000 and 1 (max abs diff exactly 0 on 20 fits)
PLAN = [(row, i) for row in ("S3", "V2", "S2", "S1") for i in range(NSHARDS[row])]  # priority order


def slug(row, i):
    return f"{row.lower()}-s{i}of{NSHARDS[row]}"


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout + r.stderr).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--watch", action="store_true", help="keep retrying every 15 minutes until every kernel is pushed")
    a = ap.parse_args()
    state = json.loads(STATE.read_text()) if STATE.exists() else {"pushed": []}
    if a.status:
        for row, i in PLAN:
            _, out = run(["kaggle", "kernels", "status", f"quyenuit24/vn1-tweediegp-{slug(row, i)}"], ROOT)
            print(out.splitlines()[-1] if out else "?")
        return
    while True:
        refused = False
        for row, i in PLAN:
            name = slug(row, i)
            if name in state["pushed"]:
                continue
            rc, out = run([sys.executable, "-I", "kaggle_tweediegp/make_kernels.py", "--name", name, "--rows", row, "--seeds", "0,1,2",
                           "--shard", str(i), "--nshards", str(NSHARDS[row]), "--n-samples", str(N_SAMPLES), "--deadline-hours", "10.5"], ROOT)
            assert rc == 0, out
            rc, out = run(["kaggle", "kernels", "push"], ROOT / "kaggle_tweediegp" / "kernels" / name)
            print(time.strftime("%H:%M:%S"), name, "->", out.splitlines()[-1] if out else rc, flush=True)
            if rc != 0 or "successfully pushed" not in out:
                refused = True  # typically "Maximum batch CPU session count of 5 reached"; later kernels wait for a free slot
                break
            state["pushed"].append(name)
            STATE.write_text(json.dumps(state, indent=1))
        if not refused or not a.watch:
            break
        time.sleep(900)


if __name__ == "__main__":
    main()
