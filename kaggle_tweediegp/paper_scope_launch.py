"""Fixed-priority launcher for the paper-scope TweedieGP run (VN1 row S3 seed 0 + full M5 reproduction).

Queue (strict order): S3 shards 5, 6, 7 of 8 with seed 0 only, then M5 kernels 0..7 of 8.
The five S3 kernels s3-s{0..4}of8 (seeds 0,1,2) were started earlier and are only monitored here.

  python kaggle_tweediegp/paper_scope_launch.py --watch    # push the next item whenever a CPU slot is free
  python kaggle_tweediegp/paper_scope_launch.py --status   # running S3 kernels + queue state (queued / pushed + remote status)
State: kaggle_tweediegp/paper_scope_state.json (slugs pushed by this launcher). A refused push
("Maximum batch CPU session count") is retried every 10 minutes.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "kaggle_tweediegp" / "paper_scope_state.json"
OWNER = "quyenuit24"
RETRY_SECONDS = 600
RUNNING_S3 = [f"vn1-tweediegp-s3-s{i}of8" for i in range(5)]
# (slug, kernel folder, command that generates the folder)
QUEUE = []
for _i in (5, 6, 7):
    _n = f"s3-s{_i}of8-seed0"
    QUEUE.append((f"vn1-tweediegp-{_n}", ROOT / "kaggle_tweediegp" / "kernels" / _n,
                  [sys.executable, "-I", "kaggle_tweediegp/make_kernels.py", "--name", _n, "--rows", "S3", "--seeds", "0",
                   "--shard", str(_i), "--nshards", "8", "--n-samples", "1", "--deadline-hours", "10.5"]))
for _k in range(8):
    _n = f"m5-tweediegp-k{_k}of8"
    QUEUE.append((_n, ROOT / "kaggle_m5_tweediegp" / "kernels" / _n,
                  [sys.executable, "-I", "kaggle_m5_tweediegp/make_kernels.py", "--kernel", str(_k)]))


def run(cmd, cwd=ROOT):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout + r.stderr).strip()


def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {"pushed": []}


def remote_status(slug):
    if slug in ("m5-tweediegp-k0of8", "m5-tweediegp-k1of8"):
        # k0/k1 were pushed with title "M5 TweedieGP <name>", so Kaggle gave them a double-prefix slug.
        # From k2 on, the title equals the id, so the slug is the name itself.
        slug = "m5-tweediegp-" + slug
    ref = slug if "/" in slug else f"{OWNER}/{slug}"
    _, out = run(["kaggle", "kernels", "status", ref])
    return out.splitlines()[-1] if out else "?"


def status():
    pushed = load()["pushed"]
    print("Running S3 kernels (seeds 0,1,2):")
    for s in RUNNING_S3:
        print(" ", s, "->", remote_status(s))
    print("Queue (priority order):")
    for slug, _, _ in QUEUE:
        print(" ", slug, "->", ("pushed: " + remote_status(slug)) if slug in pushed else "queued")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--watch", action="store_true")
    a = ap.parse_args()
    if a.status:
        return status()
    while True:
        state = load()
        refused = False
        for slug, folder, gen in QUEUE:
            if slug in state["pushed"]:
                continue
            rc, out = run(gen)
            assert rc == 0, out
            rc, out = run(["kaggle", "kernels", "push"], folder)
            print(time.strftime("%Y-%m-%d %H:%M:%S"), slug, "->", out.splitlines()[-1] if out else rc, flush=True)
            if rc != 0 or "successfully pushed" not in out:
                refused = True  # typically "Maximum batch CPU session count of 5 reached"; keep strict priority order
                break
            state["pushed"].append(slug)
            STATE.write_text(json.dumps(state, indent=1))
        if not refused:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), "all queue items pushed", flush=True)
            return
        if not a.watch:
            return
        time.sleep(RETRY_SECONDS)


if __name__ == "__main__":
    main()
