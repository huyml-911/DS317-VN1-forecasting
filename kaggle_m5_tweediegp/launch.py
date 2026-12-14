"""Low-priority launcher for the M5 TweedieGP kernels.

  python kaggle_m5_tweediegp/launch.py --watch    # push kernels when every VN1 kernel is pushed and a CPU slot is free
  python kaggle_m5_tweediegp/launch.py --status   # print gating state and the status of every M5 kernel
  python kaggle_m5_tweediegp/launch.py --pull     # download outputs of all M5 kernels into kaggle_m5_tweediegp/pulled/<name>

Gate (a): every kernel of the VN1 plan (kaggle_tweediegp/launch.py PLAN) is listed in kaggle_tweediegp/launch_state.json
(read only here). Gate (b): `kaggle kernels push` is accepted; the "Maximum batch CPU session count" refusal is retried
every 15 minutes. State of this launcher: kaggle_m5_tweediegp/launch_state.json.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "kaggle_m5_tweediegp"
sys.path.insert(0, str(HERE))
import plan  # noqa: E402

STATE = HERE / "launch_state.json"
VN1_STATE = ROOT / "kaggle_tweediegp" / "launch_state.json"
VN1_LAUNCH = ROOT / "kaggle_tweediegp" / "launch.py"
RETRY_SECONDS = 900


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout + r.stderr).strip()


def vn1_plan_names():
    """Slugs of the full VN1 plan, read from the VN1 launcher module (import only; its main() is not run)."""
    spec = importlib.util.spec_from_file_location("vn1_launch", VN1_LAUNCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return [mod.slug(row, i) for row, i in mod.PLAN]


def vn1_missing():
    pushed = set(json.loads(VN1_STATE.read_text())["pushed"]) if VN1_STATE.exists() else set()
    return [n for n in vn1_plan_names() if n not in pushed]


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {"pushed": []}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--pull", action="store_true")
    a = ap.parse_args()
    names = [plan.kernel_name(k) for k in range(plan.NKERNELS)]
    remote = [plan.remote_slug(k) for k in range(plan.NKERNELS)]  # real Kaggle slugs (double prefix, see plan.remote_slug)
    if a.status:
        miss = vn1_missing()
        print(f"VN1 kernels not yet pushed: {len(miss)} {miss[:3]}{'...' if len(miss) > 3 else ''}")
        print("M5 pushed (launcher state):", load_state()["pushed"])
        for n, r in zip(names, remote):
            _, out = run(["kaggle", "kernels", "status", f"{plan.OWNER}/{r}"], ROOT)
            print(r, "->", out.splitlines()[-1] if out else "?")
        return
    if a.pull:
        for n, r in zip(names, remote):
            print(r, run(["kaggle", "kernels", "output", f"{plan.OWNER}/{r}", "-p", str(HERE / "pulled" / n), "-o"], ROOT)[1][-200:])
        return
    while True:
        state = load_state()
        todo = [k for k in range(plan.NKERNELS) if plan.kernel_name(k) not in state["pushed"]]
        if not todo:
            print(time.strftime("%H:%M:%S"), "all M5 kernels pushed", flush=True)
            return
        miss = vn1_missing()
        if miss:
            print(time.strftime("%H:%M:%S"), f"waiting: {len(miss)} VN1 kernels not yet pushed", flush=True)
        else:
            for k in todo:
                name = plan.kernel_name(k)
                rc, out = run([sys.executable, "-I", str(HERE / "make_kernels.py"), "--kernel", str(k)], ROOT)
                assert rc == 0, out
                rc, out = run(["kaggle", "kernels", "push"], HERE / "kernels" / name)
                print(time.strftime("%H:%M:%S"), name, "->", out.splitlines()[-1] if out else rc, flush=True)
                if rc != 0 or "successfully pushed" not in out:
                    break  # typically "Maximum batch CPU session count of 5 reached"; wait for a free slot
                state["pushed"].append(name)
                STATE.write_text(json.dumps(state, indent=1))
        if not a.watch:
            return
        time.sleep(RETRY_SECONDS)


if __name__ == "__main__":
    main()
