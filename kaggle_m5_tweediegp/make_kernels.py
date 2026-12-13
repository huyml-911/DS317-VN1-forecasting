"""Generate a Kaggle kernel folder for one M5 TweedieGP shard.

  python kaggle_m5_tweediegp/make_kernels.py --kernel 0 [--resume-dataset owner/slug] [--name NAME]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle_m5_tweediegp"))
import plan  # noqa: E402

STUB = '''"""Kaggle CPU stub: extracts the bundle, installs gpytorch 1.11, runs runner_core. Forecasts only, no scoring."""
import glob
import json
import os
import shutil
import subprocess
import sys
import zipfile

CONFIG = json.loads(r"""__CONFIG__""")
WORK = "/kaggle/working/src"
zips = glob.glob("/kaggle/input/**/m5_tweediegp_source.zip", recursive=True)
folders = [os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/runner/runner_core.py", recursive=True)]
if zips:
    assert len(zips) == 1, zips
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(WORK)
else:
    assert len(folders) == 1, folders
    shutil.copytree(folders[0], WORK, dirs_exist_ok=True)

# The preinstalled torch (>= 2.5, Python 3.13) is kept; gpytorch/linear_operator are pinned as in the VN1 run.
# The versions actually used are printed in the log and recorded in run_meta.json.
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "gpytorch==1.11", "linear_operator==0.6.1"], check=True)
cmd = [sys.executable, os.path.join(WORK, "runner", "runner_core.py"), "--root", WORK, "--out", "/kaggle/working/out"] + CONFIG["args"]
print("running", " ".join(cmd), flush=True)
sys.exit(subprocess.run(cmd).returncode)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", type=int, required=True)
    ap.add_argument("--nkernels", type=int, default=plan.NKERNELS)
    ap.add_argument("--name", default=None, help="kernel slug; default m5-tweediegp-k<k>of<n>")
    ap.add_argument("--deadline-hours", type=float, default=plan.DEADLINE_HOURS)
    ap.add_argument("--resume-dataset", default=None)
    a = ap.parse_args()
    name = a.name or plan.kernel_name(a.kernel, a.nkernels)
    d = ROOT / "kaggle_m5_tweediegp" / "kernels" / name
    d.mkdir(parents=True, exist_ok=True)
    run_args = ["--kernel", str(a.kernel), "--nkernels", str(a.nkernels), "--deadline-hours", str(a.deadline_hours)]
    (d / "runner.py").write_text(STUB.replace("__CONFIG__", json.dumps({"args": run_args})), encoding="utf-8")
    sources = [plan.DATASET] + ([a.resume_dataset] if a.resume_dataset else [])
    meta = {"id": f"{plan.OWNER}/{name}", "title": f"M5 TweedieGP {name}", "code_file": "runner.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True, "machine_shape": "",
            "dataset_sources": sources, "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", d, meta["id"])


if __name__ == "__main__":
    main()
