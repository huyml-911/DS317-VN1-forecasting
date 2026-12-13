"""Generate Kaggle kernel folders (metadata + runner stub with the run configuration embedded).

Examples (project root):
  python kaggle_tweediegp/make_kernels.py --name bench --bench
  python kaggle_tweediegp/make_kernels.py --name s3-a --rows S3 --seeds 0,1,2 --shard 0 --nshards 2 --n-samples 1
Optional --resume-dataset <owner/slug> adds pulled checkpoints (dataset containing ckpt/*.npz) as an input for resuming.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER = "quyenuit24"
DATASET = f"{OWNER}/vn1-tweediegp-source-20261213"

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
LIB = "/kaggle/working/pylib"
zips = glob.glob("/kaggle/input/**/tweediegp_source.zip", recursive=True)
folders = [os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/runner/runner_core.py", recursive=True)]
if zips:
    assert len(zips) == 1, zips
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(WORK)
else:
    assert len(folders) == 1, folders
    shutil.copytree(folders[0], WORK, dirs_exist_ok=True)

# torch 2.2.0 is not installable on the Kaggle image (Python 3.13, torch >= 2.5 only): keep the preinstalled torch and
# install the pinned gpytorch/linear_operator. The versions actually used are recorded in run_meta.json and the log.
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "gpytorch==1.11", "linear_operator==0.6.1"], check=True)
env = dict(os.environ)

cmd = [sys.executable, os.path.join(WORK, "runner", "runner_core.py"), "--root", WORK, "--out", "/kaggle/working/out"]
cmd += CONFIG["args"]
print("running", " ".join(cmd), flush=True)
sys.exit(subprocess.run(cmd, env=env).returncode)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--rows", default="S3,V2,S2,S1")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--origins", default="79,92,105,118,131,144,157,170")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--n-samples", type=int, default=50000)
    ap.add_argument("--deadline-hours", type=float, default=11.0)
    ap.add_argument("--resume-dataset", default=None)
    a = ap.parse_args()
    slug = f"vn1-tweediegp-{a.name}"
    if a.bench:
        run_args = ["--bench"]
    else:
        run_args = ["--rows", a.rows, "--seeds", a.seeds, "--origins", a.origins, "--shard", str(a.shard),
                    "--nshards", str(a.nshards), "--n-samples", str(a.n_samples), "--deadline-hours", str(a.deadline_hours)]
    d = ROOT / "kaggle_tweediegp" / "kernels" / a.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "runner.py").write_text(STUB.replace("__CONFIG__", json.dumps({"args": run_args})), encoding="utf-8")
    sources = [DATASET] + ([a.resume_dataset] if a.resume_dataset else [])
    meta = {"id": f"{OWNER}/{slug}", "title": f"VN1 TweedieGP {a.name}", "code_file": "runner.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True, "machine_shape": "",
            "dataset_sources": sources, "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", d, meta["id"])


if __name__ == "__main__":
    main()
