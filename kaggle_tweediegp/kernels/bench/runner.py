"""Kaggle CPU stub: extracts the bundle, installs pinned torch/gpytorch into a target dir, runs runner_core. Forecasts only, no scoring."""
import glob
import json
import os
import shutil
import subprocess
import sys
import zipfile

CONFIG = json.loads(r"""{"args": ["--bench"]}""")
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

PINNED = ["torch==2.2.0+cpu", "numpy==1.26.4", "gpytorch==1.11", "linear_operator==0.6.1", "scipy", "scikit-learn", "mpmath", "jaxtyping"]
r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--target", LIB, "--extra-index-url",
                    "https://download.pytorch.org/whl/cpu", *PINNED])
env = dict(os.environ)
if r.returncode == 0:
    env["PYTHONPATH"] = LIB
    print("pinned install ok", flush=True)
else:
    print("PINNED INSTALL FAILED; falling back to preinstalled torch + pip gpytorch", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "gpytorch==1.11", "linear_operator==0.6.1"], check=True)

cmd = [sys.executable, os.path.join(WORK, "runner", "runner_core.py"), "--root", WORK, "--out", "/kaggle/working/out"]
cmd += CONFIG["args"]
print("running", " ".join(cmd), flush=True)
sys.exit(subprocess.run(cmd, env=env).returncode)
