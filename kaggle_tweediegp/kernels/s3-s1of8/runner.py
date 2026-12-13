"""Kaggle CPU stub: extracts the bundle, installs gpytorch 1.11, runs runner_core. Forecasts only, no scoring."""
import glob
import json
import os
import shutil
import subprocess
import sys
import zipfile

CONFIG = json.loads(r"""{"args": ["--rows", "S3", "--seeds", "0,1,2", "--origins", "79,92,105,118,131,144,157,170", "--shard", "1", "--nshards", "8", "--n-samples", "1", "--deadline-hours", "10.5"]}""")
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
