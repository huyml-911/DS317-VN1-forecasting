"""Kaggle GPU runner for E13 P0 (XGBoost feasibility and timing probe, train side only).
Stops early if no GPU is visible, locates the bounded bundle (zipped or auto-extracted), installs scikit-learn 1.8.0 (internet is needed only for this), runs the probe."""
import glob
import os
import runpy
import shutil
import subprocess
import sys
import zipfile

WORK = "/kaggle/working/e13_p0_src"
OUT = "/kaggle/working/e13_p0"

# GPU gate first: a clear error beats a silent CPU run.
try:
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=60)
    print(smi.stdout, flush=True)
    ok = smi.returncode == 0 and "NVIDIA" in smi.stdout
except Exception as e:
    ok = False
    print("nvidia-smi failed:", e, flush=True)
if not ok:
    raise SystemExit("E13 P0 STOP: no GPU is visible in this session (check enable_gpu and the accelerator).")

for path in sorted(glob.glob("/kaggle/input/**", recursive=True))[:60]:
    print("input:", path, flush=True)
zips = glob.glob("/kaggle/input/**/e13_p0_source.zip", recursive=True)
folders = [os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/scripts/e13_p0_probe.py", recursive=True)]
print(f"bundle zips {zips}, extracted folders {folders}", flush=True)
if zips:
    assert len(zips) == 1, zips
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(WORK)
else:
    assert len(folders) == 1, folders
    shutil.copytree(folders[0], WORK, dirs_exist_ok=True)
for rel in ("scripts/e13_p0_probe.py", "scripts/e9_1_fresh_rows.py", "clean/vn1_long.parquet", "thu_nghiem_toi_uu/b1_thanh_phan.py"):
    assert os.path.exists(os.path.join(WORK, rel)), rel

subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "scikit-learn==1.8.0", "pyarrow", "psutil"], check=True)
try:
    import xgboost  # preinstalled version is used as is
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "xgboost"], check=True)
    import xgboost
import sklearn
assert sklearn.__version__ == "1.8.0", sklearn.__version__
print(f"python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}", flush=True)
try:
    import torch
    print(f"torch {torch.__version__}, cuda available {torch.cuda.is_available()}, cuda {torch.version.cuda}", flush=True)
except Exception as e:
    print("torch not importable:", e, flush=True)
sys.argv = ["e13_p0_probe.py", "train", "--root", WORK, "--out", OUT]
runpy.run_path(os.path.join(WORK, "scripts", "e13_p0_probe.py"), run_name="__main__")
