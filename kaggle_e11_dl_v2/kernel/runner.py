"""Kaggle GPU runner for E11 (deep learning ladder, train side only). Unpacks the bounded bundle, installs neuralforecast without touching torch, runs phase A."""
import glob
import os
import runpy
import shutil
import subprocess
import sys
import zipfile

WORK = "/kaggle/working/e11_src"
OUT = "/kaggle/working/e11"
# Kaggle may keep the uploaded zip or extract it on upload; accept either layout and print what was found.
for path in sorted(glob.glob("/kaggle/input/**", recursive=True))[:80]:
    print("input:", path, flush=True)
zips = glob.glob("/kaggle/input/**/e11_source.zip", recursive=True)
folders = [os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/scripts/e11_dl_v2.py", recursive=True)]
print(f"bundle zips {zips}, extracted folders {folders}", flush=True)
if zips:
    assert len(zips) == 1, zips
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(WORK)
else:
    assert len(folders) == 1, folders
    shutil.copytree(folders[0], WORK, dirs_exist_ok=True)
for rel in ("scripts/e11_dl_v2.py", "scripts/e11_models.py", "clean/vn1_long.parquet"):
    assert os.path.exists(os.path.join(WORK, rel)), rel


def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *args], check=True)


import torch  # noqa: E402  (keep the preinstalled torch: nothing below may replace it)

print(f"preinstalled torch {torch.__version__}, cuda {torch.cuda.is_available()}, python {sys.version_info[:3]}", flush=True)
assert torch.cuda.is_available(), "no GPU in this session (check enable_gpu and the accelerator)"
pip("--no-deps", "neuralforecast==3.3.0", "xlstm==2.0.6", "pytorch-lightning==2.6.6", "utilsforecast==0.2.17", "coreforecast==0.0.19")
pip("safetensors", "fsspec", "scipy", "tornado", "PyYAML", "packaging", "ninja", "torchmetrics", "lightning-utilities", "tqdm", "pyarrow")
assert torch.__version__ == __import__("torch").__version__
os.environ.setdefault("CUDA_HOME", os.path.dirname(torch.__file__))
import neuralforecast  # noqa: E402

print(f"neuralforecast {neuralforecast.__version__}; GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", flush=True)
assert torch.cuda.is_available(), "no GPU in this session"
sys.argv = ["e11_dl_v2.py", "train", "--root", WORK, "--out", OUT, "--phase", "A"]
runpy.run_path(os.path.join(WORK, "scripts", "e11_dl_v2.py"), run_name="__main__")
