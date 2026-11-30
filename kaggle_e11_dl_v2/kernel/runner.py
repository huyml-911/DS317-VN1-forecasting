"""Kaggle GPU runner for E11 (deep learning ladder, train side only). Unpacks the bounded bundle, installs neuralforecast without touching torch, runs phase A."""
import glob
import os
import runpy
import subprocess
import sys
import zipfile

WORK = "/kaggle/working/e11_src"
OUT = "/kaggle/working/e11"
zips = glob.glob("/kaggle/input/**/e11_source.zip", recursive=True)
assert len(zips) == 1, zips
with zipfile.ZipFile(zips[0]) as z:
    z.extractall(WORK)


def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *args], check=True)


import torch  # noqa: E402  (keep the preinstalled torch: nothing below may replace it)

print(f"preinstalled torch {torch.__version__}, cuda {torch.cuda.is_available()}, python {sys.version_info[:3]}", flush=True)
pip("--no-deps", "neuralforecast==3.3.0", "xlstm==2.0.6", "pytorch-lightning==2.6.6", "utilsforecast==0.2.17", "coreforecast==0.0.19")
pip("safetensors", "fsspec", "scipy", "tornado", "PyYAML", "packaging", "ninja", "torchmetrics", "lightning-utilities", "tqdm", "pyarrow")
assert torch.__version__ == __import__("torch").__version__
os.environ.setdefault("CUDA_HOME", os.path.dirname(torch.__file__))
import neuralforecast  # noqa: E402

print(f"neuralforecast {neuralforecast.__version__}; GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", flush=True)
assert torch.cuda.is_available(), "no GPU in this session"
sys.argv = ["e11_dl_v2.py", "train", "--root", WORK, "--out", OUT, "--phase", "A"]
runpy.run_path(os.path.join(WORK, "scripts", "e11_dl_v2.py"), run_name="__main__")
