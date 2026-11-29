"""Kaggle CPU runner for E8.1 (momentum 13/52 feature). Locates the bounded bundle, installs scikit-learn 1.8.0, runs the train mode."""
import glob
import os
import runpy
import subprocess
import sys
import zipfile

WORK = "/tmp/e8_1_src"
zips = glob.glob("/kaggle/input/**/e8_1_source.zip", recursive=True)
assert len(zips) == 1, zips
with zipfile.ZipFile(zips[0]) as z:
    z.extractall(WORK)
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "scikit-learn==1.8.0", "pyarrow"], check=True)
import sklearn
assert sklearn.__version__ == "1.8.0", sklearn.__version__
sys.argv = ["e8_1_momentum.py", "train", "--root", WORK, "--out", "/kaggle/working/e8_1"]
runpy.run_path(os.path.join(WORK, "scripts", "e8_1_momentum.py"), run_name="__main__")
