"""Kaggle CPU runner for E8.1 (momentum 13/52 feature). Locates the bounded bundle, installs scikit-learn 1.8.0, runs the train mode."""
import glob
import os
import runpy
import shutil
import subprocess
import sys
import zipfile

WORK = "/tmp/e8_1_src"
zips = glob.glob("/kaggle/input/**/e8_1_source.zip", recursive=True)
folders = [os.path.dirname(os.path.dirname(p)) for p in
           glob.glob("/kaggle/input/**/scripts/e8_1_momentum.py", recursive=True)]
if zips:
    assert len(zips) == 1, zips
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(WORK)
else:                                   # Kaggle may unpack the zip on upload
    assert len(folders) == 1, folders
    shutil.copytree(folders[0], WORK, dirs_exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "scikit-learn==1.8.0", "pyarrow"], check=True)
import sklearn
assert sklearn.__version__ == "1.8.0", sklearn.__version__
sys.argv = ["e8_1_momentum.py", "train", "--root", WORK, "--out", "/kaggle/working/e8_1"]
runpy.run_path(os.path.join(WORK, "scripts", "e8_1_momentum.py"), run_name="__main__")
