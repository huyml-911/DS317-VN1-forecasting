"""Kaggle CPU runner for E9.1-S (seed robustness). Locates the bounded bundle (zipped or auto-extracted), installs scikit-learn 1.8.0, runs seeds 1 and 2."""
import glob
import os
import runpy
import shutil
import subprocess
import sys
import zipfile

WORK = "/kaggle/working/e9_1_seeds_src"
zips = glob.glob("/kaggle/input/**/e9_1_seeds_source.zip", recursive=True)
folders = [os.path.dirname(os.path.dirname(p)) for p in
           glob.glob("/kaggle/input/**/scripts/e9_1_seed_robustness.py", recursive=True)]
if zips:
    assert len(zips) == 1, zips
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(WORK)
else:
    assert len(folders) == 1, folders
    shutil.copytree(folders[0], WORK, dirs_exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "scikit-learn==1.8.0", "pyarrow"], check=True)
import sklearn
assert sklearn.__version__ == "1.8.0", sklearn.__version__
sys.argv = ["e9_1_seed_robustness.py", "train", "--root", WORK, "--out", "/kaggle/working/e9_1_seeds", "--seeds", "1", "2"]
runpy.run_path(os.path.join(WORK, "scripts", "e9_1_seed_robustness.py"), run_name="__main__")
