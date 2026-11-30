"""Kaggle CPU runner for E9.11 (dense recent training origins). Locates the bounded bundle, installs scikit-learn 1.8.0, runs the train mode."""
import glob
import os
import runpy
import shutil
import subprocess
import sys
import zipfile

WORK = "/kaggle/working/e9_11_src"
zips = glob.glob("/kaggle/input/**/e9_11_source.zip", recursive=True)
folders = [os.path.dirname(os.path.dirname(p)) for p in
           glob.glob("/kaggle/input/**/scripts/e9_11_fresh_rows_extension.py", recursive=True)]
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
sys.argv = ["e9_11_fresh_rows_extension.py", "train", "--root", WORK, "--out", "/kaggle/working/e9_11"]
runpy.run_path(os.path.join(WORK, "scripts", "e9_11_fresh_rows_extension.py"), run_name="__main__")
