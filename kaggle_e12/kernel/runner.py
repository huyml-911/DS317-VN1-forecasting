"""Kaggle CPU runner for E12-TL (Client 0 trusted-label route). Locates the bounded bundle (zipped or auto-extracted), installs scikit-learn 1.8.0, runs the train mode."""
import glob
import os
import runpy
import shutil
import subprocess
import sys
import zipfile

WORK = "/kaggle/working/e12_src"
zips = glob.glob("/kaggle/input/**/e12_source.zip", recursive=True)
folders = [os.path.dirname(os.path.dirname(p)) for p in
           glob.glob("/kaggle/input/**/scripts/e12_client0_trusted_label.py", recursive=True)]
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
sys.argv = ["e12_client0_trusted_label.py", "train", "--root", WORK, "--out", "/kaggle/working/e12"]
runpy.run_path(os.path.join(WORK, "scripts", "e12_client0_trusted_label.py"), run_name="__main__")
