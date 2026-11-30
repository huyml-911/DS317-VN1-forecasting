"""Kaggle CPU runner for E9.8-POP (Client 18 population route). Locates the bounded bundle, installs scikit-learn 1.8.0, runs the train mode."""
import glob
import os
import runpy
import shutil
import subprocess
import sys
import zipfile

WORK = "/kaggle/working/e9_8_src"
zips = glob.glob("/kaggle/input/**/e9_8_source.zip", recursive=True)
folders = [os.path.dirname(os.path.dirname(p)) for p in
           glob.glob("/kaggle/input/**/scripts/e9_8_client18_branch.py", recursive=True)]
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
sys.argv = ["e9_8_client18_branch.py", "train", "--root", WORK, "--out", "/kaggle/working/e9_8"]
runpy.run_path(os.path.join(WORK, "scripts", "e9_8_client18_branch.py"), run_name="__main__")
