"""Kaggle CPU runner of the final old-split run. Locates the bundle (zipped or auto-extracted), installs scikit-learn 1.8.0, runs train mode."""
import glob
import os
import runpy
import shutil
import subprocess
import sys
import zipfile

WORK = "/kaggle/working/final_old_split_src"
zips = glob.glob("/kaggle/input/**/final_old_split_source.zip", recursive=True)
folders = [os.path.dirname(os.path.dirname(p)) for p in
           glob.glob("/kaggle/input/**/scripts/final_old_split_run.py", recursive=True)]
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
sys.argv = ["final_old_split_run.py", "train", "--root", WORK, "--out", "/kaggle/working/final_old_split"]
runpy.run_path(os.path.join(WORK, "scripts", "final_old_split_run.py"), run_name="__main__")
