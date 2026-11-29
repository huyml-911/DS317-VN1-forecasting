"""Kaggle CPU runner: install scikit-learn 1.8.0, unpack the bounded bundle, run insample.py."""
import glob, os, runpy, subprocess, sys, zipfile

INPUT, WORK = "/kaggle/input", "/kaggle/working/src"
os.makedirs(WORK, exist_ok=True)
tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
wheels = [p for p in glob.glob(INPUT + "/**/*.whl", recursive=True) if "scikit_learn-1.8.0-" in p and tag in p]
assert len(wheels) >= 1, (sys.version, glob.glob(INPUT + "/**/*", recursive=True)[:20])
subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", wheels[0]], check=True)
zips = glob.glob(INPUT + "/**/bundle.zip", recursive=True)
if zips:
    zipfile.ZipFile(zips[0]).extractall(WORK)
else:
    pq = glob.glob(INPUT + "/**/vn1_long.parquet", recursive=True)
    assert pq, "bundle not found"
    root = os.path.dirname(os.path.dirname(pq[0]))
    import shutil
    shutil.copytree(root, WORK, dirs_exist_ok=True)
runpy.run_path(os.path.join(WORK, "scripts", "insample.py"), run_name="__main__")
