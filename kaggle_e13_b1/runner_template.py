"""Kaggle runner for E13 pair B1 (rendered by make_bundle.py; do not edit the rendered copies).
Stages: tune (one Optuna study for fold F or R) and evaluate (Before, fold F winner, fold R winner).
Locates the bounded bundle (zipped or auto-extracted), installs the pinned packages, checks the GPU, restores any earlier state
(journal, best configurations) from an input dataset that holds an `e13_b1` folder, then runs scripts/e13_pair_b1.py."""
import glob
import os
import runpy
import shutil
import subprocess
import sys
import zipfile

STAGE = "__STAGE__"            # tune or evaluate
FOLD = "__FOLD__"              # F or R for the tune stage, empty for evaluate
DEVICE = "__DEVICE__"
BUDGET_H = "__BUDGET_H__"
WORK = "/kaggle/working/e13_b1_src"
OUT = "/kaggle/working/e13_b1"
CACHE = "/kaggle/temp/e13_b1_cache" if os.path.isdir("/kaggle/temp") else "/tmp/e13_b1_cache"   # outside the kernel output folder

if DEVICE == "cuda":
    # A clear error beats a silent CPU run.
    try:
        smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=60)
        print(smi.stdout, flush=True)
        ok = smi.returncode == 0 and "NVIDIA" in smi.stdout
    except Exception as e:
        ok = False
        print("nvidia-smi failed:", e, flush=True)
    if not ok:
        raise SystemExit("E13 B1 STOP: no GPU is visible in this session (check enable_gpu and the accelerator).")

for path in sorted(glob.glob("/kaggle/input/**", recursive=True))[:80]:
    print("input:", path, flush=True)
zips = glob.glob("/kaggle/input/**/e13_b1_source.zip", recursive=True)
folders = [os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/scripts/e13_pair_b1.py", recursive=True)]
print(f"bundle zips {zips}, extracted folders {folders}", flush=True)
if zips:
    assert len(zips) == 1, zips
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(WORK)
else:
    assert len(folders) == 1, folders
    shutil.copytree(folders[0], WORK, dirs_exist_ok=True)
for rel in ("scripts/e13_pair_b1.py", "scripts/e13_pair_a.py", "scripts/e13_p0_probe.py", "scripts/e9_1_fresh_rows.py", "config/matched_config.json",
            "clean/vn1_long.parquet", "thu_nghiem_toi_uu/b1_thanh_phan.py", "c2/o118.npy"):
    assert os.path.exists(os.path.join(WORK, rel)), rel

# Restore earlier state (study journal, resume log, best configurations) so that a paused study resumes and the evaluation finds both winners.
os.makedirs(OUT, exist_ok=True)
for state in sorted(glob.glob("/kaggle/input/**/e13_b1", recursive=True)):
    if os.path.isdir(state) and not state.startswith(WORK):
        print("restoring state from", state, flush=True)
        shutil.copytree(state, OUT, dirs_exist_ok=True)
# Kaggle mounts a state dataset without the e13_b1 folder name (files sit at the dataset root), so also restore state files found anywhere under /kaggle/input.
for pattern in ("best_fold_*.json", "trials_fold_*.json", "tune_state_fold_*.json", "resume_log_fold_*.json", "study_fold_*.journal"):
    for f in sorted(glob.glob("/kaggle/input/**/" + pattern, recursive=True)):
        if not f.startswith(WORK) and not os.path.exists(os.path.join(OUT, os.path.basename(f))):
            print("restoring state file", f, flush=True)
            shutil.copy2(f, OUT)

pkgs = ["scikit-learn==1.8.0", "pyarrow", "psutil"] + (["optuna==4.5.0"] if STAGE == "tune" else [])
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *pkgs], check=True)
import sklearn
assert sklearn.__version__ == "1.8.0", sklearn.__version__
try:
    import xgboost  # the preinstalled version is used as is
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "xgboost"], check=True)
    import xgboost
print(f"python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}", flush=True)

argv = ["e13_pair_b1.py", STAGE, "--root", WORK, "--out", OUT, "--cache", CACHE, "--device", DEVICE]
if STAGE == "tune":
    argv += ["--fold", FOLD, "--time-budget-h", BUDGET_H]
else:
    argv += ["--configs-dir", OUT]
sys.argv = argv
runpy.run_path(os.path.join(WORK, "scripts", "e13_pair_b1.py"), run_name="__main__")
