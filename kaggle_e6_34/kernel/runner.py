import glob
import json
import os
import runpy
import zipfile

INPUT = "/kaggle/input"
WORK = "/kaggle/working"
print("Mounted input directories:", os.listdir(INPUT), flush=True)

source_roots = [p for p in glob.glob(INPUT + "/**/vn1-final-baseline-source-20261128", recursive=True) if os.path.isdir(p)]
assert len(source_roots) == 1, source_roots
source_root = source_roots[0]
bundles = glob.glob(source_root + "/**/bundle.zip", recursive=True)
if len(bundles) == 1:
    source_path = bundles[0]
else:
    parquets = glob.glob(source_root + "/**/clean/vn1_long.parquet", recursive=True)
    assert len(parquets) == 1, parquets
    source_dir = os.path.dirname(os.path.dirname(parquets[0]))
    source_path = os.path.join(WORK, "mounted-source-repacked.zip")
    with zipfile.ZipFile(source_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in ("clean/vn1_long.parquet", "mo_hinh/trong_so_tron.json"):
            archive.write(os.path.join(source_dir, relative), relative)

baseline_files = glob.glob(INPUT + "/**/baseline_tron_nhom/du_bao/o66.npz", recursive=True)
assert len(baseline_files) == 1, baseline_files
baseline_dir = os.path.dirname(baseline_files[0])
assert len(glob.glob(os.path.join(baseline_dir, "o*.npz"))) == 57

script = [p for p in glob.glob(INPUT + "/**/e6_34_drift.py", recursive=True) if "vn1-e6-34-drift-code" in p]
config = [p for p in glob.glob(INPUT + "/**/e6_config.json", recursive=True) if "vn1-e6-34-drift-code" in p]
assert len(script) == 1 and len(config) == 1, (script, config)
cfg = json.load(open(config[0]))
print("Config:", cfg, flush=True)
os.environ["VN1_E6_STAGE"] = cfg["stage"]
os.environ["VN1_E6_CHOICE"] = json.dumps(cfg["choice"])
if cfg.get("force_e64"):
    os.environ["VN1_E64_FORCE"] = cfg["force_e64"]
os.environ["VN1_SOURCE_BUNDLE"] = source_path
os.environ["VN1_FINAL_BASELINE_DIR"] = baseline_dir
os.environ["VN1_E6_OUT"] = os.path.join(WORK, "e34_" + cfg["stage"] + cfg.get("tag", ""))
runpy.run_path(script[0], run_name="__main__")
