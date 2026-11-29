import glob
import os
import runpy
import shutil
import zipfile

INPUT = "/kaggle/input"
WORK = "/kaggle/working/top-client-followup"
os.makedirs(WORK, exist_ok=True)
source_roots = [p for p in glob.glob(INPUT + "/**/vn1-final-baseline-source-20261128", recursive=True) if os.path.isdir(p)]
if not source_roots:
    source_roots = [p for p in glob.glob(INPUT + "/**/*final-baseline-source*", recursive=True) if os.path.isdir(p)]
assert len(source_roots) == 1, source_roots
source_bundles = glob.glob(source_roots[0] + "/**/bundle.zip", recursive=True)
if len(source_bundles) == 1:
    source_path = source_bundles[0]
else:
    parquet_files = glob.glob(source_roots[0] + "/**/clean/vn1_long.parquet", recursive=True)
    assert len(parquet_files) == 1, {"source_roots": source_roots, "bundles": source_bundles, "parquets": parquet_files}
    source_dir = os.path.dirname(os.path.dirname(parquet_files[0]))
    source_path = os.path.join(WORK, "mounted-source-repacked.zip")
    with zipfile.ZipFile(source_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in ("clean/vn1_long.parquet", "mo_hinh/trong_so_tron.json", "mo_hinh/thong_tin_mo_hinh.json"):
            archive.write(os.path.join(source_dir, relative), relative)
baseline_files = glob.glob(INPUT + "/**/baseline_tron_nhom/du_bao/o66.npz", recursive=True)
assert len(baseline_files) == 1, baseline_files
baseline_dir = os.path.dirname(baseline_files[0])
assert len(glob.glob(os.path.join(baseline_dir, "o*.npz"))) == 57
scripts = [p for p in glob.glob(INPUT + "/**/*vn1-top-client-followup-code*", recursive=True) if os.path.isdir(p)]
assert len(scripts) == 1, scripts
script = os.path.join(scripts[0], "top_client_followup.py")
assert os.path.isfile(script), script
helper = os.path.join(scripts[0], "top_contributor_calibration.py")
assert os.path.isfile(helper), helper
os.environ["VN1_FOLLOWUP_SOURCE"] = source_path
os.environ["VN1_FOLLOWUP_BASELINE"] = baseline_dir
os.environ["VN1_FOLLOWUP_OUT"] = "/kaggle/working/top_client_followup"
os.environ["VN1_FOLLOWUP_HELPER"] = helper
runpy.run_path(script, run_name="__main__")
