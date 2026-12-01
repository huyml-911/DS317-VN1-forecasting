"""Build the Kaggle input bundle of the final old-split run.

Run from the project root:  .venv/Scripts/python.exe -I kaggle_final_old_split/make_bundle.py
The bundle holds the demo package members (data through 2024-01-01, demo scripts, published weights), the frozen scripts of this run,
and the saved Chronos-2 median forecasts of the eight old-split origins only (79, 92, 105, 118, 131, 144, 157, 170).
Only the 'chronos2' array of those eight forecast files is read; no other origin file and no other array is opened.
"""
import io
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "kaggle_final_baseline" / "dataset" / "bundle.zip"
DU_BAO = ROOT / "kaggle_final_baseline" / "pulled" / "baseline_tron_nhom" / "du_bao"
OUT = ROOT / "kaggle_final_old_split" / "dataset" / "final_old_split_source.zip"
ORIGINS = (79, 92, 105, 118, 131, 144, 157, 170)
DEMO = ["scripts/06_forecast.py", "scripts/07_forecast_v2.py", "thu_nghiem_toi_uu/b1_thanh_phan.py", "mo_hinh/trong_so_tron.json",
        "mo_hinh/thong_tin_mo_hinh.json", "clean/vn1_long.parquet"]
OWN = ["e9_1_fresh_rows.py", "e12_client0_trusted_label.py", "e9_8_client18_branch.py", "final_old_split_run.py"]


def npy(a):
    b = io.BytesIO()
    np.save(b, a)
    return b.getvalue()


with zipfile.ZipFile(SRC) as src, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as dst:
    for name in DEMO:
        dst.writestr(name, src.read(name))
    for name in OWN:
        dst.write(ROOT / "scripts" / name, "scripts/" + name)
    for o in ORIGINS:
        with np.load(DU_BAO / f"o{o}.npz") as z:
            dst.writestr(f"c2/o{o}.npy", npy(z["chronos2"]))
print("wrote", OUT, OUT.stat().st_size)
