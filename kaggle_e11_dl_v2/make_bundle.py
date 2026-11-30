"""Build the E11 Kaggle input bundle: bounded long table (weeks <= 130 only), the synchronized 06 and 07 scripts, the E11 scripts and the saved E9.1 reference forecasts.

Run from the project root:  .venv/Scripts/python.exe -I kaggle_e11_dl_v2/make_bundle.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "kaggle_e9_1" / "dataset" / "e9_1_source.zip"
E9 = ROOT / "kaggle_e9_1" / "pulled" / "e9_1"
OUT = ROOT / "kaggle_e11_dl_v2" / "dataset" / "e11_source.zip"
KEEP = ("scripts/06_forecast.py", "scripts/07_forecast_v2.py", "clean/vn1_long.parquet")
with zipfile.ZipFile(SRC) as src, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as dst:
    for name in KEEP:
        dst.writestr(src.getinfo(name), src.read(name))
    for f in ("e11_dl_v2.py", "e11_models.py", "hoc_sau_mo_hinh.py"):
        dst.write(ROOT / "scripts" / f, f"scripts/{f}")
    dst.write(E9 / "meta.npz", "e9_1_ref/meta.npz")
    dst.write(E9 / "trong_so_tron.json", "e9_1_ref/trong_so_tron.json")
    for p in sorted((E9 / "du_bao").glob("o*.npz")):
        dst.write(p, f"e9_1_ref/du_bao/{p.name}")
print("wrote", OUT, OUT.stat().st_size)
