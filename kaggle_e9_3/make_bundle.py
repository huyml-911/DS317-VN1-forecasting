"""Build the E9.3 Kaggle input bundle: the E7.1 bounded bundle (target weeks <= 130 only) with the E7.1 script replaced by the E9.3 script.

Run from the project root:  .venv/Scripts/python.exe -I kaggle_e9_3/make_bundle.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "kaggle_e7_1" / "dataset" / "e7_1_source.zip"
OUT = ROOT / "kaggle_e9_3" / "dataset" / "e9_3_source.zip"
with zipfile.ZipFile(SRC) as src, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as dst:
    for item in src.infolist():
        if item.filename == "scripts/e7_1_event_flag.py":
            continue
        dst.writestr(item, src.read(item.filename))
    dst.write(ROOT / "scripts" / "e9_3_leaf_regularization.py", "scripts/e9_3_leaf_regularization.py")
print("wrote", OUT, OUT.stat().st_size)
