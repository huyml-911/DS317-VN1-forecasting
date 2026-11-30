"""Build the E12-TL Kaggle input bundle: the E7.1 bounded bundle (target weeks <= 130 only) plus the E9.1 and E9.8 helper modules and the E12 script.

Run from the project root:  .venv/Scripts/python.exe -I kaggle_e12/make_bundle.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "kaggle_e7_1" / "dataset" / "e7_1_source.zip"
OUT = ROOT / "kaggle_e12" / "dataset" / "e12_source.zip"
with zipfile.ZipFile(SRC) as src, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as dst:
    for item in src.infolist():
        if item.filename == "scripts/e7_1_event_flag.py":
            continue
        dst.writestr(item, src.read(item.filename))
    for name in ("e9_1_fresh_rows.py", "e9_8_client18_branch.py", "e12_client0_trusted_label.py"):
        dst.write(ROOT / "scripts" / name, "scripts/" + name)
print("wrote", OUT, OUT.stat().st_size)
