"""Build the E13 P0 Kaggle input bundle: the E7.1 bounded bundle (target weeks <= 130 only, no c2 forecasts) plus the E9.1 and E13 P0 scripts.

Run from the project root:  .venv/Scripts/python.exe -I kaggle_e13_p0/make_bundle.py
Upload (from inside the dataset folder):  cd kaggle_e13_p0/dataset && kaggle datasets create -p . --dir-mode zip
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "kaggle_e7_1" / "dataset" / "e7_1_source.zip"
OUT = ROOT / "kaggle_e13_p0" / "dataset" / "e13_p0_source.zip"
with zipfile.ZipFile(SRC) as src, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as dst:
    for item in src.infolist():
        if item.filename == "scripts/e7_1_event_flag.py" or item.filename.startswith("c2/"):
            continue
        dst.writestr(item, src.read(item.filename))
    for name in ("e9_1_fresh_rows.py", "e13_p0_probe.py"):
        dst.write(ROOT / "scripts" / name, "scripts/" + name)
print("wrote", OUT, OUT.stat().st_size)
