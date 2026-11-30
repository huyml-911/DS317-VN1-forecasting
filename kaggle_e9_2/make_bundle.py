"""Build the E9.2 Kaggle input bundle: the E7.1 bounded bundle (target weeks <= 130 only) plus the E9.1 and E9.4 helper modules and the E9.2 script.

Run from the project root:  .venv/Scripts/python.exe -I kaggle_e9_2/make_bundle.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "kaggle_e7_1" / "dataset" / "e7_1_source.zip"
OUT = ROOT / "kaggle_e9_2" / "dataset" / "e9_2_source.zip"
with zipfile.ZipFile(SRC) as src, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as dst:
    for item in src.infolist():
        if item.filename == "scripts/e7_1_event_flag.py":
            continue
        dst.writestr(item, src.read(item.filename))
    for name in ("e9_1_fresh_rows.py", "e9_4_recency_weight.py", "e9_2_hurdle.py"):
        dst.write(ROOT / "scripts" / name, "scripts/" + name)
print("wrote", OUT, OUT.stat().st_size)
