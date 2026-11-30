"""Build the E9.1-S Kaggle input bundle: the E9.1 bounded bundle (target weeks <= 130 only) plus the seed script and two seed-0 reference forecasts.

Run from the project root:  .venv/Scripts/python.exe -I kaggle_e9_1_seeds/make_bundle.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "kaggle_e9_1" / "dataset" / "e9_1_source.zip"
OUT = ROOT / "kaggle_e9_1_seeds" / "dataset" / "e9_1_seeds_source.zip"
with zipfile.ZipFile(SRC) as src, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as dst:
    for item in src.infolist():
        if item.filename == "scripts/e9_1_fresh_rows.py":
            continue
        dst.writestr(item, src.read(item.filename))
    dst.write(ROOT / "scripts" / "e9_1_fresh_rows.py", "scripts/e9_1_fresh_rows.py")
    dst.write(ROOT / "scripts" / "e9_1_seed_robustness.py", "scripts/e9_1_seed_robustness.py")
    for o in (66, 79):          # seed 0 reference forecasts of E9.1 (selection origins only)
        dst.write(ROOT / "kaggle_e9_1" / "pulled" / "e9_1" / "du_bao" / f"o{o}.npz", f"ref/o{o}.npz")
print("wrote", OUT, OUT.stat().st_size)
