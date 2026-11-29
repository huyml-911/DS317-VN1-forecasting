"""Build the E8.1 Kaggle input bundle with train-side data only (target weeks <= 130, 2023-01-02).

Run from the project root:  .venv/Scripts/python.exe -I kaggle_e8_1/make_bundle.py
The bundle is the E7.1 bundle (bounded long table, demo-package code, Chronos-2 arrays of the 29 selection origins)
with the E8.1 script added. No confirmation or old-test data is read.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "kaggle_e7_1" / "dataset" / "e7_1_source.zip"
OUT = ROOT / "kaggle_e8_1" / "dataset" / "e8_1_source.zip"


def main():
    with zipfile.ZipFile(SRC) as src, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as dst:
        for name in src.namelist():
            if name != "scripts/e7_1_event_flag.py":
                dst.writestr(name, src.read(name))
        dst.write(ROOT / "scripts" / "e7_1_event_flag.py", "scripts/e7_1_event_flag.py")   # helpers reused by E8.1
        dst.write(ROOT / "scripts" / "e8_1_momentum.py", "scripts/e8_1_momentum.py")
    print("wrote", OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
