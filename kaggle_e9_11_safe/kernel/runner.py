"""Kaggle CPU runner with a pre-import cutoff assertion."""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CUTOFF = pd.Timestamp("2022-12-26")
SAFE_ORIGINS = (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102,
                104, 105, 107, 109, 111, 113, 115, 117)
WORK = "/tmp/e9_11_safe_src"
OUTPUT = "/kaggle/working/safe_results.json"


def assert_bounded_parquet(path: str) -> None:
    weeks = pq.read_table(path, columns=["week"])["week"].to_pandas()
    assert weeks.max() == CUTOFF and (weeks <= CUTOFF).all(), weeks.max()


def main() -> None:
    zips = glob.glob("/kaggle/input/**/e9_11_safe_source.zip", recursive=True)
    mounted_tables = glob.glob("/kaggle/input/**/clean/vn1_long.parquet", recursive=True)
    shutil.rmtree(WORK, ignore_errors=True)
    if len(mounted_tables) == 1:
        root = str(Path(mounted_tables[0]).parent.parent)
        parquet = pq.read_table(mounted_tables[0], columns=["week"])["week"].to_pandas()
    else:
        assert len(zips) == 1 and not mounted_tables, (zips, mounted_tables)
        with zipfile.ZipFile(zips[0]) as source:
            names = set(source.namelist())
            assert "c2/o118.npy" not in names
            assert all(f"c2/o{o}.npy" in names for o in SAFE_ORIGINS)
            assert not any(name.endswith("meta.npz") or "du_bao/" in name or "results.json" in name for name in names)
            parquet = pq.read_table(pa.BufferReader(source.read("clean/vn1_long.parquet")), columns=["week"])["week"].to_pandas()
            source.extractall(WORK)
        root = WORK
    assert_bounded_parquet(os.path.join(root, "clean", "vn1_long.parquet"))
    actual_c2 = sorted(glob.glob(os.path.join(root, "c2", "o*.npy")))
    expected_c2 = sorted(os.path.join(root, "c2", f"o{o}.npy") for o in SAFE_ORIGINS)
    assert actual_c2 == expected_c2, actual_c2
    assert len(SAFE_ORIGINS) == 28 and max(SAFE_ORIGINS) + 12 == 129
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "scikit-learn==1.8.0", "pyarrow"], check=True)
    import sklearn
    assert sklearn.__version__ == "1.8.0", sklearn.__version__
    subprocess.run([sys.executable, os.path.join(root, "scripts", "e9_11_safe_2022.py"), root, OUTPUT], check=True)


if __name__ == "__main__":
    main()
