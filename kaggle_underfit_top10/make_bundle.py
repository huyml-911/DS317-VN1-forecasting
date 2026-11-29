"""Build the bounded Kaggle bundle: demo-package code plus the long table cut at week index 130 (2023-01-02).

Nothing after week 130 is written to the bundle. Run from the project root:
    .venv/Scripts/python.exe -I kaggle_underfit_top10/make_bundle.py
"""
import io
import shutil
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "results" / "goi_demo_VN1.zip"
OUT = ROOT / "kaggle_underfit_top10" / "dataset"
CUTOFF = pd.Timestamp("2023-01-02")
WHEEL = "scikit_learn-1.8.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"

with zipfile.ZipFile(DEMO) as src:
    table = pq.read_table(io.BytesIO(src.read("VN1/clean/vn1_long.parquet")), filters=[("week", "<=", CUTOFF)])
    assert table.column("week").to_pandas().max() == CUTOFF
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd")
    with zipfile.ZipFile(OUT / "bundle.zip", "w", zipfile.ZIP_DEFLATED) as dst:
        dst.writestr("clean/vn1_long.parquet", buf.getvalue())
        for name in ("scripts/06_forecast.py", "scripts/07_forecast_v2.py", "thu_nghiem_toi_uu/b1_thanh_phan.py"):
            dst.writestr(name, src.read("VN1/" + name))
        dst.write(ROOT / "kaggle_underfit_top10" / "kernel" / "insample.py", "scripts/insample.py")
shutil.copy(ROOT / "kaggle_final_baseline" / "dataset" / WHEEL, OUT / WHEEL)
(OUT / "dataset-metadata.json").write_text('{\n "title": "VN1 Underfit Top10 Source 20261130",\n "id": "quyenuit24/vn1-underfit-top10-source-20261130",\n "licenses": [{"name": "unknown"}]\n}\n')
print("rows", table.num_rows, "bundle", (OUT / "bundle.zip").stat().st_size)
