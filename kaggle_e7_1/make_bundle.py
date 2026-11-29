"""Build the E7.1 Kaggle input bundle with train-side data only (target weeks <= 130, 2023-01-02).

Run from the project root:  .venv/Scripts/python.exe -I kaggle_e7_1/make_bundle.py
Leakage guard: the long table is read with a week filter, so no row after 2023-01-02 is ever materialised.
Only the 29 selection-origin forecast files of the final group blend are opened, and only the Chronos-2 array
is copied from them (subset to the series that exist in the bounded table).
"""
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle_e7_1" / "dataset"
SRC_ZIP = ROOT / "kaggle_final_baseline" / "dataset" / "bundle.zip"
DU_BAO = ROOT / "kaggle_final_baseline" / "pulled" / "baseline_tron_nhom" / "du_bao"
CUTOFF = pd.Timestamp("2023-01-02")
SELECTION = [66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107,
             109, 111, 113, 115, 117, 118]
assert len(SELECTION) == 29
CODE = ["scripts/06_forecast.py", "scripts/07_forecast_v2.py", "scripts/14_luu_mo_hinh.py",
        "thu_nghiem_toi_uu/b1_thanh_phan.py", "mo_hinh/trong_so_tron.json", "mo_hinh/thong_tin_mo_hinh.json"]


def main():
    long = pq.read_table(ROOT / "clean" / "vn1_long.parquet", filters=[("week", "<=", CUTOFF)]).to_pandas()
    assert long["week"].max() == CUTOFF
    ids_all = np.sort(pq.read_table(ROOT / "clean" / "vn1_long.parquet", columns=["unique_id"])
                      .column("unique_id").unique().to_numpy(zero_copy_only=False))
    ids_cut = np.sort(long["unique_id"].unique())
    keep = np.searchsorted(ids_all, ids_cut)
    assert np.array_equal(ids_all[keep], ids_cut) and len(ids_all) == 15053
    print(f"bounded rows {len(long):,}; series {len(ids_cut)} of {len(ids_all)}")
    pq_path = OUT / "vn1_long_bounded.parquet"
    long.to_parquet(pq_path, index=False)
    zip_path = OUT / "e7_1_source.zip"
    with zipfile.ZipFile(SRC_ZIP) as src, zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as dst:
        for name in CODE:
            dst.writestr(name, src.read(name))
        dst.write(pq_path, "clean/vn1_long.parquet")
        dst.write(ROOT / "scripts" / "e7_1_event_flag.py", "scripts/e7_1_event_flag.py")
        dst.writestr("meta/keep_idx.npy", _npy(keep))
        for o in SELECTION:
            with np.load(DU_BAO / f"o{o}.npz") as z:
                dst.writestr(f"c2/o{o}.npy", _npy(z["chronos2"][keep]))
    pq_path.unlink()
    print("wrote", zip_path, zip_path.stat().st_size)


def _npy(a):
    import io
    b = io.BytesIO()
    np.save(b, a)
    return b.getvalue()


if __name__ == "__main__":
    main()
