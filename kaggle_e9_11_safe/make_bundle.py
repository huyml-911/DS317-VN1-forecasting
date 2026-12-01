"""Build and verify an E9.11 bundle bounded to 2022-12-26."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle_e9_11_safe" / "dataset"
SOURCE_ZIP = ROOT / "kaggle_final_baseline" / "dataset" / "bundle.zip"
FORECAST_DIR = ROOT / "kaggle_final_baseline" / "pulled" / "baseline_tron_nhom" / "du_bao"
CUTOFF = pd.Timestamp("2022-12-26")
ORIGINS = (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102,
           104, 105, 107, 109, 111, 113, 115, 117)
CODE_FILES = (
    "scripts/06_forecast.py",
    "scripts/07_forecast_v2.py",
    "scripts/14_luu_mo_hinh.py",
    "thu_nghiem_toi_uu/b1_thanh_phan.py",
    "mo_hinh/trong_so_tron.json",
    "mo_hinh/thong_tin_mo_hinh.json",
)


def _npy_bytes(value: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, value)
    return buffer.getvalue()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    clean = ROOT / "clean" / "vn1_long.parquet"
    bounded = pq.read_table(clean, filters=[("week", "<=", CUTOFF)]).to_pandas()
    assert bounded["week"].max() == CUTOFF, bounded["week"].max()
    assert (bounded["week"] <= CUTOFF).all()
    assert len(ORIGINS) == 28 and max(ORIGINS) + 12 == 129

    parquet_buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(bounded, preserve_index=False), parquet_buffer, compression="zstd")
    parquet_bytes = parquet_buffer.getvalue()
    week_check = pq.read_table(pa.BufferReader(parquet_bytes), columns=["week"])["week"].to_pandas()
    assert week_check.max() == CUTOFF and (week_check <= CUTOFF).all()

    all_ids = np.sort(pq.read_table(clean, columns=["unique_id"]).column("unique_id").unique().to_numpy(zero_copy_only=False))
    safe_ids = np.sort(bounded["unique_id"].unique())
    keep = np.searchsorted(all_ids, safe_ids)
    assert np.array_equal(all_ids[keep], safe_ids)

    destination = OUT / "e9_11_safe_source.zip"
    with zipfile.ZipFile(SOURCE_ZIP) as source, zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in CODE_FILES:
            bundle.writestr(name, source.read(name))
        bundle.writestr("clean/vn1_long.parquet", parquet_bytes)
        bundle.writestr("meta/keep_idx.npy", _npy_bytes(keep))
        for origin in ORIGINS:
            with np.load(FORECAST_DIR / f"o{origin}.npz") as saved:
                chronos = saved["chronos2"][keep].astype(np.float32)
            assert chronos.shape == (len(safe_ids), 13), (origin, chronos.shape)
            bundle.writestr(f"c2/o{origin}.npy", _npy_bytes(chronos))
        bundle.writestr("scripts/e9_1_fresh_rows.py", (ROOT / "scripts" / "e9_1_fresh_rows.py").read_bytes())
        bundle.writestr("scripts/e9_11_fresh_rows_extension.py", (ROOT / "scripts" / "e9_11_fresh_rows_extension.py").read_bytes())
        bundle.writestr("scripts/e9_11_safe_2022.py", (ROOT / "scripts" / "e9_11_safe_2022.py").read_bytes())

    with zipfile.ZipFile(destination) as bundle:
        names = set(bundle.namelist())
        assert "c2/o118.npy" not in names and all(f"c2/o{o}.npy" in names for o in ORIGINS)
        assert not any(name.endswith("meta.npz") or "du_bao/" in name or "results.json" in name for name in names)
        assert "clean/vn1_long.parquet" in names
        verify = pq.read_table(pa.BufferReader(bundle.read("clean/vn1_long.parquet")), columns=["week"])["week"].to_pandas()
        assert verify.max() == CUTOFF and (verify <= CUTOFF).all()
    metadata = {"title": "VN1 E9.11 Safe 2022 Source", "id": "quyenuit24/vn1-e9-11-safe-2022-source",
                "licenses": [{"name": "other"}], "isPrivate": True}
    (OUT / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Verified safe bundle: {destination.name}; cutoff={CUTOFF.date()}; origins={len(ORIGINS)} (66..117); no origin 118")


if __name__ == "__main__":
    main()
