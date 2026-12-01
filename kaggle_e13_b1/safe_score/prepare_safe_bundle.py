"""Build a label-bounded scorer input from allowlisted E13 B1 files only."""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SAFE_ORIGINS = (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96,
                98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117)
SEEDS = (0, 1, 2)
F_ORIGINS = (66, 68, 70, 72, 74, 76, 78, 79, 105, 107, 109, 111, 113, 115, 117)
CUTOFF = pd.Timestamp("2022-12-26")


def main() -> None:
    source_zip = ROOT / "kaggle_e13_b1/dataset/e13_b1_source.zip"
    safe_source = ROOT / "kaggle_e13_b1/safe_score/pulled/e13_b1"
    out = ROOT / "kaggle_e13_b1/safe_score/bundle"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # Read identity only across the frozen series universe; no sales or revenue columns are loaded.
    # The calendar is read separately with a physical pre-cutoff filter.
    with zipfile.ZipFile(source_zip) as zf:
        identities = pd.read_parquet(zf.open("clean/vn1_long.parquet"), columns=["unique_id", "client"])
        weeks_frame = pd.read_parquet(zf.open("clean/vn1_long.parquet"), columns=["week"],
                                      filters=[("week", "<=", CUTOFF)])
        weights = json.loads(zf.read("mo_hinh/trong_so_tron.json"))
    weeks = sorted(pd.to_datetime(weeks_frame["week"]).drop_duplicates())
    identities["unique_id"] = identities["unique_id"].astype(str)
    ids = sorted(identities["unique_id"].drop_duplicates())
    if len(weeks) != 130 or weeks[-1] != CUTOFF or len(ids) != 11326:
        raise RuntimeError(f"Source identity/calendar check failed: weeks={len(weeks)}, max={weeks[-1]}, ids={len(ids)}")
    client_by_id = identities.groupby("unique_id", sort=False)["client"].nunique(dropna=False)
    if (client_by_id != 1).any():
        raise RuntimeError("A unique_id maps to multiple clients")
    client_values = identities.drop_duplicates("unique_id").set_index("unique_id")["client"].reindex(ids).to_numpy(dtype=np.int16)
    if len(client_values) != 11326 or np.isnan(client_values).any():
        raise RuntimeError("Client vector does not align with the 11,326 sorted series IDs")
    np.savez_compressed(out / "meta.npz", client=client_values)
    (out / "trong_so_tron.json").write_text(json.dumps(weights, ensure_ascii=False, indent=2), encoding="utf-8")

    for rel in (Path("shared"), Path("variants/before"), Path("variants/R"), Path("variants/F")):
        (out / rel).mkdir(parents=True, exist_ok=True)
    expected = 0
    for origin in SAFE_ORIGINS:
        # This independently derives target dates from the 130-week pre-2023 calendar.
        start = weeks[origin]
        end = weeks[origin + 12]
        if end > CUTOFF:
            raise RuntimeError(f"Origin {origin} exceeds the registered cutoff: {end.date()}")
        for kind in ("shared",):
            src = safe_source / kind / f"o{origin}.npz"
            if not src.is_file():
                raise FileNotFoundError(src)
            shutil.copy2(src, out / kind / src.name)
            expected += 1
        variants = ("before", "R", "F") if origin in F_ORIGINS else ("before", "R")
        for variant in variants:
            for seed in SEEDS:
                src = safe_source / "variants" / variant / f"seed{seed}" / f"o{origin}.npz"
                if not src.is_file():
                    raise FileNotFoundError(src)
                dest_dir = out / "variants" / variant / f"seed{seed}"
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest_dir / src.name)
                expected += 1

    actual = sorted(int(p.stem[1:]) for p in (out / "shared").glob("o*.npz"))
    if actual != list(SAFE_ORIGINS):
        raise RuntimeError("Safe shared-origin allowlist verification failed")
    for p in out.rglob("o*.npz"):
        name = p.stem
        origin = int(name[1:])
        if origin not in SAFE_ORIGINS or origin >= 118:
            raise RuntimeError(f"Unexpected origin file in bundle: {p.relative_to(out)}")
    manifest = {
        "cutoff": CUTOFF.strftime("%Y-%m-%d"),
        "max_week": weeks[-1].strftime("%Y-%m-%d"),
        "selection_origins": list(SAFE_ORIGINS),
        "old_validation_origins": [79, 92, 105],
        "excluded_origin": 118,
        "n_series": len(ids),
        "n_calendar_weeks": len(weeks),
        "npz_count": expected,
        "source_columns_read": ["unique_id", "client"],
        "calendar_column_read": "week filtered <= 2022-12-26",
        "label_columns_read": [],
    }
    (out / "safe_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
