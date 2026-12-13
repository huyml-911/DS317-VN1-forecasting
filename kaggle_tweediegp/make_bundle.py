"""Build the Kaggle input bundle of the Quyen TweedieGP VN1 run.

Run from the project root:  .venv/Scripts/python.exe -I kaggle_tweediegp/make_bundle.py
The bundle holds compact sales/raw-price arrays (weeks 0..169), the V2 history-start index, the old-protocol subset
manifest, the pinned upstream TweedieGP package sources, the row module, and the runner. No scores or labels beyond the raw arrays.
"""
import csv
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle_tweediegp" / "dataset" / "tweediegp_source.zip"
N_WEEKS = 170
OLD_PROTOCOLS = {"old_validation", "old_test"}


def wide(name: str):
    df = pd.read_csv(ROOT / "raw" / name)
    ids = (df["Client"].astype(str) + "_" + df["Warehouse"].astype(str) + "_" + df["Product"].astype(str)).to_numpy()
    weeks = list(df.columns[3:])
    assert len(weeks) == N_WEEKS and weeks[0] == "2020-07-06", (len(weeks), weeks[0])
    return ids, weeks, df.iloc[:, 3:].to_numpy()


ids, weeks, sales = wide("Phase 0 - Sales.csv")
pids, pweeks, price = wide("Phase 0 - Price.csv")
assert (ids == pids).all() and weeks == pweeks and len(set(ids)) == len(ids)
sales = np.nan_to_num(sales.astype(float), nan=0.0)
assert (sales >= 0).all()

# V2 history start: read only the id and start columns of the long table.
hs = pd.read_parquet(ROOT / "clean" / "vn1_long.parquet", columns=["unique_id", "history_start_week"]).drop_duplicates("unique_id")
hs = hs.set_index("unique_id")["history_start_week"]
week_ts = pd.DatetimeIndex(weeks)
start = np.zeros(len(ids), dtype=np.int32)
missing = 0
for i, uid in enumerate(ids):
    if uid in hs.index:
        start[i] = int(week_ts.searchsorted(pd.Timestamp(hs[uid])))
    else:
        missing += 1  # series absent from the long table: V2 treats the whole history as usable
print("series", len(ids), "without history_start", missing)

manifest = pd.read_csv(ROOT / "results" / "quyen_tweediegp_subset" / "t2_eligible_by_origin.csv")
manifest = manifest[manifest["protocol"].isin(OLD_PROTOCOLS)]
assert set(manifest["unique_id"]) <= set(ids)
print(manifest.groupby(["protocol", "origin_index"]).size().to_string())

buf = io.BytesIO()
np.savez_compressed(buf, ids=ids.astype(str), weeks=np.array(weeks), sales=sales.astype(np.int32),
                    price_raw=price.astype(float), history_start=start)
mbuf = io.StringIO()
manifest[["protocol", "origin_index", "origin_date", "unique_id"]].to_csv(mbuf, index=False)

OUT.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("data/vn1_arrays.npz", buf.getvalue())
    z.writestr("data/subset_old.csv", mbuf.getvalue())
    for p in sorted((ROOT / "third_party" / "TweedieGP" / "src" / "tweediegp").glob("*.py")):
        z.write(p, f"third_party/TweedieGP/src/tweediegp/{p.name}")
    z.write(ROOT / "third_party" / "TweedieGP" / "LICENSE", "third_party/TweedieGP/LICENSE")
    z.write(ROOT / "scripts" / "tweediegp_vn1_rows.py", "scripts/tweediegp_vn1_rows.py")
    for name in ("runner_core.py", "assemble.py"):
        z.write(ROOT / "kaggle_tweediegp" / "runner" / name, f"runner/{name}")
print("wrote", OUT, OUT.stat().st_size)
