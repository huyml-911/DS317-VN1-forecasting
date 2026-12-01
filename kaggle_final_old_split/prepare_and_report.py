import json
import shutil
from pathlib import Path

src = Path("kaggle_final_old_split/pulled/final_old_split")
base = Path("kaggle_final_old_split/scored_variants")
if base.exists():
    shutil.rmtree(base)
for variant in ("V0", "V1", "V2"):
    dst = base / variant
    (dst / "du_bao").mkdir(parents=True)
    for name in ("meta.npz", "trong_so_tron.json", "diag.json", "leakage_tests.json", "gate.json"):
        shutil.copy2(src / name, dst / name)
    for item in (src / "du_bao").glob("*.npz"):
        shutil.copy2(item, dst / "du_bao" / item.name)
    (dst / "complete.json").write_text(json.dumps({"status": "complete", "variant": variant, "seeds": [0, 1, 2], "origins": [79, 92, 105, 118, 131, 144, 157, 170]}, indent=1))
    (dst / "variant.json").write_text(json.dumps({"variant": variant}, indent=1))

# The combined kernel stores the full V2 forecast.  The report contract stores
# only Client 0 in the V2 folder and reconstructs the other clients from V1.
import numpy as np
meta = np.load(src / "meta.npz", allow_pickle=True)
is_client0 = meta["client"] == 0
for variant in ("V1", "V2"):
    diag_path = base / variant / "diag.json"
    diag = json.loads(diag_path.read_text())
    for seed, origins in diag.items():
        for origin, row in origins.items():
            row_count = int(row["control_rows"])
            if variant == "V1":
                row["train_rows_sha1"] = "combined-job-e91-control"
                row["train_rows"] = row_count
            else:
                row["control_rows_sha1"] = "combined-job-e91-control"
                row["control_rows"] = row_count
    diag_path.write_text(json.dumps(diag, indent=1))
for item in (base / "V2" / "du_bao").glob("o*_s*.npz"):
    with np.load(item) as z:
        data = {k: z[k] for k in z.files}
    if "gbm_v2" in data:
        arr = data["gbm_v2"].copy()
        arr[~is_client0] = np.nan
        data["gbm_v2"] = arr
        np.savez_compressed(item, **data)

# Apply the registered trusted-label scoring mask to static origin inputs.
for item in (base / "V0" / "du_bao").glob("o*_static.npz"):
    with np.load(item) as z:
        data = {k: z[k] for k in z.files}
    valid = data["valid"].copy()
    origin = int(item.stem.split("_")[0][1:])
    cols = (origin + np.arange(valid.shape[1])) < 112
    valid[np.ix_(is_client0, cols)] = False
    data["valid"] = valid
    for variant in ("V0", "V1", "V2"):
        np.savez_compressed(base / variant / "du_bao" / item.name, **data)
