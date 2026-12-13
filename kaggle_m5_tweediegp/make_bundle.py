"""Build the Kaggle input bundle of the M5 TweedieGP reproduction (project root: python kaggle_m5_tweediegp/make_bundle.py).

Holds the M5 data.csv, the pinned upstream sources (unmodified), the sharded runner and the Kaggle driver.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle_m5_tweediegp" / "dataset" / "m5_tweediegp_source.zip"
UP = ROOT / "third_party" / "TweedieGP"

OUT.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    z.write(UP / "data" / "M5" / "data.csv", "third_party/TweedieGP/data/M5/data.csv")
    for sub in ("tweediegp", "utils"):
        for p in sorted((UP / "src" / sub).glob("*.py")):
            z.write(p, f"third_party/TweedieGP/src/{sub}/{p.name}")
    z.write(UP / "LICENSE", "third_party/TweedieGP/LICENSE")
    z.write(ROOT / "scripts" / "m5_tweediegp_sharded_run.py", "scripts/m5_tweediegp_sharded_run.py")
    for name in ("runner_core.py",):
        z.write(ROOT / "kaggle_m5_tweediegp" / "runner" / name, f"runner/{name}")
    z.write(ROOT / "kaggle_m5_tweediegp" / "plan.py", "runner/plan.py")
print("wrote", OUT, OUT.stat().st_size)
