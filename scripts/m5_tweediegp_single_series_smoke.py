"""Run the unmodified upstream TweedieGP CLI on single M5 rows in scratch folders.

Usage: python scripts/m5_tweediegp_single_series_smoke.py <series_index> [extra upstream CLI args...]
Only the row selection and the working directory are ours; main.py is called as-is.
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party" / "TweedieGP"
SOURCE = UPSTREAM / "data" / "M5" / "data.csv"
PY = ROOT / ".venv-m5-311" / "Scripts" / "python.exe"


def main():
    idx = int(sys.argv[1])
    extra = sys.argv[2:]
    tag = "_".join(a.strip("-") for a in extra) or "stock"
    scratch = ROOT / ".m5-reproduction" / f"smoke_s{idx}_{tag}"
    if scratch.exists():
        shutil.rmtree(scratch)
    (scratch / "data" / "M5").mkdir(parents=True)
    with SOURCE.open("rb") as src:
        header = src.readline()
        for _ in range(idx):
            src.readline()
        row = src.readline()
    (scratch / "data" / "M5" / "data.csv").write_bytes(header + row)
    cmd = [str(PY), str(UPSTREAM / "src" / "tweediegp" / "main.py"), "-log",
           "--dataset_name", "M5", "--likelihood", "tweedie",
           "--scaling", "median-demand", *extra]
    print("CMD", cmd, flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=scratch, capture_output=True, text=True, timeout=900)
    print("exit", r.returncode, "seconds", round(time.time() - t0, 2))
    print(r.stdout[-1500:])
    print(r.stderr[-1500:])
    for log in scratch.glob("trained_models/*/log.txt"):
        print("---- author log tail ----")
        print(log.read_text()[-1500:])
    import numpy as np
    for npy in sorted(scratch.glob("trained_models/*/forecasts/*.npy")):
        a = np.load(npy)
        print(npy.name, a.shape, "finite", int(np.isfinite(a).sum()), "/", a.size)


if __name__ == "__main__":
    main()
