"""Build the paper-scope VN1 S3 seed-0 forecast CSVs from pulled kernel outputs and verify full coverage.

  python kaggle_tweediegp/assemble_seed0.py --pulled kaggle_tweediegp/pulled_paper_scope --out results/quyen_tweediegp_paper_scope/vn1_s3_seed0

Collects every S3_o<origin>_s0_c<chunk>.npz under --pulled (any depth, from the 5 original kernels s3-s{0..4}of8 and the 3 new
kernels s3-s{5,6,7}of8-seed0), ignores other seeds, merges them into one ckpt folder, runs the shared assemble() for seed 0 only
and checks: 8 files S3_TweedieGP_{2022Q1..2023Q4}_0.csv, 73,183 series-origin pairs x 13 weeks = 951,379 rows, no duplicate
(id, origin, week), no NaN/inf yhat. Forecasts only; nothing is scored here.
"""
import argparse
import csv
import json
import math
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "kaggle_tweediegp" / "dataset" / "tweediegp_source.zip"
ORIGINS = [79, 92, 105, 118, 131, 144, 157, 170]
EXPECT_PAIRS, H = 73183, 13


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pulled", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source-zip", type=Path, default=ZIP)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src"
        with zipfile.ZipFile(a.source_zip) as z:
            z.extractall(src)
        sys.path.insert(0, str(src / "runner"))
        import assemble as asm  # noqa: E402
        ck = a.out / "ckpt"
        ck.mkdir(parents=True, exist_ok=True)
        n = 0
        for f in a.pulled.rglob("S3_o*_s0_c*.npz"):
            if ".tmp" in f.name or f.parent.name != "ckpt":
                continue
            dst = ck / f.name
            if not dst.exists():
                shutil.copy(f, dst); n += 1
        print(f"collected {n} new seed-0 checkpoints; total {len(list(ck.glob('*.npz')))}")
        written, incomplete = asm.assemble(str(src), str(ck), str(a.out), ["S3"], [0], ORIGINS)
    for line in incomplete:
        print("INCOMPLETE", line)
    names = sorted(Path(p).name for p in written)
    rows, keys = 0, set()
    for p in written:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                y = float(r["yhat"])
                assert math.isfinite(y), (p, r)
                keys.add((r["id"], r["origin"], r["week"])); rows += 1
    ok = (not incomplete and len(written) == 8 and rows == EXPECT_PAIRS * H and len(keys) == rows)
    rep = {"files": names, "rows": rows, "expected_rows": EXPECT_PAIRS * H, "unique_keys": len(keys), "complete": bool(ok)}
    (a.out / "coverage_seed0.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
