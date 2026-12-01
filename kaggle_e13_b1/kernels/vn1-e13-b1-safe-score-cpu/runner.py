"""Run the bounded E13 B1 paired scorer on Kaggle CPU."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

TEMP = Path("/kaggle/temp") if Path("/kaggle/temp").is_dir() else Path("/tmp")
WORK = TEMP / "e13_b1_safe"
OUTPUT = Path("/kaggle/working/safe_results.json")
CUTOFF = "2022-12-26"

input_root = Path("/kaggle/input")
manifest_candidates = list(input_root.rglob("safe_manifest.json"))
print("Mounted input roots:", [str(path) for path in input_root.iterdir()], flush=True)
assert len(manifest_candidates) == 1, f"Expected one bounded input manifest, found {manifest_candidates}"
INPUT = manifest_candidates[0].parent
manifest_path = INPUT / "safe_manifest.json"
assert manifest_path.is_file(), f"Safe manifest missing: {manifest_path}"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
assert manifest["cutoff"] == manifest["max_week"] == CUTOFF
assert manifest["selection_origins"][-1] == 117
assert manifest["excluded_origin"] == 118
assert manifest["label_columns_read"] == []

# Kaggle datasets are mounted as extracted folders. Copy only the bounded package.
WORK.mkdir(parents=True, exist_ok=True)
for name in ("meta.npz", "trong_so_tron.json", "safe_manifest.json", "shared", "variants"):
    source = INPUT / name
    assert source.exists(), f"Required safe input is missing: {source}"
    destination = WORK / name
    if source.is_dir():
        import shutil
        shutil.copytree(source, destination, dirs_exist_ok=True)
    else:
        import shutil
        shutil.copy2(source, destination)

with np.load(WORK / "meta.npz", allow_pickle=False) as meta:
    assert meta.files == ["client"]
    assert meta["client"].shape == (11326,)

for path in WORK.rglob("o*.npz"):
    origin = int(path.stem[1:])
    assert 66 <= origin <= 117, f"Forbidden origin in safe package: {path.name}"

sys.path.insert(0, str(INPUT))
from score_e13_b1_safe import score_job, markdown_report

result = score_job(WORK)
assert result["scope"]["target_date_max"] == CUTOFF
OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
(Path("/kaggle/working/safe_results.md")).write_text(markdown_report(result), encoding="utf-8")
print(f"Safe scoring complete: {result['status']}; selection 28/29; old validation 3/4; cutoff {CUTOFF}", flush=True)
