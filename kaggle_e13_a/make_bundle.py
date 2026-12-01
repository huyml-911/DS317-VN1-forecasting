"""Build the E13 pair A Kaggle input bundle and the kernel folders for the chosen layout. Nothing is uploaded or pushed.

Run from the project root, for example:
  python kaggle_e13_a/make_bundle.py --engines both --seeds all --reuse-rows off
Switches (set from the P0 results, see section 7 of reports/2026-12-01_e13_pair_a.md):
  --engines both   XGBoost and the sklearn control in the same GPU kernel
  --engines split  XGBoost in a GPU kernel, the sklearn control in a CPU kernel
  --seeds all      one kernel (per engine group) with seeds 0, 1, 2
  --seeds one      one kernel per seed
  --reuse-rows on|off   origin-major loop with row reuse while the 1.2M-row cap does not bind
Output: kaggle_e13_a/dataset/e13_a_source.zip (+ dataset-metadata.json) and kaggle_e13_a/kernels/<name>/{runner.py,kernel-metadata.json}.
Upload later by hand (coordinator): cd kaggle_e13_a/dataset && kaggle datasets create -p . --dir-mode zip
and, for every kernel folder: kaggle kernels push -p kaggle_e13_a/kernels/<name>
"""
import argparse
import io
import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SRC = ROOT / "kaggle_e9_1" / "dataset" / "e9_1_source.zip"
REF = ROOT / "kaggle_e9_1" / "pulled" / "e9_1" / "du_bao"
OUT_ZIP = HERE / "dataset" / "e13_a_source.zip"
SELECT = (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117, 118)
OWNER = "quyenuit24"
DATASET_ID = f"{OWNER}/vn1-e13-a-source-20261201"
OUR_SCRIPTS = ("e9_1_fresh_rows.py", "e13_p0_probe.py", "e13_pair_a.py")
ALLOWED_PREFIX = ("scripts/", "thu_nghiem_toi_uu/", "mo_hinh/", "clean/vn1_long.parquet", "meta/keep_idx.npy", "ref/")


def build_zip():
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    skip = {f"scripts/{n}" for n in OUR_SCRIPTS}
    with zipfile.ZipFile(SRC) as src, zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            if item.filename in skip:
                continue
            dst.writestr(item, src.read(item.filename))
        for n in OUR_SCRIPTS:
            dst.write(ROOT / "scripts" / n, f"scripts/{n}")
        for o in (66, 79):          # seed 0 E9.1 reference forecasts (selection origins only)
            dst.write(REF / f"o{o}.npz", f"ref/o{o}.npz")
    # leakage audit of the bundle: only selection Chronos-2 files, only allowed folders, no week above 2023-01-02
    with zipfile.ZipFile(OUT_ZIP) as z:
        files = z.namelist()
        c2 = sorted(int(n.split("/o")[1].split(".")[0]) for n in files if n.startswith("c2/"))
        assert c2 == sorted(SELECT), c2
        bad = [n for n in files if not (n.startswith(ALLOWED_PREFIX) or n.startswith("c2/"))]
        assert not bad, bad
        df = pd.read_parquet(io.BytesIO(z.read("clean/vn1_long.parquet")), columns=["week"])
        assert pd.to_datetime(df["week"]).max() <= pd.Timestamp("2023-01-02"), "the long table holds a week above 2023-01-02"
        assert "scripts/e13_pair_a.py" in files
    print("wrote", OUT_ZIP, OUT_ZIP.stat().st_size, "bytes; leakage audit passed (weeks at most 2023-01-02, 29 Chronos-2 files)")
    meta = {"title": "VN1 E13 A Source 20261201", "id": DATASET_ID, "licenses": [{"name": "unknown"}]}
    (HERE / "dataset" / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def render_kernel(name, engines, seeds, reuse, gpu):
    d = HERE / "kernels" / name
    d.mkdir(parents=True, exist_ok=True)
    text = (HERE / "runner_template.py").read_text(encoding="utf-8")
    for k, v in {"__ENGINES__": repr(list(engines)), "__SEEDS__": repr(list(seeds)), "__REUSE__": reuse, "__DEVICE__": "cuda" if gpu else "cpu"}.items():
        text = text.replace(k, v)
    (d / "runner.py").write_text(text, encoding="utf-8")
    title = " ".join(w.upper() if (w in ("gpu", "cpu", "vn1", "e13") or len(w) <= 2 and w not in ("a",)) else w.capitalize() for w in name.split("-"))
    meta = {"id": f"{OWNER}/{name}", "title": title, "code_file": "runner.py", "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": gpu, "enable_internet": True, "machine_shape": "", "dataset_sources": [DATASET_ID], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", choices=["both", "split"], required=True)
    ap.add_argument("--seeds", choices=["all", "one"], required=True)
    ap.add_argument("--reuse-rows", choices=["on", "off"], required=True)
    a = ap.parse_args()
    build_zip()
    kdir = HERE / "kernels"
    if kdir.exists():
        shutil.rmtree(kdir)
    groups = [("all", (0, 1, 2))] if a.seeds == "all" else [(f"s{s}", (s,)) for s in (0, 1, 2)]
    made = []
    for tag, seeds in groups:
        if a.engines == "both":
            made.append(render_kernel(f"vn1-e13-a-both-{tag}-gpu", ["xgb", "sklearn"], seeds, a.reuse_rows, True))
        else:
            made.append(render_kernel(f"vn1-e13-a-xgb-{tag}-gpu", ["xgb"], seeds, a.reuse_rows, True))
            made.append(render_kernel(f"vn1-e13-a-sk-{tag}-cpu", ["sklearn"], seeds, a.reuse_rows, False))
    print("kernel folders:", ", ".join(made))
    print("Nothing was uploaded or pushed.")


if __name__ == "__main__":
    main()
