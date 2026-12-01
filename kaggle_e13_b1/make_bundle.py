"""Build the E13 pair B1 Kaggle input bundle, the kernel folders and the state dataset. Nothing is uploaded or pushed.

Run from the project root.
  python kaggle_e13_b1/make_bundle.py bundle
      Writes kaggle_e13_b1/dataset/e13_b1_source.zip (+ dataset-metadata.json) and three kernel folders:
        vn1-e13-b1-tune-f-gpu   fold F study (tune on origins 66 to 79)
        vn1-e13-b1-tune-r-gpu   fold R study (tune on origins 105 to 118)
        vn1-e13-b1-eval-gpu     evaluation of Before, the fold F winner and the fold R winner (needs the state dataset)
      Option --only <kernel names> renders just those kernel folders and leaves the others (and what was pushed) untouched.
      Option --resume renders the tuning kernels with their state dataset as an extra input (fold F: state, fold R: state-r) to continue a PAUSED or killed study.
  python kaggle_e13_b1/make_bundle.py state [--fold-r] --pulled <pulled output folder> [<folder> ...]
      Copies the study journals, trial tables, resume logs and best_fold_*.json of pulled tuning outputs into
      kaggle_e13_b1/state_dataset/e13_b1/ and writes its dataset-metadata.json. Used to resume a paused study and as the evaluation input.

Upload later by hand (coordinator), only after pair A has been read:
  cd kaggle_e13_b1/dataset && kaggle datasets create -p . --dir-mode zip
  kaggle kernels push -p kaggle_e13_b1/kernels/<name>
For the state dataset: cd kaggle_e13_b1/state_dataset && kaggle datasets create -p . --dir-mode zip (or `kaggle datasets version` to update).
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
OUT_ZIP = HERE / "dataset" / "e13_b1_source.zip"
STATE_DIR = HERE / "state_dataset"
SELECT = (66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117, 118)
OWNER = "quyenuit24"
DATASET_ID = f"{OWNER}/vn1-e13-b1-source-20261201"
STATE_ID = f"{OWNER}/vn1-e13-b1-state-20261201"
STATE_R_ID = f"{OWNER}/vn1-e13-b1-state-r-20261201"          # separate fold R state dataset (the combined state hits the name clash)
STATE_R_DIR = HERE / "state_dataset_r"
EVAL_STATE_ID = f"{OWNER}/vn1-e13-b1-eval-state-20261201"   # both winners (flat files, assembled by hand from the two pulled tuning outputs)
OUR_SCRIPTS = ("e9_1_fresh_rows.py", "e13_p0_probe.py", "e13_pair_a.py", "e13_pair_b1.py")
ALLOWED_PREFIX = ("scripts/", "thu_nghiem_toi_uu/", "mo_hinh/", "clean/vn1_long.parquet", "meta/keep_idx.npy", "config/")
STATE_PATTERNS = ("best_fold_*.json", "trials_fold_*.json", "tune_state_fold_*.json", "resume_log_fold_*.json", "study_fold_*.journal")


def build_zip():
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    skip = {f"scripts/{n}" for n in OUR_SCRIPTS}
    with zipfile.ZipFile(SRC) as src, zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            if item.filename in skip or item.filename.startswith("ref/"):
                continue
            dst.writestr(item, src.read(item.filename))
        for n in OUR_SCRIPTS:
            dst.write(ROOT / "scripts" / n, f"scripts/{n}")
        dst.write(HERE / "matched_config.json", "config/matched_config.json")
    # leakage audit of the bundle: only selection Chronos-2 files, only allowed folders, no week above 2023-01-02
    with zipfile.ZipFile(OUT_ZIP) as z:
        files = z.namelist()
        c2 = sorted(int(n.split("/o")[1].split(".")[0]) for n in files if n.startswith("c2/"))
        assert c2 == sorted(SELECT), c2
        bad = [n for n in files if not (n.startswith(ALLOWED_PREFIX) or n.startswith("c2/"))]
        assert not bad, bad
        df = pd.read_parquet(io.BytesIO(z.read("clean/vn1_long.parquet")), columns=["week"])
        assert pd.to_datetime(df["week"]).max() <= pd.Timestamp("2023-01-02"), "the long table holds a week above 2023-01-02"
        assert "scripts/e13_pair_b1.py" in files and "config/matched_config.json" in files
    print("wrote", OUT_ZIP, OUT_ZIP.stat().st_size, "bytes; leakage audit passed (weeks at most 2023-01-02, 29 Chronos-2 files, no ref or holdout file)")
    meta = {"title": "VN1 E13 B1 Source 20261201", "id": DATASET_ID, "licenses": [{"name": "unknown"}]}
    (HERE / "dataset" / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def render_kernel(name, stage, fold, budget_h, extra_sources):
    d = HERE / "kernels" / name
    d.mkdir(parents=True, exist_ok=True)
    text = (HERE / "runner_template.py").read_text(encoding="utf-8")
    for k, v in {"__STAGE__": stage, "__FOLD__": fold, "__DEVICE__": "cuda", "__BUDGET_H__": str(budget_h)}.items():
        text = text.replace(k, v)
    (d / "runner.py").write_text(text, encoding="utf-8")
    title = " ".join(w.upper() if w in ("gpu", "vn1", "e13", "b1", "f", "r") else w.capitalize() for w in name.split("-"))
    meta = {"id": f"{OWNER}/{name}", "title": title, "code_file": "runner.py", "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_internet": True, "machine_shape": "", "dataset_sources": [DATASET_ID, *extra_sources], "competition_sources": [],
            "kernel_sources": [], "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def cmd_bundle(a):
    build_zip()
    kdir = HERE / "kernels"
    extra = [STATE_ID] if a.resume else []                      # fold F resumes from the fold F state dataset; fold R from STATE_R_ID
    plan = {"vn1-e13-b1-tune-f-gpu": ("tune", "F", extra), "vn1-e13-b1-tune-r-gpu": ("tune", "R", [STATE_R_ID] if a.resume else []), "vn1-e13-b1-eval-gpu": ("evaluate", "", [EVAL_STATE_ID])}
    if a.only:
        assert set(a.only) <= set(plan), a.only
        plan = {k: v for k, v in plan.items() if k in a.only}                    # render only these; the other kernel folders stay as pushed
    elif kdir.exists():
        shutil.rmtree(kdir)
    for name, (stage, fold, ex) in plan.items():
        render_kernel(name, stage, fold, a.budget_h, ex)
    print("kernel folders rendered: " + ", ".join(plan) + " (the evaluation kernel needs the state dataset " + EVAL_STATE_ID + ")")
    print("Nothing was uploaded or pushed.")


def cmd_state(a):
    state_dir, state_id = (STATE_R_DIR, STATE_R_ID) if a.fold_r else (STATE_DIR, STATE_ID)
    target = state_dir / "e13_b1"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    copied = []
    for d in a.pulled:
        for pattern in STATE_PATTERNS:
            for f in sorted(Path(d).rglob(pattern)):
                assert not (target / f.name).exists(), f"two pulled folders hold {f.name}"
                shutil.copy2(f, target / f.name)
                copied.append(f.name)
    meta = {"title": "VN1 E13 B1 State R 20261201" if a.fold_r else "VN1 E13 B1 State 20261201", "id": state_id, "licenses": [{"name": "unknown"}]}
    (state_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("state dataset files:", ", ".join(copied) or "none")
    print("Nothing was uploaded or pushed.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bundle")
    b.add_argument("--resume", action="store_true", help="add the state dataset to the tuning kernels (continue a PAUSED study)")
    b.add_argument("--only", nargs="+", help="render only these kernel folders and keep the others untouched (for example vn1-e13-b1-tune-f-gpu)")
    b.add_argument("--budget-h", type=float, default=8.0)
    s = sub.add_parser("state")
    s.add_argument("--pulled", nargs="+", required=True)
    s.add_argument("--fold-r", action="store_true", help="write the separate fold R state dataset (state_dataset_r, id vn1-e13-b1-state-r-20261201)")
    a = ap.parse_args()
    (cmd_bundle if a.cmd == "bundle" else cmd_state)(a)


if __name__ == "__main__":
    main()
