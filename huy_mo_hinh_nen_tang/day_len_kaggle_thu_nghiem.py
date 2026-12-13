"""Đẩy notebook huy_thu_nghiem.ipynb lên Kaggle, chạy trên GPU, chờ xong rồi tải kết quả về."""
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK = "huy_thu_nghiem.ipynb"
SLUG = "vn1-huy-nen-tang-thu-nghiem"
TITLE = "VN1 Huy nen tang thu nghiem"
DATASET = "santoshkumarpuvvada/vn1-forecasting-competition-data-set"


def kaggle(*args):
    cmd = [sys.executable, "-m", "kaggle", *args]
    print(">", " ".join(cmd[2:]), flush=True)
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def main():
    cfg = os.path.join(os.environ.get("KAGGLE_CONFIG_DIR", os.path.expanduser("~/.kaggle")), "kaggle.json")
    user = os.environ.get("KAGGLE_USERNAME") or json.load(open(cfg))["username"]
    kid = f"{user}/{SLUG}"
    push_dir = os.path.join(HERE, "_kaggle_push_thu_nghiem")
    shutil.rmtree(push_dir, ignore_errors=True)
    os.makedirs(push_dir)
    shutil.copy(os.path.join(HERE, NOTEBOOK), push_dir)
    meta = {"id": kid, "title": TITLE, "code_file": NOTEBOOK, "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": [DATASET], "competition_sources": [],
            "kernel_sources": [], "model_sources": []}
    json.dump(meta, open(os.path.join(push_dir, "kernel-metadata.json"), "w"), indent=1)
    r = kaggle("kernels", "push", "-p", push_dir)
    print(r.stdout, r.stderr)
    if r.returncode != 0 or "error" in (r.stdout + r.stderr).lower():
        sys.exit("Push failed")
    print(f"Pushed: https://www.kaggle.com/code/{kid}")
    while True:
        time.sleep(120)
        s = kaggle("kernels", "status", kid)
        line = (s.stdout + s.stderr).strip()
        print(time.strftime("%H:%M"), line, flush=True)
        low = line.lower()
        if "complete" in low or "error" in low or "cancel" in low:
            break
    out = os.path.join(HERE, "ket_qua_kaggle_thu_nghiem")
    os.makedirs(out, exist_ok=True)
    r = kaggle("kernels", "output", kid, "-p", out)
    print(r.stdout[-2000:], r.stderr[-2000:])
    print("Output:", out)


if __name__ == "__main__":
    main()
