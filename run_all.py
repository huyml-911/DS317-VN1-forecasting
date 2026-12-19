"""Chạy lại toàn bộ pipeline VN1 bằng một lệnh và ghi nhật ký thực nghiệm.

Chạy (trong thư mục VN1/huy-forecasting/):
    python run_all.py                 # 01 -> 09 theo thứ tự
    python run_all.py --from 06       # chạy từ bước 06 trở đi
    python run_all.py --only 07       # chỉ chạy bước 07

Mỗi bước ghi một dòng vào reports/nhat_ky_thuc_nghiem.csv: thời điểm, bước, mã băm của script và dữ liệu thô,
phiên bản thư viện, thời gian chạy, mã thoát, và điểm chính nếu bước đó có results.json.
Dừng ngay khi một bước lỗi.
"""
import argparse
import csv
import datetime as dt
import glob
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.environ.get("VN1_DATA_DIR") or next((p for p in (os.path.join(ROOT, "raw"), os.path.join(ROOT, "..", "data", "raw", "vn1-forecasting")) if os.path.isdir(p)), os.path.join(ROOT, "raw"))
LOG = os.path.join(ROOT, "reports", "nhat_ky_thuc_nghiem.csv")

STEPS = [
    ("01", "scripts/01_clean.py", None),
    ("02", "scripts/02_eda.py", None),
    ("03", "scripts/03_cluster.py", None),
    ("05", "scripts/05_nha_ban_hang_0.py", None),
    ("06", "scripts/06_forecast.py", "reports/forecast/results.json"),
    ("07", "scripts/07_forecast_v2.py", "reports/forecast_v2/results.json"),
    ("08", "scripts/08_danh_gia_bo_sung.py", "reports/danh_gia_bo_sung/results.json"),
    ("09", "scripts/09_phan_tich_sai_so.py", None),
]
FIELDS = ["thoi_diem", "buoc", "script", "sha256_script", "sha256_du_lieu_tho", "python", "pandas", "numpy", "sklearn",
          "giay", "ma_thoat", "diem_chinh"]


def sha256(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()[:16]


def versions():
    out = {"python": platform.python_version()}
    for m in ("pandas", "numpy", "sklearn"):
        try:
            out[m] = __import__(m).__version__
        except ImportError:
            out[m] = "khong_co"
    return out


def key_score(path):
    """Điểm VN1 trên mốc kiểm tra của phương án chính, nếu bước có results.json."""
    if not path or not os.path.exists(os.path.join(ROOT, path)):
        return ""
    r = json.load(open(os.path.join(ROOT, path), encoding="utf-8"))
    t = r.get("test", {})
    for k in ("v2_tron_theo_nhom", "chon_tu_do"):
        if k in t and "toan_bo" in t[k]:
            s = t[k]["toan_bo"]
            if "diem_vn1" in s:
                return f"{k}: diem_vn1={s['diem_vn1']:.4f}"
            return f"{k}: wmape+|bias| gop 4 ky={s['wmape'] + abs(s['bias']):.4f}"
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="01")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    data_hash = sha256(glob.glob(os.path.join(RAW, "*.csv")))
    ver = versions()
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    new = not os.path.exists(LOG)
    for code, script, res in STEPS:
        if (args.only and code != args.only) or (not args.only and code < args.start):
            continue
        t0 = time.time()
        print(f"== bước {code}: {script}", flush=True)
        rc = subprocess.call([sys.executable, "-u", script], cwd=ROOT)
        row = {"thoi_diem": dt.datetime.now().isoformat(timespec="seconds"), "buoc": code, "script": script,
               "sha256_script": sha256([os.path.join(ROOT, script)]), "sha256_du_lieu_tho": data_hash, **ver,
               "giay": round(time.time() - t0), "ma_thoat": rc, "diem_chinh": key_score(res) if rc == 0 else ""}
        with open(LOG, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
                new = False
            w.writerow(row)
        print(f"   xong sau {row['giay']}s, mã thoát {rc} {row['diem_chinh']}", flush=True)
        if rc != 0:
            sys.exit(rc)


if __name__ == "__main__":
    main()
