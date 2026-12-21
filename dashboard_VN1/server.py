# -*- coding: utf-8 -*-
"""Máy chủ của dashboard VN1 (chỉ dùng thư viện chuẩn + pandas). Chỉ nghe trên 127.0.0.1.

Chạy:  python server.py [--cong 8600] [--vn1 <thư mục VN1 có scripts/15_du_bao_demo.py, mo_hinh/, bi_giam_sat/du_lieu>]
Mở:    http://127.0.0.1:8600

API
  GET  /api/trang_thai          nguồn dữ liệu, có chạy được mô hình không, tiến trình đang chạy
  GET  /api/chuoi?ma=<mã chuỗi> lịch sử doanh thu và dự báo của một chuỗi (xem chi tiết theo yêu cầu)
  POST /api/chay                chạy luồng dự báo của nhóm (scripts/15_du_bao_demo.py) rồi chuẩn bị lại dữ liệu dashboard
  POST /api/tai_len             tải lên 5 tệp CSV gốc (multipart), sao lưu raw/ cũ, rồi chạy như /api/chay
"""
import argparse
import email.parser
import email.policy
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

GOC = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(GOC, "web")
TEP_GOC = ["Phase 0 - Sales.csv", "Phase 0 - Price.csv", "Phase 1 - Sales.csv", "Phase 1 - Price.csv", "Phase 2 - Sales.csv"]
GIOI_HAN_TAI = 300 * 1024 * 1024

ap = argparse.ArgumentParser()
ap.add_argument("--cong", type=int, default=8600)
ap.add_argument("--vn1", default=os.environ.get("VN1_DIR"))
ARGS = ap.parse_args()

sys.path.insert(0, GOC)
import chuan_bi_du_lieu as cb  # noqa: E402

TIEN_TRINH = {"dang_chay": False, "dong": [], "ket_qua": None, "loi": None, "bat_dau": None}
KHOA = threading.Lock()
BO_NHO = {}


def thu_muc_vn1():
    for v in ([ARGS.vn1] if ARGS.vn1 else []) + cb.UNG_VIEN_VN1:
        if v and os.path.exists(os.path.join(v, "scripts", "15_du_bao_demo.py")) and os.path.isdir(os.path.join(v, "mo_hinh")) \
                and any(f.startswith("gbm_") for f in os.listdir(os.path.join(v, "mo_hinh"))):
            return v
    return None


def trang_thai():
    try:
        dl, nguon, vn1 = cb.tim_gold(ARGS.vn1)
    except SystemExit:
        dl, nguon, vn1 = None, None, None
    v = thu_muc_vn1()
    return {"nguon": nguon, "thu_muc_gold": dl, "vn1_chay_duoc": v, "tep_goc": TEP_GOC,
            "tien_trinh": {k: TIEN_TRINH[k] for k in ("dang_chay", "ket_qua", "loi", "bat_dau")} | {"dong": TIEN_TRINH["dong"][-40:]}}


def ghi_dong(s):
    s = s.rstrip()
    if s:
        TIEN_TRINH["dong"].append(s)


def chay_lenh(lenh, cwd):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    p = subprocess.Popen(lenh, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace")
    for line in p.stdout:
        ghi_dong(line)
    return p.wait()


def python_goi(vn1):
    """Python dùng để chạy gói: môi trường ảo riêng của gói (scikit-learn 1.8.0) nếu có, rồi VN1_PYTHON, rồi Python hiện tại."""
    for p in (os.path.join(vn1, ".venv", "Scripts", "python.exe"), os.path.join(vn1, ".venv", "bin", "python"), os.environ.get("VN1_PYTHON")):
        if p and os.path.exists(p):
            return p
    return sys.executable


def luong_chay(vn1):
    t0 = time.time()
    try:
        py = python_goi(vn1)
        ghi_dong(f"[dashboard] Chạy luồng dự báo của nhóm: {os.path.join(vn1, 'scripts', '15_du_bao_demo.py')} (Python: {py})")
        if chay_lenh([py, os.path.join("scripts", "15_du_bao_demo.py")], vn1):
            raise RuntimeError("15_du_bao_demo.py báo lỗi (xem nhật ký)")
        ghi_dong("[dashboard] Chuẩn bị lại dữ liệu cho dashboard")
        if chay_lenh([sys.executable, os.path.join(GOC, "chuan_bi_du_lieu.py"), "--vn1", vn1], GOC):
            raise RuntimeError("chuan_bi_du_lieu.py báo lỗi")
        BO_NHO.clear()
        TIEN_TRINH["ket_qua"] = f"Xong sau {time.time() - t0:.0f} giây"
        ghi_dong(f"[dashboard] {TIEN_TRINH['ket_qua']}")
    except Exception as e:  # noqa: BLE001
        TIEN_TRINH["loi"] = str(e)
        ghi_dong(f"[dashboard] LỖI: {e}")
    finally:
        TIEN_TRINH["dang_chay"] = False


def bat_dau_chay():
    vn1 = thu_muc_vn1()
    if not vn1:
        return False, ("Chưa có gói mô hình của nhóm (scripts/15_du_bao_demo.py và mo_hinh/gbm_*.joblib). "
                       "Giải nén goi_demo_VN1.zip rồi chạy lại server với --vn1 <thư mục>.")
    with KHOA:
        if TIEN_TRINH["dang_chay"]:
            return False, "Đang có một lần chạy khác."
        TIEN_TRINH.update(dang_chay=True, dong=[], ket_qua=None, loi=None, bat_dau=time.strftime("%H:%M:%S"))
    threading.Thread(target=luong_chay, args=(vn1,), daemon=True).start()
    return True, "Đã bắt đầu chạy."


def du_lieu_chuoi(ma):
    import pandas as pd
    dl, _, _ = cb.tim_gold(ARGS.vn1)
    if BO_NHO.get("dl") != dl:
        BO_NHO.clear()
        BO_NHO["dl"] = dl
        f = pd.read_parquet(os.path.join(dl, "fact_doanh_thu.parquet"), columns=["ma_chuoi", "ma_tuan", "doanh_thu", "doanh_so", "gia"])
        BO_NHO["f"] = f.sort_values(["ma_chuoi", "ma_tuan"]).set_index("ma_chuoi")
        d = pd.read_parquet(os.path.join(dl, "fact_du_bao.parquet"),
                            columns=["ma_chuoi", "ma_tuan", "ky_du_bao", "la_quy_toi", "du_bao", "du_bao_p10", "du_bao_p90", "du_bao_naive"])
        BO_NHO["d"] = d.sort_values(["ma_chuoi", "ma_tuan"]).set_index("ma_chuoi")
    f, d = BO_NHO["f"], BO_NHO["d"]
    if ma not in f.index:
        return None
    h = f.loc[[ma]]
    x = d.loc[[ma]] if ma in d.index else d.iloc[0:0]
    return cb.sach({"ma": ma, "tuan": h["ma_tuan"].astype(str).tolist(), "doanh_thu": h["doanh_thu"].to_numpy(),
                    "doanh_so": h["doanh_so"].to_numpy(), "gia": h["gia"].to_numpy(),
                    "du_bao": {"tuan": x["ma_tuan"].astype(str).tolist(), "ky": x["ky_du_bao"].tolist(),
                               "quy_toi": x["la_quy_toi"].to_numpy(), "f": x["du_bao"].to_numpy(),
                               "lo": x["du_bao_p10"].to_numpy(), "hi": x["du_bao_p90"].to_numpy()}})


def tach_multipart(headers, body):
    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + headers["Content-Type"].encode() + b"\r\n\r\n" + body)
    tep = {}
    for part in msg.iter_parts():
        ten = part.get_filename()
        if ten:
            tep[os.path.basename(ten)] = part.get_payload(decode=True)
    return tep


def kiem_tra_csv(ten, noi_dung):
    dau = noi_dung[:4000].decode("utf-8-sig", errors="replace").splitlines()[0].split(",")
    cot = [c.strip().strip('"') for c in dau]
    if cot[:3] != ["Client", "Warehouse", "Product"]:
        return f"{ten}: 3 cột đầu phải là Client, Warehouse, Product"
    if len(cot) < 4:
        return f"{ten}: không có cột tuần nào"
    return None


class XuLy(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=WEB, **k)

    def log_message(self, fmt, *a):
        if "/api/" in (a[0] if a else ""):
            sys.stderr.write("%s\n" % (fmt % a))

    def tra_json(self, obj, ma=200):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(ma)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def end_headers(self):
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")          # luôn lấy bản mới sau mỗi lần chạy dự báo
        super().end_headers()

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/api/trang_thai":
            return self.tra_json(trang_thai())
        if u.path == "/api/chuoi":
            ma = urllib.parse.parse_qs(u.query).get("ma", [""])[0]
            try:
                kq = du_lieu_chuoi(ma)
            except Exception as e:  # noqa: BLE001
                return self.tra_json({"loi": str(e)}, 500)
            return self.tra_json(kq if kq else {"loi": f"Không có chuỗi {ma}"}, 200 if kq else 404)
        return super().do_GET()

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/api/chay":
            ok, tb = bat_dau_chay()
            return self.tra_json({"ok": ok, "thong_bao": tb}, 200 if ok else 409)
        if u.path == "/api/tai_len":
            vn1 = thu_muc_vn1()
            if not vn1:
                return self.tra_json({"ok": False, "thong_bao": "Chưa có gói mô hình của nhóm nên chưa thể dự báo trên dữ liệu mới."}, 409)
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > GIOI_HAN_TAI:
                return self.tra_json({"ok": False, "thong_bao": "Kích thước tải lên không hợp lệ (tối đa 300 MB)."}, 413)
            tep = tach_multipart(self.headers, self.rfile.read(n))
            thieu = [t for t in TEP_GOC if t not in tep]
            if thieu:
                return self.tra_json({"ok": False, "thong_bao": "Thiếu tệp: " + ", ".join(thieu)}, 400)
            loi = [e for e in (kiem_tra_csv(t, tep[t]) for t in TEP_GOC) if e]
            if loi:
                return self.tra_json({"ok": False, "thong_bao": "; ".join(loi)}, 400)
            raw = os.path.join(vn1, "raw")
            if os.path.isdir(raw):
                shutil.copytree(raw, os.path.join(vn1, f"raw_sao_luu_{time.strftime('%Y%m%d_%H%M%S')}"))
            os.makedirs(raw, exist_ok=True)
            for t in TEP_GOC:
                with open(os.path.join(raw, t), "wb") as f:
                    f.write(tep[t])
            ok, tb = bat_dau_chay()
            return self.tra_json({"ok": ok, "thong_bao": "Đã nhận 5 tệp (raw/ cũ đã sao lưu). " + tb}, 200 if ok else 409)
        self.send_error(404)


mimetypes.add_type("application/javascript", ".js")
if __name__ == "__main__":
    if not os.path.exists(os.path.join(WEB, "du_lieu", "meta.json")):
        print("Chưa có web/du_lieu: chạy chuan_bi_du_lieu.py trước.", flush=True)
    s = ThreadingHTTPServer(("127.0.0.1", ARGS.cong), XuLy)
    print(f"Dashboard VN1: http://127.0.0.1:{ARGS.cong}  (Ctrl+C để dừng)", flush=True)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass
