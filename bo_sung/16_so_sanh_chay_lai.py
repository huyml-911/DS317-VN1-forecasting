"""So số của lần chạy lại (reports/ hiện tại) với bản gốc (một thư mục reports/ khác, ví dụ bản của Huy).

Chạy: python bo_sung/16_so_sanh_chay_lai.py --goc <thư mục reports của bản gốc>
Ghi:  reports/bo_sung/so_sanh_chay_lai.csv
"""
import argparse
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(d, f):
    return json.load(open(os.path.join(d, f), encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goc", required=True)
    a = ap.parse_args()
    new_dir = os.path.join(ROOT, "reports")
    rows = []

    def add(buoc, chi_so, g, n, scale=100):
        rows.append({"buoc": buoc, "chi_so": chi_so, "ban_goc": round(g * scale, 2), "chay_lai": round(n * scale, 2), "chenh": round((n - g) * scale, 2)})

    o, n = load(a.goc, "forecast/results.json"), load(new_dir, "forecast/results.json")
    for k, lab in (("naive", "Naive"), ("gbm_revenue", "GBM doanh thu"), ("chon_tu_do", "Bản đầu: mỗi nhóm tự chọn")):
        add("06", f"{lab}: MAE% kiểm tra", o["test"][k]["toan_bo"]["wmape"], n["test"][k]["toan_bo"]["wmape"])
        add("06", f"{lab}: Bias% kiểm tra", o["test"][k]["toan_bo"]["bias"], n["test"][k]["toan_bo"]["bias"])
    o, n = load(a.goc, "forecast_v2/results.json"), load(new_dir, "forecast_v2/results.json")
    for k in o["validation_study"]:
        add("07", f"Xác thực {k}: điểm VN1", o["validation_study"][k]["diem_vn1"], n["validation_study"][k]["diem_vn1"])
    for k in o["test"]:
        add("07", f"Kiểm tra {k}: điểm VN1", o["test"][k]["toan_bo"]["diem_vn1"], n["test"][k]["toan_bo"]["diem_vn1"])
    for q, v in o["test"]["v2_tron_theo_nhom"]["theo_moc"].items():
        add("07", f"Kiểm tra trộn theo nhóm, quý bắt đầu {q}: điểm VN1", v["diem_vn1"], n["test"]["v2_tron_theo_nhom"]["theo_moc"][q]["diem_vn1"])
    for g_, w in o["chosen"]["blend_weights"].items():
        wn = n["chosen"]["blend_weights"][g_]
        rows.append({"buoc": "07", "chi_so": f"Tỷ lệ trộn nhóm {g_}",
                     "ban_goc": ", ".join(f"{k} {x:g}" for k, x in w.items() if x > 0), "chay_lai": ", ".join(f"{k} {x:g}" for k, x in wn.items() if x > 0),
                     "chenh": "giống" if w == wn else "khác"})
    o, n = load(a.goc, "danh_gia_bo_sung/results.json"), load(new_dir, "danh_gia_bo_sung/results.json")
    for lvl in ("nha_ban_hang", "kho", "chuoi"):
        add("08", f"Cấp {lvl}, trộn theo nhóm: điểm VN1", o["levels"]["levels"][lvl]["v2_tron_theo_nhom"]["diem_vn1"],
            n["levels"]["levels"][lvl]["v2_tron_theo_nhom"]["diem_vn1"])
    add("08", "Bài toán cuộc thi (Phase 2), trộn theo nhóm: điểm", o["competition"]["phase2_scores"]["tron_theo_nhom"]["score"],
        n["competition"]["phase2_scores"]["tron_theo_nhom"]["score"])
    add("08", "Bài toán cuộc thi (Phase 2), naive: điểm", o["competition"]["phase2_scores"]["naive"]["score"], n["competition"]["phase2_scores"]["naive"]["score"])
    o, n = load(a.goc, "phan_tich_sai_so/error_analysis.json"), load(new_dir, "phan_tich_sai_so/error_analysis.json")
    add("09", "MAE% gộp 4 quý", o["overall"]["mae"], n["overall"]["mae"])
    add("09", "Bias% gộp 4 quý", o["overall"]["bias"], n["overall"]["bias"])
    add("09", "Tỷ trọng sai số do sai mức cả quý", o["level_vs_timing"]["share_level"], n["level_vs_timing"]["share_level"])
    t = pd.DataFrame(rows)
    os.makedirs(os.path.join(new_dir, "bo_sung"), exist_ok=True)
    t.to_csv(os.path.join(new_dir, "bo_sung", "so_sanh_chay_lai.csv"), index=False, encoding="utf-8-sig")
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
