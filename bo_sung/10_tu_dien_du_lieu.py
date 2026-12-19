"""Từ điển dữ liệu VN1: dữ liệu thô, bảng sạch và toàn bộ đặc trưng của mô hình, có cột "thời điểm biết giá trị".

Danh sách đặc trưng được lấy trực tiếp từ hàm features() của scripts/07_forecast_v2.py, nên từ điển luôn khớp với mã.
Đầu ra: reports/bo_sung/tu_dien_du_lieu.csv và tu_dien_du_lieu.md
Chạy: python bo_sung/10_tu_dien_du_lieu.py   (trong thư mục VN1/huy-forecasting/)
"""
import importlib.util
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "bo_sung")

T_WEEK = "Cuối tuần đó"
T_O = "Tại mốc o (chỉ dùng các tuần trước o)"
T_CAL = "Biết trước (lịch)"
T_PRICE = "Tại mốc o; riêng chuỗi chưa có giá hợp lệ trước o thì giá lấy từ tuần sau o (điền ngược, 0,14% dòng huấn luyện)"

RAW = [
    ("Phase 0 - Sales.csv", "Client, Warehouse, Product", "Khóa chuỗi: nhà bán hàng, kho, sản phẩm", "số nguyên", "Khóa", "Không"),
    ("Phase 0 - Sales.csv", "<thứ Hai đầu tuần> (170 cột, 2020-07-06 → 2023-10-02)", "Số lượng bán trong tuần", "số nguyên ≥ 0", T_WEEK, "Qua đặc trưng tính sẵn"),
    ("Phase 0 - Price.csv", "<thứ Hai đầu tuần> (170 cột)", "Giá bán trung bình tuần; trống khi không bán", "số thực", T_WEEK,
     "Không dùng trực tiếp: ô trống trùng với tuần không bán nên lộ đáp án"),
    ("Phase 1 - Sales.csv / Price.csv", "<thứ Hai đầu tuần> (13 cột, 2023-10-09 → 2024-01-01)", "Như Phase 0, 13 tuần tiếp theo", "", T_WEEK, "Như Phase 0"),
    ("Phase 2 - Sales.csv", "<thứ Hai đầu tuần> (13 cột, 2024-01-08 → 2024-04-01)", "Số lượng bán, không có giá; đáp án của cuộc thi", "số nguyên ≥ 0", T_WEEK,
     "Chỉ dùng để chấm bài toán của cuộc thi"),
]

CLEAN = [
    ("client", "Mã nhà bán hàng", "số nguyên", "Khóa", "Có (dạng nhóm)"),
    ("warehouse", "Mã kho", "số nguyên", "Khóa", "Qua đặc trưng cấp kho"),
    ("product", "Mã sản phẩm", "số nguyên", "Khóa", "Qua đặc trưng cấp sản phẩm"),
    ("unique_id", "Mã chuỗi = client_warehouse_product", "chuỗi ký tự", "Khóa", "Không"),
    ("week", "Thứ Hai đầu tuần", "ngày", T_CAL, "Qua tuần trong năm"),
    ("sales", "Số lượng bán", "số nguyên", T_WEEK, "Qua đặc trưng tính sẵn"),
    ("price_raw", "Giá gốc, trống khi không bán; 0 khi có bán được coi là thiếu", "số thực", T_WEEK, "Không (trống ⇔ không bán)"),
    ("price", "Giá đã điền: forward fill rồi backward fill trong chuỗi", "số thực", T_PRICE, "Qua đặc trưng giá"),
    ("revenue", "Doanh thu = sales × price (biến mục tiêu)", "số thực", T_WEEK, "Là mục tiêu; quá khứ dùng làm đặc trưng"),
    ("first_sale_week", "Tuần bán đầu tiên của chuỗi", "ngày", "Từ tuần bán đầu tiên", "Qua tuổi chuỗi"),
    ("weeks_since_first_sale", "Số tuần kể từ lần bán đầu", "số nguyên", T_WEEK, "Qua tuổi chuỗi"),
    ("zero_run", "Số tuần liên tiếp bằng 0 ngay trước tuần hiện tại", "số nguyên", "Đầu tuần đó", "Có (tính lại tại mốc)"),
    ("is_spike", "Đột biến: sales > 20 × trung vị các tuần có bán trong 131 tuần đầu", "đúng/sai",
     "Sau 2023-01-02 (dùng trung vị của 131 tuần đầu)", "Không, chỉ là cờ"),
    ("price_was_zero", "Giá ≤ 0 khi có bán", "đúng/sai", T_WEEK, "Không, chỉ là cờ"),
    ("is_test", "Tuần thuộc 52 tuần cuối (tập kiểm tra)", "đúng/sai", "Theo thiết kế chia tập", "Không"),
    ("is_flat_period", "Tuần thuộc giai đoạn phẳng của nhà bán hàng 0 (đến 2022-08-22)", "đúng/sai",
     "Sau 2022-08-29; các mốc xác thực trước ngày này dùng thông tin này sớm hơn thực tế", "Không; dùng để cắt lịch sử và bỏ khỏi tập chấm"),
    ("history_start_week", "Tuần đầu của lịch sử dùng được (sau giai đoạn phẳng)", "ngày", "Như is_flat_period", "Không; dùng để cắt lịch sử"),
]

FEAT = {
    "age": ("Số tuần lịch sử dùng được của chuỗi (tối đa 156)", T_O),
    "zero_run": ("Số tuần liên tiếp không bán tính đến mốc", T_O),
    "group": ("Nhóm kiểu nhu cầu tại mốc (Syntetos–Boylan, mới, không giá)", T_O),
    "client": ("Mã nhà bán hàng", "Khóa"),
    "log_scale": ("log(1 + mức doanh thu 13 tuần gần nhất), dùng để chuẩn hóa", T_O),
    "last": ("Doanh thu tuần gần nhất ÷ mức chuẩn hóa", T_O),
    "m4": ("Doanh thu trung bình 4 tuần ÷ mức chuẩn hóa", T_O), "m8": ("Trung bình 8 tuần ÷ mức chuẩn hóa", T_O),
    "m13": ("Trung bình 13 tuần ÷ mức chuẩn hóa", T_O), "m26": ("Trung bình 26 tuần ÷ mức chuẩn hóa", T_O),
    "m52": ("Trung bình 52 tuần ÷ mức chuẩn hóa", T_O),
    "max13": ("Doanh thu lớn nhất 13 tuần ÷ mức chuẩn hóa", T_O), "max52": ("Lớn nhất 52 tuần ÷ mức chuẩn hóa", T_O),
    "nz4": ("Tỷ lệ tuần có bán trong 4 tuần", T_O), "nz13": ("Tỷ lệ tuần có bán trong 13 tuần", T_O),
    "nz26": ("Tỷ lệ tuần có bán trong 26 tuần", T_O), "nz52": ("Tỷ lệ tuần có bán trong 52 tuần", T_O),
    "adi": ("Khoảng cách trung bình giữa hai lần bán (ADI)", T_O), "cv2": ("Bình phương hệ số biến thiên của lượng bán khi có bán (CV²)", T_O),
    "q4_share": ("Tỷ trọng doanh thu quý 4 trong 52 tuần", T_O), "flag_q4": ("Cờ mùa vụ cuối năm: q4_share ≥ 40%", T_O),
    "log_price": ("log(giá tuần gần nhất)", T_PRICE), "price_rel": ("Giá gần nhất ÷ trung vị giá các tuần có bán", T_PRICE),
    "price_chg": ("log(giá gần nhất ÷ giá trung bình 13 tuần)", T_PRICE),
    "lag2": ("Doanh thu tuần o−2 ÷ mức chuẩn hóa", T_O), "lag3": ("Doanh thu tuần o−3 ÷ mức chuẩn hóa", T_O),
    "lag4": ("Doanh thu tuần o−4 ÷ mức chuẩn hóa", T_O), "std13": ("Độ lệch chuẩn 13 tuần ÷ mức chuẩn hóa", T_O),
    "trend_4_13": ("log(m4 ÷ m13): đà ngắn hạn", T_O), "trend_13_52": ("log(m13 ÷ m52): đà dài hạn", T_O),
    "prod_sibling_level": ("Mức bán của cùng sản phẩm ở các kho khác ÷ mức chuẩn hóa", T_O),
    "season_own_h13": ("Doanh thu 13 tuần cùng kỳ năm trước ÷ mức nền năm trước", T_O),
    "h": ("Tầm dự báo: tuần thứ mấy trong quý tới (1–13)", T_CAL), "woy": ("Tuần trong năm của tuần cần dự báo", T_CAL),
    "is_bf": ("Tuần 47–48 (Black Friday)", T_CAL),
    "season_global": ("Hệ số mùa vụ toàn bộ từ cùng kỳ năm trước", T_O), "season_client": ("Hệ số mùa vụ của nhà bán hàng (co về toàn bộ)", T_O),
    "season_own": ("Hệ số mùa vụ của chính chuỗi, 3 tuần quanh cùng kỳ năm trước", T_O),
    "season_global_2y": ("Hệ số mùa vụ toàn bộ, trung bình hai năm", T_O),
}
for lvl, name in (("client", "nhà bán hàng"), ("wh", "kho"), ("prod", "sản phẩm")):
    FEAT[f"{lvl}_log13"] = (f"log(1 + doanh thu 13 tuần của {name})", T_O)
    FEAT[f"{lvl}_mom_4_13"] = (f"Đà ngắn hạn của {name}: log(4 tuần ÷ 13 tuần)", T_O)
    FEAT[f"{lvl}_mom_13_52"] = (f"Đà dài hạn của {name}: log(13 tuần ÷ 52 tuần)", T_O)
    FEAT[f"{lvl}_n"] = (f"Số chuỗi đang hoạt động của {name}", T_O)
    FEAT[f"{lvl}_share"] = (f"Tỷ trọng của chuỗi trong doanh thu 13 tuần của {name}", T_O)


def feature_columns():
    spec = importlib.util.spec_from_file_location("v2", os.path.join(ROOT, "scripts", "07_forecast_v2.py"))
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    D, ids, weeks, seller0 = v2.base.load_data()
    cols = v2.features(v2.VAL_ORIGINS[-1], D, False)[0]
    return cols, set(v2.OLD)


def main():
    os.makedirs(OUT, exist_ok=True)
    cols, old = feature_columns()
    missing = [c for c in cols if c not in FEAT]
    assert not missing, f"thiếu mô tả cho: {missing}"
    rows = [{"bang": f"Thô: {f}", "cot": c, "y_nghia": m, "kieu": k, "thoi_diem_biet": t, "dung_lam_dac_trung": u} for f, c, m, k, t, u in RAW]
    rows += [{"bang": "Sạch: clean/vn1_long.parquet", "cot": c, "y_nghia": m, "kieu": k, "thoi_diem_biet": t, "dung_lam_dac_trung": u}
             for c, m, k, t, u in CLEAN]
    rows += [{"bang": "Đặc trưng mô hình (07_forecast_v2.py)", "cot": c, "y_nghia": FEAT[c][0], "kieu": "số thực",
              "thoi_diem_biet": FEAT[c][1], "dung_lam_dac_trung": "Có, bản đầu" if c in old else "Có, thêm ở bản cải tiến"} for c in cols]
    rows.append({"bang": "Đặc trưng mô hình (07_forecast_v2.py)", "cot": "y (mục tiêu)", "y_nghia": "Doanh thu tuần o+h−1 ÷ mức chuẩn hóa",
                 "kieu": "số thực", "thoi_diem_biet": "Cuối tuần o+h−1 (tương lai so với mốc)", "dung_lam_dac_trung": "Là nhãn"})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "tu_dien_du_lieu.csv"), index=False, encoding="utf-8-sig")
    L = ["# Từ điển dữ liệu VN1", "",
         f"Tạo bởi `bo_sung/10_tu_dien_du_lieu.py`. Đặc trưng lấy trực tiếp từ `scripts/07_forecast_v2.py`: {len(cols)} cột "
         f"({len([c for c in cols if c in old])} của bản đầu, {len([c for c in cols if c not in old])} thêm ở bản cải tiến).", "",
         "Mốc o là tuần đầu tiên cần dự báo. \"Tại mốc o\" nghĩa là giá trị chỉ dùng dữ liệu của các tuần trước o.", ""]
    for b, g in t.groupby("bang", sort=False):
        L += [f"## {b}", "", "| Cột | Ý nghĩa | Kiểu | Thời điểm biết giá trị | Dùng làm đặc trưng |", "|---|---|---|---|---|"]
        L += [f"| `{r.cot}` | {r.y_nghia} | {r.kieu} | {r.thoi_diem_biet} | {r.dung_lam_dac_trung} |" for r in g.itertuples()]
        L.append("")
    open(os.path.join(OUT, "tu_dien_du_lieu.md"), "w", encoding="utf-8").write("\n".join(L))
    print(f"{len(t)} dòng; {len(cols)} đặc trưng")


if __name__ == "__main__":
    main()
