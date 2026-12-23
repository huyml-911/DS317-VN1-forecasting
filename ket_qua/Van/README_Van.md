# Kết quả của Vân: cột Naive và TSB

Cập nhật 16/12/2026. Điểm của từng ô đã có trong Google Sheet "VN1 – Phân công chạy mô hình", trang Theo dõi ô.

## Các file

| File | Nội dung |
|---|---|
| `du_bao_Van_Naive_TSB.parquet` | Dự báo doanh thu 13 tuần của mọi ô Naive và TSB đã chạy: 17 hàng × 2 mô hình × 8 mốc × 15.053 chuỗi |
| `ket_qua_van.csv` | Điểm kiểm tra, điểm xác thực và điểm từng quý của mỗi ô |
| `tap_con_S3_Van.csv` | Tập con † của S3 do Vân tính (intermittent + lumpy, ADI ≥ 1,32, chỉ dùng dữ liệu trước mốc), theo từng mốc |
| `14_van_chay_o.py` | Script tạo ra toàn bộ kết quả trên (đặt vào `scripts/` của repo) |

## Cột của file dự báo

- `hang`: mã hàng trong bảng thực nghiệm (V2, S1, S2, L1, Z1, P1–P5, O1–O5, F1, F2).
- `mo_hinh`: Naive hoặc TSB. Ở các hàng Z1 và P1–P5, TSB là ô ↻: dùng lại dự báo số lượng của V2, nhân với giá của hàng đó.
- `moc`: 2022Q1–2022Q4 là 4 mốc xác thực, 2023Q1–2023Q4 là 4 mốc kiểm tra.
- `unique_id`: mã chuỗi, giống `clean/vn1_long.parquet`.
- `h1` … `h13`: doanh thu dự báo của tuần 1 đến tuần 13 sau mốc.

Đọc bằng `pd.read_parquet("du_bao_Van_Naive_TSB.parquet")`. Cần `pyarrow` có hỗ trợ nén zstd.

## Lưu ý

- Hàng S3 không có trong file dự báo, vì với Naive và TSB dự báo của S3 giống hệt S2. Hai hàng chỉ khác nhau ở tập chuỗi được chấm.
- Hàng C chưa chạy, đang chờ Đăng chốt cấu hình.
- Chạy lại toàn bộ (khoảng 5 phút trên CPU):
  `python scripts/14_van_chay_o.py luu_tsb_v2`, rồi lần lượt `o_re`, `nhan_gia` và `o_con_lai`.
