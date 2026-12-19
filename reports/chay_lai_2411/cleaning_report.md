# Nhật ký làm sạch dữ liệu VN1

Tạo bởi `scripts/01_clean.py`. Nguồn: `raw/` (không bị thay đổi).

## Đầu vào

- Phase 0 + Phase 1 ghép liên tục: 15.053 chuỗi x 183 tuần (2020-07-06 .. 2024-01-01) = 2.754.699 ô chuỗi-tuần.
- Phase 2: 15.053 chuỗi x 13 tuần (2024-01-08 .. 2024-04-01), chỉ có số lượng.

## Các bước

1. **Bỏ chuỗi không bán gì:** 0 chuỗi bị bỏ; còn 15.053 chuỗi.
2. **Bỏ các tuần trước tuần bán đầu tiên:** bỏ 1.139.262 ô; còn 1.615.437 dòng (58.6% số ô ban đầu).
3. **Giá bằng 0 khi có bán hàng coi là thiếu:** 5.605 ô (cờ `price_was_zero`), thuộc 1.657 chuỗi.
4. **Điền giá (forward fill rồi backward fill trong chuỗi):** 809.582 ô được điền (50.1% số dòng). 3.257 dòng thuộc 64 chuỗi không có giá hợp lệ nào nên `price` để trống (cờ `no_valid_price` trong bảng tóm tắt).
5. **Doanh thu:** `revenue = sales x price` ở tuần có bán, bằng 0 ở tuần không bán. 1.378 dòng có bán nhưng không tính được doanh thu (thuộc các chuỗi không có giá).
6. **Số 0 sau tuần bán đầu tiên được giữ nguyên:** 807.234 dòng (50.0%). `zero_run` = số tuần liên tiếp bằng 0 ngay trước tuần hiện tại.
7. **Đột biến (`is_spike`):** sales > 20 x trung vị các tuần có bán trong giai đoạn huấn luyện (131 tuần đầu). 4.595 dòng thuộc 622 chuỗi; giá trị không bị sửa. 3.769 chuỗi chưa bán gì trong giai đoạn huấn luyện (ngoài giai đoạn phẳng) nên không xét đột biến.
8. **Giai đoạn phẳng (`is_flat_period`):** nhà bán hàng 0: số lượng là bội số của 7 ở phần lớn ô có bán cho đến 2022-08-22, lịch sử dùng được bắt đầu từ 2022-08-29 (930 chuỗi, 64.328 dòng bị gắn cờ). Các dòng này được giữ trong file nhưng không dùng cho đặc trưng, phân nhóm và huấn luyện; cột `history_start_week` cho biết lịch sử dùng được của từng chuỗi bắt đầu từ đâu. `zero_run`, ngưỡng đột biến và cờ `too_short_for_backtest` đều tính từ `history_start_week`.

## Chia tập

Tập kiểm tra doanh thu là 52 tuần cuối của Phase 0+1 (2023-01-09 .. 2024-01-01), cột `is_test`.

| Tập | Dòng | Chuỗi | Số lượng | Doanh thu |
|---|---:|---:|---:|---:|
| Huấn luyện | 906.196 | 11.326 | 22.404.164 | 997.883.096 |
| Kiểm tra | 709.241 | 15.053 | 13.959.413 | 514.572.943 |

## Doanh thu theo năm

| Năm | Dòng | Số lượng | Doanh thu |
|---|---:|---:|---:|
| 2020 | 93.520 | 3.329.129 | 164.051.804 |
| 2021 | 313.414 | 8.033.485 | 371.158.883 |
| 2022 | 487.936 | 10.762.569 | 451.193.644 |
| 2023 | 705.514 | 13.990.357 | 516.950.635 |
| 2024 | 15.053 | 248.037 | 9.101.073 |
| Tổng | 1.615.437 | 36.363.577 | 1.512.456.039 |

## Cờ theo chuỗi (`series_summary.csv`)

- `is_dormant` (bằng 0 suốt 26 tuần cuối): 3.054 chuỗi.
- `too_short_for_backtest` (ít hơn 78 tuần hoạt động): 6.318 chuỗi.
- `no_valid_price`: 64 chuỗi.
- Không có cờ nào trong ba cờ trên: 6.510 chuỗi.

## File đầu ra

- `vn1_long.parquet`: 1.615.437 dòng, 17 cột.
- `vn1_phase2_sales.parquet`: 195.689 dòng, tổng 3.242.739 đơn vị.
- `series_summary.csv`: 15.053 dòng.

## Lưu ý khi dùng

- `price_raw` chỉ có giá trị ở tuần có bán hàng; không dùng nó (hay việc nó trống) làm đặc trưng.
- `price` ở tuần không bán là giá của lần bán gần nhất, không phải giá niêm yết của tuần đó.
- Tổng số lượng sau làm sạch bằng đúng tổng của raw vì chỉ bỏ các ô bằng 0.
