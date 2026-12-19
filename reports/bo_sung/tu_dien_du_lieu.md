# Từ điển dữ liệu VN1

Tạo bởi `bo_sung/10_tu_dien_du_lieu.py`. Đặc trưng lấy trực tiếp từ `scripts/07_forecast_v2.py`: 54 cột (23 của bản đầu, 31 thêm ở bản cải tiến).

Mốc o là tuần đầu tiên cần dự báo. "Tại mốc o" nghĩa là giá trị chỉ dùng dữ liệu của các tuần trước o.

## Thô: Phase 0 - Sales.csv

| Cột | Ý nghĩa | Kiểu | Thời điểm biết giá trị | Dùng làm đặc trưng |
|---|---|---|---|---|
| `Client, Warehouse, Product` | Khóa chuỗi: nhà bán hàng, kho, sản phẩm | số nguyên | Khóa | Không |
| `<thứ Hai đầu tuần> (170 cột, 2020-07-06 → 2023-10-02)` | Số lượng bán trong tuần | số nguyên ≥ 0 | Cuối tuần đó | Qua đặc trưng tính sẵn |

## Thô: Phase 0 - Price.csv

| Cột | Ý nghĩa | Kiểu | Thời điểm biết giá trị | Dùng làm đặc trưng |
|---|---|---|---|---|
| `<thứ Hai đầu tuần> (170 cột)` | Giá bán trung bình tuần; trống khi không bán | số thực | Cuối tuần đó | Không dùng trực tiếp: ô trống trùng với tuần không bán nên lộ đáp án |

## Thô: Phase 1 - Sales.csv / Price.csv

| Cột | Ý nghĩa | Kiểu | Thời điểm biết giá trị | Dùng làm đặc trưng |
|---|---|---|---|---|
| `<thứ Hai đầu tuần> (13 cột, 2023-10-09 → 2024-01-01)` | Như Phase 0, 13 tuần tiếp theo |  | Cuối tuần đó | Như Phase 0 |

## Thô: Phase 2 - Sales.csv

| Cột | Ý nghĩa | Kiểu | Thời điểm biết giá trị | Dùng làm đặc trưng |
|---|---|---|---|---|
| `<thứ Hai đầu tuần> (13 cột, 2024-01-08 → 2024-04-01)` | Số lượng bán, không có giá; đáp án của cuộc thi | số nguyên ≥ 0 | Cuối tuần đó | Chỉ dùng để chấm bài toán của cuộc thi |

## Sạch: clean/vn1_long.parquet

| Cột | Ý nghĩa | Kiểu | Thời điểm biết giá trị | Dùng làm đặc trưng |
|---|---|---|---|---|
| `client` | Mã nhà bán hàng | số nguyên | Khóa | Có (dạng nhóm) |
| `warehouse` | Mã kho | số nguyên | Khóa | Qua đặc trưng cấp kho |
| `product` | Mã sản phẩm | số nguyên | Khóa | Qua đặc trưng cấp sản phẩm |
| `unique_id` | Mã chuỗi = client_warehouse_product | chuỗi ký tự | Khóa | Không |
| `week` | Thứ Hai đầu tuần | ngày | Biết trước (lịch) | Qua tuần trong năm |
| `sales` | Số lượng bán | số nguyên | Cuối tuần đó | Qua đặc trưng tính sẵn |
| `price_raw` | Giá gốc, trống khi không bán; 0 khi có bán được coi là thiếu | số thực | Cuối tuần đó | Không (trống ⇔ không bán) |
| `price` | Giá đã điền: forward fill rồi backward fill trong chuỗi | số thực | Tại mốc o; riêng chuỗi chưa có giá hợp lệ trước o thì giá lấy từ tuần sau o (điền ngược, 0,14% dòng huấn luyện) | Qua đặc trưng giá |
| `revenue` | Doanh thu = sales × price (biến mục tiêu) | số thực | Cuối tuần đó | Là mục tiêu; quá khứ dùng làm đặc trưng |
| `first_sale_week` | Tuần bán đầu tiên của chuỗi | ngày | Từ tuần bán đầu tiên | Qua tuổi chuỗi |
| `weeks_since_first_sale` | Số tuần kể từ lần bán đầu | số nguyên | Cuối tuần đó | Qua tuổi chuỗi |
| `zero_run` | Số tuần liên tiếp bằng 0 ngay trước tuần hiện tại | số nguyên | Đầu tuần đó | Có (tính lại tại mốc) |
| `is_spike` | Đột biến: sales > 20 × trung vị các tuần có bán trong 131 tuần đầu | đúng/sai | Sau 2023-01-02 (dùng trung vị của 131 tuần đầu) | Không, chỉ là cờ |
| `price_was_zero` | Giá ≤ 0 khi có bán | đúng/sai | Cuối tuần đó | Không, chỉ là cờ |
| `is_test` | Tuần thuộc 52 tuần cuối (tập kiểm tra) | đúng/sai | Theo thiết kế chia tập | Không |
| `is_flat_period` | Tuần thuộc giai đoạn phẳng của nhà bán hàng 0 (đến 2022-08-22) | đúng/sai | Sau 2022-08-29; các mốc xác thực trước ngày này dùng thông tin này sớm hơn thực tế | Không; dùng để cắt lịch sử và bỏ khỏi tập chấm |
| `history_start_week` | Tuần đầu của lịch sử dùng được (sau giai đoạn phẳng) | ngày | Như is_flat_period | Không; dùng để cắt lịch sử |

## Đặc trưng mô hình (07_forecast_v2.py)

| Cột | Ý nghĩa | Kiểu | Thời điểm biết giá trị | Dùng làm đặc trưng |
|---|---|---|---|---|
| `age` | Số tuần lịch sử dùng được của chuỗi (tối đa 156) | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `zero_run` | Số tuần liên tiếp không bán tính đến mốc | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `group` | Nhóm kiểu nhu cầu tại mốc (Syntetos–Boylan, mới, không giá) | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `client` | Mã nhà bán hàng | số thực | Khóa | Có, bản đầu |
| `log_scale` | log(1 + mức doanh thu 13 tuần gần nhất), dùng để chuẩn hóa | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `last` | Doanh thu tuần gần nhất ÷ mức chuẩn hóa | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `m4` | Doanh thu trung bình 4 tuần ÷ mức chuẩn hóa | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `m13` | Trung bình 13 tuần ÷ mức chuẩn hóa | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `m26` | Trung bình 26 tuần ÷ mức chuẩn hóa | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `m52` | Trung bình 52 tuần ÷ mức chuẩn hóa | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `max13` | Doanh thu lớn nhất 13 tuần ÷ mức chuẩn hóa | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `nz4` | Tỷ lệ tuần có bán trong 4 tuần | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `nz13` | Tỷ lệ tuần có bán trong 13 tuần | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `nz52` | Tỷ lệ tuần có bán trong 52 tuần | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `adi` | Khoảng cách trung bình giữa hai lần bán (ADI) | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `cv2` | Bình phương hệ số biến thiên của lượng bán khi có bán (CV²) | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `q4_share` | Tỷ trọng doanh thu quý 4 trong 52 tuần | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `log_price` | log(giá tuần gần nhất) | số thực | Tại mốc o; riêng chuỗi chưa có giá hợp lệ trước o thì giá lấy từ tuần sau o (điền ngược, 0,14% dòng huấn luyện) | Có, bản đầu |
| `price_rel` | Giá gần nhất ÷ trung vị giá các tuần có bán | số thực | Tại mốc o; riêng chuỗi chưa có giá hợp lệ trước o thì giá lấy từ tuần sau o (điền ngược, 0,14% dòng huấn luyện) | Có, bản đầu |
| `lag2` | Doanh thu tuần o−2 ÷ mức chuẩn hóa | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `lag3` | Doanh thu tuần o−3 ÷ mức chuẩn hóa | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `lag4` | Doanh thu tuần o−4 ÷ mức chuẩn hóa | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `m8` | Trung bình 8 tuần ÷ mức chuẩn hóa | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `std13` | Độ lệch chuẩn 13 tuần ÷ mức chuẩn hóa | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `max52` | Lớn nhất 52 tuần ÷ mức chuẩn hóa | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `trend_4_13` | log(m4 ÷ m13): đà ngắn hạn | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `trend_13_52` | log(m13 ÷ m52): đà dài hạn | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `nz26` | Tỷ lệ tuần có bán trong 26 tuần | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `price_chg` | log(giá gần nhất ÷ giá trung bình 13 tuần) | số thực | Tại mốc o; riêng chuỗi chưa có giá hợp lệ trước o thì giá lấy từ tuần sau o (điền ngược, 0,14% dòng huấn luyện) | Có, thêm ở bản cải tiến |
| `flag_q4` | Cờ mùa vụ cuối năm: q4_share ≥ 40% | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `client_log13` | log(1 + doanh thu 13 tuần của nhà bán hàng) | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `client_mom_4_13` | Đà ngắn hạn của nhà bán hàng: log(4 tuần ÷ 13 tuần) | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `client_mom_13_52` | Đà dài hạn của nhà bán hàng: log(13 tuần ÷ 52 tuần) | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `client_n` | Số chuỗi đang hoạt động của nhà bán hàng | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `client_share` | Tỷ trọng của chuỗi trong doanh thu 13 tuần của nhà bán hàng | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `wh_log13` | log(1 + doanh thu 13 tuần của kho) | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `wh_mom_4_13` | Đà ngắn hạn của kho: log(4 tuần ÷ 13 tuần) | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `wh_mom_13_52` | Đà dài hạn của kho: log(13 tuần ÷ 52 tuần) | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `wh_n` | Số chuỗi đang hoạt động của kho | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `wh_share` | Tỷ trọng của chuỗi trong doanh thu 13 tuần của kho | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `prod_log13` | log(1 + doanh thu 13 tuần của sản phẩm) | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `prod_mom_4_13` | Đà ngắn hạn của sản phẩm: log(4 tuần ÷ 13 tuần) | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `prod_mom_13_52` | Đà dài hạn của sản phẩm: log(13 tuần ÷ 52 tuần) | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `prod_n` | Số chuỗi đang hoạt động của sản phẩm | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `prod_share` | Tỷ trọng của chuỗi trong doanh thu 13 tuần của sản phẩm | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `prod_sibling_level` | Mức bán của cùng sản phẩm ở các kho khác ÷ mức chuẩn hóa | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `season_own_h13` | Doanh thu 13 tuần cùng kỳ năm trước ÷ mức nền năm trước | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `h` | Tầm dự báo: tuần thứ mấy trong quý tới (1–13) | số thực | Biết trước (lịch) | Có, bản đầu |
| `woy` | Tuần trong năm của tuần cần dự báo | số thực | Biết trước (lịch) | Có, bản đầu |
| `is_bf` | Tuần 47–48 (Black Friday) | số thực | Biết trước (lịch) | Có, thêm ở bản cải tiến |
| `season_global` | Hệ số mùa vụ toàn bộ từ cùng kỳ năm trước | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `season_client` | Hệ số mùa vụ của nhà bán hàng (co về toàn bộ) | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, bản đầu |
| `season_own` | Hệ số mùa vụ của chính chuỗi, 3 tuần quanh cùng kỳ năm trước | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `season_global_2y` | Hệ số mùa vụ toàn bộ, trung bình hai năm | số thực | Tại mốc o (chỉ dùng các tuần trước o) | Có, thêm ở bản cải tiến |
| `y (mục tiêu)` | Doanh thu tuần o+h−1 ÷ mức chuẩn hóa | số thực | Cuối tuần o+h−1 (tương lai so với mốc) | Là nhãn |
