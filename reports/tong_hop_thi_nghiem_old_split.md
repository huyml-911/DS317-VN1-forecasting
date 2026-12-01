# Tổng hợp học thuật các thí nghiệm dự báo VN1 theo old split

Ngày tổng hợp: 2026-12-02.

## Tóm tắt

Bài toán trong project là dự báo doanh thu tuần cho các chuỗi Client-Warehouse-Product từ lịch sử Sales và Price.

Báo cáo này chỉ tổng hợp các kết quả old split đã được ghi rõ trong Markdown nguồn: bốn mốc validation năm 2022 và bốn mốc test năm 2023.

Validation và test được giữ riêng, mỗi tập có n=4 origins; không gộp các mốc hay điểm giữa hai tập.

Theo báo cáo paired cuối, biến thể GBM V1 gồm bản trộn nhóm đã công bố cộng với E9.1 fresh partial-horizon rows là kết quả dẫn đầu trên old split.

Ở paired run ba seed, E9.1 giảm Full VN1 trung bình từ 57.98 xuống 57.16 trên validation và từ 52.73 xuống 51.33 trên test.

E12 giảm VN1 Client 0 nhưng thay đổi rất nhỏ ở Full VN1, dưới ngưỡng quyết định 0.30 điểm phần trăm; vì vậy V2 không thay V1.

Các kết quả lịch sử khác thường là validation-only, có nhánh không đạt cổng preregistered, hoặc dùng protocol/môi trường khác; chúng không được xem là đối chứng ngang hàng với paired run cuối.

## 1. Bài toán, dữ liệu và đơn vị quan sát

### Đơn vị ở file nguồn

Một dòng của CSV Sales hoặc Price biểu diễn một chuỗi có khóa `(Client, Warehouse, Product)`; các cột ngày thứ Hai là các tuần.

`Client` là mã nhà bán hàng; `Client = 0` là một nhà bán hàng, không phải giá trị doanh thu bằng 0.

Ở CSV nguồn, ba cột khóa là số nguyên; Sales được lưu dạng số thực trong CSV nhưng các giá trị quan sát được là số nguyên; Price là số thực và có thể trống ở tuần không bán.

### Đơn vị ở bảng dài

Một dòng của `clean/vn1_long.parquet` biểu diễn một chuỗi tại đúng một tuần, khóa dòng là `(unique_id, week)`.

Tài liệu mô tả bảng dài có 1,615,437 dòng và 17 cột; sau khi pivot, mỗi ma trận đại lượng có 15,053 chuỗi × 183 tuần.

| Cột được tài liệu hóa | Kiểu theo mô tả/record | Ý nghĩa |
| --- | --- | --- |
| `unique_id` | chuỗi | Khóa ghép Client-Warehouse-Product, ví dụ `0_1_367`. |
| `week` | ngày | Tuần bắt đầu vào thứ Hai. |
| `sales` | số | Số lượng bán trong tuần. |
| `price_raw` | số thực hoặc trống | Giá tuần lấy từ file Price trước khi điền. |
| `price` | số thực | Giá sau quy trình điền giá của project. |
| `revenue` | số | Doanh thu tuần, bằng Sales × Price theo dữ liệu đã làm sạch. |
| `is_test` | boolean | Cờ thuộc tập kiểm tra nội bộ được mô tả trong tài liệu dataset. |

Tài liệu nêu tổng cộng 17 cột nhưng không liệt kê đầy đủ tên, kiểu và ý nghĩa của 10 cột còn lại; phần đó: Không được báo cáo trong tài liệu nguồn.

**Record thực được tài liệu hóa:** `unique_id=0_1_367`, `week=2023-10-30`, `sales=2`, `price_raw=51.23`, `price=51.23`, `revenue=102.46`, `is_test=True`.

Đây là record ví dụ về cấu trúc dữ liệu, không phải một dự báo hay metric old split.

### Mục tiêu và cách học

Doanh thu tuần là mục tiêu của project; cuộc thi gốc đặt mục tiêu dự báo số lượng.

Trong pipeline cây, dữ liệu dài được pivot thành các ma trận chuỗi × tuần; một mẫu GBM là một cặp chuỗi-mốc-chân trời `(series, origin, h)`.

Mô hình dự báo trực tiếp từng tuần cho h=1…13; feature gồm các nhóm lịch sử, lags, rolling statistics, tuổi chuỗi, giá, horizon, lịch và nhóm nhu cầu.

Một dự báo gốc tại thời điểm `o` chỉ được tạo từ thông tin trước `o`; mục tiêu của report paired cuối là doanh thu chia scale chuỗi và cắt ở 30, với loss Poisson.

## 2. Old split và nguyên tắc đánh giá

| Tập | Origins | Ngày | Cỡ mẫu |
| --- | --- | --- | ---: |
| Validation | 79, 92, 105, 118 | 2022-01-10, 2022-04-11, 2022-07-11, 2022-10-10 | 4 |
| Test | 131, 144, 157, 170 | 2023-01-09, 2023-04-10, 2023-07-10, 2023-10-09 | 4 |

Tại mỗi origin, mô hình chỉ được dùng nhãn nằm trước origin; nhóm, cờ và feature được tính lại theo thông tin có sẵn tại thời điểm đó.

VN1 mỗi origin là MAE phần trăm có trọng số doanh thu thực tế cộng trị tuyệt đối của bias có dấu; điểm báo cáo là trung bình theo origin.

Báo cáo cuối loại các ô thuộc flat period Client 0 khỏi metric toàn bộ.

Metric riêng Client 0 chỉ được xem là tin cậy ở tuần nhãn từ index 112 trở đi; các metric Client 0 ở những báo cáo trước đôi khi được hiển thị mô tả nhưng không được dùng làm gate nếu nhãn không đáng tin cậy.

Mỗi phép so sánh paired phải dùng cùng tập origin, dữ liệu, scorer, seed, môi trường và toàn bộ thiết lập ngoài yếu tố đăng ký.

Cổng rò rỉ trong lần chạy cuối gồm fingerprint dữ liệu; kiểm tra rằng thay số liệu tại/sau origin không đổi các hàng huấn luyện đủ điều kiện; kiểm tra biên nhân quả của E12; khẳng định dự báo V2 bằng V1 ngoài Client 0; và chặn mọi origin ngoài tám mốc đã đăng ký.

Bản cấu hình cuối được đóng băng trước khi chấm test; test chỉ được xem một lần trong phép so sánh paired cuối.

## 3. Baseline và định nghĩa SOTA old split

Baseline là bản trộn nhóm đã công bố, gồm GBM scikit-learn HistGradientBoostingRegressor, Chronos-2, naive và TSB với trọng số cố định theo nhóm nhu cầu.

GBM trong phép so sánh cuối dùng scikit-learn 1.8.0, loss Poisson, 250 boosting iterations, learning rate 0.07, 63 leaves, minimum 100 samples per leaf, L2=1, sample weight bằng căn bậc hai scale chuỗi và 54 feature.

GBM được fit lại tại từng origin theo protocol của gói baseline; Chronos-2 median, naive, TSB và trọng số trộn giữ nguyên giữa các arms.

V0 là control công bố, không có E9.1; V1 là V0 với các partial-horizon training rows mới mà toàn bộ target tuần của mỗi hàng đã xảy ra trước origin; V2 là V1 cộng nhánh E12 chỉ thay output GBM cho Client 0.

Control seed 0 tái lập Full VN1 công bố: validation 58.12 so với 58.1201 tính lại; test 52.14 so với 52.1375 tính lại.

**SOTA được hỗ trợ bởi nguồn old split là V1: bản trộn nhóm công bố + E9.1, không gồm nhánh E12.**

Lý do chọn V1 là phép thay đổi chỉ động đến quy tắc đủ điều kiện của training rows; các thành phần dự báo và trọng số trộn giữ nguyên.

E9.1 có gain Full VN1 âm ở cả ba seed trên validation lẫn test, và mức giảm trung bình ở test lớn hơn ngưỡng 0.30 điểm phần trăm preregistered.

Kết quả này chỉ xác lập SOTA trong phạm vi old split đã chấm; không tuyên bố đã qua protocol khác.

## 4. Kết quả paired cuối: V1 so với V0

Các số dưới đây là mean trên ba seed [0, 1, 2], cùng seed giữa Before và After; đơn vị phần trăm VN1/MAE/bias.

### Validation 2022, n=4 origins

| Metric | Before: V0 | After: V1 |
| --- | ---: | ---: |
| Full VN1 | 57.98 | 57.16 |
| Full MAE | 51.56 | 51.34 |
| Full signed bias | -5.61 | -5.82 |
| Client 0 trusted-label VN1 | 81.01 | 78.94 |
| Client 0 trusted-label MAE | 62.64 | 62.22 |
| Client 0 trusted-label bias | 18.37 | 16.72 |
| Other 45 clients VN1 | 60.10 | 59.18 |
| Other 45 clients MAE | 50.81 | 50.63 |
| Other 45 clients signed bias | -8.48 | -8.54 |

### Test 2023, n=4 origins

| Metric | Before: V0 | After: V1 |
| --- | ---: | ---: |
| Full VN1 | 52.73 | 51.33 |
| Full MAE | 48.79 | 48.78 |
| Full signed bias | 0.99 | 1.33 |
| Client 0 trusted-label VN1 | 51.90 | 50.27 |
| Client 0 trusted-label MAE | 46.57 | 47.43 |
| Client 0 trusted-label bias | -1.12 | 1.68 |
| Other 45 clients VN1 | 53.12 | 52.62 |
| Other 45 clients MAE | 49.38 | 49.11 |
| Other 45 clients signed bias | 1.56 | 1.17 |

**Kết luận được báo cáo:** E9.1 helped theo ngưỡng đã đóng băng; Full VN1 giảm mean 0.82 điểm ở validation và 1.40 điểm ở test, với cả ba seed đều cải thiện Full VN1 ở mỗi split.

MAE Full thay đổi rất ít ở test (48.79 xuống 48.78); bias signed tăng từ 0.99 lên 1.33, vì vậy gain VN1 không được mô tả như một cải thiện MAE lớn.

### Quarterly MAE/VN1 của cặp E9.1

Nguồn gán tuần dự báo vào quarter theo thứ Hai; lỗi tuần được gộp trong từng origin-quarter bằng trọng số doanh thu thật; VN1 quý là quarterly MAE + trị tuyệt đối quarterly bias, rồi trung bình qua origins.

Các quarter có dưới ba origins được đánh dấu; mọi origin chạm quarter đều là partial horizon nếu chân trời 13 tuần cắt qua biên quarter.

| Split | Quarter | Origins đóng góp | Partial origins | Full MAE Before → After | Full VN1 Before → After |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation | 2022Q1 | 1, ít hơn 3 | 1 | 49.19 → 48.82 | 50.74 → 49.53 |
| Validation | 2022Q2 | 2, ít hơn 3 | 2 | 52.15 → 52.08 | 56.49 → 55.23 |
| Validation | 2022Q3 | 2, ít hơn 3 | 2 | 53.44 → 53.17 | 61.34 → 60.50 |
| Validation | 2022Q4 | 2, ít hơn 3 | 2 | 55.49 → 55.49 | 63.79 → 64.31 |
| Validation | 2023Q1 | 1, ít hơn 3 | 1 | 56.84 → 56.62 | 81.60 → 81.11 |
| Test | 2023Q1 | 1, ít hơn 3 | 1 | 48.98 → 49.14 | 51.26 → 51.78 |
| Test | 2023Q2 | 2, ít hơn 3 | 2 | 51.89 → 51.74 | 55.93 → 55.21 |
| Test | 2023Q3 | 2, ít hơn 3 | 2 | 48.54 → 48.41 | 54.00 → 52.64 |
| Test | 2023Q4 | 2, ít hơn 3 | 2 | 51.85 → 51.70 | 56.43 → 56.45 |
| Test | 2024Q1 | 1, ít hơn 3 | 1 | 63.25 → 63.93 | 89.84 → 91.68 |

Các quarterly điểm trên đều dựa trên 1–2 origins nên chỉ mô tả; partial horizons có thể kéo metric quý qua biên thời gian.

Báo cáo nguồn có quarterly breakdown riêng cho Client 0 trusted labels và Other 45 clients; chúng được giữ nguyên tại bảng đầy đủ trong [báo cáo paired V0/V1/V2](2026-12-02_final_old_split_v1_v2_tables.md), không nội suy hoặc cộng lại ở đây.
#### Quarterly của Client 0 và Other 45 trong paired E9.1

Các giá trị dưới đây cũng được chép từ bảng nguồn; mỗi dòng có dưới ba origins và được xem là mô tả.

| Split | Quarter | Scope | Origins | Partial origins | MAE Before → After | VN1 Before → After |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Validation | 2022Q1 | Other 45 | 1 | 1 | 49.19 → 48.82 | 50.74 → 49.53 |
| Validation | 2022Q2 | Other 45 | 2 | 2 | 52.15 → 52.08 | 56.49 → 55.23 |
| Validation | 2022Q3 | Client 0 trusted | 1 | 2 | 65.33 → 65.67 | 88.28 → 87.54 |
| Validation | 2022Q3 | Other 45 | 2 | 2 | 52.56 → 52.26 | 62.41 → 61.46 |
| Validation | 2022Q4 | Client 0 trusted | 2 | 2 | 55.32 → 54.84 | 68.99 → 68.09 |
| Validation | 2022Q4 | Other 45 | 2 | 2 | 56.42 → 56.53 | 68.57 → 68.74 |
| Validation | 2023Q1 | Client 0 trusted | 1 | 1 | 46.32 → 46.42 | 48.11 → 48.22 |
| Validation | 2023Q1 | Other 45 | 1 | 1 | 59.46 → 59.16 | 90.81 → 90.17 |
| Test | 2023Q1 | Client 0 trusted | 1 | 1 | 50.11 → 48.61 | 55.47 → 50.34 |
| Test | 2023Q1 | Other 45 | 1 | 1 | 48.67 → 49.28 | 50.11 → 52.17 |
| Test | 2023Q2 | Client 0 trusted | 2 | 2 | 39.07 → 39.23 | 41.51 → 45.00 |
| Test | 2023Q2 | Other 45 | 2 | 2 | 56.14 → 55.94 | 61.42 → 61.86 |
| Test | 2023Q3 | Client 0 trusted | 2 | 2 | 41.40 → 43.97 | 58.40 → 54.88 |
| Test | 2023Q3 | Other 45 | 2 | 2 | 50.94 → 49.99 | 54.14 → 52.67 |
| Test | 2023Q4 | Client 0 trusted | 2 | 2 | 44.87 → 45.26 | 52.05 → 58.07 |
| Test | 2023Q4 | Other 45 | 2 | 2 | 53.57 → 53.29 | 57.81 → 56.93 |
| Test | 2024Q1 | Client 0 trusted | 1 | 1 | 49.74 → 53.05 | 81.49 → 91.77 |
| Test | 2024Q1 | Other 45 | 1 | 1 | 66.25 → 66.34 | 91.69 → 91.66 |

Các ô Client 0 validation ở 2022Q1 và 2022Q2 không có vì chưa đạt biên trusted-label; không điền giá trị thay thế.

## 5. V2: nhánh nhãn tin cậy Client 0

E12 chỉ đổi dự báo GBM của Client 0 bằng cách dùng hàng huấn luyện thuộc nhãn Client 0 được xem là tin cậy qua biên nhân quả; các dự báo của 45 client còn lại giống V1 từng byte.

| Split / scope | Metric | Before: V1 | After: V2 |
| --- | --- | ---: | ---: |
| Validation, n=4 | Full VN1 | 57.16 | 57.42 |
| Validation, n=4 | Full MAE | 51.34 | 51.11 |
| Validation, n=4 | Full bias | -5.82 | -6.31 |
| Validation, Client 0 trusted | VN1 | 78.94 | 69.78 |
| Validation, Client 0 trusted | MAE | 62.22 | 59.24 |
| Validation, Client 0 trusted | Bias | 16.72 | 10.54 |
| Validation, Other 45 | VN1 | 59.18 | 59.18 |
| Validation, Other 45 | MAE | 50.63 | 50.63 |
| Validation, Other 45 | Bias | -8.54 | -8.54 |
| Test, n=4 | Full VN1 | 51.33 | 51.31 |
| Test, n=4 | Full MAE | 48.78 | 48.68 |
| Test, n=4 | Full bias | 1.33 | 0.85 |
| Test, Client 0 trusted | VN1 | 50.27 | 49.11 |
| Test, Client 0 trusted | MAE | 47.43 | 46.95 |
| Test, Client 0 trusted | Bias | 1.68 | -0.50 |
| Test, Other 45 | VN1 | 52.62 | 52.62 |
| Test, Other 45 | MAE | 49.11 | 49.11 |
| Test, Other 45 | Bias | 1.17 | 1.17 |

Client 0 descriptive VN1 giảm rõ, nhưng Full VN1 validation tăng 0.26 điểm; test giảm 0.03 điểm, các seed có dấu trái chiều và độ lớn dưới ngưỡng 0.30.

Kết luận chính thức của paired report là không kết luận cho V2; không thay V1.

### Quarterly của E12 (V1 → V2)

Các giá trị được chép từ bảng paired cuối. Mỗi quarter có dưới ba origins; các quarter là những lát cắt horizon chạm qua biên quý. Không diễn giải như bằng chứng độc lập.

| Split | Quarter | Scope | Origins | Partial origins | MAE Before → After | VN1 Before → After |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Validation | 2022Q1 | Full / Other 45 | 1 | 1 | 48.82 → 48.82 | 49.53 → 49.53 |
| Validation | 2022Q2 | Full / Other 45 | 2 | 2 | 52.08 → 52.08 | 55.23 → 55.23 |
| Validation | 2022Q3 | Full | 2 | 2 | 53.17 → 52.88 | 60.50 → 60.74 |
| Validation | 2022Q3 | Client 0 trusted | 1 | 2 | 65.67 → 60.96 | 87.54 → 74.18 |
| Validation | 2022Q3 | Other 45 | 2 | 2 | 52.26 → 52.26 | 61.46 → 61.46 |
| Validation | 2022Q4 | Full | 2 | 2 | 55.49 → 55.18 | 64.31 → 65.28 |
| Validation | 2022Q4 | Client 0 trusted | 2 | 2 | 54.84 → 53.46 | 68.09 → 67.22 |
| Validation | 2022Q4 | Other 45 | 2 | 2 | 56.53 → 56.53 | 68.74 → 68.74 |
| Validation | 2023Q1 | Full | 1 | 1 | 56.62 → 56.28 | 81.11 → 81.52 |
| Validation | 2023Q1 | Client 0 trusted | 1 | 1 | 46.42 → 44.70 | 48.22 → 46.68 |
| Validation | 2023Q1 | Other 45 | 1 | 1 | 59.16 → 59.16 | 90.17 → 90.17 |
| Test | 2023Q1 | Full | 1 | 1 | 49.14 → 48.99 | 51.78 → 50.92 |
| Test | 2023Q1 | Client 0 trusted | 1 | 1 | 48.61 → 47.94 | 50.34 → 49.51 |
| Test | 2023Q1 | Other 45 | 1 | 1 | 49.28 → 49.28 | 52.17 → 52.17 |
| Test | 2023Q2 | Full | 2 | 2 | 51.74 → 51.83 | 55.21 → 54.73 |
| Test | 2023Q2 | Client 0 trusted | 2 | 2 | 39.23 → 39.52 | 45.00 → 45.81 |
| Test | 2023Q2 | Other 45 | 2 | 2 | 55.94 → 55.94 | 61.86 → 61.86 |
| Test | 2023Q3 | Full | 2 | 2 | 48.41 → 48.42 | 52.64 → 53.53 |
| Test | 2023Q3 | Client 0 trusted | 2 | 2 | 43.97 → 43.96 | 54.88 → 56.44 |
| Test | 2023Q3 | Other 45 | 2 | 2 | 49.99 → 49.99 | 52.67 → 52.67 |
| Test | 2023Q4 | Full | 2 | 2 | 51.70 → 51.75 | 56.45 → 56.59 |
| Test | 2023Q4 | Client 0 trusted | 2 | 2 | 45.26 → 45.47 | 58.07 → 58.44 |
| Test | 2023Q4 | Other 45 | 2 | 2 | 53.29 → 53.29 | 56.93 → 56.93 |
| Test | 2024Q1 | Full | 1 | 1 | 63.93 → 64.67 | 91.68 → 94.41 |
| Test | 2024Q1 | Client 0 trusted | 1 | 1 | 53.05 → 57.10 | 91.77 → 106.81 |
| Test | 2024Q1 | Other 45 | 1 | 1 | 66.34 → 66.34 | 91.66 → 91.66 |

## 6. Nhánh ML khác

Bảng dưới chỉ ghi số old validation/test được nêu minh thị trong báo cáo nguồn; chỗ không có metric tương ứng được giữ là không báo cáo.

| Nhánh | Lý do và thay đổi đơn yếu tố | Gate/phạm vi old split | Before → After đã báo cáo | Quarterly MAE/VN1, origins | Kết luận trong nguồn |
| --- | --- | --- | --- | --- | --- |
| Hurdle E9.2 | Tách xác suất bán `p` và mức bán dương `mu`; thay một Poisson regressor bằng classifier × positive-only regressor. | Cùng 4 origins validation; cần cải thiện Full VN1 ít nhất 0.10 điểm và qua các gate ổn định preregistered. | Full VN1 58.12 → 58.23; MAE 51.63 → 51.79. Client 0 mô tả 83.99 → 79.67; Other 45 60.35 → 60.28. | Không được báo cáo trong old-split section của nguồn. | Did not help; validation Full VN1/MAE xấu đi. Không chấm test theo cổng của report. [E9.2](2026-11-30_e9_2_hurdle_component.md) |
| Leaf regularization E9.3 | Tăng `min_samples_leaf` từ 100 lên 400 để giảm phương sai nhóm client được xem là overfit. | Paired old validation, 4 origins; gate chính cho client target và stability. | Full VN1 58.12 → 58.15; Client 0 mô tả 83.99 → 80.44; Other 45 60.35 → 60.27. Target pooled VN1 71.18 → 71.08. | Không được báo cáo trong old-split section của nguồn. | Did not help; full-panel score không cải thiện, target pooled không qua gate. Không có test score trong report. [E9.3](2026-11-30_e9_3_leaf_regularization.md) |
| Recency weighting E9.4 | Giảm trọng số origin huấn luyện cũ để hạn chế drift; chỉ đổi quy tắc sample weight. | Paired old validation, 4 origins; cùng data/model/scorer ngoài decay. | Full VN1 58.12 → 57.95; Full MAE 51.63 → 51.34; Other 45 VN1 60.35 → 59.93; Client 0 được báo cáo mô tả nhưng không tin cậy. | Không được báo cáo trong old-split section của nguồn. | Không đạt cổng ổn định preregistered trong báo cáo; test không được chấm. [E9.4](2026-11-30_e9_4_recency_weight.md) |
| Dense fresh rows E9.11 | Thêm off-grid recent origins vào partial training rows, so với E9.1; chỉ thay mật độ hàng mới. | Old validation ghi 4 origins; kiểm tra leave-one-year là một gate. | Control E9.1 → E9.11: Full VN1 57.23 → 56.89; Full MAE 51.24 → 51.34; Client 0 mô tả 80.40 → 78.46; Other 45 59.26 → 58.81. | Không được báo cáo trong old-split section của nguồn. | Did not help theo nguồn vì gate leave-2022 thất bại; không chấm test. [E9.11](2026-11-30_e9_11_fresh_rows_extension.md) |
| Client 18 population E9.8 | Thay GBM component global bằng GBM học riêng Client 18; các thành phần khác cố định. | Old validation, 4 origins; gate riêng Client 18 cùng điều kiện bảo vệ toàn panel. | Full VN1 57.23 → 57.73; Client 18 69.18 → 73.73; Other 45 59.26 → 59.91. | Không được báo cáo trong old-split section của nguồn. | Did not help; nhánh target và toàn panel xấu đi, bị dừng trước test. [E9.8](2026-11-30_e9_8_client18_pop_results.md) |
| Event-week feature E7.1 | Thêm 4 feature sự kiện xác định trước để mô tả spike theo lịch; không đổi thành phần blend khác. | Old validation, 4 origins; gate target Client 18 và leave-one-season. | Full VN1 58.12 → 57.95; MAE 51.63 → 51.71; Other 45 60.35 → 60.05; Client 18 71.19 → 73.34. | Không được báo cáo trong old-split section của nguồn. | Did not help; Client 18 validation và leave-one-season gate thất bại. Không chấm test. [E7.1](2026-11-29_e7_1_event_week_flag.md) |
| K-means feature | Thay feature nhóm Syntetos-Boylan trong GBM bằng nhãn K-means, K=4; trọng số blend vẫn routing theo nhóm cũ. | Same-seed report cho old validation/test, 4 origins mỗi tập. | Full VN1 val 58.12 → 57.81; Client 0 không đủ điều kiện validation; Other 45 60.35 → 59.96. Test Full 52.14 → 51.70; Client 0 50.19 → 48.93 (3 origins); Other 45 52.89 → 52.43. | Không được báo cáo trong old-split section của nguồn. | Report không chọn K-means làm feature cuối; kết quả test chỉ được chép theo report cũ, không dùng để thiết kế. [K-means](thi_nghiem_kmeans_feature.md) |
| Two-stage routing Client 0 | Thay riêng GBM output Client 0 bằng classifier × positive-revenue regressor; 45 client khác và các thành phần blend giữ nguyên. | Old split, 4 validation và 4 test origins; paired baseline tính lại trong cùng job. | Full VN1 val 58.12 → 58.23; Other 45 60.35 → 60.35; test Full 52.14 → 52.23; Client 0 test 50.19 → 49.90 (3 origins); Other 45 52.89 → 52.89. | Không được báo cáo trong old-split section của nguồn. | Client 0 riêng tốt hơn trên test cũ nhưng Full VN1 xấu đi ở cả hai split; không được chọn làm headline. [Routing](thi_nghiem_tron_nhom_routing_client0.md) |
| Trộn Chronos theo nhóm | Đổi công thức trộn theo nhóm và đồng thời bật `include_dormant=True` cho GBM, nên không cô lập được một yếu tố. | Old split được báo cáo, nhưng paired design bị confounded. | Full VN1 val v2 64.27 → 64.98; test 55.62 → 52.51. | Không được báo cáo trong old-split section của nguồn. | Không kết luận tác động nhân quả riêng của blending; không dùng 52.51 làm baseline cuối. [Báo cáo trộn](thi_nghiem_tron_theo_nhom_chronos.md) |
| Trend/seasonality theo kho | Tách tăng trưởng cùng tập chuỗi, thêm độ phủ 52–64 tuần và co seasonality chuỗi trẻ về profile kho; chỉ số này xuất hiện trong một báo cáo 9 khối, không phải paired old split. | Không có metric tách theo bốn old validation và bốn old test origins trong báo cáo này. | Không được báo cáo trong tài liệu nguồn cho old split. | Không được báo cáo theo old split. | Không so sánh với kết quả old split. [Thí nghiệm Client 0 3–4](thi_nghiem_client0_3_4.md) |
| Loss/age calibration Client 0 | Thử Gamma/Tweedie cho tầng dương và nhiều hiệu chỉnh theo tuổi, trong môi trường scikit-learn 1.6.1/LightGBM 4.6.0 theo 9 khối. | Không cùng old split paired protocol; không có metric tách đủ cho 4+4 origins. | Không được báo cáo trong tài liệu nguồn cho old split. | Không được báo cáo theo old split. | Không dùng để xếp hạng old split. [Loss và tuổi](thi_nghiem_client0_age_loss.md) |

Một báo cáo lịch sử về E9.1 legacy GBM ghi rõ trạng thái quarantined/non-decision-grade; báo cáo khác ghi bị loại trước đo vì không xác minh được bundle an toàn.

Các kết quả đó không được trộn với final paired V0/V1; final pair ở mục 4 là nguồn được ưu tiên cho kết luận old split.

### Cold-start

Báo cáo cold-start định nghĩa điểm nhóm cho bốn mốc test 2023, nhưng các hướng thử được chọn trên bốn old-validation origins và chỉ một hướng được chấm test sau khi báo cáo cho phép.

| Thử nghiệm | Lý do / thay đổi | Old validation Before → After | Test 2023 được báo cáo | Quarterly MAE/VN1, origins | Kết luận |
| --- | --- | --- | --- | --- | --- |
| Co dự báo về mức nhóm | Shrink chuỗi mới về mức nhà bán hàng/kho. | Nhóm tuổi 1–25 tuần: cây trộn 80.4, co 88.2; điều kiện validation không đạt. | Tổng 54.45 → 54.54; nhánh được chấm một lần theo báo cáo. | Không được báo cáo trong các báo cáo old split. | Did not help theo nguồn. |
| kNN analog | Mượn chân trời sau từ các chuỗi cũ giống vài tuần đầu. | Cây trộn 77.9, kNN + cây 79.2; cổng cần tốt hơn ít nhất 2 điểm không đạt. | Không chấm. | Không được báo cáo trong các báo cáo old split. | Validation-only, không được chọn. |
| Chronos-2 | Dùng mô hình nền tảng cho chuỗi tuổi 2–25 tuần. | Cây trộn 77.9, cấu hình Chronos-2 trộn tốt nhất 78.8; cổng không đạt. | Không chấm. | Không được báo cáo trong các báo cáo old split. | Validation-only, không được chọn. |
| kNN chuẩn hóa kiểu RAFT | Thêm chuẩn hóa mức, điều chỉnh mùa vụ và trọng số tương tự. | Cây trộn 77.9, kNN + cây 77.0; gain 0.9, nhỏ hơn ngưỡng 2. | Không chấm. | Không được báo cáo trong các báo cáo old split. | Validation-only, không được chọn. |
| Hiệu chỉnh seasonality trong kNN | Thêm seasonal adjustment, giữ các bước còn lại được tối ưu riêng trong report. | kNN một mình 91.5 → 85.7; kNN + cây 78.3 → 77.0. | Không chấm riêng. | Không được báo cáo trong các báo cáo old split. | Có ích trong validation của kNN nhưng không vượt gate tổng thể. |

Báo cáo cold-start ước lượng nhóm chưa ra mắt và ngủ đông có thể đóng góp điểm VN1 tổng, nhưng cho biết quy tắc dự báo 0 khiến VN1 nhóm luôn 200; tài liệu khuyến nghị đọc phần đóng góp thay vì so trực tiếp điểm nhóm.

Không đưa ra suy luận mới từ các test metrics cold-start; số liệu trên chỉ chép kết quả được báo cáo.

## 7. Deep learning

Các báo cáo DL old-validation dùng bốn origins năm 2022; Client 0 được đánh dấu không đáng tin cậy ở split này.

Thí nghiệm so ModernTCN và TimeXer qua các thay đổi target scaling, loss, input features và độ mới của training data; nhánh LSTM riêng so direct/recursive/final-state decoding trên subset năm origins được mô tả trong report.

Báo cáo ghi best DL Full VN1 trên old validation là 70.10 cho TimeXer R1a, so với 58.12 của blend reference; cổng DL-to-blend fail khoảng 12 điểm.

Mức tốt nhất khác nhau giữa từng rung và kiến trúc; các kết quả DL không được huấn luyện/chấm đủ để thay GBM blend, không có test score đủ điều kiện để nêu.

| Nhánh DL | Lý do / yếu tố | Old-validation metric được báo cáo | Quarterly MAE/VN1, origins | Kết luận |
| --- | --- | --- | --- | --- |
| ModernTCN/TimeXer ladder | Kiểm tra scale-free target, Poisson loss, static/calendar covariates và recent training data từng bước. | Best Full VN1 70.10; blend reference 58.12. | Không được báo cáo trong old-split section của nguồn. | Không đạt gate với khoảng cách hai chữ số. |
| Rung LSTM | So direct, recursive và final-state multi-output head. | Best subset LSTM được báo cáo vẫn thấp hơn GBM ở cùng subset; số full old split khác không được báo cáo đầy đủ tại đây. | Không được báo cáo trong old-split section của nguồn. | Không chứng minh được lợi thế của recursive decoding. |
| DL blend | Kiểm tra DL như thành phần bổ sung cho GBM. | Full VN1 old validation: 64.05 cho GBM control và 58.08 cho final group blend theo section kết luận của report. | Không được báo cáo trong old-split section của nguồn. | DL blend 64.05 không vượt blend 58.08; không chọn. |

Quarterly MAE/VN1 chi tiết cho DL không được báo cáo như một bảng hoàn chỉnh theo old-split four-origin comparison trong các nguồn đã dùng; không suy ra từ forecast.

## 8. Trend, mùa vụ và hướng ứng dụng

Các báo cáo feature cho biết pipeline hiện tại đã có lag, rolling mean/dispersion, trend, intermittency, tuổi, giá, horizon, lịch, seasonality, client/warehouse/product aggregates và demand class.

Vì vậy, các đề xuất feature mới cần thể hiện thông tin tăng thêm so với 54 feature sẵn có; E7.1 event flag không qua gate old validation.

K-means không được giữ làm nhãn feature; thay đổi công thức blending lịch sử bị confounded bởi thay đổi tập train của GBM.

Báo cáo mô tả practical direction là giữ bản trộn ổn định, chỉ đưa vào thay đổi có paired Before/After trên cùng origin và giữ riêng nhánh Client 0 khi có cơ sở về label trust.

E8.1 momentum 13/52 không có kết quả cuối được báo cáo trong nguồn Markdown đã rà soát.

Không đề xuất hoặc thực thi thí nghiệm mới trong bản tổng hợp này.

## 9. Hạn chế, thiếu hụt và khác biệt nguồn

Old validation và test chỉ có bốn origins mỗi bộ; trong E9.1 quarter table, mọi quarterly cell chỉ có 1–2 origins và đều là partial horizons.

Client 0 validation label chỉ có hai origins đóng góp ở paired E9.1; test có bốn origins, nhưng quarterly breakdown vẫn sparse.

Một số báo cáo cũ dùng scikit-learn 1.6.1, LightGBM, seed 0 hoặc protocol 57 origins/9 blocks; không thể xem chúng tương đương với final synchronized run scikit-learn 1.8.0.

Báo cáo `2026-12-02_legacy_gbm_e91_paired.md` tự ghi quarantined/non-decision-grade; báo cáo đăng ký ngày trước đó ghi experiment excluded before measurement.

Do đó, nếu metric legacy E9.1 khác với bảng final V0/V1, ưu tiên paired final run ở [bảng V0/V1/V2](2026-12-02_final_old_split_v1_v2_tables.md) và [preregistration/execution report](2026-12-02_final_old_split_run.md); các report legacy kia không dùng làm bằng chứng.

Quarterly MAE/VN1 cùng số origins và partial-horizon counts chỉ được chép cho paired V1/V0 và V2/V1 vì bảng final old-split có số liệu này. Với các nhánh cũ, quarterly metric được đánh dấu “Không được báo cáo” trong bảng tương ứng nếu nguồn old-split được dẫn không có bảng đó; không suy ra từ forecast hoặc từ test.

Khi không có split, scope hoặc metric cụ thể được ghi, báo cáo này dùng đúng câu: “Không được báo cáo trong tài liệu nguồn”.

## 10. Nguồn Markdown đã dùng

- [Final old-split protocol và leakage gates](2026-12-02_final_old_split_run.md).
- [Final paired V0/V1/V2 metrics và quarterly tables](2026-12-02_final_old_split_v1_v2_tables.md).
- [Mô tả dataset, đơn vị, ví dụ và luồng bảng dài](giai_thich_dataset_vn1.md).
- [E9.2 hurdle](2026-11-30_e9_2_hurdle_component.md), [E9.3 regularization](2026-11-30_e9_3_leaf_regularization.md), [E9.4 recency weights](2026-11-30_e9_4_recency_weight.md), [E9.11 dense fresh rows](2026-11-30_e9_11_fresh_rows_extension.md).
- [E9.8 Client 18 branch](2026-11-30_e9_8_client18_pop_results.md), [E12 trusted-label branch](2026-11-30_e12_client0_tl_results.md), [E7.1 event feature](2026-11-29_e7_1_event_week_flag.md), [K-means feature](thi_nghiem_kmeans_feature.md).
- [Client 0 routing within final group blend](thi_nghiem_tron_nhom_routing_client0.md), [group blend comparison](thi_nghiem_tron_theo_nhom_chronos.md).
- [Cold-start overview](cold_start/bao_cao.md), [shrinkage](cold_start/co_du_bao.md), [analog kNN](cold_start/knn.md), [Chronos-2](cold_start/chronos2.md), [normalized kNN](cold_start/knn_chuan_hoa.md).
- [Deep-learning GPU rerun](2026-11-30_dl_v2_gpu_rerun.md).
- [Client 0 alternative loss and age branches](thi_nghiem_client0_age_loss.md), [growth and seasonality branch](thi_nghiem_client0_3_4.md).

## 11. Kết luận

Trong phạm vi old split và bằng chứng paired cuối, E9.1 là thay đổi duy nhất được xác nhận ổn định qua ba seed, được đánh giá trên đầy đủ bốn validation origins và bốn test origins.

V1 là kết quả tốt nhất được hỗ trợ bởi tài liệu đã chốt: blend nhóm đã công bố cộng E9.1; V2 vẫn exploratory và không có gain Full VN1 đủ lớn để đổi SOTA.

Các nhánh hurdle, regularization, recency, Client 18 population, event flag và các phương án cold-start không qua cổng old validation hoặc không có test score được phép báo cáo.

Các phép đo hai tầng Client 0, K-means và blending theo nhóm có kết quả old test trong report, nhưng không đánh bại V1 ở Full VN1 paired cuối hoặc có thiết kế bị confounded.

Không có quarter-level insight nào được suy ra từ các origin ít hơn ba; bảng quý là mô tả sparse, không phải bằng chứng độc lập.
