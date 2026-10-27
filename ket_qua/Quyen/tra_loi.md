# Trả lời: họ học sâu (Quyền)

Mọi con số lấy từ `ket_qua.csv` (cột ghi trong ngoặc), là điểm VN1 x 100 trung bình 4 kỳ kiểm tra 2023 trừ khi ghi khác.
Chi tiết, cách đo và hình: `bao_cao.md`.

## 1. Mỗi mô hình đã chạy hoạt động thế nào (vào gì, ra gì)?

Chung cho mọi mô hình: **vào** 52 tuần doanh thu gần nhất của một chuỗi (biến thể "+ giá" thêm 52 tuần giá quá khứ), **ra** 13 số là doanh thu 13 tuần tới, sinh một lần.
Không tự tạo lag hay đặc trưng; một mô hình học chung cả 15.053 chuỗi; huấn luyện lại ở mỗi mốc.

- **xLSTM (RNN, NeurIPS 2024)**: đọc 52 tuần lần lượt, mỗi tuần cập nhật một bộ nhớ ma trận qua cổng mũ (nhớ thêm bao nhiêu, quên bao nhiêu), trạng thái cuối qua MLP ra 13 tuần. 239.426 tham số (`so_tham_so`), kiểm tra 66,7 (`diem_vn1_test`).
- **ModernTCN (CNN, ICLR 2024)**: cắt 52 tuần thành 13 đoạn 8 tuần, bộ lọc 1 chiều nhân lớn trượt dọc các đoạn để bắt mẫu kéo dài vài tuần, rồi lớp tuyến tính ra 13 tuần. 48.525 tham số, kiểm tra 69,3.
- **TiDE (MLP, TMLR 2023)**: nối cả cửa sổ 52 tuần thành một vector, qua các khối fully-connected có nối tắt (mã hóa rồi giải mã) ra 13 tuần; giá (nếu có) được nén còn 4 số mỗi tuần rồi nối vào. 664.197 tham số, kiểm tra 67,0.
- **TimeXer (Transformer, NeurIPS 2024)**: cắt 52 tuần thành 13 patch 4 tuần + 1 token toàn cục; attention cho mỗi patch tự chọn patch khác cần nhìn; token toàn cục đọc chuỗi giá (biến phụ) qua cross-attention. 428.557 tham số, kiểm tra 62,4.
- **Chronos-2 (Transformer nền tảng, 2025)**: không học trên VN1; nhận toàn bộ lịch sử (và giá), trả 9 phân vị cho mỗi tuần trong 13 tuần, lấy trung vị hoặc trung bình làm dự báo. 119,5 triệu tham số, kiểm tra 57,8.

## 2. Nhánh nào tốt nhất? Thua cây của Vy bao nhiêu điểm?

Trong 4 nhánh tự huấn luyện, **Transformer (TimeXer) tốt nhất trên kiểm tra: 62,4** (`diem_vn1_test`), **thua cây 3,1 điểm** (cây GBM v2 một mô hình 59,2; thua bản cây trộn theo nhóm 55,6 là 6,8 điểm).
Nhưng nếu chọn đúng quy tắc (theo xác thực, không nhìn kiểm tra), nhánh được chọn là **CNN (ModernTCN, xác thực 75,4 `diem_vn1_val`)**, kiểm tra 69,3, **thua cây 10,1 điểm** và thua cả naive (65,4).
Hai thứ hạng đổi chiều nhau, và khoảng cách giữa các nhánh (62-69) cùng cỡ dao động giữa các mốc của một mô hình, nên không nhánh nào thắng rõ ràng; cả họ thua cây 3-10 điểm.
Ngoài 4 nhánh: mô hình nền tảng **Chronos-2 + giá đạt 56,5, tốt hơn cây một mô hình 2,7 điểm**, chỉ kém cây trộn 0,9 điểm (nhưng trên xác thực kém cây: 69,1 so với 64,0).

Lưu ý: chưa có `ket_qua/Vy/` trong kho; "cây" ở đây là GBM v2 của `scripts/07_forecast_v2.py`, cùng mốc và cùng hàm chấm.

## 3. Ở nhóm intermittent, dự báo có bị trơn quanh giá trị trung bình không?

**Có.**
Với ModernTCN, độ dao động 13 tuần của dự báo là **0,33** (`intermittent_cv_du_bao`) so với **0,66** của thực tế (`intermittent_cv_thuc_te`), tức chỉ bằng một nửa.
60% số tuần thực tế bằng 0 (`intermittent_ty_le_tuan_thuc_te_0`), nhưng **79%** trong số đó vẫn được dự báo dương (`intermittent_tuan_0_bi_du_bao_duong`); TimeXer 92%, Chronos-2 100%.
Hệ quả: nhóm intermittent 99,8 điểm (`diem_vn1_intermittent`) so với cây 84,4 và naive 84,8.

Ba chuỗi minh họa: `hinh_intermittent_1.png`, `hinh_intermittent_2.png`, `hinh_intermittent_3.png` (mốc 2023-10-09): ModernTCN cho một đường gần phẳng hoặc tăng đều, ở mức vài trăm đến 2.700 mỗi tuần, trong khi thực tế nhảy giữa 0 và 6.000-14.000.

## 4. Thêm biến giá tốt lên bao nhiêu điểm?

**Gần như không, có khi xấu đi.**

- TiDE: 67,0 → 67,4, **xấu đi 0,4 điểm** (`diem_vn1_test` của `tide`, `tide_gia`).
- TimeXer: 62,4 → 65,7, **xấu đi 3,3 điểm**.
- Chronos-2: 57,8 → 56,5, tốt hơn 1,3 điểm, nhưng một phần do khác kiểu dự báo điểm; cùng lấy trung vị thì tốt hơn 1,4 điểm, cùng lấy trung bình thì xấu đi 0,8 điểm.

Chỉ dùng được giá quá khứ: giá tương lai không biết trước, và trong VN1 giá chỉ ghi ở tuần có bán nên dùng giá tương lai sẽ làm lộ đáp án.

## 5. Khoảng trống: họ này còn thiếu gì khi áp vào VN1?

- **Khoảng trống kỹ thuật**: không mô hình hóa riêng "có bán hay không" và "bán bao nhiêu". Hàm mất mát điểm (MAE/MSE) trên chuỗi nhiều số 0 cho dự báo trơn và lệch âm: mọi mô hình tự huấn luyện có Bias từ -7,6% đến -15,2% (`bias_pct_test`), trong khi cây +5,8%. Cần đầu ra phân phối có khối lượng tại 0 (Tweedie, negative binomial, hurdle).
- **Khoảng trống ứng dụng**: VN1 thiếu biến phụ biết trước tương lai (giá kế hoạch, khuyến mãi, lịch), thứ mà các mô hình như TiDE, TimeXer được thiết kế để khai thác; chỉ có giá quá khứ và chỉ ghi khi có bán, nên thêm giá không giúp (TimeXer xấu đi 3,3 điểm).

## 6. Gợi ý cho phương pháp đề xuất

**Lấy**: Chronos-2 làm một thành phần trong tổ hợp theo nhóm. Nó không cần huấn luyện, chạy 1-2 phút, tốt nhất ở nhóm smooth (39,1 so với cây 42,5, `diem_vn1_smooth`) và new (81,0 so với 90,8), và lệch ngược dấu với cây (-7,9% so với +5,8%) nên trộn có thể bù độ lệch.
`du_bao_chronos2_gia.parquet` có cả mốc xác thực (cột `tap = val`) để Đăng học tỷ lệ trộn mà không đụng mốc kiểm tra.
Thêm hai bài học huấn luyện: chuẩn hóa theo cả chuỗi trước mốc (không theo cửa sổ), và trọng số mẫu theo mức doanh thu (giúp 5,4 điểm trên xác thực).

**Vá**: không giao nhóm intermittent và lumpy cho học sâu dùng hàm mất mát điểm (lumpy 109-122 điểm so với cây 90,3); giữ cây/TSB ở đó hoặc dùng đầu ra Tweedie/hurdle.
Hiệu chỉnh độ lệch âm theo nhóm trên mốc xác thực nếu dùng học sâu.
Ghi rõ rủi ro nhiễm dữ liệu của Chronos-2 (VN1 công khai từ 2024, mô hình ra 10/2025, chưa xác nhận được).
