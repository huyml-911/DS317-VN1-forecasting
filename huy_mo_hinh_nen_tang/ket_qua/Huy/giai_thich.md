# Giải thích từng mô hình đã chạy (họ nen_tang, Huy)

Mọi mô hình đều chạy trên Kaggle T4, ở 8 mốc, theo hướng dẫn chạy chung. Điểm là điểm VN1 (MAE% + |Bias%|), tính từng kỳ rồi lấy trung bình 4 kỳ. Số liệu lấy từ `ket_qua.csv`; riêng dòng cuối lấy từ `so_sanh_cong_bang.csv`. Mốc so sánh là naive, đạt 65,38 trên test.

**ChronosBolt_small** (zero_shot)
- Cách dự báo: chia lịch sử doanh thu của chuỗi cho mức trung bình của nó, cắt thành từng đoạn 16 tuần, rồi đưa qua bộ mã hóa T5. Bộ giải mã trả thẳng 9 phân vị cho cả 13 tuần, và lấy phân vị 0,5 làm dự báo.
- Vì sao chọn: đây là mô hình nền tảng một biến, nhẹ, chạy zero-shot. Nó làm mốc trong họ, để thấy Chronos-2 hơn nhờ phần nào.
- Kết quả: test 59,59, hơn naive 5,8 điểm. Bias là -9,2%, vì phân vị 0,5 của chuỗi thưa luôn nằm thấp, và độ lệch này cộng thẳng vào điểm.

**Chronos2** (zero_shot)
- Cách dự báo: đưa cả một lô chuỗi vào bộ mã hóa cùng lúc. Group attention cho các chuỗi trong lô tham chiếu lẫn nhau. Mô hình trả 21 phân vị cho 13 tuần, và lấy phân vị 0,5 làm dự báo.
- Vì sao chọn: đây là mô hình đầu bảng fev-bench, và là mô hình duy nhất trong AutoGluon chạy đủ ba nhánh.
- Kết quả: test 56,99, tốt nhất trong các bản dùng `history_start`. MAE% đạt 47,9, thấp hơn naive 7,8 điểm. Nhưng bias -9,1% làm mất phần lớn lợi thế đó.

**Chronos2_co_gia** (bien_phu)
- Cách dự báo: như Chronos2, nhưng đưa thêm giá quá khứ và giá 13 tuần tới. Giá tới được giữ bằng giá cuối cùng trước mốc.
- Vì sao chọn: đây là cách dùng duy nhất đưa được giá, biến phụ chính của VN1, vào mô hình nền tảng.
- Kết quả: tốt nhất trên validation (68,64) nhưng test là 57,28, gần như bằng bản không có giá (56,99). Lý do là giá tương lai giữ phẳng thì không mang thông tin mới.

**Chronos2_tinh_chinh** (tinh_chinh)
- Cách dự báo: học thêm một lớp LoRA trên lịch sử VN1 đến trước mỗi mốc (tinh chỉnh lại ở cả 8 mốc), rồi dự báo như bản zero-shot.
- Vì sao chọn: để đo tinh chỉnh có kéo mô hình về đúng đặc điểm của VN1 hay không.
- Kết quả: test 61,60, kém zero-shot 4,6 điểm. MAE% tốt nhất (46,8), nhưng bias xuống -14,8%, vì hàm mất mát phân vị kéo dự báo của chuỗi thưa về gần 0.

**Chronos2, lịch sử từ tuần bán đầu tiên** (zero_shot, `so_sanh_cong_bang.csv`)
- Cách dự báo: như Chronos2, nhưng ngữ cảnh bắt đầu từ tuần đầu tiên chuỗi có bán. Ngữ cảnh này giữ cả giai đoạn số liệu phẳng của nhà bán hàng 0, thay vì cắt ở `history_start_week`.
- Vì sao chọn: đây là cách Nixtla dùng cho VN1. Nó là cấu hình tốt nhất theo validation của họ nền tảng trong so sánh công bằng (8 cấu hình).
- Kết quả: validation 63,22, test 55,16, bias -6,9%. Mô hình có thêm tuần để học mức bán, nên dù số liệu bị làm phẳng vẫn có ích. Tuy vậy GBM được cho cùng lịch sử cũng tốt lên tương tự (test 56,62).
