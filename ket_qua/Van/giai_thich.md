# Giải thích từng mô hình đã chạy – họ thống kê cổ điển

Người làm: Vân. Mỗi mô hình 3 dòng: (1) cách biến lịch sử thành dự báo, (2) vì sao chọn, (3) vì sao điểm cao/thấp, kèm số.

Quy ước chung cho mọi mô hình bên dưới:

- **Vào:** lượng bán (số lượng) từng tuần của **một** chuỗi, từ tuần đầu có lịch sử đến tuần ngay trước mốc T. Mô hình không thấy chuỗi khác, không thấy giá.
- **Ra:** số lượng dự báo cho 13 tuần T … T+12, cắt về 0 nếu âm, rồi **× giá gần nhất của chuỗi** để ra doanh thu.
- Mỗi mốc khớp lại từ đầu (8 mốc). Điểm = điểm VN1 = MAE% + |Bias%|, tính từng kỳ 13 tuần rồi lấy trung bình 4 kỳ; thấp hơn là tốt hơn.
- Điểm Naive: **73,67 validation / 65,38 test**. Khớp với results.json của nhóm, nhưng điểm validation **khác số 63,0 trong đề** (xem tra_loi.md, mục 0).

---

## Nhánh mốc

**Naive**
1. Lấy lượng bán tuần T−1 (tuần cuối đã biết) làm dự báo cho cả 13 tuần.
2. Chọn làm mốc, mọi mô hình phải vượt nó.
3. Test 65,38, gần như không lệch (Bias trung bình −0,4%) và tốt nhất ở nhóm erratic (80,5). Nhưng 54% chuỗi bị dự báo 0 cả 13 tuần chỉ vì tuần cuối không bán; nó cũng không bắt được mùa vụ (kỳ 01/2023 lệch +18,6%, kỳ 10/2023 lệch −19,0%).

**SeasonalNaive (cùng tuần năm trước)**
1. Dự báo tuần T+h = lượng bán tuần T+h−52 (cùng tuần năm trước). Chuỗi chưa đủ 52 tuần thì dùng Naive.
2. Chọn để kiểm tra trực tiếp xem lặp lại mùa vụ năm trước có giúp gì không.
3. Tệ nhất nhánh, test 86,04. Lượng bán của một tuần năm trước rất nhiễu và không tính đến tăng trưởng (doanh thu 2023 cao hơn 2022 khoảng 15%), nên lệch dương +9,3%. Ở chuỗi ≥ 104 tuần điểm lên tới 110,5.

**WindowAverage13 (trung bình 13 tuần)**
1. Lấy trung bình 13 tuần gần nhất (tính cả các tuần bằng 0) làm dự báo cho cả 13 tuần.
2. Chọn làm mốc trơn hơn Naive, và hợp với nhiều số 0 vì không bao giờ dự báo 0 khi chuỗi còn bán trong quý.
3. Test 70,12. Rất tốt ở smooth (50,1), nhưng ở erratic lệch dương +16% vì một tuần bán đột biến bị kéo dài thành 13 tuần.

## Nhánh làm trơn mũ

**SES – làm trơn mũ đơn, α tự tối ưu**
1. Mức ℓ được cập nhật mỗi tuần: ℓ_t = α·y_t + (1−α)·ℓ_{t−1}, nên tuần càng gần càng nặng. α được chọn riêng cho từng chuỗi để sai số 1 bước trong quá khứ nhỏ nhất. Dự báo 13 tuần = mức cuối (một đường thẳng ngang).
2. Chọn vì chạy được cả với chuỗi rất ngắn, và chính là "viên gạch" bên trong Croston/TSB, nên so được việc tách hai phần có đáng không.
3. Tốt nhất họ trên test: 64,82, hơn Naive 0,56 điểm, và tốt nhất ở smooth (48,1), intermittent (83,1), lumpy (92,5). Trên validation lại kém Naive (73,95 so với 73,67), nên khi chọn bằng validation thì không chọn được nó cho cả bộ.

**AutoETS (không mùa vụ)**
1. Khung không gian trạng thái của Hyndman: với mỗi chuỗi thử các tổ hợp sai số cộng/nhân, có/không xu hướng, xu hướng tắt dần, rồi giữ tổ hợp có AICc nhỏ nhất. Dự báo = mức + xu hướng kéo dài 13 tuần.
2. Chọn để đại diện bản đầy đủ của nhánh (Holt, xu hướng tắt dần). Không bật mùa vụ 52 vì ETS chỉ hỗ trợ chu kỳ ≤ 24 và đa số chuỗi chưa có 2 năm.
3. Test 71,53, kém SES 6,7 điểm. Xu hướng học từ chuỗi ngắn bị kéo dài quá đà, lệch dương +8,1% (erratic +20,9%).

## Nhánh ARIMA

**AutoARIMA (không mùa vụ, p,q ≤ 2)**
1. Với mỗi chuỗi: kiểm định KPSS để chọn số lần lấy sai phân d, rồi tìm từng bước các bậc p (số tuần trước) và q (số sai số trước) theo AICc. Dự báo = tổ hợp tuyến tính của các tuần trước và sai số trước, chạy tiếp 13 bước.
2. Chọn vì là cách duy nhất làm ARIMA tự động trên 15.053 chuỗi × 8 mốc. Giới hạn p,q ≤ 2 và dùng ước lượng xấp xỉ để giảm thời gian từ ~2,5 giờ xuống 1,6 giờ. SARIMA 52 và ARIMAX có giá bị loại (xem danh_sach.md).
3. Test 75,18, kém Naive 9,8 điểm, lại tốn nhiều thời gian nhất (96,6 phút). Lệch dương +11,8%: sai phân và hằng số trôi kéo dài xu hướng ngắn hạn, nhất là sau đỉnh cuối năm (kỳ 01/2023 lệch +25,9%, điểm 95,3).

## Nhánh cho chuỗi gián đoạn

**CrostonSBA**
1. Tách chuỗi thành 2 dãy chỉ cập nhật ở tuần có bán: z = lượng bán mỗi lần (SES, α = 0,1) và p = số tuần giữa hai lần bán (SES). Dự báo mỗi tuần = 0,95 · z/p (hệ số 0,95 sửa độ lệch của Croston gốc).
2. Chọn vì là bản Croston đã sửa lệch, chuẩn mực cho nhu cầu gián đoạn.
3. Tệ ở intermittent (282,2) và lumpy (252,4), lệch dương +96% ở intermittent. Lý do: z và p chỉ cập nhật khi có bán, nên chuỗi đã ngừng bán vẫn bị dự báo như cũ (27% chuỗi intermittent đang "ngủ đông", tức 26 tuần không bán).

**TSB (α_d = 0,05; α_p = 0,3 – chọn trên validation trong lưới 16 cặp)**
1. Như Croston nhưng thay "khoảng cách giữa hai lần bán" bằng xác suất có bán d, cập nhật **mỗi tuần** (có bán thì d tăng, không bán thì d giảm). Dự báo = d · z.
2. Chọn vì nó sửa đúng lỗi của Croston: xác suất d tự giảm dần về 0 khi chuỗi ngừng bán.
3. Test 70,35. Đã sửa được lỗi của Croston (intermittent 97,7 so với 282,2; lệch còn −8,9%), nhưng vẫn kém SES (83,1) vì VN1 chấm theo MAE: dự báo "trung bình mỗi tuần" rải đều lên cả những tuần bán 0, nên MAE cao.

**ADIDA**
1. Gộp chuỗi theo khối (độ dài khối = khoảng cách trung bình giữa hai lần bán) để bớt số 0, dự báo chuỗi đã gộp bằng SES, rồi chia đều lại về từng tuần.
2. Chọn để đại diện hướng "gộp thời gian" của nhánh gián đoạn.
3. Test 69,94. Gộp làm mất tín hiệu tuần gần nhất, nên ở kỳ 01/2023 (sau đỉnh cuối năm) lệch +27,3% (điểm 102,8).

**IMAPA**
1. Như ADIDA nhưng gộp ở nhiều độ dài khối (1, 2, …, khoảng cách trung bình), dự báo ở từng mức rồi lấy trung bình.
2. Chọn vì kết hợp nhiều mức gộp thường ổn định hơn chọn một mức (Petropoulos & Kourentzes 2015).
3. Tốt nhất nhánh gián đoạn ở test: 69,80, intermittent 87,9 (nhỉnh hơn Naive 88,4). Vẫn kém SES 5 điểm vì cùng nhược điểm với ADIDA.

## Ghép trong họ

**ThongKe_chon_theo_nhom**
1. Với mỗi nhóm kiểu nhu cầu, chọn mô hình có điểm VN1 validation thấp nhất của nhóm đó: smooth → Naive, erratic → Naive, intermittent → SES, lumpy → SES. Nhóm của từng chuỗi lấy tại mốc, từ nhom_kieu_nhu_cau.csv.
2. Đây là cách chọn trung thực duy nhất (chỉ nhìn validation), và cho biết chia theo nhóm có giúp họ thống kê không.
3. Test 65,16: hơn Naive 0,22 điểm, tốt nhất họ trên validation (73,30). Nó bỏ lỡ SES ở smooth (test 48,1 so với Naive 55,5) vì trên validation smooth thì Naive nhỉnh hơn (51,7 so với 52,1). Validation 2022 và test 2023 khác nhau, nên cách chọn không ổn định.
