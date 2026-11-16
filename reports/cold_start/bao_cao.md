# Báo cáo cold-start (Quyền)

Phạm vi: chuỗi có ít hoặc không có lịch sử bán tại mốc dự báo (chưa ra mắt, mới 1-25 tuần, nhà bán hàng 0 bị cắt lịch sử) và chuỗi ngủ đông.
Điểm là điểm VN1 x 100 (MAE% + |Bias%|), thấp hơn là tốt hơn.
"Tuổi" là số tuần có lịch sử trước mốc dự báo.
"Cây trộn" là dự báo hiện tại của nhóm: với nhóm new là 0,75 cây + 0,25 naive.

## 1. Kết luận

**Giữ nguyên cách dự báo hiện tại cho cold-start.**
Bốn hướng cải tiến đã thử đều không vượt cây trộn theo điều kiện đặt trước.
Phần cold-start chiếm khoảng 18% doanh thu 2023, nhưng trần cải thiện thực tế chỉ khoảng 1-1,5 điểm trên 54,5, và ở mốc dự báo thật 2024-01-08 gần như không còn chuỗi cold-start.

## 2. Vấn đề lớn cỡ nào (4 mốc kiểm tra 2023, cây trộn)

| Nhóm | Chuỗi mỗi mốc | % doanh thu | Điểm nhóm | Đóng góp vào MAE tổng |
|---|---:|---:|---:|---:|
| Chưa ra mắt (tuổi 0) | 1.915 | 2,2% | 200,0 | 2,2 (4%) |
| Nhà bán hàng 0, dưới 26 tuần | 262 | 5,6% | 57,4 (gộp) | 2,9 (6%) |
| Mới 1-12 tuần | 1.090 | 4,8% | 85,3 | 3,6 (7%) |
| Mới 13-25 tuần | 1.054 | 5,8% | 78,5 | 3,9 (8%) |
| Ngủ đông (26 tuần trở lên không bán) | 1.808-2.717 | 0,13-0,22% | 200,0 | dưới 0,2 |
| 26 tuần trở lên (để so sánh) | 10.731 | 81,5% | 50,8-56,2 | 37,4 (75%) |

Chuỗi ngủ đông nằm trong nhóm "26 tuần trở lên", nên hai dòng này chồng nhau; các dòng còn lại không chồng nhau.
Điểm nhóm là trung bình 4 mốc, trừ nhà bán hàng 0 dùng điểm gộp theo doanh thu vì nhóm này chỉ lớn ở một mốc.
Điểm 200 của nhóm chưa ra mắt và ngủ đông không phải do mô hình sai.
Hai nhóm này được dự báo 0 theo quy tắc, nên MAE = 100% và Bias = -100%, cộng lại luôn bằng 200.
Thứ ảnh hưởng điểm tổng là cột đóng góp, không phải điểm nhóm.

## 3. Trần cải thiện

| Giả định (không đạt được, chỉ để đo chỗ trống) | Điểm tổng 2023 |
|---|---:|
| Hiện tại | 54,5 |
| Biết đúng mức bán thật của chuỗi mới 1-12 tuần | 52,9 |
| Biết đúng mức bán thật của chuỗi mới 1-25 tuần | 50,7 |

"Biết đúng mức" nghĩa là biết đúng trung bình 13 tuần tới nhưng vẫn dự báo phẳng.
Không phương pháp nào đạt được trần này; mức cải thiện thực tế đáng kỳ vọng khoảng 1-1,5 điểm.

## 4. Bốn hướng đã thử

Quy tắc chung: chọn tham số trên 4 mốc xác thực 2022; chỉ chấm kiểm tra 2023 nếu đạt điều kiện đặt trước trên xác thực.

| # | Hướng | Ý tưởng | Xác thực 2022 (cây trộn = 77,9*) | Điều kiện | Kiểm tra 2023 |
|---|---|---|---:|---|---|
| 1 | Co về mức nhóm | Kéo dự báo chuỗi non về mức trung bình của nhà bán hàng và kho | 88,2 (cây 80,4*) | Không đạt | Đã chấm: điểm tổng 54,45 lên 54,54 (tệ đi 0,2%) |
| 2 | kNN tương tự | Lấy 13 tuần tiếp theo của các chuỗi cũ có vài tuần đầu giống nhất | 79,2 | Không đạt | Không chấm |
| 3 | Chronos-2 | Mô hình nền tảng, thêm bản học chéo giữa chuỗi mới và chuỗi cũ | 78,8 | Không đạt | Không chấm |
| 4 | kNN chuẩn hóa kiểu RAFT (ICML 2025) | Như 2, thêm chuẩn hóa mức, hiệu chỉnh mùa vụ, trọng số theo độ giống | 77,0 | Không đạt (cần tốt hơn 2 điểm, được 1,0) | Không chấm |

\* Hướng 1 tính trên tuổi 1-25; hướng 2-4 tính trên tuổi 2-25 nên cây trộn là 77,9.

Thí nghiệm phụ cho nhà bán hàng 0: dùng mức bán trong giai đoạn số liệu phẳng (trước 2022-08-29) làm điểm xuất phát.
Trên xác thực 2022 (chỉ 2 mốc có doanh thu), nhóm này cải thiện từ 133,1 xuống 57,9, nhưng điểm tổng 2023 chỉ đổi -0,06 vì vấn đề này chỉ còn ở mốc 2023-01-09.
Script của thí nghiệm này chưa đưa vào kho.

## 5. Phát hiện chính

| # | Phát hiện | Bằng chứng |
|---|---|---|
| 1 | Cây trộn đã làm tốt với chuỗi non; các cách "mượn thông tin" từ chuỗi khác không thêm được gì | Cả 4 hướng đều thua hoặc chỉ hơn trong phạm vi nhiễu |
| 2 | Chuỗi chưa ra mắt không dự báo được bằng dữ liệu VN1 | 0 trên 1.139.262 tuần trước ra mắt có giá; không có thuộc tính sản phẩm |
| 3 | Chuỗi ngủ đông không đáng đầu tư | 85% vẫn bằng 0 trong 13 tuần tới; trần dưới 0,4 điểm tổng |
| 4 | Mô hình học sâu và Chronos-2 dùng một mình kém hơn naive với chuỗi 1-12 tuần | Bảng theo tuổi trong `danh_gia_theo_tuoi.md` |
| 5 | Hiệu chỉnh mùa vụ là bước duy nhất có ích trong kNN; so hình dạng (kiểu RAFT) hại nặng với chuỗi ngắn | kNN một mình 91,5 xuống 85,7 khi có mùa vụ; 125,5 khi so hình dạng |
| 6 | Cây dự báo thấp chuỗi non ở nửa sau 2022 | Bias -15% (mốc 2022-07) và -27% (mốc 2022-10); chưa điều tra |
| 7 | Mốc dự báo thật không có cold-start | Ở 2024-01-08 không còn chuỗi chưa ra mắt, không chuỗi nào dưới 13 tuần tuổi |
| 8 | Obsolescence (chuỗi đang bán rồi tắt hẳn trong 13 tuần tới) có trần 1,25 điểm, nhưng không đoán trước được | Mỗi mốc 2023 có 1.424-2.164 chuỗi như vậy; nếu biết trước và dự báo 0 thì điểm tổng 54,45 xuống 53,20. Quy tắc "k tuần liên tiếp không bán thì giảm dự báo" chỉ cải thiện 0,03 điểm trên xác thực 2022 (cần 0,3), nên không chấm 2023. Ngay cả chuỗi đã 13-25 tuần không bán vẫn có 35% bán lại. Bộ phân loại (cây phân loại, thêm tín hiệu cùng sản phẩm ở kho khác và xu hướng nhà bán hàng-kho) có AUC 0,89-0,90, chỉ hơn số tuần không bán một mình (0,875); áp vào dự báo chỉ tốt hơn 0,02 điểm. Trần trên xác thực 2022 (biết trước) cũng chỉ 0,32 điểm |

## 6. Việc còn mở (giao lại cho nhóm)

| Việc | Vì sao | Người phù hợp |
|---|---|---|
| Tìm nguyên nhân chạy lại cây lệch `results.json` 1,2-1,7 điểm (54,45 so với 55,62), trong khi naive khớp đúng | Mức lệch này lớn hơn mọi cải thiện cold-start; cần biết số nào là số chính thức. Đã khoanh vùng: lệch dồn vào mốc 2023-01-09 và nhà bán hàng 0 (60,4 so với 53,8); các mốc và nhóm khác khớp trong khoảng ±1. Chạy lại mốc này khi không cắt giai đoạn phẳng của nhà bán hàng 0 cho 59,6, gần với 58,7 của `results.json`, nên nhiều khả năng `results.json` được tạo trước khi thêm bước cắt giai đoạn phẳng. Chưa khớp tuyệt đối | Người làm cây |
| Tìm nguyên nhân bias âm lớn của cây với chuỗi non ở mốc 2022-07 và 2022-10 | Có thể là lỗi chung của cây, không riêng cold-start | Người làm cây |
| Báo cáo nhóm chưa ra mắt và ngủ đông bằng phần đóng góp vào điểm tổng, không bằng điểm nhóm | Điểm nhóm luôn là 200 theo cách tính, dễ gây hiểu nhầm | Người viết báo cáo chung |

## 7. Minh bạch về việc nhìn tập kiểm tra 2023

| Lần nhìn | Nội dung |
|---|---|
| 1 | Bảng đánh giá theo tuổi của mọi mô hình có sẵn (`danh_gia_theo_tuoi.md`), chỉ đo, không chọn gì |
| 2 | Chấm hướng 1 (co về mức nhóm), một lần |
| 3 | Chấm thí nghiệm phụ nhà bán hàng 0, một lần |

Các hướng 2, 3, 4 không chấm kiểm tra.
Mọi số của cây trong báo cáo này là của lần chạy lại (54,45), không phải `results.json` (55,62).

## 8. File

| File | Nội dung |
|---|---|
| `scripts/12_cold_start_danh_gia.py` → `danh_gia_theo_tuoi.md` | Đánh giá theo tuổi, trần cải thiện |
| `scripts/13_cold_start_co_du_bao.py` → `co_du_bao.md` | Hướng 1 |
| `scripts/14_cold_start_knn.py` → `knn.md` | Hướng 2 |
| `scripts/15_cold_start_chronos2.py` → `chronos2.md` | Hướng 3 |
| `scripts/16_cold_start_knn_chuan_hoa.py` → `knn_chuan_hoa.md` | Hướng 4 |
| `ket_qua/Quyen/Quyen.md` | 3 bài báo 2025-2026 và khoảng trống khi áp vào VN1 |
