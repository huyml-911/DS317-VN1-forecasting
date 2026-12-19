# Kết quả kịch bản bổ sung VN1

Chạy lúc 27/11/2026 18:18, tổng 24 phút; scikit-learn 1.8.0; seed [0, 1, 2]; ngưỡng nhiễu 0,8 điểm. Điểm VN1 = MAE% + |Bias%|, tính từng quý rồi lấy trung bình; càng thấp càng tốt. Chênh lệch = biến thể trừ bản gốc, ghép cặp cùng seed và cùng quý; âm là tốt hơn.

## 1. Bản gốc chạy lại có khớp số cũ không

| Chỉ số | Số cũ | Chạy lại (seed 0) |
|---|---|---|
| VN1 bản trộn, kiểm tra 2023 | 52,14 | 52,14 |
| VN1 GBM, kiểm tra 2023 | 56,62 | 56,62 |
| VN1 Chronos-2, kiểm tra 2023 | 55,16 | 55,16 |
| VN1 bản trộn, xác thực 2022 | 58,12 | 58,12 |
| VN1 GBM, xác thực 2022 | 58,08 | 58,08 |
| VN1 Chronos-2, xác thực 2022 | 63,22 | 63,22 |

Dao động theo seed của bản gốc (trung bình 4 quý, độ lệch chuẩn giữa các seed): kiểm tra 52,73 ± 0,66 (3 seed); xác thực 57,98 ± 0,25 (3 seed)

**Đọc nhanh:** Không biến thể nào có ích theo luật. 

## 2. Các kịch bản B1 đến B4

| Kịch bản | Biến thể | Seed | VN1 xác thực | Chênh | Số quý tốt hơn | Chênh erratic | Chênh lumpy | VN1 kiểm tra | Chênh kiểm tra | Kết luận |
|---|---|---|---|---|---|---|---|---|---|---|
| Bản gốc | Bản gốc: mô hình cuối | 0,1,2 | 57,98 | | | | | 52,73 | | mốc so sánh |
| Điền khuyết giá | Giá không điền, để trống **(chọn)** | 0,1,2 | 57,92 | -0,06 | 2/4 | 0,09 | 0,58 | 52,33 | -0,41 | Không có ích (trong ngưỡng nhiễu) |
| Điền khuyết giá | Giá chỉ điền tới, không điền lui | 0,1,2 | 58,06 | 0,08 | 2/4 | 0,15 | 1,09 | 52,14 | -0,59 | Không có ích (trong ngưỡng nhiễu) |
| Điền khuyết giá | Giá điền bằng trung vị các giá trước đó của chuỗi | 0,1,2 | 57,95 | -0,04 | 2/4 | 0,20 | 0,54 | 51,85 | -0,88 | Không có ích (trong ngưỡng nhiễu) |
| Ngoại lai | Thay tuần đột biến bằng trung bình 13 tuần trước | 0,1,2 | 58,13 | 0,14 | 2/4 | 0,51 | 2,97 | 52,76 | 0,03 | Không có ích (trong ngưỡng nhiễu) |
| Ngoại lai | Kẹp tuần đột biến về 20 lần trung vị | 0,1,2 | 58,27 | 0,28 | 1/4 | 0,08 | 2,69 | 52,19 | -0,54 | Không có ích (trong ngưỡng nhiễu) |
| Ngoại lai | Giữ đột biến tuần 47-51, chỉ thay đột biến ngoài mùa bằng trung bình 13 tuần (thêm sau khi xem kết quả) **(chọn)** | 0,1,2 | 57,88 | -0,10 | 2/4 | 0,05 | 2,60 | 52,90 | 0,17 | Không có ích (trong ngưỡng nhiễu) |
| Chung hay riêng | Một mô hình chung, bỏ cột nhóm **(chọn)** | 0,1,2 | 57,91 | -0,07 | 3/4 | 0,14 | -0,12 | 52,98 | 0,25 | Không có ích (trong ngưỡng nhiễu) |
| Chung hay riêng | Mỗi nhóm kiểu nhu cầu một mô hình | 0,1,2 | 59,22 | 1,24 | 1/4 | 0,01 | 4,99 | 51,31 | -1,42 | Không có ích (tệ hơn bản gốc) |
| Chung hay riêng | Hai mô hình: bán đều (smooth, erratic) và bán thưa hoặc mới (intermittent, lumpy, new) (thêm sau khi xem kết quả) | 0,1,2 | 58,20 | 0,22 | 1/4 | 0,48 | 1,49 | 51,70 | -1,03 | Không có ích (trong ngưỡng nhiễu) |
| Làm giàu (BT6) | Thêm gói N: thông tin nhóm **(chọn)** | 0,1,2 | 57,63 | -0,35 | 3/4 | -0,18 | 0,85 | 52,09 | -0,64 | Không có ích (trong ngưỡng nhiễu) |
| Làm giàu (BT6) | Thêm gói H: giá trị hồi quy | 0,1,2 | 58,49 | 0,51 | 2/4 | 1,35 | 0,06 | 53,00 | 0,27 | Không có ích (trong ngưỡng nhiễu) |
| Làm giàu (BT6) | Thêm cả gói N và gói H | 0,1,2 | 58,72 | 0,74 | 2/4 | 1,74 | 0,53 | 52,92 | 0,19 | Không có ích (trong ngưỡng nhiễu) |

Luật kết luận (chốt trước ở BT6): Có ích khi VN1 xác thực giảm quá ngưỡng nhiễu, tốt hơn ở ít nhất 3/4 quý và kiểm tra đi cùng chiều; Có ích một phần khi điểm tổng trong ngưỡng nhiễu nhưng erratic hoặc lumpy tốt lên quá ngưỡng nhiễu và ở ít nhất 3/4 quý, đồng thời nhóm mục tiêu còn lại không tệ đi quá ngưỡng (điểm theo nhóm dao động mạnh hơn điểm tổng, nên đọc thận trọng); còn lại là Không có ích. Mọi biến thể chạy đủ seed trên cả 8 quý; (chọn) là biến thể có VN1 xác thực thấp nhất của kịch bản, điểm kiểm tra chỉ dùng để xem có đi cùng chiều không.

### Điểm VN1 bản trộn theo tầm dự báo, 4 quý kiểm tra 2023

| Biến thể | Tuần 1-4 | Tuần 5-8 | Tuần 9-13 |
|---|---|---|---|
| Bản gốc: mô hình cuối | 45,93 | 50,00 | 60,32 |
| Một mô hình chung, bỏ cột nhóm | 46,21 | 50,45 | 60,54 |
| Mỗi nhóm kiểu nhu cầu một mô hình | 44,32 | 49,59 | 59,96 |
| Giá không điền, để trống | 45,60 | 49,98 | 59,98 |
| Giá chỉ điền tới, không điền lui | 46,31 | 49,47 | 59,67 |
| Giá điền bằng trung vị các giá trước đó của chuỗi | 45,80 | 49,69 | 59,66 |
| Thay tuần đột biến bằng trung bình 13 tuần trước | 46,27 | 50,13 | 60,15 |
| Kẹp tuần đột biến về 20 lần trung vị | 46,28 | 50,39 | 59,88 |
| Thêm gói N: thông tin nhóm | 45,99 | 49,53 | 59,56 |
| Thêm gói H: giá trị hồi quy | 45,98 | 50,39 | 60,66 |
| Thêm cả gói N và gói H | 46,44 | 50,58 | 60,14 |
| Hai mô hình: bán đều (smooth, erratic) và bán thưa hoặc mới (intermittent, lumpy, new) (thêm sau khi xem kết quả) | 45,06 | 49,81 | 60,35 |
| Giữ đột biến tuần 47-51, chỉ thay đột biến ngoài mùa bằng trung bình 13 tuần (thêm sau khi xem kết quả) | 46,09 | 50,49 | 60,53 |

## 3. A1 Tầm dự báo (bản gốc, 4 quý 2023)

| Tầm | VN1 bản trộn | MAE% | Bias% | VN1 naive |
|---|---|---|---|---|
| tuần 1-4 | 45,93 | 40,93 | -0,53 | 54,63 |
| tuần 5-8 | 50,00 | 47,60 | -0,14 | 67,12 |
| tuần 9-13 | 60,32 | 55,82 | 3,21 | 74,18 |

## 4. A2 Huấn luyện lại (4 quý 2023)

| Cách | VN1 bản trộn | VN1 GBM | Bias% bản trộn |
|---|---|---|---|
| train lại mỗi quý | 52,73 | 57,58 | 0,99 |
| train lại mỗi 2 quý | 51,72 | 55,75 | -0,00 |
| không train lại từ đầu 2023 | 52,30 | 57,10 | 0,43 |

## 5. A3 Che-và-điền giá (che 10% giá đã biết, 5 lần)

| Cách điền | Dùng giá sau đó | Điền được | Sai số doanh thu |
|---|---|---|---|
| Điền tới: giá gần nhất trước đó | không | 98,0% | 5,18% |
| Điền tới rồi lui (cách đang dùng) | có | 99,9% | 5,19% |
| Điền lui: giá gần nhất sau đó | có | 97,9% | 4,93% |
| Nội suy tuyến tính giữa giá trước và sau | có | 99,9% | 4,35% |
| Trung vị các giá đã biết trước đó của chuỗi | không | 98,0% | 9,06% |
| Trung vị giá cùng sản phẩm ở kho khác cùng tuần, thiếu thì điền tới | không | 98,4% | 12,61% |

## 6. Kiểm tra rò rỉ của các cột

204/204 (cột x mốc) giống hệt khi ghi đè số rác lên toàn bộ dữ liệu từ mốc trở đi. Không cột nào nhìn thấy tương lai.

## 7. Chronos-2 có biến đồng hành (BT6 mục 6.4d)

| Tập | Chronos-2 gốc | Có biến đồng hành | Trộn gốc | Trộn với bản đồng hành |
|---|---|---|---|---|
| xác thực | 63,22 | 62,37 | 58,12 | 57,63 |
| kiểm tra | 55,16 | 55,08 | 52,14 | 52,53 |

## Các file

- ket_qua_chi_tiet.csv: một dòng cho mỗi biến thể x seed x mốc (VN1, MAE%, Bias%, điểm theo nhóm, thời gian).
- bang_tong_hop.csv: bảng mục 2 ở dạng số.
- a1_*, a2_*, A3/, kiem_tra_ro_ri.csv, c2_dong_hanh.csv: các mục 3 đến 7.
- nhat_ky.txt: nhật ký chạy. Mô hình từng biến thể nằm ở mo_hinh_kich_ban/ (không cần gửi).
