# Báo cáo bổ sung: 2 biến thể thêm theo đề xuất của trưởng nhóm (B2 và B3)

Gửi kèm `ket_qua_gui_lai.zip` bản đầy đủ (13 biến thể, 312 dòng kết quả). Zip này thay thế bản zip gửi lần trước. Phần B0, A1, A2, A3, B1, B4 không chạy lại, giữ nguyên số của lần trước.

## 1. Đã làm gì

Theo đề xuất, thêm mỗi kịch bản còn thiếu một biến thể có lý do rõ:

| Kịch bản | Biến thể thêm | Lý do (của đề xuất) |
|---|---|---|
| B2 Ngoại lai | Chỉ thay đột biến ngoài tuần 47–51, giữ đột biến mùa cao điểm | Đột biến mùa cao điểm là nhu cầu thật |
| B3 Chung hay riêng | Chia hai mô hình: bán đều, và bán thưa cùng hàng mới | Nằm giữa một mô hình chung và năm mô hình riêng |

Chạy đủ 3 seed × 8 quý (4 xác thực 2022 và 4 kiểm tra 2023) = 24 lượt mỗi biến thể, cùng hàm chấm VN1, cùng ngưỡng nhiễu 0,8, cùng cách ghép cặp với bản gốc như các biến thể trước. Bản gốc chạy lại vẫn khớp số cũ (bản trộn kiểm tra 52,14, GBM 56,62, Chronos-2 55,16; xác thực 58,12, 58,08, 63,22).

## 2. Các quyết định chốt trước khi chạy

Cả ba điểm dưới đây được chốt trước khi có kết quả của biến thể mới, để không chọn theo kết quả.

| Quyết định | Chốt | Căn cứ |
|---|---|---|
| Khoảng tuần giữ đột biến | Tuần ISO 47–51 | Đúng con số trong đề xuất. Không đổi sang khoảng khác sau khi đã xem số đột biến từng tuần, vì như vậy là dò ngưỡng |
| Đột biến ngoài khoảng đó thay bằng | Trung bình 13 tuần trước | Biến thể B2 có xác thực thấp nhất theo luật BT6 (58,13, so với 58,27 của kẹp ngưỡng). Biến thể mới chỉ đổi một thứ so với biến thể đó là phạm vi tuần được sửa |
| "Bán đều" và "bán thưa" | Bán đều: smooth và erratic. Bán thưa hoặc mới: intermittent, lumpy và new | Phân loại Syntetos–Boylan chia theo mức thường xuyên của lần bán. Smooth và erratic đều bán thường xuyên, chỉ khác độ dao động. Đề xuất ghi hàng mới vào nhóm thứ hai |

Chi tiết cài đặt:
- B2: tuần đột biến vẫn xác định theo luật cũ (số lượng lớn hơn 20 lần trung vị các tuần có bán trước đó của chuỗi). Biến thể mới chỉ bỏ qua những tuần thuộc ISO 47–51. Trong 2.438 tuần đột biến, 1.019 tuần (41,8%) nằm trong mùa được giữ, 1.419 tuần còn lại bị thay. Tuần 47–51 chỉ chiếm 10,9% lịch.
- B3: mô hình thứ nhất huấn luyện trên hàng smooth và erratic, mô hình thứ hai trên intermittent, lumpy và new. Cùng cấu hình GBM, cùng cột (kể cả cột nhóm), cùng seed. Hàng thuộc nhóm không đủ dữ liệu vẫn dùng mô hình chung của bản gốc như B3 cũ.
- Mã: ba chỗ sửa nhỏ trong `kich_ban/chay_kich_ban.py` (thêm bản dữ liệu giữ đột biến mùa, cho phép gộp nhóm, thêm hai dòng khai báo biến thể). Logic của các biến thể cũ không đổi. Chạy bằng `--chi B2 B3`, chỉ 48 lượt mới được huấn luyện, mất 24 phút.

## 3. Kết quả

Điểm VN1 bản trộn. Chênh lệch là biến thể trừ bản gốc, ghép cặp theo seed và quý, âm là tốt hơn. Bản gốc: xác thực 57,98, kiểm tra 52,73.

| Biến thể | VN1 xác thực | Chênh | Số quý tốt hơn | Chênh lumpy xác thực | VN1 kiểm tra | Chênh kiểm tra | Chênh lumpy kiểm tra | Kết luận theo luật |
|---|---|---|---|---|---|---|---|---|
| B2 giữ đột biến 47–51, thay phần còn lại (mới) | 57,88 | −0,10 | 2/4 | +2,60 | 52,90 | +0,17 | +1,88 | Không có ích (trong ngưỡng nhiễu) |
| B2 thay mọi đột biến bằng trung bình 13 tuần | 58,13 | +0,14 | 2/4 | +2,97 | 52,76 | +0,03 | +6,56 | Không có ích (trong ngưỡng nhiễu) |
| B2 kẹp mọi đột biến về 20 lần trung vị | 58,27 | +0,28 | 1/4 | +2,69 | 52,19 | −0,54 | +5,45 | Không có ích (trong ngưỡng nhiễu) |
| B3 hai mô hình (mới) | 58,20 | +0,22 | 1/4 | +1,49 | 51,70 | −1,03 | −1,54 | Không có ích (trong ngưỡng nhiễu) |
| B3 một mô hình, bỏ cột nhóm | 57,91 | −0,07 | 3/4 | −0,12 | 52,98 | +0,25 | −0,68 | Không có ích (trong ngưỡng nhiễu) |
| B3 năm mô hình riêng | 59,22 | +1,24 | 1/4 | +4,99 | 51,31 | −1,42 | +0,68 | Không có ích (tệ hơn bản gốc) |

Chênh xác thực theo từng seed: B2 mới −0,26 / −0,20 / +0,15; B3 hai mô hình −0,03 / −0,02 / +0,71. Dấu đổi giữa các seed, đúng với mức "trong ngưỡng nhiễu".

## 4. Nhận xét

**B2, giữ đột biến mùa cao điểm.**
- Điểm tổng gần như không đổi (−0,10 trên xác thực, trong ngưỡng nhiễu 0,8).
- Giả thuyết cần kiểm tra là việc sửa đột biến mùa vụ làm nhóm lumpy tệ đi. Bằng chứng **lẫn lộn**:
  - Trên xác thực, giữ lại 1.019 tuần đột biến mùa cao điểm chỉ kéo chênh lumpy từ +2,97 xuống +2,60, vẫn tệ hơn bản gốc khoảng 2,6 điểm.
  - Trên kiểm tra, lumpy cải thiện rõ: chênh lumpy +1,88, so với +6,56 và +5,45 của hai biến thể B2 cũ. Quý kiểm tra cuối (mốc 2023-10-09) dự báo đúng vào mùa cao điểm.
- Đọc chung: giữ đột biến mùa vụ có thể giảm thiệt hại ở lumpy, nhất là khi kỳ dự báo trùng mùa cao điểm. Nhưng tập dùng để chọn (xác thực) không cho thấy điều đó, nên chưa đủ để kết luận. Điểm theo nhóm dao động mạnh hơn điểm tổng, cần đọc thận trọng.
- Điểm tổng kiểm tra đi ngược chiều rất nhỏ (+0,17), không có gì để kết luận. Dù giữ hay sửa đột biến, cũng không biến thể B2 nào hơn bản gốc (bản gốc giữ nguyên mọi đột biến).

**B3, hai mô hình.**
- Đúng như dự đoán của đề xuất, kết quả nằm giữa hai cực: xác thực +0,22, so với −0,07 của một mô hình và +1,24 của năm mô hình.
- Gộp ba nhóm ít dữ liệu vào một mô hình giảm thiệt hại ở lumpy từ +4,99 xuống +1,49, nhưng vẫn không hơn một mô hình chung.
- Điểm kiểm tra đi theo hướng tốt hơn (−1,03), cùng hướng với năm mô hình riêng (−1,42), nhưng xác thực lại đi ngược. Theo luật BT6, điểm kiểm tra chỉ để xem có đi cùng chiều không, không dùng để chọn. Xác thực và kiểm tra bất đồng nên không có cơ sở kết luận hai mô hình tốt hơn.

**Kết luận chung.** Không biến thể nào trong 13 biến thể đạt "có ích" theo luật đã chốt. Giữ nguyên mô hình cuối.

## 5. Lưu ý khi đọc

- Hai biến thể này được thêm **sau khi** đã xem kết quả của lần chạy đầu. Tức là có thêm hai phép so sánh sau khi biết kết quả. Vì cả hai đều không vượt ngưỡng nên điều này không làm đổi kết luận, nhưng vẫn cần ghi rõ. Trong bảng, hai biến thể được ghi chú "thêm sau khi xem kết quả".
- Nhãn **(chọn)** trong bảng tổng hợp tính tự động theo xác thực thấp nhất của từng kịch bản. Ở B2 nhãn chuyển sang biến thể mới (57,88, so với 58,13), nhưng chênh lệch 0,25 nằm trong ngưỡng nhiễu và kết luận vẫn là "không có ích". Ở B3 nhãn vẫn ở biến thể "một mô hình, bỏ cột nhóm".
- Mô hình cuối có dao động theo seed: kiểm tra 52,73 ± 0,66 và xác thực 57,98 ± 0,25 (trung bình 3 seed). Số 52,14 là seed 0.
- Kiểm tra rò rỉ (204/204 cột × mốc giống hệt khi ghi đè dữ liệu tương lai) và các phần A1, A2, A3, B1, B4, Chronos-2 đồng hành giữ nguyên từ lần chạy trước. Biến thể mới không thêm cột đặc trưng nào, nên không thay đổi kết quả kiểm tra này.
- Chạy trên scikit-learn 1.8.0. Bản 1.9.0 cho số khác (bản trộn kiểm tra 53,34) và làm lỗi biến thể "năm mô hình riêng".

## 6. Các file

- `BANG_TONG_HOP.md`, `bang_tong_hop.csv`: bảng tổng hợp 13 biến thể.
- `ket_qua_chi_tiet.csv`: 312 dòng (13 biến thể × 3 seed × 8 quý).
- `nhat_ky.txt`: nhật ký của cả hai lần chạy. Lần chạy bổ sung bắt đầu ở cuối file, gồm các dòng `B3_hai_mo_hinh` và `B2_thay_ngoai_mua`.
- Các file còn lại (A1, A2, A3, kiểm tra rò rỉ, Chronos-2 đồng hành) giữ nguyên.
