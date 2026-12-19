# Gói chạy kịch bản bổ sung VN1 (DS317, Nhóm 8)

Gói này chạy lại mô hình cuối của nhóm (điểm VN1 52,14) và các kịch bản bổ sung, trên cùng dữ liệu và cùng cách chấm điểm. Chỉ cần một người chạy, rồi gửi lại một file zip kết quả.

## 1. Máy cần có

| Thứ cần | Ghi chú |
| --- | --- |
| Windows 10 hoặc 11, RAM từ 8 GB | |
| Python 3.11 đến 3.14 | Tải ở python.org. Lúc cài nhớ tick "Add python.exe to PATH". |
| Khoảng 8 GB trống | Thư viện, trọng số Chronos-2 và cache tạm. Cache tự xóa khi chạy xong. |
| Internet | Chỉ cần lúc cài đặt, để tải thư viện và trọng số Chronos-2. |
| Card NVIDIA | Không bắt buộc. Có card thì phần Chronos-2 chạy nhanh hơn. |

## 2. Các bước

1. Giải nén gói vào một thư mục có đường dẫn ngắn, ví dụ `D:\goi_kich_ban_VN1`.
2. Nhấp đúp `cai_dat.bat` (chỉ làm một lần). Dòng cuối in ra `scikit-learn 1.8.0` và `GPU: True` hoặc `False`.
   Nếu máy đã có gói demo VN1, có thể chép thư mục `mo_hinh\chronos-2` của gói demo sang `mo_hinh\` của gói này để khỏi tải lại.
3. Nhấp đúp `chay_thu.bat`. Bản chạy thử dùng rất ít dữ liệu, chỉ để biết máy chạy được. Đúng khi gần cuối có dòng chữ `XONG`.
   Kết quả chạy thử nằm ở `ket_qua_kich_ban_thu\` và không dùng để báo cáo.
4. Chỉnh máy không tự ngủ trong lúc chạy: Settings > System > Power > Sleep chọn Never. Laptop thì cắm sạc.
5. Nhấp đúp `chay_kich_ban.bat` để chạy thật. Nếu bị ngắt (mất điện, lỡ tắt cửa sổ), nhấp đúp lại: script chạy tiếp từ chỗ dừng, phần đã xong được giữ.
6. Gửi lại cho trưởng nhóm file `ket_qua_kich_ban\ket_qua_gui_lai.zip`.

## 3. Script chạy những gì

Quy tắc chung: mỗi biến thể chỉ đổi đúng một thứ so với bản gốc. Chỉ phần GBM được train lại. Chronos-2, naive, TSB và trọng số trộn theo nhóm giữ nguyên. Mọi biến thể được chấm cùng một hàm VN1, trên cùng doanh thu thực tế.

| Mã | Kịch bản | Các biến thể |
| --- | --- | --- |
| B0 | Bản gốc | Mô hình cuối, 3 seed, 4 quý xác thực 2022 và 4 quý kiểm tra 2023 |
| A1 | Tầm dự báo | Chấm theo tuần 1–4, 5–8, 9–13 (cho bản gốc và cho mọi biến thể) |
| A2 | Huấn luyện lại | Train lại mỗi quý (gốc), mỗi 2 quý, không train lại từ đầu 2023 |
| A3 | Che-và-điền giá | Che 10% giá đã biết, điền lại bằng 6 cách, đo sai số |
| B1 | Điền khuyết giá | Không điền; chỉ điền tới; trung vị các giá trước đó của chuỗi (gốc: điền tới rồi lui) |
| B2 | Ngoại lai | Thay tuần đột biến bằng trung bình 13 tuần; kẹp về 20 lần trung vị (gốc: giữ) |
| B3 | Chung hay riêng | Một mô hình không có cột nhóm; mỗi nhóm một mô hình (gốc: một mô hình chung có cột nhóm) |
| B4 | Làm giàu (BT6) | +N thông tin nhóm; +H giá trị hồi quy; +N+H. Kèm kiểm tra rò rỉ và Chronos-2 có biến đồng hành |

Mọi biến thể đều chạy đủ 3 seed trên cả 8 quý: 4 quý xác thực 2022 và 4 quý kiểm tra 2023. Mỗi lần chạy lưu mô hình, dự báo và một dòng điểm.

Cách chọn theo luật đã chốt ở BT6: biến thể được chọn của mỗi kịch bản là biến thể có VN1 xác thực thấp nhất. Điểm kiểm tra chỉ dùng để xem kết quả có đi cùng chiều không.

## 4. Đầu ra

| File hoặc thư mục | Nội dung | Gửi lại? |
| --- | --- | --- |
| `ket_qua_kich_ban\ket_qua_gui_lai.zip` | Gồm toàn bộ các file kết quả bên dưới | **Có** |
| `BANG_TONG_HOP.md` | Bảng tổng hợp và kết luận từng biến thể. Đọc file này trước | Có trong zip |
| `ket_qua_chi_tiet.csv` | Một dòng cho mỗi biến thể x seed x quý: VN1, MAE%, Bias%, điểm theo nhóm | Có trong zip |
| `bang_tong_hop.csv` | Bảng tổng hợp ở dạng số, có cột kết luận | Có trong zip |
| `a1_tam_du_bao.csv`, `a2_huan_luyen_lai.csv`, `A3\` | Kết quả A1, A2, A3 | Có trong zip |
| `kiem_tra_ro_ri.csv` | Cột nào nhìn thấy dữ liệu sau mốc. Đúng là không có cột nào | Có trong zip |
| `c2_dong_hanh.csv` | Chronos-2 gốc so với Chronos-2 có biến đồng hành | Có trong zip |
| `nhat_ky.txt` | Nhật ký chạy | Có trong zip |
| `mo_hinh_kich_ban\` | Mô hình GBM của từng biến thể x seed x quý (.joblib) | Giữ trên máy, gửi khi trưởng nhóm cần |
| `ket_qua_kich_ban\du_bao\` | Dự báo của từng biến thể (.npz) | Giữ trên máy |

## 5. Kiểm tra kết quả đúng chưa

- Mục 1 của `BANG_TONG_HOP.md`: dòng "VN1 bản trộn, kiểm tra 2023" phải gần 52,14. Nếu lệch quá 0,1, báo trưởng nhóm kèm `nhat_ky.txt`.
- Mục 6: phải ghi "Không cột nào nhìn thấy tương lai".
- Phần Chronos-2 có biến đồng hành là phần thêm. Nếu phần này lỗi, script ghi lỗi vào nhật ký, bỏ qua, và vẫn chạy hết phần còn lại.

## 6. Lỗi thường gặp

- **Máy không nhận lệnh `python`:** cài lại Python, tick "Add python.exe to PATH". Các file .bat cũng tự thử lệnh `py -3`.
- **"Không chạy được Chronos-2":** chạy lại `cai_dat.bat` khi có Internet, hoặc chép `mo_hinh\chronos-2` từ gói demo.
- **Cảnh báo scikit-learn khác 1.8.0:** chạy lại `cai_dat.bat`. Không nâng cấp scikit-learn.
- **MemoryError:** đóng bớt ứng dụng, rồi nhấp đúp lại `chay_kich_ban.bat` để chạy tiếp.
- **Hết ổ đĩa:** cần trống khoảng 8 GB.

## 7. Trong gói có gì

| Thư mục | Nội dung |
| --- | --- |
| `clean\vn1_long.parquet` | Dữ liệu VN1 đã làm sạch: 15.053 chuỗi x 183 tuần |
| `mo_hinh\` | Dự báo Chronos-2 đã lưu của 4 quý 2023, trọng số trộn theo nhóm, thông tin mô hình cuối |
| `scripts\`, `thu_nghiem_toi_uu\` | Mã pipeline của mô hình cuối (đặc trưng, huấn luyện, chấm điểm), giữ nguyên |
| `kich_ban\` | `chay_kich_ban.py` chạy B0, A1, A2, B1 đến B4; `a3_che_va_dien.py` chạy A3 |
| `ket_qua_kich_ban\A3\` | Kết quả A3 đã chạy sẵn |
| `cai_dat.bat`, `chay_thu.bat`, `chay_kich_ban.bat`, `requirements.txt` | Cài đặt và chạy |
