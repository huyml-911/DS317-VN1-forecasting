# Kết quả chạy bổ sung, 24/11/2026

Toàn bộ pipeline được chạy lại từ 5 file CSV gốc bằng `python run_all.py`. Môi trường ghi trong `requirements_khoa_phien_ban.txt` (Python 3.13.18, scikit-learn 1.9.1), trên máy 2 nhân, 7 GB RAM. Từng lần chạy được ghi trong `reports/nhat_ky_thuc_nghiem.csv`. Kết quả của lần chạy lại để riêng ở `reports/chay_lai_2411/`, không ghi đè bản gốc.

Phần này do Claude (trợ lý AI) chạy theo yêu cầu của Khiêm, nên cần khai báo trong phụ lục báo cáo.

## Kết luận

1. **Pipeline tái lập được bằng một lệnh**, mất khoảng 45 phút.
   - Phần làm sạch và các phương pháp không dùng học máy (naive, trung bình 13 tuần, TSB, Croston) cho ra đúng từng chữ số như bản gốc.
   - Phần mô hình cây lệch vì khác phiên bản thư viện. Điểm test của bản cải tiến (seed 0) là 55,62 ở bản gốc và 56,70 ở lần chạy lại.
   - Điểm bài toán cuộc thi (Phase 2) là 45,57% ở bản gốc và 48,79% ở lần chạy lại. Hạng 1 của cuộc thi là 46,37%, nên chưa đủ căn cứ để ghi là "hơn hạng 1".
   - Bảng so sánh đầy đủ: `so_sanh_chay_lai.csv`.
2. **Điểm bản cải tiến qua 5 seed** (`nhieu_seed/tong_hop_seed.csv`). Điểm VN1 càng thấp càng tốt.

   | Tập | Trung bình | Thấp nhất – cao nhất |
   |---|---|---|
   | Kiểm tra | 55,21 | 54,42 – 56,70 |
   | Xác thực | 64,77 | 64,47 – 65,25 |
   | Naive trên tập kiểm tra | 65,38 | (không đổi theo seed) |

   - Mô hình hơn naive khoảng 10 điểm, lớn hơn nhiều so với mức dao động giữa các seed.
   - Dao động dồn vào quý 4/2023 (từ 63,9 đến 73,2).
   - Các số 54,45, 55,62 và 56,70 nhóm từng có nằm gọn trong khoảng 5 seed này. Nghĩa là các số đó là cùng một mô hình, chỉ khác seed hoặc môi trường.
   - Báo cáo nên ghi trung bình 5 seed kèm khoảng thấp nhất – cao nhất. Không kết luận một cách tốt hơn cách khác khi phần chênh không vượt rõ mức dao động giữa các seed.
3. **Tỷ lệ trộn theo nhóm không ổn định.**
   - smooth: 4/5 seed dùng 100% mô hình cây; bản gốc của Huy dùng 0,75 mô hình + 0,25 naive.
   - erratic: 4/5 seed dùng 100% mô hình cây.
   - lumpy và new: đổi giữa các seed.
4. **Rò rỉ do điền giá ngược không đáng kể** (`dien_gia_nguoc_theo_moc.csv`).
   - Chỉ 0,14% dòng huấn luyện dính giá lấy từ tương lai; mỗi mốc có 2–22 chuỗi, phần lớn là chuỗi mới.
   - Bỏ hết các chuỗi này thì điểm test chỉ đổi từ 56,70 thành 56,64.
5. **Làm giàu đặc trưng (23 → 54 đặc trưng), đo trên một mô hình trung bình, không trộn** (`nhieu_seed/truoc_sau_lam_giau.json`).
   - Tập xác thực: 64,56 → 64,45.
   - Tập kiểm tra: 58,76 → 57,52.
6. **Mức quan trọng đặc trưng** (`nhieu_seed/muc_quan_trong.csv`). Đo tại mốc 2023-10-09: xáo trộn ngẫu nhiên giá trị của cả một họ đặc trưng rồi xem MAE% tăng bao nhiêu điểm.

   | Họ đặc trưng | MAE% tăng khi xáo trộn |
   |---|---|
   | Lịch sử doanh thu của chuỗi | +39,4 |
   | Trạng thái bán | +5,9 |
   | Mùa vụ và lịch | +5,2 |
   | Nhà bán hàng / kho / sản phẩm | +3,5 |
   | Giá | −0,7 (không giúp) |

7. **Mùa vụ rõ ở cấp tổng nhưng gần như không có ở từng chuỗi** (`phan_ra_acf.csv`, hai hình `fig_phan_ra_tong.png`, `fig_acf.png`).
   - Cấp tổng: độ mạnh mùa vụ 0,91; tự tương quan (ACF) ở độ trễ 52 tuần là 0,43.
   - Cấp từng chuỗi (3.893 chuỗi): trung vị ACF ở độ trễ 52 tuần ≈ 0; chỉ 16% chuỗi có giá trị có ý nghĩa.
   - Vì vậy đặc trưng mùa vụ nên lấy ở cấp tổng hoặc cấp nhà bán hàng.
8. **Đánh giá thêm, seed 0** (`do_do_theo_quy.csv`, `quy_doi_tien.csv`).
   - RMSE: 3.703.
   - MASE trung vị theo chuỗi: 0,77, trong khi naive là 0,66. Tính theo trọng số doanh thu thì mô hình là 3,28, naive là 3,42.
   - Ở cấp nhà bán hàng × quý, phần dự báo thiếu bằng 4,0% doanh thu và phần dự báo dư bằng 8,4%. Riêng quý 4/2023, phần dư lên tới 17,5%.
   - Chi phí = c_thiếu × thiếu + c_dư × dư; hai hệ số c_thiếu, c_dư do nhóm chọn.
9. **Bảng cách ly** (`bang_cach_ly_tom_tat.csv`): 38.961 ô vi phạm ít nhất một luật, chiếm 4,8% số ô có bán, thuộc 2.745 chuỗi.

## File

| File | Nội dung | Script |
|---|---|---|
| `tu_dien_du_lieu.md`, `.csv` | Từ điển dữ liệu thô, bảng sạch và 54 đặc trưng, có cột thời điểm biết giá trị | `bo_sung/10` |
| `dien_gia_nguoc_theo_moc.csv`, `dien_gia_nguoc.json` | Số chuỗi dính giá tương lai ở từng mốc | `bo_sung/11` |
| `bang_cach_ly.csv`, `bang_cach_ly_tom_tat.csv` | Ô vi phạm luật R3, R6–R9 kèm cách xử lý | `bo_sung/12` |
| `phan_ra_acf.*`, `fig_phan_ra_tong.png`, `fig_acf.png` | Phân rã xu hướng – mùa vụ, tự tương quan | `bo_sung/13` |
| `nhieu_seed/` | 5 seed, mức quan trọng đặc trưng, trước/sau làm giàu | `bo_sung/14` |
| `do_do_theo_quy.csv`, `quy_doi_tien.csv`, `danh_gia_mo_rong.json`, `fig_quy_doi_tien.png` | MAE, RMSE, MASE, quy đổi sai số ra tiền, phần dư | `bo_sung/15` |
| `so_sanh_chay_lai.csv` | Số bản gốc so với lần chạy lại | `bo_sung/16` |
| `du_bao_xac_thuc_v2.parquet` | Dự báo trên 4 mốc xác thực 2022 (từng thành phần và bản trộn), để hiệu chỉnh khoảng dự báo mà không đụng tập kiểm tra | `bo_sung/17` |

## Chạy lại

Chạy trong thư mục `VN1/huy-forecasting/`:

```
pip install -r requirements_khoa_phien_ban.txt
python run_all.py
python bo_sung/10_tu_dien_du_lieu.py
python bo_sung/11_kiem_tra_dien_gia_nguoc.py
python bo_sung/12_bang_cach_ly.py
python bo_sung/13_phan_ra_acf.py
python bo_sung/14_nhieu_seed.py
python bo_sung/15_danh_gia_mo_rong.py
python bo_sung/16_so_sanh_chay_lai.py --goc <thư mục reports bản gốc>
python bo_sung/17_xuat_du_bao_xac_thuc.py
```

`run_all.py` mất khoảng 45 phút. Mỗi seed của `14` mất khoảng 17 phút.
