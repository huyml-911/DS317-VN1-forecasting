# Bước 2 cold-start: co dự báo về mức của nhóm (nhà bán hàng, kho)

Sinh bởi `scripts/13_cold_start_co_du_bao.py`. Điểm VN1 x 100, thấp hơn là tốt hơn. Áp dụng cho chuỗi mới thật tuổi 1-25 tuần (không gồm nhà bán hàng 0).

## 1. Chọn trên xác thực 2022

| | Giá trị |
|---|---|
| Biến thể được chọn | co + cây (0,5/0,5) |
| k (tuổi nào thì tin chính chuỗi một nửa) | 0 |
| c (hệ số mức nhóm) | 0,20 |
| Điểm xác thực nhóm 1-25 tuần: naive / cây trộn / được chọn | 89,0 / 80,4 / 88,2 |
| Chỉ dùng mức của chính chuỗi (k = 0) | 88,2 |
| Điều kiện dừng: tuổi 1-12 hơn naive ít nhất 3 điểm trên xác thực | KHÔNG ĐẠT (93,8 so với naive 92,3) |

## 2. Kết quả kiểm tra 2023 (chấm một lần)

Trung bình 4 mốc (cách chấm chính thức):

| Nhóm | Naive | Cây trộn (hiện tại) | Co dự báo | Đổi (điểm) | Đổi (%) |
|---|---:|---:|---:|---:|---:|
| Mới 1-12 tuần | 85,3 | 85,3 | 90,3 | +5,0 | +5,8% |
| Mới 13-25 tuần | 84,2 | 78,5 | 76,8 | -1,7 | -2,2% |
| Mới 1-25 tuần | 84,0 | 80,5 | 80,6 | +0,2 | +0,2% |

Gộp 4 mốc theo doanh thu (ổn định hơn):

| Nhóm | Naive | Cây trộn (hiện tại) | Co dự báo | Đổi (điểm) | Đổi (%) | Bias cây trộn | Bias co dự báo |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mới 1-12 tuần | 83,1 | 77,8 | 82,2 | +4,4 | +5,7% | -1,8% | -1,6% |
| Mới 13-25 tuần | 71,0 | 68,4 | 68,9 | +0,5 | +0,7% | 1,7% | -1,9% |
| Mới 1-25 tuần | 76,4 | 71,0 | 74,8 | +3,8 | +5,4% | 0,2% | -1,7% |

## 3. Điểm tổng 2023

| | Điểm tổng | Đổi (điểm) | Đổi (%) |
|---|---:|---:|---:|
| Cây trộn (hiện tại) | 54,45 | | |
| Thay chuỗi mới 1-25 tuần bằng co dự báo | 54,54 | +0,1 | +0,2% |

## 4. Có ổn định giữa các mốc không (nhóm mới 1-25 tuần)

| Mốc | Chuỗi | Cây trộn | Co dự báo | Đổi (điểm) |
|---|---:|---:|---:|---:|
| 2023-01-09 | 1776 | 71,3 | 74,8 | +3,5 |
| 2023-04-10 | 2122 | 79,9 | 87,7 | +7,8 |
| 2023-07-10 | 2220 | 83,8 | 87,4 | +3,5 |
| 2023-10-09 | 2461 | 86,7 | 72,6 | -14,1 |

## 5. Biến thể khác (chỉ tham khảo, không dùng để chọn)

| Biến thể | Nhóm 1-25 tuần | Điểm tổng |
|---|---:|---:|
| Chỉ co | 91,2 | 55,05 |
| Co + cây (0,5/0,5) | 80,6 | 54,54 |
