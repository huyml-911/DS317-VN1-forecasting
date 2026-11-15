# Bước 3 cold-start: analog kNN cho chuỗi mới thật tuổi 2-25 tuần

Sinh bởi `scripts/14_cold_start_knn.py`. Điểm VN1 x 100, thấp hơn là tốt hơn. Không gồm nhà bán hàng 0 và chuỗi tuổi 1.

## 1. Chọn trên xác thực 2022

| | Giá trị |
|---|---|
| K (số chuỗi giống nhất) | 300 |
| Nhân tỷ lệ mức bán | có |
| Tỷ trọng cây trộn (phần còn lại là kNN) | 0,75 |
| Điểm xác thực nhóm 2-25 tuần: naive / cây trộn / được chọn | 86,5 / 77,9 / 79,2 |
| Chỉ dùng kNN (không trộn cây), tốt nhất trên xác thực | 92,7 (K = 300) |
| Điều kiện đặt trước: tốt hơn cây trộn ít nhất 2 điểm trên xác thực | **KHÔNG ĐẠT** (chênh -1,3 điểm) |

Theo quy tắc đặt trước, **không chấm kiểm tra 2023** vì điều kiện không đạt.

## Top 5 trên xác thực

| K | Nhân tỷ lệ | Tỷ trọng cây | Điểm xác thực |
|---:|---|---:|---:|
| 300 | có | 0,75 | 79,2 |
| 100 | không | 0,75 | 80,0 |
| 30 | không | 0,75 | 80,3 |
| 100 | có | 0,75 | 80,8 |
| 300 | không | 0,75 | 81,2 |
