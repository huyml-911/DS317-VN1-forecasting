# Bước 4 cold-start: Chronos-2 cho chuỗi mới thật tuổi 2-25 tuần

Sinh bởi `scripts/15_cold_start_chronos2.py`. Điểm VN1 x 100, thấp hơn là tốt hơn. Không gồm nhà bán hàng 0 và chuỗi tuổi 1.

## 1. Xác thực 2022

| Phương pháp | Điểm VN1 | Bias (gộp) |
|---|---:|---:|
| Naive | 86,5 | |
| **Cây trộn (hiện tại)** | **77,9** | |
| Chronos-2 có sẵn, trung vị + giá (một mình) | 87,6 | -17,5% |
| Chronos-2 có sẵn, trung bình (một mình) | 98,3 | 2,0% |
| Chronos-2 học chéo, trung vị (một mình) | 87,5 | -15,9% |
| Chronos-2 học chéo, trung bình (một mình) | 95,4 | 2,1% |

Tốt nhất khi trộn với cây: **Chronos-2 có sẵn, trung vị + giá**, tỷ trọng Chronos-2 0,25, điểm 78,8.

Điều kiện đặt trước (tốt hơn cây trộn ít nhất 2 điểm trên xác thực): **KHÔNG ĐẠT** (chênh -0,8 điểm).

Theo quy tắc đặt trước, **không chấm kiểm tra 2023**.

## Top 5 trên xác thực

| Biến thể | Tỷ trọng Chronos-2 | Điểm xác thực |
|---|---:|---:|
| Chronos-2 có sẵn, trung vị + giá | 0,25 | 78,8 |
| Chronos-2 học chéo, trung vị | 0,25 | 79,1 |
| Chronos-2 có sẵn, trung vị + giá | 0,50 | 80,8 |
| Chronos-2 học chéo, trung bình | 0,25 | 81,1 |
| Chronos-2 học chéo, trung vị | 0,50 | 81,2 |
