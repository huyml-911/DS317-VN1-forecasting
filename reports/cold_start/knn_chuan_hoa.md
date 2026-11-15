# Bước 3c cold-start: kNN có chuẩn hóa mức kiểu RAFT, chuỗi mới thật tuổi 2-25 tuần

Sinh bởi `scripts/16_cold_start_knn_chuan_hoa.py`. Điểm VN1 x 100, thấp hơn là tốt hơn. Chỉ xác thực 2022 (4 mốc).

## 1. Kết quả trên xác thực 2022

| Phương pháp | Điểm VN1 |
|---|---:|
| Naive | 86,5 |
| **Cây trộn (hiện tại)** | **77,9** |
| kNN cũ tốt nhất (scripts/14) | 79,2 |
| kNN chuẩn hóa một mình, tốt nhất (log mức, mức 4 tuần gần nhất, có mùa vụ, trọng số đều, K = 30) | 85,7 |
| kNN chuẩn hóa + cây, tốt nhất (log mức, mức cả đoạn, có mùa vụ, trọng số đều, K = 300, tỷ trọng cây 0,90) | 77,0 |

Điều kiện đặt trước (tốt hơn cây trộn ít nhất 2 điểm): **KHÔNG ĐẠT** (chênh 1,0 điểm).
Đã thử 320 cấu hình trên xác thực.

Theo quy tắc đặt trước, **không chấm kiểm tra 2023**.

## 2. Tái lập kNN cũ

Cấu hình cũ chạy lại: 79,24; scripts/14 ghi: 79,24.

## 3. Từng bước chuẩn hóa giúp bao nhiêu (tốt nhất khi tắt / bật, các tham số khác tự tối ưu)

| Bước | kNN + cây: tắt | bật | kNN một mình: tắt | bật |
|---|---:|---:|---:|---:|
| So hình dạng thay vì log mức | 77,0 | 78,2 | 85,7 | 125,5 |
| Mức theo 4 tuần gần nhất | 77,0 | 77,4 | 88,9 | 85,7 |
| Hiệu chỉnh mùa vụ | 78,3 | 77,0 | 91,5 | 85,7 |
| Trọng số theo độ giống (RAFT) | 77,0 | 77,1 | 85,7 | 85,8 |

## 4. Theo mốc xác thực (điểm VN1 / bias %)

| Mốc | Chuỗi | Cây trộn | kNN một mình | kNN + cây |
|---|---:|---:|---:|---:|
| 2022-01-10 | 1923 | 67,9 / 3,5% | 82,4 / -6,9% | 64,0 / 0,2% |
| 2022-04-11 | 1548 | 71,9 / 0,3% | 79,2 / 1,3% | 71,4 / 0,2% |
| 2022-07-11 | 1279 | 68,3 / -14,6% | 83,5 / -20,3% | 69,7 / -15,4% |
| 2022-10-10 | 1331 | 103,6 / -26,6% | 97,6 / -14,6% | 102,9 / -25,6% |

## 5. Top 10 trên xác thực

| Cấu hình | Tỷ trọng cây | Điểm |
|---|---:|---:|
| log mức, mức cả đoạn, có mùa vụ, trọng số đều, K = 300 | 0,90 | 77,0 |
| log mức, mức cả đoạn, có mùa vụ, trọng số RAFT, K = 300 | 0,90 | 77,1 |
| log mức, mức 4 tuần gần nhất, có mùa vụ, trọng số đều, K = 300 | 0,90 | 77,4 |
| log mức, mức 4 tuần gần nhất, có mùa vụ, trọng số RAFT, K = 300 | 0,90 | 77,4 |
| log mức, mức cả đoạn, có mùa vụ, trọng số đều, K = 100 | 0,90 | 77,4 |
| log mức, mức cả đoạn, có mùa vụ, trọng số RAFT, K = 100 | 0,90 | 77,5 |
| log mức, mức 4 tuần gần nhất, có mùa vụ, trọng số RAFT, K = 100 | 0,75 | 77,5 |
| log mức, mức 4 tuần gần nhất, có mùa vụ, trọng số đều, K = 100 | 0,90 | 77,5 |
| log mức, mức 4 tuần gần nhất, có mùa vụ, trọng số RAFT, K = 100 | 0,90 | 77,5 |
| log mức, mức cả đoạn, có mùa vụ, trọng số đều, K = 30 | 0,75 | 77,6 |
