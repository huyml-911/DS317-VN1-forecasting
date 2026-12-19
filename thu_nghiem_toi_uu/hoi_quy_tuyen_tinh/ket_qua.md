# Hồi quy tuyến tính, Ridge, Lasso trên bảng đặc trưng của GBM v2 (V2, giữ giai đoạn phẳng)

Tạo bởi `thu_nghiem_toi_uu/b2_hoi_quy_tuyen_tinh.py`, scikit-learn 1.8.0. Điểm VN1 = MAE% + |Bias%| của từng kỳ 13 tuần, trung bình 4 kỳ; thấp hơn là tốt hơn.

## Chọn alpha trên 4 mốc xác thực 2022

| Mô hình | alpha | VN1 xác thực | MAE% | Bias% |
|---|---:|---:|---:|---:|
| Hồi quy tuyến tính (OLS) | – | 84.73 | 71.10 | -11.52 |
| Ridge (phạt L2) | 0.1 | 84.71 | 71.10 | -11.50 |
| Ridge (phạt L2) | 10.0 | 84.60 | 71.11 | -11.40 |
| Ridge (phạt L2) | 1000.0 | 87.77 | 71.95 | -5.66 |
| Ridge (phạt L2) | 10000.0 | 90.29 | 73.10 | +2.70 |
| Ridge (phạt L2) | 100000.0 | 83.91 | 71.14 | +4.98 |
| Ridge (phạt L2) | 1000000.0 | 73.69 | 64.98 | +3.76 |
| Ridge (phạt L2) | 3000000.0 | 75.11 | 63.91 | +5.17 |
| Ridge (phạt L2) | 10000000.0 | 81.21 | 64.73 | +6.07 |
| Ridge (phạt L2) | 30000000.0 | 84.26 | 65.46 | +5.83 |
| Ridge (phạt L2) | 100000000.0 | 85.46 | 65.82 | +5.50 |
| Lasso (phạt L1) | 0.0001 | 84.35 | 71.26 | -9.13 |
| Lasso (phạt L1) | 0.001 | 91.58 | 72.89 | +2.96 |
| Lasso (phạt L1) | 0.01 | 81.24 | 69.56 | +4.70 |
| Lasso (phạt L1) | 0.03 | 65.72 | 62.72 | +0.41 |
| Lasso (phạt L1) | 0.1 | 66.65 | 60.16 | +0.55 |
| Lasso (phạt L1) | 0.2 | 82.85 | 64.76 | +5.11 |
| Lasso (phạt L1) | 0.5 | 85.98 | 66.00 | +5.28 |
| Lasso (phạt L1) | 1.0 | 85.98 | 66.00 | +5.28 |

## Kết quả (kiểm tra 2023 chạy một lần với alpha đã chọn)

| Mô hình | alpha | VN1 xác thực | VN1 kiểm tra | MAE% kiểm tra | Bias% kiểm tra | Theo quý 2023 |
|---|---:|---:|---:|---:|---:|---|
| Hồi quy tuyến tính (OLS) | – | 84.73 | 67.31 | 58.22 | -2.82 | 68.23 / 63.38 / 61.82 / 75.80 |
| Ridge (phạt L2) | 1000000.0 | 73.69 | 64.20 | 57.34 | +6.84 | 63.53 / 57.60 / 52.61 / 83.07 |
| Lasso (phạt L1) | 0.03 | 65.72 | 61.41 | 55.68 | +6.04 | 53.42 / 61.32 / 54.80 / 76.08 |
| Naive | – | 68.62 | 65.38 | 55.72 | -0.95 | 82.96 / 50.33 / 53.83 / 74.39 |

## Theo nhóm kiểu nhu cầu (kiểm tra 2023, điểm VN1)

| Mô hình | smooth | erratic | intermittent | lumpy | new |
|---|---:|---:|---:|---:|---:|
| Hồi quy tuyến tính (OLS) | 49.33 | 70.26 | 116.33 | 127.74 | 91.01 |
| Ridge (phạt L2) | 45.17 | 78.28 | 116.60 | 129.23 | 92.52 |
| Lasso (phạt L1) | 42.96 | 70.66 | 121.24 | 122.28 | 87.60 |
| Naive | 53.12 | 82.23 | 84.38 | 93.59 | 83.67 |

Thời gian chạy: 7.8 phút trên 2 lõi CPU.
