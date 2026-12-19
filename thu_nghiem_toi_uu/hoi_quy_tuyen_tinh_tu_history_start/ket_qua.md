# Hồi quy tuyến tính, Ridge, Lasso trên bảng đặc trưng của GBM v2 (V1, cắt giai đoạn phẳng)

Tạo bởi `thu_nghiem_toi_uu/b2_hoi_quy_tuyen_tinh.py`, scikit-learn 1.8.0. Điểm VN1 = MAE% + |Bias%| của từng kỳ 13 tuần, trung bình 4 kỳ; thấp hơn là tốt hơn.

## Chọn alpha trên 4 mốc xác thực 2022

| Mô hình | alpha | VN1 xác thực | MAE% | Bias% |
|---|---:|---:|---:|---:|
| Hồi quy tuyến tính (OLS) | – | 99.23 | 73.85 | -24.09 |
| Ridge (phạt L2) | 0.1 | 99.28 | 73.87 | -24.11 |
| Ridge (phạt L2) | 10.0 | 99.18 | 73.87 | -24.02 |
| Ridge (phạt L2) | 1000.0 | 94.00 | 73.80 | -18.41 |
| Ridge (phạt L2) | 10000.0 | 95.44 | 73.83 | -6.96 |
| Ridge (phạt L2) | 100000.0 | 90.33 | 72.49 | -1.72 |
| Ridge (phạt L2) | 1000000.0 | 78.65 | 66.80 | -0.03 |
| Ridge (phạt L2) | 3000000.0 | 78.32 | 65.70 | +2.28 |
| Ridge (phạt L2) | 10000000.0 | 83.43 | 65.90 | +2.70 |
| Ridge (phạt L2) | 30000000.0 | 86.06 | 66.18 | +1.69 |
| Ridge (phạt L2) | 100000000.0 | 87.15 | 66.37 | +0.88 |
| Lasso (phạt L1) | 0.0001 | 96.71 | 73.60 | -21.68 |
| Lasso (phạt L1) | 0.001 | 96.73 | 74.06 | -5.93 |
| Lasso (phạt L1) | 0.01 | 88.89 | 72.72 | +2.30 |
| Lasso (phạt L1) | 0.03 | 74.37 | 66.03 | -1.36 |
| Lasso (phạt L1) | 0.1 | 67.09 | 61.67 | -3.16 |
| Lasso (phạt L1) | 0.2 | 80.89 | 64.49 | +1.16 |
| Lasso (phạt L1) | 0.5 | 87.65 | 66.48 | +0.41 |
| Lasso (phạt L1) | 1.0 | 87.65 | 66.48 | +0.41 |

## Kết quả (kiểm tra 2023 chạy một lần với alpha đã chọn)

| Mô hình | alpha | VN1 xác thực | VN1 kiểm tra | MAE% kiểm tra | Bias% kiểm tra | Theo quý 2023 |
|---|---:|---:|---:|---:|---:|---|
| Hồi quy tuyến tính (OLS) | – | 99.23 | 73.52 | 59.63 | -6.24 | 79.49 / 69.83 / 64.96 / 79.79 |
| Ridge (phạt L2) | 3000000.0 | 78.32 | 65.41 | 58.07 | +7.88 | 67.15 / 59.45 / 51.94 / 83.08 |
| Lasso (phạt L1) | 0.1 | 67.09 | 64.41 | 56.20 | +8.51 | 66.41 / 61.25 / 55.60 / 74.39 |
| Naive | – | 73.67 | 65.38 | 55.72 | -0.95 | 82.96 / 50.33 / 53.83 / 74.39 |

## Theo nhóm kiểu nhu cầu (kiểm tra 2023, điểm VN1)

| Mô hình | smooth | erratic | intermittent | lumpy | new |
|---|---:|---:|---:|---:|---:|
| Hồi quy tuyến tính (OLS) | 57.30 | 71.44 | 117.69 | 129.68 | 94.81 |
| Ridge (phạt L2) | 44.76 | 85.65 | 108.71 | 124.76 | 91.46 |
| Lasso (phạt L1) | 47.76 | 79.17 | 110.32 | 114.64 | 83.43 |
| Naive | 54.29 | 81.91 | 84.77 | 91.79 | 80.21 |

Thời gian chạy: 7.7 phút trên 2 lõi CPU.
