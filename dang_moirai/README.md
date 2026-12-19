# Moirai FT và kiểm định bootstrap

Phần này gồm hai việc:
1. Chạy Moirai-1.1-R-base tinh chỉnh (Moirai FT) cho VN1: kiểm lại ô ★ S1 của bài gốc và chạy cột Moirai FT ở hai pipeline S1 và V2, 8 mốc.
2. Khoảng tin cậy bootstrap 95% cho chênh lệch điểm VN1 giữa hệ của nhóm (pipeline V2 + Trộn) và các ô ★.

Điểm VN1 = MAE% + |Bias%| tính trên doanh thu thực tế, trung bình các kỳ 13 tuần. Xác thực: mốc 79, 92, 105, 118 (4 quý 2022). Kiểm tra: mốc 131, 144, 157, 170 (4 quý 2023).

## Kết quả

### Ô ★ S1: chạy lại mã của bài gốc

Mã uni2ts (commit `10c1b4c`, thư mục `project/vn1_competition`), fine-tune trên Phase 0–1, dự báo số lượng 13 tuần, chấm với Phase 2. Bài gốc báo 0,4629.

| Cấu hình | Trung bình 5 lần dự báo |
|---|---|
| Không tinh chỉnh (zero-shot) | 0,4756 |
| Batch 64 | 0,4802 |
| Batch 256 | 0,4791 |
| Batch 512 (bằng batch toàn cục của bài) | 0,4838 (0,4834 / 0,4840 / 0,4843 / 0,4835 / 0,4839) |

Không tái lập được: lệch 0,021, quá ngưỡng ± 0,01. Dao động giữa 5 lần dự báo khoảng 0,0005. Chưa chạy hạt giống huấn luyện khác.

### Cột Moirai FT ở 8 mốc (doanh thu)

| Pipeline | Kiểm tra (xác thực) | Từng quý kiểm tra |
|---|---|---|
| S1 | 59,87 (65,36) | 62,51 / 49,71 / 56,66 / 70,62 |
| V2 | 58,96 (67,24) | 59,02 / 49,65 / 56,48 / 70,70 |

Tinh chỉnh mỗi năm một lần, chỉ dùng dữ liệu trước mốc đầu năm (trước mốc 79 cho 2022, trước mốc 131 cho 2023), 16 tuần cuối làm tập dừng sớm, seed 0. Dự báo với ngữ cảnh 65 tuần, trung vị 500 mẫu, cắt về ≥ 0. Thông tin từng lần tinh chỉnh ở `ket_qua/{S1,V2}_{2022,2023}.json`.

### Bootstrap 95% (4 quý kiểm tra 2023)

Lấy mẫu có hoàn lại 15.053 chuỗi, cùng một mẫu cho mọi hệ và cả 4 quý, 2.000 lần, seed 0.

| So sánh | Chênh lệch | KTC 95% | Hệ nhóm tốt hơn |
|---|---|---|---|
| V2 + Trộn (52,54) so với ★ S1 Moirai FT (59,87) | −7,33 | [−9,57; −4,82] | 4/4 quý |
| V2 + Trộn (52,54) so với ★ S2 TiRex (60,46) | −7,92 | [−10,81; −4,69] | 4/4 quý |

Cả hai khoảng không chứa 0. Kết quả đầy đủ ở `ket_qua/bootstrap_ket_qua.json`.

## Pipeline dữ liệu

`du_lieu.py` dựng ma trận doanh thu 15.053 chuỗi × 183 tuần từ `clean/vn1_long.parquet`:
- **V2:** lịch sử từ tuần bán đầu (L0); giá 0 hoặc trống coi là thiếu, điền tới rồi lui (Z0, P0).
- **S1, S2:** giữ số 0 đầu chuỗi (L1), giữ giá 0 thành doanh thu 0 (Z1), giá trống để trống (P1).

`xay_tap.py` dựng tập học ở từng mốc, chỉ dùng tuần trước mốc:
- **S1:** tối đa 113 tuần gần nhất; bỏ khỏi tập tinh chỉnh chuỗi có hơn 50% số tuần bằng 0 trong cửa sổ, tính cả số 0 đầu chuỗi (T1). Chuỗi bị lọc vẫn được dự báo.
- **S2:** toàn bộ lịch sử.
- **V2:** từ tuần bán đầu của từng chuỗi.

Kiểm tra: `kiem_naive.py` chấm Naive trên các ma trận này, phải ra 65,38 (68,62) với V2 và 65,45 (68,64) với S2.

## Chạy lại

Cần đã chạy `scripts/01_clean.py` (có `clean/vn1_long.parquet`). Thư viện: numpy, pandas, pyarrow.

| Bước | Lệnh |
|---|---|
| Kiểm dữ liệu | `python dang_moirai/kiem_naive.py` |
| Tạo dữ liệu cho Kaggle | `python dang_moirai/tao_du_lieu_kaggle.py <thư mục ra> <uni2ts>/project/vn1_competition` |
| Tinh chỉnh và dự báo | Đưa thư mục trên lên Kaggle làm dataset, chạy `kaggle/chay.py` (GPU T4 × 2). Chọn `MODE` trong khối `CAU_HINH`: `smoke`, `star` (★ S1), `zeroshot`, `nam` (tinh chỉnh theo năm). Mỗi lần chạy ghi `{hàng}_{mốc}.npz`. |
| Chấm và ghi file dự báo | `python dang_moirai/cham_moirai.py <thư mục npz> S1 all` → `du_bao/S1_MoiraiFT_{quý}_0.csv` (id, origin, week, yhat) |
| Ghép dự báo các hệ | `python dang_moirai/bootstrap/ghep_du_bao.py ghep.parquet C=<thư mục>/V2_Tron S1=du_bao/S1_MoiraiFT S2=<thư mục>/S2_TiRex` |
| Bootstrap | `python dang_moirai/bootstrap/bootstrap_vn1.py ghep.parquet --he C S1 S2 --so C:S1 C:S2` |

`bootstrap/bootstrap_hang_c.py` là bản so một cặp, dùng trực tiếp hai thư mục CSV (mặc định 10.000 lần).

`kaggle/chay.py` dựng môi trường Python 3.11 bằng uv và cài uni2ts đúng commit `10c1b4c4d168601e90f44a83e772d379c4834534`, vì Python mặc định trên Kaggle không cài được uni2ts.

## Chỗ khác bài gốc

- Phần cứng: 2 GPU T4, batch toàn cục 2 × 32 × tích lũy 8 = 512 (bài gốc 4 × 128), fp32 không TF32, `num_workers` 2 thay vì 11, tối đa 25 epoch thay vì 100. Ở V2 năm 2022, tập dừng sớm tốt nhất ở epoch 23, gần trần.
- Bài gốc tinh chỉnh lại ở mỗi lần dự báo; ở đây tinh chỉnh mỗi năm một lần rồi dự báo cả 4 quý của năm.
- Ở 8 mốc, Moirai dự báo doanh thu; bài gốc dự báo số lượng.
- Mốc 79 chỉ có 79 tuần lịch sử nên ngữ cảnh tập dừng sớm là 63 tuần thay vì 65.
- "Đã ra mắt" trong tập Moirai dùng tuần bán đầu; bộ chấm dùng tuần bắt đầu lịch sử. Hai định nghĩa khác nhau ở khoảng 4,4% chuỗi, ảnh hưởng như nhau cho S1 và V2.
