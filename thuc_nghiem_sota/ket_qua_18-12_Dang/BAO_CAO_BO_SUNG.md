# Số gửi Khiêm (Đăng) – 18/12/2026

## Việc 1. Kiểm ★ S1 (Moirai) so với 0,4629

Đã chạy đủ, không cần chạy lại. Chạy 3 cấu hình; cấu hình chính là batch 512 (đúng bài gốc về batch toàn cục và số bước).

| Cấu hình | Trung bình 5 lần dự báo | So với 0,4629 |
|---|---|---|
| Zero-shot (không fine-tune) | 0,4756 | +0,0127 |
| Batch 64 | 0,4802 | +0,0173 |
| Batch 256 | 0,4791 | +0,0162 |
| **Batch 512 (cấu hình chính)** | **0,4838** | **+0,0209** |

Batch 512, 5 lần dự báo: 0,4834 / 0,4840 / 0,4843 / 0,4835 / 0,4839. Trung bình 0,4838, độ lệch chuẩn 0,0004.

**Kết luận: không tái lập được** (lệch 0,0209, vượt ngưỡng ± 0,01 ở cả 3 cấu hình). Điểm sau fine-tune còn không tốt hơn zero-shot. Dao động giữa 5 lần dự báo chỉ khoảng 0,0005 nên chênh lệch này không phải nhiễu lấy mẫu. Chưa chạy hạt giống huấn luyện khác nên chưa biết độ dao động do huấn luyện.

Chỗ chạy khác bài:
- 2 GPU T4 (2 × 32 × tích lũy 8 = batch 512), độ chính xác fp32; `num_workers` 2 thay vì 11; `max_epochs` 25 thay vì 100.
- uni2ts commit `10c1b4c`, Python 3.11, torch 2.4.1+cu121.
- Fine-tune 1 lần, dự báo 5 lần từ mô hình đó, đúng hướng dẫn.

**Cách ghi lên slide:** "★ S1: số đạt được 0,4838 (bài gốc 0,4629), lệch 0,021, không đạt ngưỡng ± 0,01; dùng ★ S2 (TiRex) làm mốc SOTA chính." Slide 14, slide 22 (hạn chế 3), ghi chú slide 12.

## Việc 2. Bootstrap 95% (2.000 lần, seed 0, 4 quý kiểm tra 2023)

Điểm gốc khớp Sheet: C 52,54; ★ S1 59,87; ★ S2 60,46.

| So sánh | Chênh lệch | KTC 95% | C tốt hơn |
|---|---|---|---|
| C so với ★ S1 (Moirai FT) | −7,33 | [−9,57; −4,82] | 4/4 quý |
| C so với ★ S2 (TiRex) | −7,92 | [−10,81; −4,69] | 4/4 quý |

Cả hai khoảng không chứa 0 → slide được nói "nhóm ít sai hơn rõ". Số âm nghĩa là C có điểm thấp hơn, tức tốt hơn.

Từng quý: C 51,98 / 48,09 / 51,39 / 58,71; S1 62,51 / 49,71 / 56,66 / 70,62; S2 55,24 / 56,44 / 60,77 / 69,38.

Nguồn dự báo: C = `V2_Tron_2023Q1..Q4_0.csv` của Huy (Drive "Chạy SOTA/huy/du_bao"); S1 của Đăng; S2 = `S2_TiRex_2023_kiem_tra.zip` của Vi. File gửi kèm: `bootstrap_ket_qua.json`.
