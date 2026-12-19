# Mã nguồn bổ sung (nhánh `Khiem`)

Nhánh này thêm phần mã nguồn và kết quả nhóm làm sau bản trên `main`, từ 24/11 đến 19/12/2026. Dữ liệu (`raw/`, `clean/`), bộ nhớ đệm và file dự báo lớn không đưa lên; tạo lại bằng script.

| Thư mục, file | Nội dung |
|---|---|
| `bo_sung/10–17` | Script bổ sung của pipeline: từ điển dữ liệu, kiểm tra điền giá ngược, bảng cách ly, phân rã ACF, chạy nhiều hạt giống, đánh giá mở rộng, so sánh lần chạy lại, xuất dự báo xác thực |
| `bt7_bt10/` | Bài tập 7–10: giám sát, ngoại lai, luật kết hợp, đánh giá mô hình, quy đổi chi phí, phân loại; `_bao_cao/` sinh báo cáo Word |
| `scripts/13–15` | Dữ liệu cho Power BI, lưu mô hình mỗi mốc, dự báo cho demo |
| `bi_giam_sat/`, `cai_dat.bat`, `HUONG_DAN_CHAY_DEMO.md` | Chạy demo và huấn luyện lại đầu mỗi quý trên Windows; hướng dẫn Power BI |
| `src/vn1/` | Đường dẫn dùng chung |
| `thu_nghiem_toi_uu/` | `b1_thanh_phan.py` (thành phần mô hình cuối), `so_sanh_cong_bang.json` (so sánh V1/V2), `b2_hoi_quy_tuyen_tinh.py` và kết quả hồi quy tuyến tính, Ridge, Lasso (19/12) |
| `kich_ban_bo_sung/` | Gói kịch bản bổ sung chạy 26–27/11 (12 biến thể × 3 hạt giống × 8 quý): script, hướng dẫn, bảng tổng hợp |
| `thuc_nghiem_sota/` | Bảng thực nghiệm SOTA 16/12 (pipeline × mô hình), script bootstrap, kết quả kiểm ★S1 và bootstrap ngày 18/12 |

## Chạy hồi quy tuyến tính

```
python thu_nghiem_toi_uu/b2_hoi_quy_tuyen_tinh.py                     # pipeline V2
python thu_nghiem_toi_uu/b2_hoi_quy_tuyen_tinh.py --tu-history-start  # bản V1 (cắt giai đoạn phẳng)
```

Cần `clean/vn1_long.parquet` (chạy `scripts/01_clean.py` trước). scikit-learn 1.8.0. Kết quả: VN1 kiểm tra (xác thực), V1: Lasso 64,41 (67,09), Ridge 65,41 (78,32), OLS 73,52 (99,23), naive 65,38 (73,67).

Script trong các thư mục trên giữ nguyên như bản nhóm đã chạy; một số script dùng đường dẫn theo cấu trúc thư mục `VN1/` trên máy nhóm, xem hướng dẫn đi kèm từng gói.
