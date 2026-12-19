# Gói mô hình VN1 (bản bổ sung): đọc trước

> **Nếu nhận 1 file duy nhất `goi_kich_ban_VN1_bo_sung_day_du.zip`**: giải nén là xong, đã có đủ mọi thứ. Bảng dưới chỉ để biết gói gồm những phần nào (bản chia nhỏ 4 zip dùng khi đường truyền không gửi nổi file lớn).

Gói gồm 4 file zip. **Giải nén cả 4 vào cùng một chỗ**, chúng cùng nằm trong thư mục `goi_kich_ban_VN1_bo_sung/` nên tự ghép lại thành một gói đầy đủ.

| File zip | Có gì | Cần không |
|---|---|---|
| `1_ma_nguon_du_lieu_ket_qua.zip` | Code, dữ liệu sạch, bảng kết quả 13 biến thể, báo cáo, dự báo Chronos-2 đã tính sẵn, trọng số trộn | **Cần** |
| `2_mo_hinh_2_bien_the_moi.zip` | Mô hình đã huấn luyện của 2 biến thể mới (`B2_thay_ngoai_mua`, `B3_hai_mo_hinh`) cùng mô hình bản gốc `B0_goc`, và dự báo của 3 biến thể này | **Cần** |
| `3_mo_hinh_10_bien_the_con_lai.zip` | Mô hình và dự báo của 10 biến thể còn lại (B1, B2 cũ, B3 cũ, B4) | Có thì tốt, để đủ bộ |
| `4_trong_so_chronos2_TUY_CHON.zip` | Trọng số Chronos-2 (456 MB, mô hình công khai `amazon/chronos-2`) | Không bắt buộc, xem mục 5 |

## 1. Hai kết quả mới

| Biến thể | Mô hình nằm ở |
|---|---|
| B2 giữ đột biến tuần ISO 47-51, chỉ thay đột biến ngoài mùa | `mo_hinh_kich_ban/B2_thay_ngoai_mua/` |
| B3 hai mô hình: bán đều (smooth, erratic) và bán thưa hoặc mới (intermittent, lumpy, new) | `mo_hinh_kich_ban/B3_hai_mo_hinh/` |

Số liệu và nhận xét: `ket_qua_kich_ban/BAO_CAO_BO_SUNG.md`. Bảng 13 biến thể: `ket_qua_kich_ban/BANG_TONG_HOP.md`. Cả hai biến thể mới đều "không có ích (trong ngưỡng nhiễu)", giữ nguyên mô hình cuối.

## 2. Cách đặt tên và cấu trúc file mô hình

`mo_hinh_kich_ban/<biến thể>/gbm_<mốc>_s<seed>.joblib`: mỗi biến thể có 24 file (8 mốc × 3 seed).
- Mốc 79, 92, 105, 118: 4 quý xác thực 2022. Mốc 131, 144, 157, 170: 4 quý kiểm tra 2023.
- Seed 0, 1, 2.
- Phần lớn biến thể: mỗi file là một `HistGradientBoostingRegressor`.
- `B3_hai_mo_hinh`: mỗi file là một `dict` gồm 2 mô hình, khóa `(0, 1)` cho smooth + erratic và khóa `(2, 3, 4)` cho intermittent + lumpy + new. Mã nhóm: 0 smooth, 1 erratic, 2 intermittent, 3 lumpy, 4 new.
- `B3_moi_nhom`: `dict` 5 mô hình, khóa 0 đến 4.
- Hàng thuộc nhóm quá ít dữ liệu (ví dụ chuỗi không có giá) dùng mô hình của `B0_goc` cùng seed và cùng mốc. Vì vậy `B0_goc` nằm cùng gói với 2 biến thể mới.
- `B0_goc` chính là mô hình cuối. Seed 0 cho lại đúng số cũ (kiểm tra 52,14, xác thực 58,12).

## 3. Dự báo đã tính sẵn

`ket_qua_kich_ban/du_bao/<biến thể>/s<seed>_<mốc>.npz`, mảng `gbm` (số chuỗi × 13 tuần, float32): dự báo GBM **chưa trộn**.
Bản trộn cuối = GBM + Chronos-2 + naive + TSB theo trọng số từng nhóm trong `mo_hinh/trong_so_tron.json` (hàm `tron()` trong `kich_ban/chay_kich_ban.py`). Dự báo Chronos-2 đã tính sẵn: 4 mốc xác thực ở `ket_qua_kich_ban/_chronos2/c2_<mốc>.npz`, 4 mốc kiểm tra ở `mo_hinh/chronos2_<mốc>.npz`.

## 4. Chạy lại (nếu cần)

Cần Python 3.11 và **scikit-learn 1.8.0** (xem `requirements.txt`). Bản 1.9.0 cho số khác và làm lỗi biến thể "năm mô hình riêng".

```
chay_kich_ban.bat --chi B2 B3
```

Lệnh này chỉ huấn luyện 2 biến thể mới, mất khoảng 24 phút. Các dòng đã có trong `ket_qua_kich_ban/ket_qua_chi_tiet.csv` được bỏ qua.

Lưu ý: bảng đặc trưng trung gian (`X_*.npy`) đã xóa sau khi chạy cho nhẹ, nên file `.joblib` không dùng dự báo riêng lẻ được nếu không dựng lại đặc trưng bằng `chay_kich_ban.py`. Muốn xem điểm hay dự báo thì dùng bảng kết quả và `du_bao/` ở trên, không cần chạy lại.

## 5. Chronos-2

Dự báo Chronos-2 của mọi mốc đã tính sẵn (mục 3), nên chạy lại 2 biến thể mới **không cần** trọng số Chronos-2. Chỉ cần file thứ 4 khi muốn chạy Chronos-2 mới. Có thể bỏ file này và chạy `cai_dat.bat` khi có Internet, nó tự tải về.

## 6. Không có trong gói

- `scripts/15_du_bao_demo.py`: không có trong gói gốc nhận được, nên không đóng kèm.
- Cache đặc trưng `X_*.npy` (xem mục 4).
