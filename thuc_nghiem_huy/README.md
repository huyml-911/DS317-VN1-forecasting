# Thực nghiệm VN1: cột GBM và Trộn (Huy)

Bảng thực nghiệm: mỗi hàng là một cách xử lý dữ liệu. Hàng V2 là cấu hình của nhóm; mỗi hàng khác chỉ đổi đúng một bước so với V2. Riêng S1, S2, S3 là tổ hợp theo bài gốc. Mỗi ô chạy ở 8 mốc: xác thực là 4 quý năm 2022, kiểm tra là 4 quý năm 2023. Điểm VN1 = MAE% + |Bias%|, tính trên doanh thu thực tế gốc.

## Chạy

```bash
python thuc_nghiem_huy/chay_gbm.py V2 L1 ...   # GBM, 3 seed (0, 1, 2), khoảng 20 phút/hàng trên CPU
bash   thuc_nghiem_huy/chay_tat_ca.sh          # mọi hàng, 3 hàng đợi song song
python thuc_nghiem_huy/tron.py                 # Trộn cho các hàng đã đủ Naive, TSB, GBM, Chronos-2
python thuc_nghiem_huy/tong_hop.py             # bảng điền Sheet + đề xuất hàng C cho cột GBM
```

| File | Nội dung |
|---|---|
| `pipeline.py` | 7 bước xử lý (L, Z, P, O, F, T, N) và cửa sổ 113 tuần; đặc trưng và GBM giữ nguyên `scripts/07_forecast_v2.py`; hàm chấm điểm |
| `du_bao/{hàng}_{mô hình}_{mốc}_{seed}.csv` | dự báo doanh thu: id, origin, week, yhat |
| `trung_gian/{hàng}.npz` | GBM từng seed, cùng Naive và TSB của cùng pipeline; `tap_con.npz` là tập con † ở từng mốc |
| `ket_qua/{hàng}_GBM.json`, `{hàng}_Tron.json` | điểm từng seed, từng quý, trên tập con |
| `ket_qua/bang_huy.csv` | các dòng dùng để điền trang "Theo dõi ô" |
| `ket_qua/de_xuat_C_gbm.json` | luật hàng C áp lên cột GBM, chỉ dùng điểm xác thực |

## Đã kiểm chứng

- **Hàng V2:** pipeline cho lại đúng giá và doanh thu của `clean/vn1_long.parquet`. Với seed 0, dự báo GBM ở mốc đầu khớp từng bit với `thu_nghiem_toi_uu/thanh_phan_tu_tuan_ban_dau/gbm.npy`.
- **Naive và TSB** chạy bằng pipeline này cho đúng mọi số Vân đã điền ở các hàng V2, L1, Z1, P1–P5, S2 và F1.
- **Trộn** dựng từ thành phần cũ cho lại 52,14 (58,12), đúng số của `thu_nghiem_toi_uu/b3_cong_bang.py`.

## Chỗ làm khác V2 hoặc phải tự chọn

Các chỗ dưới đây đã ghi vào cột Ghi chú khi điền Sheet.

- **Mốc phụ thuộc dữ liệu:** P4, O1–O5, F2 và S1 phải dựng lại dữ liệu ở từng mốc dự báo, chỉ bằng các tuần trước mốc. Ngưỡng đột biến (20 lần trung vị, IQR, Isolation Forest) và mức của giai đoạn phẳng đều chỉ học trên các tuần trước mốc.
- **P1, S1, S2, S3:** bỏ ba đặc trưng giá `log_price`, `price_rel`, `price_chg`. Khi không điền giá, ô giá trống trùng với tuần không bán.
- **O4:** phát hiện bằng ngưỡng Q3 + 3·IQR trên các tuần có bán, chỉ áp cho chuỗi có ít nhất 8 tuần bán. **O5:** Isolation Forest toàn cục, đặc trưng là log(số lượng / trung vị) và log(trung vị), contamination 0,2%, chỉ bắt đột biến tăng. Cả O4 và O5 thay ô đột biến bằng trung vị các tuần có bán. Đây là lựa chọn của Huy; cần đối chiếu với pipeline của Vi khi Vi gửi.
- **F2:** các tuần thuộc giai đoạn phẳng, nằm trước mốc, được thay bằng mức trung bình của chính giai đoạn đó, dùng làm điểm xuất phát.
- **T2 và ô †:** tập con intermittent + lumpy (ADI > 1,32) tự tính bằng `series_state()` ở từng mốc. Cần đổi sang danh sách của Quyền khi Quyền gửi.
- **N1 và N2:** chỉ đổi mẫu số chuẩn hoá của mục tiêu và các đặc trưng mức. Trọng số mẫu (mức 13 tuần ^ 0,5) và ngưỡng cắt 30 × mức 13 tuần giữ như V2.
- **S1:** dùng tối đa 113 tuần gần nhất trước mốc. Các mốc huấn luyện bắt đầu từ (mốc − 113 + 30).
- **Trộn:** GBM là trung bình 3 seed, trọng số theo Bảng 4.2 của báo cáo. Nhóm để trộn tính như `b3_cong_bang.py`.

## Chronos-2 của Vi (10/12/2026)
- Zip `vn1_vi_chronos2_out.zip` giải nén ở `chronos2_vi_raw/` (144 csv, 18 hàng × 8 mốc, kèm `scores.json`, log).
- `python thuc_nghiem_huy/nhap_chronos2_vi.py` chuyển sang `chronos2/{hàng}.parquet`; T1, T2, N1, N2 dùng bản V2 của Vi.
  Bản V2 của Vi khớp bản cũ `thu_nghiem_C2_tu_tuan_ban_dau.parquet` (sai lệch tương đối 0,03%).
- Sau đó `python thuc_nghiem_huy/tron.py` cho cả 22 hàng rồi `python thuc_nghiem_huy/tong_hop.py`.
- S3 của Vi trùng S2 (Chronos-2 không huấn luyện nên T2/N1 không đổi nó).
