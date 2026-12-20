# Hướng dẫn chạy demo dự báo doanh thu VN1 (DS317)

Gói này chạy lại toàn bộ luồng dự báo trên máy của bạn: nạp 5 file CSV gốc, tiền xử lý giống lúc huấn luyện, dự báo bằng mô hình đã lưu (GBM + Chronos-2, trộn theo nhóm), rồi dashboard web và Power BI đọc kết quả. Kết quả đúng phải là VN1 bản trộn 52.14.

**Nếu lấy mã từ GitHub:** repo chỉ có mã nguồn, không có `raw`, `clean`, `bi_giam_sat\du_lieu` và các mô hình đã lưu trong `mo_hinh`. Demo và dashboard cần các thư mục này; lấy chúng từ file `goi_demo_VN1.zip` của nhóm.

## 1. Máy cần có

| Thứ cần | Ghi chú |
| --- | --- |
| Windows 10 hoặc 11 | |
| Python 3.11 đến 3.14 | Tải ở python.org. Lúc cài nhớ tick "Add python.exe to PATH". |
| Power BI Desktop | Miễn phí, cài từ Microsoft Store. Không cần nếu chỉ xem dashboard web. |
| Khoảng 4 GB trống | Gói 176 MB, thư viện và trọng số Chronos-2 khoảng 3 GB. |
| Internet | Chỉ cần lúc cài đặt (bước 3). |
| Card NVIDIA (không bắt buộc) | Có card: demo khoảng 1 phút. Không có: khoảng 6–7 phút vì Chronos-2 chạy bằng CPU. |

## 2. Giải nén

Giải nén để có đúng thư mục:

```
C:\Users\Public\Documents\UIT\UIT\DS317\VN1
```

Thư mục `C:\Users\Public` có sẵn trên mọi máy Windows. Đặt đúng chỗ này thì Power BI đọc dữ liệu ngay, không phải sửa gì.

Muốn đặt chỗ khác: sau khi mở file Power BI (bước 5), vào Trang chủ > Chuyển đổi dữ liệu > Chỉnh sửa tham số, sửa **ThuMucDuLieu** thành `<thư mục của bạn>\VN1\bi_giam_sat\du_lieu\` (nhớ dấu `\` ở cuối), rồi bấm Áp dụng.

## 3. Cài đặt (một lần, 10–20 phút)

Nhấp đúp `VN1\cai_dat.bat`. File này:

1. Cài thư viện Python theo `requirements.txt` (đúng **scikit-learn 1.8.0** và chronos-forecasting 2.3.2).
2. Nếu máy có card NVIDIA, cài torch bản GPU.
3. Tải trọng số Chronos-2 (khoảng 460 MB) vào `VN1\mo_hinh\chronos-2`.

Dòng cuối in ra phiên bản và `GPU: True` hoặc `False`.

Không nâng cấp scikit-learn. Mô hình được lưu bằng bản 1.8.0; bản khác có thể báo lỗi hoặc cho số khác.

## 4. Chạy dự báo

**Cách 1:** nhấp đúp `VN1\bi_giam_sat\chay_du_bao.bat`. Nhật ký hiện ra khi chạy xong.

**Cách 2 (chạy tay, thấy từng bước):** mở Command Prompt và gõ:

```
cd /d C:\Users\Public\Documents\UIT\UIT\DS317\VN1
chcp 65001
set PYTHONIOENCODING=utf-8
python scripts\15_du_bao_demo.py
```

Nếu máy không nhận `python`, thay bằng `py -3`.

Kết quả đúng có các dòng:

- `Tiền xử lý: ... đặc trưng khớp lúc huấn luyện ở 5/5 mốc`
- `Đánh giá: VN1 bản trộn 52.14 (GBM 56.62, Chronos-2 55.16), naive 65.38`
- `Xong trong ... giây`

Demo chạy 5 mốc, mỗi mốc dự báo 13 tuần: 4 mốc kiểm tra năm 2023 (09/01, 10/04, 10/07, 09/10/2023) và mốc quý tới (08/01/2024). Chronos-2 chạy trực tiếp mốc quý tới; 4 mốc 2023 đọc từ kết quả đã lưu. Muốn Chronos-2 chạy trực tiếp cả 5 mốc thì thêm `--day-du` vào cuối lệnh (GPU khoảng 150 giây, CPU lâu hơn nhiều).

## 5. Xem trên Power BI

1. Nhấp đúp `VN1\bi_giam_sat\DS317_VN1_BI.pbip`.
2. Bấm **Làm mới** (tab Trang chủ). Nếu hiện dải vàng "Làm mới ngay" thì bấm nó, có khi phải bấm hai lần.
3. Trang 5 "Ưu tiên nhập và giải thích", ô "Lần chạy luồng dự báo gần nhất" hiện giờ vừa chạy.

Báo cáo có 6 trang: Giám sát CLDL, CLDL theo cột, AccTEMPO, KPI doanh thu, Ưu tiên nhập và giải thích, Bốn kiểu hỏng.

## 5b. Xem trên dashboard web

Dashboard đọc dữ liệu có sẵn trong `bi_giam_sat\du_lieu`, nên mở được ngay sau bước 3, không cần chạy dự báo trước và không cần Power BI. Đặt gói ở thư mục nào cũng được.

| Bản | Cách mở | Địa chỉ | Nội dung |
| --- | --- | --- | --- |
| Khách hàng | Nhấp đúp `VN1\chay_dashboard.bat` | http://localhost:8501 | Tổng quan quý tới, Đề xuất nhập hàng, Theo dõi sản phẩm, Chỉ số kinh doanh, Cảnh báo dữ liệu |
| Kỹ thuật | Nhấp đúp `VN1\chay_dashboard_ky_thuat.bat` | http://localhost:8502 | Chất lượng dữ liệu, KPI và điểm VN1, Dự báo và thực tế, Ưu tiên nhập, Bốn kiểu hỏng |

Giữ cửa sổ lệnh mở trong lúc xem; đóng cửa sổ là dashboard tắt. Nếu vừa chạy lại dự báo ở bước 4, nhấn F5 để đọc kết quả mới. Ảnh chụp 5 trang bản khách hàng nằm trong `dashboard_web\anh`.

Máy đã cài gói bản cũ: chạy lại `cai_dat.bat`, hoặc `python -m pip install streamlit==1.68.0 plotly==6.7.0`.

## 6. Nội dung gói

| Thư mục | Chứa gì |
| --- | --- |
| `raw` | 5 file CSV gốc của VN1 |
| `clean` | Dữ liệu đã làm sạch và nhãn nhóm (dùng cho các trang CLDL) |
| `scripts` | `01_clean.py` (làm sạch), `06_forecast.py`, `07_forecast_v2.py` (đặc trưng), `14_luu_mo_hinh.py` (huấn luyện và lưu), `15_du_bao_demo.py` (luồng demo), `13_du_lieu_bi.py` (bảng CLDL) |
| `thu_nghiem_toi_uu` | `b1_thanh_phan.py` (cấu hình GBM) và `so_sanh_cong_bang.json` (trọng số trộn) |
| `mo_hinh` | 15 mô hình GBM đã lưu (5 mốc × trung bình, P10, P90), kết quả Chronos-2 lưu sẵn cho 4 mốc 2023, trọng số trộn theo nhóm, dấu vân tay đặc trưng |
| `dashboard_web` | Dashboard web Streamlit: `app.py` (khách hàng), `app_ky_thuat.py` (kỹ thuật), ảnh chụp trong `anh` |
| `bi_giam_sat` | File Power BI (`.pbip`), dữ liệu cho Power BI (`du_lieu`), hai file chạy `.bat`, hướng dẫn DAX |

## 7. Huấn luyện lại (không cần cho demo)

`VN1\bi_giam_sat\huan_luyen_luu_mo_hinh.bat` huấn luyện lại 15 mô hình GBM và lưu Chronos-2 cho 4 mốc 2023. Mất khoảng 10–20 phút có GPU, lâu hơn nếu không có. Chỉ chạy khi đổi dữ liệu gốc.

## 8. Sự cố thường gặp

| Dấu hiệu | Cách xử lý |
| --- | --- |
| `'python' is not recognized` | Cài lại Python và tick "Add to PATH", hoặc dùng `py -3`. |
| Báo đặc trưng không khớp, hoặc VN1 khác 52.14 | Kiểm tra `python -c "import sklearn; print(sklearn.__version__)"` ra 1.8.0; kiểm tra file trong `raw` chưa bị sửa. |
| Bước Chronos-2 rất lâu | Máy không có GPU hoặc torch là bản CPU. Vẫn chạy được, chỉ chậm hơn. |
| Bước Chronos-2 báo lỗi tải mô hình | Chạy lại bước 3 khi có internet. |
| `No module named streamlit` | Chạy lại `cai_dat.bat`. |
| Power BI báo không tìm thấy file | Sửa tham số ThuMucDuLieu như ở bước 2. |
