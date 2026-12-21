# Dashboard web VN1: dự báo doanh thu và kế hoạch nhập hàng (DS317, Nhóm 8)

Dashboard có 7 trang. Mỗi trang trả lời một câu hỏi. Dữ liệu đọc từ vùng Gold (parquet) do pipeline của nhóm ghi: `scripts/13_du_lieu_bi.py` và `scripts/15_du_bao_demo.py`, cũng là nguồn của Power BI và của Streamlit trên nhánh `Huy`.

| Trang | Câu hỏi | Nội dung chính |
|---|---|---|
| 1 · Tổng quan | Quý tới bán được bao nhiêu, có đáng tin không? | 4 KPI có bối cảnh; doanh thu tuần (thực tế, dự báo kiểm tra 2023, quý tới kèm khoảng 80%); bảng KPI có mục tiêu; theo nhà bán hàng/kho; cảnh báo dữ liệu |
| 2 · Đề xuất nhập hàng | Nhập gì, bao nhiêu, vì sao? | Danh sách ưu tiên có lý do; **thanh trượt mức dự phòng và ngưỡng hành động** (xem ngay hệ quả trên 4 quý 2023); lọc, sắp xếp, xuất CSV; bấm dòng để xem chi tiết chuỗi |
| 3 · Dự báo & đánh giá | Mô hình tốt đến đâu? | So với naive theo quý; bảng thực nghiệm (cách xử lý × mô hình) có mốc so sánh; bootstrap 95% so với SOTA; sai số theo nhóm, theo tầm dự báo; mức quan trọng đặc trưng; trọng số trộn |
| 4 · Khai phá dữ liệu | Có những kiểu bán nào? | Syntetos–Boylan (ADI/CV²), cơ cấu theo quý, 5 cụm K-means (hồ sơ, chọn k, bảng chéo), luật ngoại lai, bảng phát hiện → hành động |
| 5 · Chất lượng dữ liệu | Dữ liệu có đủ tin cậy? | 6 khía cạnh DAMA (thô so với sạch), diễn biến theo tuần, nhà bán hàng × khía cạnh, 14 luật, trước/sau, lược đồ hình sao |
| 6 · Giám sát mô hình | Khi nào phải huấn luyện lại? | 4 kiểu hỏng F1–F4, PSI với ngưỡng 0,25, thiếu giá, bảng chỉ số × mốc, AccTEMPO |
| 7 · Phương pháp | Con số tính thế nào? | Nhật ký luồng BI của lần chạy, định nghĩa KPI (công thức, mục tiêu, tần suất), mô hình, giới hạn, cách tái lập |

Nguyên tắc trình bày lấy từ Chương 5 (BI) và nghiên cứu thiết kế lại dashboard:
- Tổng quan trước, lọc sau, chi tiết khi cần.
- Tiêu đề viết thành kết luận.
- Xám là màu chính, thêm một màu nhấn. Đỏ và xanh lá chỉ dùng cho trạng thái, luôn kèm ▲▼ và chữ.
- Trục cột bắt đầu từ 0. Ghi nhãn trực tiếp lên biểu đồ.
- Mỗi hình đều ghi nguồn và có nút CSV.
- Bộ lọc nhà bán hàng dùng chung cho mọi trang, kèm thẻ "Đang xem".
- Trạng thái lưu trong URL, ví dụ `#tab=de-xuat&nbh=38`.

## Chạy

```powershell
pip install -r requirements.txt
python chuan_bi_du_lieu.py --vn1 "C:\Users\Public\Documents\UIT\UIT\DS317\VN1"
python server.py --vn1 "C:\Users\Public\Documents\UIT\UIT\DS317\VN1"
```

Sau đó mở <http://127.0.0.1:8600>. Cách khác: nhấp đúp `chay_dashboard.bat`.

`--vn1` là thư mục gói demo của nhóm, giải nén từ `goi_demo_VN1.zip`. Gói gồm:
- `scripts/15_du_bao_demo.py`
- `mo_hinh/gbm_*.joblib` và `mo_hinh/chronos-2`
- `raw/`
- `bi_giam_sat/du_lieu`

Có thể đặt biến môi trường `VN1_DIR` thay cho tham số. Khi bỏ trống cả hai, dashboard tự tìm gói ở `..\goi_demo_VN1\VN1`, tức là giải nén zip ngay cạnh thư mục `dashboard_VN1`.

Gói cần scikit-learn đúng bản 1.8.0. Nếu trong gói có môi trường ảo `.venv`, server chạy `15_du_bao_demo.py` bằng Python của `.venv` đó. Tạo môi trường này một lần:

```powershell
cd ..\goi_demo_VN1\VN1
python -m venv --system-site-packages .venv
.venv\Scripts\python -m pip install scikit-learn==1.8.0 chronos-forecasting==2.3.2
```

Thời gian một lần chạy: khoảng 1 phút nếu có card NVIDIA, khoảng 3 phút nếu chạy Chronos-2 bằng CPU. Kết quả đúng là VN1 52,14 và naive 65,38.

- **▶ Chạy dự báo**: server gọi `scripts/15_du_bao_demo.py` của nhóm. Script này dùng mô hình đã lưu, không huấn luyện lại, chạy dưới 3 phút. Sau đó server chạy lại `chuan_bi_du_lieu.py` và mọi trang tự làm mới. Nhật ký hiện trực tiếp.
- **⇪ Tải dữ liệu mới**: tải lên 5 tệp CSV gốc (`Phase 0 - Sales.csv`, `Phase 0 - Price.csv`, `Phase 1 - Sales.csv`, `Phase 1 - Price.csv`, `Phase 2 - Sales.csv`). Server kiểm tra cột. Thư mục `raw/` cũ được sao lưu thành `raw_sao_luu_<thời điểm>`, rồi server dự báo lại như trên.

Server chỉ nghe trên 127.0.0.1. Nó chỉ dùng thư viện chuẩn của Python và pandas.

## Cấu trúc

```
chuan_bi_du_lieu.py     Gold (parquet) -> web/du_lieu/*.json (một tệp cho mỗi trang)
server.py               máy chủ + API: /api/trang_thai, /api/chuoi, /api/chay, /api/tai_len
nguon/                  số liệu báo cáo ngoài Gold: bảng thực nghiệm, bootstrap, phân cụm, CLDL trước/sau, trọng số trộn
web/                    index.html, app.css, app.js, plotly.min.js (chạy không cần mạng)
```
