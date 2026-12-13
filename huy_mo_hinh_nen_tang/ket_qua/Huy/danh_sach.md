# Danh sách mô hình nền tảng đã công bố (họ nen_tang, Huy)

Nhánh trong họ này là cách dùng: zero-shot, zero-shot có biến phụ, tinh chỉnh. Mọi mô hình đều chạy được zero-shot, nên mỗi mô hình được ghi một dòng, với cột cho biết nó dùng được ở nhánh nào.

Ba điều cần xét theo đặc điểm của VN1:
- **Biến phụ:** VN1 có giá.
- **Nhiều số 0:** khoảng một nửa số ô bằng 0, và các nhóm intermittent, lumpy rất thưa.
- **Độ dài chuỗi:** chuỗi tuần ngắn, tối đa 183 tuần. Nhiều chuỗi mới có dưới 26 tuần, và nhà bán hàng 0 chỉ có lịch sử thật từ 29/08/2022.

## 1. Mô hình đã công bố

| Mô hình | Năm | Bài báo | Hội nghị / tạp chí | Zero-shot | Có biến phụ | Tinh chỉnh |
|---|---|---|---|---|---|---|
| TimeGPT-1 | 2023 | Garza, Mergenthaler-Canseco: TimeGPT-1 | arXiv 2310.03589 (không qua bình duyệt, đóng mã) | Có | Có | Có (qua API) |
| Lag-Llama | 2023 | Rasul và cộng sự: Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting | arXiv 2310.08278 | Có | Không | Có |
| Chronos | 2024 | Ansari và cộng sự: Chronos: Learning the Language of Time Series | TMLR 2024 | Có | Không | Có |
| TimesFM | 2024 | Das và cộng sự: A decoder-only foundation model for time-series forecasting | ICML 2024 | Có | Có từ bản 2.5 (XReg) | Có |
| Moirai | 2024 | Woo và cộng sự: Unified Training of Universal Time Series Forecasting Transformers | ICML 2024 | Có | Có | Có |
| MOMENT | 2024 | Goswami và cộng sự: MOMENT: A Family of Open Time-series Foundation Models | ICML 2024 | Có (yếu ở dự báo) | Không | Có |
| Tiny Time Mixers (TTM) | 2024 | Ekambaram và cộng sự: Tiny Time Mixers (TTMs) | arXiv 2401.03955; NeurIPS 2024 theo hiểu biết, chưa kiểm lại | Có | Có khi tinh chỉnh | Có |
| Chronos-Bolt | 2024 | Không có bài riêng; trang mô hình và blog của Amazon | (không có) | Có | Không | Có |
| Time-MoE | 2025 | Shi và cộng sự: Time-MoE: Billion-Scale Time Series Foundation Models with Mixture of Experts | ICLR 2025 | Có | Không | Có |
| Moirai-MoE | 2025 | Liu và cộng sự: Moirai-MoE: Empowering Time Series Foundation Models with Sparse Mixture of Experts | ICML 2025 | Có | Không | Có |
| Sundial | 2025 | Liu và cộng sự: Sundial: A Family of Highly Capable Time Series Foundation Models | ICML 2025 | Có | Không | Có |
| TiRex | 2025 | Auer và cộng sự: TiRex: Zero-Shot Forecasting Across Long and Short Horizons with Enhanced In-Context Learning | NeurIPS 2025 | Có | Không | Chưa có công cụ chính thức |
| Chronos-2 | 2025 | Ansari và cộng sự: Chronos-2: From Univariate to Universal Forecasting | arXiv 2510.15821 (báo cáo kỹ thuật) | Có | Có (quá khứ và tương lai đã biết) | Có (LoRA hoặc toàn bộ) |
| TimesFM 2.5, Moirai 2.0 | 2025 | Trang mô hình / báo cáo kỹ thuật | (không có hội nghị) | Có | TimesFM 2.5 có, Moirai 2.0 không | Có |

Hội nghị và tạp chí được kiểm trên trang của ICML (proceedings.mlr.press), ICLR, NeurIPS, TMLR (mlanthology.org) và arXiv ngày 27/10/2026, trừ dòng TTM như đã ghi.

## 2. Xét 3 điều và chọn mô hình

| Mô hình | Nhận giá? | Hợp dữ liệu nhiều số 0? | Chuỗi ngắn hay dài? | Chọn? |
|---|---|---|---|---|
| Chronos-2 | Có, cả giá quá khứ và giá tương lai | Ra 21 phân vị, tức là có phân phối. Hàm mất mát là phân vị, không phải loss cho dữ liệu đếm. Học chéo giữa các chuỗi trong nhóm, nên giúp được chuỗi thưa | Ngữ cảnh đến 8.192 bước. Dùng tốt với chuỗi ngắn nhờ học chéo | **Chạy:** zero-shot, có giá, tinh chỉnh |
| Chronos-Bolt Small | Không | Ra 9 phân vị (có phân phối), hàm mất mát phân vị | Ngữ cảnh 2.048; nhẹ, hợp chuỗi ngắn | **Chạy:** zero-shot, làm mốc một biến |
| Chronos | Không | Lượng tử hóa thành "từ", lấy mẫu ra phân phối | Ngữ cảnh 512 | Không: chậm hơn Bolt nhiều lần, cùng tác giả |
| TimesFM 2.5 | Có (XReg, hồi quy tuyến tính ngoài mô hình) | Có đầu ra phân vị | Thiết kế cho ngữ cảnh dài, đến 16k | Không: XReg chỉ là hồi quy tuyến tính, không có sẵn trong AutoGluon 1.5 |
| Moirai 1.x | Có | Đầu ra là hỗn hợp phân phối, có thành phần nhị thức âm cho dữ liệu đếm | Nhiều cỡ patch, hợp cả chuỗi ngắn | Không: cần thư viện riêng (uni2ts), xung đột phiên bản torch trên Kaggle |
| TiRex | Không | Có phân vị | Thiết kế cho cả tầm ngắn và dài | Không: nhân CUDA cần GPU compute capability từ 8.0, còn T4 của Kaggle chỉ có 7.5 |
| Lag-Llama | Không | Đầu ra phân phối Student-t | Hợp chuỗi có độ trễ mùa vụ | Không: thường kém Chronos trên các bộ đánh giá chung |
| TTM | Có khi tinh chỉnh | Không có đầu ra phân phối mặc định | Ngữ cảnh cố định 512 hoặc 1.024 | Không: chuỗi VN1 ngắn hơn ngữ cảnh tối thiểu, phải độn số 0 |
| TimeGPT | Có | Có khoảng dự báo | Không công bố | Không: đóng mã, phải gửi dữ liệu ra API trả phí |

Kết luận chọn: Chronos-2 là mô hình duy nhất đáp ứng cả ba điều trong cùng một thư viện, và chạy được cả ba nhánh. Chronos-Bolt Small được chạy thêm để có một mô hình một biến làm mốc trong họ.
