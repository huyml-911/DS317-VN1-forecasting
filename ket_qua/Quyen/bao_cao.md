# Họ học sâu cho dự báo doanh thu 13 tuần (VN1): báo cáo chi tiết

Người thực hiện: Quyền.
Mã: `scripts/10_hoc_sau.py`, `scripts/hoc_sau_mo_hinh.py`, `scripts/11_bao_cao_hoc_sau.py`.
Câu trả lời ngắn cho 6 câu hỏi của nhóm: `tra_loi.md`.
Cách chạy lại: `HUONG_DAN.md`.

## Tóm tắt

- Chạy đủ 5 phương pháp (4 nhánh RNN, CNN, MLP, Transformer + 1 mô hình nền tảng) và 3 biến thể có giá, trên toàn bộ 15.053 chuỗi, 4 mốc xác thực + 4 mốc kiểm tra 2023, cùng cách chấm với mô hình cây.
- **Mô hình học sâu tự huấn luyện đều thua mô hình cây.** Tốt nhất trên kiểm tra là TimeXer (Transformer) 62,4 điểm, thua cây một mô hình (59,2) 3,1 điểm. Mô hình được chọn theo đúng quy tắc (tốt nhất trên xác thực) là ModernTCN (CNN), 69,3 điểm, thua cây 10,1 điểm và thua cả naive (65,4).
- **Mô hình nền tảng Chronos-2 (không huấn luyện) mạnh nhất họ này**: 57,8 điểm, có giá 56,5, tốt hơn cây một mô hình 1,4-2,7 điểm trên kiểm tra. Nhưng trên xác thực lại kém cây (69,1 so với 64,0), và chưa loại trừ được khả năng VN1 nằm trong dữ liệu huấn luyện sẵn của nó.
- Ở nhóm intermittent, dự báo **bị trơn**: độ dao động 13 tuần của dự báo chỉ bằng một nửa thực tế (ModernTCN 0,33 so với 0,66), và 79% các tuần thực tế bằng 0 vẫn được dự báo dương.
- **Giá quá khứ gần như không giúp**: TiDE xấu đi 0,4 điểm, TimeXer xấu đi 3,3 điểm, Chronos-2 từ tốt hơn 1,4 đến xấu đi 0,8 tùy cách lấy dự báo điểm.
- Mọi mô hình học sâu huấn luyện đều **dự báo thấp** (Bias -7,6% đến -15,2%), ngược với cây (+5,8%).
- Chi phí: toàn bộ thí nghiệm 116 phút trên GPU GTX 1660 Ti 6 GB; chỉ CPU ước tính trên 25 giờ.


## 1. Khảo sát phương pháp học sâu 2024-2026

Tiêu chí: hội nghị, tạp chí hạng cao (NeurIPS, ICLR, ICML, TMLR, IJF), có mã nguồn, và chạy được trên bài toán của VN1: 15.053 chuỗi ngắn (tối đa 183 tuần), dài ngắn khác nhau, nhiều số 0, một biến phụ là giá.
Ràng buộc thực tế quan trọng nhất: mô hình phải là **toàn cục đơn biến** (một mô hình học chung mọi chuỗi, mỗi lần dự báo một chuỗi).
Các mô hình **đa biến** (một lô = mọi chuỗi cùng lúc, cùng trục thời gian) như TimeMixer, SOFTS, iTransformer, TimeXer bản của neuralforecast không chạy được với 15.000 chuỗi lệch ngày bắt đầu.

| Nhánh | Phương pháp | Nơi công bố | Ý tưởng chính | Dùng được cho VN1? | Chọn |
|---|---|---|---|---|---|
| RNN | **xLSTM** (Beck và cộng sự) | NeurIPS 2024 | LSTM với cổng mũ và bộ nhớ ma trận (mLSTM), huấn luyện song song được | Có, neuralforecast có bản đơn biến | Chọn |
| RNN | xLSTM-Mixer (Kraus và cộng sự) | NeurIPS 2025 | xLSTM + trộn giữa các biến | Thiết kế cho đa biến, chưa có trong neuralforecast | Không |
| RNN | TiRex (Auer và cộng sự) | NeurIPS 2025 | Mô hình nền tảng dựa trên xLSTM, dự báo không cần huấn luyện | Có | Không (hướng mở rộng, mục 9) |
| CNN | **ModernTCN** (Luo & Wang) | ICLR 2024, spotlight | Tích chập theo chiều sâu với nhân lớn trên các patch, tách trộn thời gian và trộn kênh | Có, nhưng neuralforecast không có: viết lại theo mã gốc | Chọn |
| CNN | BiTCN (Sprangers và cộng sự) | IJF 2023 | TCN hai chiều, ít tham số | Có trong neuralforecast | Không (trước 2024) |
| CNN | TimesNet (Wu và cộng sự) | ICLR 2023 | Gấp chuỗi 1 chiều thành ảnh 2 chiều theo chu kỳ | Có | Không (trước 2024) |
| MLP | TimeMixer (Wang và cộng sự) | ICLR 2024 | MLP trộn nhiều thang thời gian | neuralforecast chỉ có bản đa biến | Không |
| MLP | SOFTS (Han và cộng sự) | NeurIPS 2024 | MLP với lõi gom thông tin giữa các biến | Chỉ đa biến | Không |
| MLP | **TiDE** (Das và cộng sự) | TMLR 2023 | Bộ mã hóa - giải mã toàn MLP, có đường riêng cho biến phụ | Có, đơn biến, nhận biến phụ | Chọn (MLP 2024 đều là đa biến) |
| Transformer | **TimeXer** (Wang và cộng sự) | NeurIPS 2024 | Patch của chuỗi mục tiêu + token toàn cục; token toàn cục nhìn sang biến phụ bằng cross-attention | Thiết kế đúng cho "1 mục tiêu + biến phụ"; neuralforecast chỉ có bản đa biến: viết lại bản đơn biến theo mã gốc | Chọn |
| Transformer | iTransformer (Liu và cộng sự) | ICLR 2024 | Attention giữa các biến thay vì giữa các thời điểm | Một mục tiêu một biến phụ thì gần như suy biến | Không |
| Transformer | PatchTST (Nie và cộng sự) | ICLR 2023 | Patch + Transformer, mỗi kênh độc lập | Có | Không (TimeXer là bản kế tiếp, cùng ý patch) |
| Nền tảng | **Chronos-2** (Ansari và cộng sự) | Báo cáo kỹ thuật AWS, arXiv 2510.15821, 2025 | Transformer 120 triệu tham số, huấn luyện sẵn, nhận biến phụ quá khứ và tương lai; hạng 1 fev-bench | Có, không cần huấn luyện | Chọn |
| Nền tảng | TimesFM (Das và cộng sự), Moirai (Woo và cộng sự) | ICML 2024 | Mô hình nền tảng thế hệ đầu | Có | Không (Chronos-2 mạnh hơn trên fev-bench, nhận biến phụ) |
| Bảng (tabular) | TabM (Gorishniy và cộng sự), TabPFN v2 (Hollmann và cộng sự) | ICLR 2025; Nature 2025 | Học sâu cho dữ liệu bảng | Cần đặc trưng tự tạo như mô hình cây, khác định nghĩa của họ này | Không (mục 9) |

Bằng chứng ngoài về bài toán gần giống: Hobor và cộng sự (arXiv 2506.05941, 2025) so sánh trên bán lẻ gián đoạn, cây (XGBoost RMSE 4,83) thắng N-HiTS (12,76) và TFT (7,77).
Cuộc thi VN1 (theo bảng "SOTA dự báo doanh số bán lẻ theo tuần" của nhóm): chủ yếu LightGBM + tổ hợp; hạng 1 tự báo cáo có dùng Moirai tinh chỉnh (Vandeput, Foresight số 77, 2025).

Nguồn đã kiểm tra:
[xLSTM](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c2ce2f2701c10a2b2f2ea0bfa43cfaa3-Abstract.html),
[xLSTM-Mixer](https://neurips.cc/virtual/2025/poster/118697),
[TiRex](https://papers.neurips.cc/paper_files/paper/2025/hash/5356603f9c47399adfd372f77a677057-Abstract-Conference.html),
[ModernTCN](https://proceedings.iclr.cc/paper_files/paper/2024/hash/86b1437c1e4c3b3c4debff98234a67e7-Abstract-Conference.html) ([mã](https://github.com/luodhhh/ModernTCN)),
[BiTCN](https://arxiv.org/abs/2112.02905),
[TimeMixer](https://arxiv.org/abs/2405.14616),
[TiDE](https://mlanthology.org/tmlr/2023/das2023tmlr-longterm),
[TimeXer](https://proceedings.neurips.cc/paper_files/paper/2024/hash/0113ef4642264adc2e6924a3cbbdf532-Abstract.html),
[Chronos-2](https://arxiv.org/abs/2510.15821),
[Hobor và cộng sự](https://arxiv.org/abs/2506.05941).

## 2. Năm phương pháp được chạy: vào gì, ra gì

Đầu vào chung: chuỗi doanh thu tuần của một chuỗi nhà bán hàng x kho x sản phẩm, 52 tuần gần nhất trước mốc (Chronos-2: toàn bộ lịch sử trước mốc).
Biến thể "+ giá": thêm đúng một chuỗi giá quá khứ cùng 52 tuần.
Đầu ra chung: 13 số, doanh thu dự báo của 13 tuần sau mốc, sinh một lần (dự báo trực tiếp, không cuốn chiếu).
Không có lag hay đặc trưng tự tạo nào: mô hình tự học từ chuỗi thô.

| Mô hình | Nhánh | Bên trong làm gì | Số tham số |
|---|---|---|---|
| xLSTM (mLSTM) | RNN | Chiếu mỗi tuần thành vector 128 chiều, đi qua 2 khối mLSTM: mỗi tuần cập nhật một bộ nhớ ma trận bằng cổng mũ (quyết định nhớ thêm bao nhiêu, quên bao nhiêu), trạng thái truyền sang tuần sau. Trạng thái cuối qua MLP ra 13 tuần. | 239.426 |
| ModernTCN | CNN | Cắt 52 tuần thành 13 đoạn 8 tuần (bước 4), mỗi đoạn nhúng thành 64 kênh. Bộ lọc 1 chiều nhân 13 (cộng nhánh nhân 5) trượt dọc các đoạn, bắt mẫu kéo dài vài tuần đến cả năm; sau đó 2 khối tích chập 1x1. Làm phẳng rồi một lớp tuyến tính ra 13 tuần. | 48.525 |
| TiDE | MLP | Nối 52 tuần (và giá, nếu có, nén còn 4 số mỗi tuần) thành một vector, qua 2 khối MLP có nối tắt để mã hóa, 2 khối để giải mã ra 13 x 16 số, rồi một MLP nhỏ cho từng tuần ra 13 số; cộng thêm một đường tuyến tính thẳng từ 52 tuần sang 13 tuần. | 664.197 (có giá: 772.249) |
| TimeXer | Transformer | Cắt 52 tuần thành 13 patch 4 tuần + 1 token toàn cục. Self-attention: mỗi patch tự chọn patch nào khác cần nhìn. Cả chuỗi giá (hoặc chính chuỗi doanh thu khi không có giá) nhúng thành 1 token ngoại sinh; chỉ token toàn cục đọc nó bằng cross-attention. Làm phẳng ra 13 tuần. | 428.557 |
| Chronos-2 | Transformer, nền tảng | Không học trên VN1. Nhận toàn bộ lịch sử (và chuỗi giá như biến phụ quá khứ), chuẩn hóa, cắt patch, chạy qua Transformer đã huấn luyện sẵn trên dữ liệu khác, trả về 9 phân vị cho mỗi tuần trong 13 tuần. | 119,5 triệu |

## 3. Thiết lập thí nghiệm

### 3.1 Dữ liệu và cách chấm

- Đầu vào: `clean/vn1_long.parquet` (sinh bởi `scripts/01_clean.py`), cột `revenue` từ `history_start_week` (bỏ giai đoạn phẳng của nhà bán hàng 0), cột `price_raw` để dựng giá quá khứ.
- Mốc giống hệt mô hình cây (`scripts/06_forecast.py`, `07_forecast_v2.py`): xác thực 2022-01-10, 2022-04-11, 2022-07-11, 2022-10-10; kiểm tra 2023-01-09, 2023-04-10, 2023-07-10, 2023-10-09.
- Chấm bằng chính hàm `vn1()` và `summarize()` của `07_forecast_v2.py`: điểm VN1 = MAE% + |Bias%| tính riêng từng kỳ 13 tuần rồi lấy trung bình 4 kỳ. Vì vậy điểm so được trực tiếp với mô hình cây.
- Quy tắc hậu xử lý giống mô hình cây: chuỗi chưa ra mắt, dormant (26 tuần không bán), no_price dự báo 0; cắt số âm về 0.

### 3.2 Chống rò rỉ dữ liệu

- Mỗi mốc: cắt dữ liệu ở tuần o - 1 trước khi làm bất cứ việc gì, rồi huấn luyện lại mô hình từ đầu.
- Chuẩn hóa tính trên lịch sử trước mốc; dừng sớm dựa trên 13 tuần cuối trước mốc.
- Giá: chỉ giá quá khứ. Không dùng giá của 13 tuần tương lai vì (a) không biết trước, (b) `price_raw` chỉ có ở tuần có bán nên giá tương lai làm lộ việc có bán hay không. Không dùng cột `price` của file sạch vì nó đã điền lùi (bfill) qua cả tương lai.
- Trọng số huấn luyện của mỗi cửa sổ chỉ dùng doanh thu trước điểm cắt của cửa sổ đó (trễ 13 tuần).
- **Kiểm chứng bằng thí nghiệm can thiệp**: thay toàn bộ doanh thu và giá từ mốc 2023-01-09 trở đi bằng số ngẫu nhiên. Kết quả: đầu vào mô hình (kể cả cột giá và trọng số) giống hệt từng ô; dự báo của Chronos-2 + giá và TiDE + giá lệch đúng 0,0.
- Mốc kiểm tra không được dùng để chọn bất cứ thứ gì.

### 3.3 Chống quá khớp

- Dừng sớm: kiểm tra MAE trên 13 tuần cuối trước mốc mỗi 100 bước, dừng sau 5 lần không cải thiện (tối đa 2.000 bước).
- Dropout 0,1-0,3 tùy mô hình; mô hình nhỏ (48 nghìn đến 0,8 triệu tham số, trừ Chronos-2 không huấn luyện).
- Chọn cấu hình chỉ trên mốc xác thực, và chọn **một lần** cho mọi mô hình (xem 3.4), để không "dò" riêng từng mô hình.
- Chuỗi có dưới 27 tuần lịch sử chỉ được dự báo, không dùng để huấn luyện.

### 3.4 Cấu hình huấn luyện chung

Điểm VN1 phạt cả sai số tuyệt đối lẫn độ lệch tổng, và tính theo doanh thu (chuỗi bán nhiều nặng hơn).
Mặc định của neuralforecast (hàm mất mát MAE, mọi cửa sổ nặng như nhau) lệch khỏi cả hai điều này: MAE học trung vị nên dự báo thấp ở chuỗi gián đoạn.
Vì vậy thử 4 cấu hình trên 4 mốc xác thực, bằng TiDE (mô hình rẻ nhất), rồi dùng cấu hình tốt nhất cho mọi mô hình huấn luyện:

| Cấu hình | Hàm mất mát | Trọng số cửa sổ |
|---|---|---|
| mae_p0 | MAE | như nhau |
| mae_p1 | MAE | tỷ lệ mức doanh thu trước cửa sổ |
| mse_p0 | MSE | như nhau |
| mse_p1 | MSE | tỷ lệ mức doanh thu trước cửa sổ |

Kết quả (điểm VN1 trung bình 4 mốc xác thực, TiDE): mae_p0 84,2; **mae_p1 78,8**; mse_p0 85,2; mse_p1 84,2.
Được chọn: **MAE + trọng số theo mức doanh thu**.
Căn hàm mất mát theo đúng cách chấm (chuỗi bán nhiều nặng hơn) giúp 5,4 điểm; MSE không giúp vì nhạy với các tuần đột biến.

Chronos-2 không huấn luyện; chỉ chọn dùng trung vị hay trung bình (trung bình 9 phân vị) làm dự báo điểm, trên mốc xác thực.

### 3.5 Một lỗi tìm ra khi chạy thử: chuẩn hóa theo cửa sổ

Lần chạy thử đầu, xLSTM dừng vì hàm mất mát ra NaN và TiDE kém hơn naive.
Nguyên nhân: mặc định của neuralforecast chuẩn hóa từng cửa sổ 52 tuần bằng trung vị và độ lệch tuyệt đối của chính cửa sổ đó.
Với chuỗi gián đoạn, cửa sổ 52 tuần toàn số 0 có thang = 1, nên doanh thu 13 tuần sau (hàng nghìn) thành giá trị chuẩn hóa hàng nghìn.
Đo trên 1.500 chuỗi: trung vị của |mục tiêu chuẩn hóa| lớn nhất mỗi cửa sổ là 2,3 nhưng phân vị 99 là 49,9 và lớn nhất là 1.001.
Sửa tận gốc: chuẩn hóa theo từng chuỗi trên toàn bộ lịch sử trước mốc (`local_scaler_type="standard"`), không chuẩn hóa lại theo cửa sổ.
Trên cùng tập con và mốc: TiDE từ 1,079 xuống 0,947 điểm VN1; xLSTM hết NaN.

### 3.6 Theo dõi thí nghiệm và tái lập

- MLflow (`mlruns/mlflow.db`): mỗi run ghi tham số, phiên bản thư viện, commit git (kèm cờ nếu có sửa chưa commit), mã băm của dữ liệu và của mã nguồn, điểm từng mốc, thời gian, và bản sao mã nguồn.
- Checkpoint sau mỗi (giai đoạn, mô hình, mốc) trong `ket_qua/Quyen/_cache/`; chạy lại bỏ qua phần đã có.
- Hạt giống cố định (0). Chạy thử hai lần liên tiếp trên GPU cho cùng từng chữ số điểm.
- Phiên bản thư viện: `requirements-hoc-sau.txt`.

## 4. Kết quả

### 4.1 Bảng chính (điểm VN1 x 100, thấp hơn là tốt hơn)

Nguồn: `ket_qua.csv`. Cây và naive lấy từ `reports/forecast_v2/results.json` (cùng mốc, cùng hàm chấm).
Cột xác thực của cây là mô hình được chọn trong `07_forecast_v2.py`.

| Mô hình | Nhánh | Giá | Xác thực (4 mốc 2022) | Kiểm tra (4 mốc 2023) | MAE% | Bias% |
|---|---|---|---:|---:|---:|---:|
| Cây GBM v2, trộn theo nhóm | cây | có | 64,3 | **55,6** | 50,4 | +3,5 |
| Chronos-2 + giá | nền tảng | có | 69,1 | 56,5 | 48,9 | -7,9 |
| Chronos-2 | nền tảng | không | 70,0 | 57,8 | 53,1 | +1,9 |
| Cây GBM v2, một mô hình | cây | có | 64,0 | 59,2 | 52,0 | +5,8 |
| TimeXer | Transformer | không | 76,9 | 62,4 | 55,0 | -7,6 |
| Naive | cơ sở | không | 73,7 | 65,4 | 55,7 | -0,9 |
| TimeXer + giá | Transformer | có | 79,7 | 65,7 | 54,7 | -11,2 |
| xLSTM | RNN | không | 82,4 | 66,7 | 54,0 | -12,8 |
| TiDE | MLP | không | 78,8 | 67,0 | 57,6 | -9,6 |
| TiDE + giá | MLP | có | 78,6 | 67,4 | 57,7 | -9,9 |
| ModernTCN | CNN | không | **75,4** | 69,3 | 54,2 | -15,2 |

![so sánh](hinh_so_sanh.png)

Đọc bảng:

- Trong 4 nhánh tự huấn luyện, thứ hạng trên xác thực và kiểm tra **không khớp**: ModernTCN tốt nhất trên xác thực nhưng kém nhất trên kiểm tra; TimeXer ngược lại.
  Khoảng cách giữa các nhánh (62-69 điểm) cùng cỡ với dao động giữa các mốc của cùng một mô hình (TimeXer: 66,2 / 57,8 / 59,6 / 66,0), nên **không có nhánh nào thắng rõ ràng**.
  Kết luận chắc chắn hơn nằm ở cấp họ: học sâu tự huấn luyện thua cây 3-10 điểm và quanh mức naive.
- MAE% của học sâu (54-58) không quá xa cây (52); phần thua chủ yếu đến từ **độ lệch**: học sâu dự báo thấp 8-15%.
  Lý do: hàm mất mát MAE học trung vị; với doanh thu lệch phải và nhiều số 0, trung vị thấp hơn trung bình.
  Cây dùng hàm mất mát Poisson (học trung bình) nên lệch dương nhẹ.
- Chronos-2 là ngoại lệ: không huấn luyện mà đứng thứ 2-3.
  Lợi thế lớn nhất ở nhóm smooth (39,1 so với cây 42,5) và new (81,0 so với 90,8): chuỗi mới ít lịch sử, mô hình huấn luyện sẵn trên dữ liệu khác bù được.

### 4.2 Theo nhóm kiểu nhu cầu (kiểm tra)

| Nhóm | ModernTCN (chọn theo xác thực) | TimeXer | Chronos-2 + giá | Cây một mô hình | Naive |
|---|---:|---:|---:|---:|---:|
| smooth | 45,4 | 41,1 | **39,1** | 42,5 | 54,3 |
| erratic | 75,4 | 69,1 | **62,9** | 63,2 | 81,9 |
| intermittent | 99,8 | 90,7 | 87,5 | **84,4** | 84,8 |
| lumpy | 121,6 | 109,2 | 95,7 | **90,3** | 91,8 |
| new | 82,2 | **79,0** | 81,0 | 90,8 | 80,2 |

![theo nhóm](hinh_theo_nhom.png)

Học sâu tự huấn luyện thua nặng nhất ở intermittent và lumpy (thua cả naive), là các nhóm nhiều số 0.

### 4.3 Dự báo ở nhóm intermittent có bị trơn không?

Có.
Đo trên 4 mốc kiểm tra, các chuỗi intermittent có đủ 13 tuần thực tế.
"Độ dao động" = độ lệch chuẩn / trung bình của 13 tuần, lấy trung bình có trọng số doanh thu thực tế.

| Mô hình | Độ dao động dự báo | Độ dao động thực tế | Tuần thực tế bằng 0 | Trong số đó, bị dự báo dương |
|---|---:|---:|---:|---:|
| ModernTCN | 0,33 | 0,66 | 60% | 79% |
| xLSTM | 0,32 | 0,66 | 60% | 78% |
| TiDE | 0,26 | 0,66 | 60% | 91% |
| TimeXer | 0,24 | 0,66 | 60% | 92% |
| Chronos-2 | 0,14 | 0,66 | 60% | 100% |

"Bị dự báo dương" = dự báo lớn hơn 5% mức dự báo trung bình của chính chuỗi đó.

Ba chuỗi minh họa (mốc 2023-10-09; ba chuỗi intermittent doanh thu lớn nhất có 5-10/13 tuần bằng 0; mô hình ModernTCN, được chọn theo xác thực):

![chuỗi 1](hinh_intermittent_1.png)
![chuỗi 2](hinh_intermittent_2.png)
![chuỗi 3](hinh_intermittent_3.png)

Mô hình trả về một đường gần phẳng quanh mức trung bình gần đây, trong khi thực tế lúc 0 lúc bán vài nghìn.
Đây đúng là điều hàm mất mát điểm (MAE hay MSE) khuyến khích: khi không đoán được tuần nào có bán, con số tối ưu cho từng tuần là một mức cố định.
Đường trơn không hẳn sai theo điểm VN1 (tổng 13 tuần vẫn có thể đúng), nhưng nó không cho biết tuần nào cần hàng.

### 4.4 Thêm giá làm biến phụ

| Mô hình | Không giá | Có giá | Chênh trên kiểm tra (âm = tốt hơn) | Chênh trên xác thực |
|---|---:|---:|---:|---:|
| TiDE | 67,0 | 67,4 | +0,4 | -0,3 |
| TimeXer | 62,4 | 65,7 | +3,3 | +2,8 |
| Chronos-2, dự báo trung vị | 57,9 | 56,5 | -1,4 | -1,7 |
| Chronos-2, dự báo trung bình | 57,8 | 58,6 | +0,8 | -0,3 |

![giá](hinh_gia.png)

Chronos-2 không giá được chọn (theo xác thực) dùng trung bình, có giá dùng trung vị; hai dòng cuối so cùng kiểu dự báo điểm để tách riêng tác dụng của giá.
Giá quá khứ gần như không giúp mô hình tự huấn luyện, và chỉ giúp Chronos-2 một chút khi lấy trung vị.
Lý do có thể (suy luận, chưa kiểm chứng riêng):
(1) giá trong VN1 ít đổi, phần lớn là giá của lần bán gần nhất được điền tiến;
(2) chỉ dùng được giá quá khứ, còn giá tương lai (thứ thật sự giải thích nhu cầu) không biết trước;
(3) với mô hình nhỏ, thêm một kênh đầu vào nhiều nhiễu làm tăng phương sai.

### 4.5 Theo tầm dự báo

![theo tầm](hinh_theo_tam.png)

MAE% tăng từ khoảng 38-46% ở 4 tuần đầu lên 60-65% ở tuần 9-13 (ModernTCN; Chronos-2 + giá thấp hơn 2-10 điểm ở mọi tầm).
Độ lệch âm ở gần như mọi tầm, không chỉ ở tầm xa.

## 5. Chi phí chạy và GPU

Đo trên máy local: GTX 1660 Ti 6 GB, Windows 11.

Chạy thử (`--smoke`: 1.500 chuỗi, 2 mốc, 30 bước): **103 giây** cho toàn bộ pipeline.

Đo 200 bước huấn luyện, toàn bộ 15.053 chuỗi, một mốc:

| Mô hình | GPU | CPU | CPU chậm hơn |
|---|---:|---:|---:|
| TiDE | 11 s | 21 s | 2 lần |
| TimeXer | 17 s | 162 s | 9,5 lần |
| xLSTM | 60 s | 942 s | 16 lần |

Chạy đầy đủ (32 lần huấn luyện + 16 lần suy luận Chronos-2, có dừng sớm): **116 phút trên GPU**.
Thời gian huấn luyện trung bình mỗi mốc: TiDE 49 s, ModernTCN 69 s, TimeXer 115 s, xLSTM 413 s; Chronos-2 suy luận 12-41 s mỗi mốc.
Riêng xLSTM chiếm khoảng 55 phút.
Chỉ CPU ước tính trên 25 giờ (xLSTM khoảng 21 giờ), nên cần GPU; GPU 6 GB là đủ.

## 6. Khoảng trống khi áp họ này vào VN1

- **Kỹ thuật: không mô hình hóa riêng "có bán hay không" và "bán bao nhiêu".**
  Hàm mất mát điểm trên chuỗi nhiều số 0 cho ra đường trơn và lệch âm (Bias -7,6% đến -15,2%; 78-92% tuần bằng 0 bị dự báo dương; nhóm lumpy 109-122 điểm).
  Khắc phục cần một đầu ra phân phối có khối lượng tại 0 (Tweedie, negative binomial, hurdle) hoặc tách hai bài toán, thay vì MAE/MSE.
  Kèm theo: chuẩn hóa theo cửa sổ (mặc định của thư viện) hỏng với chuỗi gián đoạn (mục 3.5), và hàm mất mát mặc định không theo trọng số doanh thu như điểm VN1 (sửa được 5,4 điểm, mục 3.4).
- **Ứng dụng: VN1 thiếu đúng loại biến phụ mà học sâu giỏi khai thác.**
  TiDE và TimeXer được thiết kế cho biến biết trước tương lai (giá kế hoạch, khuyến mãi, lịch nghỉ).
  VN1 chỉ có giá quá khứ, và giá chỉ ghi khi có bán; kết quả là thêm giá không giúp (TimeXer xấu đi 3,3 điểm).
  Thêm vào đó: lịch sử ngắn (tối đa 183 tuần, nhiều chuỗi mới), và thứ hạng giữa các mô hình học sâu đổi chiều giữa xác thực và kiểm tra, nên khó chọn mô hình tin cậy khi vận hành.

## 7. Gợi ý cho phương pháp đề xuất của nhóm

Lấy từ họ này:

- **Chronos-2 làm một thành phần trong tổ hợp theo nhóm** (như cách `07_forecast_v2.py` trộn GBM với naive, TSB).
  Không cần huấn luyện, 1-2 phút cho toàn bộ dữ liệu, mạnh ở smooth (39,1) và new (81,0), và độ lệch ngược dấu với cây (cây +5,8%, Chronos-2 + giá -7,9%) nên trộn có thể triệt tiêu một phần độ lệch.
  File `du_bao_chronos2*.parquet` có cả mốc xác thực (cột `tap`) để học tỷ lệ trộn mà không đụng mốc kiểm tra.
- **Hai bài học huấn luyện dùng được cho mọi mô hình**: chuẩn hóa theo cả chuỗi trước mốc (không theo cửa sổ), và trọng số mẫu theo mức doanh thu.

Cần vá:

- Nhóm intermittent và lumpy: không giao cho học sâu với hàm mất mát điểm; giữ cây/TSB, hoặc thử đầu ra Tweedie / mô hình hai phần.
- Độ lệch âm: nếu dùng học sâu, hiệu chỉnh độ lệch theo nhóm trên mốc xác thực, hoặc dùng hàm mất mát học trung bình (Poisson/Tweedie) thay MAE.
- Rủi ro nhiễm dữ liệu của Chronos-2: VN1 công khai trên Kaggle từ 2024, Chronos-2 ra 10/2025; chưa tìm thấy nguồn xác nhận VN1 nằm hay không nằm trong dữ liệu huấn luyện sẵn.
  Nên ghi rõ khi báo cáo, hoặc đối chiếu với một mô hình nền tảng công bố danh sách dữ liệu huấn luyện.

## 8. Hạn chế của thí nghiệm này

- Một hạt giống ngẫu nhiên cho mỗi mô hình (giới hạn thời gian); khác biệt dưới khoảng 3 điểm giữa các mô hình học sâu không nên coi là chắc chắn.
- Siêu tham số kiến trúc lấy theo bài báo gốc, thu nhỏ cho dữ liệu ngắn; không dò siêu tham số riêng từng mô hình (cố ý, để tránh quá khớp vào xác thực).
  Nhiều lần huấn luyện chạm trần 2.000 bước, có thể còn cải thiện khi cho nhiều bước hơn.
- ModernTCN và TimeXer là bản viết lại đơn biến theo mã gốc, không phải mã gốc chạy nguyên văn (mã gốc là đa biến).
- So với "cây của Vy": thư mục `ket_qua/Vy/` chưa có trong kho, nên dùng mô hình cây GBM v2 của `07_forecast_v2.py` làm đại diện (cùng mốc, cùng hàm chấm).
  Khi có kết quả của Vy, đối chiếu lại cột `diem_vn1_test`.
- Không tổ hợp học sâu với cây ở đây (phần việc của Đăng), nên chưa có bằng chứng định lượng cho gợi ý trộn ở mục 7.

## 9. Hướng mở rộng

- TiRex (NeurIPS 2025, nền tảng dựa trên xLSTM) và TimesFM-2.5: cùng kiểu suy luận như Chronos-2, rẻ để thử thêm.
- Đầu ra phân phối Tweedie hoặc negative binomial trong neuralforecast (`DistributionLoss`) cho các mô hình đã có.
- Học sâu cho dữ liệu bảng (TabM, ICLR 2025) trên chính bộ đặc trưng của mô hình cây: thuộc hướng "dữ liệu bảng", khác họ "tự học từ chuỗi thô" ở đây.

## 10. Tái lập

```bash
.venv/Scripts/python scripts/10_hoc_sau.py
.venv/Scripts/python scripts/11_bao_cao_hoc_sau.py
```

Môi trường của lần chạy này (`tom_tat_chay.json`): Python 3.12.9, torch 2.14.1+cu126, neuralforecast 3.3.0, chronos-forecasting 2.3.2, mlflow 3.17.2; mã băm dữ liệu `b0bf6d7e...`, mã băm mã nguồn `092104a1...`.
Nhật ký đầy đủ: `nhat_ky_chay.log`.
Theo dõi thí nghiệm: `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.

