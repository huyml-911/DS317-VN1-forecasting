# Họ mô hình nền tảng trên VN1 (Huy)

> Bảng chính là `ket_qua.csv` theo hướng dẫn chung của nhóm (notebook bản 3, Kaggle T4, 8 mốc: 4 mốc xác thực 2022 để chọn, 4 mốc kiểm tra 2023 chỉ báo cáo; tinh chỉnh lại ở từng mốc). Các bảng phụ bên dưới (độ đo bổ sung, so với bản trộn) dùng kết quả 4 mốc kiểm tra của bản 2 (`ket_qua_4moc.csv`); điểm kiểm tra của ba mô hình zero-shot trùng nhau giữa hai bản. Điểm VN1 = MAE% + |Bias%| từng kỳ 13 tuần, trung bình 4 kỳ; càng thấp càng tốt.

> Đầu vào: notebook Kaggle tự làm sạch dữ liệu thô bằng đúng logic của `scripts/01_clean.py`, thay vì đọc `clean/vn1_long.csv`. Bước này đã được kiểm: naive tính ra 65,38 trên test, khớp với code của nhóm. Tinh chỉnh làm theo hướng dẫn chạy chung, tức là tinh chỉnh lại ở cả 8 mốc; GPU đủ nên không cần bản `_2lan`.

## 1. Ba cách dùng

| Cách dùng | Làm gì | Mô hình làm được | Chạy trong bài |
|---|---|---|---|
| Zero-shot | Giữ nguyên trọng số đã huấn luyện sẵn, chỉ đưa lịch sử doanh thu của chuỗi vào, mô hình trả ra 13 tuần dự báo. Không học gì từ VN1. | Mọi mô hình nền tảng | Chronos-Bolt Small, Chronos-2 |
| Zero-shot có biến phụ | Như trên nhưng đưa thêm giá: giá quá khứ và giá 13 tuần tới. Giá tới được giữ bằng giá gần nhất trước mốc, vì giá thật của tương lai chưa biết và còn để lộ tuần nào có bán. | Chỉ một số mô hình: Chronos-2, TimesFM 2.5 (qua XReg), Moirai 1.x. Chronos-Bolt, Moirai 2.0, TiRex chỉ nhận một chuỗi. | Chronos-2 + giá |
| Tinh chỉnh | Học tiếp mô hình trên lịch sử VN1 đến hết 27/12/2021. Mặc định chỉ học thêm một lớp nhỏ (LoRA), không sửa toàn bộ trọng số. Sau đó dự báo như zero-shot. | Chronos, Chronos-Bolt, Chronos-2, TimesFM, Moirai (cần GPU) | Chronos-2 tinh chỉnh |

Lưu ý: dữ liệu tinh chỉnh đến hết 2021 không chứa chuỗi nào của nhà bán hàng 0, vì lịch sử dùng được của nhà bán hàng này bắt đầu từ 29/08/2022 (sau giai đoạn số liệu phẳng).

## 2. Kiến trúc các mô hình nền tảng hiện có

| Mô hình (năm, đơn vị) | Kiểu mạng | Cỡ | Huấn luyện sẵn trên | Biến phụ |
|---|---|---|---|---|
| Chronos (2024, Amazon) | Transformer mã hóa-giải mã (T5); giá trị được chia tỷ lệ rồi lượng tử hóa thành "từ" như văn bản | 8M đến 710M | Bộ dữ liệu công khai nhiều lĩnh vực và dữ liệu tổng hợp (TSMixup, KernelSynth)* | Không |
| Chronos-Bolt (2024, Amazon) | T5 mã hóa-giải mã, đầu vào cắt thành đoạn (patch), ra thẳng các phân vị cho nhiều bước | 9M đến 205M | Cùng nguồn với Chronos* | Không |
| Chronos-2 (2025, Amazon) | Chỉ có bộ mã hóa (theo T5), thêm "group attention" để học chéo giữa các chuỗi và biến phụ trong cùng nhóm | 120M | Một phần Chronos Datasets, một phần GIFT-Eval Pretrain, dữ liệu tổng hợp một biến và nhiều biến | Có (quá khứ và tương lai đã biết) |
| TimesFM 2.5 (2025, Google) | Transformer chỉ giải mã, đầu vào là patch | 200M, ngữ cảnh đến 16k | Dữ liệu thật quy mô lớn (Google Trends, lượt xem Wikipedia) và tổng hợp* | Có, qua XReg (từ 10/2025) |
| Moirai 1.x (2024, Salesforce) | Transformer mã hóa có che (masked encoder), "any-variate attention", nhiều cỡ patch | 14M đến 311M | LOTSA, khoảng 27 tỷ quan sát* | Có |
| Moirai 2.0 (2025, Salesforce) | Chuyển sang Transformer chỉ giải mã, một cỡ patch, ra phân vị | 11,4M / 87,1M / 305M | Khoảng 36 triệu chuỗi, 295 tỷ quan sát: GIFT-Eval Pretrain, Chronos-Mixup, KernelSynth, dữ liệu vận hành nội bộ Salesforce | Không (tác giả bỏ vì ít lợi) |
| TiRex (2025, NX-AI) | xLSTM (mạng hồi quy, không phải Transformer) | 35M | GIFT-Eval Pretrain và Chronos Datasets | Không |
| Lag-Llama (2024) | Transformer chỉ giải mã kiểu LLaMA, đầu vào là các giá trị trễ | khoảng 2,5M | Khoảng 27 bộ dữ liệu công khai* | Không |
| TTM (2024, IBM) | MLP-Mixer cỡ rất nhỏ, không có attention | khoảng 1M | Dữ liệu công khai (Monash, LibCity)* | Có khi tinh chỉnh |

\* Ghi theo hiểu biết, chưa mở lại bài gốc; kiểm tra trước khi trích dẫn. Các dòng còn lại lấy từ trang mô hình hoặc bài báo (xem Nguồn).

Nhận xét chung: phần lớn là Transformer, khác nhau ở cách cắt chuỗi (lượng tử hóa thành từ hay patch), chiều dự báo (mã hóa-giải mã, chỉ mã hóa, hay chỉ giải mã tự hồi quy) và việc có nhận biến phụ hay không. Ngoại lệ là TiRex (xLSTM) và TTM (MLP-Mixer). Không mô hình nào được huấn luyện riêng cho bán lẻ có nhiều tuần bằng 0.

Vì sao chọn Chronos-Bolt Small và Chronos-2 để chạy: cả hai chạy qua cùng một thư viện (AutoGluon 1.5) cho đủ ba cách dùng; Chronos-2 là mô hình đầu bảng fev-bench và nhận được giá; Chronos-Bolt Small là mô hình một biến nhẹ để so. TiRex cần GPU có compute capability từ 8.0 cho nhân CUDA, GPU T4 của Kaggle chỉ 7.5.

## 3. Trả lời

Kết quả theo hướng dẫn chung (`ket_qua.csv`):

| Nhánh | Mô hình | VN1 xác thực | VN1 kiểm tra | MAE% | Bias% | smooth | erratic | intermittent | lumpy | Phút |
|---|---|---|---|---|---|---|---|---|---|---|
| (mốc so sánh) | naive | 73,67 | 65,38 | 55,68 | -0,39 | 54,29 | 81,91 | 84,77 | 91,79 | 0 |
| zero_shot | ChronosBolt_small | 71,46 | 59,59 | 50,42 | -9,17 | 38,71 | 64,00 | 88,07 | 93,74 | 3,6 |
| zero_shot | Chronos2 | 68,96 | 56,99 | 47,92 | -9,08 | 37,44 | 61,17 | 87,76 | 96,26 | 4,9 |
| bien_phu | Chronos2_co_gia | **68,64** | 57,28 | 48,20 | -9,09 | 40,47 | 63,82 | 84,06 | 94,55 | 6,1 |
| tinh_chinh | Chronos2_tinh_chinh | 75,00 | 61,60 | 46,80 | -14,80 | 38,37 | 61,82 | 93,50 | 103,64 | 26,6 |

- Chọn theo xác thực: Chronos2_co_gia (68,64), nhỉnh hơn Chronos2 0,32 điểm; trên kiểm tra hai bản gần bằng nhau (57,28 so với 56,99).
- Tinh chỉnh LoRA lại ở cả 8 mốc (không cần phương án 2 lần) vẫn kém zero-shot ở cả xác thực (75,00 so với 68,96) và kiểm tra (61,60 so với 56,99): MAE% thấp nhất nhưng lệch âm -14,8%, và kém hẳn ở nhóm intermittent, lumpy.
- Naive xác thực tính bằng `vn1()` của nhóm ra 73,67 (khớp `reports/forecast_v2/results.json`), không phải 63,0 như hướng dẫn ghi.

Các câu trả lời dưới đây dùng số 8 mốc trong `ket_qua.csv`. Danh sách mô hình đã công bố và lý do chọn nằm ở [danh_sach.md](danh_sach.md); phần 3 dòng cho từng mô hình nằm ở [giai_thich.md](giai_thich.md).

**Mỗi mô hình đã chạy hoạt động thế nào?**
- Chronos-Bolt Small: vào lịch sử doanh thu tuần của từng chuỗi (từ `history_start_week` đến trước mốc), được chia theo mức trung bình của chuỗi rồi cắt thành đoạn; ra 9 phân vị cho 13 tuần, lấy cột `mean` làm dự báo. Điểm 59,59, dự báo 4 mốc mất 99 giây.
- Chronos-2: vào lịch sử doanh thu của nhiều chuỗi cùng lúc; group attention cho các chuỗi trong cùng lô tham chiếu nhau; ra phân vị 13 tuần. Điểm 56,99, mất 159 giây.
- Chronos-2 có giá: vào thêm cột giá quá khứ và giá 13 tuần tới (giữ bằng giá gần nhất trước mốc). Điểm 57,28.
- Chronos-2 tinh chỉnh: như Chronos-2 nhưng học thêm lớp LoRA trên lịch sử VN1 trước mỗi mốc (tinh chỉnh lại ở cả 8 mốc, 26,6 phút trên T4). Điểm 61,60. Bản tinh chỉnh một lần đến hết 2021, đúng như đề, ở lần chạy 4 mốc đầu tiên được 63,06.

**Zero-shot thua cây của Vy bao nhiêu điểm?** Trong project chưa có `ket_qua.csv` của Vy, nên mình tạm so với GBM (cây) của mô hình nhóm, chạy lại ở cùng 8 mốc (`so_sanh_cong_bang.csv`). Khi có file của Vy thì thay số.
- Cùng lịch sử từ `history_start_week`: trên validation, zero-shot thua cây 4,9 điểm (Chronos2 68,96 so với GBM 64,04). Trên test thì zero-shot lại hơn cây 2,3 điểm (56,99 so với 59,25).
- Cùng lịch sử từ tuần bán đầu tiên: zero-shot thua cây 5,1 điểm trên validation (63,22 so với 58,08), hơn cây 1,5 điểm trên test (55,16 so với 56,62).
- Khoảng tin cậy 95% bootstrap của chênh lệch test là [-1,8; +4,3], chứa 0, nên hai họ không khác nhau rõ.

**Zero-shot được bao nhiêu điểm?** Chronos-2 zero-shot 56,99 (Chronos-Bolt Small 59,59), tốt hơn naive 8,4 điểm và chỉ kém mô hình chính của nhóm 1,4 điểm (55,6), dù không học gì từ VN1. Lợi thế không đều: Chronos-2 thắng naive rất xa ở kỳ 09/01 (55,93 so với 82,96) và 09/10 (62,81 so với 74,39), nhưng thua ở kỳ 10/04 (51,74 so với 50,33) và 10/07 (57,49 so với 53,83).

**Tinh chỉnh kéo điểm lên được bao nhiêu?** Không kéo lên. Theo hướng dẫn chung (tinh chỉnh lại ở từng mốc), điểm kiểm tra tệ đi 4,61 (56,99 lên 61,60) và điểm xác thực tệ đi 6,04 (68,96 lên 75,00). Ở lần chạy đầu (tinh chỉnh một lần đến hết 2021), điểm tệ đi 6,07 (56,99 lên 63,06). MAE% có giảm 1,2 điểm (47,92 xuống 46,72), nhưng lệch âm tăng gần gấp đôi (Bias -9,08 thành -16,34), nên tổng điểm kém hơn. Nguyên nhân có thể: dữ liệu tinh chỉnh chỉ đến hết 2021, không có nhà bán hàng 0 và cả năm 2022; hàm mất mát phân vị kéo trung vị về phía số 0 ở chuỗi thưa.

**Có giá so với không có giá chênh bao nhiêu?** Thêm giá làm điểm tệ đi 0,29 (56,99 lên 57,28), tức gần như không giúp. Giá giúp ở kỳ 09/01 (53,38 so với 55,93) và 10/07 (56,64 so với 57,49), nhưng làm tệ kỳ 09/10 có mùa cao điểm cuối năm (67,07 so với 62,81). Lý do có thể là giá tương lai được giữ phẳng nên không mang thông tin mới, trong khi ở VN1 giá chỉ đổi ở tuần có bán.

**Khoảng trống:**
- Kỹ thuật: mọi mô hình nền tảng đều dự báo thấp hơn thực tế khoảng 9% (Bias -9,08 với Chronos-2, -16,34 sau tinh chỉnh), trong khi naive gần như không lệch (-0,39). Mô hình tối ưu sai số phân vị nên dự báo điểm nghiêng về số 0 ở chuỗi thưa, và điểm VN1 phạt thẳng phần lệch này. Riêng phần lệch đã chiếm 9 trong 57 điểm của Chronos-2.
- Ứng dụng: mô hình không dùng được thông tin về nhà bán hàng, kho, sản phẩm, và giá tương lai phải tự giả định (thêm giá không giúp: +0,29 điểm). Mỗi lần dự báo 15.053 chuỗi cần GPU (159 giây cho 4 mốc với Chronos-2), còn tinh chỉnh vừa tốn GPU vừa làm điểm kém đi.

**Gợi ý cho phương pháp đề xuất:**
- Lấy dự báo Chronos-2 zero-shot (`du_bao_chronos2_zeroshot.parquet`, 56,99 điểm) làm một thành phần trong tổ hợp với mô hình chính (55,6). Hai mô hình gần điểm nhau nhưng khác cách học, nên trộn có thể giảm sai số.
- Vá khoảng trống lệch âm trước khi trộn: nhân dự báo với một hệ số để tổng dự báo khớp tổng thực tế trên các mốc kiểm định (bias -9% gợi ý hệ số khoảng 1,1), hoặc dùng phân vị cao hơn trung vị. Hệ số phải chọn trên mốc kiểm định, không chọn trên 4 mốc kiểm tra.
- Không dùng bản tinh chỉnh hay bản có giá ở cấu hình hiện tại.

### Độ đo bổ sung

Tính lại từ các file dự báo, không chạy lại mô hình (`ket_qua_them.csv`, script `tinh_them_do_do.py`). Mỗi kỳ 13 tuần tính riêng rồi lấy trung bình 4 kỳ, chỉ trên các ô được tính điểm. Cột điểm VN1 tính lại khớp `ket_qua.csv`.

| Mô hình | Điểm VN1 | RMSE | MASE trung vị | MASE TB theo DT | RMSSE trung vị | RMSSE TB theo DT | MAE% cấp NBH | MAE% cấp tổng | Bias% |
|---|---|---|---|---|---|---|---|---|---|
| naive | 65,38 | 3.767 | 0,655 | 3,425 | 0,617 | 2,065 | 24,35 | 13,29 | -0,39 |
| bolt_small_zeroshot | 59,59 | 3.589 | 0,649 | 3,389 | 0,571 | 2,033 | 20,74 | 10,87 | -9,17 |
| chronos2_zeroshot | **56,99** | **3.536** | 0,596 | 3,292 | 0,549 | 1,969 | **19,72** | **10,37** | -9,08 |
| chronos2_tinhchinh | 63,06 | 3.544 | **0,566** | 3,332 | **0,536** | 1,998 | 22,12 | 16,50 | -16,34 |
| chronos2_gia_zeroshot | 57,28 | 3.568 | 0,589 | **3,268** | 0,547 | **1,967** | 20,79 | 10,72 | -9,09 |

- RMSE: đơn vị doanh thu, gộp mọi ô.
- MASE, RMSSE: sai số của chuỗi chia cho sai số của dự báo "lặp tuần trước" trên lịch sử của chính chuỗi đó (từ `history_start_week` đến trước mốc); dưới 1 là tốt hơn mức đó. TB theo DT là trung bình có trọng số bằng doanh thu thực tế 13 tuần. Trung bình mỗi kỳ tính được 12.995 chuỗi; 2.057 chuỗi bị loại vì chưa có lịch sử trước mốc hoặc lịch sử không đổi.
- Cấp NBH: cộng dự báo và thực tế theo nhà bán hàng x tuần rồi mới tính sai số; cấp tổng: cộng mọi chuỗi theo tuần. Bias% như nhau ở mọi cấp vì phép cộng không đổi tổng lệch.

Đọc kết quả:
- Chronos-2 zero-shot tốt nhất ở điểm VN1, RMSE và cả hai cấp gộp (cấp tổng 10,37% so với 13,29% của naive).
- Bản tinh chỉnh có MASE và RMSSE trung vị tốt nhất, tức chuỗi điển hình được dự báo sát hơn, nhưng lệch âm -16,34% làm nó kém nhất ở cấp tổng (16,50%). Điều này củng cố khoảng trống kỹ thuật ở trên: tinh chỉnh cải thiện hình dạng dự báo nhưng kéo mức dự báo xuống.
- MASE theo doanh thu (khoảng 3,3) cao hơn nhiều so với trung vị (khoảng 0,6): chuỗi doanh thu lớn có lịch sử khá đều nhưng biến động mạnh hơn hẳn trong kỳ kiểm tra.

### So với mô hình trộn của nhóm (v2)

Cùng 4 mốc, cùng cách chấm (`ket_qua_so_sanh_tron.csv`). Điểm của bản trộn tính lại ra 55,62, khớp báo cáo.

| Độ đo | Trộn v2 | Chronos-2 zero-shot | Trung bình 50/50 (minh họa) |
|---|---|---|---|
| Điểm VN1 | 55,62 | 56,99 | 50,72 |
| MAE% | 50,20 | 47,92 | 47,60 |
| Bias% | +3,31 | -9,08 | -2,88 |
| MASE trung vị | 0,766 | 0,596 | 0,671 |
| Điểm VN1 cấp tổng | 14,12 | 19,44 | 10,50 |
| Nhóm smooth / erratic | 42,21 / 58,55 | 37,44 / 61,17 | 37,06 / 55,84 |
| Nhóm intermittent / lumpy / new | 77,36 / 86,36 / 83,38 | 87,76 / 96,26 / 79,39 | 76,80 / 83,33 / 70,69 |

- Chronos-2 sát hơn ở từng chuỗi (MAE% và MASE thấp hơn) nhưng thua về tổng vì lệch âm 9%.
- Chronos-2 thắng ở nhóm smooth và new; bản trộn thắng ở các nhóm bán ngắt quãng (erratic, intermittent, lumpy). Mỗi bên thắng 2 trong 4 kỳ.
- Vì sai số hai bên khác nhau, trung bình 50/50 ra 50,72. Con số này chỉ để minh họa: tỷ lệ không chọn trên mốc kiểm định. Muốn đưa vào phương pháp đề xuất phải chạy Chronos-2 ở 4 mốc kiểm định 2022 và chọn trọng số (theo nhóm kiểu nhu cầu) ở đó.

### Chạy thử trên đề thi VN1 chính thức (Phase 2)

Dự báo số lượng 13 tuần Phase 2 (08/01 đến 01/04/2024) cho 15.053 chuỗi, dùng toàn bộ lịch sử Phase 0+1; điểm chính thức = (tổng |F-A| + |tổng(F-A)|) / tổng A (`ket_qua_phase2.csv`). Chấm một lần sau khi cuộc thi kết thúc, không phải bài nộp thật.

| Mô hình | Điểm chính thức | MAE% | Bias% |
|---|---|---|---|
| naive | **50,70** | 50,13 | -0,56 |
| Chronos-2 zero-shot | 51,89 | 42,69 | -9,20 |
| Chronos-2 + giá | 54,24 | 42,92 | -11,31 |
| Chronos-Bolt Small | 54,66 | 44,37 | -10,29 |
| Chronos-2 tinh chỉnh (LoRA, toàn bộ Phase 0+1) | 56,09 | 42,07 | -14,02 |


## Nguồn

- [Chronos-2 (trang mô hình)](https://huggingface.co/amazon/chronos-2)
- [Forecasting with Chronos-2 (AutoGluon 1.5)](https://auto.gluon.ai/1.5/tutorials/timeseries/forecasting-chronos.html)
- [Moirai 2.0: When Less Is More for Time Series Forecasting](https://arxiv.org/pdf/2511.11698)
- [TimesFM (GitHub)](https://github.com/google-research/timesfm)
- [TiRex (trang mô hình)](https://huggingface.co/NX-AI/TiRex)
- [fev-bench](https://arxiv.org/pdf/2509.26468)
