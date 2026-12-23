# Họ thống kê cổ điển trên VN1 – trả lời

Người làm: Vân · Dữ liệu: `DS317-VN1-forecasting/clean/vn1_long.parquet` (cùng nội dung với vn1_long.csv) · 15.053 chuỗi · 8 mốc · tầm dự báo 13 tuần · điểm VN1 = MAE% + |Bias%| theo từng kỳ, lấy trung bình 4 kỳ (thấp hơn là tốt hơn).

## Bảng điểm

| Nhánh | Mô hình | VN1 val | VN1 test | MAE% test | Bias% test | smooth | erratic | intermittent | lumpy | Phút |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mốc | **Naive** | 73,67 | 65,38 | 55,68 | −0,39 | 55,47 | **80,53** | 88,41 | 93,65 | 0,0 |
| mốc | SeasonalNaive | 87,76 | 86,04 | 76,75 | +9,29 | 67,45 | 108,36 | 132,37 | 153,50 | 0,0 |
| mốc | WindowAverage13 | 82,10 | 70,12 | 59,69 | +5,63 | 50,14 | 97,01 | 92,59 | 106,97 | 0,0 |
| làm trơn mũ | **SES** | 73,95 | **64,82** | **55,44** | +2,84 | **48,06** | 88,65 | **83,08** | **92,46** | 0,05 |
| làm trơn mũ | AutoETS | 78,61 | 71,53 | 59,65 | +8,12 | 52,28 | 101,83 | 84,51 | 104,23 | 2,2 |
| ARIMA | AutoARIMA | 79,82 | 75,18 | 62,07 | +11,82 | 53,55 | 109,28 | 86,59 | 112,74 | 96,6 |
| gián đoạn | CrostonSBA | 89,27 | 83,85 | 70,48 | +12,26 | 48,54 | 97,13 | 282,16 | 252,40 | 0,06 |
| gián đoạn | TSB (α_d 0,05; α_p 0,3) | 79,33 | 70,35 | 63,16 | +3,33 | 49,54 | 100,13 | 97,72 | 113,70 | 1,1 |
| gián đoạn | ADIDA | 82,29 | 69,94 | 58,24 | +5,29 | 48,96 | 99,49 | 89,57 | 104,92 | 0,07 |
| gián đoạn | IMAPA | 82,14 | 69,80 | 58,02 | +5,39 | 48,96 | 99,49 | 87,93 | 103,08 | 0,09 |
| ghép | **ThongKe_chon_theo_nhom** | **73,30** | 65,16 | 55,61 | +0,32 | 55,47 | 80,53 | 83,08 | 92,46 | 0,05 |

Cách đọc bảng:

- Cột theo nhóm là điểm VN1 test, tính riêng trên các chuỗi của nhóm đó.
- MAE% và Bias% test là trung bình 4 kỳ, nên VN1 test ≠ MAE% + |Bias% trung bình|: lệch của các kỳ có dấu khác nhau, ví dụ Naive lệch +18,6% ở kỳ 01/2023 và −19,0% ở kỳ 10/2023.
- Phần cứng: CPU 2 nhân, máy ảo đám mây, 7 GB RAM, không GPU. Thư viện statsforecast 2.1.1.

Để so sánh, mô hình cuối cùng của nhóm (GBM trộn theo nhóm, 07_forecast_v2.py) đạt **55,6** test.

## 0. Hai lưu ý trước khi đọc

1. **Điểm Naive validation là 73,67, không phải 63,0 như trong đề.** Điểm test 65,38 khớp mốc 65,4. Cả file `reports/forecast_v2/results.json` của nhóm cũng ghi Naive validation = 0,7367, và mình dùng đúng hàm `load_data`, `init_store`, `vn1()` của 06/07 để chấm. Nên hỏi lại nguồn của số 63,0 trước khi đưa vào báo cáo.
2. **Mốc (origin) theo quy ước của nhóm là tuần đầu tiên được dự báo.** Ví dụ mốc 2023-01-09 nghĩa là mô hình thấy dữ liệu đến hết 2023-01-02 và dự báo 2023-01-09 … 2023-04-03. Giai đoạn phẳng của nhà bán hàng 0 (đến 2022-08-22) không được dùng để học và không được chấm, giống các script của nhóm.

## 1. Mỗi mô hình hoạt động thế nào (vào gì, ra gì)?

Mọi mô hình trong họ có chung "vào" và "ra":

- **Vào:** dãy lượng bán hằng tuần của **một chuỗi duy nhất**, từ tuần đầu có lịch sử đến tuần T−1. Không có giá, không có chuỗi khác, không có lịch.
- **Ra:** 13 con số = lượng bán dự báo cho tuần T … T+12 (một dự báo điểm, không có khoảng tin cậy). Mình nhân với giá gần nhất để ra doanh thu.

Khác nhau ở công thức biến lịch sử thành dự báo:

| Nhánh | Mô hình | Công thức, nói đơn giản |
|---|---|---|
| Mốc | Naive | dự báo = tuần cuối |
| | SeasonalNaive | dự báo tuần T+h = tuần T+h−52 |
| | WindowAverage13 | dự báo = trung bình 13 tuần cuối |
| Làm trơn mũ | SES | mức = α·tuần mới + (1−α)·mức cũ; dự báo = mức cuối (đường ngang) |
| | AutoETS | mức + xu hướng (có thể tắt dần), tự chọn dạng theo AICc; dự báo = mức + h·xu hướng |
| ARIMA | AutoARIMA | lấy sai phân cho chuỗi dừng, rồi y_t = Σ φ·(tuần trước) + Σ θ·(sai số trước) + hằng số; chạy tiếp 13 bước |
| Gián đoạn | CrostonSBA | lượng mỗi lần bán z và khoảng cách giữa hai lần bán p, mỗi cái làm trơn riêng; dự báo = 0,95·z/p |
| | TSB | lượng mỗi lần bán z và **xác suất có bán mỗi tuần** d; dự báo = d·z; d giảm dần khi chuỗi không bán |
| | ADIDA / IMAPA | gộp tuần thành khối để bớt số 0, dự báo khối bằng SES rồi chia lại (IMAPA lấy trung bình nhiều cỡ khối) |

Chi tiết 3 dòng cho từng mô hình ở `giai_thich.md`.

## 2. Nhánh nào tốt nhất ở từng nhóm kiểu nhu cầu?

Thành phần các nhóm ở 4 mốc test (trung bình mỗi mốc, từ `mo_ta_nhom.csv`):

| Nhóm | Số chuỗi | Tỷ lệ tuần bằng 0 | Tỷ trọng doanh thu 13 tuần tới |
|---|---:|---:|---:|
| smooth | 2.487 | 5% | 54,5% |
| erratic | 1.827 | 9% | 31,1% |
| intermittent | 6.227 | 76% | 5,3% |
| lumpy | 2.597 | 57% | 7,0% |
| chưa ra mắt (không thuộc nhóm nào) | 1.915 | – | 2,2% |

Điểm VN1 test tốt nhất ở từng nhóm:

| Nhóm | Nhánh tốt nhất (test) | Mô hình | Điểm | Naive | Nhánh tốt nhất theo validation |
|---|---|---|---:|---:|---|
| smooth | làm trơn mũ | SES | 48,1 | 55,5 | mốc (Naive 51,7 so với SES 52,1) |
| erratic | mốc | Naive | 80,5 | 80,5 | mốc (Naive) |
| intermittent | làm trơn mũ | SES | 83,1 | 88,4 | làm trơn mũ (SES) |
| lumpy | làm trơn mũ | SES | 92,5 | 93,7 | làm trơn mũ (SES) |

- **Làm trơn mũ (SES) tốt nhất ở 3/4 nhóm.** Nó vừa phản ứng với tuần gần, vừa không bị một tuần bằng 0 kéo về 0 như Naive.
- **Erratic: Naive tốt nhất**, và là nhóm duy nhất mọi mô hình làm trơn đều lệch dương mạnh (+11% đến +28%). Một tuần bán đột biến bị "nhớ" vào mức và kéo dài ra 13 tuần, còn Naive chỉ sai một tuần.
- **ARIMA không thắng nhóm nào.** Ở smooth nó kém SES 5,5 điểm; ở erratic nó lệch +28%.
- **Ổn định:** smooth đổi thứ hạng giữa validation và test (năm 2022 Naive nhỉnh hơn, năm 2023 SES hơn hẳn 7,4 điểm). Đây là rủi ro của việc chọn mô hình theo nhóm khi chỉ có 4 kỳ validation.

## 3. Mô hình tốt nhất vượt Naive bao nhiêu điểm? Vì sao ít?

**Rất ít:**

- Mô hình được chọn trung thực (chỉ nhìn validation) là `ThongKe_chon_theo_nhom`: 65,16, tức **0,22 điểm** tốt hơn Naive (65,38).
- Mô hình đơn lẻ tốt nhất trên test là SES: 64,82, tức **0,56 điểm**. Nhưng trên validation SES lại kém Naive (73,95 so với 73,67), nên không có lý do chính đáng để chọn nó trước khi thấy test.
- So với GBM của nhóm (55,6), họ thống kê kém khoảng **10 điểm**.

Vì sao ít:

1. **Chuỗi ngắn, không đủ để học mùa vụ.** Mỗi chuỗi tối đa 183 tuần, nhưng ở các mốc test trung vị chỉ có **72–87 tuần lịch sử**; trung bình 4.567 chuỗi (34%, chiếm 38% doanh thu) có dưới 52 tuần, tức chưa thấy đủ một vòng mùa vụ. Muốn ước lượng mùa vụ 52 tuần cần ít nhất 2 vòng (104 tuần), nên AutoETS/AutoARIMA phải chạy bản không mùa vụ. Hậu quả nhìn rõ trên mọi mô hình:
   - Kỳ 01/2023 (ngay sau đỉnh cuối năm): 8/10 mô hình lệch **+19% đến +29%** (Naive +18,6%, SES +21,2%, AutoARIMA +25,9%) vì mô hình mang mức cao của tháng 11–12 sang quý 1.
   - Kỳ 10/2023 (trước đỉnh): 8/10 mô hình lệch âm, tới **−19%** với Naive và −12% với SES, vì mô hình không biết đỉnh sắp đến.
   - SeasonalNaive thử "chép năm trước" thì tệ hơn hẳn (86,0): một tuần năm trước quá nhiễu và không có tăng trưởng 15%/năm.
2. **Mỗi chuỗi học riêng, không mượn được thông tin.** Mùa vụ cuối năm, đà tăng của nhà bán hàng, mức bán của cùng sản phẩm ở kho khác… đều là tín hiệu chung của nhiều chuỗi, nhưng mô hình cục bộ không thấy. Ngay cả với chuỗi ≥ 104 tuần, SES (68,0) cũng không hơn Naive (65,9), nên vấn đề không chỉ là thiếu dữ liệu mà là thiếu thông tin chung. Mô hình GBM toàn cục của nhóm học chung mọi chuỗi và có đặc trưng mùa vụ gộp, nên được khoảng 55,6.
3. **Mô hình phức tạp hơn thì lệch hơn.** Xu hướng (AutoETS), sai phân và hằng số trôi (AutoARIMA) học từ vài chục tuần nhiễu bị kéo dài 13 tuần, cho lệch dương +8% và +12%. Với dữ liệu ngắn và nhiễu, mô hình càng ít tham số càng ổn, đúng kết luận quen thuộc của các cuộc thi M.
4. **Hàm mục tiêu không khớp.** Tham số được tối ưu theo sai số bình phương 1 bước trên lượng bán, còn điểm VN1 chấm theo sai số tuyệt đối và độ lệch 13 tuần trên doanh thu, có trọng số theo doanh thu.

## 4. Nhánh cho chuỗi gián đoạn có tốt hơn các nhánh khác ở intermittent và lumpy không?

**Không.**

| Nhóm | Gián đoạn tốt nhất | Naive | SES (tốt nhất) |
|---|---|---:|---:|
| intermittent | IMAPA 87,9 | 88,4 | 83,1 |
| lumpy | IMAPA 103,1 | 93,7 | 92,5 |

Ở intermittent, IMAPA chỉ ngang Naive và kém SES 4,8 điểm. Ở lumpy, nhánh gián đoạn còn kém Naive gần 10 điểm. CrostonSBA tệ nhất cả hai nhóm (282 và 252).

Vì sao:

1. **Croston không biết chuỗi đã "chết".** Nó chỉ cập nhật khi có bán, nên chuỗi ngừng bán vẫn được dự báo như cũ, lệch **+96%** ở intermittent. TSB sửa được (lệch −8,9%, điểm 97,7) nhờ xác suất có bán giảm dần mỗi tuần không bán. Đây là đúng lý do TSB ra đời (Teunter et al. 2011).
2. **Nhóm "intermittent" của VN1 không phải nhu cầu gián đoạn ổn định như giả định của Croston.** Gộp 8 mốc, trong các chuỗi bị xếp intermittent có **27% đang ngủ đông** (26 tuần không bán) và **22% mới ra mắt** (< 26 tuần); với lumpy là 16% và 7% (bảng chéo `group` × `nhom_mo_rong` trong `nhom_kieu_nhu_cau.csv`). Croston giả định quá trình dừng, có bán rải rác đều đặn mãi mãi; chuỗi ngủ đông hay mới ra mắt không như vậy.
3. **VN1 là điểm dựa trên MAE.** Với chuỗi có ¾ số tuần bằng 0, dự báo "trung bình mỗi tuần" (bản chất của Croston/TSB/ADIDA) rải đều lên mọi tuần, nên sai tuyệt đối ở mọi tuần bán 0. Chẳng hạn MAE% của TSB ở intermittent là 88,9, của SES là 77,9. Các mô hình gián đoạn được thiết kế để ước lượng **trung bình cho bài toán tồn kho**, không phải để tối thiểu MAE.
4. **Hai nhóm này chỉ chiếm ~12% doanh thu**, nên dù có thắng ở đây cũng không đổi được điểm tổng nhiều.

## 5. Khoảng trống khi áp họ này vào VN1

- **Khoảng trống kỹ thuật: mỗi chuỗi học riêng và chỉ nhìn chính nó, nên không dùng được biến phụ (giá, thay đổi giá) và không mượn được mùa vụ / xu hướng từ các chuỗi khác.** Mùa vụ 52 tuần cần ≥ 104 tuần lịch sử, nhưng 34% chuỗi có < 52 tuần, nên phải tắt mùa vụ. Kết quả là lệch hệ thống quanh cuối năm: phần lớn mô hình lệch +19% đến +29% ở kỳ 01/2023 và lệch âm tới −19% ở kỳ 10/2023. Bản ARIMAX có nhận biến phụ, nhưng cần giá tương lai (không có) và chuỗi dài.
- **Khoảng trống ứng dụng: chỉ ra một con số lượng bán cho mỗi tuần (dự báo điểm), không ra doanh thu và không ra khoảng / phân phối.**
  - Doanh thu phải tự nhân với giá gần nhất, tức ngầm giả định giá đứng yên suốt 13 tuần, nên không trả lời được câu hỏi "giảm giá thì doanh thu đổi thế nào".
  - Không có phân vị nên không đặt được tồn kho an toàn cho chuỗi gián đoạn.
  - Không dự báo được sản phẩm mới: 1.915 chuỗi/mốc chưa có lịch sử bị dự báo 0, mất 2,2% doanh thu.

## 6. Gợi ý cho phương pháp đề xuất

Nên **lấy** từ họ này:

1. **SES và TSB làm đặc trưng đầu vào cho mô hình toàn cục** (mức SES, xác suất có bán d của TSB, khoảng cách bán p). Chúng tóm tắt lịch sử từng chuỗi gọn và chống nhiễu, nhanh (< 3 giây cho 15.053 chuỗi). TSB đặc biệt tốt để nhận ra chuỗi đã ngừng bán.
2. **Naive và SES làm thành phần trộn theo nhóm** (bước trộn của 07_forecast_v2.py đã có naive, mean13, tsb). Naive là thành phần tốt nhất ở erratic, SES ở smooth/intermittent/lumpy. Thêm SES vào danh sách trộn là việc rẻ.
3. **Nguyên tắc "ít tham số thì ổn hơn" với chuỗi ngắn:** không cần ARIMA/ETS có xu hướng; chúng tốn 97 phút mà còn kém Naive.

Cần **vá** hai khoảng trống ở mục 5:

1. **Vá kỹ thuật: học chung các chuỗi.** Dùng mô hình toàn cục (GBM, học sâu) để mượn mùa vụ cuối năm gộp theo toàn bộ / nhà bán hàng / sản phẩm, và đưa giá, thay đổi giá vào làm biến. Đây là chỗ GBM của nhóm đã vượt họ thống kê ~10 điểm. Hoặc ít nhất nhân dự báo SES với hệ số mùa vụ gộp (như `season_ratios` trong 06_forecast.py) để sửa lệch dương ~+20% đầu năm và lệch âm ~−12% trước cuối năm của SES.
2. **Vá ứng dụng: dự báo trực tiếp doanh thu (hoặc số lượng × giá theo kịch bản giá) và ra phân vị.** Dùng hàm mất mát cho dữ liệu đếm / nhiều số 0 (Poisson, Tweedie) hoặc phân vị, để vừa có doanh thu vừa có khoảng cho tồn kho. Với chuỗi chưa ra mắt, mượn mức của cùng sản phẩm ở kho khác.

## File nộp (ket_qua/Van/)

| File | Nội dung |
|---|---|
| `nhom_kieu_nhu_cau.csv` | id, origin, group (smooth/erratic/intermittent/lumpy) cho mọi chuỗi đã có lịch sử ở 8 mốc (86.616 dòng). Thêm cột adi, cv2, so_tuan_lich_su, so_tuan_co_ban, nhom_mo_rong (nhãn mở rộng của 06_forecast.py: new/dormant/no_price) để tham khảo. Quy tắc Syntetos-Boylan: ADI = số tuần lịch sử / số tuần có bán, ngưỡng 1,32; CV² của lượng bán ở tuần có bán, ngưỡng 0,49; chỉ dùng các tuần trước mốc. Chuỗi chưa ra mắt tại mốc không có trong file. |
| `mo_ta_nhom.csv` | số chuỗi, tỷ lệ tuần bằng 0, tỷ trọng doanh thu 13 tuần tới của từng nhóm ở từng mốc |
| `ket_qua.csv` | 11 dòng, đúng các cột của hướng dẫn |
| `du_bao_<mô hình>.parquet` | 11 file; mỗi file có id, origin, week, yhat (doanh thu), đủ 8 mốc (val + test) × 15.053 chuỗi × 13 tuần, để Đăng học trọng số trộn trên val |
| `danh_sach.md`, `giai_thich.md`, `tra_loi.md` | như hướng dẫn |
| mã nguồn | `DS317-VN1-forecasting/scripts/10_thong_ke_chung.py`, `11_nhom_kieu_nhu_cau.py`, `12_chay_thong_ke.py`, `13_cham_diem_thong_ke.py` (cần `pip install statsforecast pyarrow`); chạy lại (theo thứ tự 11 → 12 nhanh / tsb_luoi / arima → 13) |
