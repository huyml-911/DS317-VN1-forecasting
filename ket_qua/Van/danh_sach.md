# Danh sách mô hình đã công bố – họ thống kê cổ điển

Người làm: Vân. Họ thống kê cổ điển = mỗi chuỗi tự học một công thức riêng từ chính lịch sử của nó, không học chung giữa các chuỗi.

Ba cột cuối là ba đặc điểm của dữ liệu VN1 dùng để chọn mô hình:

- **Giá?** Mô hình có nhận biến phụ (giá) không.
- **Nhiều số 0?** Có hợp với dữ liệu nhiều tuần bằng 0 không (cho ra phân phối, hoặc có hàm mất mát / giả định cho dữ liệu đếm).
- **Ngắn/dài?** Thiết kế cho chuỗi ngắn hay cần chuỗi dài. VN1: tối đa 183 tuần; ở 4 mốc test trung vị chỉ 72–87 tuần lịch sử, khoảng 34% chuỗi dưới 52 tuần.

Ký hiệu: ✅ có / hợp; ⚠️ được một phần; ❌ không. **In đậm** = mô hình đã chạy.

## 1. Nhánh mô hình mốc (benchmark) – lặp lại giá trị cũ

| Mô hình | Năm | Công bố | Giá? | Nhiều số 0? | Ngắn/dài? |
|---|---|---|---|---|---|
| **Naive (bước ngẫu nhiên, random walk)** | dùng từ lâu; chuẩn hoá làm mốc trong M-competition 1982 | Makridakis et al., "The accuracy of extrapolation (time series) methods: Results of a forecasting competition", *Journal of Forecasting* 1(2), 1982 | ❌ | ⚠️ không lệch hệ thống nhưng nếu tuần cuối = 0 thì dự báo 0 cả 13 tuần | ✅ chạy được với 1 tuần |
| **Seasonal Naive (cùng tuần năm trước)** | 2018 (sách chuẩn) | Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* (OTexts), 2nd ed. 2018 / 3rd ed. 2021 | ❌ | ⚠️ như Naive | ❌ cần ≥ 52 tuần |
| Naive2 (naive sau khi khử mùa vụ) | 2000 | Makridakis & Hibon, "The M3-Competition: results, conclusions and implications", *International Journal of Forecasting* 16(4) | ❌ | ⚠️ | ❌ cần ≥ 2 mùa để ước lượng hệ số mùa |
| **Trung bình trượt (Window Average, 13 tuần)** | 1950s (thực hành tồn kho) | Brown, *Statistical Forecasting for Inventory Control*, McGraw-Hill, 1959 | ❌ | ✅ trung bình đã tính cả tuần 0 nên ổn định | ✅ |
| Trung bình toàn lịch sử (Historic Average) | – | Hyndman & Athanasopoulos 2018 (như trên) | ❌ | ✅ | ✅ |

## 2. Nhánh làm trơn mũ (exponential smoothing) – trung bình có trọng số, tuần gần nặng hơn

| Mô hình | Năm | Công bố | Giá? | Nhiều số 0? | Ngắn/dài? |
|---|---|---|---|---|---|
| **SES – làm trơn mũ đơn (chỉ có mức)** | 1956 / 1959 | Brown, *Statistical Forecasting for Inventory Control*, McGraw-Hill, 1959 | ❌ | ⚠️ không lệch nhưng không cho phân phối; mỗi tuần 0 kéo mức xuống | ✅ cần rất ít tuần |
| Holt (mức + xu hướng) | 1957 (in lại 2004) | Holt, "Forecasting seasonals and trends by exponentially weighted moving averages", ONR Memorandum 52, 1957; in lại *International Journal of Forecasting* 20(1), 2004 | ❌ | ❌ xu hướng bị số 0 làm nhiễu | ⚠️ |
| Holt-Winters (mức + xu hướng + mùa vụ) | 1960 | Winters, "Forecasting sales by exponentially weighted moving averages", *Management Science* 6(3) | ❌ | ❌ hệ số mùa nhân không xác định khi có 0 | ❌ cần ≥ 2 mùa (≥ 104 tuần) |
| Xu hướng tắt dần (damped trend) | 1985 | Gardner & McKenzie, "Forecasting trends in time series", *Management Science* 31(10) | ❌ | ❌ | ⚠️ |
| **ETS tự động (khung không gian trạng thái, chọn mô hình theo AICc)** | 2002 / 2008 | Hyndman, Koehler, Snyder & Grose, "A state space framework for automatic forecasting using exponential smoothing methods", *IJF* 18(3), 2002; Hyndman & Khandakar, *Journal of Statistical Software* 27(3), 2008 | ❌ | ⚠️ có phân phối nhưng là phân phối chuẩn (cho phép số âm) | ⚠️ mùa vụ chỉ tới chu kỳ 24 → với tuần (52) thực tế chỉ dùng được bản không mùa vụ |
| Theta | 2000 | Assimakopoulos & Nikolopoulos, "The theta model: a decomposition approach to forecasting", *IJF* 16(4); Hyndman & Billah, *IJF* 19(2), 2003 (chứng minh Theta = SES + trôi) | ❌ | ❌ | ✅ |
| Theta tối ưu (Optimised Theta) | 2016 | Fiorucci, Pellegrini, Louzada, Petropoulos & Koehler, "Models for optimising the theta method and their relationship to state space models", *IJF* 32(4) | ❌ | ❌ | ✅ |
| TBATS (mùa vụ phức tạp, chu kỳ không nguyên như 52,18) | 2011 | De Livera, Hyndman & Snyder, "Forecasting time series with complex seasonal patterns using exponential smoothing", *JASA* 106(496) | ❌ | ❌ | ❌ cần chuỗi dài, chậm |

## 3. Nhánh ARIMA – tổ hợp tuyến tính của các tuần trước và sai số trước

| Mô hình | Năm | Công bố | Giá? | Nhiều số 0? | Ngắn/dài? |
|---|---|---|---|---|---|
| ARIMA (Box-Jenkins) | 1970 | Box & Jenkins, *Time Series Analysis: Forecasting and Control*, Holden-Day | ❌ | ❌ sai số chuẩn, cho ra số âm | ❌ cần ~50+ quan sát cho ổn định |
| **AutoARIMA (chọn bậc p,d,q tự động theo AICc, kiểm định KPSS)** | 2008 | Hyndman & Khandakar, "Automatic time series forecasting: the forecast package for R", *Journal of Statistical Software* 27(3) | ⚠️ bản ARIMAX nhận được biến phụ | ❌ | ⚠️ tự hạ bậc khi chuỗi ngắn |
| SARIMA (ARIMA mùa vụ) | 1970 | Box & Jenkins 1970 (như trên) | ❌ | ❌ | ❌ chu kỳ 52 cần ≥ 3 năm và rất chậm |
| Hồi quy với sai số ARIMA (ARIMAX / dynamic regression) | 1975 / 1991 | Box & Tiao, "Intervention analysis with applications to economic and environmental problems", *JASA* 70(349), 1975; Pankratz, *Forecasting with Dynamic Regression Models*, Wiley, 1991 | ✅ | ❌ | ❌ cần đủ dài để ước lượng hệ số giá |
| INAR(1) – tự hồi quy cho số nguyên (dữ liệu đếm) | 1985 / 1987 | McKenzie, "Some simple models for discrete variate time series", *Water Resources Bulletin* 21(4), 1985; Al-Osh & Alzaid, "First-order integer-valued autoregressive (INAR(1)) process", *Journal of Time Series Analysis* 8(3), 1987 | ❌ | ✅ phân phối Poisson, không âm | ⚠️ |

## 4. Nhánh cho chuỗi gián đoạn – tách "bao lâu bán một lần" và "mỗi lần bán bao nhiêu"

| Mô hình | Năm | Công bố | Giá? | Nhiều số 0? | Ngắn/dài? |
|---|---|---|---|---|---|
| Croston | 1972 | Croston, "Forecasting and stock control for intermittent demands", *Operational Research Quarterly* 23(3) | ❌ | ✅ thiết kế riêng cho nhiều số 0 (nhưng chỉ ra trung bình, không ra phân phối) | ✅ cần ≥ 2 lần bán |
| **SBA – Croston đã hiệu chỉnh độ lệch (Syntetos-Boylan Approximation)** | 2005 | Syntetos & Boylan, "The accuracy of intermittent demand estimates", *IJF* 21(2) | ❌ | ✅ | ✅ |
| Quy tắc phân nhóm SB (smooth/erratic/intermittent/lumpy) | 2005 | Syntetos, Boylan & Croston, "On the categorization of demand patterns", *Journal of the Operational Research Society* 56(5) | – | – | – |
| Mô hình ngẫu nhiên của Croston | 2005 | Shenstone & Hyndman, "Stochastic models underlying Croston's method for intermittent demand forecasting", *Journal of Forecasting* 24(6) | ❌ | ✅ | ✅ |
| Bootstrap cho nhu cầu gián đoạn | 2004 | Willemain, Smart & Schwarz, "A new approach to forecasting intermittent demand for service parts inventories", *IJF* 20(3) | ❌ | ✅ ra phân phối | ⚠️ cần đủ lần bán để lấy mẫu |
| **TSB – cập nhật xác suất có bán mỗi tuần (bắt được hàng "chết")** | 2011 | Teunter, Syntetos & Babai, "Intermittent demand: Linking forecasting to inventory obsolescence", *European Journal of Operational Research* 214(3) | ❌ | ✅ | ✅ |
| **ADIDA – gộp theo khối thời gian rồi chia lại** | 2011 | Nikolopoulos, Syntetos, Boylan, Petropoulos & Assimakopoulos, "An aggregate–disaggregate intermittent demand approach (ADIDA) to forecasting", *JORS* 62(3) | ❌ | ✅ gộp làm giảm số 0 | ⚠️ gộp làm chuỗi ngắn đi |
| **IMAPA – trung bình dự báo ở nhiều mức gộp** | 2015 | Petropoulos & Kourentzes, "Forecast combinations for intermittent demand", *JORS* 66(6) | ❌ | ✅ | ⚠️ |
| Mô hình không gian trạng thái cho dữ liệu đếm (Poisson, nhị thức âm, hurdle) | 2012 | Snyder, Ord & Beaumont, "Forecasting the intermittent demand for slow-moving inventories: A modelling approach", *IJF* 28(2) | ⚠️ về lý thuyết thêm được | ✅ có phân phối đếm | ✅ |
| iETS – ETS cho nhu cầu gián đoạn (mô hình xác suất có bán + lượng bán) | 2023 | Svetunkov & Boylan, "iETS: State space model for intermittent demand forecasting", *International Journal of Production Economics* 265 | ⚠️ (bản ADAM trong R nhận biến phụ) | ✅ | ✅ |

## Thư viện dùng để chạy

- StatsForecast (Nixtla): Garza, Mergenthaler Canseco, Challú & Olivares, *StatsForecast: Lightning fast forecasting with statistical and econometric models*, PyCon Salt Lake City, 2022. Có sẵn Naive, SeasonalNaive, WindowAverage, SES, AutoETS, AutoARIMA, CrostonSBA, TSB, ADIDA, IMAPA, biên dịch bằng numba nên chạy được trên 15.053 chuỗi.

## Vì sao chọn những mô hình in đậm

| Nhánh | Đã chạy | Lý do theo 3 tiêu chí |
|---|---|---|
| Mốc | Naive, SeasonalNaive, WindowAverage13 | Naive là mốc bắt buộc. SeasonalNaive kiểm tra riêng giả thuyết "mùa vụ cuối năm" (cần ≥ 52 tuần, chuỗi ngắn hơn thì quay về Naive). WindowAverage13 là mốc trơn hơn, hợp số 0 vì trung bình cả tuần 0. Không mô hình nào nhận giá. |
| Làm trơn mũ | SES (tự tối ưu α), AutoETS (không mùa vụ) | SES chạy được với chuỗi rất ngắn và chính là thành phần bên trong Croston/TSB, nên so sánh được trực tiếp "có tách hai phần hay không". AutoETS đại diện bản đầy đủ (tự chọn có xu hướng, xu hướng tắt dần hay không). Holt-Winters/ETS mùa vụ 52 bị loại vì đa số chuỗi chưa có đủ 2 năm. |
| ARIMA | AutoARIMA (không mùa vụ) | Bản tự chọn bậc là cách duy nhất làm được trên 15.053 chuỗi × 8 mốc. SARIMA chu kỳ 52 và ARIMAX có giá bị loại: chậm, cần chuỗi dài, và giá tương lai không biết trước. |
| Gián đoạn | CrostonSBA, TSB, ADIDA, IMAPA | Cả bốn thiết kế cho nhiều số 0 và chạy được với chuỗi ngắn. SBA là bản Croston đã sửa lệch; TSB thêm khả năng hạ dự báo về 0 khi chuỗi ngừng bán (VN1 có 3.054 chuỗi ngủ đông); ADIDA/IMAPA đại diện hướng gộp thời gian. |
