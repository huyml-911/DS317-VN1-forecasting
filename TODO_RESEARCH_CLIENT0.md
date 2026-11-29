# TODO nghiên cứu Client 0 theo cách chia 9 khối

## Quy tắc chung

- [x] Đọc mã v2, kết quả EDA, cách chia thời gian và bài báo gốc trước khi triển khai.
- [x] Chạy thí nghiệm 1 và 2 trên Kaggle CPU, giữ seed 0, bản v2 và cùng 57 mốc theo khối; cả 2 job đã hoàn tất.
- [x] Chọn biến thể bằng 29 mốc chọn; bỏ 6 mốc đệm; báo cáo 22 mốc xác nhận và riêng 18 mốc có Client 0.
- [x] Mỗi thí nghiệm có bảng Trước/Sau chạy cùng môi trường, cùng seed, điểm VN1 toàn bộ, Client 0, 45 client còn lại, bias và từng khối.
- [x] Kết luận theo tiêu chí đặt trước: cải thiện ít nhất 2 điểm phần trăm trên xác nhận, không làm 45 client còn lại xấu hơn 0,3 điểm; đối chiếu độ ổn định theo khối.
- [x] Ghi rõ 2023 đã được xem trong các thí nghiệm trước, nên kết quả đó là xác nhận hồi cứu, không phải test chưa đụng tới.

## Bốn thí nghiệm ưu tiên

1. [x] **Đặc trưng cấp client x warehouse về danh mục đang bán.**
   Tham khảo các đặc trưng trễ, thống kê cuộn và gom nhóm trong [M5 Accuracy](https://doi.org/10.1016/j.ijforecast.2021.11.013) và [M5 global models](https://doi.org/10.1016/j.ijforecast.2021.11.004).
   Phần đếm chuỗi hoạt động, tỷ lệ tuần bán bằng 0 và tỷ trọng trong client x warehouse là điều chỉnh cho VN1 dựa trên EDA, không phải công thức nguyên văn trong bài báo.
   Mọi đặc trưng tại mốc o chỉ đọc tuần t < o; giữ nguyên kiến trúc, loss, seed và trọng số trộn v2.
   Đã chạy trên [VN1 Client0 Features CPU](https://www.kaggle.com/code/quyenuit24/vn1-client0-features-cpu); kết quả ở `reports/thi_nghiem_client0_1_2.md`.
   Kết luận: không có tác dụng theo tiêu chí chung đã đặt (xấu đi ở 29 mốc chọn; Client 0 chỉ giảm 1,25 điểm, không có ý nghĩa thống kê và xấu đi ở khối 170).
2. [x] **Dự báo phân cấp và reconciliation cho Client 0.**
   Triển khai đúng công thức Eq. 10 và WLS cấu trúc ở mục 2.4 của [Wickramasuriya và cộng sự, JASA 2019](https://www.monash.edu/business/ebs/research/publications/ebs/wp22-17.pdf).
   Phân cấp Client 0 > warehouse > chuỗi; dự báo cơ sở độc lập ở cấp tổng hợp; đối chiếu dự báo v2 từng chuỗi.
   Ghi rõ biến thể WLS cấu trúc, không gọi là MinT Shrink khi chưa ước lượng covariance shrinkage.
   Đã chạy trên [Kaggle CPU](https://www.kaggle.com/code/quyenuit24/vn1-client0-reconcile-cpu); kết quả ở `reports/thi_nghiem_client0_1_2.md`.
   Kết luận: không đạt tiêu chí chung vì điểm toàn bộ xác nhận xấu đi, dù Client 0 cải thiện.
3. [x] **Tách chuỗi cũ và chuỗi mới trong tăng trưởng cấp client/kho.**
   So sánh tăng trưởng cùng tập chuỗi với đóng góp của chuỗi mới; cờ độ phủ 52-64 tuần và mùa vụ co về cấp nhóm.
   Đã chạy trên [VN1 Client0 Growth CPU](https://www.kaggle.com/code/quyenuit24/vn1-client0-growth-cpu); kết quả ở `reports/thi_nghiem_client0_3_4.md`.
   Kết luận: không có tác dụng theo tiêu chí chung đã đặt (làm xấu điểm toàn bộ xác nhận +0,40 điểm, Client 0 chỉ giảm 0,69 điểm dù khối 170 giảm 4,10 điểm).
4. [x] **Mô hình hai tầng cho nhu cầu gián đoạn.**
   Tầng 1 ước lượng xác suất bán khác 0, tầng 2 ước lượng mức bán khi có bán; nhân kỳ vọng, chấm VN1.
   Đối chiếu kiến trúc gốc trong [Rožanec và cộng sự, 2022](https://www.mdpi.com/2071-1050/14/15/9295), đặc biệt cách tách bài toán phân loại và hồi quy, đặc trưng và metric riêng cho mỗi tầng.
   Đối chiếu trực tiếp với v2 và TSB; không giả định kết quả MLP Selective Learning sẽ chuyển sang cây.
   Đã chạy trên [VN1 Client0 TwoStage CPU](https://www.kaggle.com/code/quyenuit24/vn1-client0-twostage-cpu); kết quả ở `reports/thi_nghiem_client0_3_4.md`.
   Kết luận: Client 0 cải thiện mạnh 2,23 điểm % (riêng khối 170 giảm 11,77 điểm), tập chọn cải thiện 0,72 điểm; tuy nhiên 45 client khác bị xấu đi 0,77 điểm trên xác nhận (vượt trần 0,3 điểm). Mở đường cho nhánh routing/stacking riêng Client 0.

## Nhánh thí nghiệm cải tiến sâu cho Client 0 (dựa trên phân tích lỗi Mô hình Hai tầng)

- [x] **Hướng 1: Bù trừ co xác suất Tầng 1 ($\hat{p}^\gamma$):** Quét $\gamma \in [0.70, 1.00]$. $\gamma = 0.70$ giúp Khối 144 cải thiện thêm (-1,86 điểm so với -1,70 điểm của $\gamma=1.00$); tuy nhiên xét toàn mùa và Khối 170, $\gamma = 1.00$ vẫn tối ưu nhất (Client 0 đạt 57,48%, toàn bộ xác nhận đạt 51,49%). Kết quả ở `reports/thi_nghiem_client0_calib_reconcile.md`.
- [x] **Hướng 2: Reconcile tỷ lệ không âm cấp Kho (Non-negative Proportional Top-Down):** Không có tác dụng (Client 0 chỉ giảm 0,01%). Lý do: tổng dự báo kho của v2 đối với Client 0 bị thiên vị nặng nề (thổi phồng quý 4); khi neo về tổng v2, ta vô tình triệt tiêu khả năng tự cân bằng bias vượt trội của mô hình hai tầng. Kết quả ở `reports/thi_nghiem_client0_calib_reconcile.md`.
- [x] **Hướng 3: Cải tiến Loss Tầng 2 cho nhãn dương:** Đã chạy trên [Kaggle CPU](https://www.kaggle.com/code/quyenuit24/vn1-client0-age-loss-cpu).
  Giữ nguyên tầng xác suất và dữ liệu huấn luyện dương; so Poisson, Gamma, Tweedie (variance power 1,5) trong cùng LightGBM.
  Chạy lại Poisson sklearn làm đối chứng với mô hình hai tầng gốc; không quy chênh lệch giữa hai thư viện cho riêng loss.
  Cả ba objective được đối chiếu với [tài liệu LightGBM](https://lightgbm.readthedocs.io/en/stable/Parameters.html).
  Kết quả: so với Poisson LightGBM 58,44% Client 0, Gamma đạt 60,01% và Tweedie 1,5 đạt 59,61%; cả hai xấu hơn cho Client 0.
  Báo cáo Trước/Sau tại `reports/thi_nghiem_client0_age_loss.md`.
- [x] **Hướng 4: Định tuyến thích ứng theo độ tuổi chuỗi của Client 0:** Đã chạy trong cùng kernel Kaggle CPU với Hướng 3.
  Tuổi tính từ `history_start_week` tới mốc dự báo; thử ngưỡng <13 và <26 tuần, ghi riêng số chuỗi 13-25 tuần.
  Trên chuỗi trẻ, thử cố định $\hat p^{0.75}$ hoặc trộn 50% dự báo hai tầng với 50% mean13; chuỗi còn lại dùng hai tầng Poisson gốc.
  Cả hai hướng chỉ thay Client 0, giữ nguyên dự báo v2 của 45 client khác.
  Bốn biến thể tuổi đã chạy: `age_gamma_lt13`, `age_gamma_lt26`, `age_blend_lt13`, `age_blend_lt26`.
  Biến thể trộn mean13 dưới 26 tuần tốt nhất nhưng chỉ giảm thêm 0,05 điểm VN1 Client 0 so với hai tầng Poisson (57,48% xuống 57,43%); chưa đủ để thay mô hình.
  Output chưa có VN1 riêng cho nhóm tuổi; 18 mốc xác nhận có trung bình 34 chuỗi <13 tuần, 42 chuỗi 13-25 tuần và 805 chuỗi >=26 tuần.
  Báo cáo Trước/Sau tại `reports/thi_nghiem_client0_age_loss.md`.

## Nhánh thí nghiệm kế tiếp khác

### Trộn theo nhóm với Chronos-2

Job [VN1 Group Chronos Blend CPU](https://www.kaggle.com/code/quyenuit24/vn1-group-chronos-blend-cpu) đã hoàn tất.
Trên cách chia mới, VN1 toàn bộ xác nhận giảm từ 51,88% xuống 50,86%, nhưng phần chọn tăng từ 71,18% lên 71,37%.
Kết quả và giới hạn được ghi tại `reports/thi_nghiem_tron_theo_nhom_chronos.md`.
Mã job đã đổi đồng thời cách trộn và tập huấn luyện GBM (`include_dormant=True`), nên chưa thể quy cải thiện cho riêng cách trộn.

- [ ] Chạy ablation công bằng trên Kaggle: giữ nguyên GBM v2, chỉ thay công thức trộn; sau đó giữ nguyên công thức trộn và chỉ thay cách đưa chuỗi ngủ đông vào GBM.
  Chấm cùng seed, môi trường, dữ liệu và mốc; báo riêng Client 0, 45 client còn lại và từng khối.
- [x] Tái lập bản trộn nhóm công bố trên Kaggle bằng đúng mã và dữ liệu trong `results/goi_demo_VN1.zip`.
  Điểm bốn mốc kiểm tra 2023 là 52,13753%, làm tròn thành 52,14% như báo cáo.
  Baseline trên cách chia mới là 64,05% ở 29 mốc chọn và 50,47% ở 22 mốc xác nhận.
  Kết quả, giao thức và 57 file dự báo thành phần ở `reports/baseline_tron_nhom_hai_cach_chia.md` và `kaggle_final_baseline/pulled/baseline_tron_nhom/`.
  Mọi so sánh tiếp theo với bản trộn cuối phải dùng baseline này trên cả hai cách chia và huấn luyện GBM tại từng mốc.

### So sánh feature K-means với nhóm Syntetos-Boylan trong GBM

- [x] Giữ nguyên bản trộn cuối, chỉ thay nhãn nhóm đầu vào GBM từ Syntetos-Boylan sang K-means; chọn K bằng phương pháp khuỷu trên train và khóa K=4.
  Job Kaggle `quyenuit24/vn1-final-group-kmeans-feature-cpu` hoàn tất đủ 57 mốc, seed 0, scikit-learn 1.8.0.
  VN1 toàn bộ mới chọn tăng 64,05% lên 64,08%; xác nhận mới tăng 50,47% lên 50,74%.
  Client 0 xác nhận giảm 55,92% xuống 55,71%, nhưng 45 client còn lại tăng 50,92% lên 50,94%.
  Kết luận: không chọn K-means vì tập chọn và xác nhận toàn bộ đều xấu đi.
  Báo cáo Trước/Sau: `reports/thi_nghiem_kmeans_feature.md`.
  Output đã pull: `kaggle_group_kmeans_feature/pulled/group_kmeans_feature/`.

### Bốn phép thử mô hình riêng Client 0 (đã hoàn tất trên Kaggle CPU)

Job: [VN1 Client0 Dedicated Four Tests CPU](https://www.kaggle.com/code/quyenuit24/vn1-client0-dedicated-four-tests-cpu).
Mã: `scripts/29_client0_dedicated.py`; bundle được kiểm tra bởi `scripts/30_build_client0_dedicated_bundle.py`.
Job dùng 4 khối liên quan đến Client 0, cùng seed 0, cùng bản dự báo v2 lưu sẵn và chỉ thay dự báo của Client 0.
Kết quả chi tiết và bảng Trước/Sau: `reports/thi_nghiem_client0_dedicated.md`.
Quyết định: không thay routing hiện tại; học riêng hai tầng kém rõ rệt trên cả phần chọn và phần đánh giá.

- [x] **1. Bỏ bản trộn rồi học riêng:** trước tiên so hai tầng toàn cục có/không có bản trộn v2 (chỉ thay quy tắc đầu ra).
  Tiếp đó so hai tầng trực tiếp toàn cục với hai tầng trực tiếp chỉ học trên mẫu Client 0 (chỉ thay tập huấn luyện).
- [x] **2. Hiệu chỉnh đầu ra:** chọn một hệ số nhân cho dự báo hai tầng riêng bằng các khối 131 và 144; khóa trước khi chấm các khối 157 và 170.
- [x] **3. Mô hình thứ ba:** thêm hồi quy Poisson trực tiếp chỉ học Client 0; so đầu ra hai tầng riêng với tổ hợp có thêm mô hình thứ ba, giữ nguyên mọi thứ khác.
- [x] **4. Loss riêng Client 0:** trên cùng mô hình hồi quy trực tiếp LightGBM và cùng dữ liệu/seed, so Poisson với surrogate VN1 có phạt sai số tuyệt đối và bias theo mốc.
  Kiểm tra gradient bằng sai phân hữu hạn trước khi huấn luyện; Hessian chéo chỉ được xấp xỉ theo đường chéo, phải ghi rõ giới hạn này.

Các cặp so sánh giữ 45 client khác bằng v2 và dùng cùng dự báo baseline lưu từ Kaggle.
Client 0 chỉ có nhãn tin cậy từ 29/08/2022; 10 mốc của khối 131/144 dùng để chọn, 8 mốc của khối 157/170 dùng để đánh giá hồi cứu.
Các cửa sổ cùng khối chồng lấp và dữ liệu 2023 đã được xem trước đây, nên không gọi đây là tập kiểm tra độc lập.

- [ ] **Loss cho cây:** so sánh Poisson hiện tại với MAE và quantile trong [HistGradientBoostingRegressor 1.6.1](https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html).
  Tweedie và Huber cần chuyển sang [LightGBM](https://lightgbm.readthedocs.io/en/stable/Parameters.html), nên phải có baseline Poisson LightGBM cùng seed trước khi so sánh loss.
  Gamma chỉ dùng cho nhãn dương, phù hợp nhánh dự báo mức bán có điều kiện trong mô hình hai tầng.
- [ ] **Đối chiếu XGBoost với cây hiện tại:** nếu cần đổi họ triển khai, chạy `count:poisson` của XGBoost trên cùng đặc trưng, cùng seed, cùng 9 khối và cùng routing Client 0 trước.
  Sau khi có đối chứng Poisson trong XGBoost, mới thử `reg:gamma` và `reg:tweedie` trong cùng thư viện theo [tài liệu XGBoost](https://xgboost.readthedocs.io/en/stable/parameter.html).
  Báo điểm VN1 toàn bộ, Client 0, 45 client khác và từng khối; không quy chênh lệch giữa XGBoost và HistGradientBoostingRegressor cho riêng loss.
- [ ] **Chẩn đoán routing theo tuổi:** chấm VN1, MAE, bias và tỷ trọng doanh thu riêng các nhóm <13, 13-25, >=26 tuần ở từng khối.
  Chỉ thử tiếp nếu nhóm trẻ có đủ doanh thu và hiệu ứng ổn định, vì kết quả gộp Hướng 4 hiện chỉ thay đổi 0,05 điểm Client 0.
- [ ] **Loss sát VN1:** thử surrogate cho tổng sai số tuyệt đối cộng phạt bias ở cấp mốc 13 tuần; cây sklearn hiện tại không nhận loss tự định nghĩa, nên cần chọn thư viện hỗ trợ custom objective và kiểm tra đạo hàm, Hessian trước.
  Bản surrogate đầu tiên đã được thử trong job mô hình riêng Client 0; chưa đạt tiêu chí thay thế.
  VN1 chứa trị tuyệt đối của tổng sai số trên cả mốc, nên các dòng bị ghép trong cùng loss; API [LightGBM custom objective](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.train.html) chỉ nhận gradient và Hessian theo từng dòng, không biểu diễn trực tiếp toàn bộ Hessian chéo của VN1.
  Ưu tiên tối ưu trực tiếp trọng số trộn hoặc hiệu chỉnh sau dự báo trên các mốc chọn, rồi mới thử surrogate gần đúng cho cây.
- [ ] **Stacking:** tạo dự báo out-of-fold theo thời gian từ v2, mô hình gián đoạn và mô hình tổng hợp; huấn luyện meta model chỉ bằng dự báo có nhãn đã xuất hiện trước mốc cần dự báo.
  [StackingRegressor](https://scikit-learn.org/1.6/modules/generated/sklearn.ensemble.StackingRegressor.html) huấn luyện tầng cuối bằng `cross_val_predict`; cần tạo ma trận out-of-fold tuần tự thủ công để tuân thủ [rolling origin](https://otexts.com/fpptr/tscv.html).
- [x] **Stacking / Routing riêng Client 0:** dùng cổng theo client: áp dụng Mô hình hai tầng (Rožanec 2022) cho Client 0 và fallback v2 cho 45 client còn lại.
  Đã chạy và đánh giá tại `reports/thi_nghiem_client0_routing.md`.
  Kết luận: **Đạt tiêu chuẩn vượt cổng** (Client 0 giảm 2,23 điểm % toàn mùa và giảm 11,77 điểm ở khối 170; 45 client còn lại giữ nguyên 0,00 điểm % lệch; toàn bộ xác nhận giảm 0,16 điểm %).
- [ ] **Tách mô hình Client 0 và 45 client khác:** so sánh mô hình toàn cục, mô hình riêng Client 0, và mô hình toàn cục cộng hiệu chỉnh riêng Client 0; dùng cùng lịch sử đủ điều kiện, chấm riêng từng tập.
- [ ] **Feature selection:** ablation theo nhóm biến, permutation importance theo khối và chọn đặc trưng bằng rolling validation; không dùng importance in-sample làm bằng chứng cải thiện.
- [ ] **Tối ưu Bayes:** dùng [TPE](https://proceedings.neurips.cc/paper_files/paper/2011/file/86e8f7ab32cfd12577bc2619bc635690-Paper.pdf) hoặc [Optuna TPESampler](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html) chỉ trong phần chọn theo thời gian, có ngân sách thử và seed cố định; khóa cấu hình trước khi chấm xác nhận; tránh tối ưu trực tiếp trên 2023.
  Phần chọn chỉ có 5 khối độc lập gần đúng; số lần thử lớn sẽ dễ chọn trúng nhiễu từ các cửa sổ chồng lấp.
- [ ] **Mô hình đa tầng:** học xác suất có bán, mức bán có điều kiện, rồi reconciliate tổng doanh thu; so sánh từng tầng với bản trộn trước khi ghép.

## Top-10 Client Revenue Contribution Research

- [x] **Diagnose client errors before changing models.** Decompose MAE, signed bias, and VN1 by origin, horizon, warehouse, product, and GBM/Chronos-2/Naive/TSB component for Clients 0, 18, 14, 21, and 5.
  The new confirmation-set mean signed biases are Client 0: -9.58%, Client 18: +16.62%, Client 14: +15.45%, Client 21: +0.80%, and Client 5: -10.93%.
  These signals guide investigation but do not identify root causes.
  Detailed findings: `reports/top_contributor_error_diagnosis.md`; reproducible terminal inspection: `scripts/42_inspect_top_contributor_errors.py`.
- [x] **Validate client-specific error hypotheses before treatment.** Use matched target-week/series horizons and pre-origin activity, age, and growth groups across both split protocols.
  Client 18: long-horizon drift is supported, but dormant series contribute under 1% of confirmation error; warehouse 177's error share is close to its revenue share, though its late-horizon bias is much worse.
  Client 14: both zero-outcome overforecast and positive-outcome underforecast contribute materially; test them as separate sequential factors.
  Client 21: warehouse 136 is disproportionately error-prone across splits, including after removing its top two products; age effects are not stable enough for routing.
  Client 5: underforecast is concentrated on positive outcomes and is broad across recent-growth groups and major warehouses; scalar calibration has weak full-score benefit.
  Validation report: `reports/client_hypotheses_eda/hypothesis_validation.md`; read-only Git Bash script: `scripts/44_validate_client_error_hypotheses.py`.
- [ ] **Client 0 as a separate branch.** Target VN1 below 40%; current baseline is 55.92% with MAE 45.22%.
  Two-stage routing on the group blend reduced Client 0 to 55.34% but raised full VN1 slightly from 50.47% to 50.49%, so the target remains unmet.
  Prioritize decomposition by active series, revenue contribution, warehouse, and horizon before selecting another method.
- [ ] **Prioritize Client 18.** New confirmation revenue share 7.51%, VN1 101.86%, MAE 81.79%, and mean signed bias +16.62%.
- [ ] **Prioritize Client 14.** New confirmation revenue share 3.07%, VN1 136.21%, MAE 115.15%, and mean signed bias +15.45%.
- [ ] **Diagnose Client 21 before further calibration.** Revenue share 3.19%, VN1 77.82%, MAE 61.61%, and mean signed bias only +0.80%, while mean absolute bias is about 16.21 pp.
- [ ] **Check Client 5 underforecasting.** Revenue share 3.56%, VN1 58.17%, MAE 47.16%, and mean signed bias -10.93%; only test an upward adjustment if the sign is stable on the selection set.
- [ ] **Keep Clients 38, 41, and 22 as unchanged controls.** They rank 2, 3, and 5 in revenue contribution and have new confirmation VN1 of 30.30%, 35.05%, and 40.02%.
- [x] **Fairness protocol and independent scalar calibration job.** Use `results/goi_demo_VN1.zip`, seed 0, scikit-learn 1.8.0, the protocol in `reports/baseline_tron_nhom_hai_cach_chia.md`, and frozen baseline forecasts.
  This calibration job was run before diagnostic review because the TODO order was misread; treat its results as exploratory and do not make deployment decisions from it.
  Four independent Kaggle CPU variants calibrated Clients 18, 14, 21, and 5, with one client changed per variant.
  Scalars were fit on the old four-origin validation set and new 29-origin selection set, then evaluated on old 2023 test and new 22-origin confirmation.
  Client 0 was diagnostic-only; Clients 38, 41, and 22 were unchanged controls.
  Results: `reports/experiment_top_contributor_calibration.md`; raw Kaggle outputs: `kaggle_top_contributor_calibration/pulled/top_contributor_calibration/`.
  Client 14 had the most consistent client-level improvement, but full VN1 fell by only 0.34 pp on old test and 0.04 pp on new confirmation; the effect is not consistently above the 0.3 pp threshold.
  Client 18 worsened both held-out scores; Client 21 helped only on old test and was unchanged under the new protocol; Client 5 improved its client score but did not improve full VN1 materially.
  Do not combine calibrations; treat all results as retrospective because the old 2023 test origins overlap new confirmation.
  Protocol: `reports/plan_top10_4_calibration_thi_nghiem.md`.

## Bằng chứng sẵn có

EDA: `reports/eda_client0_chia_moi/bao_cao_client0.md`.
Baseline và thí nghiệm cũ: `reports/tong_hop_chia_moi_va_quy4.md`.
Hiện v2 là baseline; is_client0 đơn lẻ, Selective Learning, Chronos-2 blend và các hệ số quý 4 thô chưa vượt cổng xác nhận.

## Đối chứng routing Client 0 trên bản trộn nhóm cuối

- [x] So sánh công bằng bản trộn nhóm cuối với bản trộn nhóm cuối + thay riêng thành phần GBM của Client 0 bằng mô hình hai tầng.
  Giữ nguyên Chronos-2, Naive, TSB, trọng số trộn, 45 client khác, seed 0, scikit-learn 1.8.0 và giao thức huấn luyện tại từng mốc.
  Chạy đủ 57 mốc trên Kaggle CPU và chấm cả cách chia cũ lẫn cách chia mới.
  Trên xác nhận mới, VN1 Client 0 giảm 0,59 điểm nhưng VN1 toàn bộ tăng 0,03 điểm; trên kiểm tra cũ, Client 0 giảm 0,29 điểm nhưng VN1 toàn bộ tăng 0,09 điểm.
  Kết luận: có lợi riêng cho Client 0 nhưng chưa vượt baseline theo tiêu chí VN1 toàn bộ.
  Báo cáo: `reports/thi_nghiem_tron_nhom_routing_client0.md`.
  Output: `kaggle_final_routing/pulled/routing_client0_tron_nhom/results.json`.
