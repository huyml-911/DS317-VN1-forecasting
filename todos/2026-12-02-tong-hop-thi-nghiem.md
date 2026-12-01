# TODO và trạng thái: tổng hợp thí nghiệm old split

Ngày: 2026-12-02.

## Mục đích

Hoàn thiện bản tổng hợp học thuật tiếng Việt từ các báo cáo Markdown được phép trong `reports\` và `todos\`.

Phạm vi là old split: 4 validation origins năm 2022 và 4 test origins năm 2023, giữ hai tập riêng.

Không thiết kế, chạy hoặc đề xuất thí nghiệm mới trong công việc này.

## Phạm vi nguồn và cổng an toàn

- Chỉ dùng Markdown đã có trong `reports\` và `todos\`.
- Không dùng tài liệu chứa kết quả của protocol khác old split làm bằng chứng; nếu báo cáo trộn protocol, chỉ trích riêng đoạn old split được ghi tách biệt.
- Không dùng các phân tích đã được project đánh dấu contaminated hoặc các paired report tự ghi quarantined/non-decision-grade.
- Không đọc JSON, logs, datasets, forecasts, code hay job artifacts.
- Không chạy scorer, truy xuất dữ liệu, tái tính test hoặc mở test ngoài metric đã công bố trong Markdown.
- Giữ nguyên các số liệu trong nguồn; chỗ thiếu dùng “Không được báo cáo trong tài liệu nguồn”.
- Với nhánh có paired numbers, kiểm tra Before/After, cùng split và scope; không tự tính delta.
- Ghi riêng Full VN1, Client 0 khi label trust được xác lập, và Other 45 khi nguồn có metric.
- Ghi quarterly MAE/VN1 và số contributing origins khi nguồn có; đánh dấu quarter dưới 3 origins và partial horizons.
- Ưu tiên paired/final old-split report rõ nhất nếu báo cáo legacy mâu thuẫn hoặc bị quarantine.

## Danh sách nhóm và trạng thái

| Nhóm / thí nghiệm | Nội dung phải tổng hợp | Kiểm tra phạm vi và cổng | Trạng thái |
| --- | --- | --- | --- |
| Bài toán và dữ liệu | Unit của CSV nguồn và long table; schema được tài liệu hóa; ví dụ record thật; mục tiêu revenue. | Chỉ trích từ Markdown mô tả dataset; không đọc file dữ liệu. | Hoàn thành trong `reports/tong_hop_thi_nghiem_old_split.md`; 10/17 cột long-form được mô tả trong nguồn. |
| Old split và leakage | Tám origins, metric VN1, Client 0 flat period và label trust; leakage gates trong final run. | Validation n=4 riêng; test n=4 riêng; test metric chỉ chép từ final report. | Hoàn thành; không scoring/tái tính. |
| Baseline / SOTA | V0 control tái lập baseline; cấu hình final blend; V1 có E9.1; V2 exploratory có E12. | Paired seed 0/1/2; ưu tiên final V0/V1/V2 report; không dùng legacy pair quarantine làm evidence. | Hoàn thành; V1 là SOTA được hỗ trợ trên old split. |
| E9.1 fresh partial-horizon rows | Giữ target rows nếu nhãn đã quan sát trước origin; cùng feature/loss/model/blend; báo cáo paired và quarter tables. | Old validation/test đều n=4; kiểm tra client scopes và quarterly origin counts. | Hoàn thành; Full VN1 được cải thiện trên validation và test của old split qua ba seed. |
| E12 Client 0 trusted labels | Chỉ thay output GBM của Client 0; các client khác giống V1. | Label Client 0 chỉ mô tả khi tin cậy; đọc kết luận final, không nâng nhánh exploratory thành SOTA. | Hoàn thành; Client 0 giảm, Full VN1 chưa qua threshold. |
| Hurdle / loss correction | Thử classifier × positive-only regressor, và ghi nhánh loss khác không có old-split paired metric. | Chỉ dùng old-validation section của paired E9.2; không đưa metric từ protocol khác vào. | Hoàn thành; E9.2 did not help; các biến thể loss khác không có so sánh old split đủ chuẩn. |
| Regularization / recency / dense rows | E9.3 tăng leaf size; E9.4 decay sample weights; E9.11 thêm recent rows. | Từng thay đổi độc lập; lấy old-validation metric/gate được công bố; ghi rõ test bị bỏ nếu source không chấm. | Hoàn thành; không nhánh nào thay V1. |
| Client-specific / two-stage | E9.8 Client 18 population branch; two-stage routing cho Client 0. | Báo cáo scope Client 0/Other 45 khi source tin cậy; không đánh đồng client improvement với Full VN1. | Hoàn thành; Client 18 branch bị loại; routing Client 0 không cải thiện Full VN1. |
| Feature engineering | E7.1 event-week, K-means group feature, E8.1 momentum status. | Chỉ trích số old split được nêu; feature report thiếu kết quả thì giữ trạng thái không có số. | Hoàn thành; E7.1 không qua gate, K-means không được chọn, E8.1 chưa có kết quả cuối. |
| Ensemble / blending | Baseline group weights; Client 0 routing; group Chronos comparison. | Ghi rõ cặp blend lịch sử bị đổi đồng thời GBM dormant rows nên confounded. | Hoàn thành; không thay paired final V1. |
| Cold-start | Co về group level, analog kNN, Chronos-2, normalized kNN, seasonal calibration. | Old validation gate trước test; chỉ nêu test outcome nếu report có ghi rõ đã chấm. | Hoàn thành; phần lớn validation-only; không ứng viên qua gate. |
| Deep learning | ModernTCN, TimeXer, loss/scale/features/recency ladder, LSTM decoding. | Dùng old-validation result; không báo cáo test nếu nguồn không đo; quarterly thiếu thì ghi rõ. | Hoàn thành; DL-to-blend không qua validation gate. |
| Trend/seasonality và hướng ứng dụng | Event feature, seasonal shrinkage và practical constraints của cold-start. | Không dùng số từ protocol 9-block để đại diện old split; không ngoại suy từ test. | Hoàn thành; ghi giới hạn old-split và metric thiếu. |
| Quarterly evaluation | Transcribe old-split quarter metrics và counts khi paired final report có. | Không tính lại; tất cả ô sparse dưới 3 origins được flag, partial horizon được giữ. | Hoàn thành cho paired E9.1 và E12; các nhánh cũ được đánh dấu thiếu nếu nguồn không báo cáo. |

## Kiểm tra hoàn tất tài liệu

- [x] Kiểm tra hai tệp đích trước khi ghi; cả hai chưa tồn tại.
- [x] Đọc các Markdown nguồn liên quan trong `reports\` và `todos\` theo giới hạn được nêu.
- [x] Viết đúng hai tệp đích: `reports/tong_hop_thi_nghiem_old_split.md` và `todos/2026-12-02-tong-hop-thi-nghiem.md`.
- [x] Rà lại citation relative links, split labels, sample sizes và câu đánh dấu dữ liệu không được báo cáo.
- [x] Không chạy scoring, không truy cập dataset/forecast; chỉ stage và commit các tệp thuộc nhiệm vụ.
- [x] Bổ sung quarter metrics, số origins và cờ partial-horizon có trong paired old-split sources; ghi rõ quarterly metrics không được báo cáo cho các nhánh còn lại.
- [x] Giữ log task-specific của `codex exec` tại `task_2026-12-02_tong-hop-old-split_codex_exec.log`.
- [x] Xác nhận staged diff chỉ gồm hai tài liệu đầu ra; giữ log thực thi riêng trong workspace.
