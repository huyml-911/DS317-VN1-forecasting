# Quyền: kỹ thuật cho chuỗi mới và chuỗi ngủ đông

Từ khóa đã tìm: cold-start forecasting, new product forecasting, demand obsolescence.
Tiêu chí chọn bài: đăng từ 2025 trở đi, ở tạp chí thuộc Scopus hoặc hội nghị uy tín (ICML, NeurIPS, ICLR, KDD), không lấy bản preprint chỉ có trên arXiv.
Điểm là điểm VN1 x 100 (MAE% + |Bias%|), thấp hơn là tốt hơn, trên 4 mốc kiểm tra 2023 trừ khi ghi khác.

## 0. Sửa lại đề bài trước khi đọc bài báo

Thẻ đề bài ghi "chưa ra mắt, ngủ đông ~200: mô hình nào cũng sai".
Số 200 là đúng, nhưng nguyên nhân không phải do mô hình.

| Nhóm | Cách dự báo hiện tại | Điểm nhóm | % doanh thu 2023 | Vì sao ra 200 |
|---|---|---:|---:|---|
| Chưa ra mắt (tuổi 0) | Quy tắc: dự báo 0 | 200,0 | 2,2% | Dự báo 0 thì MAE = 100% và Bias = -100%, cộng lại luôn là 200 |
| Ngủ đông (26 tuần trở lên không bán) | Quy tắc: dự báo 0 | 200,0 | 0,13-0,22% | Giống trên |
| new (1-25 tuần) | 0,75 cây + 0,25 naive | 76,6 | 10,6% | Mô hình thật sự dự báo |

Nguồn: `reports/cold_start/danh_gia_theo_tuoi.md`, `reports/danh_gia_bo_sung/results.json`, và đếm lại từ `clean/vn1_long.parquet` cho nhóm ngủ đông.

Số liệu nhóm ngủ đông ở 4 mốc 2023:

| Mốc | Số chuỗi ngủ đông | Bán lại trong 13 tuần | % doanh thu 13 tuần | Trung vị số tuần đã ngủ |
|---|---:|---:|---:|---:|
| 2023-01-09 | 1.808 | 13,9% | 0,16% | 56 |
| 2023-04-10 | 2.031 | 15,1% | 0,16% | 60 |
| 2023-07-10 | 2.336 | 16,4% | 0,13% | 60 |
| 2023-10-09 | 2.717 | 14,2% | 0,22% | 58 |

Hệ quả cho việc đọc bài báo:

- Điểm nhóm 200 trông lớn, nhưng thứ ảnh hưởng điểm tổng là phần đóng góp vào MAE tổng, xấp xỉ bằng % doanh thu của nhóm.
- Ngủ đông: trần cải thiện điểm tổng dưới khoảng 0,4 điểm (MAE và Bias mỗi phần tối đa cỡ 0,2).
  Khoảng 85% chuỗi ngủ đông vẫn bằng 0, nên dự báo dương cho cả nhóm sẽ thêm lỗi ở các chuỗi này.
- Chưa ra mắt: đóng góp 2,2 điểm MAE (4% MAE tổng), nhưng VN1 không có thông tin gì trước khi ra mắt (0 trên 1.139.262 tuần trước ra mắt có giá).
- Mốc dự báo thật 2024-01-08: không còn chuỗi chưa ra mắt và không chuỗi nào dưới 13 tuần tuổi.
- Nhóm đáng làm nhất vẫn là new 1-25 tuần (trần 54,5 xuống 50,7 nếu biết đúng mức bán).

## Mẫu ghi 1 bài báo

Không tìm thấy "Mẫu ghi 1 bài báo" trong kho, nên dùng mẫu sau (giả định, sửa lại nếu nhóm có mẫu khác):
thông tin bài, bài toán, ý tưởng chính, dữ liệu cần, kết quả trong bài, áp vào VN1, khoảng trống con.

## Bài 1. Dự báo vòng đời sản phẩm mới bằng sản phẩm tương tự và độ "hot" trước khi ra mắt (tuổi 0)

| Mục | Nội dung |
|---|---|
| Bài | Analogy-based life cycle forecasts with pre-release buzz |
| Tác giả | O. Schaer, N. Kourentzes, R. Fildes |
| Nơi đăng | European Journal of Operational Research 333(1):88-100, 2026 (Elsevier, Scopus Q1) |
| Bài toán | Dự báo cả đường doanh số theo vòng đời của sản phẩm sắp ra mắt, khi chưa có tuần bán nào |
| Ý tưởng chính | Dự báo theo sản phẩm tương tự (analogy): lấy đường vòng đời của các sản phẩm đời trước làm khuôn, rồi dùng lượng tìm kiếm trên mạng trước ngày ra mắt (pre-release buzz) để ước lượng quy mô thị trường của sản phẩm mới |
| Dữ liệu cần | Đường doanh số của sản phẩm đời trước, và một tín hiệu quan sát được trước khi ra mắt (lượng tìm kiếm Google) |
| Kết quả trong bài | Trên doanh số trò chơi điện tử ra theo phần nối tiếp: lượng tìm kiếm có thông tin dự báo đến 18 tuần trước khi ra mắt, cải thiện độ chính xác dự báo vòng đời đến 21%; mức có ích thay đổi giữa các thế hệ sản phẩm |
| Áp vào VN1 | Không áp được phần chính. VN1 không có tín hiệu nào trước khi ra mắt và không biết sản phẩm nào là "đời sau" của sản phẩm nào; chỉ có mã Client, Warehouse, Product |

Khoảng trống con:

- **Khoảng trống dữ liệu**: các phương pháp tuổi 0 mới nhất vẫn cần một tín hiệu có trước khi ra mắt (thuộc tính, ảnh, lượng tìm kiếm). VN1 không có, nên tuổi 0 chỉ còn dự báo theo mặt bằng nhà bán hàng và kho; cách này nhóm đã thử (co về mức nhóm) và không giúp.
- **Khoảng trống thời điểm**: bài báo biết trước ngày ra mắt. VN1 không biết chuỗi nào sẽ ra mắt trong 13 tuần tới; dự báo dương cho mọi chuỗi chưa ra mắt sẽ sai ở các chuỗi chưa ra mắt.

## Bài 2. Truy hồi đoạn lịch sử tương tự để dự báo (tuổi 1-25)

| Mục | Nội dung |
|---|---|
| Bài | Retrieval Augmented Time Series Forecasting (RAFT) |
| Tác giả | S. Han, S. Lee, M. Cha, S. Arik, J. Yoon (Google Cloud AI, KAIST, MPI) |
| Nơi đăng | ICML 2025, PMLR tập 267 |
| Bài toán | Mô hình phải học thuộc mọi mẫu hình trong dữ liệu, kể cả mẫu hiếm; RAFT cho mô hình "tra cứu" thay vì phải nhớ |
| Ý tưởng chính | 1) Trượt cửa sổ qua toàn bộ dữ liệu huấn luyện, lưu mỗi đoạn làm khóa và đoạn ngay sau nó làm giá trị. 2) Với cửa sổ đầu vào mới, tìm m khóa giống nhất, đổi độ giống thành trọng số. 3) Lấy tổng có trọng số của các đoạn tương lai đó, đưa vào mô hình dự báo nhẹ cùng với đầu vào. 4) Làm lại ở nhiều độ phân giải (lấy mẫu thưa theo chu kỳ 1, 2, 4) |
| Dữ liệu cần | Chỉ lịch sử bán, không cần thuộc tính; nhưng cần một cửa sổ đầu vào để làm câu truy vấn |
| Kết quả trong bài | Thắng các mô hình so sánh trung bình 86% số trường hợp trên 10 bộ dữ liệu chuẩn |
| Áp vào VN1 | Áp được cho tuổi 2-25 (truy vấn bằng vài tuần đầu). Nhóm đã thử bản đơn giản (kNN tương tự, `scripts/14_cold_start_knn.py`), không phải bản dựng lại đúng RAFT: kNN một mình 92,7 so với naive 86,5; trộn với cây 79,2 so với cây trộn 77,9 trên xác thực 2022, không đạt điều kiện đặt trước |

Khoảng trống con:

- **Khoảng trống bài toán**: RAFT được thử trên chuỗi dài, cửa sổ đầu vào đủ dài. Bài không thử trường hợp chuỗi chỉ có vài tuần, đúng chỗ VN1 cần. Truy vấn 2-5 tuần rất nhiễu.
- **Khoảng trống phương pháp (nhóm chưa thử)**: RAFT học cách dùng đoạn truy hồi bên trong mô hình và truy hồi ở nhiều độ phân giải; kNN của nhóm chỉ lấy trung bình đoạn tương lai rồi trộn tuyến tính với cây. Lỗi của kNN tăng ở các mốc sau do láng giềng lệch mùa vụ và xu hướng; chuẩn hóa đoạn tương lai theo mức của chính chuỗi là bước còn thiếu.
- **Kỳ vọng thấp**: kNN có tín hiệu (Spearman tổng 13 tuần 0,68-0,81) nhưng không thêm gì so với cây.

## Bài 3. Dự báo nhu cầu cuối vòng đời có thành phần suy giảm (ngủ đông)

| Mục | Nội dung |
|---|---|
| Bài | A machine learning framework for long-term forecasting of spare part demand in end-of-life product scenarios |
| Tác giả | Sendhil Nathan B, B Veera Siva Reddy, V S Shenbaga Sujan, C Chandrasekhara Sastry, J Krishnaiah, S. Jitpichitchai |
| Nơi đăng | Scientific Reports 16:1394, 03/12/2025 (Nature Portfolio, Scopus), DOI 10.1038/s41598-025-31171-2 |
| Bài toán | Phụ tùng ô tô đi vào cuối vòng đời: nhu cầu thưa dần, cần dự báo dài hạn để đặt hàng lần cuối |
| Ý tưởng chính | Mô hình học máy (Random Forest thắng 6 mô hình) cộng đặc trưng suy giảm (độ dốc nhu cầu, số xe còn chạy, tỷ lệ hỏng). Dự báo cuối = trộn lồi giữa mô hình và một đường suy giảm mũ neo ở nhu cầu cuối cùng, hệ số trộn 0,2 |
| Dữ liệu cần | Nhu cầu theo năm, dữ liệu bảo hành và số xe đang lưu hành, 1.709 mã phụ tùng, 2015-2024 |
| Kết quả trong bài | Safe MAPE 4,36% với trộn suy giảm so với 5,18% không trộn (kiểm định 2019-2024) |
| Áp vào VN1 | Ý tưởng áp được, dữ liệu thì không. VN1 không có tín hiệu bên ngoài cho biết sản phẩm đang "chết dần" (không có số xe, bảo hành). Phần "trộn với đường suy giảm" tương đương TSB nhóm đã dùng cho intermittent: sau 56-60 tuần không bán, cả hai đều về gần 0, tức gần như trùng quy tắc "dự báo 0" hiện tại |

Lưu ý chất lượng: bài có chỗ số không khớp giữa phần kết luận và bảng (ví dụ CatBoost 52,8% so với 19,52% trong bảng). Dùng để tham khảo ý tưởng, không nên dẫn số liệu của bài.

Khoảng trống con:

- **Khoảng trống bài toán**: bài báo (và TSB) giải "nhu cầu giảm dần về 0", không giải "chuỗi đã ngủ khi nào bán lại". Ở VN1 có 14-16% chuỗi ngủ đông bán lại trong 13 tuần; chưa tìm thấy bài 2025+ nào dự báo thời điểm "thức dậy" chỉ từ lịch sử bán.
- **Khoảng trống chỉ số**: hàm chấm VN1 chỉ tính trên chuỗi có doanh thu thật, nên nhóm dự báo 0 luôn ra 200 dù đúng ở khoảng 85% chuỗi. Nên báo cáo nhóm ngủ đông bằng phần đóng góp vào điểm tổng, không bằng điểm nhóm.
- **Khoảng trống giá trị**: trần cải thiện của cả nhóm dưới khoảng 0,4 điểm tổng; không đáng đầu tư mô hình riêng.

## Kết luận cho nhóm

| Nhóm | Bài liên quan | Áp được vào VN1? | Đáng làm? |
|---|---|---|---|
| Chưa ra mắt | Bài 1 (EJOR 2026) | Không, thiếu tín hiệu trước khi ra mắt | Không; mốc thật 2024-01-08 không còn chuỗi này |
| new 1-25 tuần | Bài 2 (ICML 2025) | Có; bản đơn giản (kNN) đã thử, không vượt cây | Chỉ thử bản có chuẩn hóa mức nếu còn thời gian, kỳ vọng thấp |
| Ngủ đông | Bài 3 (Scientific Reports 2025) | Ý tưởng đã có sẵn (TSB, dự báo 0) | Không; trần dưới 0,4 điểm |

Ba hướng cold-start đã thử trên dữ liệu (co về mức nhóm, kNN tương tự, Chronos-2 kể cả học chéo) đều không vượt cây trộn trên xác thực 2022.
Chi tiết: `reports/cold_start/co_du_bao.md`, `knn.md`, `chronos2.md`.

## Bài đã xem nhưng loại

| Bài | Lý do loại |
|---|---|
| Teunter, Syntetos, Babai, EJOR 2011 (phương pháp TSB) | Trước 2025; chỉ dùng làm nền cho Bài 3 |
| Ekambaram và cộng sự, KDD 2020 (sản phẩm mới bằng ảnh, thuộc tính) | Trước 2025 |
| Hu và cộng sự, MSOM 2019 (đường cong vòng đời) | Trước 2025 |
| "Cold-Start Demand Prediction for New Products" (meta-learning, ghi KDD 2025) | Không xác nhận được trên ACM DL hay danh sách bài KDD 2025 |
| Zhou, cold-start vòng đời bằng mô hình khuếch tán (Winter Simulation Conference 2025) | Chỉ đọc được bản arXiv; hội nghị không thuộc nhóm uy tín đã đặt |
| Svetunkov, Sroginis, "Why do zeroes happen?" | Mới là preprint arXiv, chưa thấy bản đăng tạp chí |
| Giannopoulos và cộng sự, tổng quan học máy cho nhu cầu gián đoạn, IJPR 10/2025 | Bài tổng quan, không có phương pháp mới cho obsolescence; chưa đọc được toàn văn |

## Nguồn

- Schaer, Kourentzes, Fildes, EJOR 2026: https://eprints.lancs.ac.uk/id/eprint/234733 và https://ideas.repec.org/a/eee/ejores/v333y2026i1p88-100.html
- Han và cộng sự, ICML 2025: https://proceedings.mlr.press/v267/han25d.html và https://icml.cc/virtual/2025/poster/45826
- Sendhil Nathan B và cộng sự, Scientific Reports 2025: https://pmc.ncbi.nlm.nih.gov/articles/PMC12796200
- Nền cho Bài 3, Teunter, Syntetos, Babai, EJOR 2011: https://dx.doi.org/10.1016/j.ejor.2011.05.018

Mức kiểm chứng:

- Nơi đăng và năm: kiểm tra trên trang kỷ yếu PMLR (Bài 2), trang Lancaster và RePEc (Bài 1), PMC (Bài 3).
- Nội dung: Bài 3 đọc từ toàn văn trên PMC; Bài 1 chỉ đọc tóm tắt (toàn văn cần đăng nhập Elsevier); Bài 2 đọc tóm tắt và slide ICML.
- Các con số VN1 lấy từ các file báo cáo trong kho và lần đếm lại nhóm ngủ đông.
