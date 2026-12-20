# Ứng dụng BI giám sát dữ liệu đầu vào và dashboard KPI (DS317, VN1)

Tài liệu này đi kèm dự án Power BI `DS317_VN1_BI.pbip` (4 trang). Số liệu và thuật ngữ khớp với các bài BT1 đến BT6 của nhóm. Tài liệu gồm ba phần, ứng với ba yêu cầu:

1. **Chương 4, đồ án loại Cơ bản (slide 61):** dashboard 6 khía cạnh chất lượng dữ liệu theo thời gian, có ngưỡng, kèm chỉ số kiểu AccTEMPO và trang giám sát 4 kiểu hỏng theo kế hoạch ở BT4.
2. **Chương 5, bài tập về nhà (slide 65):** lược đồ hình sao, 5 KPI có công thức, mục tiêu và tần suất.
3. **Chương 5:** dashboard KPI 1 trang theo nguyên tắc thiết kế (slide 52, 53, 57, 58).

Thuật ngữ: *nhà bán hàng* là Client của VN1; *chuỗi* là một sản phẩm của một nhà bán hàng tại một kho; *doanh số* là số lượng bán; *doanh thu* là số lượng × giá; *kiểu bán* là nhóm Syntetos-Boylan.

## 1. Kiến trúc và luồng dữ liệu

| Tầng (Medallion, Ch.5 slide 26) | Nội dung | Tệp |
|---|---|---|
| Bronze | 5 file CSV gốc của VN1, giữ nguyên | `VN1/raw/*.csv` |
| Silver | Bảng đã làm sạch, mức chuỗi × tuần | `VN1/clean/vn1_long.parquet` |
| Gold | Mô hình chiều và bảng độ đo CLDL cho BI | `VN1/bi_giam_sat/du_lieu/*.parquet` |
| Phục vụ | Mô hình ngữ nghĩa Power BI (quan hệ, độ đo DAX) | `DS317_VN1_BI.SemanticModel` |
| Trình bày | 3 trang báo cáo | `DS317_VN1_BI.Report` |

Script `scripts/13_du_lieu_bi.py` sinh tầng Gold từ Bronze và Silver (khoảng 20 giây). Script `tao_pbip_bi.py` sinh dự án Power BI; độ đo lấy thẳng từ các khối DAX trong tài liệu này nên hai nơi luôn khớp. Mỗi lần có dữ liệu tuần mới, chạy lại `13_du_lieu_bi.py` rồi bấm Làm mới trong Power BI.

## 2. Giám sát 6 khía cạnh chất lượng dữ liệu (Chương 4)

### 2.1 Cách tính

Mỗi ô chuỗi × tuần (từ tuần bán đầu tiên của chuỗi, 1.615.437 ô) được chấm đạt hoặc không đạt cho từng khía cạnh. Bảng `fact_cldl` lưu số ô đạt và số ô kiểm tra theo **tuần × nhà bán hàng × phiên bản dữ liệu × khía cạnh**. Điểm của bất kỳ lát cắt nào bằng tổng ô đạt chia tổng ô kiểm tra, tính từ tổng chứ không lấy trung bình các tỷ lệ (Ch.5 slide 20).

Có hai phiên bản để so sánh trước và sau làm sạch: **Thô** (CSV gốc) và **Sạch** (`vn1_long`). Hai phiên bản dùng cùng tập ô.

| Khía cạnh | Ô được kiểm tra | Quy tắc đạt |
|---|---|---|
| Đầy đủ | Ô có bán | Có giá. Ô giá trống ở tuần không bán không tính là thiếu |
| Duy nhất | Mọi ô | Bộ nhà bán hàng, kho, sản phẩm, tuần chỉ có một dòng |
| Hợp lệ | Mọi ô | Số lượng nguyên, không âm; giá > 0 khi có bán; doanh thu không âm |
| Nhất quán | Mọi ô | Thô: giá trống khi và chỉ khi không bán. Sạch: doanh thu = số lượng × giá. Cả hai: mỗi kho chỉ thuộc một nhà bán hàng |
| Kịp thời | Mọi ô | Lịch tuần liên tục cách đều 7 ngày; giá dùng cho một tuần không được lấy từ tuần sau |
| Chính xác (ước lượng) | Ô có bán | Không thuộc đoạn số lượng lặp từ 13 tuần (R9), không đột biến > 20 lần trung vị (R8), giá không nhảy > 10 lần (R7) |

### 2.2 Ngưỡng và hành động

| Mức | Điều kiện | Màu | Hành động (Ch.4 slide 47) |
|---|---|---|---|
| Đạt | Điểm ≥ 0,99 | Xanh | Nạp bình thường |
| Cảnh báo | 0,95 ≤ điểm < 0,99 | Cam | Ghi log, kiểm tra nguồn trong tuần |
| Lỗi | Điểm < 0,95 | Đỏ | Chặn nạp tuần đó hoặc xử lý lại; gắn cờ trước khi huấn luyện lại |

Ngưỡng 0,95 lấy theo ví dụ ở Ch.4 slide 35.

### 2.3 Kết quả chính (toàn bộ 183 tuần)

| Khía cạnh | Thô | Sạch | Ghi chú |
|---|---:|---:|---|
| Đầy đủ | 1,0000 | 0,9983 | 1.378 ô có bán thuộc 64 chuỗi chỉ có giá 0 nên không điền được giá |
| Duy nhất | 1,0000 | 1,0000 | |
| Hợp lệ | 0,9965 | 1,0000 | 5.605 ô có bán nhưng giá 0 được coi là thiếu và điền lại |
| Nhất quán | 1,0000 | 1,0000 | |
| Kịp thời | 1,0000 | 0,9989 | 1.824 ô có giá điền ngược từ tuần sau (nhìn trước); không dùng làm đặc trưng tại mốc dự báo |
| Chính xác (ước lượng) | 0,9723 | 0,9723 | 91 trong 183 tuần dưới 0,95, gần như toàn bộ trước 09/2022 do đoạn số lượng lặp của NBH 00 |

**Khác số với bảng BT2 (0,9994 và 0,9984):** BT2 chia cho tổng ô của cả file số lượng và file giá (3.562.902 ô), còn dashboard chia theo đúng tập ô mà luật áp vào (Đầy đủ: 808.203 ô có bán; Hợp lệ: 1.615.437 ô từ tuần bán đầu). Số ô lỗi giống nhau (1.378 và 5.605), chỉ khác mẫu số. Mẫu số theo luật cho phép lọc theo tuần và nhà bán hàng mà không bị ô của file kia làm loãng.

Làm sạch nâng Hợp lệ nhưng hạ Đầy đủ và Kịp thời một chút. Đây là đánh đổi có chủ đích: giá 0 bị coi là thiếu thay vì sai. Phát hiện mới, trả lời phần "việc tiếp theo" của BT2: bước điền ngược giá (bfill) lấy giá của tuần sau cho 1.824 ô (0,11% số ô). Các ô này nằm ở tuần đầu của chuỗi có giá 0 lúc mới bán; mô hình tại mỗi mốc phải dùng giá có trước mốc, nên cần kiểm tra lại bước tạo đặc trưng giá.

## 3. Chỉ số kiểu AccTEMPO cho bài toán hồi quy

AccTEMPO gốc (TEMPO-DQ, Ch.4 slide 20 đến 27) dành cho phân lớp đa lớp. Nhóm giữ nguyên cấu trúc và thay các thành phần cho bài toán dự báo doanh thu.

| Thành phần TEMPO-DQ | Bản cho VN1 |
|---|---|
| Phiên bản dữ liệu V | V1 cắt giai đoạn phẳng của NBH 00; V2 giữ toàn bộ lịch sử |
| Hội đồng mô hình m, wm = 1/3 | Naive, GBM, Chronos-2 (đại diện mỗi họ, chọn trên validation) |
| Pha P1 đến P4, wp = (0,4; 0,3; 0,2; 0,1) | 4 mốc dự báo trong năm; dữ liệu mốc trước là tiền tố của mốc sau |
| Sperf: trung bình nhân MacroF1, BalancedAcc, (MCC+1)/2, (κ+1)/2 | Trung bình nhân của 1 − MAE%, 1 − \|Bias%\|, 1 − VN1 vĩ mô theo 5 nhóm, (kỹ năng so với naive + 1)/2 |
| Ssan+: trung bình nhân 6 chỉ số sức khoẻ | s_nan (dự báo hữu hạn, không âm), s_jsd (1 − JSD phân phối tổng 13 tuần dự báo và thực tế), s_phan_tan (tỷ lệ độ lệch chuẩn log, chống dự báo phẳng), s_troi (1 − PSI/0,5 của doanh thu 13 tuần trước mốc so với 52 tuần trước đó), s_phu (phần doanh thu thật ở chuỗi được dự báo > 0), s_ro_ri (1 − 2·\|AUC − 0,5\| của cờ giá trống) |
| M3 = Sperf^0,6 · Ssan+^0,4 | Giữ nguyên |
| M2(V, p) = trung bình theo mô hình; M1(V) = Σ wp · M2 | Giữ nguyên |
| Mặt phẳng chẩn đoán x0 = 0,75; y0 = 0,70 | x0 = 0,75; y0 = 0,431 = Sperf trung bình của naive trên validation (mức vượt mốc cơ sở) |

Kỹ năng so với naive = 1 − VN1 mô hình / VN1 naive, đóng vai trò như κ: naive cho 0,5, giống như đoán ngẫu nhiên cho κ = 0.

Kết quả:

| | M1 xác thực 2022 | M1 kiểm tra 2023 |
|---|---:|---:|
| V1 cắt giai đoạn phẳng | 0,635 | 0,650 |
| V2 giữ toàn bộ lịch sử | 0,639 | 0,657 |

V2 cao hơn V1 ở cả hai năm, cùng chiều với kết quả điểm VN1 (giữ lịch sử tốt hơn cắt 2 đến 3 điểm). Phần sức khoẻ Ssan+ của mọi cấu hình đều trên 0,92, nên khác biệt chủ yếu nằm ở hiệu năng. Riêng s_troi cho thấy V1 làm dữ liệu đầu vào trông trôi nhiều hơn ở mốc đầu 2023 (0,86 so với 0,94), vì phần lịch sử tham chiếu bị cắt ngắn. Nếu đưa giá thô (còn ô trống) vào mô hình, s_ro_ri = 0 và M3 tụt về 0: đúng tinh thần cổng AND của TEMPO-DQ.

## 3b. Giám sát bốn kiểu hỏng (kế hoạch BT4 mục 3.4)

Trang 4 của dashboard biến bảng "Kiểu hỏng, dấu hiệu, hành động" của BT4 thành 9 chỉ số đo tại 8 mốc dự báo (đầu mỗi quý 2022 và 2023). Dấu hiệu chỉ dùng dữ liệu trước mốc; Bias% theo nhóm tính sau khi kỳ 13 tuần có số thật, với mô hình cuối (trộn theo nhóm, giữ toàn bộ lịch sử).

| Kiểu hỏng (BT4) | Chỉ số | Ngưỡng | Kết quả |
|---|---|---|---|
| F1 Rò rỉ | AUC (lấy max(AUC, 1 − AUC)) của cờ giá trống khi đoán tuần có bán | ≤ 0,95 | Giá đã điền 0,500 đến 0,501 ở mọi mốc (mốc 09/01/2023: 0,5003, khớp BT2). Giá thô 1,0 (chỉ minh hoạ) |
| F2 Thiếu dữ liệu | Tỷ lệ ô có bán thiếu giá hợp lệ trong 13 tuần trước mốc | ≤ 1% | Tăng từ 0,26% (01/2022) lên 1,24% (10/2023); vượt ngưỡng ở 2 mốc cuối |
| F2 Thiếu dữ liệu | Số chuỗi mới trong quý / trung bình 4 quý trước | ≤ 1,5 | Cao nhất 1,46; không vượt |
| F3 Trôi dữ liệu | PSI doanh thu tuần và PSI giá (13 tuần trước mốc so với 52 tuần trước đó) | ≤ 0,25 | Mọi mốc dưới 0,02 |
| F3 Trôi dữ liệu | Số nhóm có \|Bias%\| > 5 hai kỳ liền, hoặc đổi dấu và \|Bias%\| > 5 | = 0 | Vượt ở 4 mốc (2 đến 3 nhóm; lệch nhất thường là Lumpy và Mới) |
| F4 Mục tiêu nhiễu | Tỷ lệ ô có bán thuộc đoạn lặp từ 13 tuần | ≤ 1% | 2,6% đến 5,9% ở các mốc 2022, về 0 từ 2023 |
| F4 Mục tiêu nhiễu | Tỷ lệ ô đột biến > 20 lần ngoài tuần 47 đến 51 | ≤ 0,2% | Mọi mốc dưới 0,12% |

Ý nghĩa: dữ liệu đầu vào ổn định về phân phối, nhưng có hai việc cần làm khi đưa vào dùng: báo nguồn dữ liệu về tỷ lệ thiếu giá đang tăng, và huấn luyện lại mỗi quý vì Bias% của nhóm bán thưa và hàng mới không ổn định.

## 4. Lược đồ hình sao (Chương 5)

**Quy trình nghiệp vụ:** bán hàng theo tuần của các nhà bán hàng trực tuyến và dự báo doanh thu quý tới để lên kế hoạch nhập hàng.

**Hạt:** một dòng = một chuỗi (nhà bán hàng × kho × sản phẩm) trong một tuần, từ tuần bán đầu tiên của chuỗi. 1.615.437 dòng, 2020-07-06 đến 2024-01-01.

```
                      dim_thoi_gian
                            |
dim_san_pham --- fact_doanh_thu --- dim_kho
                     |       |
         dim_nha_ban_hang   dim_kieu_ban
```

| Bảng | Khoá | Cột chính |
|---|---|---|
| **fact_doanh_thu** | ma_chuoi + ma_tuan | Độ đo: doanh_so, doanh_thu, gia, co_ban, du_bao_doanh_thu, du_bao_naive. Cờ: la_san_pham_moi, la_giai_doan_phang. Khoá ngoài: ma_tuan, ma_san_pham, ma_kho, ma_nha_ban_hang, ma_kieu_ban |
| dim_thoi_gian | ma_tuan | nam, quy, ten_quy, thang, tuan_iso, la_cao_diem (tuần 47 đến 51), ky_du_bao |
| dim_san_pham | ma_san_pham | bac_gia (Thấp, Trung bình, Cao theo tam phân vị giá trung vị), so_nha_ban_hang, so_kho, nam_ra_mat |
| dim_kho | ma_kho | ma_nha_ban_hang_quan_ly, so_chuoi, so_san_pham |
| dim_nha_ban_hang | ma_nha_ban_hang | quy_mo (top 5, 6 đến 15, nhỏ), hang_doanh_thu, co_giai_doan_phang |
| dim_kieu_ban | ma_kieu_ban | Smooth, Erratic, Intermittent, Lumpy, Mới, Ngủ đông, Không có giá; quy tắc ADI/CV² |

Ghi chú thiết kế:

- **Kiểu bán thay đổi theo thời gian.** Nhãn được tính lại đầu mỗi quý chỉ từ dữ liệu trước đó, và lưu khoá vào từng dòng fact. Cách này giữ lịch sử giống chiều thay đổi chậm loại 2 (Ch.5 slide 17): doanh thu quý 2/2022 vẫn tính cho kiểu bán của chuỗi tại quý đó.
- **Chiều dùng chung.** `dim_thoi_gian` và `dim_nha_ban_hang` được cả `fact_doanh_thu` lẫn `fact_cldl` dùng (chiều thống nhất theo Kimball), nên lọc một nhà bán hàng sẽ lọc cả số doanh thu và điểm CLDL.
- Kho chỉ thuộc một nhà bán hàng (luật nhất quán đạt 100%), nhưng vẫn để kho và nhà bán hàng là hai chiều riêng theo đề bài; `dim_kho` không nối với `dim_nha_ban_hang` để tránh vòng quan hệ.
- Dự báo lấy từ bản trộn theo nhóm, lịch sử từ tuần bán đầu (điểm VN1 52,14 trên 4 kỳ kiểm tra 2023, naive 65,38). Muốn đổi mô hình chỉ cần thay tệp dự báo trong `13_du_lieu_bi.py`.

## 5. Năm KPI

| KPI | Công thức | Mục tiêu | Tần suất | Giá trị 2023 |
|---|---|---|---|---|
| K1 Tăng trưởng doanh thu cùng kỳ | (Doanh thu kỳ − doanh thu cùng kỳ năm trước) / doanh thu cùng kỳ năm trước | ≥ +10% | Cập nhật hằng tuần, đánh giá theo quý | +14,6% (Q4: +2,6%) |
| K2 Tỷ trọng doanh thu sản phẩm mới | Doanh thu của chuỗi bán chưa đủ 26 tuần / tổng doanh thu | ≥ 10% | Quý | 10,1% (Q4: 6,8%) |
| K3 Tỷ lệ chuỗi ngủ đông | Số chuỗi có kiểu bán Ngủ đông / số chuỗi đã ra mắt, tính từng quý rồi lấy trung bình khi chọn nhiều quý | ≤ 15% | Quý (nhãn tính lại đầu quý) | 15,6% (Q4: 18,0%) |
| K4 Điểm VN1 của dự báo | Trung bình các kỳ 13 tuần của MAE% + \|Bias%\| trên doanh thu | ≤ 55 và thấp hơn naive | Quý, khi kết thúc mỗi kỳ dự báo | 52,1 (naive 65,4) |
| K5 Độ lệch dự báo Bias% | (Tổng dự báo − tổng thực tế) / tổng thực tế, trung bình các kỳ | Trong khoảng ±5% | Hằng tuần khi có số thật | +0,5% (kỳ 3: −6,1%) |

Mục tiêu được nhóm đặt dựa trên số liệu 2021 đến 2023 và kế hoạch giám sát ở BT4; đây là mục tiêu minh hoạ, không phải mục tiêu do nhà bán hàng đưa ra.

## 6. Dashboard KPI 1 trang

Người dùng: quản lý kế hoạch hàng hoá của nhà bán hàng. Quyết định cần hỗ trợ: quý tới nhập bao nhiêu và có tin con số dự báo được không.

Áp dụng nguyên tắc Ch.5 slide 52 đến 58:

- Bố cục chữ Z: hàng trên là 5 thẻ KPI, giữa là xu hướng doanh thu theo tuần, dưới là chi tiết theo kiểu bán và nhà bán hàng.
- 8 thành phần trực quan (5 thẻ KPI, 3 biểu đồ), trong khoảng 5 đến 9.
- Mỗi con số có ngữ cảnh: dòng trạng thái dưới thẻ ghi mục tiêu và kỳ so sánh.
- Màu có chủ đích: chỉ dùng xanh, cam, đỏ cho trạng thái KPI; biểu đồ dùng một màu chính.
- Biểu đồ đường cho xu hướng, thanh ngang sắp xếp cho so sánh; trục thanh bắt đầu từ 0; không dùng biểu đồ tròn hay 3D.
- Bộ lọc năm, quý, nhà bán hàng, kiểu bán ở góc trên phải.

## 7. Độ đo DAX

Các khối dưới đây được `tao_pbip_bi.py` đọc để tạo độ đo. Sửa ở đây rồi chạy lại script.

### 7.1 Chất lượng dữ liệu

```DAX
Điểm CLDL = DIVIDE(SUM(fact_cldl[dat]), SUM(fact_cldl[tong]))
```

```DAX
Số ô không đạt = SUM(fact_cldl[tong]) - SUM(fact_cldl[dat])
```

```DAX
Ngưỡng cảnh báo = 0.95
```

```DAX
Mục tiêu CLDL = 0.99
```

```DAX
Đầy đủ = CALCULATE([Điểm CLDL], dim_khia_canh[ma_khia_canh] = "DD")
```

```DAX
Duy nhất = CALCULATE([Điểm CLDL], dim_khia_canh[ma_khia_canh] = "DN")
```

```DAX
Hợp lệ = CALCULATE([Điểm CLDL], dim_khia_canh[ma_khia_canh] = "HL")
```

```DAX
Nhất quán = CALCULATE([Điểm CLDL], dim_khia_canh[ma_khia_canh] = "NQ")
```

```DAX
Kịp thời = CALCULATE([Điểm CLDL], dim_khia_canh[ma_khia_canh] = "KT")
```

```DAX
Chính xác = CALCULATE([Điểm CLDL], dim_khia_canh[ma_khia_canh] = "CX")
```

```DAX
Điểm CLDL trung bình = AVERAGEX(ALL(dim_khia_canh[ma_khia_canh]), [Điểm CLDL])
```

```DAX
Số tuần dưới ngưỡng = COUNTROWS(FILTER(VALUES(dim_thoi_gian[ma_tuan]), [Điểm CLDL] < [Ngưỡng cảnh báo]))
```

```DAX
Màu ô CLDL =
VAR x = [Điểm CLDL]
RETURN SWITCH(TRUE(), ISBLANK(x), BLANK(), x >= [Mục tiêu CLDL], "#D7EFDF", x >= [Ngưỡng cảnh báo], "#FBE7C3", "#F6CDC8")
```

```DAX
Màu Đầy đủ =
VAR x = [Đầy đủ]
RETURN SWITCH(TRUE(), ISBLANK(x), "#8C8C8C", x >= [Mục tiêu CLDL], "#1E7B45", x >= [Ngưỡng cảnh báo], "#B86E00", "#B42318")
```

```DAX
Màu Duy nhất =
VAR x = [Duy nhất]
RETURN SWITCH(TRUE(), ISBLANK(x), "#8C8C8C", x >= [Mục tiêu CLDL], "#1E7B45", x >= [Ngưỡng cảnh báo], "#B86E00", "#B42318")
```

```DAX
Màu Hợp lệ =
VAR x = [Hợp lệ]
RETURN SWITCH(TRUE(), ISBLANK(x), "#8C8C8C", x >= [Mục tiêu CLDL], "#1E7B45", x >= [Ngưỡng cảnh báo], "#B86E00", "#B42318")
```

```DAX
Màu Nhất quán =
VAR x = [Nhất quán]
RETURN SWITCH(TRUE(), ISBLANK(x), "#8C8C8C", x >= [Mục tiêu CLDL], "#1E7B45", x >= [Ngưỡng cảnh báo], "#B86E00", "#B42318")
```

```DAX
Màu Kịp thời =
VAR x = [Kịp thời]
RETURN SWITCH(TRUE(), ISBLANK(x), "#8C8C8C", x >= [Mục tiêu CLDL], "#1E7B45", x >= [Ngưỡng cảnh báo], "#B86E00", "#B42318")
```

```DAX
Màu Chính xác =
VAR x = [Chính xác]
RETURN SWITCH(TRUE(), ISBLANK(x), "#8C8C8C", x >= [Mục tiêu CLDL], "#1E7B45", x >= [Ngưỡng cảnh báo], "#B86E00", "#B42318")
```

```DAX
Màu Điểm CLDL trung bình =
VAR x = [Điểm CLDL trung bình]
RETURN SWITCH(TRUE(), ISBLANK(x), "#8C8C8C", x >= [Mục tiêu CLDL], "#1E7B45", x >= [Ngưỡng cảnh báo], "#B86E00", "#B42318")
```

Chi tiết theo cột (bảng `cldl_cot`, cùng luật nhưng tách theo cột bị kiểm tra: khóa, tuần, số lượng, giá, doanh thu):

```DAX
Điểm CLDL theo cột = DIVIDE(SUM(cldl_cot[dat]), SUM(cldl_cot[tong]))
```

```DAX
Số ô không đạt theo cột = SUM(cldl_cot[tong]) - SUM(cldl_cot[dat])
```

```DAX
Màu ô theo cột =
VAR x = [Điểm CLDL theo cột]
RETURN SWITCH(TRUE(), ISBLANK(x), BLANK(), x >= 0.99, "#D8EFDF", x >= 0.95, "#FBE7C2", "#F6CFCB")
```

### 7.2 AccTEMPO

```DAX
M2 = AVERAGE(acctempo[m3])
```

```DAX
M1 =
DIVIDE(
    SUMX(VALUES(acctempo[pha]), CALCULATE(MAX(acctempo[wp])) * CALCULATE(AVERAGE(acctempo[m3]))),
    SUMX(VALUES(acctempo[pha]), CALCULATE(MAX(acctempo[wp])))
)
```

```DAX
M1 V1 = CALCULATE([M1], acctempo[phien_ban] = "V1 cắt giai đoạn phẳng")
```

```DAX
M1 V2 = CALCULATE([M1], acctempo[phien_ban] = "V2 giữ toàn bộ lịch sử")
```

```DAX
Chênh lệch M1 V2 - V1 = [M1 V2] - [M1 V1]
```

```DAX
Sperf = AVERAGE(acctempo[sperf])
```

```DAX
Ssan = AVERAGE(acctempo[ssan])
```

```DAX
VN1 cấu hình = AVERAGE(acctempo[vn1])
```

```DAX
Trôi dữ liệu s_troi = AVERAGE(acctempo[s_troi])
```

### 7.3 KPI doanh thu

```DAX
Doanh thu = SUM(fact_doanh_thu[doanh_thu])
```

```DAX
Doanh thu cùng kỳ năm trước =
VAR q = SELECTCOLUMNS(VALUES(dim_thoi_gian[quy]), "quy", dim_thoi_gian[quy] - 10)
RETURN CALCULATE([Doanh thu], REMOVEFILTERS(dim_thoi_gian), TREATAS(q, dim_thoi_gian[quy]))
```

```DAX
K1 Tăng trưởng cùng kỳ = DIVIDE([Doanh thu] - [Doanh thu cùng kỳ năm trước], [Doanh thu cùng kỳ năm trước])
```

```DAX
K2 Tỷ trọng sản phẩm mới = DIVIDE(CALCULATE([Doanh thu], fact_doanh_thu[la_san_pham_moi] = 1), [Doanh thu])
```

```DAX
K3 Tỷ lệ chuỗi ngủ đông =
AVERAGEX(
    VALUES(dim_thoi_gian[quy]),
    DIVIDE(
        CALCULATE(DISTINCTCOUNT(fact_doanh_thu[ma_chuoi]), fact_doanh_thu[ma_kieu_ban] = 5),
        CALCULATE(DISTINCTCOUNT(fact_doanh_thu[ma_chuoi]))
    )
)
```

Các độ đo dự báo dưới đây đọc bảng `fact_du_bao` do `scripts/15_du_bao_demo.py` ghi mỗi lần chạy (bản trộn theo nhóm:
GBM đã lưu + Chronos-2 zero-shot giữ giai đoạn phẳng + naive + TSB, chạy trực tiếp). Bảng có sẵn doanh thu thực tế và cờ ô chấm điểm (`o_cham` = 0 ở giai đoạn phẳng) cho 4 kỳ kiểm tra 2023;
kỳ "Quý tới" chưa có số thật nên K4, K5 để trống ở kỳ đó.

```DAX
Doanh thu dự báo = SUM(fact_du_bao[du_bao])
```

Khoảng 80% ở mọi mức gộp (chuỗi, nhà bán hàng, kiểu bán, tổng): mỗi chuỗi có phương sai suy từ P10 và P90 của mô hình
phân vị; khi cộng nhiều chuỗi, thêm phần sai số chung c × dự báo (c hiệu chỉnh trên 4 kỳ 2023 để 80% cặp nhà bán hàng × tuần
nằm trong khoảng). Cộng thẳng P10 và P90 của từng chuỗi sẽ cho khoảng quá rộng ở mức tổng.

```DAX
Cận dưới 80% =
VAR f = [Doanh thu dự báo]
VAR c = MAX(fact_du_bao[he_so_chung])
RETURN IF(ISBLANK(f), BLANK(), MAX(0, f - 1.2816 * SQRT(SUM(fact_du_bao[phuong_sai]) + (c * f) ^ 2)))
```

```DAX
Cận trên 80% =
VAR f = [Doanh thu dự báo]
VAR c = MAX(fact_du_bao[he_so_chung])
RETURN IF(ISBLANK(f), BLANK(), f + 1.2816 * SQRT(SUM(fact_du_bao[phuong_sai]) + (c * f) ^ 2))
```

```DAX
Doanh thu dự báo naive = SUM(fact_du_bao[du_bao_naive])
```

```DAX
Doanh thu thực tế kỳ dự báo = CALCULATE(SUM(fact_du_bao[doanh_thu_thuc]), fact_du_bao[o_cham] = 1)
```

```DAX
Điểm VN1 một kỳ =
VAR a = [Doanh thu thực tế kỳ dự báo]
VAR f = CALCULATE([Doanh thu dự báo], fact_du_bao[o_cham] = 1)
VAR ae = SUMX(FILTER(fact_du_bao, fact_du_bao[o_cham] = 1), ABS(fact_du_bao[du_bao] - fact_du_bao[doanh_thu_thuc]))
RETURN DIVIDE(ae, a) + ABS(DIVIDE(f - a, a))
```

```DAX
Điểm VN1 naive một kỳ =
VAR a = [Doanh thu thực tế kỳ dự báo]
VAR f = CALCULATE([Doanh thu dự báo naive], fact_du_bao[o_cham] = 1)
VAR ae = SUMX(FILTER(fact_du_bao, fact_du_bao[o_cham] = 1), ABS(fact_du_bao[du_bao_naive] - fact_du_bao[doanh_thu_thuc]))
RETURN DIVIDE(ae, a) + ABS(DIVIDE(f - a, a))
```

Dự báo bản trộn đã báo cáo (52,14, chạy Chronos-2 trên Kaggle) vẫn nằm trong `fact_doanh_thu[du_bao_doanh_thu]`;
ô K4 in điểm này cạnh điểm chạy trực tiếp để chứng minh demo lặp lại đúng kết quả.

```DAX
Điểm VN1 bản trộn một kỳ =
VAR x = FILTER(fact_doanh_thu, NOT ISBLANK(fact_doanh_thu[du_bao_doanh_thu]) && fact_doanh_thu[la_giai_doan_phang] = 0)
VAR a = SUMX(x, fact_doanh_thu[doanh_thu])
VAR f = SUMX(x, fact_doanh_thu[du_bao_doanh_thu])
VAR ae = SUMX(x, ABS(fact_doanh_thu[du_bao_doanh_thu] - fact_doanh_thu[doanh_thu]))
RETURN DIVIDE(ae, a) + ABS(DIVIDE(f - a, a))
```

```DAX
K4 Điểm VN1 dự báo =
VAR k = FILTER(VALUES(dim_thoi_gian[ky_du_bao]), dim_thoi_gian[ky_du_bao] <> "")
RETURN 100 * AVERAGEX(k, VAR kv = dim_thoi_gian[ky_du_bao] RETURN CALCULATE([Điểm VN1 một kỳ], REMOVEFILTERS(dim_thoi_gian), dim_thoi_gian[ky_du_bao] = kv))
```

```DAX
Điểm VN1 naive =
VAR k = FILTER(VALUES(dim_thoi_gian[ky_du_bao]), dim_thoi_gian[ky_du_bao] <> "")
RETURN 100 * AVERAGEX(k, VAR kv = dim_thoi_gian[ky_du_bao] RETURN CALCULATE([Điểm VN1 naive một kỳ], REMOVEFILTERS(dim_thoi_gian), dim_thoi_gian[ky_du_bao] = kv))
```

```DAX
Điểm VN1 bản trộn =
VAR k = FILTER(VALUES(dim_thoi_gian[ky_du_bao]), dim_thoi_gian[ky_du_bao] <> "")
RETURN 100 * AVERAGEX(k, VAR kv = dim_thoi_gian[ky_du_bao] RETURN CALCULATE([Điểm VN1 bản trộn một kỳ], REMOVEFILTERS(dim_thoi_gian), dim_thoi_gian[ky_du_bao] = kv))
```

```DAX
K5 Bias% dự báo =
VAR k = FILTER(VALUES(dim_thoi_gian[ky_du_bao]), dim_thoi_gian[ky_du_bao] <> "")
RETURN AVERAGEX(k, VAR kv = dim_thoi_gian[ky_du_bao] RETURN CALCULATE(DIVIDE(CALCULATE([Doanh thu dự báo], fact_du_bao[o_cham] = 1) - [Doanh thu thực tế kỳ dự báo], [Doanh thu thực tế kỳ dự báo]), REMOVEFILTERS(dim_thoi_gian), dim_thoi_gian[ky_du_bao] = kv))
```

```DAX
K1 Màu =
VAR x = [K1 Tăng trưởng cùng kỳ]
RETURN SWITCH(TRUE(), ISBLANK(x), "#8C8C8C", x >= 0.10, "#1E7B45", x >= 0, "#B86E00", "#B42318")
```

```DAX
K2 Màu =
VAR x = [K2 Tỷ trọng sản phẩm mới]
RETURN SWITCH(TRUE(), ISBLANK(x), "#8C8C8C", x >= 0.10, "#1E7B45", x >= 0.08, "#B86E00", "#B42318")
```

```DAX
K3 Màu =
VAR x = [K3 Tỷ lệ chuỗi ngủ đông]
RETURN SWITCH(TRUE(), ISBLANK(x), "#8C8C8C", x <= 0.15, "#1E7B45", x <= 0.20, "#B86E00", "#B42318")
```

```DAX
K4 Màu =
VAR x = [K4 Điểm VN1 dự báo]
RETURN SWITCH(TRUE(), ISBLANK(x), "#8C8C8C", x <= 55 && x < [Điểm VN1 naive], "#1E7B45", x < [Điểm VN1 naive], "#B86E00", "#B42318")
```

```DAX
K5 Màu =
VAR x = [K5 Bias% dự báo]
RETURN SWITCH(TRUE(), ISBLANK(x), "#8C8C8C", ABS(x) <= 0.05, "#1E7B45", ABS(x) <= 0.10, "#B86E00", "#B42318")
```

```DAX
K1 Trạng thái =
VAR x = [K1 Tăng trưởng cùng kỳ]
RETURN IF(ISBLANK(x), "Chưa có cùng kỳ năm trước", IF(x >= 0.10, "Đạt", "Chưa đạt") & " | mục tiêu ≥ +10% | cùng kỳ: " & FORMAT([Doanh thu cùng kỳ năm trước] / 1000000, "#,0.0") & " triệu")
```

```DAX
K2 Trạng thái =
VAR x = [K2 Tỷ trọng sản phẩm mới]
RETURN IF(ISBLANK(x), "Không có dữ liệu", IF(x >= 0.10, "Đạt", "Chưa đạt") & " | mục tiêu ≥ 10% | doanh thu kỳ: " & FORMAT([Doanh thu] / 1000000, "#,0.0") & " triệu")
```

```DAX
K3 Trạng thái =
VAR x = [K3 Tỷ lệ chuỗi ngủ đông]
RETURN IF(ISBLANK(x), "Không có dữ liệu", IF(x <= 0.15, "Đạt", "Chưa đạt") & " | mục tiêu ≤ 15% | " & FORMAT(DISTINCTCOUNT(fact_doanh_thu[ma_chuoi]), "#,0") & " chuỗi")
```

```DAX
K4 Trạng thái =
VAR x = [K4 Điểm VN1 dự báo]
RETURN IF(ISBLANK(x), "Kỳ này chưa có số thật", IF(x <= 55 && x < [Điểm VN1 naive], "Đạt", "Chưa đạt") & " | mục tiêu ≤ 55 | naive " & FORMAT([Điểm VN1 naive], "0.0") & " | bản đã báo cáo " & FORMAT([Điểm VN1 bản trộn], "0.0"))
```

```DAX
K5 Trạng thái =
VAR x = [K5 Bias% dự báo]
RETURN IF(ISBLANK(x), "Kỳ này chưa có số thật", IF(ABS(x) <= 0.05, "Đạt", "Chưa đạt") & " | mục tiêu trong ±5% | tính riêng từng kỳ 13 tuần")
```

### 7.4 Bốn kiểu hỏng (kế hoạch giám sát BT4)

```DAX
Giá trị chỉ số = MAX(giam_sat_kieu_hong[gia_tri])
```

```DAX
Màu kiểu hỏng =
VAR d = MIN(giam_sat_kieu_hong[dat])
RETURN IF(ISBLANK(d), BLANK(), IF(d = 1 || MAX(giam_sat_kieu_hong[tham_chieu]) = 1, "#D7EFDF", "#F6CDC8"))
```

```DAX
Số lần vượt ngưỡng = CALCULATE(COUNTROWS(giam_sat_kieu_hong), giam_sat_kieu_hong[dat] = 0, giam_sat_kieu_hong[tham_chieu] = 0)
```

```DAX
Vượt ngưỡng ở mốc gần nhất =
VAR m = CALCULATE(MAX(giam_sat_kieu_hong[moc]), ALL(giam_sat_kieu_hong))
RETURN CALCULATE([Số lần vượt ngưỡng], giam_sat_kieu_hong[moc] = m) + 0
```

```DAX
F1 lần vượt = CALCULATE([Số lần vượt ngưỡng], giam_sat_kieu_hong[ma_kieu_hong] = "F1") + 0
```

```DAX
F2 lần vượt = CALCULATE([Số lần vượt ngưỡng], giam_sat_kieu_hong[ma_kieu_hong] = "F2") + 0
```

```DAX
F3 lần vượt = CALCULATE([Số lần vượt ngưỡng], giam_sat_kieu_hong[ma_kieu_hong] = "F3") + 0
```

```DAX
F4 lần vượt = CALCULATE([Số lần vượt ngưỡng], giam_sat_kieu_hong[ma_kieu_hong] = "F4") + 0
```

### 7.5 Dự báo chạy trực tiếp, ưu tiên nhập hàng, giải thích mô hình

```DAX
Số chuỗi cần nhập thêm = CALCULATE(COUNTROWS(uu_tien_nhap), uu_tien_nhap[hanh_dong] IN {"Nhập thêm", "Nhập mới"})
```

```DAX
Tổng đề xuất nhập = SUM(uu_tien_nhap[de_xuat_nhap])
```

```DAX
Doanh thu dự báo quý tới = SUM(uu_tien_nhap[du_bao_doanh_thu])
```

```DAX
Tăng trưởng dự báo quý tới = DIVIDE(SUM(uu_tien_nhap[du_bao_doanh_thu]), SUM(uu_tien_nhap[doanh_thu_13_tuan_truoc])) - 1
```

```DAX
Điểm ưu tiên = SUM(uu_tien_nhap[diem_uu_tien])
```

```DAX
Mức quan trọng = SUM(muc_quan_trong[muc_tang_sai_so])
```

```DAX
Thời gian chạy (giây) = MAX(nhat_ky_chay[tong_giay])
```

```DAX
Lần chạy gần nhất =
VAR g = [Thời gian chạy (giây)]
RETURN MAX(nhat_ky_chay[thoi_diem_chay]) & " | " & FORMAT(g, "0") & " giây | " & IF(g <= 180, "đạt mốc 3 phút", "vượt mốc 3 phút")
```

```DAX
Màu thời gian chạy = IF([Thời gian chạy (giây)] <= 180, "#1E7B45", "#B42318")
```

```DAX
VN1 mô hình 4 kỳ = CALCULATE(MAX(danh_gia_du_bao[vn1_mo_hinh]), danh_gia_du_bao[thu_tu_ky] = 5)
```

```DAX
VN1 naive 4 kỳ = CALCULATE(MAX(danh_gia_du_bao[vn1_naive]), danh_gia_du_bao[thu_tu_ky] = 5)
```

```DAX
Độ phủ khoảng 80% = CALCULATE(MAX(danh_gia_du_bao[do_phu_80_nbh_tuan]), danh_gia_du_bao[thu_tu_ky] = 5)
```

### 7.6 So sánh mô hình (trang 7)

Bảng `so_sanh_mo_hinh` và `so_sanh_mo_hinh_nhom` do `scripts/18_so_sanh_mo_hinh_bi.py` ghi từ kết quả so sánh công bằng (`thu_nghiem_toi_uu/so_sanh_cong_bang.csv`). Biểu đồ chỉ lấy cách dùng lịch sử đã chọn (từ tuần bán đầu tiên); bảng chi tiết có cả hai cách.

```DAX
VN1 kiểm định 2022 = CALCULATE(AVERAGE(so_sanh_mo_hinh[vn1_val]), so_sanh_mo_hinh[thu_tu_lich_su] = 1)
```

```DAX
VN1 kiểm tra 2023 = CALCULATE(AVERAGE(so_sanh_mo_hinh[vn1_test]), so_sanh_mo_hinh[thu_tu_lich_su] = 1)
```

```DAX
VN1 kiểm tra theo nhóm = CALCULATE(AVERAGE(so_sanh_mo_hinh_nhom[vn1]), so_sanh_mo_hinh_nhom[lich_su] = "Từ tuần bán đầu tiên")
```

```DAX
VN1 Naive = CALCULATE([VN1 kiểm tra 2023], so_sanh_mo_hinh[ma_mo_hinh] = "naive")
```

```DAX
VN1 GBM = CALCULATE([VN1 kiểm tra 2023], so_sanh_mo_hinh[ma_mo_hinh] = "gbm")
```

```DAX
VN1 Chronos-2 = CALCULATE([VN1 kiểm tra 2023], so_sanh_mo_hinh[ma_mo_hinh] = "c2")
```

```DAX
VN1 Trộn không chia nhóm = CALCULATE([VN1 kiểm tra 2023], so_sanh_mo_hinh[ma_mo_hinh] = "tron_toan_cuc")
```

```DAX
VN1 Trộn theo nhóm = CALCULATE([VN1 kiểm tra 2023], so_sanh_mo_hinh[ma_mo_hinh] = "tron_theo_nhom")
```

## 8. Mở và kiểm tra

1. Chép cả thư mục `bi_giam_sat` vào `C:\Users\Public\Documents\UIT\UIT\DS317\VN1\`.
2. Mở `DS317_VN1_BI.pbip` bằng Power BI Desktop. Nếu dữ liệu nằm ở thư mục khác, sửa tham số `ThuMucDuLieu` (Chuyển đổi dữ liệu → Quản lý tham số), nhớ giữ dấu `\` ở cuối.
3. Bấm Làm mới. Đối chiếu: trang Giám sát CLDL, phiên bản Sạch, mọi năm: Chính xác 0,9723; trang KPI năm 2023: K1 +14,6%, K4 52,1, naive 65,4.
