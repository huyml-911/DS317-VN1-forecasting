"""Viết BT10 (Chương 10 – hồi quy và chuỗi thời gian: backtesting, MAE/WAPE/MASE/Bias, phần dư, 10 chuỗi sai nhiều nhất,
mức quan trọng đặc trưng, STL, quy đổi sang giá trị nghiệp vụ)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from docgen import Doc, pct, vn  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
O = os.path.join(ROOT, "reports", "danh_gia_mo_hinh")
CP = os.path.join(ROOT, "reports", "chi_phi")
R = json.load(open(os.path.join(O, "results.json"), encoding="utf-8"))
K = json.load(open(os.path.join(CP, "results.json"), encoding="utf-8"))
mae, mase, res, top, stl, bt = R["mae"], R["mase"], R["residuals"], R["top10"], R["stl"], R["backtest"]
fi = R["feature_importance"]
v2b, nvb = bt["Bản cuối: trộn theo nhóm"], bt["Naive (baseline)"]
ms = mase["toan_bo"]
pk, ot = res["peak_weeks"], res["other_weeks"]
cp, t4, tk, hs = K["params"], K["tong_4_quy"], K["tiet_kiem_so_voi_naive"], K["he_so_nhan"]

FEAT_VI = {"max52": "doanh thu tuần lớn nhất trong 52 tuần / mức nền", "log_scale": "mức nền của chuỗi (log)", "wh_share": "tỷ trọng của chuỗi trong doanh thu kho",
           "nz52": "tỷ lệ tuần có bán, 52 tuần", "m52": "trung bình 52 tuần / mức nền", "prod_log13": "doanh thu 13 tuần của cùng sản phẩm mọi kho (log)",
           "last": "tuần gần nhất / mức nền", "client_log13": "doanh thu 13 tuần của nhà bán hàng (log)", "lag2": "trễ 2 tuần", "nz13": "tỷ lệ tuần có bán, 13 tuần",
           "lag3": "trễ 3 tuần", "nz26": "tỷ lệ tuần có bán, 26 tuần", "prod_mom_4_13": "đà 4/13 tuần của sản phẩm", "std13": "độ lệch chuẩn 13 tuần",
           "m4": "trung bình 4 tuần / mức nền", "prod_mom_13_52": "đà 13/52 tuần của sản phẩm", "lag4": "trễ 4 tuần", "prod_share": "tỷ trọng trong doanh thu sản phẩm",
           "m26": "trung bình 26 tuần / mức nền", "prod_sibling_level": "mức bán cùng sản phẩm ở kho khác", "woy": "tuần trong năm", "h": "tầm dự báo"}

d = Doc()
d.title(f"VN1 – BT10: Bản cuối giảm sai số theo doanh thu {pct(1 - v2b['wape'] / nvb['wape'], 0)} so với naive nhưng chỉ thắng naive ở "
        f"{pct(ms['share_better_than_naive'], 0)} số chuỗi; phần dư còn dư 18% ở tuần cao điểm; quy ra tiền tiết kiệm {pct(tk['pct'], 0)}")

d.h2("Tóm tắt")
d.p(f"Backtesting trên bốn quý 2023 (mỗi quý dự báo tại đầu quý, 13 tuần) cho thấy bản cuối tốt hơn naive và hai bản trước ở mọi độ đo tính theo doanh thu: "
    f"WAPE {pct(v2b['wape'], 1)} so với {pct(nvb['wape'], 1)}, điểm VN1 {vn(v2b['vn1'] * 100, 1)} so với {vn(nvb['vn1'] * 100, 1)}. Naive ở đây là lấy doanh "
    "thu tuần gần nhất làm dự báo cho cả quý; điểm VN1 cộng sai số tuyệt đối với độ lệch về một phía, theo phần trăm doanh thu.")
d.p(f"MASE kể một chuyện khác. MASE chia sai số của từng chuỗi cho sai số của naive một bước trên lịch sử của chính chuỗi đó, nên mỗi chuỗi có một phiếu như "
    f"nhau. Theo MASE, bản cuối chỉ tốt hơn naive ở {pct(ms['share_better_than_naive'], 0)} số (chuỗi, quý); trung vị MASE {vn(ms['median'], 2)} so với "
    f"{vn(ms['median_naive'], 2)} của naive. Bản cuối thắng ở chuỗi lớn và chuỗi bán đều (smooth, erratic: thắng gần 60%), còn ở chuỗi bán thưa thì naive, "
    "vốn hay dự báo 0, lại đúng thường hơn. Vì doanh thu dồn vào chuỗi lớn, tổng sai số vẫn giảm.")
d.p(f"Phần dư chưa phải nhiễu trắng. Ở 5 tuần cao điểm 47–51, bản cuối dự báo dư {pct(pk['bias_pct'], 0)}, trong khi các tuần khác chỉ dư {pct(ot['bias_pct'], 0)}; "
    f"kiểm định Ljung–Box cho p < 0,01. Phân rã STL cho thấy mùa vụ cuối năm rất mạnh (độ mạnh {vn(stl['tong_bo_nha_ban_0']['seasonal_strength'], 2)}), nên mô "
    "hình đã học mùa vụ nhưng phóng đại nó cho năm 2023. Mười chuỗi sai nhiều nhất chiếm "
    f"{pct(top['share_total_ae_top10'], 1)} tổng sai số; bốn trong số đó thuộc nhà bán hàng mã 0, trong đó hai chuỗi có một đơn lớn mỗi quý mà mô hình không đoán được.")
d.p(f"Quy ra tiền với biên lãi 30% và chi phí giữ hàng 25% một năm, sai số của bản cuối tốn {pct(t4['v2']['ty_le_doanh_thu'], 1)} doanh thu, của naive "
    f"{pct(t4['naive']['ty_le_doanh_thu'], 1)}: tiết kiệm {pct(tk['pct'], 0)}, khoảng {vn(tk['moi_quy'] / 1e6, 1)} triệu đơn vị tiền mỗi quý.")

d.h2("1. Đặt vấn đề")
d.h3("1.1 Bối cảnh")
d.p("BT4 chấm bản cuối bằng điểm VN1. Một con số cho biết mô hình tốt hơn naive, nhưng không cho biết tốt hơn ở đâu, sai ở đâu, vì sao, và đáng bao nhiêu "
    "tiền. Chương 10 yêu cầu đánh giá bằng nhiều độ đo, backtesting, phân tích phần dư và quy đổi sang giá trị nghiệp vụ.")
d.h3("1.2 Câu hỏi của bài này")
d.p("Bản cuối hơn baseline và các bản trước bao nhiêu theo MAE, WAPE, MASE, Bias? Phần dư còn quy luật gì? Sai số tập trung ở chuỗi nào? Mô hình dựa vào "
    "thông tin gì? Xu hướng và mùa vụ của dữ liệu ra sao? Và sai số đáng bao nhiêu tiền?")

d.h2("2. Dữ liệu và tài nguyên")
d.h3("2.1 Dữ liệu")
d.p(f"Dữ liệu VN1 trên Kaggle: doanh thu theo tuần của 15.053 chuỗi, 183 tuần từ tháng 7/2020 đến đầu năm 2024. Backtesting dùng 4 mốc năm 2023, mỗi mốc "
    f"dự báo 13 tuần, mô hình huấn luyện lại tại từng mốc chỉ với dữ liệu trước mốc; bỏ ô thuộc giai đoạn số liệu phẳng, còn {vn(mae['toan_bo']['n_o'], 0)} ô "
    "chuỗi × tuần. Bốn mốc năm 2022 đã dùng để chọn mô hình ở BT4, không dùng lại ở đây. STL dùng doanh thu theo tuần của cả 183 tuần.")
d.h3("2.2 Tài nguyên")
d.p("Chạy trên CPU. Phần mức quan trọng đặc trưng dựng lại 54 đặc trưng và huấn luyện lại mô hình ở một mốc, khoảng 15 phút.")

d.h2("3. Thử nghiệm")
d.table(["Phân tích", "Cách làm"],
        [["Backtesting", "rolling-origin, cửa sổ mở rộng: tại mỗi mốc huấn luyện trên mọi tuần trước mốc, dự báo 13 tuần sau. So naive (baseline), hai bản đầu "
                         "(GBM doanh thu; mỗi nhóm tự chọn) và bản cuối (trộn theo nhóm)"],
         ["MAE, WAPE, Bias", "MAE = trung bình |dự báo − thực tế| theo tiền; WAPE = Σ|sai số| / Σ thực tế (chính là MAE% của BT4); Bias = Σ(dự báo − thực tế) / Σ thực tế"],
         ["MASE", "với mỗi (chuỗi, quý): MAE 13 tuần chia MAE của naive một bước |y_t − y_t−1| trên lịch sử trước mốc. Trung vị, trung bình có trọng số doanh thu "
                  "13 tuần trước mốc, và tỷ lệ chuỗi tốt hơn naive"],
         ["Phần dư", "phần dư = dự báo − thực tế: phân phối, theo tầm, theo mức dự báo (hiệu chuẩn), tuần cao điểm, tự tương quan trong chuỗi, Ljung–Box ở cấp tổng"],
         ["10 chuỗi sai nhiều nhất", "cộng |sai số| cả 4 quý theo chuỗi, xếp giảm dần, xem từng chuỗi"],
         ["Mức quan trọng đặc trưng", "permutation: xáo trộn một cột trên 150.000 dòng của mốc 09/10/2023, đo MAE% tăng thêm, 3 lần mỗi cột"],
         ["STL", "tách xu hướng – mùa vụ – phần dư bằng hồi quy cục bộ, bản chống ngoại lai, chu kỳ 52 tuần; độ mạnh Fs = 1 − Var(R)/Var(S + R), Ft tương tự"],
         ["Giá trị nghiệp vụ", "chi phí dư hàng và thiếu hàng ở cấp tổng quý của chuỗi; tỷ số tới hạn newsvendor; độ nhạy theo tham số"]],
        widths=[1.6, 5.0], font=8.5)

d.h2("4. Kết quả")
d.h3("4.1 Backtesting: bản cuối tốt nhất trên trung bình bốn quý; quý 4 naive có WAPE thấp hơn")
rows = []
for k, v in bt.items():
    rows.append([k, vn(v["mae"], 0), pct(v["wape"], 1), pct(v["bias"], 1, True), vn(v["mase_median"], 2), vn(v["vn1"] * 100, 1)])
d.table(["Mô hình", "MAE (tiền/ô tuần)", "WAPE", "Bias", "MASE trung vị", "Điểm VN1"], rows, widths=[2.4, 1.1, 0.8, 0.8, 1.0, 0.9])
quarters = [x["quy"] for x in v2b["theo_quy"]]
d.table(["WAPE theo quý"] + quarters,
        [[k] + [pct(x["wape"], 1) for x in v["theo_quy"]] for k, v in bt.items()], widths=[2.4] + [1.0] * 4, font=8.5)
d.p(f"Bản cuối có WAPE thấp nhất ở ba quý đầu. Quý 4 là ngoại lệ: naive đạt WAPE 55,4% so với 58,5% của bản cuối, vì bản cuối dự báo dư mùa cao điểm "
    "(mục 4.3); nhưng naive lại thiếu 19% cả quý nên điểm VN1 quý 4 của bản cuối vẫn thấp hơn (73,2 so với 74,4). Bias của các mô hình học máy dương 4–5% (dự báo hơi dư), còn naive gần 0 "
    "vì dư quý này bù thiếu quý kia khi lấy trung bình; từng quý, naive lệch tới ±19% (BT4). Riêng cột MASE trung vị thì naive thấp nhất — mục 4.2 giải thích.")
d.p(f"Theo nhóm, MAE% của bản cuối: " + "; ".join(f"{g} {pct(mae['theo_nhom'][g]['mae_pct'], 0)} (naive {pct(mae['theo_nhom'][g]['mae_pct_naive'], 0)}, "
                                                    f"{pct(mae['theo_nhom'][g]['share_actual'], 0)} doanh thu)" for g in ("smooth", "erratic", "intermittent", "lumpy", "hàng mới") if g in mae["theo_nhom"]) +
    f". Ở cấp tổng quý của từng chuỗi, con số nhà bán hàng dùng để nhập hàng, WAPE còn {pct(mae['tong_quy_moi_chuoi']['mae_pct'], 1)} (naive "
    f"{pct(mae['tong_quy_moi_chuoi']['mae_pct_naive'], 1)}).")
d.h3(f"4.2 MASE: bản cuối thắng naive ở chuỗi lớn, thua ở chuỗi bán thưa")
rows = [["Toàn bộ", vn(ms["n"], 0), vn(ms["median"], 2), vn(ms["median_naive"], 2), vn(ms["weighted"], 2), vn(ms["weighted_naive"], 2), pct(ms["share_better_than_naive"], 0)]]
for g in ("smooth", "erratic", "intermittent", "lumpy", "hàng mới"):
    x = mase["theo_nhom"][g]
    rows.append([g, vn(x["n"], 0), vn(x["median"], 2), vn(x["median_naive"], 2), vn(x["weighted"], 2), vn(x["weighted_naive"], 2), pct(x["share_better_than_naive"], 0)])
d.table(["Nhóm", "Số (chuỗi, quý)", "Trung vị", "Trung vị naive", "Có trọng số", "Có trọng số naive", "% tốt hơn naive"], rows,
        widths=[1.2, 1.1, 0.8, 0.9, 0.9, 1.1, 1.0], font=8.5)
d.p("Ba điều đọc ra từ bảng:")
d.bullets(["Ở smooth và erratic, bản cuối tốt hơn naive ở gần 60% số chuỗi và MASE có trọng số thấp hơn rõ. Đây là 71% doanh thu.",
           "Ở intermittent, lumpy và hàng mới, naive thắng trên đa số chuỗi. Chuỗi bán thưa thường có tuần gần nhất bằng 0, nên naive dự báo 0 cả quý; với chuỗi "
           "cả quý chỉ bán vài tuần lẻ tẻ, sai số đó nhỏ hơn sai số của một dự báo trải đều. Bản cuối trải đều để giữ đúng tổng quý, điều mà điểm VN1 thưởng "
           "nhưng MASE tính theo từng tuần thì phạt.",
           "MASE có trọng số lớn hơn 1 ở mọi nhóm: so với việc lấy tuần trước dự báo tuần sau (một bước), dự báo xa 13 tuần đương nhiên khó hơn. MASE vì vậy "
           "dùng để so các mô hình với nhau, không phải để so với ngưỡng 1."])
d.p("Chuỗi ngừng bán (dự báo 0, gần như luôn đúng) có MASE trung vị 0 và không đưa vào bảng. Kết luận cho bước sau: với chuỗi bán thưa, nên thử dự báo "
    "phân phối hoặc xác suất có bán (BT7) thay cho một con số trải đều.")
d.image(os.path.join(O, "fig01_mase_va_tam.png"), 6.5, "Hình 1. MASE theo nhóm (cắt ở 5) và sai số theo tầm dự báo")

d.h3(f"4.3 Phần dư: dự báo dư {pct(pk['bias_pct'], 0)} ở tuần cao điểm, còn tự tương quan")
q = res["quantiles"]
d.p(f"Phần dư phân phối lệch và đuôi dài: trung vị {vn(q['0.5'], 2)}, phân vị 5 và 95 là {vn(q['0.05'], 0)} và {vn(q['0.95'], 0)}, phân vị 1 và 99 là "
    f"{vn(q['0.01'], 0)} và {vn(q['0.99'], 0)}. 1% số ô sai nhiều nhất chiếm {pct(res['share_abs_err_top1pct_cells'], 0)} tổng |sai số|. "
    f"{pct(res['share_e_zero'], 0)} số ô có phần dư đúng bằng 0, phần lớn là chuỗi dự báo 0 và thật sự không bán.")
bh = res["by_horizon"]
d.table(["Tầm (tuần)"] + [str(h) for h in bh], [["MAE%"] + [vn(v["mae_pct"] * 100, 0) for v in bh.values()], ["Bias%"] + [vn(v["bias_pct"] * 100, 0) for v in bh.values()]], font=7.5)
d.p("Sai số tăng theo tầm, từ khoảng 40–45% ở các tuần đầu lên 55–60% ở cuối quý. Bias% dương ở hầu hết các tầm và lớn nhất ở tầm 10–13, đúng lúc các tuần "
    "cao điểm rơi vào cuối quý 4.")
d.table(["", "Tuần 47–51", "Các tuần còn lại"],
        [["% doanh thu thực tế", pct(pk["share_actual"], 0), pct(1 - pk["share_actual"], 0)], ["MAE%", pct(pk["mae_pct"], 0), pct(ot["mae_pct"], 0)],
         ["Bias%", pct(pk["bias_pct"], 1, True), pct(ot["bias_pct"], 1, True)]], widths=[2, 1.5, 1.5])
lb = res["total_level"]["ljung_box"]
d.p(f"Ở 5 tuần cao điểm, bản cuối dư {pct(pk['bias_pct'], 0)}: mô hình học mùa vụ từ 2021–2022, khi tuần Black Friday tăng 75–90% so với bốn tuần trước, trong "
    f"khi năm 2023 chỉ tăng 67% (BT3). Tương quan giữa Bias% tổng từng tuần và thành phần mùa vụ của STL là {vn(stl['corr_weekly_bias_vs_seasonal'], 2)}: mùa vụ "
    "càng cao, dự báo càng dư. Tức mô hình không bỏ sót mùa vụ mà phóng đại nó.")
d.p(f"Tự tương quan: trong cùng một chuỗi, phần dư hai tuần liền nhau tương quan {vn(res['within_series_lag1_corr'], 2)}. Ở cấp tổng, Ljung–Box cho Q = "
    f"{vn(lb['1']['Q'], 1)} (p = {vn(lb['1']['p'], 4)}) ở độ trễ 1 và Q = {vn(lb['13']['Q'], 1)} (p = {vn(lb['13']['p'], 4)}) ở độ trễ 13. p dưới 0,05 nghĩa là phần dư "
    "chưa phải nhiễu trắng: còn cấu trúc theo thời gian mà mô hình bỏ sót, cụ thể là mức lệch kéo dài nhiều tuần liền (sai mức nền của quý) và đỉnh cuối năm.")
cal = res["calibration_deciles"]
d.p(f"Hiệu chuẩn: ở 10% số ô có dự báo cao nhất, dự báo trung bình {vn(cal[-1]['mean_forecast'], 0)} so với thực tế {vn(cal[-1]['mean_actual'], 0)} (dư 8%); ở các "
    f"ô dự báo bằng 0, thực tế trung bình vẫn là {vn(cal[0]['mean_actual'], 0)}, tức có một phần nhỏ doanh thu rơi vào chuỗi bị coi là không bán.")
d.image(os.path.join(O, "fig02_phan_du.png"), 6.6, "Hình 2. Hiệu chuẩn; Bias% của tổng từng tuần 2023; tự tương quan phần dư cấp tổng")
sel = res["by_seller_top"]
d.p("Theo nhà bán hàng, năm nhà đóng góp nhiều sai số nhất: " + "; ".join(f"mã {s['client']}: {pct(s['share_ae'], 0)} sai số, {pct(s['share_actual'], 0)} doanh thu, Bias "
                                                                       f"{pct(s['bias_pct'], 0, True)}" for s in sel) +
    ". Nhà bán hàng mã 8 đáng chú ý: 8% doanh thu nhưng 14% sai số, và bị dự báo dư 21%.")

d.h3(f"4.4 Mười chuỗi sai nhiều nhất chiếm {pct(top['share_total_ae_top10'], 1)} tổng sai số")
rows = []
for s in top["series"]:
    rows.append([s["unique_id"], " → ".join(dict.fromkeys(s["groups"])), pct(s["share_total_ae"], 2), vn(s["actual_2023"] / 1e6, 2), vn(s["forecast_2023"] / 1e6, 2),
                 pct(s["bias_pct"], 0, True), pct(s["mae_pct"], 0), pct(s["naive_mae_pct"], 0), str(s["weeks_history_before_2023"])])
d.table(["Chuỗi", "Nhóm qua 4 quý", "% tổng sai số", "Thực tế 2023 (triệu)", "Dự báo 2023 (triệu)", "Bias", "MAE%", "MAE% naive", "Tuần lịch sử trước 2023"], rows,
        widths=[1.0, 1.6, 0.6, 0.8, 0.8, 0.55, 0.55, 0.6, 0.7], font=7.5)
d.p(f"Mười chuỗi này tạo {pct(top['share_total_actual_top10'], 1)} doanh thu và {pct(top['share_total_ae_top10'], 1)} sai số. Xem từng chuỗi (Hình 3), lỗi rơi vào ba kiểu:")
d.bullets(["Đơn lớn định kỳ ở nhà bán hàng mã 0 (0_3_1154, 0_3_12086): mỗi quý có đúng một tuần vọt lên gấp khoảng 10 lần mức thường, có thể là một đơn "
           "sỉ theo quý. Mô hình không đoán được tuần nào có đỉnh nên dự báo trải đều và thiếu 19–25% cả năm; 0_3_1154 một mình chiếm 2,9% tổng sai số. Hai "
           "chuỗi 0_242_* cùng nhà bán hàng dao động mạnh, bị dự báo dư 30–50%. Cả bốn chỉ có 19 tuần lịch sử dùng được trước 2023 vì vừa ra khỏi giai đoạn "
           "số liệu phẳng.",
           "Sai mức nền theo từng quý ở chuỗi lớn bán đều (18_177_3443, 41_228_2866, 38_63_12903): dự báo theo đúng hình dạng nhưng lệch mức 15–50% ở một hai quý. "
           "18_177_3443 sụt từ khoảng 0,9 triệu mỗi quý xuống 0,1 triệu ở quý 4 nhưng được dự báo tăng lên 1,6 triệu — đúng kiểu dư ở mùa cao điểm của mục 4.3.",
           "Hàng mới tăng tốc (38_63_7889 chưa ra mắt ở mốc đầu, quý 3–4 bán 1,2 triệu mỗi quý) và chuỗi erratic sụp đột ngột (18_177_4928 từ 0,8 triệu xuống 12 "
           "nghìn): không có tín hiệu nào trong lịch sử báo trước."])
d.p("Năm trong mười chuỗi có MAE% của bản cuối cao hơn naive. Gợi ý cho vận hành: mỗi quý đưa danh sách 10–20 chuỗi lớn nhất có lịch sử ngắn hoặc vừa đổi nhóm "
    "cho người xem tay trước khi chốt số nhập hàng.")
d.image(os.path.join(O, "fig03_top10_chuoi.png"), 6.6, "Hình 3. Mười chuỗi sai nhiều nhất: thực tế (đen), bản cuối (đỏ), naive (xanh, chấm); vạch xám là đầu 2023")

imp = fi["importance"]
neg = [k for k, v in imp.items() if v["mean"] <= 0]
d.h3("4.5 Mức quan trọng đặc trưng: mô hình dựa vào mức bán của chuỗi trong năm và quy mô so với kho")
rows = [[k, FEAT_VI.get(k, ""), vn(v["mean"] * 100, 2), vn(v["std"] * 100, 2)] for k, v in list(imp.items())[:15]]
d.table(["Đặc trưng", "Ý nghĩa", "MAE% tăng thêm (điểm %)", "Độ lệch chuẩn"], rows, widths=[1.5, 3.0, 1.3, 0.9], font=8.5)
d.p(f"MAE% gốc của mô hình trung bình ở mốc này là {pct(fi['base_mae_pct'], 1)} trên {vn(fi['n_rows'], 0)} dòng (mô hình chưa trộn với naive, TSB). Xáo trộn đặc "
    "trưng nào làm MAE% tăng nhiều thì đặc trưng đó quan trọng. Ba nhóm thông tin dẫn đầu: (1) mức bán trong năm của chính chuỗi (đỉnh 52 tuần, trung bình 52 "
    "tuần, tỷ lệ tuần có bán), (2) quy mô chuỗi và vị trí của nó trong kho, trong sản phẩm, trong nhà bán hàng, (3) các tuần gần nhất. Lịch (tuần trong năm, hệ "
    f"số mùa vụ) không nằm trong top 15, vì mùa vụ đã được mô hình học qua tương tác với mức nền. {len(neg)} trong {fi['n_features']} đặc trưng không làm MAE% "
    "tăng khi bị xáo trộn: mô hình gần như không cần chúng, ứng viên để bỏ ở phiên bản sau.")
d.image(os.path.join(O, "fig06_muc_quan_trong.png"), 5.2, "Hình 4. 20 đặc trưng quan trọng nhất (permutation, mốc 09/10/2023)")

st0 = stl["tong_bo_nha_ban_0"]
d.h3(f"4.6 Phân rã xu hướng – mùa vụ: tổng doanh thu tăng gấp đôi trong hai năm và có mùa vụ cuối năm rất mạnh")
rows = []
for k_, nm in (("tong_bo_nha_ban_0", "Tổng, bỏ nhà bán hàng 0"), ("tong_ca_nha_ban_0", "Tổng, giữ nhà bán hàng 0"), ("smooth", "smooth"), ("erratic", "erratic"),
               ("intermittent", "intermittent"), ("lumpy", "lumpy")):
    s = stl[k_]
    rows.append([nm, vn(s["seasonal_strength"], 2), vn(s["trend_strength"], 2), pct(s["trend_change_pct"], 0, True), ", ".join(map(str, s["peak_woy"][:4])),
                 pct(s["peak_seasonal_vs_trend"], 0)])
d.table(["Chuỗi tổng", "Độ mạnh mùa vụ Fs", "Độ mạnh xu hướng Ft", "Xu hướng giữa 2021 → giữa 2023", "Tuần mùa vụ cao nhất", "Đỉnh mùa vụ / xu hướng"], rows,
        widths=[1.7, 0.9, 0.9, 1.2, 1.1, 1.1], font=8.5)
d.p("Fs và Ft đi từ 0 đến 1; trên 0,6 là mạnh. Nhóm kiểu bán lấy theo nhãn tại mốc 09/01/2023, tính trên tổng doanh thu của nhóm; bỏ nhà bán hàng mã 0 vì số liệu "
    "phẳng của nhà này xóa dấu vết mùa vụ (Fs giảm từ 0,83 xuống 0,82 và đỉnh mùa vụ so với xu hướng giảm từ 103% xuống 64% khi giữ lại).")
d.bullets(["Xu hướng tổng tăng 105% trong hai năm, nhưng BT3 đã cho thấy mức tăng đến từ sản phẩm mới; từng chuỗi cũ đang giảm.",
           "Mùa vụ dồn vào tuần 47–50 (Black Friday đến giữa tháng 12). Ở đỉnh, thành phần mùa vụ bằng khoảng 100% xu hướng, tức doanh thu tuần cao điểm gấp đôi mức thường.",
           "Mùa vụ mạnh nhất ở erratic (Fs 0,85, đỉnh gấp 2 lần xu hướng) và lumpy (Fs 0,74, đỉnh gần 3 lần); yếu ở smooth (0,26) và intermittent (0,38). Đây chính là "
           "\"dao động\" của nhóm erratic và lumpy: phần lớn là mùa cuối năm, khớp với cụm mùa vụ của BT5."])
d.image(os.path.join(O, "fig04_stl_tong.png"), 6.2, "Hình 5. STL doanh thu tổng, bỏ nhà bán hàng 0")
d.image(os.path.join(O, "fig05_stl_theo_nhom.png"), 6.2, "Hình 6. Thành phần mùa vụ theo kiểu bán, theo phần trăm của xu hướng")

d.h3(f"4.7 Quy đổi sang giá trị nghiệp vụ: bản cuối tiết kiệm {pct(tk['pct'], 0)} chi phí sai số so với naive")
d.p("Nhà bán hàng nhập hàng cho cả quý theo tổng dự báo 13 tuần của từng chuỗi. Dự báo dư thì hàng tồn cuối quý; dự báo thiếu thì hết hàng, mất lãi gộp.")
d.bullets([f"Chi phí của 1 đơn vị doanh thu dư: c_o = tỷ lệ giá vốn × (giữ hàng một quý + rủi ro giảm giá) = 0,7 × (6,25% + 5%) = {pct(cp['c_du'], 1)}.",
           f"Chi phí của 1 đơn vị doanh thu thiếu: c_u = biên lãi gộp = {pct(cp['c_thieu'], 0)}.",
           f"Tỷ số tới hạn newsvendor q* = c_u / (c_u + c_o) = {pct(cp['ty_so_toi_han'], 0)}: lượng nhập rẻ nhất là phân vị 79% của nhu cầu, cao hơn trung vị.",
           "Ở cấp tổng quý của chuỗi, dư = (MAE + Bias)/2, thiếu = (MAE − Bias)/2, nên chi phí = MAE·(c_u + c_o)/2 − Bias·(c_u − c_o)/2: mỗi điểm sai số tuyệt đối "
           "làm tốn thêm, còn dư một chút lại rẻ hơn thiếu."])
rows = []
for k, nm in (("v2", "Bản cuối"), ("v1", "Bản đầu"), ("naive", "Naive")):
    c = t4[k]
    rows.append([nm, vn(c["du"] / 1e6, 1), vn(c["thieu"] / 1e6, 1), vn(c["chi_phi_du"] / 1e6, 2), vn(c["chi_phi_thieu"] / 1e6, 2), vn(c["tong"] / 1e6, 2), pct(c["ty_le_doanh_thu"], 1)])
d.table(["Cách dự báo", "Tổng dư (triệu)", "Tổng thiếu (triệu)", "Chi phí giữ hàng", "Lãi gộp mất", "Tổng chi phí", "% doanh thu"], rows,
        widths=[1.3, 1.0, 1.0, 1.0, 1.0, 1.0, 0.8], font=8.5)
cf = K["cong_thuc_vn1"]
d.p(f"Doanh thu thực tế bốn quý 2023 là {vn(K['doanh_thu_thuc_te_4_quy'] / 1e6, 0)} triệu đơn vị tiền. Phần lớn chi phí đến từ thiếu hàng, vì mỗi đơn vị thiếu đắt gần "
    f"gấp bốn đơn vị dư. Kiểm tra công thức: WAPE cấp quý {pct(cf['mae_quy'], 1)}, Bias {pct(cf['bias_quy'], 1, True)}, chi phí theo công thức "
    f"{vn(cf['chi_phi_theo_cong_thuc'] / 1e6, 2)} triệu, khớp cách tính trực tiếp. Với quy mô này, mỗi điểm WAPE ở cấp quý đáng khoảng "
    f"{vn(cf['tien_moi_1_diem_mae'] / 1e3, 0)} nghìn đơn vị tiền mỗi quý. Nếu nhập hằng tuần theo dự báo từng tuần, chi phí tăng lên "
    f"{pct(K['neu_nhap_hang_tuan']['ty_le_doanh_thu'], 1)} doanh thu, nên nhóm khuyên dùng tổng quý cho quyết định nhập hàng.")
d.image(os.path.join(CP, "fig01_chi_phi.png"), 6.6, "Hình 7. Trái: chi phí sai số theo quý. Phải: chi phí khi nhân dự báo với một hệ số")
d.p(f"Độ nhạy: thử 27 tổ hợp biên lãi (15/30/45%), chi phí giữ hàng (15/25/35% một năm) và rủi ro tồn (0/5/15%); bản cuối luôn rẻ hơn naive "
    f"{pct(K['do_nhay_tom_tat']['tiet_kiem_min'], 0)}–{pct(K['do_nhay_tom_tat']['tiet_kiem_max'], 0)}.")
d.p(f"Theo newsvendor, nên nhập cao hơn dự báo trung bình. Chọn hệ số nhân trên hai quý đầu 2023 được k = {vn(hs['k_chon_tren_Q1_Q2'], 2)}; áp cho hai quý sau, chi phí "
    f"giảm từ {pct(hs['Q3_Q4_k1'], 2)} xuống {pct(hs['Q3_Q4_k_star'], 2)} doanh thu, nhưng điểm VN1 tăng từ {vn(hs['vn1_Q3_Q4_k1'] * 100, 1)} lên "
    f"{vn(hs['vn1_Q3_Q4_k_star'] * 100, 1)}. Hai mục tiêu kéo về hai phía: điểm VN1 phạt mọi độ lệch như nhau, còn chi phí thật phạt thiếu nặng hơn dư. Bảng điều "
    "khiển nên hiện cả hai: dự báo trung bình để chấm mô hình, con số đã nhân hệ số để đặt hàng.")

d.h3("4.8 Kế hoạch giám sát")
d.p("Theo mẫu của Chương 10 (chi tiết và chạy thử ở BT7, mục 5):")
d.table(["Chỉ số", "Ngưỡng", "Tần suất", "Hành động"],
        [["Bias% cộng dồn theo nhóm kiểu bán", "|Bias%| > 5% hai tuần liền", "tuần", "hiệu chỉnh nhanh phần còn lại của quý (hệ số 0,7–1,3)"],
         ["WAPE, điểm VN1 của quý", "cao hơn naive", "quý", "huấn luyện lại ngoài lịch, xem lại đặc trưng"],
         ["Bias% ở tuần 47–51", "> 10%", "trong mùa cao điểm", "giảm hệ số mùa vụ, dùng mùa vụ của năm gần nhất"],
         ["MASE trung vị theo nhóm", "tăng > 0,1 so với quý trước", "quý", "xem lại tỷ lệ trộn của nhóm"],
         ["PSI doanh thu và đặc trưng chính", "> 0,25", "quý", "làm mới cửa sổ huấn luyện"],
         ["Điểm chất lượng dữ liệu", "< 0,95", "tuần", "chặn lô dự báo, kiểm tra nguồn"],
         ["Chi phí sai số quy ra tiền", "cao hơn quý trước 20%", "quý", "báo nhà bán hàng, rà 20 chuỗi tốn nhất"]],
        widths=[2.0, 1.4, 1.0, 2.4], font=8.5)
d.p("Huấn luyện lại theo lịch đầu mỗi quý, theo kích hoạt khi một ngưỡng trên bị vượt; mô hình mới chỉ thay mô hình đang chạy khi tốt hơn trên 4 quý gần nhất.")

d.h3("4.9 Tổng kết")
d.p(f"**Kết luận.** Qua backtesting bốn quý 2023, bản cuối tốt nhất theo MAE, WAPE và điểm VN1 trên trung bình (riêng quý 4 naive có WAPE thấp hơn), và rẻ hơn naive {pct(tk['pct'], 0)} khi quy ra tiền. Lợi thế "
    f"nằm ở chuỗi lớn và chuỗi bán đều; theo MASE, naive vẫn thắng trên đa số chuỗi bán thưa. Phần dư còn hai cấu trúc chưa xử lý: dư {pct(pk['bias_pct'], 0)} ở tuần "
    "cao điểm (mô hình phóng đại mùa vụ năm trước) và mức lệch kéo dài trong quý. Sai số tập trung: mười chuỗi chiếm gần 10%.")
d.p("**Giới hạn.** Chi phí dựa trên giả định về biên lãi và chi phí kho. Mức quan trọng đặc trưng đo ở một mốc, cho mô hình trung bình, chưa cho bản trộn. "
    "STL giả định chu kỳ đúng 52 tuần, trong khi Black Friday xê dịch trong khoảng một tuần giữa các năm. Chưa có khoảng dự báo nên chưa đo được độ phủ và "
    "chưa dùng được dự báo phân vị cho newsvendor.")
d.p("**Việc tiếp theo.**")
d.bullets(["Giảm hệ số mùa vụ của tuần cao điểm (ví dụ lấy trung bình có trọng số nghiêng về năm gần nhất), đo lại Bias% tuần 47–51.",
           "Dự báo phân vị (hàm mất mát pinball) ở q = 0,79 cho quyết định nhập hàng, thay cho nhân hệ số.",
           "Với chuỗi bán thưa, dùng xác suất có bán của BT7 nhân với lượng bán khi có bán, rồi đo lại MASE."])
print(d.save("VN1 – BT10 Bản cuối giảm sai số theo doanh thu nhưng chỉ thắng naive ở một phần ba số chuỗi; quy ra tiền tiết kiệm gần 30%.docx"))
