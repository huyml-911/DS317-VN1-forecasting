"""Viết BT7 (Chương 7 – hệ thống phân loại; kèm hạng mục 7: kiến trúc, lược đồ hình sao, KPI, vòng giám sát – huấn luyện lại)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from docgen import Doc, pct, vn  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PL = os.path.join(ROOT, "reports", "phan_loai")
G = os.path.join(ROOT, "reports", "giam_sat")
C = json.load(open(os.path.join(PL, "results.json"), encoding="utf-8"))
M = json.load(open(os.path.join(G, "results.json"), encoding="utf-8"))
V2 = json.load(open(os.path.join(ROOT, "reports", "forecast_v2", "results.json"), encoding="utf-8"))

T = C["bang_do_do_test"]
best = C["mo_hinh_tot_nhat"]
bb = T[best]
bl = T["Baseline: ngừng bán ≥ 13 tuần"]
ng = C["nguong"]
b4 = C["bon_lop"]
log, qs, psi = M["alert_log"], M["quarters"], M["psi"]
GVI = {"smooth": "smooth", "erratic": "erratic", "intermittent": "intermittent", "lumpy": "lumpy", "new": "hàng mới"}
v2_score = V2["test"]["v2_tron_theo_nhom"]["toan_bo"]["diem_vn1"] * 100
FEAT_VI = {"age": "tuổi chuỗi (tuần)", "zero_run": "số tuần ngừng bán gần nhất", "nz4": "số tuần có bán trong 4 tuần", "nz13": "số tuần có bán trong 13 tuần",
           "nz52": "số tuần có bán trong 52 tuần", "log_last": "doanh thu tuần gần nhất (log)", "log_m4": "trung bình 4 tuần (log)", "log_m13": "trung bình 13 tuần (log)",
           "log_m52": "trung bình 52 tuần (log)", "ratio_13_52": "trung bình 13 tuần / 52 tuần", "log_max13": "lớn nhất 13 tuần (log)", "adi": "ADI", "cv2": "CV²",
           "price_rel": "giá so với trung vị 52 tuần", "q4_share": "tỷ trọng quý 4", "q_next": "quý sắp dự báo", "seller0": "nhà bán hàng mã 0",
           "log_client_size": "quy mô nhà bán hàng (log)"}

d = Doc()
d.title(f"VN1 – BT7: Phân loại chuỗi sẽ không bán quý tới đạt PR-AUC {vn(bb['pr_auc'], 2)}, F1 {vn(bb['f1'], 2)}, hơn luật đơn giản; "
        "kèm kiến trúc triển khai và vòng giám sát – huấn luyện lại")

d.h2("Tóm tắt")
d.p(f"Trước mỗi quý, nhà bán hàng cần biết sản phẩm nào sẽ không bán được gì trong 13 tuần tới để khỏi nhập hàng. Đây là bài toán phân loại nhị phân, "
    f"lớp dương là \"quý tới không bán\", chiếm {pct(C['ty_le_lop_duong']['test'], 0)} số (chuỗi, quý) năm 2023. Nhóm so một luật đơn giản (ngừng bán từ "
    f"13 tuần thì đoán không bán) với bốn mô hình. Rừng ngẫu nhiên tốt nhất: PR-AUC {vn(bb['pr_auc'], 3)}, ROC-AUC {vn(bb['roc_auc'], 3)}, F1 {vn(bb['f1'], 3)} "
    f"so với F1 {vn(bl['f1'], 3)} của luật. Khi quy ra tiền, mô hình giảm chi phí sai lầm {pct(1 - bb['chi_phi'] / bl['chi_phi'], 0)} so với luật.")
d.p(f"Bản 4 lớp (không bán, giảm từ 50%, ổn định, tăng từ 50%) khó hơn nhiều: Macro-F1 {vn(b4['HistGradientBoosting']['macro_f1'], 2)}. Mô hình nhận ra "
    "chuỗi không bán khá tốt nhưng hay nhầm giữa giảm, ổn định và tăng, đúng như BT4 đã thấy: mức bán một quý sau rất khó đoán.")
d.p(f"Bài cũng hoàn thành hạng mục 7 cho cả hệ thống: kiến trúc triển khai, kho dữ liệu theo lược đồ hình sao, bộ KPI, kế hoạch giám sát theo mẫu của "
    f"Chương 7 và vòng giám sát – huấn luyện lại. Chạy thử vòng này trên bốn quý 2023 với mô hình dự báo doanh thu, bước hiệu chỉnh nhanh khi một nhóm lệch "
    f"quá 5% đổi điểm VN1 trung bình từ {vn(M['vn1_mean_truoc'] * 100, 1)} xuống {vn(M['vn1_mean_sau'] * 100, 1)}.")
d.p("Giới hạn: ngưỡng tối ưu theo chi phí chọn trên một mốc xác thực không mang sang năm sau được; chi phí sai lầm dựa trên giả định về biên lãi và "
    "chi phí kho.")

d.h2("1. Đặt vấn đề")
d.h3("1.1 Bối cảnh")
d.p("Nhóm dự báo doanh thu từng tuần của quý tới cho 15.053 chuỗi sản phẩm. BT9 cho thấy chuỗi ngừng bán lâu thì quý sau gần như chắc không bán. Câu hỏi "
    "\"có nhập hàng cho sản phẩm này quý tới không\" đáng tách thành một bài phân loại riêng, vì nhà bán hàng ra quyết định có hoặc không trước khi quyết "
    "định bao nhiêu. Kết quả phân loại cũng dùng được để đặt dự báo doanh thu bằng 0 cho chuỗi gần như chắc chắn không bán.")
d.h3("1.2 Câu hỏi của bài này")
d.p("Dữ liệu có phân biệt được chuỗi sẽ không bán quý tới không, tốt hơn luật đơn giản bao nhiêu, sai ở đâu, nên đặt ngưỡng nào theo chi phí? "
    "Và khi đưa vào dùng thì kiến trúc, KPI, giám sát và huấn luyện lại ra sao?")

d.h2("2. Dữ liệu và tài nguyên")
d.h3("2.1 Mẫu và nhãn")
d.p("Mỗi mẫu là một chuỗi tại một mốc dự báo (đầu quý). Đặc trưng chỉ tính từ các tuần trước mốc; nhãn đo trên 13 tuần sau mốc. Chia theo thời gian, "
    "không xáo trộn, để không có mẫu nào nhìn thấy tương lai:")
n = C["n"]
d.table(["Tập", "Mốc (tuần đầu của quý dự báo)", "Số mẫu", "% lớp dương"],
        [["Huấn luyện", "6 mốc, cách nhau một quý, từ 12/04/2021 đến 11/07/2022", vn(n["train"], 0), pct(C["ty_le_lop_duong"]["train"], 1)],
         ["Xác thực", "10/10/2022 (chọn siêu tham số, ngưỡng)", vn(n["val"], 0), pct(C["ty_le_lop_duong"]["val"], 1)],
         ["Kiểm tra", "4 mốc năm 2023, chấm một lần", vn(n["test"], 0), pct(C["ty_le_lop_duong"]["test"], 1)]],
        widths=[1.1, 3.2, 1, 1])
d.p("Nhãn nhị phân: 1 nếu doanh thu 13 tuần sau mốc bằng 0. Nhãn 4 lớp: không bán; giảm từ 50% (còn bán nhưng doanh thu quý tới ≤ 0,5 lần 13 tuần trước mốc); "
    "tăng từ 50% (≥ 1,5 lần, hoặc trước đó không bán mà nay có bán); ổn định (còn lại).")
d.h3("2.2 Đặc trưng")
d.p("18 đặc trưng, đều tính từ dữ liệu trước mốc: " + ", ".join(FEAT_VI[k] for k in FEAT_VI) + ". Không dùng ô giá trống (BT2 đã cho thấy nó làm lộ đáp án).")
d.h3("2.3 Tài nguyên")
d.p("Toàn bộ chạy trên CPU, dưới 10 phút gồm cả tinh chỉnh.")

d.h2("3. Thử nghiệm")
d.h3("3.1 Lớp dương, độ đo chính, ngưỡng chấp nhận")
d.p("Lớp dương là \"quý tới không bán\", vì đây là điều nhà bán hàng cần phát hiện để hành động (không nhập). Lớp này chiếm khoảng một phần tư, nên "
    "Accuracy dễ gây hiểu lầm: luôn đoán \"có bán\" đã đúng 72%. Độ đo chính là PR-AUC (diện tích dưới đường Precision–Recall), độ đo phụ là F1, MCC, κ "
    "và chi phí quy ra tiền. Ngưỡng chấp nhận đặt trước: F1 cao hơn luật đơn giản, PR-AUC từ 0,8, và F1 giữa bốn quý không lệch nhau quá 0,03.")
d.h3("3.2 Chi phí sai lầm")
d.bullets(["Dương giả (đoán không bán, thực tế có bán): không nhập hàng, mất lãi gộp trên doanh thu quý tới. Chi phí = 30% × doanh thu thật của quý.",
           "Âm giả (đoán có bán, thực tế không bán): vẫn nhập hàng theo mức bán thường (13 × doanh thu tuần trung bình của lịch sử) rồi hàng nằm kho cả quý. "
           "Chi phí = giá vốn 70% × (giữ hàng 6,25% một quý + 25% rủi ro phải thanh lý) ≈ 21,9% giá trị hàng nhập.",
           "Biên lãi, chi phí kho và rủi ro thanh lý là giả định; dữ liệu không có giá vốn và đơn vị tiền."])
d.h3("3.3 Mô hình theo năm tiêu chí")
d.table(["Mô hình", "Loại", "Ý tưởng", "Ưu", "Nhược"],
        [["Baseline: ngừng bán ≥ 13 tuần", "luật", "dùng đúng luật mạnh của BT9", "giải thích được ngay, không cần huấn luyện", "một ngưỡng cứng, bỏ qua mọi thông tin khác"],
         ["Hồi quy logistic", "tuyến tính", "log-odds là tổng có trọng số của đặc trưng", "nhanh, ổn định, đọc được hệ số", "không bắt được tương tác, quan hệ phi tuyến"],
         ["Cây quyết định", "cây", "chia đệ quy theo câu hỏi giảm mạnh nhất độ hỗn tạp", "đọc được như luật", "dễ quá khớp, kém ổn định"],
         ["Rừng ngẫu nhiên", "tổ hợp bagging", "trung bình nhiều cây học trên mẫu và đặc trưng ngẫu nhiên", "ít quá khớp, ít phải chỉnh", "nặng hơn, khó giải thích từng dự đoán"],
         ["HistGradientBoosting", "tổ hợp boosting", "cây sau học phần sai của các cây trước", "thường mạnh nhất trên dữ liệu bảng", "nhiều siêu tham số"]],
        widths=[1.5, 0.9, 1.7, 1.5, 1.6], font=8)
tc = C["tinh_chinh"]
d.p("Tinh chỉnh trên mốc xác thực theo PR-AUC, rồi huấn luyện lại trên huấn luyện + xác thực trước khi chấm kiểm tra. Lựa chọn: " +
    "; ".join(f"{k}: {', '.join(f'{a} = {b}' for a, b in v['chon'].items())}" for k, v in tc.items()) +
    ". Mọi mô hình dùng trọng số lớp cân bằng để bù mất cân bằng.")
d.h3("3.4 Bản 4 lớp")
d.p("Dùng hồi quy logistic và HistGradientBoosting đa lớp, so với baseline \"ngừng bán từ 13 tuần thì không bán, còn lại ổn định\". Độ đo: Macro-F1 "
    "(trung bình F1 của 4 lớp, mỗi lớp nặng như nhau), Balanced Accuracy, MCC, κ.")

d.h2("4. Kết quả")
d.h3(f"4.1 Cả bốn mô hình hơn luật; rừng ngẫu nhiên tốt nhất với PR-AUC {vn(bb['pr_auc'], 3)}")
rows = []
for k, v in T.items():
    rows.append([k, vn(v["accuracy"], 3), vn(v["balanced_acc"], 3), vn(v["precision"], 3), vn(v["recall"], 3), vn(v["f1"], 3),
                 vn(v["roc_auc"], 3) if v["roc_auc"] else "–", vn(v["pr_auc"], 3) if v["pr_auc"] else "–", vn(v["mcc"], 3), vn(v["kappa"], 3),
                 vn(v["chi_phi"] / 1e6, 2)])
d.table(["Mô hình (ngưỡng 0,5)", "Acc", "Bal. Acc", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "MCC", "κ", "Chi phí (triệu)"], rows,
        widths=[1.9, 0.5, 0.55, 0.6, 0.55, 0.5, 0.6, 0.6, 0.5, 0.5, 0.7], font=7.5)
d.p(f"Luật đơn giản đã mạnh: Accuracy {vn(bl['accuracy'], 3)}, F1 {vn(bl['f1'], 3)}, Precision cao ({vn(bl['precision'], 2)}) nhưng Recall chỉ {vn(bl['recall'], 2)}, vì "
    "nó bỏ sót mọi chuỗi vừa mới ngừng. Các mô hình đổi lại: Recall gần 0,9, Precision thấp hơn. Rừng ngẫu nhiên có F1, MCC, κ và PR-AUC cao nhất. "
    f"Accuracy của luật cao hơn hồi quy logistic, nhưng chi phí của luật vẫn cao hơn rừng ngẫu nhiên {pct(bl['chi_phi'] / bb['chi_phi'] - 1, 0)}: hai lỗi không đắt như nhau, "
    "và Accuracy không thấy điều đó. Tổng doanh thu quý tới của các mẫu kiểm tra là " + vn(ng["doanh_thu_quy_toi_test"] / 1e6, 0) + " triệu đơn vị tiền.")
od = C["on_dinh_theo_quy"][best]
f1s = [v["f1"] for v in od.values()]
d.p(f"Độ ổn định: F1 của {best.lower()} qua bốn quý là " + ", ".join(vn(x, 3) for x in f1s) + f", chênh {vn(max(f1s) - min(f1s), 3)} — đạt ngưỡng 0,03. "
    "Mô hình đạt cả ba ngưỡng chấp nhận.")
d.image(os.path.join(PL, "fig01_roc_pr.png"), 6.4, "Hình 1. ROC và Precision–Recall trên 4 quý 2023; ngôi sao là luật đơn giản; đường chấm là mức đoán bừa")
d.p("Bốn đường ROC gần như trùng nhau: phần khó phân biệt là như nhau với mọi mô hình. Trên đường Precision–Recall, luật nằm dưới đường của các mô hình, "
    "tức ở cùng Recall, mô hình cho Precision cao hơn.")
d.h3("4.2 Ngưỡng: 0,5 rẻ hơn ngưỡng chọn theo chi phí trên một mốc")
d.table(["Ngưỡng", "Cách chọn", "Precision", "Recall", "F1", "MCC", "Chi phí (triệu)"],
        [[vn(ng[k]["nguong"], 2), lab, vn(ng[k]["precision"], 3), vn(ng[k]["recall"], 3), vn(ng[k]["f1"], 3), vn(ng[k]["mcc"], 3), vn(ng[k]["chi_phi"] / 1e6, 2)]
         for k, lab in (("test_0.5", "mặc định"), ("test_f1", "F1 cao nhất trên mốc xác thực"), ("test_chi_phi", "chi phí thấp nhất trên mốc xác thực"))],
        widths=[0.7, 2.4, 0.8, 0.7, 0.6, 0.6, 1.0], font=8.5)
d.p(f"Trên mốc xác thực, chi phí thấp nhất ở ngưỡng {vn(ng['chon_theo_chi_phi_tren_val'], 2)}: dương giả đắt (mất 30% doanh thu) nên chỉ đoán \"không bán\" khi rất chắc. "
    "Nhưng trên 2023 ngưỡng này lại tốn hơn ngưỡng 0,5, vì năm 2023 nhiều chuỗi ngừng bán hơn năm 2022 (28% so với 26%), nên bỏ sót chúng đắt hơn. Một mốc "
    "xác thực là quá ít để chọn ngưỡng; nhóm giữ 0,5 và cho bảng điều khiển một thanh trượt ngưỡng để nhà bán hàng tự chỉnh theo chi phí thật của mình.")
cm = C["ma_tran_nham_lan"]
d.p(f"Ma trận nhầm lẫn ở ngưỡng {vn(ng['test_chi_phi']['nguong'], 2)} (Hình 2, trái): {vn(cm[1][1], 0)} chuỗi không bán được đoán đúng, {vn(cm[1][0], 0)} bị bỏ sót, "
    f"{vn(cm[0][1], 0)} chuỗi có bán bị đoán nhầm là không bán.")
d.image(os.path.join(PL, "fig02_ma_tran_va_nguong.png"), 6.6, "Hình 2. Ma trận nhầm lẫn nhị phân; ma trận 4 lớp (tỷ lệ theo hàng); chi phí theo ngưỡng trên mốc xác thực")
d.h3("4.3 Mười mẫu sai tốn nhiều tiền nhất")
rows = []
for x in C["muoi_mau_sai"]:
    rows.append([x["unique_id"], x["origin"], "không bán" if x["y"] == 1 else "có bán", vn(x["prob"], 2), str(int(x["zero_run"])), str(int(x["nz13"])),
                 str(int(x["nz52"])), vn(x["m13_tuan"], 0), vn(x["m52_tuan"], 0), pct(x["q4_share"], 0), vn(x["rev_next"], 0), vn(x["chi_phi_mau"], 0)])
d.table(["Chuỗi", "Mốc", "Thật", "P(không bán)", "Ngừng (tuần)", "Tuần bán /13", "/52", "TB 13 tuần", "TB 52 tuần", "Tỷ trọng Q4", "Doanh thu quý tới", "Chi phí"],
        rows, widths=[0.95, 0.75, 0.6, 0.55, 0.5, 0.5, 0.4, 0.6, 0.6, 0.5, 0.7, 0.6], font=7)
d.p("Xem từng mẫu, lỗi rơi vào ba kiểu:")
d.bullets(["Hàng mùa vụ bị coi là đang chết (đa số các dòng). Năm trong mười chuỗi thuộc nhà bán hàng 18, kho 177; phần lớn các chuỗi có từ 45% đến gần 90% doanh thu ở quý 4: cuối quý 3 doanh thu "
           "13 tuần gần như bằng 0 nhưng trung bình 52 tuần cao. Mô hình cho xác suất không bán 0,16–0,75, tức phần lớn đang lưỡng lự quanh ngưỡng. Đây đúng là chỗ cờ mùa vụ quý 4 "
           "và luật hồi về mức cũ của BT9 cần giúp; đặc trưng q4_share đã có nhưng chưa đủ mạnh.",
           "Hàng mới chưa có lịch sử (chuỗi 18_177_6486, 17 tuần tuổi, mới bán 6 tuần): mô hình đoán không bán với xác suất 0,75 nhưng quý sau bán 152 nghìn — "
           "lỗi đắt nhất ở chiều dương giả.",
           "Chuỗi đang bán đều rồi dừng hẳn không báo trước (32_21_695: bán đủ 12/12 tuần, xác suất không bán gần 0, quý sau không bán gì). Có thể sản phẩm bị "
           "rút khỏi kênh bán; dữ liệu không có thông tin nào báo trước điều này."])
d.h3(f"4.4 Bản 4 lớp: Macro-F1 {vn(b4['HistGradientBoosting']['macro_f1'], 2)}; lớp \"không bán\" dễ, ba lớp còn lại khó")
rows = []
for k in ("Baseline: ngừng bán ≥ 13 tuần → không bán, còn lại ổn định", "Hồi quy logistic", "HistGradientBoosting"):
    v = b4[k]
    rows.append([k, vn(v["macro_f1"], 3), vn(v["balanced_acc"], 3), vn(v["mcc"], 3), vn(v["kappa"], 3), vn(v["accuracy"], 3)] + [vn(v["f1_tung_lop"][c], 2) for c in v["f1_tung_lop"]])
d.table(["Mô hình", "Macro-F1", "Bal. Acc", "MCC", "κ", "Acc", "F1 không bán", "F1 giảm", "F1 ổn định", "F1 tăng"], rows,
        widths=[2.2, 0.7, 0.6, 0.5, 0.5, 0.5, 0.7, 0.55, 0.65, 0.55], font=7.5)
d.p("Mô hình nâng Macro-F1 từ 0,34 lên 0,55, chủ yếu nhờ nhận ra được một phần các lớp giảm và tăng mà luật bỏ qua hoàn toàn. Nhưng F1 của hai lớp này "
    "chỉ khoảng 0,4: hàng của ma trận 4 lớp cho thấy chuỗi \"ổn định\" hay bị đoán thành giảm hoặc tăng, và ngược lại. Điều này khớp với BT3 (tương quan "
    "giữa mức bán tuần này và 13 tuần sau chỉ 0,13): hướng thay đổi của một quý khó đoán hơn nhiều so với việc chuỗi còn sống hay không.")
mq = C["muc_quan_trong"]
top = list(mq)[:5]
d.p("Mức quan trọng (permutation, theo PR-AUC) của mô hình nhị phân: " + "; ".join(f"{FEAT_VI[k]} {vn(mq[k], 3)}" for k in top) +
    ". Số tuần ngừng bán vượt xa các đặc trưng khác, khớp với luật mạnh nhất của BT9; quy mô nhà bán hàng đứng thứ hai, tức một số nhà bán hàng có "
    "cách gỡ sản phẩm rất riêng.")

d.h2("5. Triển khai và giám sát (hạng mục 7)")
d.p("Phần này áp cho toàn hệ thống: mô hình dự báo doanh thu của BT4 và mô hình phân loại ở trên chạy chung một kiến trúc, một kho dữ liệu, một vòng giám sát.")
d.h3("5.1 Kiến trúc")
d.p("Hệ thống gồm 12 khâu, chia hai vòng. Vòng trên chạy đầu mỗi quý theo lô: nạp dữ liệu, kiểm tra chất lượng, tính đặc trưng tại mốc, huấn luyện, đăng ký "
    "phiên bản, dự báo. Vòng dưới chạy mỗi tuần khi số thực tế về: tính KPI, so với ngưỡng, rồi hiệu chỉnh nhanh hoặc huấn luyện lại. Chạy theo lô là đủ vì "
    "quyết định nhập hàng chỉ ra mỗi quý; không cần phục vụ thời gian thực.")
d.image(os.path.join(G, "fig01_kien_truc.png"), 6.6, "Hình 3. Kiến trúc và vòng giám sát – huấn luyện lại")
d.table(["Khâu", "Việc chính", "Tần suất"],
        [["1–2. Nguồn, nạp và kiểm tra chất lượng", "đổi bảng rộng thành bảng dài; 14 luật của BT2; điền giá bằng giá gần nhất trước mốc; gắn cờ đột biến, đoạn phẳng", "mỗi tuần"],
         ["3. Kho dữ liệu", "lưu doanh thu thật, dự báo, nhãn phân loại, kết quả giám sát theo lược đồ hình sao (mục 5.2)", "mỗi tuần"],
         ["4. Kho đặc trưng", "tính đặc trưng tại mốc, chỉ dùng tuần trước mốc; thêm kiểu bán, cụm, cờ ngoại lai, cờ luật", "đầu quý"],
         ["5–6. Huấn luyện, sổ đăng ký", "huấn luyện mô hình dự báo và mô hình phân loại; lưu phiên bản, cấu hình, điểm xác thực", "đầu quý hoặc khi cổng 10 yêu cầu"],
         ["7. Dự báo theo lô", "13 tuần doanh thu và xác suất không bán cho mọi chuỗi, ghi vào kho", "đầu quý"],
         ["8. Bảng điều khiển", "nhãn + xác suất + lý do (luật khớp) cho từng chuỗi, thanh trượt ngưỡng; KPI cho người quản trị", "mỗi tuần"],
         ["9–10. Giám sát, cổng quyết định", "tính KPI giám sát, so ngưỡng, chọn hành động (mục 5.4, 5.5)", "mỗi tuần; PSI mỗi quý"],
         ["11–12. Hiệu chỉnh, huấn luyện lại, khai phá lại luật", "phản ứng theo quyết định của cổng 10; luật kết hợp theo BT9", "khi có cảnh báo; đầu quý"]],
        widths=[2.0, 3.6, 1.4], font=8.5)
d.h3("5.2 Lược đồ hình sao")
d.p("Kho dữ liệu đặt bảng sự kiện fact_du_bao ở tâm. Mỗi dòng là một chuỗi, một tuần mục tiêu, một mốc dự báo và một phiên bản mô hình; dòng chứa dự báo "
    "doanh thu, khoảng 80%, dự báo naive và, khi số thật về, doanh thu thực tế. Nhờ đặt dự báo và thực tế trên cùng dòng, mọi KPI chỉ cần một câu truy vấn "
    "gộp nhóm. Xác suất không bán của mô hình phân loại lưu ở cấp (chuỗi, mốc) trong cùng bảng tại h = 1, hoặc tách ra một bảng sự kiện nhỏ cùng khóa.")
d.image(os.path.join(G, "fig02_luoc_do_hinh_sao.png"), 6.5, "Hình 4. Lược đồ hình sao của kho dữ liệu")
d.table(["Bảng chiều", "Dùng để cắt KPI theo", "Ghi chú"],
        [["dim_tuan", "tuần, tháng, quý, năm; tuần cao điểm 47–51", "dùng hai lần: tuần mục tiêu và mốc dự báo"],
         ["dim_chuoi", "sản phẩm, ngày ra mắt, cờ giai đoạn phẳng", ""],
         ["dim_kho, dim_nha_ban_hang", "kho, nhà bán hàng", "cấp gộp mà nhà bán hàng dùng để nhập hàng"],
         ["dim_nhom_nhu_cau", "kiểu bán, cụm K-means, cờ mùa vụ quý 4", "đổi theo mốc nên lưu kiểu SCD loại 2 (mỗi lần đổi một dòng mới, có ngày hiệu lực)"],
         ["dim_phien_ban_mo_hinh", "phiên bản, cấu hình, champion hay challenger", "so được hai phiên bản trên cùng quý"],
         ["dim_luat", "luật kết hợp của BT9", "nối qua bảng cầu bridge_chuoi_luat"]],
        widths=[1.8, 2.8, 2.4], font=8.5)
d.p("Hai bảng sự kiện phụ dùng chung các bảng chiều: fact_doanh_thu_tuan (số bán thật từng tuần) và fact_giam_sat (KPI, cảnh báo, hành động từng tuần). "
    "Câu lệnh tạo bảng ở reports/giam_sat/star_schema.sql; truy vấn KPI ở reports/giam_sat/kpi.sql.")
d.h3("5.3 KPI")
d.table(["Tầng", "KPI", "Cách tính", "Ngưỡng", "Tần suất"],
        [["Kinh doanh", "Độ lệch tổng quý cấp nhà bán hàng", "|tổng dự báo − tổng thực tế| / tổng thực tế của quý", "≤ 15%", "quý"],
         ["", "Chi phí sai số quy ra tiền", "dư × giá vốn × (giữ hàng + rủi ro) + thiếu × biên lãi (BT10)", "thấp hơn naive", "quý"],
         ["", "Chi phí sai lầm phân loại", "dương giả × 30% doanh thu + âm giả × 21,9% hàng nhập", "thấp hơn luật đơn giản", "quý"],
         ["Mô hình dự báo", "Điểm VN1; Bias% cộng dồn theo nhóm", "MAE% + |Bias%| mỗi quý; tổng (dự báo − thực tế) / tổng thực tế từ đầu quý", "< naive; |Bias%| ≤ 5%", "quý; tuần"],
         ["", "MASE, độ phủ khoảng 80%", "sai số / sai số naive một bước; tỷ lệ thực tế rơi vào khoảng", "< 1; 75–85%", "quý"],
         ["Mô hình phân loại", "PR-AUC, F1, Recall lớp không bán", "khi đủ 13 tuần thực tế của quý", "PR-AUC ≥ 0,8; F1 > luật", "quý"],
         ["", "Tỷ lệ dự đoán \"không bán\"", "trung bình xác suất và tỷ lệ nhãn dương dự đoán", "lệch ±5 điểm so với quý trước", "đầu quý"],
         ["Dữ liệu", "Điểm chất lượng 6 khía cạnh", "theo BT2, mỗi tuần", "≥ 0,95", "tuần"],
         ["", "PSI đặc trưng và doanh thu", "so phân phối với 52 tuần trước", "< 0,10 ổn; > 0,25 trôi", "quý"]],
        widths=[1.2, 1.8, 2.5, 1.3, 0.7], font=8)
d.h3("5.4 Kế hoạch giám sát theo mẫu")
d.p("Theo mẫu của Chương 7: bốn tầng giám sát, mỗi chỉ số có ngưỡng, tần suất, người phụ trách và hành động; bốn chế độ lỗi (F1–F4) theo tài liệu chính.")
d.table(["Tầng", "Chỉ số", "Ngưỡng cảnh báo", "Tần suất", "Phụ trách", "Hành động"],
        [["Hệ thống", "thời gian chạy lô, lỗi pipeline, dữ liệu đến trễ", "lô > 2 giờ; dữ liệu trễ > 1 ngày", "mỗi lần chạy", "kỹ sư dữ liệu", "chạy lại, báo nguồn dữ liệu"],
         ["Dữ liệu (F2)", "schema, tỷ lệ ô có bán thiếu giá, chuỗi mới, điểm DQ", "DQ < 0,95; chuỗi mới tăng gấp đôi", "tuần", "kỹ sư dữ liệu", "điền giá gần nhất trước mốc; kiểm tra nguồn"],
         ["Dữ liệu (F3)", "PSI của doanh thu và từng đặc trưng chính", "0,10 theo dõi; 0,25 huấn luyện lại", "quý", "nhà khoa học dữ liệu", "làm mới cửa sổ huấn luyện"],
         ["Dự đoán", "phân phối xác suất không bán; tổng dự báo so với quý trước", "tỷ lệ dương đổi > 5 điểm; tổng dự báo đổi > 20%", "đầu quý", "nhà khoa học dữ liệu", "xem lại trước khi gửi nhà bán hàng"],
         ["Hiệu năng", "Bias% cộng dồn theo nhóm (dự báo); F1, PR-AUC (phân loại)", "|Bias%| > 5% hai tuần liền; F1 < luật", "tuần; quý", "nhà khoa học dữ liệu", "hiệu chỉnh nhanh; huấn luyện lại"],
         ["Rò rỉ (F1)", "điểm xác thực cao bất thường; AUC của một đặc trưng đơn", "AUC đơn > 0,95", "mỗi lần huấn luyện", "nhà khoa học dữ liệu", "loại đặc trưng, tính lại tại mốc"],
         ["Nhãn nhiễu (F4)", "đoạn số lượng lặp, đột biến ngoài mùa", "tỷ lệ ô gắn cờ > 3%", "tuần", "kỹ sư dữ liệu", "gắn cờ, giảm trọng số"]],
        widths=[1.0, 1.9, 1.5, 0.8, 1.0, 1.5], font=7.5)
d.p("Huấn luyện lại: theo lịch đầu mỗi quý; theo kích hoạt khi PSI > 0,25, khi điểm chất lượng dưới 0,95 hai tuần liền, hoặc một nhóm bị cảnh báo hai quý "
    "liền. Champion – challenger: phiên bản mới chạy song song và chỉ thay phiên bản cũ khi tốt hơn trên 4 quý gần nhất; mọi phiên bản được lưu để quay lui. "
    "Khi mô hình suy giảm mà chưa kịp huấn luyện lại: dùng dự báo naive cho nhóm bị ảnh hưởng và luật đơn giản cho phân loại.")
d.h3(f"5.5 Chạy thử vòng giám sát – huấn luyện lại trên 2023")
d.p(f"Lấy dự báo doanh thu của bản cuối cho bốn quý 2023 (lần chạy lại cho BT7–BT10 đạt {vn(v2_score, 2)} điểm VN1; BT4 ghi 55,6 từ một lần chạy khác), cho số "
    "thực tế \"về\" từng tuần, áp luật của cổng quyết định: từ tuần thứ 3 của quý, nếu |Bias%| cộng dồn của một nhóm (chiếm từ 5% doanh thu) vượt 5% hai "
    "tuần liền thì nhân phần dự báo còn lại của nhóm trong quý với thực tế cộng dồn / dự báo cộng dồn, kẹp trong 0,7–1,3.")
d.table(["Quý từ", "Tuần thứ", "Nhóm", "Bias% cộng dồn", "Hệ số", "% doanh thu nhóm"],
        [[a["origin"], str(a["tuan_thu"]), GVI.get(a["nhom"], a["nhom"]), pct(a["bias_cong_don"], 1, True), vn(a["he_so"], 2), pct(a["ty_trong_doanh_thu"], 0)] for a in log],
        widths=[1.2, 0.8, 1.2, 1.3, 0.9, 1.4], font=8.5)
rows = [[q["origin"], str(q["n_canh_bao"]), vn(q["vn1_truoc"] * 100, 2), vn(q["vn1_sau"] * 100, 2), vn((q["vn1_sau"] - q["vn1_truoc"]) * 100, 2)] for q in qs]
rows.append(["Trung bình", str(len(log)), vn(M["vn1_mean_truoc"] * 100, 2), vn(M["vn1_mean_sau"] * 100, 2), vn((M["vn1_mean_sau"] - M["vn1_mean_truoc"]) * 100, 2)])
d.table(["Quý từ", "Số cảnh báo", "VN1 trước", "VN1 sau", "Thay đổi"], rows, widths=[1.4, 1.1, 1.1, 1.1, 1.1])
d.p("Ba trong bốn quý tốt lên: độ lệch của một nhóm trong vài tuần đầu quý thường kéo dài đến hết quý, nên chỉnh sớm làm phần còn lại sát hơn. Quý từ "
    "10/07/2023 là ngoại lệ: nhóm erratic bị dự báo thiếu 17% trong 4 tuần đầu nên được nhân 1,21, nhưng phần còn lại của quý lại bán thấp hơn, điểm nhóm "
    "này tệ đi từ 51,8 lên 68,4. Vì vậy cổng quyết định có thêm luật: nhóm nào bị hiệu chỉnh sai hai quý liền thì tắt bước này cho nhóm đó.")
d.image(os.path.join(G, "fig03_giam_sat_2023.png"), 6.6, "Hình 5. Bias% cộng dồn theo nhóm trong từng quý 2023; tam giác đỏ là lúc cảnh báo và hiệu chỉnh")
d.p("PSI doanh thu tuần của mọi quý 2022–2023 so với 52 tuần trước đều dưới 0,01: phân phối chung gần như không đổi, nên không quý nào kích hoạt huấn luyện "
    "lại ngoài lịch. Thứ thay đổi là mức bán của từng nhóm, từng chuỗi — điều mà cảnh báo Bias% theo nhóm bắt được còn PSI thì không. Điểm chất lượng dữ "
    f"liệu năm 2023 không tuần nào dưới 0,95 (thấp nhất {vn(M['dq_2023']['hop_le_gia']['min'], 4)} ở tính hợp lệ của giá).")

d.h3("5.6 Tổng kết")
d.p(f"**Kết luận.** Bài toán \"quý tới có bán không\" giải được tốt: rừng ngẫu nhiên đạt PR-AUC {vn(bb['pr_auc'], 3)}, F1 {vn(bb['f1'], 3)}, ổn định qua bốn quý, và "
    f"rẻ hơn luật đơn giản {pct(1 - bb['chi_phi'] / bl['chi_phi'], 0)} khi quy ra tiền. Bài toán 4 lớp khó hơn hẳn (Macro-F1 {vn(b4['HistGradientBoosting']['macro_f1'], 2)}). "
    "Kiến trúc 12 khâu với kho dữ liệu hình sao phục vụ được cả dự báo và phân loại; vòng giám sát theo Bias% của nhóm có ích hơn PSI trên dữ liệu này.")
d.p("**Giới hạn.** Ngưỡng theo chi phí chọn trên một mốc không mang sang năm sau được. Chi phí dựa trên giả định. Huấn luyện lại ngoài lịch chưa được mô "
    "phỏng vì không quý nào kích hoạt. Khoảng dự báo 80% mới có trong thiết kế, chưa dựng.")
d.p("**Việc tiếp theo.**")
d.bullets(["Chọn ngưỡng trên nhiều mốc xác thực (cả 4 quý 2022) thay vì một mốc.",
           "Thêm đặc trưng mùa vụ mạnh hơn cho hàng có tỷ trọng quý 4 cao, nơi tập trung lỗi đắt nhất.",
           "Dùng xác suất không bán để đặt dự báo doanh thu bằng 0, đo lại điểm VN1."])
print(d.save("VN1 – BT7 Phân loại chuỗi sẽ không bán quý tới, kèm kiến trúc triển khai và vòng giám sát – huấn luyện lại.docx"))
