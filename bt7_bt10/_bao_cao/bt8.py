"""Viết BT8 (Chương 8 – ngoại lai) từ reports/ngoai_lai/results.json."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from docgen import Doc, pct, vn  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = json.load(open(os.path.join(ROOT, "reports", "ngoai_lai", "results.json"), encoding="utf-8"))
FIG = os.path.join(ROOT, "reports", "ngoai_lai")

cm = R["cell_methods"]
imp = {k: {p: v[p]["diem_vn1"] * 100 for p in v} for k, v in R["forecast_impact_mean13"].items()}
db = R["dbscan"]
hd = R["hand"]
N = R["n_cells_nonzero"]
gain_iqr = imp["none"]["kiem_tra_2023"] - imp["iqr1.5"]["kiem_tra_2023"]
BS = json.load(open(os.path.join(ROOT, "reports", "ngoai_lai", "bo_sung.json"), encoding="utf-8"))

d = Doc()
d.title(f"VN1 – BT8: Ba thuật toán tìm ngoại lai cho cùng một kết luận: tuần bán vọt lên phần lớn là mùa vụ thật; "
        f"thay ngoại lai IQR bằng mức thường giảm sai số của cách đơn giản {vn(gain_iqr)} điểm")

d.h2("Tóm tắt")
d.p(f"BT5 tìm ngoại lai bằng luật với ngưỡng tự đặt. Bài này thay luật bằng ba thuật toán: IQR trên từng chuỗi, Isolation Forest trên từng ô "
    f"chuỗi × tuần, và DBSCAN trên từng chuỗi. Cả ba đều thấy ô bất thường dồn vào cuối năm: {pct(cm['iqr_1.5_tren']['share_q4'], 0)} ô IQR "
    f"và {pct(cm['iforest_phia_tren']['share_q4'], 0)} ô Isolation Forest rơi vào quý 4, trong khi quý 4 chỉ chứa {pct(0.2996, 0)} số ô có bán. "
    f"Vì vậy nhóm giữ nguyên các tuần này trong dữ liệu huấn luyện, chỉ gắn cờ.")
d.p(f"Thuật toán cũng có ích khi đo bằng sai số dự báo. Với cách dự báo đơn giản là trung bình 13 tuần gần nhất, nếu thay các tuần bị IQR gắn cờ bằng "
    f"mức bán thường của chuỗi thì điểm VN1 năm 2023 giảm từ {vn(imp['none']['kiem_tra_2023'])} xuống {vn(imp['iqr1.5']['kiem_tra_2023'])}. "
    f"Luật 20 lần trung vị chỉ giảm được {vn(imp['none']['kiem_tra_2023'] - imp['rule20']['kiem_tra_2023'])} điểm. Năm 2022 cho cùng thứ tự.")
d.p(f"DBSCAN không tìm ra nhiều cụm: {pct(1 - db['noise']['share_series'], 1)} số chuỗi nằm chung một cụm lớn, đúng với kết luận của BT5 là dữ liệu "
    f"không có cụm tách bạch. Phần còn lại là {db['noise']['n']} chuỗi bị coi là nhiễu, tức chuỗi ngoại lai. Phần lớn là chuỗi lumpy bán dồn vào cuối năm.")
d.p("So K-means với DBSCAN trên cùng dữ liệu: K-means luôn chia đủ số cụm yêu cầu (Silhouette 0,18–0,24), DBSCAN chỉ thấy một đến hai vùng dày đặc. "
    "Bài làm thêm phần tính tay Silhouette, Purity, Entropy và PSI trên bộ 8 chuỗi thật, theo bài tập về nhà của Chương 8.")
d.p("Giới hạn: phép thử tác động mới làm trên cách dự báo đơn giản, chưa làm trên mô hình cây. Ngưỡng 1% của Isolation Forest và tham số của DBSCAN "
    "là chọn tay, chưa dò kỹ.")

d.h2("1. Đặt vấn đề")
d.h3("1.1 Bối cảnh")
d.p("Nhóm dự báo doanh thu từng tuần của quý tới cho 15.053 chuỗi sản phẩm, để nhà bán hàng quyết định nhập bao nhiêu hàng. BT5 tìm ngoại lai bằng "
    "bốn luật, ví dụ tuần bán hơn 20 lần trung vị của chuỗi. Luật dễ hiểu nhưng ngưỡng 20 lần là tự đặt, giống nhau cho mọi chuỗi, và chỉ nhìn một "
    "con số. Một chuỗi bán thưa có lượng bán dao động mạnh sẽ bị gắn cờ quá nhiều, còn một chuỗi bán đều có tuần gấp 8 lần lại không bị gắn cờ.")
d.h3("1.2 Câu hỏi của bài này")
d.p("Các thuật toán tìm ngoại lai có thấy điều mà luật không thấy không? Ngoại lai chúng tìm ra là lỗi hay mùa vụ? Và xử lý ngoại lai theo thuật "
    "toán có làm dự báo tốt hơn không?")

d.h2("2. Dữ liệu và tài nguyên")
d.h3("2.1 Nguồn dữ liệu")
d.p("Dữ liệu lấy từ cuộc thi dự báo VN1 trên Kaggle: số lượng bán và giá bình quân theo tuần của 15.053 chuỗi, 183 tuần từ tháng 7/2020 đến đầu "
    "năm 2024. Doanh thu tuần bằng số lượng nhân giá đã điền.")
d.h3("2.2 Dữ liệu dùng cho từng thuật toán")
d.table(["Thuật toán", "Đơn vị xét", "Dữ liệu", "Số lượng"],
        [["IQR", "ô chuỗi × tuần", "log doanh thu các tuần có bán, tính riêng từng chuỗi; chuỗi cần ít nhất 8 tuần có bán", f"{vn(N, 0)} ô"],
         ["Isolation Forest", "ô chuỗi × tuần", "4 con số tương đối của ô (mục 3.2)", f"{vn(N, 0)} ô"],
         ["DBSCAN", "chuỗi", "11 con số mô tả chuỗi của BT5, tại mốc 02/01/2023", f"{vn(db['noise']['n'] + db['core']['n'], 0)} chuỗi"],
         ["Luật cũ (để so)", "ô chuỗi × tuần", "số lượng hơn 20 lần trung vị giai đoạn huấn luyện", f"{vn(N, 0)} ô"]],
        widths=[1.4, 1.2, 3.4, 1.1])
d.p("Ô có bán ở đây là ô có số lượng và doanh thu đều dương. Cờ luật dùng cột đã có trong bảng sạch; cột này lấy trung vị của giai đoạn huấn "
    f"luyện và áp cho cả 183 tuần, nên đếm được {vn(cm['luat_20_lan_trung_vi']['n_cells'], 0)} ô, nhiều hơn con số 1.495 của BT2 vốn chỉ tính trên giai đoạn huấn luyện.")
d.h3("2.3 Tài nguyên")
d.p("Toàn bộ chạy trên CPU, khoảng 6 phút.")

d.h2("3. Thử nghiệm")
d.h3("3.1 IQR trên từng chuỗi")
d.p("Với mỗi chuỗi, lấy log doanh thu của các tuần có bán, tính tứ phân vị Q1 và Q3, rồi IQR = Q3 − Q1. Tuần có log doanh thu lớn hơn "
    "Q3 + k × IQR là ngoại lai phía trên, nhỏ hơn Q1 − k × IQR là ngoại lai phía dưới. Nhóm thử k = 1,5 (mức thường dùng) và k = 3 (chặt hơn). "
    "Lấy log vì doanh thu lệch phải mạnh; trên thang log, gấp đôi và giảm một nửa cách đều mức giữa.")
d.h3("3.2 Isolation Forest trên từng ô")
d.p("Isolation Forest dựng nhiều cây chia dữ liệu ngẫu nhiên. Điểm bất thường cần ít lần chia để bị tách riêng, nên nằm gần gốc cây. Mỗi ô có bán "
    "được mô tả bằng bốn con số, đều so với chính chuỗi đó để chuỗi lớn và chuỗi nhỏ so được với nhau:")
d.bullets(["doanh thu so với trung vị doanh thu của chuỗi (log)",
           "doanh thu so với trung bình 8 tuần có bán liền trước (log), để bắt bước nhảy đột ngột",
           "số lượng so với trung vị số lượng của chuỗi (log)",
           "giá so với trung vị giá của chuỗi (log)"])
d.p("Cài đặt: 200 cây, mỗi cây học trên 256 ô, tỷ lệ ngoại lai 1%. Để so cùng chiều với luật và IQR phía trên, nhóm tách riêng các ô bị gắn cờ "
    "có doanh thu cao hơn trung vị của chuỗi.")
d.h3("3.3 DBSCAN trên từng chuỗi")
d.p("DBSCAN gom các điểm nằm dày đặc thành cụm. Một điểm là điểm lõi nếu trong bán kính eps có ít nhất minPts điểm. Các điểm lõi gần nhau gộp "
    "thành một cụm; điểm không thuộc cụm nào là nhiễu, tức ngoại lai. Thuật toán không cần chọn trước số cụm.")
d.p(f"Đầu vào là 11 con số của BT5, cắt ở phân vị 1 và 99 rồi chuẩn hóa. minPts = 2 × 11 = {db['min_pts']}, theo quy tắc thường dùng là gấp đôi số chiều. "
    f"eps chọn bằng đường k-khoảng cách: xếp khoảng cách từ mỗi chuỗi tới láng giềng thứ {db['min_pts']} tăng dần, lấy điểm đường cong bắt đầu dựng "
    f"đứng, ở phân vị 95 (eps = {vn(db['eps'], 2)}).")
d.h3("3.4 Đo tác động lên dự báo")
d.p("Gắn cờ đúng hay sai chỉ đo được gián tiếp, vì không có nhãn. Nhóm đo bằng phép thử rẻ: dự báo mỗi tuần của quý tới bằng trung bình 13 tuần gần "
    "nhất, nhưng trước đó thay các tuần bị gắn cờ bằng trung vị doanh thu tuần có bán của chuỗi. Nếu cờ đúng là nhiễu, dự báo sẽ tốt lên. Cờ chỉ tính "
    "từ dữ liệu trước mốc. Điểm VN1 tính như các bài trước: MAE% cộng trị tuyệt đối của Bias%, chấm từng quý rồi lấy trung bình, trên 4 quý 2022 "
    "(validation) và 4 quý 2023 (test).")

d.h2("4. Kết quả")
d.h3("4.1 Ba cách cho ra ba tập ô khác nhau, nhưng đều dồn vào quý 4")
rows = []
for key, name in (("luat_20_lan_trung_vi", "Luật 20 lần trung vị"), ("iqr_1.5_tren", "IQR, k = 1,5, phía trên"), ("iqr_3_tren", "IQR, k = 3, phía trên"),
                  ("iqr_1.5_duoi", "IQR, k = 1,5, phía dưới"), ("iforest_tat_ca", "Isolation Forest, mọi ô"), ("iforest_phia_tren", "Isolation Forest, phía trên")):
    c = cm[key]
    rows.append([name, vn(c["n_cells"], 0), pct(c["share_cells"], 2), vn(c["n_series"], 0), pct(c["share_q4"], 0), pct(c["share_peak_weeks"], 0), pct(c["share_seller0"], 0)])
rows.append(["Mọi ô có bán (để so)", vn(N, 0), "100%", "", "30%", "12%", "11%"])
d.table(["Cách", "Số ô", "% ô", "Số chuỗi", "% ở quý 4", "% ở tuần 47–51", "% nhà bán hàng 0"], rows, widths=[2.2, 0.9, 0.7, 0.8, 0.8, 0.9, 0.9])
d.p(f"Luật, IQR 1,5 và Isolation Forest đều cho tỷ lệ quý 4 cao hơn hẳn mức nền 30%; riêng IQR 3 chặt quá nên chỉ còn {pct(cm['iqr_3_tren']['share_q4'], 0)}, "
    f"gần mức nền. Rõ nhất là Isolation Forest: {pct(cm['iforest_phia_tren']['share_q4'], 0)} ô ở quý 4 "
    f"và {pct(cm['iforest_phia_tren']['share_peak_weeks'], 0)} ô ở 5 tuần quanh Black Friday, gấp hơn 3 lần mức nền. Nói cách khác, phần lớn tuần bán "
    "vọt lên là mùa mua sắm thật, không phải lỗi ghi số liệu. Đây là cùng kết luận với BT5, nay có thêm hai thuật toán độc lập xác nhận.")
d.p(f"Ba tập ô trùng nhau rất ít. Chỉ số Jaccard (phần giao chia phần hợp) giữa IQR 1,5 và luật là {vn(R['jaccard']['IQR 1,5']['Luật 20×'], 2)}, giữa "
    f"Isolation Forest và luật là {vn(R['jaccard']['IForest (trên)']['Luật 20×'], 2)}. Lý do: luật so với trung vị giai đoạn huấn luyện, nên bắt cả chuỗi đang "
    "tăng trưởng thật; IQR co giãn theo độ dao động của từng chuỗi, nên chuỗi lumpy cần vọt rất cao mới bị gắn cờ; Isolation Forest nhìn cả bước nhảy so "
    "với tuần trước và giá.")
d.image(os.path.join(FIG, "fig01_ba_phuong_phap.png"), 6.5, "Hình 1. Tháng của các ô bị gắn cờ; phân bố điểm Isolation Forest; đường k-khoảng cách của DBSCAN")
d.h3(f"4.2 Isolation Forest phần lớn gắn cờ phía dưới: {pct(R['iforest_direction']['share_low_side'], 0)} số ô bị gắn cờ là tuần bán thấp bất thường")
dr = R["iforest_direction"]["share_by_driver"]
d.p(f"Khi để Isolation Forest tự chọn, {pct(R['iforest_direction']['share_low_side'], 0)} số ô bị gắn cờ có doanh thu thấp hơn trung vị của chuỗi, thường là tuần "
    "chỉ bán 1 sản phẩm ở chuỗi vốn bán vài chục. Con số làm ô bị tách nhiều nhất là bước nhảy so với 8 tuần trước "
    f"({pct(dr['rev_vs_prev8'], 0)}), sau đó là doanh thu so với trung vị ({pct(dr['rev_vs_median'], 0)}), số lượng ({pct(dr['qty_vs_median'], 0)}) và giá "
    f"({pct(dr['price_vs_median'], 0)}). Các tuần bán thấp này không gây hại cho dự báo nên nhóm không xử lý; chỉ nhánh phía trên được đưa vào phép thử ở mục 4.4.")
d.h3(f"4.3 DBSCAN: {pct(1 - db['noise']['share_series'], 1)} số chuỗi thuộc một cụm; {db['noise']['n']} chuỗi nhiễu phần lớn là hàng mùa vụ bán thưa")
d.table(["eps (phân vị k-khoảng cách)", "Số cụm", "% chuỗi là nhiễu", "Cụm lớn nhất"],
        [[f"{vn(s['eps'], 2)} (phân vị {int(s['quantile'] * 100)})", str(s["n_clusters"]), pct(s["noise_share"], 1), pct(s["largest_cluster_share"], 1)] for s in db["scan"]],
        widths=[2.2, 1, 1.3, 1.3])
d.p("Ở mọi mức eps, DBSCAN chỉ ra một đến hai cụm, cụm lớn chứa trên 90% số chuỗi. Điều này khớp với Silhouette 0,24 của BT5: các chuỗi nằm trên "
    "một dải liên tục, không có vùng dày đặc tách rời nhau. Vì vậy DBSCAN không dùng để chia nhóm được, nhưng dùng được để tìm chuỗi lạc khỏi dải.")
n_, c_ = db["noise"], db["core"]
d.table(["Hồ sơ (trung vị)", f"{n_['n']} chuỗi nhiễu", f"{vn(c_['n'], 0)} chuỗi trong cụm"],
        [["% doanh thu 52 tuần", pct(n_["share_rev52"], 1), pct(c_["share_rev52"], 1)],
         ["% tuần bán 0", pct(n_["zero_share"], 0), pct(c_["zero_share"], 0)],
         ["CV² (độ dao động lượng bán)", vn(n_["cv2"], 2), vn(c_["cv2"], 2)],
         ["Tỷ trọng quý 4", pct(n_["q4_share"], 0), pct(c_["q4_share"], 0)],
         ["Biến động giá", vn(n_["price_cv"], 2), vn(c_["price_cv"], 2)],
         ["Xu hướng", vn(n_["trend"], 2), vn(c_["trend"], 2)],
         ["Kiểu bán lumpy", pct(n_["label_A"].get("lumpy", 0), 0), pct(c_["label_A"].get("lumpy", 0), 0)],
         ["Thuộc cụm mùa vụ cuối năm của BT5", pct(n_["label_B"].get("B3 Mùa vụ cuối năm", 0), 0), pct(c_["label_B"].get("B3 Mùa vụ cuối năm", 0), 0)],
         ["Tỷ lệ ô bị luật gắn cờ", pct(db["cell_flag_rate"]["noise"]["rule20"], 1), pct(db["cell_flag_rate"]["core"]["rule20"], 1)]],
        widths=[2.6, 1.4, 1.4])
w = db["why_noise_top_features"]
top3 = sorted(w, key=lambda k: -w[k])[:4]
names = {"log_cv2": "CV²", "trend": "xu hướng", "price_cv": "biến động giá", "q4_share": "tỷ trọng quý 4", "log_price": "mức giá", "seasonal_strength": "độ mạnh mùa vụ"}
d.p(f"Chuỗi nhiễu lệch xa nhất ở {', '.join(names.get(k, k) for k in top3)}: trên các trục này, khoảng cách tới tâm của chuỗi nhiễu gấp "
    f"{vn(w[top3[-1]], 1)}–{vn(w[top3[0]], 1)} lần chuỗi trong cụm. Hơn một nửa thuộc cụm mùa vụ cuối năm. Không chuỗi nào thuộc nhà bán hàng mã 0, vì "
    "mốc 02/01/2023 đã qua giai đoạn số liệu phẳng. Đây là nhóm đáng xem tay trước khi dự báo, không phải nhóm cần xóa.")
d.image(os.path.join(FIG, "fig02_dbscan.png"), 4.6, "Hình 2. Chuỗi nhiễu của DBSCAN trên hai trục doanh thu và tỷ lệ tuần bán 0")
d.h3(f"4.4 Thay ô IQR bằng mức thường giảm điểm VN1 của trung bình 13 tuần {vn(gain_iqr)} điểm trên 2023, nhiều nhất trong các cách")
names = {"none": "Không xử lý", "rule20": "Luật 20 lần trung vị", "iqr1.5": "IQR, k = 1,5", "iqr3": "IQR, k = 3", "iforest": "Isolation Forest, phía trên"}
d.table(["Cách gắn cờ", "Validation 2022", "Test 2023", "Đổi so với không xử lý (test)"],
        [[names[k], vn(imp[k]["xac_thuc_2022"], 2), vn(imp[k]["kiem_tra_2023"], 2), "0" if k == "none" else vn(imp[k]["kiem_tra_2023"] - imp["none"]["kiem_tra_2023"], 2)] for k in names],
        widths=[2.2, 1.2, 1.2, 1.6])
d.p("Thứ tự trên validation và trên test giống nhau, nên kết quả không phải may rủi của một năm. IQR 1,5 thắng vì nó gắn cờ nhiều nhất "
    "(1,27% số ô) mà vẫn co giãn theo từng chuỗi. Trung bình 13 tuần rất nhạy với một tuần vọt lên, nên cắt tuần đó đi cho mức nền sát hơn. "
    "IQR 3 và luật gắn cờ ít ô hơn nhiều nên chỉ giảm được khoảng 1 điểm.")
d.p("Hai điều cần lưu ý. Thứ nhất, điều này không mâu thuẫn với mục 4.1: tuần vọt lên là mùa vụ thật, nhưng khi dự báo bằng trung bình của 13 tuần "
    "gần nhất thì một tuần mùa vụ trong cửa sổ đó làm phình cả quý sau. Mô hình cây có đặc trưng lịch nên học được mùa vụ, không cần cắt. Thứ hai, "
    "kết quả này mới đúng cho cách dự báo đơn giản; chưa chắc mô hình cây cũng tốt lên.")
d.image(os.path.join(FIG, "fig03_tac_dong_du_bao.png"), 5.2, "Hình 3. Điểm VN1 của trung bình 13 tuần khi thay ô ngoại lai bằng mức thường")

d.h3("4.5 Bài tính tay: ba thuật toán trên số liệu thật")
h = hd["iqr"]
d.p(f"**a) IQR.** Chuỗi {h['unique_id']}, 12 tuần có bán gần nhất trước mốc 02/01/2023. Để dễ tính, bài tay dùng số lượng thay cho log doanh thu.")
d.table(["Tuần"] + [w_[5:].replace("-", "/") for w_ in h["weeks"]], [["Số lượng"] + [str(v) for v in h["values"]]], font=8)
s = h["sorted"]
d.bullets([f"Xếp tăng dần (n = 12): {', '.join(map(str, s))}.",
           f"Q1 nằm ở vị trí (n − 1) × 0,25 = 2,75 tính từ 0, tức giữa giá trị thứ 3 ({s[2]}) và thứ 4 ({s[3]}): Q1 = {s[2]} + 0,75 × ({s[3]} − {s[2]}) = {vn(h['q1'], 1)}.",
           f"Trung vị ở vị trí 5,5: giữa {s[5]} và {s[6]}, bằng {vn(h['median'], 1)}.",
           f"Q3 ở vị trí 8,25: giữa {s[8]} và {s[9]}: Q3 = {s[8]} + 0,25 × ({s[9]} − {s[8]}) = {vn(h['q3'], 1)}.",
           f"IQR = {vn(h['q3'], 1)} − {vn(h['q1'], 1)} = {vn(h['iqr'], 1)}.",
           f"Rào trên (k = 1,5) = {vn(h['q3'], 1)} + 1,5 × {vn(h['iqr'], 1)} = {vn(h['upper_1.5'], 1)}; rào dưới = {vn(h['q1'], 1)} − 6 = {vn(h['lower_1.5'], 1)}.",
           f"Kết luận: tuần {h['weeks'][h['values'].index(max(h['values']))][5:].replace('-', '/')} bán {max(h['values'])} > {vn(h['upper_1.5'], 0)} là ngoại lai. "
           f"Với k = 3, rào trên là {vn(h['upper_3'], 0)} nên không tuần nào bị gắn cờ."])
d.image(os.path.join(FIG, "fig04_tinh_tay_iqr.png"), 5.4, "Hình 4. Bài tính tay IQR; cột đỏ là ngoại lai")
b = hd["dbscan"]
pts = b["points"]
d.p(f"**b) DBSCAN.** Tám chuỗi thật, mỗi chuỗi hai con số: x = log doanh thu tuần trung bình, y = tỷ lệ tuần bán 0 (làm tròn 1 chữ số). "
    f"eps = {vn(b['eps'], 1)}, minPts = {b['min_pts']} (tính cả chính điểm đó). Khoảng cách Euclid, ví dụ "
    f"d(P1, P3) = √((4,3 − 4,0)² + (0,1 − 0)²) = √0,10 = 0,32 và d(P3, P8) = √((4,0 − 2,8)² + (0 − 0,4)²) = √1,60 = 1,26.")
d.table(["Điểm", "Chuỗi", "x", "y"] + [q["name"] for q in pts],
        [[q["name"], q["unique_id"], vn(q["x"], 1), vn(q["y"], 1)] + [vn(v, 2) for v in b["dist"][i]] for i, q in enumerate(pts)],
        widths=[0.5, 1.4, 0.45, 0.45] + [0.5] * len(pts), font=7.5)
lab = b["labels"]
d.bullets([f"Láng giềng trong bán kính 1: " + "; ".join(f"{q['name']}: {{{', '.join(b['neighbors'][i])}}}" for i, q in enumerate(pts)) + ".",
           "Điểm lõi (có ít nhất 3 láng giềng kể cả chính nó): " + ", ".join(q["name"] for i, q in enumerate(pts) if b["core"][i]) + ".",
           "Gộp các điểm lõi với nhau: cụm 1 = {P1, P2, P3} (bán đều, quy mô vừa), cụm 2 = {P4, P5, P6} (bán thưa, quy mô nhỏ).",
           "P7 và P8 không có láng giềng nào trong bán kính 1 và không nằm cạnh điểm lõi nào, nên là nhiễu. P7 là chuỗi doanh thu rất lớn; "
           "P8 gần cụm 1 nhất nhưng vẫn cách 1,26 > eps.",
           f"Đối chiếu với thư viện scikit-learn: nhãn {lab}, khớp với bài tay (−1 là nhiễu)."])
f_ = hd["iforest"]
t = f_["tree_demo"]
d.p(f"**c) Isolation Forest.** Điểm bất thường của một ô là s = 2^(−E(h) / c(n)), trong đó E(h) là độ sâu trung bình để cô lập ô qua các cây, "
    f"c(n) là độ sâu trung bình của một lần tìm kiếm không thành công trên cây nhị phân n điểm: c(n) = 2·H(n − 1) − 2(n − 1)/n, với H(i) ≈ ln i + 0,5772.")
d.bullets([f"Với 12 tuần của chuỗi ở phần a: H(11) ≈ ln 11 + 0,5772 = 2,9751; c(12) = 2 × 2,9751 − 2 × 11/12 = {vn(f_['c_12'], 3)}.",
           f"Cắt ngẫu nhiên giữa giá trị nhỏ nhất (1) và lớn nhất (15). Nếu ngưỡng rơi vào khoảng (10; 15), xác suất 5/14 ≈ 36%, thì giá trị 15 bị tách riêng "
           f"ngay sau 1 lần cắt. Giá trị 4 nằm giữa đám đông nên cần nhiều lần cắt.",
           f"Chạy 5 cây với ngưỡng ngẫu nhiên: độ sâu của 15 là {', '.join(vn(x, 0) for x in t['depth_spike'])}, trung bình {vn(t['mean_spike'], 1)}; "
           f"độ sâu của 4 là {', '.join(vn(x, 1) for x in t['depth_typical'])}, trung bình {vn(t['mean_typical'], 1)} (nhánh dừng sớm được cộng thêm c của số điểm còn lại).",
           f"s(15) = 2^(−{vn(t['mean_spike'], 1)} / {vn(f_['c_12'], 2)}) = {vn(t['score_spike'], 2)}; s(4) = 2^(−{vn(t['mean_typical'], 1)} / {vn(f_['c_12'], 2)}) = {vn(t['score_typical'], 2)}.",
           "Đọc điểm: s gần 1 là bất thường, s quanh 0,5 hoặc thấp hơn là bình thường. Ở đây 15 bị coi là bất thường, khớp với IQR.",
           f"Trong mô hình thật, mỗi cây học trên 256 ô nên c(256) = {vn(f_['c_256'], 2)}; một ô cô lập ở độ sâu trung bình 4 có s = {vn(f_['s_256']['4'], 2)}, "
           f"ở độ sâu 10 có s = {vn(f_['s_256']['10'], 2)}."])

nh = BS["nho"]
P_ = {p["name"]: p for p in nh["points"]}
S_ = {s["diem"]: s for s in nh["silhouette"]}
members = {c: [p["name"] for p in nh["points"] if p["cum_kmeans"] == c] for c in (1, 2, 3)}
d.p(f"**d) Silhouette.** Cùng 8 chuỗi ở phần b, chạy K-means với k = 3: cụm 1 = {{{', '.join(members[1])}}}, cụm 2 = {{{', '.join(members[2])}}}, "
    f"cụm 3 = {{{', '.join(members[3])}}}. Với mỗi điểm i: a(i) là khoảng cách trung bình tới các điểm cùng cụm, b(i) là khoảng cách trung bình nhỏ nhất tới "
    "một cụm khác, s(i) = (b − a) / max(a, b). Khoảng cách lấy từ bảng ở phần b.")
d.bullets([f"P1: a = (0,10 + 0,32 + 1,53) / 3 = {vn(S_['P1']['a'], 2)}; tới cụm 3 (chỉ có P7) là 2,71, tới cụm 2 là (3,57 + 3,57 + 3,47) / 3 = 3,54, nên "
           f"b = {vn(S_['P1']['b'], 2)}; s = ({vn(S_['P1']['b'], 2)} − {vn(S_['P1']['a'], 2)}) / {vn(S_['P1']['b'], 2)} = {vn(S_['P1']['s'], 2)}: nằm chắc trong cụm.",
           f"P8: a = (1,53 + 1,55 + 1,26) / 3 = {vn(S_['P8']['a'], 2)}; b = (2,04 + 2,04 + 1,94) / 3 = {vn(S_['P8']['b'], 2)} (cụm 2); "
           f"s = ({vn(S_['P8']['b'], 2)} − {vn(S_['P8']['a'], 2)}) / {vn(S_['P8']['b'], 2)} = {vn(S_['P8']['s'], 2)}: sát ranh giới. Đây chính là điểm DBSCAN coi là nhiễu.",
           "P7 một mình một cụm nên theo quy ước s = 0.",
           "s của 8 điểm: " + ", ".join(f"{k} {vn(v['s'], 2)}" for k, v in S_.items()) + f"; Silhouette trung bình = {vn(nh['silhouette_tb'], 2)}."])
d.p("**e) Purity và Entropy**, so cụm K-means với kiểu bán của từng chuỗi (nhãn có sẵn, dùng làm \"nhãn thật\" để đánh giá bên ngoài):")
d.table(["Cụm", "Thành viên (kiểu bán)", "Lớp chiếm đa số", "H của cụm (log2)"],
        [[str(c), ", ".join(f"{m} ({P_[m]['kieu_ban']})" for m in members[c]),
          {1: "smooth: 2/4", 2: "lumpy: 2/3", 3: "intermittent: 1/1"}[c], vn(nh["H_cum"][str(c)], 3)] for c in (1, 2, 3)],
        widths=[0.6, 3.6, 1.4, 1.2], font=8.5)
d.bullets(["Purity = (2 + 2 + 1) / 8 = 0,625.",
           "H(cụm 1) = −(0,5·log2 0,5 + 0,25·log2 0,25 + 0,25·log2 0,25) = 0,5 + 0,5 + 0,5 = 1,5; H(cụm 2) = −(⅓·log2 ⅓ + ⅔·log2 ⅔) = 0,918; H(cụm 3) = 0.",
           f"Entropy = 4/8 × 1,5 + 3/8 × 0,918 + 1/8 × 0 = {vn(nh['entropy'], 3)}.",
           "Đọc: Silhouette cao (0,69) nhưng Purity chỉ 0,625: các cụm tách nhau rõ theo quy mô và độ thưa, nhưng không trùng với bốn kiểu bán, vì kiểu bán "
           "dựa trên ADI và CV², không dựa trên quy mô. Hai loại độ đo trả lời hai câu hỏi khác nhau."])
ps = BS["psi_kieu_ban"]
d.p("**f) PSI.** Tỷ lệ bốn kiểu bán trong các chuỗi đủ điều kiện, mốc 1 (dữ liệu đến 02/01/2023) làm tham chiếu E, mốc 4 (đến 02/10/2023) là hiện tại A:")
d.table(["Kiểu bán", "E", "A", "(A − E) · ln(A / E)"],
        [[g, pct(e, 2), pct(a, 2), vn(t_, 4)] for g, e, a, t_ in zip(ps["nhom"], ps["E_moc1"], ps["A_moc4"], ps["thanh_phan"])] +
        [["Tổng = PSI", "", "", vn(ps["psi"], 4)]], widths=[1.6, 1, 1, 1.6])
d.p(f"Ví dụ dòng lumpy: (0,2274 − 0,2482) × ln(0,2274 / 0,2482) = (−0,0208) × (−0,0875) = 0,0018. PSI = {vn(ps['psi'], 4)} < 0,1: tỷ lệ các kiểu bán "
    f"ổn định trong năm 2023. Làm tương tự với năm cụm K-means của BT5 được PSI = {vn(BS['psi_cum_kmeans']['psi'], 4)}, cũng ổn định, dù cụm mùa vụ cuối năm "
    "co lại từ 8,9% xuống 6,6% số chuỗi.")

ss = BS["so_sanh"]
d.h3("4.6 So sánh K-means với DBSCAN trên 6.954 chuỗi")
d.table(["Cách", "Số cụm", "% nhiễu", "Silhouette", "Davies–Bouldin", "Purity", "Entropy", "ARI với kiểu bán", "Thời gian (s)"],
        [[k, str(v["so_cum"]), pct(v["ty_le_nhieu"], 1), vn(v.get("silhouette"), 3) if v.get("silhouette") else "–", vn(v.get("davies_bouldin"), 2) if v.get("davies_bouldin") else "–",
          vn(v["purity_vs_kieu_ban"], 3), vn(v["entropy_vs_kieu_ban"], 3), vn(v["ari_vs_kieu_ban"], 3), vn(v["thoi_gian_s"], 2)] for k, v in ss.items()],
        widths=[2.1, 0.6, 0.7, 0.8, 0.9, 0.7, 0.7, 0.9, 0.7], font=8)
d.p("Silhouette, Davies–Bouldin tính trên các điểm không phải nhiễu; Purity, Entropy, ARI so với bốn kiểu bán. Ba điểm rút ra:")
d.bullets(["K-means luôn trả về đủ số cụm được yêu cầu, kể cả khi dữ liệu không có cụm tự nhiên. Cụm của nó trùng một phần với kiểu bán (ARI ≈ 0,3, Purity ≈ 0,6), "
           "nên dùng được để mô tả và gắn nhãn hồ sơ, như BT5 đã làm.",
           "DBSCAN với eps lớn chỉ thấy một cụm; với eps nhỏ hơn thấy hai cụm và Silhouette cao hơn (0,39), nhưng một cụm chứa trên 90% số chuỗi và không gắn "
           "với kiểu bán nào (ARI ≈ 0). Nó trả lời đúng câu hỏi \"dữ liệu có vùng dày đặc tách rời không\" — câu trả lời là không — và cho ra danh sách nhiễu.",
           "Về tốc độ, K-means nhanh hơn khoảng 15 lần trên dữ liệu này; cả hai đều dưới 2 giây, nên tốc độ không phải tiêu chí chọn."])

d.h3("4.7 Tổng kết")
d.p(f"**Kết luận.** Thuật toán xác nhận điều luật đã gợi ý: tuần bán vọt lên chủ yếu là mùa mua sắm cuối năm, nên giữ lại trong dữ liệu huấn luyện và chỉ "
    f"gắn cờ. Trong ba thuật toán, IQR trên từng chuỗi là cách nên dùng: đơn giản, giải thích được bằng tay, và giảm điểm VN1 của trung bình 13 tuần "
    f"{vn(gain_iqr)} điểm trên 2023. DBSCAN không chia được nhóm nhưng chỉ ra {db['noise']['n']} chuỗi lạc khỏi dải, phần lớn là hàng mùa vụ bán thưa.")
d.p("**Giới hạn.** Phép thử tác động mới làm trên cách dự báo đơn giản. Ngưỡng 1% của Isolation Forest và minPts, eps của DBSCAN là chọn tay. Không có "
    "nhãn ngoại lai thật nên không đo được độ chính xác của từng cách, chỉ đo gián tiếp qua sai số dự báo.")
d.p("**Việc tiếp theo.**")
d.bullets(["Đưa cờ IQR và điểm Isolation Forest vào mô hình cây dưới dạng đặc trưng, chấm trên validation theo luật đã chốt ở BT6.",
           "Dùng cờ IQR cho các thành phần đơn giản trong bản trộn (naive, trung bình 13 tuần, TSB), nơi cắt ngoại lai đã cho thấy lợi ích.",
           "Thêm 59 chuỗi nhiễu của DBSCAN vào danh sách xem tay trước mỗi kỳ dự báo."])
print(d.save("VN1 – BT8 Ba thuật toán tìm ngoại lai cho cùng kết luận, tuần bán vọt lên phần lớn là mùa vụ thật.docx"))
