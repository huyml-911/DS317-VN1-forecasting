"""Viết BT9 (Chương 9 – luật kết hợp) từ reports/luat_ket_hop/."""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from docgen import Doc, pct, vn  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "reports", "luat_ket_hop")
R = json.load(open(os.path.join(OUT, "results.json"), encoding="utf-8"))
E = pd.read_csv(os.path.join(OUT, "luat_trang_thai.csv"))
P = pd.read_csv(os.path.join(OUT, "luat_san_pham.csv"))
base = R["A_base_rates"]
st = R["A_stability"]
B = R["B"]
A3 = R.get("A3_rule_override")

d = Doc()
d.title("VN1 – BT9: Luật kết hợp cho thấy chuỗi ngừng bán lâu thì quý sau gần như không bán và mức bán có xu hướng hồi về mức cũ; "
        "luật sản phẩm đi kèm không giữ được sang năm sau")

d.h2("Tóm tắt")
r_dorm = E[(E["antecedent"] == "Kiểu: ngừng bán")].iloc[0]
d.p(f"Nhóm khai phá luật kết hợp dạng \"nếu chuỗi đang ở trạng thái X thì quý tới xảy ra Y\" trên {vn(base['n_khai_pha'], 0)} lượt (chuỗi, mốc dự báo) "
    f"của năm 2021–2022, rồi kiểm lại trên {vn(base['n_kiem_tra'], 0)} lượt của năm 2023. Được {len(E)} luật; {pct(st['share_kept'], 0)} giữ được độ tin "
    f"cậy và lift sang năm sau. Luật mạnh nhất: chuỗi đã ngừng bán từ 26 tuần thì quý tới không bán gì với độ tin cậy {pct(r_dorm['confidence'], 0)} "
    f"(năm 2023: {pct(r_dorm['confidence_new'], 0)}).")
d.p("Nhóm luật lớn nhất nói một điều đáng chú ý: chuỗi vừa giảm mạnh thì quý sau hay tăng lại từ 50%, còn chuỗi vừa tăng mạnh thì hay giảm lại từ 50%. "
    "Tức là mức bán hồi về mức cũ, và dự báo không nên kéo dài xu hướng ngắn hạn. Ngược lại, luật \"sản phẩm A bán thì sản phẩm B cùng kho cũng bán\" "
    f"tìm được {vn(B['n_rules'], 0)} luật nhưng chỉ {pct(B['share_kept_2023'], 0)} còn đúng sang 2023, nên không dùng.")
if A3:
    d.p(f"Dùng thử {A3['n_rules_used']} luật \"→ không bán\" có độ tin cậy từ 60% để đặt dự báo bằng 0 thì điểm VN1 năm 2023 của bản cuối đổi từ "
        f"{vn(A3['vn1_truoc'] * 100, 2)} thành {vn(A3['vn1_sau'] * 100, 2)}.")
d.p("Luật được lưu thành bảng có phiên bản trong kho dữ liệu, khai phá lại mỗi quý cùng lúc huấn luyện lại mô hình, và bị loại khi độ tin cậy giảm "
    "quá 10 điểm hoặc lift dưới 1,2.")

d.h2("1. Đặt vấn đề")
d.h3("1.1 Bối cảnh")
d.p("Nhóm dự báo doanh thu từng tuần của quý tới cho 15.053 chuỗi sản phẩm. Mô hình cây cho ra con số nhưng khó giải thích vì sao. Luật kết hợp "
    "cho ra các câu dạng \"nếu … thì …\" mà nhà bán hàng đọc được, kèm ba con số đo độ tin được của luật:")
d.bullets(["Độ hỗ trợ (support): tỷ lệ giao dịch có cả vế trái lẫn vế phải. Luật hiếm quá thì không đáng dùng.",
           "Độ tin cậy (confidence): trong các giao dịch có vế trái, bao nhiêu phần trăm có vế phải.",
           "Lift: độ tin cậy chia tỷ lệ nền của vế phải. Lift 1 nghĩa là vế trái không nói thêm gì; lift 3 nghĩa là khả năng xảy ra vế phải cao gấp 3 lần bình thường."])
d.p("Dữ liệu VN1 không có giỏ hàng của khách, chỉ có số bán theo tuần. Vì vậy phải tự định nghĩa giao dịch và mục.")
d.h3("1.2 Câu hỏi của bài này")
d.p("Có những luật nào đủ mạnh và đủ bền để dùng cho dự báo hoặc để giải thích dự báo? Lưu luật ở đâu, theo cấu trúc nào, và cập nhật khi nào?")

d.h2("2. Dữ liệu và tài nguyên")
d.h3("2.1 Nguồn dữ liệu")
d.p("Dữ liệu lấy từ cuộc thi dự báo VN1 trên Kaggle: số lượng bán và giá bình quân theo tuần của 15.053 chuỗi, 183 tuần từ tháng 7/2020 đến đầu năm 2024.")
d.h3("2.2 Hai cách dựng giao dịch")
d.table(["", "A. Trạng thái → kết cục", "B. Sản phẩm đi kèm"],
        [["Giao dịch", "một chuỗi tại một mốc dự báo (đầu quý)", "một kho trong một tuần"],
         ["Mục", f"{base['n_items']} mục trạng thái của chuỗi tại mốc và 3 mục kết cục của 13 tuần sau mốc", "các sản phẩm có bán trong tuần đó"],
         ["Khai phá trên", f"6 mốc, cách nhau một quý, từ 12/07/2021 đến 10/10/2022,{vn(base['n_khai_pha'], 0)} giao dịch", "các tuần trước 02/01/2023, trong từng kho"],
         ["Kiểm lại trên", f"4 mốc năm 2023, {vn(base['n_kiem_tra'], 0)} giao dịch", "53 tuần từ 02/01/2023 trở đi"]],
        widths=[1.2, 3, 2.4])
d.p("Mục trạng thái được tính chỉ từ dữ liệu trước mốc, gồm:")
d.bullets(["kiểu bán: smooth, erratic, intermittent, lumpy, hàng mới (dưới 26 tuần), ngừng bán (từ 26 tuần không bán)",
           "số tuần ngừng bán gần nhất: 0, 1–3, 4–12, 13–25",
           "tuổi chuỗi: 26–52 tuần, trên 52 tuần",
           "xu hướng: doanh thu 13 tuần gần nhất so với mức 13 tuần trung bình của 52 tuần: tăng (trên 1,25 lần), giảm (dưới 0,8 lần), đi ngang",
           "giá tuần gần nhất so với trung vị giá 52 tuần: đang giảm từ 10%, đang tăng từ 10%",
           "mùa vụ quý 4 (từ 40% doanh thu rơi vào quý 4), có tuần đột biến trong 52 tuần, thuộc nhà bán hàng mã 0, thuộc top 20% doanh thu",
           "quý của 13 tuần sắp dự báo"])
d.p(f"Ba mục kết cục, đo trên 13 tuần sau mốc. Tỷ lệ nền ở năm khai phá / năm kiểm tra:")
d.bullets([f"không bán gì: {pct(base['khai_pha']['KQ: không bán'], 0)} / {pct(base['kiem_tra']['KQ: không bán'], 0)}",
           f"doanh thu tăng từ 50% so với 13 tuần trước mốc: {pct(base['khai_pha']['KQ: tăng ≥50%'], 0)} / {pct(base['kiem_tra']['KQ: tăng ≥50%'], 0)}",
           f"doanh thu giảm từ 50% (nhưng vẫn có bán): {pct(base['khai_pha']['KQ: giảm ≥50%'], 0)} / {pct(base['kiem_tra']['KQ: giảm ≥50%'], 0)}"])
d.p("Hai cặp mục trùng nghĩa đã bị bỏ trước khi khai phá: \"tuổi dưới 26 tuần\" trùng với \"hàng mới\", và \"ngừng bán từ 26 tuần\" trùng với \"kiểu ngừng bán\".")
d.h3("2.3 Tài nguyên")
d.p("Toàn bộ chạy trên CPU, dưới 1 phút. Thuật toán Apriori được viết lại bằng numpy để kiểm soát được cách đếm.")

d.h2("3. Thử nghiệm")
d.h3("3.1 Apriori")
d.p("Apriori tìm tập mục phổ biến theo từng cấp. Cấp 1 là các mục đơn có độ hỗ trợ từ ngưỡng trở lên. Cấp k chỉ được ghép từ các tập cấp k − 1 đã "
    "phổ biến, vì một tập không phổ biến thì mọi tập chứa nó cũng không phổ biến. Từ mỗi tập phổ biến X, sinh luật X → Y với Y là một mục kết cục.")
d.table(["Tham số", "Giá trị", "Lý do"],
        [["Độ hỗ trợ tối thiểu", "1%", "khoảng 450 giao dịch, đủ để con số ổn định"],
         ["Độ tin cậy tối thiểu", "30%", "kết cục \"giảm từ 50%\" chỉ có tỷ lệ nền 12%, nên ngưỡng cao hơn sẽ bỏ mất cả nhóm luật này"],
         ["Lift tối thiểu", "1,5", "vế trái phải làm khả năng xảy ra kết cục tăng ít nhất 50%"],
         ["Số mục vế trái tối đa", "3", "luật dài hơn khó đọc và ít giao dịch khớp"],
         ["Bỏ luật thừa", "luật dài hơn bị bỏ nếu độ tin cậy không hơn luật con quá 2 điểm", "giữ luật ngắn nhất nói cùng một điều"]],
        widths=[1.6, 1.4, 3.6])
fb = R["A_stats"]["frequent_by_size"]
d.p(f"Số tập phổ biến theo cấp: {fb['1']} tập 1 mục, {fb['2']} tập 2 mục, {fb['3']} tập 3 mục.")
d.h3("3.2 Luật sản phẩm đi kèm")
d.p("Với mỗi kho, mỗi tuần là một giỏ gồm các sản phẩm có bán. Độ hỗ trợ và lift được tính theo các tuần của chính kho đó và chỉ trên các tuần cả hai "
    "sản phẩm đã ra mắt. Nếu không giới hạn như vậy, hai sản phẩm cùng ra mắt một ngày sẽ có lift cao giả, vì trước ngày ra mắt cả hai đều không bán. "
    "Ngưỡng: độ hỗ trợ từ 20%, độ tin cậy từ 80%, lift từ 1,5, cặp có ít nhất 26 tuần chung; bỏ sản phẩm bán trên 90% số tuần vì luật với nó luôn đúng.")
d.h3("3.3 Kiểm tra độ bền")
d.p("Luật khai phá trên 2021–2022 được giữ nguyên, rồi đo lại độ tin cậy và lift trên 2023 mà không khai phá lại. Luật được coi là bền nếu độ tin cậy "
    "giảm không quá 10 điểm và lift năm 2023 vẫn từ 1,2. Đây cũng là luật cập nhật dùng khi đưa vào vận hành (mục 4.9).")

d.h3("3.4 So sánh Apriori với FP-Growth")
d.p("Apriori sinh tập ứng viên theo từng cấp rồi quét dữ liệu để đếm. FP-Growth nén dữ liệu thành một cây tiền tố (FP-tree) sau hai lần quét, rồi tìm tập "
    "phổ biến trên các cây điều kiện mà không sinh ứng viên. Nhóm chạy ba bản trên cùng 45.570 giao dịch: Apriori tự viết (chỉ sinh luật có vế phải là "
    "kết cục, có lọc luật thừa), Apriori và FP-Growth của thư viện mlxtend (đếm mọi tập phổ biến đến 4 mục), với minsup từ 10% xuống 0,5%.")
d.p("Ngoài độ hỗ trợ, độ tin cậy và lift, mỗi luật A → B có thêm hai độ đo không bị ảnh hưởng bởi số giao dịch không chứa A lẫn B:")
d.bullets(["Kulc(A, B) = ½ [P(B | A) + P(A | B)], từ 0 đến 1; quanh 0,5 là trung tính.",
           "IR (tỷ số mất cân bằng) = |sup(A) − sup(B)| / [sup(A) + sup(B) − sup(A ∪ B)], từ 0 đến 1; IR cao nghĩa là A hiếm hơn B nhiều, khi đó Kulc thấp không "
           "có nghĩa là luật yếu, chỉ là chiều ngược B → A yếu."])

d.h2("4. Kết quả")
d.h3(f"4.1 {len(E)} luật trạng thái → kết cục; {pct(st['share_kept'], 0)} giữ được sang 2023")
d.table(["Kết cục", "Số luật", "Độ tin cậy trung vị 2021–22", "Độ tin cậy trung vị 2023", "% luật bền"],
        [[y.replace("KQ: ", ""), str(v["n"]), pct(v["median_conf"], 0), pct(v["median_conf_new"], 0), pct(v["kept"], 0)] for y, v in st["by_consequent"].items()],
        widths=[1.8, 0.9, 1.6, 1.6, 1.0])
d.p(f"Độ tin cậy năm 2023 bám khá sát năm khai phá: trung vị chỉ giảm {vn(st['median_conf_drop'] * 100, 1)} điểm. Luật về \"không bán\" và \"giảm từ 50%\" "
    "đều bền. Các luật hỏng nằm ở nhóm \"tăng từ 50%\", và hỏng vì một lý do có thể đoán trước (mục 4.5).")
d.image(os.path.join(OUT, "fig01_on_dinh_luat.png"), 4.6, "Hình 1. Độ tin cậy khi khai phá so với khi kiểm lại trên 2023; nét đứt là đường không đổi")

AC = R["A2_so_sanh_thuat_toan"]
d.h3("4.2 Apriori và FP-Growth cho cùng tập phổ biến; FP-Growth không chậm đi khi hạ minsup")
d.table(["minsup", "Số tập phổ biến", "Apriori mlxtend (s)", "FP-Growth mlxtend (s)", "Apriori tự viết (s)", "Luật mọi vế phải (conf ≥ 30%, lift ≥ 1,5)", "Luật → kết cục, sau lọc thừa"],
        [[pct(a["minsup"], 1), vn(a["apriori_mlxtend_so_tap"], 0), vn(a["apriori_mlxtend_s"], 2), vn(a["fpgrowth_mlxtend_s"], 2), vn(a["apriori_tu_viet_s"], 1),
          vn(a["so_luat_moi_ve_phai"], 0), str(a["so_luat_kq_tu_viet"])] for a in AC], widths=[0.7, 1, 1, 1, 1, 1.5, 1.2], font=8)
d.p(f"Hai thuật toán cho đúng cùng số tập phổ biến ở mọi minsup, như lý thuyết. Khi minsup giảm từ 10% xuống 0,5%, số tập tăng "
    f"{vn(AC[-1]['apriori_mlxtend_so_tap'] / AC[0]['apriori_mlxtend_so_tap'], 0)} lần; thời gian Apriori tăng từ {vn(AC[0]['apriori_mlxtend_s'], 2)} lên "
    f"{vn(AC[-1]['apriori_mlxtend_s'], 2)} giây, còn FP-Growth giữ quanh 1 giây. Ở minsup cao, Apriori nhanh hơn vì ít ứng viên mà FP-Growth vẫn phải dựng cây. "
    "Bản tự viết chậm hơn vì đếm lại trên ma trận đầy đủ cho từng ứng viên, nhưng chỉ cần cho luật có vế phải là kết cục. Số luật tăng gần tuyến tính theo "
    "số tập phổ biến, nên minsup 1% là điểm cân bằng: đủ luật để thấy các hiện tượng, ít đủ để đọc hết.")
d.h3("4.3 Top-10 luật theo lift, kèm Kulc và IR")
T10 = E.sort_values("lift", ascending=False).head(10)
d.table(["Mã", "Luật", "Hỗ trợ", "Tin cậy", "Lift", "Kulc", "IR"],
        [[r.luat_id, f"{r.antecedent} → {r.consequent.replace('KQ: ', '')}", pct(r.support, 1), pct(r.confidence, 0), vn(r.lift, 2), vn(r.kulc, 2), vn(r.ir, 2)]
         for r in T10.itertuples()], widths=[0.6, 3.9, 0.6, 0.6, 0.5, 0.5, 0.5], font=7.5)
d.p("Lift xếp hạng gần như ngược với độ phổ biến: luật lift cao nhất thường có vế trái hiếm (IR 0,7–0,9), nên Kulc chỉ 0,2–0,4. Luật duy nhất vừa có lift "
    "cao vừa có Kulc trên 0,6 là \"Kiểu: ngừng bán → không bán\" (IR 0,43): vế trái đủ phổ biến và chiều ngược cũng đúng ở mức vừa phải, tức gần một nửa số "
    "chuỗi không bán quý tới là chuỗi đã ngừng bán từ trước. Hai luật về nhà bán hàng mã 0 nằm trong top-10 theo lift nhưng không qua bước kiểm tra độ bền "
    "(mục 4.5), cho thấy lift cao chưa đủ để dùng. Luật thừa đã bị lọc trước: một luật dài chỉ được giữ khi hơn luật con của nó quá 2 điểm độ tin cậy. Ví dụ \"Kiểu: hàng mới & "
    "Ngừng bán 13–25 tuần → không bán\" (72%) được giữ cạnh \"Ngừng bán 13–25 tuần → không bán\" (64%) vì thêm mục \"hàng mới\" tăng 9 điểm.")


def rule_rows(y, k=6):
    x = E[E["consequent"] == y].sort_values(["confidence", "support"], ascending=False).head(k)
    return [[r.luat_id, r.antecedent, pct(r.support, 1), pct(r.confidence, 0), vn(r.lift, 2), pct(r.confidence_new, 0), vn(r.lift_new, 2)] for r in x.itertuples()]


H = ["Mã", "Vế trái", "Hỗ trợ", "Tin cậy", "Lift", "Tin cậy 2023", "Lift 2023"]
W = [0.7, 3.2, 0.7, 0.7, 0.6, 0.8, 0.7]
d.h3("4.4 Ngừng bán càng lâu, quý sau càng chắc không bán")
d.table(H, rule_rows("KQ: không bán", 7), widths=W, font=8)
d.p(f"Tỷ lệ nền của \"quý tới không bán gì\" là {pct(base['khai_pha']['KQ: không bán'], 0)}. Chuỗi đã ngừng 13–25 tuần thì tỷ lệ này lên "
    f"{pct(E.loc[E['antecedent'] == 'Ngừng bán 13–25 tuần', 'confidence'].iloc[0], 0)}, ngừng từ 26 tuần thì lên {pct(r_dorm['confidence'], 0)}. "
    "Luật này khớp với cách bản cuối đang làm: chuỗi ngừng bán 26 tuần được dự báo bằng 0. Luật cho thêm một bậc ở giữa: hàng mới đã ngừng 13–25 tuần "
    "cũng rất có thể đã bị bỏ, dù chưa đủ 26 tuần.")
d.h3("4.5 Mức bán hồi về mức cũ: vừa giảm thì hay tăng lại, vừa tăng thì hay giảm lại")
d.table(H, rule_rows("KQ: giảm ≥50%", 4) + rule_rows("KQ: tăng ≥50%", 8), widths=W, font=8)
d.p("Hai nhóm luật này là hai mặt của một hiện tượng. Chuỗi có 13 tuần gần nhất thấp hơn mức thường (xu hướng giảm) thì quý sau tăng lại từ 50% với "
    "khả năng gấp đôi bình thường; chuỗi có 13 tuần gần nhất cao hơn mức thường thì quý sau giảm từ 50% với khả năng gần gấp ba. Với chuỗi mùa vụ, "
    "đây chính là mùa cao điểm đi qua. Hệ quả cho dự báo: lấy 13 tuần gần nhất làm mức nền (như naive và trung bình 13 tuần) sẽ sai theo hướng có thể "
    "đoán trước; mức nền nên kéo về trung bình dài hơn. Mô hình cây đã có cả trung bình 13 lẫn 52 tuần làm đặc trưng nên có thể học được điều này.")
d.p("Luật hỏng rõ nhất là \"nhà bán hàng mã 0 → tăng từ 50%\": độ tin cậy 69% khi khai phá nhưng chỉ 14% năm 2023. Năm 2022 nhà bán hàng này kết thúc "
    "giai đoạn số liệu phẳng, nên số liệu nhảy lên; sang 2023 hết hiện tượng đó. Đây đúng là kiểu luật mà bước kiểm tra độ bền phải loại.")
d.image(os.path.join(OUT, "fig02_top_lift.png"), 5.6, "Hình 2. Các luật có lift cao nhất theo từng kết cục")
d.h3(f"4.6 Luật sản phẩm đi kèm: {vn(B['n_rules'], 0)} luật, nhưng chỉ {pct(B['share_kept_2023'], 0)} còn đúng năm 2023")
alive = P["confidence_new"].notna().mean()
d.table(["Chỉ số", "Giá trị"],
        [["Số luật / số kho / số nhà bán hàng", f"{vn(B['n_rules'], 0)} / {B['n_warehouses']} / {B['n_clients']}"],
         ["Số sản phẩm xuất hiện trong luật", vn(B["n_products_in_rules"], 0)],
         ["Độ hỗ trợ / độ tin cậy / lift trung vị khi khai phá", f"{pct(B['median_support'], 0)} / {pct(B['median_conf'], 0)} / {vn(B['median_lift'], 2)}"],
         ["% luật mà sản phẩm vế trái còn bán năm 2023", pct(alive, 0)],
         ["Độ tin cậy trung vị năm 2023 (luật còn đo được)", pct(B["median_conf_new"], 0)],
         ["% luật bền (độ tin cậy giảm ≤ 10 điểm, lift ≥ 1,2)", pct(B["share_kept_2023"], 1)],
         ["Nhà bán hàng có nhiều luật nhất", ", ".join(f"mã {k}: {vn(v, 0)}" for k, v in list(B["rules_per_client"].items())[:3])]],
        widths=[3.6, 2.4])
d.p(f"Luật sản phẩm có độ tin cậy cao lúc khai phá, nhưng phần lớn chỉ phản ánh hai sản phẩm cùng đang ở giai đoạn bán chạy. Sang năm sau, "
    f"{pct(1 - alive, 0)} số luật có sản phẩm vế trái không bán nữa, và ở các luật còn lại lift về gần 1 vì cả hai sản phẩm bán gần như mọi tuần. "
    "Các mã sản phẩm lại ẩn danh, nên luật cũng không giải thích được bằng ngành hàng. Nhóm không dùng loại luật này cho dự báo.")
if A3:
    d.h3("4.7 Dùng luật \"→ không bán\" để sửa dự báo của bản cuối")
    d.table(["Mốc", "Số chuỗi đặt về 0", "% dự báo bị xóa", "% doanh thu thật của các chuỗi đó"],
            [[c["moc"], vn(c["so_chuoi_dat_0"], 0), pct(c["du_bao_bi_xoa_pct"], 2), pct(c["doanh_thu_that_cua_chuoi_bi_xoa_pct"], 2)] for c in A3["chi_tiet"]],
            widths=[1.4, 1.6, 1.4, 2.2])
    better = A3["vn1_sau"] < A3["vn1_truoc"]
    d.p(f"Luật dùng: {'; '.join(A3['rules'])}. Điểm VN1 trung bình bốn quý 2023 {'giảm' if better else 'đổi'} từ {vn(A3['vn1_truoc'] * 100, 2)} "
        f"{'xuống' if better else 'thành'} {vn(A3['vn1_sau'] * 100, 2)}. "
        + ("Mức thay đổi rất nhỏ vì bản cuối vốn đã dự báo 0 cho chuỗi ngừng bán 26 tuần, đúng như luật mạnh nhất nói. Luật vì vậy có giá trị chủ yếu "
           "để giải thích và kiểm tra chéo mô hình, chưa phải để sửa số." if abs(A3['vn1_sau'] - A3['vn1_truoc']) < 0.003 else
           "Luật vì vậy có thể dùng làm bước hậu xử lý sau mô hình."))
n_ = "4.8" if A3 else "4.7"
d.h3(f"{n_} Cách lưu luật")
d.p("Luật được lưu trong kho dữ liệu, nối vào lược đồ hình sao của BT7 qua ba bảng. Bảng chiều dim_luat giữ mỗi luật của mỗi phiên bản một dòng, nên luật "
    "cũ không bị ghi đè và luôn biết dự báo nào dùng luật nào. Định nghĩa đầy đủ ở reports/luat_ket_hop/rules_schema.sql.")
d.table(["Bảng", "Một dòng là", "Cột chính"],
        [["dim_luat", "một luật trong một phiên bản", "luat_id, phien_ban, loai, ve_trai, ve_phai, do_ho_tro, do_tin_cay, lift, cửa sổ khai phá, hieu_luc_tu, hieu_luc_den, trang_thai, tham_so"],
         ["fact_luat_theo_doi", "một luật trong một kỳ kiểm tra", "luat_id, tuan_id, so_khop, so_dung, do_tin_cay_ky, lift_ky"],
         ["bridge_chuoi_luat", "một chuỗi khớp một luật tại một mốc", "chuoi_id, luat_id, moc_tuan_id"]],
        widths=[1.5, 1.8, 3.3])
d.bullets(["Vế trái lưu dạng văn bản các mục sắp theo chữ cái, nối bằng \" & \", nên cùng một luật luôn có cùng chuỗi ký tự; luat_id là mã băm của (vế trái, vế phải, loại).",
           "Trạng thái: dang_dung (được dùng làm đặc trưng và để giải thích), theo_doi (mới, chưa qua một quý kiểm tra), loai_bo (giữ lại để tra cứu, không dùng).",
           "Song song với bảng, mỗi phiên bản xuất một file luat_trang_thai.csv kèm tham số khai phá, để đọc được mà không cần vào kho dữ liệu.",
           "bridge_chuoi_luat cho phép bảng điều khiển hiện lý do bên cạnh con số dự báo, ví dụ \"chuỗi này đã ngừng 18 tuần; 65% chuỗi như vậy không bán quý sau\"."])
n2 = "4.9" if A3 else "4.8"
d.h3(f"{n2} Kế hoạch cập nhật")
d.table(["Khi nào", "Làm gì", "Tiêu chí"],
        [["Mỗi quý, cùng lúc huấn luyện lại mô hình", "khai phá lại trên cửa sổ trượt 2 năm gần nhất, tạo phiên bản mới", "cùng tham số; luật mới vào trạng thái theo_doi"],
         ["Cuối mỗi quý, khi đủ 13 tuần thực tế", "đo lại mọi luật đang dùng trên quý vừa xong, ghi fact_luat_theo_doi", "độ tin cậy giảm ≤ 10 điểm và lift ≥ 1,2 thì giữ; luật theo_doi đạt thì lên dang_dung"],
         ["Hai quý liền không đạt", "chuyển loai_bo, đóng hieu_luc_den", "không xóa dòng"],
         ["Ngoài lịch", "khai phá lại ngay", "khi vòng giám sát của BT7 yêu cầu huấn luyện lại (PSI > 0,25), hoặc hơn 30% luật đang dùng hỏng trong một quý"],
         ["Mỗi năm", "xem lại tham số và danh sách mục", "thêm mục mới nếu có dữ liệu mới (ví dụ khuyến mãi, tồn kho)"]],
        widths=[1.8, 2.4, 2.6])
d.p("Theo luật này, nếu áp dụng ngay từ đầu năm 2023 thì các luật về nhà bán hàng mã 0 bị loại sau quý đầu tiên, còn hầu hết luật \"không bán\" và "
    "\"hồi về mức cũ\" được giữ nguyên cả năm.")
n3 = "4.10" if A3 else "4.9"
d.h3(f"{n3} Tổng kết")
d.p(f"**Kết luận.** Luật trạng thái → kết cục bền qua năm ({pct(st['share_kept'], 0)} luật giữ được) và cho hai thông tin dùng được: chuỗi ngừng bán càng lâu thì "
    "quý sau càng chắc không bán, và mức bán hồi về mức cũ sau một quý tăng hay giảm mạnh. Luật sản phẩm đi kèm không bền nên không dùng. Luật được lưu "
    "có phiên bản trong kho dữ liệu và cập nhật mỗi quý cùng mô hình.")
d.p("**Giới hạn.** Không có giỏ hàng thật của khách, nên đây không phải phân tích giỏ hàng đúng nghĩa. Ngưỡng của các mục (1,25 lần, 10% giá…) là chọn tay. "
    "Luật mô tả tương quan, không nói được nguyên nhân.")
d.p("**Việc tiếp theo.**")
d.bullets(["Đưa cờ \"khớp luật hồi về mức cũ\" vào mô hình cây làm đặc trưng, chấm theo luật của BT6.",
           "Dùng luật hồi về mức cũ để chỉnh mức nền của naive và trung bình 13 tuần trong bản trộn.",
           "Hiện lý do theo luật bên cạnh dự báo trên bảng điều khiển cho nhà bán hàng."])
print(d.save("VN1 – BT9 Luật kết hợp cho thấy chuỗi ngừng bán lâu thì quý sau gần như không bán và mức bán hồi về mức cũ.docx"))
