# -*- coding: utf-8 -*-
"""Tạo dự án Power BI (.pbip: mô hình TMDL + báo cáo PBIR) cho ứng dụng BI giám sát CLDL và dashboard KPI của DS317 (VN1).
Chạy:  python tao_pbip_bi.py <thư mục bi_giam_sat>
Độ đo lấy thẳng từ các khối ```DAX trong HUONG_DAN_BI.md để hai nơi luôn khớp.
Chạy lại sẽ xóa và ghi đè hai thư mục .SemanticModel và .Report (mọi chỉnh sửa trong đó sẽ mất)."""
import json
import re
import shutil
import sys
import uuid
from pathlib import Path

import pyarrow.parquet as pq

GOC = Path(sys.argv[1])
TEN = "DS317_VN1_BI"
THU_MUC_MAY = r"C:\Users\Public\Documents\UIT\UIT\DS317\VN1\bi_giam_sat\du_lieu" + "\\"
NS = uuid.UUID("3a7c51d2-0d31-4b7e-8c1f-d5317b100001")
MS = "https://developer.microsoft.com/json-schemas/fabric"

XANH, CAM, DO, XAM, CHINH, PHU = "#1E7B45", "#B86E00", "#B42318", "#8C8C8C", "#1F5A96", "#9DB9D8"


def tag(*k):
    return str(uuid.uuid5(NS, "/".join(map(str, k))))


def vid(*k):
    return uuid.uuid5(NS, "v/" + "/".join(map(str, k))).hex[:20]


def q(ten):
    return ten if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", ten) else "'" + ten.replace("'", "''") + "'"


def ghi(p, noi_dung):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(noi_dung, str):
        noi_dung = json.dumps(noi_dung, ensure_ascii=False, indent=2)
    p.write_text(noi_dung, encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- measure
md = (GOC / "HUONG_DAN_BI.md").read_text(encoding="utf-8")
MEASURE = []
for khoi in re.findall(r"```DAX\n(.*?)```", md, flags=re.S):
    dong = khoi.rstrip("\n").split("\n")
    ten, _, bt = dong[0].partition("=")
    bt_dong = ([bt.strip()] if bt.strip() else []) + dong[1:]
    MEASURE.append((ten.strip(), [d.rstrip() for d in bt_dong]))

DIEM = "0.0000"
DINH_DANG = {
    "Điểm CLDL": DIEM, "Số ô không đạt": "#,0", "Ngưỡng cảnh báo": "0.00", "Mục tiêu CLDL": "0.00",
    "Đầy đủ": DIEM, "Duy nhất": DIEM, "Hợp lệ": DIEM, "Nhất quán": DIEM, "Kịp thời": DIEM, "Chính xác": DIEM,
    "Điểm CLDL trung bình": DIEM, "Số tuần dưới ngưỡng": "#,0",
    "M2": "0.000", "M1": "0.000", "M1 V1": "0.000", "M1 V2": "0.000", "Chênh lệch M1 V2 - V1": "+0.000;-0.000;0.000",
    "Sperf": "0.000", "Ssan": "0.000", "VN1 cấu hình": "0.0", "Trôi dữ liệu s_troi": "0.000",
    "Doanh thu": "#,0", "Doanh thu cùng kỳ năm trước": "#,0", "K1 Tăng trưởng cùng kỳ": "+0.0%;-0.0%;0.0%",
    "K2 Tỷ trọng sản phẩm mới": "0.0%", "K3 Tỷ lệ chuỗi ngủ đông": "0.0%",
    "Doanh thu dự báo": "#,0", "Doanh thu dự báo naive": "#,0", "Doanh thu thực tế kỳ dự báo": "#,0",
    "Điểm VN1 một kỳ": "0.000", "Điểm VN1 naive một kỳ": "0.000",
    "Giá trị chỉ số": "0.0000", "Số lần vượt ngưỡng": "0", "Vượt ngưỡng ở mốc gần nhất": "0",
    "F1 lần vượt": "0", "F2 lần vượt": "0", "F3 lần vượt": "0", "F4 lần vượt": "0",
    "K4 Điểm VN1 dự báo": "0.0", "Điểm VN1 naive": "0.0", "K5 Bias% dự báo": "+0.0%;-0.0%;0.0%",
}


def thu_muc_measure(ten):
    if ten.startswith(("M1", "M2", "Chênh", "Sperf", "Ssan", "VN1 cấu", "Trôi")):
        return "2. AccTEMPO"
    if ten.startswith(("Giá trị chỉ số", "Số lần", "Vượt", "F1", "F2", "F3", "F4")) or ten == "Màu kiểu hỏng":
        return "4. Bốn kiểu hỏng"
    if ten.startswith(("K", "Doanh", "Điểm VN1")):
        return "3. KPI doanh thu"
    return "1. Chất lượng dữ liệu"


ten_measure = [m[0] for m in MEASURE]
assert len(ten_measure) == len(set(ten_measure)), "trùng tên measure"
for t in ten_measure:
    assert t in DINH_DANG or t.startswith("Màu") or t.endswith(("Trạng thái", "Màu")), t

# ---------------------------------------------------------------- mô hình
BANG = ["fact_doanh_thu", "fact_cldl", "dim_thoi_gian", "dim_san_pham", "dim_kho", "dim_nha_ban_hang", "dim_kieu_ban",
        "dim_khia_canh", "dim_phien_ban", "cldl_luat", "acctempo", "giam_sat_kieu_hong"]
CONG_DON = {("fact_doanh_thu", c) for c in ("doanh_so", "doanh_thu", "co_ban", "du_bao_doanh_thu", "du_bao_naive")} | \
           {("fact_cldl", "dat"), ("fact_cldl", "tong")}
AN = {("fact_doanh_thu", c) for c in ("ma_tuan", "ma_nha_ban_hang", "ma_kho", "ma_san_pham", "ma_kieu_ban")} | \
     {("fact_cldl", c) for c in ("ma_tuan", "ma_nha_ban_hang", "ma_khia_canh", "phien_ban")}
SAP_XEP_THEO = {("dim_thoi_gian", "ten_quy"): "quy", ("dim_thoi_gian", "ten_thang"): "thang",
                ("dim_nha_ban_hang", "nha_ban_hang"): "ma_nha_ban_hang", ("dim_khia_canh", "khia_canh"): "thu_tu",
                ("dim_kieu_ban", "kieu_ban"): "ma_kieu_ban", ("dim_phien_ban", "phien_ban"): "thu_tu_phien_ban",
                ("cldl_luat", "ma_luat"): "thu_tu_luat", ("acctempo", "mo_hinh"): "thu_tu_mo_hinh", ("giam_sat_kieu_hong", "ten_moc"): "thu_tu_moc",
                ("giam_sat_kieu_hong", "chi_so"): "thu_tu_chi_so"}
DINH_DANG_COT = {("fact_doanh_thu", "doanh_thu"): "#,0.00", ("fact_doanh_thu", "gia"): "#,0.00",
                 ("cldl_luat", "ty_le_vi_pham"): "0.00%", ("cldl_luat", "vi_pham"): "#,0", ("cldl_luat", "tong_kiem_tra"): "#,0"}
KIEU = {"int32": "int64", "int64": "int64", "double": "double", "string": "string",
        "large_string": "string", "date32[day]": "dateTime"}
QUAN_HE = [("fact_doanh_thu", "ma_tuan", "dim_thoi_gian", "ma_tuan"),
           ("fact_doanh_thu", "ma_san_pham", "dim_san_pham", "ma_san_pham"),
           ("fact_doanh_thu", "ma_kho", "dim_kho", "ma_kho"),
           ("fact_doanh_thu", "ma_nha_ban_hang", "dim_nha_ban_hang", "ma_nha_ban_hang"),
           ("fact_doanh_thu", "ma_kieu_ban", "dim_kieu_ban", "ma_kieu_ban"),
           ("fact_cldl", "ma_tuan", "dim_thoi_gian", "ma_tuan"),
           ("fact_cldl", "ma_nha_ban_hang", "dim_nha_ban_hang", "ma_nha_ban_hang"),
           ("fact_cldl", "ma_khia_canh", "dim_khia_canh", "ma_khia_canh"),
           ("fact_cldl", "phien_ban", "dim_phien_ban", "phien_ban")]

SM = GOC / f"{TEN}.SemanticModel"
RP = GOC / f"{TEN}.Report"
for p in (SM, RP):
    if p.exists():
        shutil.rmtree(p)

ghi(SM / "definition.pbism", {"$schema": f"{MS}/item/semanticModel/definitionProperties/1.0.0/schema.json",
                              "version": "4.2", "settings": {"qnaEnabled": False}})
ghi(SM / ".platform", {"$schema": f"{MS}/gitIntegration/platformProperties/2.0.0/schema.json",
                       "metadata": {"type": "SemanticModel", "displayName": TEN},
                       "config": {"version": "2.0", "logicalId": tag("sm")}})
ghi(SM / "definition/database.tmdl", "database\n\tcompatibilityLevel: 1567\n\n")
tat_ca_bang = BANG + ["_Measure"]
ghi(SM / "definition/model.tmdl",
    "model Model\n\tculture: en-US\n\tdefaultPowerBIDataSourceVersion: powerBI_V3\n\tsourceQueryCulture: en-US\n"
    "\tdataAccessOptions\n\t\tlegacyRedirects\n\t\treturnErrorValuesAsNull\n\n"
    "annotation __PBI_TimeIntelligenceEnabled = 0\n\n"
    f"annotation PBI_QueryOrder = {json.dumps(['ThuMucDuLieu'] + tat_ca_bang, ensure_ascii=False)}\n\n"
    + "".join(f"ref table {q(b)}\n" for b in tat_ca_bang) + "\n")
ghi(SM / "definition/expressions.tmdl",
    f'expression ThuMucDuLieu = "{THU_MUC_MAY}" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]\n'
    f"\tlineageTag: {tag('expr', 'ThuMucDuLieu')}\n\n\tannotation PBI_ResultType = Text\n\n")

COT = {}
for b in BANG:
    COT[b] = list(pq.read_schema(GOC / "du_lieu" / f"{b}.parquet").names)
for f, fc, t, tc in QUAN_HE:
    assert fc in COT[f] and tc in COT[t], (f, fc, t, tc)
ghi(SM / "definition/relationships.tmdl", "".join(
    f"relationship {tag('rel', f, fc)}\n\tfromColumn: {f}.{fc}\n\ttoColumn: {t}.{tc}\n\n" for f, fc, t, tc in QUAN_HE))

for b in BANG:
    sch = pq.read_schema(GOC / "du_lieu" / f"{b}.parquet")
    s = [f"table {q(b)}", f"\tlineageTag: {tag('t', b)}", ""]
    for ten, kieu in zip(sch.names, sch.types):
        dt = KIEU[str(kieu)]
        s += [f"\tcolumn {q(ten)}", f"\t\tdataType: {dt}"]
        if dt == "dateTime":
            s.append("\t\tformatString: dd/mm/yyyy")
        elif (b, ten) in DINH_DANG_COT:
            s.append(f"\t\tformatString: {DINH_DANG_COT[(b, ten)]}")
        elif dt == "int64":
            s.append("\t\tformatString: 0")
        elif dt == "double":
            s.append("\t\tformatString: 0.000")
        if (b, ten) in AN:
            s.append("\t\tisHidden")
        s += [f"\t\tlineageTag: {tag('c', b, ten)}",
              f"\t\tsummarizeBy: {'sum' if (b, ten) in CONG_DON else 'none'}",
              f"\t\tsourceColumn: {ten}"]
        if (b, ten) in SAP_XEP_THEO:
            s.append(f"\t\tsortByColumn: {SAP_XEP_THEO[(b, ten)]}")
        s += ["", "\t\tannotation SummarizationSetBy = User", ""]
        if dt == "dateTime":
            s += ["\t\tannotation UnderlyingDateTimeDataType = Date", ""]
    s += [f"\tpartition {q(b)} = m", "\t\tmode: import", "\t\tsource =",
          "\t\t\t\tlet",
          f'\t\t\t\t    Nguon = Parquet.Document(File.Contents(ThuMucDuLieu & "{b}.parquet"))',
          "\t\t\t\tin", "\t\t\t\t    Nguon", "",
          "\tannotation PBI_ResultType = Table", ""]
    ghi(SM / f"definition/tables/{b}.tmdl", "\n".join(s) + "\n")

s = ["table _Measure", f"\tlineageTag: {tag('t', '_Measure')}", ""]
for ten, dong in MEASURE:
    if len(dong) == 1:
        s.append(f"\tmeasure {q(ten)} = {dong[0]}")
    else:
        s.append(f"\tmeasure {q(ten)} =")
        s += ["\t\t\t" + d for d in dong if d.strip()]
    if ten in DINH_DANG:
        s.append(f"\t\tformatString: {DINH_DANG[ten]}")
    s += [f"\t\tdisplayFolder: {thu_muc_measure(ten)}", f"\t\tlineageTag: {tag('m', ten)}", ""]
s += ["\tcolumn An", "\t\tdataType: int64", "\t\tisHidden", "\t\tformatString: 0",
      f"\t\tlineageTag: {tag('c', '_Measure', 'An')}", "\t\tsummarizeBy: none", "\t\tsourceColumn: An", "",
      "\t\tannotation SummarizationSetBy = User", "",
      "\tpartition _Measure = m", "\t\tmode: import", "\t\tsource =",
      "\t\t\t\tlet", "\t\t\t\t    Nguon = #table(type table [An = Int64.Type], {})", "\t\t\t\tin", "\t\t\t\t    Nguon", "",
      "\tannotation PBI_ResultType = Table", ""]
ghi(SM / "definition/tables/_Measure.tmdl", "\n".join(s) + "\n")

# ---------------------------------------------------------------- báo cáo
VC = f"{MS}/item/report/definition/visualContainer/2.7.0/schema.json"


def lit(v):
    if isinstance(v, bool):
        return {"expr": {"Literal": {"Value": "true" if v else "false"}}}
    if isinstance(v, (int, float)):
        return {"expr": {"Literal": {"Value": f"{v}D"}}}
    return {"expr": {"Literal": {"Value": "'" + v.replace("'", "''") + "'"}}}


def mau(hex_):
    return {"solid": {"color": lit(hex_)}}


def cot(bang, ten):
    assert ten in COT[bang], (bang, ten)
    return {"Column": {"Expression": {"SourceRef": {"Entity": bang}}, "Property": ten}}


def mea(ten):
    assert ten in ten_measure, ten
    return {"Measure": {"Expression": {"SourceRef": {"Entity": "_Measure"}}, "Property": ten}}


def proj(f, active=None):
    k = "Column" if "Column" in f else "Measure"
    bang = f[k]["Expression"]["SourceRef"]["Entity"]
    ten = f[k]["Property"]
    p = {"field": f, "queryRef": f"{bang}.{ten}", "nativeQueryRef": ten}
    if active is not None:
        p["active"] = active
    return p


def tieu_de(chu, co=12):
    return {"title": [{"properties": {"show": lit(True), "text": lit(chu), "fontSize": lit(co)}}]}


def visual(trang, khoa, x, y, w, h, kieu, vai=None, sap=None, objects=None, vco=None, loc=None):
    ten = vid(trang, khoa)
    v = {"visualType": kieu}
    if vai:
        qs = {}
        for role, fs in vai.items():
            qs[role] = {"projections": [proj(f, True if role in ("Category", "Rows") or (kieu == "slicer") else None)
                                        for f in fs]}
        v["query"] = {"queryState": qs}
        if sap:
            v["query"]["sortDefinition"] = {"sort": [{"field": f, "direction": d} for f, d in sap]}
    if objects:
        v["objects"] = objects
    if vco:
        v["visualContainerObjects"] = vco
    v["drillFilterOtherVisuals"] = True
    d = {"$schema": VC, "name": ten,
         "position": {"x": x, "y": y, "z": 0, "height": h, "width": w, "tabOrder": 0},
         "visual": v}
    if loc:
        d["filterConfig"] = {"filters": loc}
    return ten, d


def loc_in(trang, khoa, bang, ten, gia_tri):
    return {"name": vid(trang, "loc", khoa), "field": cot(bang, ten), "type": "Categorical",
            "filter": {"Version": 2, "From": [{"Name": "t", "Entity": bang, "Type": 0}],
                       "Where": [{"Condition": {"In": {
                           "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "t"}}, "Property": ten}}],
                           "Values": [[{"Literal": {"Value": "'" + g + "'"}}] for g in gia_tri]}}}]},
            "howCreated": "User"}


def loc_top(trang, khoa, bang, ten, m, n):
    return {"name": vid(trang, "loc_top", khoa), "field": cot(bang, ten), "type": "TopN",
            "filter": {"Version": 2, "From": [
                {"Name": "subquery", "Expression": {"Subquery": {"Query": {
                    "Version": 2,
                    "From": [{"Name": "d", "Entity": bang, "Type": 0}, {"Name": "m", "Entity": "_Measure", "Type": 0}],
                    "Select": [{"Column": {"Expression": {"SourceRef": {"Source": "d"}}, "Property": ten}, "Name": "field"}],
                    "OrderBy": [{"Direction": 2, "Expression": {"Measure": {"Expression": {"SourceRef": {"Source": "m"}},
                                                                            "Property": m}}}],
                    "Top": n}}}, "Type": 2},
                {"Name": "d", "Entity": bang, "Type": 0}],
                "Where": [{"Condition": {"In": {
                    "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "d"}}, "Property": ten}}],
                    "Table": {"SourceRef": {"Source": "subquery"}}}}}]},
            "howCreated": "User"}


def slicer(trang, khoa, x, y, w, h, bang, ten, nhan, mot_gia_tri=False, mac_dinh=None):
    obj = {"data": [{"properties": {"mode": lit("Dropdown")}}],
           "header": [{"properties": {"show": lit(True), "text": lit(nhan)}}]}
    if mot_gia_tri:
        obj["selection"] = [{"properties": {"singleSelect": lit(True)}}]
    if mac_dinh is not None:
        obj["general"] = [{"properties": {"filter": {"filter": {
            "Version": 2, "From": [{"Name": "t", "Entity": bang, "Type": 0}],
            "Where": [{"Condition": {"In": {
                "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "t"}}, "Property": ten}}],
                "Values": [[{"Literal": {"Value": mac_dinh}}]]}}}]}}}}]
    return visual(trang, khoa, x, y, w, h, "slicer", {"Values": [cot(bang, ten)]}, objects=obj,
                  vco={"title": [{"properties": {"show": lit(False)}}]})


def the(trang, khoa, x, y, w, h, m, co=20, mau_m=None, tieu=None, nhan=True):
    lab = {"fontSize": lit(co)}
    if mau_m:
        lab["color"] = {"solid": {"color": {"expr": mea(mau_m)}}}
    obj = {"labels": [{"properties": lab}], "categoryLabels": [{"properties": {"show": lit(nhan), "fontSize": lit(9)}}],
           "wordWrap": [{"properties": {"show": lit(True)}}]}
    vco = tieu_de(tieu, 10) if tieu else None
    return visual(trang, khoa, x, y, w, h, "card", {"Values": [mea(m)]}, objects=obj, vco=vco)


def hop_chu(trang, khoa, x, y, w, h, doan):
    paras = []
    for d in doan:
        if isinstance(d, tuple):
            dau, than, kieu = d[0], d[1], d[2] if len(d) > 2 else {}
            runs = [{"value": dau, "textStyle": {"fontWeight": "bold", **kieu}}]
            if than:
                runs.append({"value": than, "textStyle": dict(kieu)})
        else:
            runs = [{"value": d, "textStyle": {"fontSize": "9pt"}}]
        paras.append({"textRuns": runs})
    return visual(trang, khoa, x, y, w, h, "textbox", objects={"general": [{"properties": {"paragraphs": paras}}]})


def duong_tham_chieu(truc, gia_tri, nhan, mau_):
    return {truc: [{"properties": {"show": lit(True), "displayName": lit(nhan), "value": lit(gia_tri),
                                   "lineColor": mau(mau_), "style": lit("dashed"), "transparency": lit(0),
                                   "dataLabelShow": lit(True), "dataLabelColor": mau(mau_)},
                    "selector": {"id": "1"}}]}


KHONG_TIEU_DE_CHU_GIAI = {"legend": [{"properties": {"showTitle": lit(False), "position": lit("Top")}}]}
TRANG = []

# ===================================================================== Trang 1: giám sát CLDL
P = "giam_sat_cldl"
v = []
v.append(hop_chu(P, "tieu_de", 16, 2, 690, 64, [
    ("Giám sát chất lượng dữ liệu đầu vào VN1", "", {"fontSize": "15pt"}),
    "6 khía cạnh theo tuần, mức ô chuỗi × tuần. Xanh ≥ 0,99 · cam 0,95 đến 0,99 · đỏ < 0,95 (chặn nạp, xử lý lại)."]))
v.append(slicer(P, "pb", 716, 6, 176, 56, "dim_phien_ban", "phien_ban", "Phiên bản dữ liệu", True, "'Sạch'"))
v.append(slicer(P, "nam", 900, 6, 176, 56, "dim_thoi_gian", "nam", "Năm"))
v.append(slicer(P, "nbh", 1084, 6, 180, 56, "dim_nha_ban_hang", "nha_ban_hang", "Nhà bán hàng"))
the_kc = [("Đầy đủ", "Màu Đầy đủ"), ("Duy nhất", "Màu Duy nhất"), ("Hợp lệ", "Màu Hợp lệ"), ("Nhất quán", "Màu Nhất quán"),
          ("Kịp thời", "Màu Kịp thời"), ("Chính xác", "Màu Chính xác"), ("Điểm CLDL trung bình", "Màu Điểm CLDL trung bình")]
W7 = (1248 - 6 * 8) / 7
for i, (m, mm) in enumerate(the_kc):
    v.append(the(P, f"kc_{i}", round(16 + i * (W7 + 8)), 70, round(W7), 84, m, co=20, mau_m=mm))
obj_line = {"valueAxis": [{"properties": {"start": lit(0.9), "end": lit(1.0), "showAxisTitle": lit(False)}}],
            "categoryAxis": [{"properties": {"showAxisTitle": lit(False)}}],
            **KHONG_TIEU_DE_CHU_GIAI, **duong_tham_chieu("y1AxisReferenceLine", 0.95, "Ngưỡng 0,95", DO)}
v.append(visual(P, "duong", 16, 162, 1248, 272, "lineChart",
                {"Category": [cot("dim_thoi_gian", "ma_tuan")], "Series": [cot("dim_khia_canh", "khia_canh")],
                 "Y": [mea("Điểm CLDL")]},
                sap=[(cot("dim_thoi_gian", "ma_tuan"), "Ascending")], objects=obj_line,
                vco=tieu_de("Điểm theo tuần của 6 khía cạnh (trục từ 0,90); đường đỏ là ngưỡng cảnh báo")))
obj_mt = {"values": [{"properties": {"backColor": {"solid": {"color": {"expr": mea("Màu ô CLDL")}}}},
                      "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}],
                                   "metadata": "_Measure.Điểm CLDL"}}],
          "subTotals": [{"properties": {"rowSubtotals": lit(False), "columnSubtotals": lit(False)}}],
          "columnHeaders": [{"properties": {"fontSize": lit(8)}}], "rowHeaders": [{"properties": {"fontSize": lit(8)}}]}
obj_mt["values"].insert(0, {"properties": {"fontSize": lit(8)}})
v.append(visual(P, "nhiet", 16, 442, 948, 270, "pivotTable",
                {"Rows": [cot("dim_khia_canh", "khia_canh")], "Columns": [cot("dim_thoi_gian", "ten_quy")],
                 "Values": [mea("Điểm CLDL")]}, objects=obj_mt,
                vco=tieu_de("Điểm theo quý: ô tô màu theo ngưỡng")))
v.append(visual(P, "nbh_loi", 972, 442, 292, 270, "clusteredBarChart",
                {"Category": [cot("dim_nha_ban_hang", "nha_ban_hang")], "Y": [mea("Số ô không đạt")]},
                sap=[(mea("Số ô không đạt"), "Descending")],
                objects={"dataPoint": [{"properties": {"fill": mau(CHINH)}}],
                         "labels": [{"properties": {"show": lit(True)}}]},
                vco=tieu_de("10 nhà bán hàng nhiều ô không đạt nhất", 11),
                loc=[loc_top(P, "nbh", "dim_nha_ban_hang", "nha_ban_hang", "Số ô không đạt", 10)]))
TRANG.append((P, "1. Giám sát CLDL", v, []))

# ===================================================================== Trang 2: AccTEMPO
P = "acctempo"
v = []
v.append(hop_chu(P, "tieu_de", 16, 2, 870, 64, [
    ("Chỉ số kiểu AccTEMPO: dữ liệu có phù hợp cho dự báo không", "", {"fontSize": "15pt"}),
    "M3 = Sperf^0,6 · Ssan+^0,4 cho mỗi (phiên bản, mô hình, mốc); M2 gộp theo mô hình; M1 = Σ wp · M2 với wp = 0,4; 0,3; 0,2; 0,1."]))
v.append(slicer(P, "tap", 900, 6, 180, 56, "acctempo", "tap", "Năm đánh giá", True, "'Kiểm tra 2023'"))
v.append(slicer(P, "mh", 1088, 6, 176, 56, "acctempo", "mo_hinh", "Mô hình"))
for i, (m, tieu) in enumerate([("M1 V1", "M1, V1 cắt giai đoạn phẳng"), ("M1 V2", "M1, V2 giữ toàn bộ lịch sử"),
                               ("Chênh lệch M1 V2 - V1", "Chênh lệch M1 (V2 trừ V1)"),
                               ("Sperf", "Sperf trung bình (hiệu năng)"), ("Ssan", "Ssan+ trung bình (sức khoẻ)")]):
    v.append(the(P, f"m_{i}", 16 + i * 252, 70, 244, 84, m, co=22, tieu=tieu, nhan=False))
v.append(visual(P, "m2", 16, 162, 616, 300, "lineChart",
                {"Category": [cot("acctempo", "moc")], "Series": [cot("acctempo", "phien_ban")], "Y": [mea("M2")]},
                sap=[(cot("acctempo", "moc"), "Ascending")],
                objects={"categoryAxis": [{"properties": {"axisType": lit("Categorical"), "showAxisTitle": lit(False)}}],
                         "valueAxis": [{"properties": {"showAxisTitle": lit(False)}}],
                         "labels": [{"properties": {"show": lit(True)}}], **KHONG_TIEU_DE_CHU_GIAI},
                vco=tieu_de("M2 theo mốc dự báo, 2022 và 2023 (không lọc theo năm)")))
ten_m2 = v[-1][0]
obj_sc = {"categoryAxis": [{"properties": {"start": lit(0.7), "end": lit(1.0)}}],
          "valueAxis": [{"properties": {"start": lit(0.3), "end": lit(0.6)}}],
          **KHONG_TIEU_DE_CHU_GIAI,
          **duong_tham_chieu("xAxisReferenceLine", 0.75, "x0 = 0,75", XAM),
          **duong_tham_chieu("y1AxisReferenceLine", 0.4314, "y0 = Sperf naive", DO)}
v.append(visual(P, "mat_phang", 640, 162, 624, 300, "scatterChart",
                {"Category": [cot("acctempo", "cau_hinh")], "Series": [cot("acctempo", "phien_ban")],
                 "X": [mea("Ssan")], "Y": [mea("Sperf")]}, objects=obj_sc,
                vco=tieu_de("Mặt phẳng chẩn đoán: x = Ssan+, y = Sperf; mỗi điểm là một (mô hình, mốc)")))
v.append(visual(P, "bang", 16, 470, 760, 242, "pivotTable",
                {"Rows": [cot("acctempo", "mo_hinh")], "Columns": [cot("acctempo", "phien_ban")],
                 "Values": [mea("VN1 cấu hình"), mea("Sperf"), mea("Ssan"), mea("M2")]},
                objects={"subTotals": [{"properties": {"rowSubtotals": lit(True), "columnSubtotals": lit(False)}}]},
                vco=tieu_de("Theo mô hình và phiên bản (trung bình 4 mốc của năm đã chọn)")))
v.append(hop_chu(P, "giai_thich", 784, 470, 480, 242, [
    ("Đọc kết quả", "", {"fontSize": "12pt"}),
    ("Sperf: ", "trung bình nhân của 1 − MAE%, 1 − |Bias%|, 1 − VN1 vĩ mô theo 5 nhóm và (kỹ năng so với naive + 1)/2."),
    ("Ssan+: ", "trung bình nhân 6 chỉ số sức khoẻ: dự báo hữu hạn, JSD phân phối, độ phân tán, trôi dữ liệu (PSI), độ phủ, rò rỉ (AUC cờ giá trống)."),
    ("Kết luận: ", "V2 giữ toàn bộ lịch sử có M1 cao hơn V1 ở cả 2022 và 2023, cùng chiều với điểm VN1. "
                   "Sức khoẻ mọi cấu hình đều trên 0,92 nên khác biệt nằm ở hiệu năng. Dùng giá thô còn ô trống làm đặc trưng "
                   "sẽ cho s_ro_ri = 0 và M3 = 0.")]))
TRANG.append((P, "2. AccTEMPO", v, [{"source": v[1][0], "target": ten_m2, "type": "NoFilter"}]))

# ===================================================================== Trang 3: KPI doanh thu (1 trang, Ch.5)
P = "kpi"
v = []
v.append(hop_chu(P, "tieu_de", 16, 2, 560, 64, [
    ("Doanh thu và dự báo quý của nhà bán hàng VN1", "", {"fontSize": "15pt"}),
    "Người dùng: quản lý kế hoạch hàng hoá. Quyết định: quý tới nhập bao nhiêu, có tin dự báo không."]))
for i, (b, c, n, one, md_) in enumerate([("dim_thoi_gian", "nam", "Năm", True, "2023L"),
                                         ("dim_thoi_gian", "ten_quy", "Quý", False, None),
                                         ("dim_nha_ban_hang", "nha_ban_hang", "Nhà bán hàng", False, None),
                                         ("dim_kieu_ban", "kieu_ban", "Kiểu bán", False, None)]):
    v.append(slicer(P, f"s_{c}", 584 + i * 170, 6, 162, 56, b, c, n, one, md_))
KPI = [("K1 Tăng trưởng cùng kỳ", "K1 Màu", "K1 Trạng thái", "K1 Tăng trưởng doanh thu cùng kỳ"),
       ("K2 Tỷ trọng sản phẩm mới", "K2 Màu", "K2 Trạng thái", "K2 Tỷ trọng doanh thu sản phẩm mới"),
       ("K3 Tỷ lệ chuỗi ngủ đông", "K3 Màu", "K3 Trạng thái", "K3 Tỷ lệ chuỗi ngủ đông"),
       ("K4 Điểm VN1 dự báo", "K4 Màu", "K4 Trạng thái", "K4 Điểm VN1 của dự báo (thấp là tốt)"),
       ("K5 Bias% dự báo", "K5 Màu", "K5 Trạng thái", "K5 Độ lệch dự báo Bias%")]
for i, (m, mm, tt, tieu) in enumerate(KPI):
    x = 16 + i * 252
    v.append(the(P, f"k{i}", x, 70, 244, 78, m, co=24, mau_m=mm, tieu=tieu, nhan=False))
    v.append(the(P, f"k{i}_tt", x, 148, 244, 40, tt, co=9, mau_m=mm, nhan=False))
v.append(visual(P, "xu_huong", 16, 196, 1248, 252, "lineChart",
                {"Category": [cot("dim_thoi_gian", "ma_tuan")],
                 "Y": [mea("Doanh thu"), mea("Doanh thu dự báo"), mea("Doanh thu dự báo naive")]},
                sap=[(cot("dim_thoi_gian", "ma_tuan"), "Ascending")],
                objects={"dataPoint": [{"properties": {"fill": mau("#222222")}, "selector": {"metadata": "_Measure.Doanh thu"}},
                                       {"properties": {"fill": mau(CHINH)}, "selector": {"metadata": "_Measure.Doanh thu dự báo"}},
                                       {"properties": {"fill": mau("#B9B9B9")},
                                        "selector": {"metadata": "_Measure.Doanh thu dự báo naive"}}],
                         "categoryAxis": [{"properties": {"showAxisTitle": lit(False)}}],
                         "valueAxis": [{"properties": {"showAxisTitle": lit(False)}}], **KHONG_TIEU_DE_CHU_GIAI},
                vco=tieu_de("Doanh thu theo tuần: thực tế, dự báo của nhóm và naive (dự báo có cho 4 kỳ 13 tuần của 2023)")))
v.append(visual(P, "theo_kieu_ban", 16, 456, 616, 256, "clusteredBarChart",
                {"Category": [cot("dim_kieu_ban", "kieu_ban")], "Y": [mea("K4 Điểm VN1 dự báo"), mea("Điểm VN1 naive")]},
                sap=[(mea("K4 Điểm VN1 dự báo"), "Ascending")],
                objects={"dataPoint": [{"properties": {"fill": mau(CHINH)}, "selector": {"metadata": "_Measure.K4 Điểm VN1 dự báo"}},
                                       {"properties": {"fill": mau("#B9B9B9")}, "selector": {"metadata": "_Measure.Điểm VN1 naive"}}],
                         "labels": [{"properties": {"show": lit(True)}}], "valueAxis": [{"properties": {"start": lit(0)}}],
                         **KHONG_TIEU_DE_CHU_GIAI},
                vco=tieu_de("Điểm VN1 theo kiểu bán: dự báo của nhóm so với naive"),
                loc=[loc_in(P, "kb", "dim_kieu_ban", "kieu_ban", ["Smooth", "Erratic", "Intermittent", "Lumpy", "Mới"])]))
v.append(visual(P, "nbh_tang_truong", 640, 456, 624, 256, "clusteredBarChart",
                {"Category": [cot("dim_nha_ban_hang", "nha_ban_hang")], "Y": [mea("K1 Tăng trưởng cùng kỳ")]},
                sap=[(mea("K1 Tăng trưởng cùng kỳ"), "Descending")],
                objects={"dataPoint": [{"properties": {"fill": mau(CHINH)}}], "labels": [{"properties": {"show": lit(True)}}]},
                vco=tieu_de("Tăng trưởng cùng kỳ của 10 nhà bán hàng lớn nhất"),
                loc=[loc_top(P, "nbh", "dim_nha_ban_hang", "nha_ban_hang", "Doanh thu", 10)]))
TRANG.append((P, "3. KPI doanh thu", v, []))

# ===================================================================== Trang 4: bốn kiểu hỏng (BT4 mục 3.4)
P = "kieu_hong"
v = []
v.append(hop_chu(P, "tieu_de", 16, 2, 1248, 64, [
    ("Giám sát bốn kiểu hỏng theo kế hoạch BT4, tại 8 mốc dự báo", "", {"fontSize": "15pt"}),
    "Mỗi mốc là đầu một quý; dấu hiệu chỉ tính từ dữ liệu trước mốc, riêng Bias% theo nhóm tính khi kỳ 13 tuần đã có số thật. Ô đỏ là vượt ngưỡng."]))
for i, (m, tieu) in enumerate([("Vượt ngưỡng ở mốc gần nhất", "Vượt ngưỡng ở mốc 09/10/2023"),
                               ("F1 lần vượt", "F1 Rò rỉ: lần vượt / 8 mốc"), ("F2 lần vượt", "F2 Thiếu dữ liệu: lần vượt"),
                               ("F3 lần vượt", "F3 Trôi dữ liệu: lần vượt"), ("F4 lần vượt", "F4 Mục tiêu nhiễu: lần vượt")]):
    v.append(the(P, f"f_{i}", 16 + i * 252, 66, 244, 80, m, co=22, tieu=tieu, nhan=False))
obj_kh = {"values": [{"properties": {"backColor": {"solid": {"color": {"expr": mea("Màu kiểu hỏng")}}}},
                      "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}],
                                   "metadata": "_Measure.Giá trị chỉ số"}}],
          "subTotals": [{"properties": {"rowSubtotals": lit(False), "columnSubtotals": lit(False)}}],
          "rowHeaders": [{"properties": {"wordWrap": lit(True)}}]}
v.append(visual(P, "ma_tran", 16, 154, 1248, 330, "pivotTable",
                {"Rows": [cot("giam_sat_kieu_hong", "kieu_hong"), cot("giam_sat_kieu_hong", "chi_so_nguong")],
                 "Columns": [cot("giam_sat_kieu_hong", "ten_moc")], "Values": [mea("Giá trị chỉ số")]}, objects=obj_kh,
                vco=tieu_de("Giá trị từng dấu hiệu theo mốc (dòng giá thô chỉ để minh hoạ, không tính cảnh báo)")))
v.append(visual(P, "hanh_dong", 16, 492, 700, 220, "tableEx",
                {"Values": [cot("giam_sat_kieu_hong", "kieu_hong"), cot("giam_sat_kieu_hong", "hanh_dong")]},
                vco=tieu_de("Hành động khi vượt ngưỡng")))
v.append(hop_chu(P, "nhan_xet", 724, 492, 540, 220, [
    ("Đọc kết quả", "", {"fontSize": "12pt"}),
    ("F1: ", "giá đã điền cho AUC khoảng 0,500 ở mọi mốc, không còn rò rỉ; giá thô cho AUC 1,0."),
    ("F2: ", "tỷ lệ ô có bán thiếu giá tăng dần từ 0,3% (01/2022) lên 1,2% (10/2023), vượt ngưỡng 1% từ mốc 07/2023: cần báo nguồn dữ liệu."),
    ("F3: ", "phân phối doanh thu và giá ổn định (PSI dưới 0,02), nhưng Bias% của 2 đến 3 nhóm vượt ±5 hai kỳ liền hoặc đổi dấu ở mốc 04 và 10 mỗi năm (lệch nhất thường là Lumpy và hàng Mới): lý do huấn luyện lại mỗi quý."),
    ("F4: ", "đoạn lặp của NBH 00 chiếm 2,6 đến 5,9% ô có bán ở các mốc 2022, về 0 từ 2023.")]))
TRANG.append((P, "4. Bốn kiểu hỏng", v, []))

# ---------------------------------------------------------------- ghi báo cáo
DEF = RP / "definition"
ghi(RP / "definition.pbir", {"$schema": f"{MS}/item/report/definitionProperties/2.0.0/schema.json",
                             "version": "4.0", "datasetReference": {"byPath": {"path": f"../{TEN}.SemanticModel"}}})
ghi(RP / ".platform", {"$schema": f"{MS}/gitIntegration/platformProperties/2.0.0/schema.json",
                       "metadata": {"type": "Report", "displayName": TEN},
                       "config": {"version": "2.0", "logicalId": tag("rp")}})
ghi(DEF / "version.json", {"$schema": f"{MS}/item/report/definition/versionMetadata/1.0.0/schema.json", "version": "2.0.0"})
ghi(DEF / "report.json", {"$schema": f"{MS}/item/report/definition/report/3.0.0/schema.json",
                          "themeCollection": {},
                          "settings": {"useStylableVisualContainerHeader": True, "defaultDrillFilterOtherVisuals": True,
                                       "allowChangeFilterTypes": True, "useEnhancedTooltips": True}})
ghi(DEF / "pages/pages.json", {"$schema": f"{MS}/item/report/definition/pagesMetadata/1.0.0/schema.json",
                               "pageOrder": [p[0] for p in TRANG], "activePageName": TRANG[0][0]})
for ten_trang, hien_thi, ds, tuong_tac in TRANG:
    pg = {"$schema": f"{MS}/item/report/definition/page/2.0.0/schema.json", "name": ten_trang,
          "displayName": hien_thi, "displayOption": "FitToPage", "height": 720, "width": 1280}
    if tuong_tac:
        pg["visualInteractions"] = tuong_tac
    ghi(DEF / f"pages/{ten_trang}/page.json", pg)
    for i, (ten, d) in enumerate(ds):
        d["position"]["z"] = i * 1000
        d["position"]["tabOrder"] = i * 1000
        ghi(DEF / f"pages/{ten_trang}/visuals/{ten}/visual.json", d)
ghi(GOC / f"{TEN}.pbip", {"$schema": f"{MS}/pbip/pbipProperties/1.0.0/schema.json", "version": "1.0",
                          "artifacts": [{"report": {"path": f"{TEN}.Report"}}],
                          "settings": {"enableAutoRecovery": True}})
print("measure:", len(MEASURE), "| visual:", {t[1]: len(t[2]) for t in TRANG})
