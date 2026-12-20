# -*- coding: utf-8 -*-
"""Dashboard web cho demo VN1 (DS317, nhóm 8): thay Power BI khi trình bày.

Chạy:  python -m streamlit run dashboard_web/app.py      (hoặc nhấp đúp chay_dashboard.bat)
Đọc các bảng tầng Gold trong bi_giam_sat/du_lieu/*.parquet, đúng các bảng Power BI đọc,
do scripts/13_du_lieu_bi.py và scripts/15_du_bao_demo.py ghi. Số khớp Power BI: VN1 52,14, naive 65,38.
"""
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DL = os.path.join(ROOT, "bi_giam_sat", "du_lieu")
XANH, CAM, DO, XAM, LAM = "#2e7d32", "#ef6c00", "#c62828", "#9e9e9e", "#1565c0"

st.set_page_config(page_title="VN1 – Dự báo doanh thu (Nhóm 8)", layout="wide")


@st.cache_data(show_spinner="Đang đọc dữ liệu...")
def doc(ten, cot=None):
    return pd.read_parquet(os.path.join(DL, f"{ten}.parquet"), columns=cot)


def so(x, le=1):
    """Số kiểu Việt Nam: 52,14; 1.615.437."""
    s = f"{x:,.{le}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def pt(x, le=1, dau=False):
    return (("+" if dau and x > 0 else "") + so(100 * x, le) + "%")


# ------------------------------------------------------------------ thanh bên
st.sidebar.title("VN1 · Nhóm 8")
st.sidebar.caption("Dự báo doanh thu 13 tuần cho 15.053 chuỗi, DS317")
TRANG = ["1. Chất lượng dữ liệu", "2. KPI và điểm VN1", "3. Dự báo và thực tế", "4. Ưu tiên nhập", "5. Bốn kiểu hỏng"]
trang = st.sidebar.radio("Trang", TRANG)

nk = doc("nhat_ky_chay")
st.sidebar.markdown(f"**Lần chạy dự báo gần nhất:** {nk['thoi_diem_chay'].iloc[0]}  \n"
                    f"Tổng thời gian: {so(nk['tong_giay'].iloc[0], 0)} giây")

if st.sidebar.button("▶ Chạy dự báo (15_du_bao_demo.py)"):
    khung = st.sidebar.empty()
    dong = []
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.Popen([sys.executable, os.path.join("scripts", "15_du_bao_demo.py")], cwd=ROOT, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        if line.startswith("[") or line.startswith("Xong") or "Error" in line:
            dong.append(line.rstrip())
            khung.code("\n".join(d.split("] ", 1)[-1] for d in dong[-12:]))
    p.wait()
    if p.returncode == 0:
        st.cache_data.clear()
        diem = next((d.split("Đánh giá: ")[1].split(",")[0] for d in dong if "Đánh giá:" in d), "")
        st.sidebar.success(f"Xong sau {time.time() - t0:.0f} giây. {diem}. Dữ liệu đã làm mới; chọn lại trang để xem.")
    else:
        st.sidebar.error("Chạy lỗi, xem nhật ký ở trên.")

# ------------------------------------------------------------------ 1. chất lượng dữ liệu
if trang == TRANG[0]:
    st.header("Giám sát chất lượng dữ liệu đầu vào")
    st.caption("6 khía cạnh DAMA theo tuần. Đạt ≥ 0,99 (xanh) · cảnh báo 0,95–0,99 (cam) · lỗi < 0,95 (đỏ). "
               "Điểm = tổng ô đạt / tổng ô kiểm tra.")
    f = doc("fact_cldl")
    kc = doc("dim_khia_canh").sort_values("thu_tu")
    nbh = doc("dim_nha_ban_hang").sort_values("ma_nha_ban_hang")
    c1, c2 = st.columns([1, 2])
    pb = c1.radio("Phiên bản dữ liệu", ["Sạch", "Thô"], horizontal=True)
    chon = c2.multiselect("Nhà bán hàng (để trống = tất cả)", nbh["nha_ban_hang"].tolist())
    f = f[f["phien_ban"] == pb]
    if chon:
        f = f[f["ma_nha_ban_hang"].isin(nbh.loc[nbh["nha_ban_hang"].isin(chon), "ma_nha_ban_hang"])]
    tong = f.groupby("ma_khia_canh")[["dat", "tong"]].sum()
    cols = st.columns(6)
    for col, (_, r) in zip(cols, kc.iterrows()):
        d = tong.loc[r["ma_khia_canh"]] if r["ma_khia_canh"] in tong.index else None
        v = d["dat"] / d["tong"] if d is not None and d["tong"] else np.nan
        mau = XANH if v >= 0.99 else CAM if v >= 0.95 else DO
        col.markdown(f"<div style='border-left:6px solid {mau};padding:4px 10px'>"
                     f"<div style='font-size:13px'>{r['khia_canh']}</div>"
                     f"<div style='font-size:21px;font-weight:600;white-space:nowrap'>{so(v, 4)}</div></div>", unsafe_allow_html=True)
    tuan = f.groupby(["ma_tuan", "ma_khia_canh"])[["dat", "tong"]].sum().reset_index()
    tuan["diem"] = tuan["dat"] / tuan["tong"]
    fig = go.Figure()
    for _, r in kc.iterrows():
        d = tuan[tuan["ma_khia_canh"] == r["ma_khia_canh"]]
        fig.add_scatter(x=d["ma_tuan"], y=d["diem"], name=r["khia_canh"], mode="lines")
    fig.add_hline(y=0.99, line_dash="dot", line_color=XANH, annotation_text="0,99 đạt")
    fig.add_hline(y=0.95, line_dash="dot", line_color=DO, annotation_text="0,95 lỗi")
    fig.update_layout(height=420, yaxis_title="Điểm", yaxis_range=[0.85, 1.005], legend_orientation="h", margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    cx = tuan[tuan["ma_khia_canh"] == "CX"]
    st.info(f"Chính xác dưới 0,95 ở **{(cx['diem'] < 0.95).sum()} trên {len(cx)} tuần**, gần như toàn bộ trước 09/2022: "
            "giai đoạn số liệu phẳng của NBH 00, được giữ lại và gắn cờ.")
    with st.expander("14 quy tắc kiểm tra"):
        st.dataframe(doc("cldl_luat")[["ma_luat", "luat", "nhom", "vi_pham", "tong_kiem_tra", "ty_le_vi_pham", "ghi_chu"]],
                     hide_index=True, width="stretch")

# ------------------------------------------------------------------ 2. KPI
elif trang == TRANG[1]:
    st.header("KPI năm 2023 và điểm VN1")
    f = doc("fact_doanh_thu", ["ma_chuoi", "ma_tuan", "ma_kieu_ban", "doanh_thu", "la_san_pham_moi"])
    t = doc("dim_thoi_gian")[["ma_tuan", "nam", "quy", "ten_quy"]]
    f = f.merge(t, on="ma_tuan")
    q = f.groupby("quy")["doanh_thu"].sum()
    k1 = q[[20231, 20232, 20233, 20234]].sum() / q[[20221, 20222, 20223, 20224]].sum() - 1
    d = f[f["nam"] == 2023]
    k2 = d.loc[d["la_san_pham_moi"] == 1, "doanh_thu"].sum() / d["doanh_thu"].sum()
    k3 = d.groupby("quy").apply(lambda g: g.loc[g["ma_kieu_ban"] == 5, "ma_chuoi"].nunique() / g["ma_chuoi"].nunique()).mean()
    dg = doc("danh_gia_du_bao").sort_values("thu_tu_ky")
    tb = dg[dg["ky"] == "Trung bình 4 kỳ"].iloc[0]
    kpi = [("K1 Tăng trưởng cùng kỳ", pt(k1, 1, True), "≥ +10%", k1 >= 0.10),
           ("K2 Tỷ trọng sản phẩm mới", pt(k2), "≥ 10%", k2 >= 0.10),
           ("K3 Tỷ lệ chuỗi ngủ đông", pt(k3), "≤ 15%", k3 <= 0.15),
           ("K4 Điểm VN1 của dự báo", so(tb["vn1_mo_hinh"], 2), f"≤ 55 và &lt; naive {so(tb['vn1_naive'], 2)}",
            tb["vn1_mo_hinh"] <= 55 and tb["vn1_mo_hinh"] < tb["vn1_naive"]),
           ("K5 Độ lệch Bias%", pt(tb["bias_pct"] / 100, 1, True), "trong ±5%", abs(tb["bias_pct"]) <= 5)]
    for col, (ten, gt, mt, dat) in zip(st.columns(5), kpi):
        mau = XANH if dat else DO
        col.markdown(f"<div style='border-left:6px solid {mau};padding:4px 10px'><div style='font-size:13px'>{ten}</div>"
                     f"<div style='font-size:24px;font-weight:600;white-space:nowrap'>{gt}</div>"
                     f"<div style='font-size:12px;color:{mau}'>{'Đạt' if dat else 'Chưa đạt'} · mục tiêu {mt}</div></div>",
                     unsafe_allow_html=True)
    st.caption("Mục tiêu KPI do nhóm đặt để minh hoạ, không phải mục tiêu của nhà bán hàng.")
    c1, c2 = st.columns(2)
    ky = dg[dg["ky"] != "Trung bình 4 kỳ"]
    fig = go.Figure()
    for cot, ten, mau in [("vn1_mo_hinh", "Mô hình Trộn", LAM), ("vn1_gbm", "Chỉ GBM", "#64b5f6"),
                          ("vn1_chronos2", "Chỉ Chronos-2", "#90caf9"), ("vn1_naive", "Naive", CAM)]:
        fig.add_bar(x=list(ky["ky"].str.split(" (", regex=False).str[0]) + ["Trung bình"], y=list(ky[cot]) + [dg[cot].iloc[-1]], name=ten, marker_color=mau,
                    text=[so(v, 1) for v in list(ky[cot]) + [dg[cot].iloc[-1]]], textposition="outside")
    fig.update_layout(title="Điểm VN1 theo quý 2023 (thấp là tốt)", barmode="group", height=420,
                      legend_orientation="h", margin=dict(t=50))
    c1.plotly_chart(fig, width="stretch")
    w = f.groupby("ma_tuan")["doanh_thu"].sum()
    fig2 = go.Figure(go.Scatter(x=w.index, y=w.values / 1e6, mode="lines", line_color=LAM))
    fig2.update_layout(title="Doanh thu tuần (triệu đv tiền)", height=420, margin=dict(t=50))
    c2.plotly_chart(fig2, width="stretch")
    st.dataframe(dg.rename(columns={"ky": "Kỳ", "vn1_mo_hinh": "VN1 Trộn", "vn1_naive": "VN1 naive", "vn1_gbm": "VN1 GBM",
                                    "vn1_chronos2": "VN1 Chronos-2", "mae_pct": "MAE%", "bias_pct": "Bias%",
                                    "do_phu_khoang_80": "Độ phủ khoảng 80%"})
                 [["Kỳ", "VN1 Trộn", "VN1 naive", "VN1 GBM", "VN1 Chronos-2", "MAE%", "Bias%", "Độ phủ khoảng 80%"]]
                 .round(2), hide_index=True, width="stretch")

# ------------------------------------------------------------------ 3. dự báo và thực tế
elif trang == TRANG[2]:
    st.header("Dự báo và thực tế")
    st.caption("Cộng theo tuần trên các chuỗi được chọn. Khoảng 80% ở mức gộp: phương sai từ P10–P90 của từng chuỗi "
               "cộng phần sai số chung c × dự báo (giống Power BI), không cộng thẳng P10, P90.")
    f = doc("fact_du_bao")
    nbh = doc("dim_nha_ban_hang").set_index("ma_nha_ban_hang")["nha_ban_hang"]
    kb = doc("dim_kieu_ban").set_index("ma_kieu_ban")["kieu_ban"]
    c1, c2, c3, c4 = st.columns(4)
    ky = c1.selectbox("Kỳ dự báo", sorted(f["ky_du_bao"].unique(), key=lambda s: (s.startswith("Quý tới"), s)))
    f = f[f["ky_du_bao"] == ky]
    n = c2.selectbox("Nhà bán hàng", ["Tất cả"] + [nbh[i] for i in sorted(f["ma_nha_ban_hang"].unique())])
    if n != "Tất cả":
        f = f[f["ma_nha_ban_hang"] == nbh[nbh == n].index[0]]
    k = c3.selectbox("Kho", ["Tất cả"] + sorted(f["ma_kho"].unique().tolist()))
    if k != "Tất cả":
        f = f[f["ma_kho"] == k]
    kk = c4.multiselect("Kiểu nhu cầu", [kb[i] for i in sorted(f["ma_kieu_ban"].unique())])
    if kk:
        f = f[f["ma_kieu_ban"].isin(kb[kb.isin(kk)].index)]
    c = f["he_so_chung"].max() if len(f) else 0
    g = f.groupby("ma_tuan").agg(du_bao=("du_bao", "sum"), naive=("du_bao_naive", "sum"), ps=("phuong_sai", "sum"),
                                 thuc=("doanh_thu_thuc", lambda s: s.sum(min_count=1))).reset_index()
    nua = 1.2816 * np.sqrt(g["ps"] + (c * g["du_bao"]) ** 2)
    g["duoi"], g["tren"] = np.maximum(0, g["du_bao"] - nua), g["du_bao"] + nua
    fig = go.Figure()
    fig.add_scatter(x=g["ma_tuan"], y=g["tren"], mode="lines", line_width=0, showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=g["ma_tuan"], y=g["duoi"], mode="lines", fill="tonexty", fillcolor="rgba(21,101,192,0.15)", line_width=0,
                    name="Khoảng 80%")
    fig.add_scatter(x=g["ma_tuan"], y=g["du_bao"], name="Dự báo (Trộn)", line_color=LAM, line_width=3)
    fig.add_scatter(x=g["ma_tuan"], y=g["naive"], name="Naive", line_color=CAM, line_dash="dot")
    if g["thuc"].notna().any():
        fig.add_scatter(x=g["ma_tuan"], y=g["thuc"], name="Thực tế", line_color="black", mode="lines+markers")
    fig.update_layout(height=460, yaxis_title="Doanh thu (đơn vị tiền)", legend_orientation="h", margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    ch = f[f["o_cham"] == 1]
    a, cot = st.columns(4), ch["doanh_thu_thuc"].sum()
    a[0].metric("Số chuỗi", so(f["ma_chuoi"].nunique(), 0))
    a[1].metric("Tổng dự báo 13 tuần", so(f["du_bao"].sum() / 1e6, 2) + " triệu")
    if cot > 0:
        mae = (ch["du_bao"] - ch["doanh_thu_thuc"]).abs().sum() / cot
        bias = (ch["du_bao"].sum() - cot) / cot
        mn = (ch["du_bao_naive"] - ch["doanh_thu_thuc"]).abs().sum() / cot + abs(ch["du_bao_naive"].sum() - cot) / cot
        a[2].metric("VN1 kỳ này (lát cắt)", so(100 * (mae + abs(bias)), 2), f"naive {so(100 * mn, 2)}", delta_color="off")
        a[3].metric("Bias%", pt(bias, 1, True))
    else:
        a[2].info("Quý tới chưa có số thật để chấm.")

# ------------------------------------------------------------------ 4. ưu tiên nhập
elif trang == TRANG[3]:
    st.header("Danh sách ưu tiên nhập hàng quý tới (từ 08/01/2024)")
    st.caption("Lượng đề xuất cho cả quý = dự báo + 1,8 × (P90 − dự báo); 1,8 là mức nhỏ nhất để các chuỗi đủ hàng chiếm "
               "≥ 90% doanh thu 2023. Chưa trừ tồn kho vì dữ liệu không có tồn kho.")
    u = doc("uu_tien_nhap").sort_values("thu_hang")
    nbh = doc("dim_nha_ban_hang").set_index("ma_nha_ban_hang")["nha_ban_hang"]
    kb = doc("dim_kieu_ban").set_index("ma_kieu_ban")["kieu_ban"]
    u["nha_ban_hang"], u["kieu_ban"] = u["ma_nha_ban_hang"].map(nbh), u["ma_kieu_ban"].map(kb)
    c1, c2, c3 = st.columns(3)
    hd = c1.multiselect("Hành động", sorted(u["hanh_dong"].unique()))
    n = c2.selectbox("Nhà bán hàng", ["Tất cả"] + sorted(u["nha_ban_hang"].unique()))
    top = c3.slider("Số dòng hiển thị", 10, 500, 50, 10)
    if hd:
        u = u[u["hanh_dong"].isin(hd)]
    if n != "Tất cả":
        u = u[u["nha_ban_hang"] == n]
    a = st.columns(4)
    a[0].metric("Chuỗi trong danh sách", so(len(u), 0))
    a[1].metric("Tổng dự báo quý tới", so(u["du_bao_doanh_thu"].sum() / 1e6, 1) + " triệu")
    a[2].metric("Tổng lượng đề xuất nhập (đơn vị hàng)", so(u["de_xuat_nhap"].sum(), 0))
    a[3].metric("Nhập mới / nhập thêm", f"{so((u['hanh_dong'] == 'Nhập mới').sum(), 0)} / {so((u['hanh_dong'] == 'Nhập thêm').sum(), 0)}")
    hien = u[["thu_hang", "ma_chuoi", "nha_ban_hang", "ma_kho", "kieu_ban", "hanh_dong", "du_bao_doanh_thu", "du_bao_p90",
              "de_xuat_nhap", "tang_truong", "ly_do"]].rename(columns={
        "thu_hang": "Hạng", "ma_chuoi": "Chuỗi", "nha_ban_hang": "Nhà bán hàng", "ma_kho": "Kho", "kieu_ban": "Kiểu",
        "hanh_dong": "Hành động", "du_bao_doanh_thu": "Dự báo doanh thu", "du_bao_p90": "P90", "de_xuat_nhap": "Đề xuất nhập",
        "tang_truong": "Tăng so với 13 tuần trước", "ly_do": "Lý do"})
    st.dataframe(hien.head(top).round({"Dự báo doanh thu": 0, "P90": 0, "Tăng so với 13 tuần trước": 2}),
                 hide_index=True, width="stretch", height=520)
    st.download_button("Tải danh sách (CSV)", hien.to_csv(index=False).encode("utf-8-sig"), "uu_tien_nhap.csv", "text/csv")

# ------------------------------------------------------------------ 5. bốn kiểu hỏng
else:
    st.header("Giám sát bốn kiểu hỏng (TEMPO-DQ) tại 8 mốc dự báo")
    st.caption("F1 rò rỉ tương lai · F2 thiếu dữ liệu · F3 dữ liệu trôi · F4 mục tiêu nhiễu. 9 chỉ số, mỗi chỉ số có ngưỡng; "
               "vượt ngưỡng thì cảnh báo và xử lý trước lần huấn luyện lại đầu quý sau.")
    g = doc("giam_sat_kieu_hong").sort_values(["thu_tu_chi_so", "thu_tu_moc"])
    g["nhan"] = g["ma_kieu_hong"] + " · " + g["chi_so"]
    bang = g.pivot_table(index=["thu_tu_chi_so", "nhan", "dieu_kien"], columns=["thu_tu_moc", "ten_moc"], values="gia_tri",
                         aggfunc="first")
    dat = g.pivot_table(index=["thu_tu_chi_so", "nhan", "dieu_kien"], columns=["thu_tu_moc", "ten_moc"], values="dat",
                        aggfunc="first")
    bang.columns = [c[1] for c in bang.columns]
    dat.columns = bang.columns
    bang.index = [f"{i[1]} ({i[2]})" for i in bang.index]
    dat.index = bang.index
    st.dataframe(bang.style.format(lambda v: so(v, 4) if abs(v) < 10 else so(v, 0))
                 .apply(lambda _: dat.map(lambda d: f"color:#000;background-color:{'#c8e6c9' if d == 1 else '#ffcdd2'}"), axis=None),
                 width="stretch")
    st.caption("Xanh: đạt ngưỡng · Đỏ: vượt ngưỡng. Dòng 'AUC cờ giá trống, giá thô' là đối chứng: cờ này không được dùng "
               "làm đặc trưng, nên vượt ngưỡng là đúng dự kiến.")
    c1, c2 = st.columns(2)
    c1.warning("**Rủi ro 1, thiếu giá tăng:** tỷ lệ ô có bán thiếu giá hợp lệ tăng từ 0,26% lên 1,24%, vượt ngưỡng 1% "
               "ở 2 mốc cuối. Cần báo lại nguồn dữ liệu.")
    c2.warning("**Rủi ro 2, độ lệch không ổn định:** 2–3 kiểu nhu cầu lệch quá 5% ở 4 trên 8 mốc, nên huấn luyện lại "
               "đầu mỗi quý; cấu hình mới chỉ thay khi tốt hơn trên 4 mốc gần nhất.")
    cs = st.selectbox("Xem một chỉ số theo mốc", g["nhan"].unique())
    d = g[g["nhan"] == cs]
    fig = go.Figure(go.Bar(x=d["ten_moc"], y=d["gia_tri"], marker_color=[XANH if v == 1 else DO for v in d["dat"]]))
    fig.add_hline(y=d["nguong"].iloc[0], line_dash="dot", annotation_text=f"ngưỡng {d['dieu_kien'].iloc[0]}")
    fig.update_layout(height=360, margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
