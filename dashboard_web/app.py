# -*- coding: utf-8 -*-
"""Dashboard cho khách hàng (bộ phận mua hàng, quản lý kế hoạch hàng hoá của nhà bán hàng).

Chạy:  python -m streamlit run dashboard_web/app.py      (hoặc nhấp đúp chay_dashboard.bat, cổng 8501)
Chỉ có thông tin nghiệp vụ: dự kiến doanh thu quý tới, đề xuất nhập hàng, theo dõi sản phẩm, chỉ số kinh doanh, cảnh báo dữ liệu.
Không hiện điểm VN1, tên mô hình, so với naive hay chỉ số kỹ thuật: các số đó ở bản kỹ thuật dashboard_web/app_ky_thuat.py
(chay_dashboard_ky_thuat.bat, cổng 8502). Đọc các bảng trong bi_giam_sat/du_lieu/*.parquet do scripts/13_du_lieu_bi.py và
scripts/15_du_bao_demo.py ghi.
"""
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DL = os.path.join(ROOT, "bi_giam_sat", "du_lieu")
XANH, CAM, DO, LAM, XAM = "#2e7d32", "#ef6c00", "#c62828", "#1565c0", "#546e7a"
KIEU = {"Smooth": "Bán đều", "Erratic": "Bán thất thường", "Intermittent": "Lâu lâu mới bán",
        "Lumpy": "Lâu lâu mới bán, lượng thất thường", "Mới": "Sản phẩm mới", "Ngủ đông": "Ngừng bán (ngủ đông)",
        "Không có giá": "Chưa có giá"}
DO_TIN = {"Bán đều": ("Dự kiến khá chắc chắn.", XANH),
          "Bán thất thường": ("Lượng bán lên xuống mạnh: nên theo dõi giữa quý.", CAM),
          "Lâu lâu mới bán": ("Khó đoán tuần nào có đơn: nên giữ ít hàng, đặt bổ sung khi cần.", CAM),
          "Lâu lâu mới bán, lượng thất thường": ("Khó đoán nhất: nên rà soát thủ công trước khi đặt.", DO),
          "Sản phẩm mới": ("Sản phẩm mới thường bán được nhiều hơn mức dự kiến: nên đặt theo mức cao và rà soát thủ công.", DO),
          "Ngừng bán (ngủ đông)": ("Đã lâu không bán: không nên nhập thêm nếu chưa có kế hoạch bán lại.", XAM),
          "Chưa có giá": ("Chưa có giá bán: cần bổ sung giá để dự kiến chính xác hơn.", XAM)}
HANH_DONG = ["Nhập mới", "Nhập thêm", "Giữ mức", "Giảm nhập"]
Z80 = 1.2816

st.set_page_config(page_title="Kế hoạch nhập hàng quý tới", layout="wide")


@st.cache_data(show_spinner="Đang đọc dữ liệu...")
def doc(ten, cot=None):
    return pd.read_parquet(os.path.join(DL, f"{ten}.parquet"), columns=cot)


def so(x, le=0):
    s = f"{x:,.{le}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def pt(x, le=1, dau=False):
    return ("+" if dau and x > 0 else "") + so(100 * x, le) + "%"


def trieu(x, le=1):
    return so(x / 1e6, le) + " triệu"


def the(col, ten, gia_tri, ghi_chu="", mau=LAM):
    col.markdown(f"<div style='border-left:6px solid {mau};padding:4px 10px;margin-bottom:8px'>"
                 f"<div style='font-size:13px'>{ten}</div>"
                 f"<div style='font-size:24px;font-weight:600;white-space:nowrap'>{gia_tri}</div>"
                 f"<div style='font-size:12px;color:{mau}'>{ghi_chu}</div></div>", unsafe_allow_html=True)


def ly_do_de_hieu(s):
    """Đổi câu lý do sang lời cho người mua hàng."""
    for en, vn in KIEU.items():
        s = s.replace(f"kiểu bán {en}", vn.lower())
    s = s.replace("chuỗi doanh thu dự báo lớn nhất", "mặt hàng có doanh thu dự kiến lớn nhất").replace(" lũy kế", " tổng doanh thu")
    s = re.sub(r"bất định cao: đề xuất đã cộng phần dự phòng theo P\d+", "khó đoán: đã cộng thêm hàng dự phòng", s)
    s = s.replace("mô hình dự báo có bán", "dự kiến có bán").replace("Dự báo", "Dự kiến").replace("dự báo", "dự kiến")
    s = s.replace("(dự kiến đáng tin hơn)", "(dự kiến khá chắc)")
    if "bán đều (" in s:                    # tránh câu mâu thuẫn "khó đoán ... bán đều (khá chắc)"
        s = s.replace("; khó đoán: đã cộng thêm hàng dự phòng", "; đã cộng thêm hàng dự phòng")
    return s


def khoang(f, ps, c):
    """Khoảng dự kiến 80% của một tổng: f ± 1,28 × độ lệch chuẩn (gồm phần sai số chung c × f)."""
    nua = Z80 * np.sqrt(ps + (c * f) ** 2)
    return np.maximum(f - nua, 0), f + nua


def ve_du_kien(fig, x, f, duoi, tren, ten="Dự kiến quý tới"):
    fig.add_scatter(x=x, y=tren, mode="lines", line_width=0, showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=x, y=duoi, mode="lines", line_width=0, fill="tonexty", fillcolor="rgba(21,101,192,0.18)",
                    name="Khoảng dự kiến")
    fig.add_scatter(x=x, y=f, name=ten, line=dict(color=LAM, width=3))


nbh_dim = doc("dim_nha_ban_hang").set_index("ma_nha_ban_hang")["nha_ban_hang"]
kb_dim = doc("dim_kieu_ban").set_index("ma_kieu_ban")["kieu_ban"].map(lambda k: KIEU.get(k, k))

# ------------------------------------------------------------------ thanh bên
st.sidebar.title("Kế hoạch nhập hàng")
st.sidebar.caption("Quý tới: 13 tuần từ 08/01/2024")
TRANG = ["1. Tổng quan quý tới", "2. Đề xuất nhập hàng", "3. Theo dõi sản phẩm", "4. Chỉ số kinh doanh", "5. Cảnh báo dữ liệu"]
_q = st.query_params.get("trang", "1")                       # ?trang=3 mở thẳng trang 3
trang = st.sidebar.radio("Trang", TRANG, index=min(max(int(_q) - 1, 0), len(TRANG) - 1) if _q.isdigit() else 0)
chon_nbh = st.sidebar.selectbox("Nhà bán hàng", ["Tất cả"] + [nbh_dim[i] for i in sorted(nbh_dim.index)])
ma_nbh = None if chon_nbh == "Tất cả" else int(nbh_dim[nbh_dim == chon_nbh].index[0])
st.sidebar.markdown(f"**Cập nhật dự kiến lúc:** {doc('nhat_ky_chay')['thoi_diem_chay'].iloc[0]}")
if st.sidebar.button("⟳ Cập nhật dự kiến"):
    with st.sidebar.status("Đang cập nhật (khoảng 1–2 phút)..."):
        p = subprocess.run([sys.executable, os.path.join("scripts", "15_du_bao_demo.py")], cwd=ROOT, capture_output=True,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"), text=True, encoding="utf-8", errors="replace")
    if p.returncode == 0:
        st.cache_data.clear()
        st.sidebar.success(f"Đã cập nhật dự kiến lúc {time.strftime('%d/%m/%Y %H:%M')}.")
    else:
        st.sidebar.error("Cập nhật không thành công. Vui lòng báo bộ phận kỹ thuật.")


def loc(df):
    return df if ma_nbh is None else df[df["ma_nha_ban_hang"] == ma_nbh]


ten_pham_vi = "" if ma_nbh is None else f" · {chon_nbh}"

# ------------------------------------------------------------------ 1. tổng quan quý tới
if trang == TRANG[0]:
    st.header("Tổng quan quý tới" + ten_pham_vi)
    fd = loc(doc("fact_du_bao", ["ma_chuoi", "ma_tuan", "ma_nha_ban_hang", "ma_kho", "la_quy_toi", "du_bao", "phuong_sai",
                                 "he_so_chung"]))
    c = fd["he_so_chung"].max()
    fd = fd[fd["la_quy_toi"] == 1]
    tong, ps = fd["du_bao"].sum(), fd["phuong_sai"].sum()
    duoi, tren = khoang(tong, ps, c)
    f = loc(doc("fact_doanh_thu", ["ma_tuan", "ma_nha_ban_hang", "ma_kho", "doanh_thu"]))
    f["ma_tuan"] = pd.to_datetime(f["ma_tuan"])
    cung_ky = f[(f["ma_tuan"] >= "2023-01-09") & (f["ma_tuan"] <= "2023-04-03")]["doanh_thu"].sum()
    gan = f[f["ma_tuan"] > f["ma_tuan"].max() - pd.Timedelta(weeks=13)]["doanh_thu"].sum()
    k = st.columns(4)
    the(k[0], "Doanh thu dự kiến quý tới", trieu(tong), "đơn vị tiền, 13 tuần")
    the(k[1], "Khoảng dự kiến", f"{so(duoi / 1e6, 1)} – {so(tren / 1e6, 1)} triệu", "8 trên 10 trường hợp nằm trong khoảng này")
    the(k[2], "So với cùng kỳ năm trước", pt(tong / cung_ky - 1, 1, True) if cung_ky else "–",
        f"cùng kỳ: {trieu(cung_ky)}", XANH if cung_ky and tong >= cung_ky else CAM)
    the(k[3], "So với 13 tuần vừa qua", pt(tong / gan - 1, 1, True) if gan else "–", f"13 tuần qua: {trieu(gan)}",
        XANH if gan and tong >= gan else CAM)
    w = f[f["ma_tuan"] >= "2023-01-01"].groupby("ma_tuan")["doanh_thu"].sum()
    g = fd.groupby("ma_tuan").agg(f=("du_bao", "sum"), ps=("phuong_sai", "sum"))
    d, t = khoang(g["f"], g["ps"], c)
    fig = go.Figure()
    fig.add_scatter(x=w.index, y=w.values, name="Doanh thu thực tế", line_color=XAM)
    ve_du_kien(fig, pd.to_datetime(g.index), g["f"], d, t)
    fig.update_layout(title="Doanh thu theo tuần: năm 2023 và dự kiến quý tới", height=420, legend_orientation="h",
                      yaxis_title="Doanh thu (đơn vị tiền)", margin=dict(t=50))
    st.plotly_chart(fig, width="stretch")
    nhom = "ma_nha_ban_hang" if ma_nbh is None else "ma_kho"
    bang = fd.groupby(nhom).agg(du_kien=("du_bao", "sum"), mat_hang=("ma_chuoi", "nunique")).join(
        f[(f["ma_tuan"] >= "2023-01-09") & (f["ma_tuan"] <= "2023-04-03")].groupby(nhom)["doanh_thu"].sum().rename("cung_ky"))
    bang["thay_doi"] = bang["du_kien"] / bang["cung_ky"] - 1
    bang = bang.sort_values("du_kien", ascending=False).head(15)
    nhan = [nbh_dim[i] if nhom == "ma_nha_ban_hang" else f"Kho {i:03d}" for i in bang.index]
    fig2 = go.Figure()
    fig2.add_bar(y=nhan[::-1], x=bang["cung_ky"][::-1] / 1e6, name="Cùng kỳ năm trước", orientation="h", marker_color="#b0bec5")
    fig2.add_bar(y=nhan[::-1], x=bang["du_kien"][::-1] / 1e6, name="Dự kiến quý tới", orientation="h", marker_color=LAM)
    fig2.update_layout(title=f"15 {'nhà bán hàng' if nhom == 'ma_nha_ban_hang' else 'kho'} lớn nhất (triệu đơn vị tiền)",
                       barmode="group", height=520, legend_orientation="h", margin=dict(t=50))
    st.plotly_chart(fig2, width="stretch")

# ------------------------------------------------------------------ 2. đề xuất nhập hàng
elif trang == TRANG[1]:
    st.header("Đề xuất nhập hàng quý tới" + ten_pham_vi)
    st.caption("\"Đề xuất có cho quý tới\" là số sản phẩm nên có sẵn cho cả 13 tuần, đã cộng phần dự phòng để đủ hàng trong "
               "phần lớn trường hợp. Chưa trừ hàng đang có trong kho: hãy trừ tồn kho hiện có trước khi đặt.")
    u = loc(doc("uu_tien_nhap")).sort_values("thu_hang").copy()
    u["nha_ban_hang"], u["kieu"] = u["ma_nha_ban_hang"].map(nbh_dim), u["ma_kieu_ban"].map(kb_dim)
    u["ly_do_hien"] = u["ly_do"].map(ly_do_de_hieu)
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    hd = c1.multiselect("Hành động", HANH_DONG)
    kho = c2.selectbox("Kho", ["Tất cả"] + sorted(u["ma_kho"].unique().tolist()))
    sp = c3.text_input("Mã sản phẩm")
    top = c4.slider("Số dòng", 10, 500, 50, 10)
    if hd:
        u = u[u["hanh_dong"].isin(hd)]
    if kho != "Tất cả":
        u = u[u["ma_kho"] == kho]
    if sp.strip().isdigit():
        u = u[u["ma_san_pham"] == int(sp)]
    c = st.columns(5)
    the(c[0], "Mặt hàng", so(len(u)), "sản phẩm × kho")
    for col, ten, mau in zip(c[1:], HANH_DONG, [XANH, LAM, XAM, CAM]):
        the(col, ten, so((u["hanh_dong"] == ten).sum()), "mặt hàng", mau)
    hien = u[["thu_hang", "ma_san_pham", "nha_ban_hang", "ma_kho", "kieu", "hanh_dong", "doanh_so_13_tuan_truoc",
              "de_xuat_nhap", "du_bao_doanh_thu", "ly_do_hien"]].rename(columns={
        "thu_hang": "Ưu tiên", "ma_san_pham": "Mã sản phẩm", "nha_ban_hang": "Nhà bán hàng", "ma_kho": "Kho",
        "kieu": "Kiểu bán", "hanh_dong": "Hành động", "doanh_so_13_tuan_truoc": "Đã bán 13 tuần qua",
        "de_xuat_nhap": "Đề xuất có cho quý tới", "du_bao_doanh_thu": "Doanh thu dự kiến", "ly_do_hien": "Lý do"})
    st.dataframe(hien.head(top).round({"Doanh thu dự kiến": 0, "Đã bán 13 tuần qua": 0}), hide_index=True,
                 width="stretch", height=520)
    st.download_button("Tải danh sách (CSV, mở bằng Excel)", hien.to_csv(index=False).encode("utf-8-sig"),
                       "de_xuat_nhap_hang.csv", "text/csv")

# ------------------------------------------------------------------ 3. theo dõi sản phẩm
elif trang == TRANG[2]:
    st.header("Theo dõi sản phẩm" + ten_pham_vi)
    u = loc(doc("uu_tien_nhap")).sort_values("thu_hang")
    c1, c2 = st.columns(2)
    kho = c1.selectbox("Kho", sorted(u["ma_kho"].unique().tolist()))
    u = u[u["ma_kho"] == kho]
    lua = {f"SP {r.ma_san_pham:05d} · ưu tiên {r.thu_hang}": r.ma_chuoi for r in u.itertuples()}
    chon = c2.selectbox("Sản phẩm (xếp theo ưu tiên)", list(lua))
    r = u[u["ma_chuoi"] == lua[chon]].iloc[0]
    kieu = kb_dim.get(r["ma_kieu_ban"], "")
    loi, mau = DO_TIN.get(kieu, ("", XAM))
    k = st.columns(4)
    the(k[0], "Kiểu bán", kieu, "", mau)
    the(k[1], "Hành động", r["hanh_dong"], f"ưu tiên {r['thu_hang']}")
    the(k[2], "Đề xuất có cho quý tới", so(r["de_xuat_nhap"]) + " sản phẩm", f"đã bán 13 tuần qua: {so(r['doanh_so_13_tuan_truoc'])}")
    the(k[3], "Doanh thu dự kiến", trieu(r["du_bao_doanh_thu"], 2) if r["du_bao_doanh_thu"] >= 1e5 else so(r["du_bao_doanh_thu"]),
        f"khoảng {so(r['du_bao_p10'])} – {so(r['du_bao_p90'])}")
    st.markdown(f"<div style='border-left:6px solid {mau};padding:6px 12px'><b>Độ tin cậy:</b> {loi}<br>"
                f"<b>Lý do đề xuất:</b> {ly_do_de_hieu(r['ly_do'])}</div>", unsafe_allow_html=True)
    f = doc("fact_doanh_thu", ["ma_chuoi", "ma_tuan", "doanh_thu"])
    h = f[f["ma_chuoi"] == r["ma_chuoi"]].sort_values("ma_tuan")
    fd = doc("fact_du_bao", ["ma_chuoi", "ma_tuan", "la_quy_toi", "du_bao", "du_bao_p10", "du_bao_p90"])
    fd = fd[(fd["ma_chuoi"] == r["ma_chuoi"]) & (fd["la_quy_toi"] == 1)].sort_values("ma_tuan")
    fig = go.Figure()
    fig.add_scatter(x=pd.to_datetime(h["ma_tuan"]), y=h["doanh_thu"], name="Doanh thu thực tế", line_color=XAM)
    ve_du_kien(fig, pd.to_datetime(fd["ma_tuan"]), fd["du_bao"], fd["du_bao_p10"], fd["du_bao_p90"])
    fig.update_layout(height=430, legend_orientation="h", yaxis_title="Doanh thu tuần (đơn vị tiền)", margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ 4. chỉ số kinh doanh
elif trang == TRANG[3]:
    st.header("Chỉ số kinh doanh năm 2023" + ten_pham_vi)
    f = loc(doc("fact_doanh_thu", ["ma_chuoi", "ma_tuan", "ma_nha_ban_hang", "ma_kieu_ban", "doanh_thu", "la_san_pham_moi"]))
    f = f.merge(doc("dim_thoi_gian")[["ma_tuan", "nam", "quy", "ten_quy"]], on="ma_tuan")
    q = f.groupby("quy")["doanh_thu"].sum()
    dt23, dt22 = q.reindex([20231, 20232, 20233, 20234]).sum(), q.reindex([20221, 20222, 20223, 20224]).sum()
    d = f[f["nam"] == 2023]
    moi = d.loc[d["la_san_pham_moi"] == 1, "doanh_thu"].sum() / d["doanh_thu"].sum() if d["doanh_thu"].sum() else np.nan
    ngu_q = d.groupby("quy").apply(lambda g: g.loc[g["ma_kieu_ban"] == 5, "ma_chuoi"].nunique() / g["ma_chuoi"].nunique())
    tt = dt23 / dt22 - 1 if dt22 else np.nan
    k = st.columns(4)
    the(k[0], "Doanh thu năm 2023", trieu(dt23), "đơn vị tiền")
    the(k[1], "Tăng trưởng so với năm 2022", pt(tt, 1, True), "mục tiêu từ +10%", XANH if tt >= 0.10 else DO)
    the(k[2], "Tỷ trọng doanh thu sản phẩm mới", pt(moi), "mục tiêu từ 10%", XANH if moi >= 0.10 else DO)
    the(k[3], "Tỷ lệ sản phẩm ngừng bán", pt(ngu_q.mean()), "mục tiêu tối đa 15%", XANH if ngu_q.mean() <= 0.15 else DO)
    st.caption("Sản phẩm mới: bán chưa đủ 26 tuần. Ngừng bán (ngủ đông): 26 tuần liền không có đơn. "
               "Mục tiêu do nhóm đặt để minh hoạ.")
    c1, c2 = st.columns(2)
    quy = [20231, 20232, 20233, 20234]
    tang = [q.get(x, np.nan) / q.get(x - 10, np.nan) - 1 for x in quy]
    fig = go.Figure(go.Bar(x=["Q1", "Q2", "Q3", "Q4"], y=[100 * v for v in tang], text=[pt(v, 1, True) for v in tang],
                           marker_color=[XANH if v >= 0.10 else CAM for v in tang]))
    fig.add_hline(y=10, line_dash="dot", annotation_text="mục tiêu +10%")
    fig.update_layout(title="Tăng trưởng cùng kỳ theo quý 2023 (%)", height=360, margin=dict(t=50))
    c1.plotly_chart(fig, width="stretch")
    fig2 = go.Figure(go.Bar(x=["Q1", "Q2", "Q3", "Q4"], y=[100 * ngu_q.get(x, np.nan) for x in quy],
                            text=[pt(ngu_q.get(x, np.nan)) for x in quy],
                            marker_color=[XANH if ngu_q.get(x, 1) <= 0.15 else DO for x in quy]))
    fig2.add_hline(y=15, line_dash="dot", annotation_text="tối đa 15%")
    fig2.update_layout(title="Tỷ lệ sản phẩm ngừng bán theo quý 2023 (%)", height=360, margin=dict(t=50))
    c2.plotly_chart(fig2, width="stretch")
    kt = d.groupby("ma_kieu_ban")["doanh_thu"].sum().sort_values()
    fig3 = go.Figure(go.Bar(y=[kb_dim.get(i, i) for i in kt.index], x=kt.values / 1e6, orientation="h", marker_color=LAM,
                            text=[pt(v / kt.sum()) for v in kt.values]))
    fig3.update_layout(title="Doanh thu 2023 theo kiểu bán (triệu đơn vị tiền)", height=340, margin=dict(t=50))
    st.plotly_chart(fig3, width="stretch")

# ------------------------------------------------------------------ 5. cảnh báo dữ liệu
else:
    st.header("Cảnh báo dữ liệu" + ten_pham_vi)
    st.caption("Kiểm tra dữ liệu bán hàng trước mỗi lần cập nhật dự kiến. Dữ liệu có vấn đề làm số dự kiến kém tin cậy.")
    g = doc("giam_sat_kieu_hong")
    cuoi = g[g["thu_tu_moc"] == g["thu_tu_moc"].max()].set_index("chi_so")
    f = loc(doc("fact_doanh_thu", ["ma_tuan", "ma_nha_ban_hang"]))
    f["ma_tuan"] = pd.to_datetime(f["ma_tuan"])
    tuan_cuoi = f["ma_tuan"].max()
    nhan = f[f["ma_tuan"] == tuan_cuoi]
    canh_bao = [("Dữ liệu tuần mới", f"Đã nhận dữ liệu đến tuần {tuan_cuoi:%d/%m/%Y} ({so(len(nhan))} dòng).", XANH)]
    if ma_nbh is None:
        v = cuoi.loc["Tỷ lệ ô có bán thiếu giá hợp lệ, 13 tuần trước mốc", "gia_tri"]
        dau = g[g["chi_so"] == "Tỷ lệ ô có bán thiếu giá hợp lệ, 13 tuần trước mốc"].sort_values("thu_tu_moc")["gia_tri"].iloc[0]
        if v > 0.01:
            canh_bao.append(("Thiếu giá bán", f"Lần kiểm tra gần nhất (quý từ {cuoi['ten_moc'].iloc[0]}): {pt(v, 2)} số tuần có bán bị thiếu giá (đầu năm 2022 chỉ "
                             f"{pt(dau, 2)}). Đề nghị kiểm tra lại cách hệ thống bán hàng ghi giá.", DO))
        else:
            canh_bao.append(("Giá bán", f"Chỉ {pt(v, 2)} số tuần có bán bị thiếu giá: bình thường.", XANH))
        tl = cuoi.loc["Số chuỗi mới / trung bình 4 quý trước", "gia_tri"]
        canh_bao.append(("Sản phẩm mới", f"Số sản phẩm mới ra mắt gấp {so(tl, 2)} lần bình thường. Sản phẩm mới thường bán "
                         "được nhiều hơn mức dự kiến: nên đặt theo mức cao và rà soát thủ công.", CAM if tl > 1.2 else XANH))
        bias = cuoi.loc["Số nhóm Bias% vượt ±5 hai kỳ liền hoặc đổi dấu", "dat"]
        canh_bao.append(("Độ ổn định của dự kiến", "Mức dự kiến của một số kiểu bán lúc cao lúc thấp hơn thực tế giữa các quý; "
                         "dự kiến được làm lại đầu mỗi quý để cập nhật." if not bias else
                         "Dự kiến các kiểu bán ổn định qua các quý gần đây.", CAM if not bias else XANH))
        lap = cuoi.loc["Tỷ lệ ô có bán thuộc đoạn lặp từ 13 tuần", "dat"]
        canh_bao.append(("Số liệu lặp lại", "Không thấy số lượng bán lặp y hệt nhiều tuần liền." if lap else
                         "Có số lượng bán lặp y hệt nhiều tuần liền: có thể số liệu được nhập gộp.", XANH if lap else CAM))
    for ten, loi, mau in canh_bao:
        icon = {XANH: "✓", CAM: "!", DO: "⚠"}.get(mau, "·")
        st.markdown(f"<div style='border-left:6px solid {mau};padding:6px 12px;margin-bottom:8px'>"
                    f"<b>{icon} {ten}</b><br>{loi}</div>", unsafe_allow_html=True)
    st.subheader("Độ tin cậy của dự kiến theo kiểu bán")
    u = loc(doc("uu_tien_nhap"))
    bang = u.groupby("ma_kieu_ban").agg(mat_hang=("ma_chuoi", "count"), du_kien=("du_bao_doanh_thu", "sum")).reset_index()
    bang["Kiểu bán"] = bang["ma_kieu_ban"].map(kb_dim)
    bang["Lời khuyên"] = bang["Kiểu bán"].map(lambda k: DO_TIN.get(k, ("", ""))[0])
    bang["Mặt hàng"] = bang["mat_hang"].map(so)
    bang["Tỷ trọng doanh thu dự kiến"] = (bang["du_kien"] / bang["du_kien"].sum()).map(pt)
    st.dataframe(bang[["Kiểu bán", "Mặt hàng", "Tỷ trọng doanh thu dự kiến", "Lời khuyên"]], hide_index=True, width="stretch")
