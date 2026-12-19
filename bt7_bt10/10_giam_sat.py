"""Chương 7 – Vòng giám sát và huấn luyện lại; sơ đồ kiến trúc, lược đồ hình sao, KPI.

Chạy:  python scripts/10_giam_sat.py      (dưới 1 phút; cần 01, 06, 07 đã chạy)
Ghi:   reports/giam_sat/results.json, star_schema.sql, kpi.sql, fig01_kien_truc.png, fig02_luoc_do_hinh_sao.png,
       fig03_giam_sat_2023.png, fig04_psi.png

Chạy thử vòng giám sát trên 4 quý 2023 bằng chính dự báo của bản cuối, như thể số thực tế về từng tuần:
  - mỗi tuần: Bias% cộng dồn của từng nhóm kiểu bán và toàn bộ, MAE% tuần, điểm chất lượng dữ liệu;
  - cảnh báo khi |Bias% cộng dồn| của một nhóm (chiếm từ 5% doanh thu) vượt ngưỡng hai tuần liền, kể từ tuần thứ 3 của quý;
  - phản ứng nhanh: nhân phần dự báo còn lại của nhóm đó trong quý với (thực tế cộng dồn / dự báo cộng dồn), kẹp trong [0,7; 1,3];
  - mỗi quý: PSI của phân phối doanh thu tuần (ô có bán) so với 52 tuần trước; PSI > 0,25 thì huấn luyện lại ngay, không chờ lịch.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "giam_sat")
H = 13
TEST_ORIGINS = [131, 144, 157, 170]
BIAS_TH, MIN_WEEK, MIN_SHARE, CLIP = 0.05, 3, 0.05, (0.7, 1.3)
PSI_WARN, PSI_RETRAIN = 0.10, 0.25
GROUPS = ["smooth", "erratic", "intermittent", "lumpy", "new"]


def psi(ref, cur, bins):
    r = np.histogram(ref, bins)[0] / len(ref)
    c = np.histogram(cur, bins)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(((c - r) * np.log(c / r)).sum())


def vn1(F, A):
    a = A.sum()
    return (np.abs(F - A).sum() + abs((F - A).sum())) / a


def monitor(df):
    """Chạy thử vòng giám sát; trả về nhật ký cảnh báo và điểm trước / sau phản ứng nhanh của từng quý."""
    log, quarters = [], []
    for o, q in df.groupby("origin"):
        q = q.copy()
        q["adj"] = q["forecast"]
        share = q.groupby("group")["actual"].sum() / q["actual"].sum()
        fired = {}
        streak = {g: 0 for g in GROUPS + ["toàn bộ"]}
        weekly = []
        for k in range(1, H + 1):
            seen = q[q["h"] <= k]
            row = {"origin": str(o.date()), "h": k}
            for g in GROUPS + ["toàn bộ"]:
                d = seen if g == "toàn bộ" else seen[seen["group"] == g]
                a, f = d["actual"].sum(), d["forecast"].sum()
                b = (f - a) / a if a > 0 else np.nan
                row[f"bias_{g}"] = b
                over = (k >= MIN_WEEK) and np.isfinite(b) and abs(b) > BIAS_TH and (g == "toàn bộ" or share.get(g, 0) >= MIN_SHARE)
                streak[g] = streak[g] + 1 if over else 0
                if streak[g] == 2 and g not in fired and g != "toàn bộ" and k < H:
                    factor = float(np.clip(a / f, *CLIP)) if f > 0 else 1.0
                    fired[g] = {"week": k, "bias": float(b), "factor": factor}
                    m = (q["group"] == g) & (q["h"] > k)
                    q.loc[m, "adj"] = q.loc[m, "forecast"] * factor
                    log.append({"origin": str(o.date()), "tuan_thu": k, "tuan": str((o + pd.Timedelta(weeks=k - 1)).date()), "nhom": g,
                                "bias_cong_don": float(b), "he_so": factor, "ty_trong_doanh_thu": float(share.get(g, 0))})
            wk = q[q["h"] == k]
            row["mae_tuan"] = float((wk["forecast"] - wk["actual"]).abs().sum() / wk["actual"].sum())
            weekly.append(row)
        quarters.append({"origin": str(o.date()), "vn1_truoc": float(vn1(q["forecast"].to_numpy(), q["actual"].to_numpy())),
                         "vn1_sau": float(vn1(q["adj"].to_numpy(), q["actual"].to_numpy())), "n_canh_bao": len(fired),
                         "nhom_truoc_sau": {g: {"truoc": float(vn1(d["forecast"].to_numpy(), d["actual"].to_numpy())),
                                                "sau": float(vn1(d["adj"].to_numpy(), d["actual"].to_numpy()))}
                                            for g, d in q.groupby("group") if g in fired and d["actual"].sum() > 0},
                         "weekly": weekly})
    return log, quarters


# ---------------------------------------------------------------- sơ đồ
def box(ax, x, y, w, h, title, body="", fc="#eef3fb", ec="#4c72b0", fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="top", fontsize=fs + 0.5, weight="bold")
    if body:
        ax.text(x + w / 2, y + h - 0.42, body, ha="center", va="top", fontsize=fs - 1, linespacing=1.35)


def arrow(ax, p, q, color="#333", style="-|>", lw=1.3, ls="-", rad=0.0, text=None, tpos=0.5, toff=(0, 0.12)):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text(p[0] + (q[0] - p[0]) * tpos + toff[0], p[1] + (q[1] - p[1]) * tpos + toff[1], text, fontsize=7.5, color=color, ha="center")


def fig_architecture(path):
    fig, ax = plt.subplots(figsize=(16.5, 9.2))
    ax.set_xlim(0, 16.6); ax.set_ylim(0.2, 9.4); ax.axis("off")
    ax.text(8.1, 9.2, "Kiến trúc dự báo doanh thu VN1 và vòng giám sát – huấn luyện lại", ha="center", fontsize=14, weight="bold")
    ax.text(0.2, 8.95, "Luồng dự báo", fontsize=9, color="#555", style="italic")
    box(ax, 0.2, 7.0, 2.4, 1.8, "1. Nguồn", "Sales, Price theo tuần\n(bảng rộng, 15.053 chuỗi)\nmỗi tuần thêm 1 cột", fc="#f4f4f4", ec="#777")
    box(ax, 3.0, 7.0, 2.9, 1.8, "2. Nạp & kiểm tra DQ", "14 luật, 6 khía cạnh\nđiền giá gần nhất trước mốc\ncờ đột biến, đoạn phẳng", fc="#fdf2e9", ec="#dd8452")
    box(ax, 6.3, 6.6, 3.5, 2.2, "3. Kho dữ liệu (hình sao)", "fact_du_bao · fact_doanh_thu_tuan\nfact_giam_sat\ndim_tuan · dim_chuoi · dim_kho\ndim_nha_ban_hang · dim_nhom_nhu_cau\ndim_phien_ban_mo_hinh · dim_luat", fc="#eaf5ec", ec="#55a868")
    box(ax, 10.2, 7.0, 2.7, 1.8, "4. Kho đặc trưng", "tính tại mốc, chỉ dùng\ntuần trước mốc; thêm\nkiểu bán, cụm, cờ luật", fc="#eef3fb")
    box(ax, 13.3, 7.0, 2.6, 1.8, "5. Huấn luyện", "HGB Poisson + trung vị,\nTSB, naive, TB 13 tuần\ntrộn theo nhóm", fc="#eef3fb")
    box(ax, 13.3, 4.3, 2.6, 1.8, "6. Sổ đăng ký mô hình", "phiên bản, cấu hình,\ntỷ lệ trộn, điểm val\nchampion / challenger", fc="#eef3fb")
    box(ax, 10.2, 4.3, 2.7, 1.8, "7. Dự báo theo lô", "đầu mỗi quý: 13 tuần\n× 15.053 chuỗi, khoảng 80%\n→ fact_du_bao", fc="#eef3fb")
    box(ax, 6.3, 4.3, 3.5, 1.8, "8. Bảng điều khiển KPI", "Nhà bán hàng: dự báo quý, hàng cần nhập\nQuản trị: VN1, MAE%, Bias%, MASE,\nchi phí sai số quy ra tiền", fc="#f6eefa", ec="#8172b3")
    ax.text(0.2, 6.3, "Vòng giám sát – huấn luyện lại", fontsize=9, color="#c44e52", style="italic")
    box(ax, 0.2, 4.3, 5.7, 1.8, "9. Giám sát hằng tuần (khi số thực tế về)", "Bias% cộng dồn theo nhóm · MAE% tuần · điểm DQ tuần\n"
        "PSI doanh thu (hằng quý) · tỷ lệ chuỗi mới · độ phủ khoảng 80%\nđộ tin cậy thực tế của luật kết hợp", fc="#fbeaea", ec="#c44e52")
    box(ax, 0.2, 0.9, 3.6, 2.4, "10. Cổng quyết định", "|Bias%| nhóm > 5% hai tuần liền\n→ hiệu chỉnh nhanh\nPSI > 0,25, DQ < 0,95, hoặc\ncảnh báo lặp 2 quý liền\n→ huấn luyện lại ngay", fc="#fbeaea", ec="#c44e52")
    box(ax, 4.3, 0.9, 3.4, 2.4, "11a. Hiệu chỉnh nhanh", "nhân phần dự báo còn lại\ncủa nhóm trong quý với\nthực tế / dự báo cộng dồn\n(kẹp 0,7–1,3), không đổi mô hình", fc="#fff7e0", ec="#c9a227")
    box(ax, 8.2, 0.9, 3.6, 2.4, "12. Khai phá lại luật", "mỗi quý, cửa sổ 2 năm\ngiữ luật nếu độ tin cậy giảm\n≤ 10 điểm và lift ≥ 1,2\n→ dim_luat phiên bản mới\n→ cờ luật vào kho đặc trưng", fc="#fff7e0", ec="#c9a227")
    box(ax, 12.3, 0.9, 3.6, 2.4, "11b. Huấn luyện lại", "theo lịch: đầu mỗi quý\nngoài lịch: khi cổng 10 yêu cầu\nchallenger phải thắng champion\ntrên 4 quý gần nhất mới thay", fc="#fff7e0", ec="#c9a227")
    arrow(ax, (2.6, 7.9), (3.0, 7.9)); arrow(ax, (5.9, 7.9), (6.3, 7.9)); arrow(ax, (9.8, 7.9), (10.2, 7.9)); arrow(ax, (12.9, 7.9), (13.3, 7.9))
    arrow(ax, (14.6, 7.0), (14.6, 6.1)); arrow(ax, (13.3, 5.2), (12.9, 5.2)); arrow(ax, (10.2, 5.2), (9.8, 5.2))
    arrow(ax, (8.05, 6.6), (8.05, 6.1), text="đọc KPI", toff=(0.45, -0.05))
    arrow(ax, (6.3, 5.2), (5.9, 5.2), color="#c44e52", lw=1.6)
    arrow(ax, (4.45, 7.0), (3.3, 6.1), color="#dd8452", ls="--", text="điểm DQ tuần", tpos=0.5, toff=(0.75, 0.0))
    arrow(ax, (2.0, 4.3), (2.0, 3.3), color="#c44e52", lw=1.8)
    arrow(ax, (3.8, 2.1), (4.3, 2.1), color="#c9a227", lw=1.6, text="lệch nhỏ", toff=(0, 0.12))
    ax.plot([2.0, 2.0, 14.1], [0.9, 0.55, 0.55], color="#c9a227", lw=1.6)
    arrow(ax, (14.1, 0.55), (14.1, 0.9), color="#c9a227", lw=1.6)
    ax.text(8.0, 0.3, "trôi lớn hoặc đến lịch → huấn luyện lại", fontsize=7.5, color="#c9a227", ha="center")
    arrow(ax, (6.0, 3.3), (7.4, 4.3), color="#c9a227", ls="--", text="ghi đè dự báo", tpos=0.5, toff=(-0.6, 0.05))
    arrow(ax, (12.3, 2.1), (11.8, 2.1), color="#c9a227")
    ax.annotate("", xy=(15.9, 7.6), xytext=(15.9, 2.4), arrowprops=dict(arrowstyle="-|>", color="#c44e52", lw=2.2, connectionstyle="arc3,rad=0.35"))
    ax.text(16.45, 5.0, "vòng huấn luyện lại", rotation=90, fontsize=8.5, color="#c44e52", va="center", ha="center", weight="bold")
    fig.savefig(path, dpi=140, bbox_inches="tight"); plt.close(fig)


def fig_star(path):
    fig, ax = plt.subplots(figsize=(15, 10))
    ax.set_xlim(0, 15); ax.set_ylim(0, 10); ax.axis("off")
    ax.text(7.5, 9.75, "Lược đồ hình sao của kho dữ liệu dự báo VN1", ha="center", fontsize=13, weight="bold")
    ax.text(7.5, 9.4, "fact_du_bao ở tâm, mỗi dòng là một (chuỗi, tuần mục tiêu, mốc dự báo, phiên bản mô hình)", ha="center", fontsize=9, color="#555")

    def table(x, y, w, name, cols, fc, ec):
        h = 0.4 + 0.28 * len(cols)
        ax.add_patch(FancyBboxPatch((x, y - h), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc=fc, ec=ec, lw=1.4))
        ax.add_patch(FancyBboxPatch((x, y - 0.4), w, 0.4, boxstyle="square,pad=0.02", fc=ec, ec=ec))
        ax.text(x + w / 2, y - 0.2, name, ha="center", va="center", fontsize=9.5, color="white", weight="bold")
        for i, c in enumerate(cols):
            ax.text(x + 0.12, y - 0.4 - 0.28 * (i + 0.55), c, fontsize=8, va="center", color="#222")
        return (x, y - h, w, h)
    F = table(5.4, 7.5, 4.2, "fact_du_bao", ["FK chuoi_id → dim_chuoi", "FK tuan_id → dim_tuan (tuần mục tiêu)", "FK moc_tuan_id → dim_tuan (mốc dự báo)",
                                            "FK phien_ban_id → dim_phien_ban_mo_hinh", "FK nhom_id → dim_nhom_nhu_cau", "FK kho_id → dim_kho",
                                            "FK nha_ban_hang_id → dim_nha_ban_hang", "số đo: du_bao, can_duoi_80, can_tren_80",
                                            "số đo: thuc_te, du_bao_naive, sai_so", "h (1–13), co_hieu_chinh, he_so"],
              "#fff4e6", "#dd8452")
    dims = {
        "dim_tuan": ((0.3, 9.0), ["PK tuan_id", "ngay_dau_tuan", "tuan_iso, thang, quy, nam", "co_cao_diem (tuần 47–51)"]),
        "dim_chuoi": ((0.3, 6.0), ["PK chuoi_id (nhà bán_kho_sản phẩm)", "san_pham_id", "ngay_ra_mat, ngay_bat_dau_ls", "co_giai_doan_phang"]),
        "dim_kho": ((0.3, 2.8), ["PK kho_id", "nha_ban_hang_id", "so_chuoi_dang_ban"]),
        "dim_nha_ban_hang": ((5.75, 2.3), ["PK nha_ban_hang_id", "so_kho, so_chuoi", "nguong_canh_bao_rieng"]),
        "dim_nhom_nhu_cau": ((11.2, 9.0), ["PK nhom_id", "chuoi_id, moc (SCD loại 2)", "kieu_ban, ADI, CV²", "cum_kmeans, co_mua_vu_q4"]),
        "dim_phien_ban_mo_hinh": ((11.2, 6.0), ["PK phien_ban_id", "ngay_huan_luyen, cua_so_du_lieu", "cau_hinh, ty_le_tron", "diem_vn1_val, champion/challenger"]),
        "dim_luat": ((11.2, 2.8), ["PK luat_id, phien_ban", "ve_trai, ve_phai", "do_ho_tro, do_tin_cay, lift", "hieu_luc_tu / den, trang_thai"]),
    }
    boxes = {k: table(x, y, 3.5, k, cols, "#eef3fb", "#4c72b0") for k, ((x, y), cols) in dims.items()}
    fx, fy, fw, fh = F
    for k, (x, y, w, h) in boxes.items():
        if k == "dim_nha_ban_hang":
            ax.plot([x + w / 2, x + w / 2], [y + h, fy], color="#4c72b0", lw=1.3)
            continue
        left = x < fx
        px = x + w if left else x
        tx = fx if left else fx + fw
        ty = min(max(y + h / 2, fy + 0.3), fy + fh - 0.3)
        ax.plot([px, tx], [y + h / 2, ty], color="#4c72b0", lw=1.3, ls="--" if k == "dim_luat" else "-")
    ax.text(10.4, 2.75, "qua bảng cầu\nbridge_chuoi_luat", fontsize=7.5, color="#4c72b0", ha="center")
    ax.text(7.5, 0.55, "Hai bảng sự kiện phụ dùng chung các bảng chiều trên (dạng chòm sao): fact_doanh_thu_tuan (chuoi_id, tuan_id, so_luong, gia, doanh_thu, cờ)\n"
            "và fact_giam_sat (tuan_id, kieu_ban, phien_ban_id, mae_pct, bias_cong_don, psi, diem_dq, canh_bao, hanh_dong).",
            ha="center", fontsize=8.5, color="#444", style="italic")
    fig.savefig(path, dpi=140, bbox_inches="tight"); plt.close(fig)


STAR_SQL = """-- Lược đồ hình sao cho kho dữ liệu dự báo VN1 (cú pháp PostgreSQL)
CREATE TABLE dim_tuan (tuan_id INT PRIMARY KEY, ngay_dau_tuan DATE, tuan_iso SMALLINT, thang SMALLINT, quy SMALLINT, nam SMALLINT,
                       co_cao_diem BOOLEAN, co_black_friday BOOLEAN);
CREATE TABLE dim_nha_ban_hang (nha_ban_hang_id INT PRIMARY KEY, so_kho INT, so_chuoi INT, nguong_canh_bao_rieng NUMERIC(5,3));
CREATE TABLE dim_kho (kho_id INT PRIMARY KEY, nha_ban_hang_id INT REFERENCES dim_nha_ban_hang, so_chuoi_dang_ban INT);
CREATE TABLE dim_chuoi (chuoi_id VARCHAR(40) PRIMARY KEY, san_pham_id INT, kho_id INT REFERENCES dim_kho,
                        nha_ban_hang_id INT REFERENCES dim_nha_ban_hang, ngay_ra_mat DATE, ngay_bat_dau_ls DATE, co_giai_doan_phang BOOLEAN);
CREATE TABLE dim_nhom_nhu_cau (nhom_id BIGSERIAL PRIMARY KEY, chuoi_id VARCHAR(40) REFERENCES dim_chuoi, moc_tuan_id INT REFERENCES dim_tuan,
                               kieu_ban VARCHAR(20), adi NUMERIC, cv2 NUMERIC, cum_kmeans VARCHAR(40), co_mua_vu_q4 BOOLEAN, co_ngoai_lai BOOLEAN,
                               hieu_luc_tu DATE, hieu_luc_den DATE);                       -- SCD loại 2: nhãn đổi theo từng mốc
CREATE TABLE dim_phien_ban_mo_hinh (phien_ban_id INT PRIMARY KEY, ngay_huan_luyen DATE, cua_so_tu DATE, cua_so_den DATE, cau_hinh JSONB,
                                    ty_le_tron JSONB, diem_vn1_validation NUMERIC(6,4), trang_thai VARCHAR(12), ly_do_huan_luyen VARCHAR(40));
CREATE TABLE fact_doanh_thu_tuan (chuoi_id VARCHAR(40) REFERENCES dim_chuoi, tuan_id INT REFERENCES dim_tuan, so_luong INT, gia NUMERIC,
                                  doanh_thu NUMERIC, co_dot_bien BOOLEAN, co_gia_dien BOOLEAN, PRIMARY KEY (chuoi_id, tuan_id));
CREATE TABLE fact_du_bao (chuoi_id VARCHAR(40) REFERENCES dim_chuoi, tuan_id INT REFERENCES dim_tuan, moc_tuan_id INT REFERENCES dim_tuan,
                          phien_ban_id INT REFERENCES dim_phien_ban_mo_hinh, nhom_id BIGINT REFERENCES dim_nhom_nhu_cau, h SMALLINT,
                          du_bao NUMERIC, can_duoi_80 NUMERIC, can_tren_80 NUMERIC, du_bao_naive NUMERIC,
                          thuc_te NUMERIC,                                               -- điền khi số thực tế về
                          co_hieu_chinh BOOLEAN DEFAULT FALSE, he_so NUMERIC DEFAULT 1,
                          PRIMARY KEY (chuoi_id, tuan_id, moc_tuan_id, phien_ban_id));
CREATE TABLE fact_giam_sat (tuan_id INT REFERENCES dim_tuan, kieu_ban VARCHAR(20), phien_ban_id INT REFERENCES dim_phien_ban_mo_hinh,
                            mae_pct NUMERIC, bias_cong_don NUMERIC, psi NUMERIC, diem_dq NUMERIC, canh_bao VARCHAR(40), hanh_dong VARCHAR(40),
                            PRIMARY KEY (tuan_id, kieu_ban, phien_ban_id));
"""

KPI_SQL = """-- KPI tính thẳng từ fact_du_bao (chỉ các ô đã có thực tế, bỏ giai đoạn số liệu phẳng)
-- 1. Điểm VN1 của từng kỳ 13 tuần = MAE% + |Bias%|
SELECT moc_tuan_id,
       SUM(ABS(du_bao - thuc_te)) / SUM(thuc_te)                                   AS mae_pct,
       SUM(du_bao - thuc_te) / SUM(thuc_te)                                        AS bias_pct,
       SUM(ABS(du_bao - thuc_te)) / SUM(thuc_te) + ABS(SUM(du_bao - thuc_te)) / SUM(thuc_te) AS diem_vn1,
       1 - SUM(ABS(du_bao - thuc_te)) / NULLIF(SUM(ABS(du_bao_naive - thuc_te)), 0) AS muc_giam_so_voi_naive
FROM fact_du_bao f JOIN dim_chuoi c USING (chuoi_id)
WHERE thuc_te IS NOT NULL AND phien_ban_id = :phien_ban
GROUP BY moc_tuan_id;

-- 2. Bias% cộng dồn theo nhóm, từng tuần trong quý (đầu vào của cổng quyết định)
SELECT f.moc_tuan_id, n.kieu_ban, f.tuan_id,
       SUM(SUM(du_bao - thuc_te)) OVER w / NULLIF(SUM(SUM(thuc_te)) OVER w, 0) AS bias_cong_don
FROM fact_du_bao f JOIN dim_nhom_nhu_cau n USING (nhom_id)
WHERE thuc_te IS NOT NULL
GROUP BY f.moc_tuan_id, n.kieu_ban, f.tuan_id
WINDOW w AS (PARTITION BY f.moc_tuan_id, n.kieu_ban ORDER BY f.tuan_id);

-- 3. Độ phủ khoảng 80%
SELECT moc_tuan_id, AVG(CASE WHEN thuc_te BETWEEN can_duoi_80 AND can_tren_80 THEN 1.0 ELSE 0 END) AS do_phu_80
FROM fact_du_bao WHERE thuc_te IS NOT NULL GROUP BY moc_tuan_id;

-- 4. Chi phí sai số quy ra tiền (tham số biên lợi nhuận m, chi phí tồn kho mỗi quý h, tỷ lệ giá vốn g)
SELECT moc_tuan_id,
       SUM(GREATEST(tong_du_bao - tong_thuc_te, 0)) * :g * :h  AS chi_phi_ton_du,
       SUM(GREATEST(tong_thuc_te - tong_du_bao, 0)) * :m       AS loi_nhuan_mat
FROM (SELECT chuoi_id, moc_tuan_id, SUM(du_bao) tong_du_bao, SUM(thuc_te) tong_thuc_te
      FROM fact_du_bao WHERE thuc_te IS NOT NULL GROUP BY chuoi_id, moc_tuan_id) q
GROUP BY moc_tuan_id;
"""


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_parquet(os.path.join(ROOT, "reports", "forecast_v2", "forecasts_test_v2.parquet"))
    long = pd.read_parquet(os.path.join(ROOT, "clean", "vn1_long.parquet"), columns=["unique_id", "week", "revenue", "sales", "is_flat_period", "first_sale_week"])
    flat = long.loc[long["is_flat_period"], ["unique_id", "week"]].assign(_f=True)
    df = df.merge(flat, on=["unique_id", "week"], how="left")
    df = df[df["_f"].isna()].drop(columns="_f")
    res = {"params": {"bias_threshold": BIAS_TH, "min_week": MIN_WEEK, "min_group_share": MIN_SHARE, "clip": CLIP,
                      "psi_warn": PSI_WARN, "psi_retrain": PSI_RETRAIN}}

    log, quarters = monitor(df)
    res["alert_log"] = log
    res["quarters"] = [{k: v for k, v in q.items() if k != "weekly"} for q in quarters]
    res["vn1_mean_truoc"] = float(np.mean([q["vn1_truoc"] for q in quarters]))
    res["vn1_mean_sau"] = float(np.mean([q["vn1_sau"] for q in quarters]))

    # PSI theo quý 2022–2023 của doanh thu tuần (ô có bán, log10), tham chiếu = 52 tuần trước quý
    nz = long[(long["revenue"] > 0) & ~long["is_flat_period"]].copy()
    nz["lr"] = np.log10(nz["revenue"])
    weeks = np.sort(long["week"].unique())
    psis = []
    for o in [79, 92, 105, 118] + TEST_ORIGINS:
        w0 = weeks[o]
        ref = nz[(nz["week"] < w0) & (nz["week"] >= weeks[o - 52])]["lr"].to_numpy()
        cur = nz[(nz["week"] >= w0) & (nz["week"] < weeks[min(o + H, len(weeks) - 1)] + np.timedelta64(1, "D"))]["lr"].to_numpy()
        bins = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
        bins[0], bins[-1] = -np.inf, np.inf
        n_new = long[(long["first_sale_week"] >= w0) & (long["first_sale_week"] < w0 + np.timedelta64(91, "D"))]["unique_id"].nunique()
        n_act = long[(long["week"] >= w0) & (long["week"] < w0 + np.timedelta64(91, "D")) & (long["sales"] > 0)]["unique_id"].nunique()
        psis.append({"quy_bat_dau": str(pd.Timestamp(w0).date()), "psi": psi(ref, cur, bins), "chuoi_moi": int(n_new),
                     "ty_le_chuoi_moi": float(n_new / max(n_act, 1)), "so_chuoi_co_ban": int(n_act)})
    res["psi"] = psis
    dq = pd.read_csv(os.path.join(ROOT, "reports", "dq", "dq_weekly_monitor.csv"), parse_dates=["week"])
    dq23 = dq[dq["week"] >= "2023-01-02"]
    res["dq_2023"] = {c: {"min": float(dq23[c].min()), "mean": float(dq23[c].mean()), "n_below_0.95": int((dq23[c] < 0.95).sum())}
                      for c in ("hop_le_gia", "nhat_quan", "chinh_xac_proxy", "khong_lap_R9", "khong_dot_bien_R8")}

    # hình
    fig_architecture(os.path.join(OUT, "fig01_kien_truc.png"))
    fig_star(os.path.join(OUT, "fig02_luoc_do_hinh_sao.png"))
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), sharey=True)
    for ax, q in zip(axes, quarters):
        w = pd.DataFrame(q["weekly"])
        for g, c in zip(GROUPS + ["toàn bộ"], ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "k"]):
            ax.plot(w["h"], w[f"bias_{g}"] * 100, color=c, lw=2 if g == "toàn bộ" else 1, label=g)
        ax.axhspan(-BIAS_TH * 100, BIAS_TH * 100, color="#ddd", alpha=0.5)
        for a in [a for a in log if a["origin"] == q["origin"]]:
            ax.plot(a["tuan_thu"], a["bias_cong_don"] * 100, "v", color="red", ms=8)
        ax.set_title(f"Quý từ {q['origin']}\nVN1 {q['vn1_truoc'] * 100:.1f} → {q['vn1_sau'] * 100:.1f}", fontsize=9)
        ax.set_xlabel("Tuần trong quý"); ax.set_ylim(-40, 40)
    axes[0].set_ylabel("Bias% cộng dồn"); axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Chạy thử vòng giám sát trên 2023 (vùng xám: ±5%; tam giác đỏ: cảnh báo và hiệu chỉnh nhanh)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig03_giam_sat_2023.png"), dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar([p["quy_bat_dau"] for p in psis], [p["psi"] for p in psis], color=["#c44e52" if p["psi"] > PSI_RETRAIN else "#dd8452" if p["psi"] > PSI_WARN else "#55a868" for p in psis])
    ax.axhline(PSI_WARN, ls="--", color="#dd8452"); ax.axhline(PSI_RETRAIN, ls="--", color="#c44e52")
    ax.set_title("PSI doanh thu tuần của mỗi quý so với 52 tuần trước"); ax.tick_params(axis="x", rotation=30, labelsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig04_psi.png"), dpi=130); plt.close(fig)

    with open(os.path.join(OUT, "star_schema.sql"), "w", encoding="utf-8") as f:
        f.write(STAR_SQL)
    with open(os.path.join(OUT, "kpi.sql"), "w", encoding="utf-8") as f:
        f.write(KPI_SQL)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("alert_log", "quarters", "vn1_mean_truoc", "vn1_mean_sau", "psi", "dq_2023")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
