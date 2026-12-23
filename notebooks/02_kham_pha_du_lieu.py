# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Khám phá dữ liệu (EDA) VN1
#
# **Đề tài:** Dự báo doanh thu theo quý theo nhóm kiểu nhu cầu cho sản phẩm của nhà bán hàng trực tuyến (dữ liệu VN1). Nhóm 8, DS317.R11.
#
# Notebook trả lời câu hỏi: dữ liệu VN1 có những đặc điểm gì, và mỗi đặc điểm buộc mô hình dự báo phải làm gì. Các con số khớp mục 3.5 của báo cáo.
#
# | Phần | Câu hỏi | Hệ quả cho mô hình |
# |---|---|---|
# | 1–2 | Dữ liệu gồm những gì, sau làm sạch còn bao nhiêu | Hạt dữ liệu: một chuỗi × một tuần |
# | 3 | Doanh thu và số chuỗi thay đổi thế nào theo thời gian | Luôn có chuỗi mới, cần nhóm riêng |
# | 4 | Mùa vụ mạnh đến đâu, ở cấp nào | Hệ số mùa vụ tính ở cấp tổng và cấp nhà bán hàng |
# | 5 | Doanh thu tập trung ra sao | Đọc kết quả theo nhóm và theo cấp |
# | 6–7 | Chuỗi bán thưa đến mức nào, ngừng bán thì sao | Chia nhóm Syntetos–Boylan, nhóm ngủ đông |
# | 8 | Giá ảnh hưởng đến lượng bán bao nhiêu | Giá chỉ là đặc trưng phụ |
# | 9 | Vòng đời và đột biến | Gắn cờ đột biến, không sửa |
# | 10 | Giai đoạn số liệu phẳng của nhà bán hàng 0 | Hai phiên bản dữ liệu V1 (cắt) và V2 (giữ) |
# | 11–12 | Tập kiểm tra gồm gì, cách đơn giản sai bao nhiêu | Chọn naive làm mốc so sánh |
#
# **Quy ước.** Giai đoạn huấn luyện là 131 tuần đầu (06/07/2020 đến 02/01/2023), giai đoạn kiểm tra là 52 tuần cuối (09/01/2023 đến 01/01/2024). Các thống kê về hành vi chuỗi chỉ tính trên giai đoạn huấn luyện để không nhìn trước tập kiểm tra. Doanh thu = số lượng × giá; đơn vị tiền của bộ dữ liệu không được công bố.
#
# **Cách chạy.** Chạy `scripts/01_clean.py` trước để có `clean/`. Notebook chỉ đọc `raw/` và `clean/`, không ghi tệp nào. Dựng lại bản có kết quả: `python scripts/run_notebook.py notebooks/02_kham_pha_du_lieu.py` (cần `pandas`, `pyarrow`, `matplotlib`, `statsmodels`, `jupytext`).

# %%
import os
import warnings

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from statsmodels.tsa.seasonal import STL

warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
RAW = os.environ.get("VN1_DATA_DIR") or next((p for p in (os.path.join(ROOT, "raw"), os.path.join(ROOT, "..", "data", "raw", "vn1-forecasting"))
                                              if os.path.isdir(p)), os.path.join(ROOT, "raw"))
CLEAN = os.path.join(ROOT, "clean")
FILES = ["Phase 0 - Sales.csv", "Phase 0 - Price.csv", "Phase 1 - Sales.csv", "Phase 1 - Price.csv", "Phase 2 - Sales.csv"]
TEST_WEEKS, HORIZON = 52, 13

BLUE, ORANGE, AQUA, GRAY, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 11,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                     "legend.frameon": False, "figure.dpi": 110, "font.size": 10})


def vn(x, d=0):
    """Số kiểu Việt Nam: dấu chấm ngăn nghìn, dấu phẩy thập phân."""
    s = f"{x:,.{d}f}"
    if float(s.replace(",", "")) == 0:
        s = s.lstrip("-")
    return s.replace(",", "\u2009").replace(".", ",").replace("\u2009", ".").replace("-", "\u2212")


def pct(x, d=1):
    return vn(100 * x, d) + "%"


def show(df):
    display(df.style.hide(axis="index"))


def note(text):
    display(Markdown(text))


def trieu(ax, axis="y"):
    fmt = mticker.FuncFormatter(lambda v, _: vn(v / 1e6, 0) if abs(v) >= 1e7 or v == 0 else vn(v / 1e6, 1))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def top_share(values, p):
    v = np.sort(np.asarray(values, dtype=float))[::-1]
    return float(v[:max(1, int(round(len(v) * p)))].sum() / v.sum())


def gini(values):
    v = np.sort(np.asarray(values, dtype=float))
    n = len(v)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(v) / (n * v.sum()))


# %% [markdown]
# ## 1. Dữ liệu gốc
#
# Bộ VN1 của cuộc thi dự báo VN1 năm 2024 (SupChains, Flieber, Syrup Tech), bản trên Kaggle, giấy phép CC BY 4.0. Gồm 5 tệp CSV dạng bảng rộng: mỗi dòng là một chuỗi (bộ ba mã nhà bán hàng, kho, sản phẩm), mỗi cột là một tuần, ghi theo ngày thứ Hai. Tệp Sales chứa số lượng bán, tệp Price chứa giá bán bình quân và để trống khi tuần đó không bán. Mọi mã đã được ẩn danh thành số nguyên.

# %%
if all(os.path.exists(os.path.join(RAW, f)) for f in FILES):
    raw = {f: pd.read_csv(os.path.join(RAW, f)) for f in FILES}
    rows = []
    for f, d in raw.items():
        v = d.iloc[:, 3:]
        rows.append({"Tệp": f, "Số chuỗi": vn(len(d)), "Số tuần": v.shape[1], "Tuần đầu": v.columns[0], "Tuần cuối": v.columns[-1],
                     "Ô trống": pct(v.isna().to_numpy().mean()), "Ô bằng 0": pct((v == 0).to_numpy().mean())})
    show(pd.DataFrame(rows))
    keys = pd.concat([raw[f].iloc[:, :3] for f in FILES[:4]]).drop_duplicates()
    note(f"Phase 0 và Phase 1 có chung **{vn(len(keys))} chuỗi** của **{keys['Client'].nunique()} nhà bán hàng**, "
         f"**{keys['Warehouse'].nunique()} kho** và **{vn(keys['Product'].nunique())} sản phẩm**; một sản phẩm có thể bán ở nhiều kho. "
         f"Phase 2 có số lượng bán thật của 13 tuần đầu năm 2024 nhưng không có giá, nên đề tài không dùng để chấm điểm.")
else:
    print(f"Không thấy 5 tệp gốc trong {RAW}; bỏ qua phần này. Đặt biến VN1_DATA_DIR hoặc chép tệp vào raw/.")

# %% [markdown]
# ## 2. Bảng sau làm sạch và cách chia tập
#
# `scripts/01_clean.py` chuyển bảng rộng thành bảng dài, mỗi dòng là một chuỗi trong một tuần, và:
#
# - bỏ các tuần trước lần bán đầu tiên của mỗi chuỗi (chuỗi chưa ra mắt), giữ số 0 sau lần bán đầu vì đó là thông tin bán thưa;
# - coi giá bằng 0 ở tuần có bán là thiếu, điền giá bằng giá gần nhất của chính chuỗi;
# - gắn cờ đột biến và giai đoạn số liệu phẳng của nhà bán hàng 0, không sửa giá trị.
#
# Chi tiết chất lượng dữ liệu nằm ở notebook `04_chat_luong_du_lieu`.

# %%
df = pd.read_parquet(os.path.join(CLEAN, "vn1_long.parquet"))
summ = pd.read_csv(os.path.join(CLEAN, "series_summary.csv"), parse_dates=["first_sale_week", "history_start_week"]).set_index("unique_id")
df["rev"] = df["revenue"].fillna(0.0)
weeks = pd.DatetimeIndex(sorted(df["week"].unique()))
W = weeks.values.astype("datetime64[ns]")
n_weeks = len(weeks)
n_train = n_weeks - TEST_WEEKS
split = weeks[n_train]
train, test = df[~df["is_test"]], df[df["is_test"]]
train_h = train[~train["is_flat_period"]]          # lịch sử dùng được cho thống kê hành vi chuỗi

# Ma trận chuỗi × tuần, bằng 0 trước tuần bán đầu tiên
R = df.pivot(index="unique_id", columns="week", values="rev").reindex(columns=weeks).fillna(0.0)
Q = df.pivot(index="unique_id", columns="week", values="sales").reindex(columns=weeks).fillna(0.0)
ids = R.index
Rv, Qv = R.to_numpy(), Q.to_numpy()
first_idx = np.searchsorted(W, summ.loc[ids, "first_sale_week"].values.astype("datetime64[ns]"))
start_idx = np.searchsorted(W, summ.loc[ids, "history_start_week"].values.astype("datetime64[ns]"))
active = np.arange(n_weeks)[None, :] >= first_idx[:, None]
active_h = np.arange(n_weeks)[None, :] >= start_idx[:, None]
flat_cell = active & ~active_h
client = summ.loc[ids, "client"].to_numpy()
c0 = client == 0

show(pd.DataFrame([
    {"Mục": "Số dòng (chuỗi × tuần)", "Giá trị": vn(len(df))},
    {"Mục": "Số ô bị bỏ vì chuỗi chưa ra mắt", "Giá trị": vn(len(ids) * n_weeks - len(df))},
    {"Mục": "Số chuỗi / nhà bán hàng / kho / sản phẩm",
     "Giá trị": f"{vn(len(ids))} / {df['client'].nunique()} / {df['warehouse'].nunique()} / {vn(df['product'].nunique())}"},
    {"Mục": "Khoảng thời gian", "Giá trị": f"{weeks[0]:%d/%m/%Y} đến {weeks[-1]:%d/%m/%Y} ({n_weeks} tuần)"},
    {"Mục": "Giai đoạn huấn luyện", "Giá trị": f"{n_train} tuần đến {weeks[n_train - 1]:%d/%m/%Y}, {vn(len(train))} dòng"},
    {"Mục": "Giai đoạn kiểm tra", "Giá trị": f"{TEST_WEEKS} tuần từ {split:%d/%m/%Y}, {vn(len(test))} dòng"},
]))

# %% [markdown]
# Các cột chính của bảng đã làm sạch. Cột "Biết lúc nào" cho biết giá trị có sẵn ở thời điểm nào; đặc trưng của mô hình chỉ được dùng những gì đã biết trước mốc dự báo.

# %%
show(pd.DataFrame([
    ("client, warehouse, product", "Mã nhà bán hàng, kho, sản phẩm; ghép thành unique_id", "Số nguyên", "Luôn có (khoá)"),
    ("week", "Ngày thứ Hai đầu tuần", "Ngày", "Biết trước (lịch)"),
    ("sales", "Số lượng bán trong tuần", "Số nguyên ≥ 0", "Cuối tuần đó"),
    ("price_raw", "Giá gốc; trống khi không bán", "Số thực", "Cuối tuần đó"),
    ("price", "Giá đã điền bằng giá gần nhất của chuỗi", "Số thực", "Tại mốc"),
    ("revenue", "Doanh thu = sales × price, biến mục tiêu", "Số thực", "Cuối tuần đó"),
    ("zero_run", "Số tuần liền không bán ngay trước tuần đó", "Số nguyên", "Đầu tuần đó"),
    ("is_spike", "Cờ đột biến: số lượng > 20 lần trung vị các tuần có bán", "Đúng/sai", "Cuối tuần đó"),
    ("is_flat_period", "Cờ giai đoạn số liệu phẳng của nhà bán hàng 0", "Đúng/sai", "Sau 29/08/2022"),
    ("is_test", "Tuần thuộc giai đoạn kiểm tra", "Đúng/sai", "Theo cách chia tập"),
], columns=["Cột", "Ý nghĩa", "Kiểu", "Biết lúc nào"]))

# %% [markdown]
# ## 3. Tổng quan theo thời gian
#
# Câu hỏi: doanh thu tăng thế nào, và số chuỗi đang bán thay đổi ra sao.

# %%
tot_rev, tot_units = Rv.sum(axis=0), Qv.sum(axis=0)
n_active = active.sum(axis=0)
s_rev = pd.Series(tot_rev, index=weeks)
year, iso_wk = weeks.year, weeks.isocalendar().week.to_numpy()
by_year = s_rev.groupby(year).sum()
normal_level = s_rev[iso_wk <= 40].groupby(year[iso_wk <= 40]).median()
q4_share = s_rev[weeks.month >= 10].groupby(year[weeks.month >= 10]).sum() / by_year
new_q = summ["first_sale_week"].dt.to_period("Q").value_counts().sort_index()
new_q_full = new_q[(new_q.index >= pd.Period("2020Q4")) & (new_q.index <= pd.Period("2023Q3"))]   # bỏ quý đầu (gồm mọi chuỗi đã bán từ trước) và quý cuối

show(pd.DataFrame([{"Năm": y, "Doanh thu (triệu)": vn(by_year[y] / 1e6, 1),
                    "Tăng so với năm trước": pct(by_year[y] / by_year[y - 1] - 1) if y > 2021 else "",
                    "Mức tuần thường, trung vị tuần 1–40 (triệu)": vn(normal_level[y] / 1e6, 2),
                    "Quý 4 / cả năm": pct(q4_share[y], 0),
                    "Chuỗi đã ra mắt cuối năm": vn(n_active[np.where(year == y)[0][-1]])} for y in (2021, 2022, 2023)]))

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(weeks, tot_rev, color=BLUE, lw=1.8, label="Doanh thu tuần (trục trái, triệu)")
trieu(ax)
ax.set_ylim(0)
ax2 = ax.twinx()
ax2.plot(weeks, n_active, color=ORANGE, lw=1.8, label="Số chuỗi đã ra mắt (trục phải)")
ax2.set_ylim(0)
ax2.grid(False)
ax2.spines["right"].set_visible(True)
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: vn(v)))
ax.axvline(split, color=INK, lw=1, ls="--")
ax.text(split, ax.get_ylim()[1] * 0.95, "  bắt đầu tập kiểm tra", color=MUTED, fontsize=9)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left")
ax.set_title("Doanh thu tuần của toàn bộ dữ liệu và số chuỗi đã ra mắt")
fig.tight_layout()
plt.show()

note(f"**Nhận xét.** Doanh thu tăng {pct(by_year[2022] / by_year[2021] - 1)} năm 2022 và {pct(by_year[2023] / by_year[2022] - 1)} năm 2023. "
     f"Tăng theo hai cách: mức tuần thường tăng từ {vn(normal_level[2021] / 1e6, 2)} lên {vn(normal_level[2023] / 1e6, 2)} triệu, "
     f"và đỉnh cuối năm làm quý 4 chiếm {pct(q4_share[[2021, 2022, 2023]].min(), 0)} đến {pct(q4_share[[2021, 2022, 2023]].max(), 0)} doanh thu cả năm. "
     f"Số chuỗi đã ra mắt tăng gần đều từ {vn(n_active[0])} lên {vn(n_active[-1])}; từ quý 4/2020 đến quý 3/2023, mỗi quý có {vn(new_q_full.min())} đến {vn(new_q_full.max())} chuỗi mới. "
     f"Vì ở mốc dự báo nào cũng có một phần doanh thu đến từ chuỗi lịch sử ngắn, đề tài tách riêng **nhóm mới** (dưới 26 tuần lịch sử).")

# %% [markdown]
# ## 4. Mùa vụ
#
# Câu hỏi: mùa vụ mạnh đến đâu, và có thấy được ở từng chuỗi không. Chỉ số mùa vụ là doanh thu tuần chia trung bình trượt 52 tuần (tức đã khử xu hướng); 1 là mức xu hướng. Nhà bán hàng 0 chiếm gần một phần ba doanh thu và có giai đoạn số liệu phẳng (phần 10), nên tính thêm một bản không có nhà bán hàng này.

# %%
def season_index(s):
    ratio = (s / s.rolling(52, center=True).mean()).dropna()
    return ratio.groupby(ratio.index.month).mean(), ratio.groupby(ratio.index.isocalendar().week.values).mean()


s_rev_o = pd.Series(Rv[~c0].sum(axis=0), index=weeks)
m_all, w_all = season_index(s_rev)
m_o, w_o = season_index(s_rev_o)
bf = {y: s_rev[(year == y) & (iso_wk == 47)].iloc[0] / s_rev[(year == y) & np.isin(iso_wk, [43, 44, 45, 46])].mean() for y in (2021, 2022, 2023)}

fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
axes[0].bar(m_all.index - 0.2, m_all.values, width=0.38, color=BLUE, label="Mọi nhà bán hàng")
axes[0].bar(m_o.index + 0.2, m_o.values, width=0.38, color=ORANGE, label="Không có nhà bán hàng 0")
axes[0].axhline(1, color=MUTED, lw=1)
axes[0].set_xticks(range(1, 13))
axes[0].set_xlabel("tháng")
axes[0].set_ylim(0.6, 1.65)
axes[0].legend(loc="upper left", fontsize=9)
axes[0].set_title("Chỉ số mùa vụ theo tháng")
axes[1].plot(w_all.index, w_all.values, color=BLUE)
axes[1].plot(w_o.index, w_o.values, color=ORANGE)
axes[1].axhline(1, color=MUTED, lw=1)
axes[1].set_xlabel("tuần ISO trong năm")
axes[1].set_title("Chỉ số mùa vụ theo tuần")
fig.tight_layout()
plt.show()

note(f"Chỉ số tháng 11 và tháng 12 là **{vn(m_all[11], 2)}** và **{vn(m_all[12], 2)}**; bỏ nhà bán hàng 0 thì là {vn(m_o[11], 2)} và {vn(m_o[12], 2)}. "
     f"Tuần Black Friday (tuần ISO 47) cao hơn trung bình 4 tuần trước đó "
     + ", ".join(f"{vn(v, 2)} lần ({y})" for y, v in bf.items()) + ".")

# %% [markdown]
# Phân rã STL (chu kỳ 52 tuần) tách doanh thu tổng thành xu hướng, mùa vụ và phần còn lại. Độ mạnh mùa vụ theo Hyndman & Athanasopoulos là `1 − Var(còn lại) / Var(mùa vụ + còn lại)`, trong khoảng 0 đến 1. Sau đó so tự tương quan (ACF) của doanh thu tổng với ACF của từng chuỗi có ít nhất 156 tuần lịch sử.

# %%
stl = STL(s_rev, period=52, seasonal=51, robust=False).fit()
f_season = max(0.0, 1 - np.var(stl.resid) / np.var(stl.seasonal + stl.resid))
f_trend = max(0.0, 1 - np.var(stl.resid) / np.var(stl.trend + stl.resid))


def acf_rows(X, nlags):
    Xc = X - X.mean(axis=1, keepdims=True)
    f = np.fft.rfft(Xc, n=2 * X.shape[1], axis=1)
    ac = np.fft.irfft(f * np.conj(f), axis=1)[:, :nlags + 1]
    return ac / ac[:, :1]


acf_total = acf_rows(tot_rev[None, :], 60)[0]
long_ok = (n_weeks - start_idx >= 156) & (Rv[:, -156:].std(axis=1) > 0)
acf_series = acf_rows(Rv[long_ok][:, -156:], 60)
bound = 1.96 / np.sqrt(156)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.4, 1]})
axes[0].plot(weeks, stl.seasonal, color=BLUE, lw=1.6)
axes[0].axhline(0, color=MUTED, lw=1)
trieu(axes[0])
axes[0].set_title(f"Thành phần mùa vụ STL của doanh thu tổng, triệu (độ mạnh {vn(f_season, 2)})")
lags = np.arange(1, 61)
axes[1].axhspan(-bound, bound, color=GRID, alpha=0.7, lw=0)
axes[1].plot(lags, acf_total[1:], color=BLUE, label="Doanh thu tổng")
axes[1].plot(lags, np.median(acf_series[:, 1:], axis=0), color=ORANGE, label=f"Trung vị {vn(long_ok.sum())} chuỗi")
axes[1].axhline(0, color=MUTED, lw=1)
axes[1].axvline(52, color=GRAY, lw=1, ls="--")
axes[1].set_xlabel("độ trễ (tuần)")
axes[1].legend(loc="upper right", fontsize=9)
axes[1].set_title("Tự tương quan: cấp tổng và cấp chuỗi")
fig.tight_layout()
plt.show()

note(f"**Nhận xét.** Độ mạnh mùa vụ của doanh thu tổng là **{vn(f_season, 2)}**, ACF ở độ trễ 52 tuần là {vn(acf_total[52], 2)}. "
     f"Ở cấp chuỗi, trung vị ACF độ trễ 52 chỉ {vn(np.median(acf_series[:, 52]), 2)} (dải xám là vùng không có ý nghĩa, ±{vn(bound, 2)}). "
     "Mùa vụ rõ ở cấp tổng nhưng bị nhiễu che ở từng chuỗi, nên mô hình dùng **hệ số mùa vụ tính ở cấp tổng và cấp nhà bán hàng**, "
     "không chỉ dựa vào cùng kỳ năm trước của chính chuỗi.")

# %% [markdown]
# ## 5. Mức độ tập trung của doanh thu
#
# Câu hỏi: doanh thu dồn vào bao nhiêu chuỗi, bao nhiêu nhà bán hàng. Tính trên giai đoạn huấn luyện.

# %%
tr_rev = train.groupby("unique_id")["rev"].sum()
tr_rev = tr_rev[tr_rev > 0]
by_client = train.groupby("client")["rev"].sum().sort_values(ascending=False)
by_wh = train.groupby("warehouse")["rev"].sum()

fig, ax = plt.subplots(figsize=(6.8, 4.4))
for vals, label, color in ((tr_rev, f"Chuỗi ({vn(len(tr_rev))})", BLUE), (by_wh[by_wh > 0], f"Kho ({(by_wh > 0).sum()})", ORANGE),
                           (by_client[by_client > 0], f"Nhà bán hàng ({(by_client > 0).sum()})", AQUA)):
    v = np.sort(vals.to_numpy())[::-1]
    ax.plot(np.arange(1, len(v) + 1) / len(v) * 100, v.cumsum() / v.sum() * 100, color=color, label=label)
ax.plot([0, 100], [0, 100], color=GRAY, lw=1, ls=":")
ax.set_xlabel("% số đơn vị, xếp từ lớn đến nhỏ")
ax.set_ylabel("% doanh thu cộng dồn")
ax.legend(loc="lower right")
ax.set_title("Đường cong tập trung doanh thu (huấn luyện)")
fig.tight_layout()
plt.show()

show(pd.DataFrame([{"Nhà bán hàng": int(k), "% doanh thu huấn luyện": pct(v / by_client.sum())} for k, v in by_client.head(5).items()]))
note(f"**Nhận xét.** 1% số chuỗi tạo ra **{pct(top_share(tr_rev, .01))}** doanh thu, 5% số chuỗi tạo ra {pct(top_share(tr_rev, .05))}; "
     f"hệ số Gini {vn(gini(tr_rev), 3)}. Nhà bán hàng 0 chiếm {pct(by_client.iloc[0] / by_client.sum())}, năm nhà bán hàng lớn nhất chiếm "
     f"{pct(by_client.head(5).sum() / by_client.sum())}. Điểm VN1 tính theo doanh thu nên do số ít chuỗi lớn quyết định; "
     "kết quả phải được đọc **theo nhóm và theo cấp** (chuỗi, kho, nhà bán hàng, tổng).")

# %% [markdown]
# ## 6. Bán thưa: phân nhóm Syntetos–Boylan
#
# Câu hỏi: chuỗi bán thưa đến mức nào. Xét các chuỗi có ít nhất 26 tuần lịch sử dùng được trong giai đoạn huấn luyện. Hai số đo của Syntetos, Boylan và Croston (2005):
#
# - **ADI**: số tuần trung bình giữa hai lần có bán; ngưỡng 1,32.
# - **CV²**: bình phương hệ số biến thiên của lượng bán ở các tuần có bán; ngưỡng 0,49.
#
# Chuỗi không bán 26 tuần liền tính đến cuối giai đoạn huấn luyện được tách thành nhóm **ngủ đông** (lý do ở phần 7).

# %%
Qt, At = np.where(active_h, Qv, 0.0)[:, :n_train], active_h[:, :n_train]
n_act_tr, n_nz = At.sum(axis=1), (Qt > 0).sum(axis=1)
elig = n_act_tr >= 26
Qnz = np.where(Qt > 0, Qt, np.nan)
with np.errstate(invalid="ignore", divide="ignore"):
    mean_nz = np.nanmean(Qnz, axis=1)
    cv2 = (np.nanstd(Qnz, axis=1) / mean_nz) ** 2
    adi = n_act_tr / n_nz
    zero_share = 1 - n_nz / n_act_tr
trail = np.zeros(len(ids), dtype=int)
for t in range(n_train):
    trail = np.where((Qt[:, t] == 0) & At[:, t], trail + 1, 0)
klass = np.where(adi < 1.32, np.where(cv2 < 0.49, "smooth", "erratic"), np.where(cv2 < 0.49, "intermittent", "lumpy"))
klass = np.where(trail >= 26, "ngủ đông", klass)
inter = pd.DataFrame({"adi": adi, "cv2": cv2, "zero_share": zero_share, "mean_nz": mean_nz, "class": klass,
                      "rev_test": Rv[:, n_train:].sum(axis=1)}, index=ids)[elig]

ORDER = ["smooth", "erratic", "intermittent", "lumpy", "ngủ đông"]
MO_TA = {"smooth": "bán đều, lượng ổn định", "erratic": "bán đều, lượng dao động", "intermittent": "bán thưa, lượng đều",
         "lumpy": "bán thưa, lượng thất thường", "ngủ đông": "26 tuần liền không bán"}
cls = inter.groupby("class").agg(n=("adi", "size"), rev=("rev_test", "sum"), zero=("zero_share", "median")).reindex(ORDER)
show(pd.DataFrame([{"Nhóm": k, "Đặc điểm": MO_TA[k], "Số chuỗi": vn(r["n"]), "% chuỗi": pct(r["n"] / len(inter)),
                    "Trung vị % tuần không bán": pct(r["zero"], 0)} for k, r in cls.iterrows()]))

fig, ax = plt.subplots(figsize=(7.5, 4.8))
for k, color in zip(ORDER[:4], (BLUE, AQUA, ORANGE, "#8b5cf6")):
    m = inter["class"] == k
    ax.scatter(inter.loc[m, "adi"], inter.loc[m, "cv2"].clip(lower=0.01), s=4, alpha=0.25, lw=0, color=color, label=k)
ax.set_xscale("log")
ax.set_yscale("log")
ax.axvline(1.32, color=INK, lw=1, ls="--")
ax.axhline(0.49, color=INK, lw=1, ls="--")
ax.set_xlabel("ADI: số tuần trung bình giữa hai lần có bán (log)")
ax.set_ylabel("CV² lượng bán khi có bán (log)")
ax.legend(loc="upper right", markerscale=4, fontsize=9)
ax.set_title(f"Vị trí {vn(len(inter))} chuỗi trên mặt phẳng ADI–CV² (cuối giai đoạn huấn luyện)")
fig.tight_layout()
plt.show()

note(f"**Nhận xét.** Trong {vn(len(inter))} chuỗi đủ điều kiện, trung vị tỷ lệ tuần không bán là **{pct(inter['zero_share'].median(), 0)}**, "
     f"trung vị ADI {vn(inter['adi'].median(), 2)}, trung vị CV² {vn(inter['cv2'].median(), 2)}; khi có bán, trung vị lượng bán chỉ "
     f"{vn(inter['mean_nz'].median(), 1)} đơn vị mỗi tuần. Các chuỗi trải liên tục qua hai ngưỡng chứ không tách thành cụm, nên ranh giới giữa các nhóm "
     "là quy ước. Mỗi nhóm ứng với một loại phương pháp đã có (naive, GBM cho nhóm bán đều; Croston, TSB cho nhóm bán thưa), nên đề tài "
     "**trộn mô hình với trọng số riêng cho từng nhóm**.")

# %% [markdown]
# ## 7. Ngừng bán và khả năng bán lại
#
# Câu hỏi: sau bao nhiêu tuần không bán thì gần như chắc chắn chuỗi không bán nữa. Mỗi điểm là tỷ lệ tuần có bán trong các tuần có cùng số tuần không bán liền trước; điểm 26 gộp mọi trường hợp từ 26 tuần trở lên.

# %%
zr = train_h["zero_run"].clip(upper=26)
haz = (train_h["sales"] > 0).groupby(zr).mean()

fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.bar(haz.index, haz.values * 100, color=BLUE, width=0.7)
ax.set_xticks([0, 1, 2, 4, 8, 13, 20, 26], ["0", "1", "2", "4", "8", "13", "20", "26+"])
ax.set_xlabel("số tuần liền không bán ngay trước tuần đang xét")
ax.set_ylabel("% tuần có bán")
ax.set_title("Càng ngừng bán lâu, khả năng bán lại càng thấp (huấn luyện)")
fig.tight_layout()
plt.show()

note("**Nhận xét.** Xác suất tuần sau có bán là " + ", ".join(
    f"{pct(haz[k])} {'nếu tuần này có bán' if k == 0 else f'sau {k} tuần không bán' if k < 26 else 'khi đã ngừng từ 26 tuần trở lên'}"
    for k in (0, 1, 2, 4, 13, 26)) + ". Đường cong giảm nhanh nhất ở vài tuần đầu rồi phẳng dần. "
    "Vì vậy chuỗi không bán 26 tuần liền được xếp vào **nhóm ngủ đông**, và số tuần không bán liền trước (`zero_run`) là một đặc trưng của GBM.")

# %% [markdown]
# ## 8. Giá
#
# Câu hỏi: giá đổi thì lượng bán đổi bao nhiêu. Chỉ dùng các tuần có bán và có giá thật (giá > 0), so hai tuần liền nhau của cùng chuỗi.

# %%
obs = train_h[(train_h["sales"] > 0) & (train_h["price_raw"] > 0)].sort_values(["unique_id", "week"])
g = obs.groupby("unique_id")
prev_p, prev_s, prev_w = g["price_raw"].shift(), g["sales"].shift(), g["week"].shift()
consec = (obs["week"] - prev_w).dt.days == 7
dlp, dls = np.log(obs["price_raw"] / prev_p)[consec], np.log(obs["sales"] / prev_s)[consec]
changed = dlp.abs() > 0.01
n_changes = (np.log(obs["price_raw"] / prev_p).abs() > 0.01).groupby(obs["unique_id"]).sum()
elasticity = float(np.polyfit(dlp[changed], dls[changed], 1)[0])
binned = dls[changed].groupby(pd.cut(dlp[changed], [-10, -0.3, -0.1, -0.03, 0.03, 0.1, 0.3, 10]), observed=True).median()

fig, ax = plt.subplots(figsize=(7.5, 3.8))
vals = (np.exp(binned.to_numpy()) - 1) * 100
ax.bar(range(len(vals)), vals, color=[AQUA if v > 0 else ORANGE for v in vals], width=0.7)
ax.axhline(0, color=MUTED, lw=1)
ax.set_xticks(range(len(vals)), ["giảm >26%", "giảm 10–26%", "giảm 3–10%", "±3%", "tăng 3–10%", "tăng 10–35%", "tăng >35%"][:len(vals)],
              rotation=30, ha="right")
ax.set_xlabel("giá so với tuần trước")
ax.set_ylabel("% thay đổi lượng bán (trung vị)")
ax.set_title("Giá đổi so với tuần trước thì lượng bán đổi thế nào")
fig.tight_layout()
plt.show()

note(f"**Nhận xét.** {pct((n_changes > 0).mean(), 0)} số chuỗi có đổi giá, nhưng lượng bán đổi ít theo giá: hệ số co giãn ước lượng gộp là "
     f"**{vn(elasticity, 2)}** (giá tăng 10% thì lượng bán giảm khoảng {vn(-elasticity * 10, 1)}%). Giá của quý tới không biết trước, "
     "nên trong mô hình **giá chỉ là đặc trưng phụ** (giá gần nhất, so với trung vị).")

# %% [markdown]
# ## 9. Vòng đời chuỗi và đột biến
#
# Câu hỏi: chuỗi mới xuất hiện đều đặn đến đâu, và các tuần bán vọt lên bất thường rơi vào lúc nào.

# %%
sp = df[df["is_spike"]]
sp_tr = train_h[train_h["is_spike"]]
sp_month = sp_tr.groupby(sp_tr["week"].dt.month).size().reindex(range(1, 13), fill_value=0)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
x = np.arange(len(new_q))
axes[0].bar(x, new_q.values, color=[GRAY if p.end_time >= split else BLUE for p in new_q.index], width=0.7)
axes[0].set_xticks(x, [str(p) for p in new_q.index], rotation=60, ha="right", fontsize=8)
axes[0].set_title("Số chuỗi ra mắt mỗi quý (xám: trong tập kiểm tra)")
axes[1].bar(range(1, 13), sp_month.values, color=[ORANGE if m >= 10 else BLUE for m in range(1, 13)], width=0.7)
axes[1].set_xticks(range(1, 13))
axes[1].set_xlabel("tháng")
axes[1].set_title("Số tuần đột biến theo tháng (huấn luyện)")
fig.tight_layout()
plt.show()

note(f"**Nhận xét.** Quý đầu tiên của dữ liệu có {vn(new_q.iloc[0])} chuỗi vì gồm mọi chuỗi đã bán từ trước; từ quý 4/2020 đến quý 3/2023 mỗi quý có "
     f"{vn(new_q_full.min())} đến {vn(new_q_full.max())} chuỗi mới, quý 4/2023 chỉ có {vn(new_q.iloc[-1])}. Có {vn(len(sp))} tuần đột biến (số lượng lớn hơn 20 lần trung vị các tuần có bán) "
     f"của {vn(sp['unique_id'].nunique())} chuỗi; trong giai đoạn huấn luyện, **{pct(sp_month[[10, 11, 12]].sum() / sp_month.sum(), 0)}** "
     "đột biến rơi vào quý 4. Phần lớn là đỉnh mùa vụ thật, nên mô hình **giữ nguyên và chỉ gắn cờ**, không thay giá trị.")

# %% [markdown]
# ## 10. Giai đoạn số liệu phẳng của nhà bán hàng 0
#
# Câu hỏi: vì sao số liệu của nhà bán hàng lớn nhất cần xử lý riêng. Một đoạn lặp là từ 13 tuần liên tiếp trở lên có cùng số lượng bán (khác 0), dấu hiệu số liệu được điền chứ không phải doanh số ghi nhận hằng tuần.

# %%
# Đoạn lặp: các tuần liền nhau có cùng số lượng > 0, dài từ 13 tuần
Qa = np.where(active, Qv, -1.0)
new_run = np.ones_like(Qa, dtype=bool)
new_run[:, 1:] = Qa[:, 1:] != Qa[:, :-1]
run_id = np.cumsum(new_run, axis=1)
flat_idx = np.repeat(np.arange(len(ids)), n_weeks)
run_len = pd.Series(1, index=pd.MultiIndex.from_arrays([flat_idx, run_id.ravel()])).groupby(level=[0, 1]).transform("size").to_numpy().reshape(Qa.shape)
rep_cell = (run_len >= 13) & (Qv > 0) & active
sold = (Qv > 0) & active

c0_df = df[(df["client"] == 0) & (df["sales"] > 0)]
mult7_flat = (c0_df.loc[c0_df["week"] <= pd.Timestamp("2022-08-22"), "sales"] % 7 == 0).mean()
mult7_test = (c0_df.loc[c0_df["is_test"], "sales"] % 7 == 0).mean()
mult7_train = (c0_df.loc[~c0_df["is_test"], "sales"] % 7 == 0).mean()
flat_rows = df["is_flat_period"]

fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(weeks, Rv[c0].sum(axis=0), color=BLUE, lw=1.6, label="Nhà bán hàng 0")
ax.plot(weeks, np.where(rep_cell, Rv, 0).sum(axis=0), color=ORANGE, lw=1.6, label="Phần doanh thu thuộc đoạn lặp (mọi nhà bán hàng)")
ax.axvspan(weeks[0], pd.Timestamp("2022-08-22"), color=GRAY, alpha=0.12, lw=0)
ax.text(weeks[2], ax.get_ylim()[1] * 0.92, "giai đoạn phẳng (đến 22/08/2022)", color=MUTED, fontsize=9)
ax.axvline(split, color=INK, lw=1, ls="--")
trieu(ax)
ax.legend(loc="upper right")
ax.set_title("Doanh thu tuần của nhà bán hàng 0 và phần thuộc đoạn lặp, triệu")
fig.tight_layout()
plt.show()

note(f"**Nhận xét.** {vn(rep_cell.sum())} ô có bán ({pct(rep_cell.sum() / sold.sum(), 2)}) của {vn((rep_cell.any(axis=1)).sum())} chuỗi nằm trong đoạn lặp. "
     f"Trong giai đoạn huấn luyện, số lượng của nhà bán hàng 0 là bội số của 7 ở **{pct(mult7_train, 0)}** số ô có bán "
     f"(riêng đến tuần 22/08/2022 là {pct(mult7_flat, 0)}), so với {pct(mult7_test, 0)} trong giai đoạn kiểm tra. Giai đoạn phẳng gồm {vn(flat_rows.sum())} dòng của {vn(df.loc[flat_rows, 'unique_id'].nunique())} chuỗi, "
     f"chỉ {pct(flat_cell[:, :n_train].sum() / active[:, :n_train].sum())} số dòng huấn luyện nhưng "
     f"{pct(np.where(flat_cell, Rv, 0)[:, :n_train].sum() / Rv[:, :n_train].sum())} doanh thu huấn luyện. "
     "Đề tài tạo hai phiên bản: **V1 cắt** lịch sử trước 29/08/2022 của nhà bán hàng này, **V2 giữ** và chỉ gắn cờ. "
     "Thực nghiệm ở chương 5 cho thấy V2 tốt hơn 3,3 điểm VN1: số liệu phẳng tuy không phải doanh số từng tuần nhưng vẫn giữ đúng mức bán.")

# %% [markdown]
# ## 11. Tập kiểm tra gồm những gì
#
# Câu hỏi: doanh thu năm 2023 đến từ loại chuỗi nào, nếu chỉ dùng thông tin biết được ở cuối giai đoạn huấn luyện (02/01/2023). Các nhóm loại trừ nhau.

# %%
test_rev = Rv[:, n_train:].sum(axis=1)
cold = first_idx >= n_train
flat_short = c0 & ~cold & (n_act_tr < 26)
short = ~cold & (n_act_tr < 26) & ~flat_short
dorm = ~cold & ~short & ~flat_short & (trail >= 26)
no_price = summ.loc[ids, "no_valid_price"].to_numpy() & ~cold & ~short & ~flat_short & ~dorm
ok = ~(cold | short | flat_short | dorm | no_price)
groups = [("Đủ điều kiện (ít nhất 26 tuần lịch sử)", ok), ("Nhà bán hàng 0, lịch sử thật dưới 26 tuần sau khi cắt", flat_short),
          ("Lịch sử ngắn (dưới 26 tuần)", short), ("Ra mắt trong năm kiểm tra", cold),
          ("Ngủ đông cuối giai đoạn huấn luyện", dorm), ("Không có giá hợp lệ", no_price)]
show(pd.DataFrame([{"Nhóm chuỗi (theo thông tin đến 02/01/2023)": k, "Số chuỗi": vn(m.sum()),
                    "% doanh thu kiểm tra": pct(test_rev[m].sum() / test_rev.sum())} for k, m in groups]))
note(f"**Nhận xét.** Chỉ {pct(test_rev[ok].sum() / test_rev.sum())} doanh thu kiểm tra đến từ chuỗi có lịch sử đầy đủ; "
     f"{pct(test_rev[cold].sum() / test_rev.sum())} đến từ sản phẩm chưa ra mắt lúc đầu năm, phần không mô hình nào dự báo được ở mốc đầu năm. "
     "Đây là lý do sai số của nhóm mới cao nhất và được báo cáo riêng.")

# %% [markdown]
# ## 12. Các cách dự báo đơn giản sai bao nhiêu
#
# Câu hỏi: nếu không dùng mô hình thì sai bao nhiêu, để có mốc so sánh. Bốn mốc dự báo là đầu các quý năm 2023, mỗi mốc dự báo 13 tuần. Sai số cấp chuỗi đo bằng WAPE = tổng |dự báo − thực tế| / tổng thực tế.

# %%
Rh = np.where(flat_cell, np.nan, Rv)
res = {m: [0.0, 0.0] for m in ("naive", "mean13", "snaive")}
for o in [n_train + HORIZON * k for k in range(4)]:
    act = Rv[:, o:o + HORIZON]
    m13 = np.nanmean(Rh[:, o - 13:o], axis=1)
    sn = Rh[:, o - 52:o - 52 + HORIZON]
    fc = {"naive": np.repeat(Rv[:, o - 1:o], HORIZON, axis=1), "mean13": np.repeat(m13[:, None], HORIZON, axis=1),
          "snaive": np.where(np.isnan(sn), m13[:, None], sn)}
    for m, f in fc.items():
        f = np.nan_to_num(f)
        res[m][0] += np.abs(f - act).sum()
        res[m][1] += act.sum()
NAMES = {"naive": "Naive: doanh thu tuần gần nhất cho cả quý", "mean13": "Trung bình 13 tuần gần nhất",
         "snaive": "Naive theo mùa: cùng tuần năm trước"}
show(pd.DataFrame([{"Cách dự báo": NAMES[m], "WAPE cấp chuỗi, 4 quý 2023": pct(a / b)} for m, (a, b) in res.items()]))
note("**Nhận xét.** Naive theo mùa sai nhiều nhất vì mùa vụ không rõ ở cấp chuỗi (phần 4) và nhiều chuỗi chưa có năm trước. "
     "Naive đơn giản nhất và sai ít nhất, nên đề tài chọn **naive làm mốc so sánh chính**; mọi mô hình phải thắng naive ở cả 4 quý và cả 5 nhóm.")

# %% [markdown]
# ## 13. Tóm tắt: từ phát hiện đến thiết kế mô hình
#
# | Phát hiện | Con số chính | Quyết định trong đề tài |
# |---|---|---|
# | Doanh thu tăng, chuỗi mới xuất hiện đều | +21,6% (2022), +14,6% (2023); 600–1.300 chuỗi mới mỗi quý | Tách nhóm mới (dưới 26 tuần lịch sử) |
# | Mùa vụ cuối năm rõ ở cấp tổng, mờ ở cấp chuỗi | Tháng 11, 12: 1,30 và 1,33; độ mạnh mùa vụ STL 0,91 | Hệ số mùa vụ cấp tổng và cấp nhà bán hàng làm đặc trưng |
# | Doanh thu tập trung | 1% chuỗi tạo 44,1% doanh thu; nhà bán hàng 0 chiếm 32,0% | Đánh giá theo nhóm và theo cấp; trọng số mẫu theo quy mô chuỗi |
# | Đa số chuỗi bán thưa | Trung vị 54% tuần không bán | Chia nhóm Syntetos–Boylan, trộn mô hình theo nhóm; TSB cho nhóm intermittent |
# | Ngừng lâu thì gần như không bán lại | 1,7% sau 26 tuần không bán | Nhóm ngủ đông; đặc trưng `zero_run` |
# | Giá ít ảnh hưởng | Co giãn −0,77 | Giá chỉ là đặc trưng phụ |
# | Đột biến phần lớn là đỉnh mùa vụ | 77% đột biến huấn luyện ở quý 4 | Gắn cờ, không sửa |
# | Số liệu phẳng của nhà bán hàng 0 | 7,1% dòng nhưng 28,0% doanh thu huấn luyện | V1 cắt, V2 giữ; V2 tốt hơn 3,3 điểm |
# | 10,4% doanh thu kiểm tra từ sản phẩm chưa ra mắt | Nhóm này không dự báo được ở mốc đầu năm | Báo cáo riêng sai số nhóm mới |
# | Naive là mốc đơn giản tốt nhất | WAPE cấp chuỗi 55,7% | Naive là mốc so sánh chính |
