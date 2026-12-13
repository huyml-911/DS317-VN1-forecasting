# %% [markdown]
# # Thử nghiệm các biến thể mô hình nền tảng trên VN1 (phần của Huy)
#
# Notebook chạy trên Kaggle (GPU T4, bật Internet), tự làm sạch dữ liệu thô rồi CHỈ xuất dự báo; chấm điểm làm trên
# máy bằng code chung của nhóm (`vn1()` trong `scripts/07_forecast_v2.py`). Mô hình (họ nen_tang):
#
# | Nhánh | Tên | Mô hình |
# |---|---|---|
# | zero_shot | `ChronosBolt_small` | Chronos-Bolt Small (48M) |
# | zero_shot | `Chronos2` | Chronos-2 (120M) |
# | bien_phu | `Chronos2_co_gia` | Chronos-2 + giá |
# | tinh_chinh | `Chronos2_tinh_chinh` | Chronos-2 tinh chỉnh (LoRA) lại ở từng mốc, chỉ trên dữ liệu trước mốc |
#
# 8 mốc giống mô hình chính của nhóm: xác thực 10/01, 11/04, 11/07, 10/10/2022 và kiểm tra 09/01, 10/04, 10/07,
# 09/10/2023; mỗi mốc dự báo doanh thu 13 tuần cho từng chuỗi. Naive trên mốc kiểm tra phải ra khoảng 65,4.
#
# Quy ước chống rò rỉ:
# * Lịch sử của mỗi chuỗi bắt đầu từ `history_start_week` (bỏ giai đoạn số liệu phẳng của nhà bán hàng 0).
# * Giá tương lai KHÔNG lấy từ dữ liệu: giá ở các tuần sau mốc được giữ bằng giá gần nhất trước mốc,
#   vì cột `price` chỉ đổi ở tuần có bán, nên dùng giá thật của tương lai sẽ để lộ tuần nào có bán.
# * Không dùng `price_raw` hay việc nó trống.

# %%
# Kaggle: Add Input > dataset santoshkumarpuvvada/vn1-forecasting-competition-data-set;
# Settings > Accelerator = GPU T4 x2, Internet = On. Chạy ô này một lần rồi chạy tiếp.
# autogluon 1.5 hạ torch về 2.9.1, nên cài torchvision 0.24.1 cho khớp (bản 0.26 có sẵn trên Kaggle cần torch 2.11)
# !pip install -q "autogluon.timeseries==1.5.*" "torchvision==0.24.1"

# %%
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # AutoGluon khuyên chỉ để 1 GPU khi tinh chỉnh
import time
import numpy as np
import pandas as pd

RAW_ROOT = "/kaggle/input"   # thêm dataset santoshkumarpuvvada/vn1-forecasting-competition-data-set vào notebook
OUT = "/kaggle/working/ket_qua/Huy_thu_nghiem"
WORK = "/kaggle/working/ag_models_thu_nghiem"
H = 13
VAL_ORIGINS = [79, 92, 105, 118]             # mốc xác thực: 10/01, 11/04, 11/07, 10/10/2022
TEST_ORIGINS = [131, 144, 157, 170]          # mốc kiểm tra: 09/01, 10/04, 10/07, 09/10/2023
ORIGINS = VAL_ORIGINS + TEST_ORIGINS
os.makedirs(OUT, exist_ok=True)

# %% [markdown]
# ## 1. Làm sạch dữ liệu thô thành `vn1_long.csv`
#
# Chép nguyên logic của `scripts/01_clean.py` (repo của nhóm): bỏ chuỗi không bán gì, gắn cờ giai đoạn số liệu phẳng
# của nhà bán hàng 0 (`is_flat_period`, `history_start_week`), giá 0 hoặc trống thì điền từ tuần trước, doanh thu = số lượng x giá.

# %%
import glob
import warnings

RAW = os.path.dirname(glob.glob(f"{RAW_ROOT}/**/Phase 0 - Sales.csv", recursive=True)[0])
print("Dữ liệu thô ở:", RAW, sorted(os.listdir(RAW)))
KEYS = ["Client", "Warehouse", "Product"]
TEST_WEEKS = 52      # 52 tuần cuối của Phase 0+1 là tập kiểm tra doanh thu
DORMANT_WEEKS = 26
MIN_TRAIN_WEEKS = 26
SPIKE_RATIO = 20
FLAT_SHARE = 0.5         # tuần "phẳng": >= 50% ô có bán của nhà bán hàng là bội số của 7
FLAT_MIN_CELLS = 50      # chỉ xét tuần mà nhà bán hàng có >= 50 chuỗi bán
FLAT_MIN_WEEKS = 26      # nhà bán hàng bị coi là có giai đoạn phẳng nếu có >= 26 tuần như vậy


def load_wide(name):
    return pd.read_csv(os.path.join(RAW, name)).set_index(KEYS)


def unique_ids(index):
    c, w, p = (index.get_level_values(k).astype(str) for k in KEYS)
    return (c + "_" + w + "_" + p).to_numpy()


def lam_sach():
    s0, s1 = load_wide("Phase 0 - Sales.csv"), load_wide("Phase 1 - Sales.csv")
    p0, p1 = load_wide("Phase 0 - Price.csv"), load_wide("Phase 1 - Price.csv")
    sales = pd.concat([s0, s1.reindex(s0.index)], axis=1).sort_index()
    price = pd.concat([p0, p1], axis=1).reindex(index=sales.index, columns=sales.columns)
    weeks = pd.to_datetime(sales.columns)
    n_series_raw, n_weeks = sales.shape
    assert not sales.isna().any().any() and (np.diff(weeks.values).astype("timedelta64[D]").astype(int) == 7).all()

    S = sales.to_numpy(dtype=float)
    P_raw = price.to_numpy(dtype=float)
    cols = np.arange(n_weeks)

    # 1. Tuần bán đầu tiên; bỏ chuỗi không bán gì
    has_sale = (S > 0).any(axis=1)
    n_all_zero = int((~has_sale).sum())
    S, P_raw, index = S[has_sale], P_raw[has_sale], sales.index[has_sale]
    first = (S > 0).argmax(axis=1)
    active = cols[None, :] >= first[:, None]

    # 1b. Giai đoạn "phẳng": nhà bán hàng có số lượng tuần gần như toàn bội số của 7 trong thời gian dài
    #     (số liệu tuần được suy ra từ con số thô hơn). Các tuần này được GIỮ nhưng gắn cờ is_flat_period;
    #     lịch sử dùng cho đặc trưng, phân nhóm và huấn luyện bắt đầu từ history_start (tuần đầu sau giai đoạn phẳng).
    client = index.get_level_values("Client").to_numpy()
    flat_cut = {}
    for cl in np.unique(client):
        X = S[client == cl]
        n_sale = (X > 0).sum(axis=0)
        share = np.where(n_sale >= FLAT_MIN_CELLS, ((X > 0) & (X % 7 == 0)).sum(axis=0) / np.maximum(n_sale, 1), 0.0)
        flat_weeks = np.flatnonzero(share >= FLAT_SHARE)
        if len(flat_weeks) >= FLAT_MIN_WEEKS:
            flat_cut[int(cl)] = int(flat_weeks[-1]) + 1
    cut = np.array([flat_cut.get(int(cl), 0) for cl in client])
    start = np.maximum(first, cut)                       # history_start của từng chuỗi
    is_flat = active & (cols[None, :] < cut[:, None])

    # 2. Giá: 0 hoặc trống -> thiếu; forward fill rồi backward fill trong từng chuỗi
    price_was_zero = active & (P_raw <= 0)
    valid = np.where(active & (P_raw > 0), P_raw, np.nan)
    P = pd.DataFrame(valid).ffill(axis=1).bfill(axis=1).to_numpy()
    no_valid_price = np.isnan(valid).all(axis=1)

    # 3. Doanh thu
    revenue = np.where(S > 0, S * P, 0.0)

    # 4. zero_run: số tuần liên tiếp bằng 0 ngay TRƯỚC tuần hiện tại (trong phần đã hoạt động)
    zero_run = np.zeros(S.shape, dtype=np.int32)
    run = np.zeros(len(S), dtype=np.int32)
    for t in cols:
        zero_run[:, t] = run
        run = np.where((S[:, t] == 0) & (t >= start), run + 1, 0)   # không đếm số 0 của giai đoạn phẳng
    trailing_zero = run

    # 5. Đột biến: so với trung vị các tuần có bán trong giai đoạn huấn luyện
    n_train = n_weeks - TEST_WEEKS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        hist = (S[:, :n_train] > 0) & ~is_flat[:, :n_train]
        med = np.nanmedian(np.where(hist, S[:, :n_train], np.nan), axis=1)
    is_spike = S > SPIKE_RATIO * med[:, None]

    # Bảng dài
    r, c = np.nonzero(active)
    uid = unique_ids(index)
    long = pd.DataFrame({
        "client": index.get_level_values("Client").to_numpy()[r],
        "warehouse": index.get_level_values("Warehouse").to_numpy()[r],
        "product": index.get_level_values("Product").to_numpy()[r],
        "unique_id": uid[r],
        "week": weeks.values[c],
        "sales": S[r, c].astype(np.int64),
        "price_raw": P_raw[r, c],
        "price": P[r, c],
        "revenue": revenue[r, c],
        "first_sale_week": weeks.values[first[r]],
        "weeks_since_first_sale": (c - first[r]).astype(np.int32),
        "zero_run": zero_run[r, c],
        "is_spike": is_spike[r, c],
        "price_was_zero": price_was_zero[r, c],
        "is_test": c >= n_train,
        "is_flat_period": is_flat[r, c],
        "history_start_week": weeks.values[start[r]],
    })
    return long


df = lam_sach()
print(f"vn1_long.csv: {len(df):,} dòng, {df['unique_id'].nunique():,} chuỗi")

# %% [markdown]
# ## 2. Dựng ma trận chuỗi x tuần (giống `load_data` của nhóm)

# %%
weeks = pd.DatetimeIndex(sorted(df["week"].unique()))
ids = np.sort(df["unique_id"].unique())
piv = lambda c: df.pivot(index="unique_id", columns="week", values=c).reindex(index=ids, columns=weeks)
meta = df.groupby("unique_id").agg(client=("client", "first"), start=("history_start_week", "first"),
                                   first=("first_sale_week", "first")).loc[ids]
R = piv("revenue").fillna(0.0).to_numpy()
S = piv("sales").fillna(0.0).to_numpy()
F = piv("is_flat_period").fillna(False).to_numpy(dtype=bool)
P = piv("price").to_numpy()
start = np.searchsorted(weeks.values, meta["start"].values)
col = np.arange(len(weeks))
HIST = col[None, :] >= start[:, None]
Rh = np.where(HIST, R, 0.0)
seller0 = (meta["client"] == 0).to_numpy()
del df
print(f"{len(ids)} chuỗi x {len(weeks)} tuần, từ {weeks[0].date()} đến {weeks[-1].date()}")
print("Các mốc:", [str(weeks[o].date()) for o in TEST_ORIGINS])

# %% [markdown]
# ## 3. Chấm điểm

# %%
def cham(fc, o, mask=None):
    """MAE%, Bias%, điểm VN1 của một kỳ 13 tuần (ô thuộc giai đoạn phẳng không tính)."""
    m = ~F[:, o:o + H]
    if mask is not None:
        m = m & mask[:, None]
    a = np.where(m, R[:, o:o + H], 0.0)
    e = np.where(m, fc - R[:, o:o + H], 0.0)
    mae, bias = np.abs(e).sum() / a.sum(), e.sum() / a.sum()
    return mae, bias, mae + abs(bias)


def cham_tat_ca(fcs, mask=None):
    """fcs: {mốc: ma trận dự báo}. Trả về điểm trung bình 4 kỳ và điểm từng kỳ (đơn vị %)."""
    s = {o: cham(fcs[o], o, mask) for o in TEST_ORIGINS}
    row = {"diem_vn1": np.mean([v[2] for v in s.values()]) * 100,
           "mae_pct": np.mean([v[0] for v in s.values()]) * 100,
           "bias_pct": np.mean([v[1] for v in s.values()]) * 100}
    for o, v in s.items():
        row[f"diem_{weeks[o].date()}"] = v[2] * 100
    return row


def naive(o):
    fc = np.repeat(Rh[:, o - 1][:, None], H, axis=1)
    return np.where((start < o)[:, None], fc, 0.0)


fc_naive = {o: naive(o) for o in TEST_ORIGINS}
r = cham_tat_ca(fc_naive)
print("Naive:", {k: round(v, 1) for k, v in r.items()})
assert abs(r["diem_vn1"] - 65.4) < 0.1, "Naive phải ra 65,4 như bài của nhóm; kiểm tra lại file dữ liệu"

# %% [markdown]
# ## 4. Dữ liệu đầu vào cho mô hình
#
# Mỗi chuỗi chỉ đưa vào các tuần từ `history_start_week` đến trước mốc. Chuỗi chưa có lịch sử trước mốc dự báo 0.

# %%
def ngu_canh(o, with_price):
    """Lịch sử trước mốc o dạng dài: item_id, timestamp, target (doanh thu), price (nếu có)."""
    r_, c_ = np.nonzero(HIST[:, :o])
    d = pd.DataFrame({"item_id": ids[r_], "timestamp": weeks[c_], "target": R[r_, c_]})
    if with_price:
        d["price"] = np.nan_to_num(P[r_, c_])
    return d


def gia_tuong_lai(o):
    """Giá 13 tuần sau mốc = giá gần nhất trước mốc (không nhìn giá tương lai)."""
    live = np.flatnonzero(start < o)
    fut = pd.date_range(weeks[o - 1], periods=H + 1, freq="7D")[1:]
    return pd.DataFrame({"item_id": np.repeat(ids[live], H), "timestamp": np.tile(fut, len(live)),
                         "price": np.repeat(np.nan_to_num(P[live, o - 1]), H)})


def ve_ma_tran(pred_mean, o):
    """Chuỗi dự báo (index item_id, timestamp) -> ma trận chuỗi x 13 tuần, cắt âm về 0."""
    fut = pd.date_range(weeks[o - 1], periods=H + 1, freq="7D")[1:]
    m = pred_mean.unstack().reindex(index=ids, columns=fut).to_numpy()
    m = np.clip(np.nan_to_num(m), 0, None)
    return np.where((start < o)[:, None], m, 0.0)


# Kiểm tra: đưa naive qua đúng đường ống dữ liệu của mô hình phải ra lại đúng điểm naive
o = TEST_ORIGINS[0]
ctx = ngu_canh(o, False)
last = ctx.groupby("item_id").tail(1)
fut = pd.date_range(weeks[o - 1], periods=H + 1, freq="7D")[1:]
fake = pd.Series(np.repeat(last["target"].to_numpy(), H),
                 index=pd.MultiIndex.from_arrays([np.repeat(last["item_id"].to_numpy(), H), np.tile(fut, len(last))],
                                                 names=["item_id", "timestamp"]))
assert np.allclose(ve_ma_tran(fake, o), fc_naive[o]), "đường ống dữ liệu lệch"
assert len(gia_tuong_lai(o)) == (start < o).sum() * H
print("Đường ống dữ liệu khớp. Ngữ cảnh mốc 1:", len(ctx), "dòng,", ctx["item_id"].nunique(), "chuỗi")

# %% [markdown]
# ## 5. Các biến thể thử nghiệm ở 8 mốc
#
# Mỗi biến thể lưu dự báo trung bình (`mean`, với Chronos-2 thực chất là trung vị) và các phân vị 0,4 đến 0,8,
# để trên máy chọn phân vị và hệ số hiệu chỉnh độ lệch CHỈ dựa trên 4 mốc xác thực.
#
# | Biến thể | Mô tả |
# |---|---|
# | `C2` | Chronos-2 zero-shot, doanh thu, ngữ cảnh từ `history_start_week` |
# | `C2_khong_cheo` | như trên, tắt cross-learning (mỗi chuỗi dự báo độc lập) |
# | `C2_tu_tuan_ban_dau` | ngữ cảnh từ tuần bán đầu tiên (kể cả giai đoạn phẳng), như cách của Nixtla |
# | `C2_so_luong` | dự báo số lượng rồi nhân giá tuần trước mốc |
# | `C2_co_gia` | Chronos-2 + giá (biến phụ) |
# | `BoltBase` | Chronos-Bolt Base (205M) zero-shot |
# | `C2_tc1000` | tinh chỉnh LoRA 1000 bước (mặc định), huấn luyện lại ở từng mốc |
# | `C2_tc300` | tinh chỉnh LoRA 300 bước, huấn luyện lại ở từng mốc |

# %%
import json
import shutil
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

QL = [0.4, 0.5, 0.6, 0.7, 0.8]
COLS = ["mean"] + [str(q) for q in QL]
first_idx = np.searchsorted(weeks.values, meta["first"].values)
HIST_DAU = col[None, :] >= first_idx[:, None]
tsdf = lambda d: TimeSeriesDataFrame.from_data_frame(d, id_column="item_id", timestamp_column="timestamp")


def ngu_canh_tu(o, mask, M):
    r_, c_ = np.nonzero(mask[:, :o])
    return pd.DataFrame({"item_id": ids[r_], "timestamp": weeks[c_], "target": M[r_, c_]})


def ve_q(pdf, o, live, nhan=None):
    """Bảng dự báo AutoGluon -> {cột: ma trận chuỗi x 13}; chuỗi không có ngữ cảnh trước mốc dự báo 0."""
    fut = pd.date_range(weeks[o - 1], periods=H + 1, freq="7D")[1:]
    out = {}
    for c in COLS:
        m = pdf[c].unstack().reindex(index=ids, columns=fut).to_numpy()
        m = np.clip(np.nan_to_num(m), 0, None)
        if nhan is not None:
            m = m * nhan[:, None]
        out[c] = np.where(live[:, None], m, 0.0)
    return out


fc = {}
phut = {}


def them(name, o, d, t0):
    fc.setdefault(name, {})[o] = d
    phut[name] = phut.get(name, 0.0) + time.time() - t0


o0 = ORIGINS[0]
pred_zs = TimeSeriesPredictor(prediction_length=H, target="target", freq="W-MON", quantile_levels=QL,
                              path=f"{WORK}/zero_shot").fit(
    tsdf(ngu_canh(o0, False)),
    hyperparameters={"Chronos2": [{"ag_args": {"name_suffix": "ZS"}},
                                  {"cross_learning": False, "ag_args": {"name_suffix": "NoCross"}}],
                     "Chronos": {"model_path": "autogluon/chronos-bolt-base", "ag_args": {"name_suffix": "BoltBase"}}},
    enable_ensemble=False)
pred_gia = TimeSeriesPredictor(prediction_length=H, target="target", freq="W-MON", quantile_levels=QL,
                               known_covariates_names=["price"], path=f"{WORK}/co_gia").fit(
    tsdf(ngu_canh(o0, True)), hyperparameters={"Chronos2": {"ag_args": {"name_suffix": "Gia"}}}, enable_ensemble=False)
pick = lambda names, key: next(n for n in names if key in n)
N_ZS, N_NC, N_BB = (pick(pred_zs.model_names(), k) for k in ("ZS", "NoCross", "BoltBase"))
N_GIA = pick(pred_gia.model_names(), "Gia")

for o in ORIGINS:
    live = start < o
    ctx = tsdf(ngu_canh(o, False))
    for name, ag in [("C2", N_ZS), ("C2_khong_cheo", N_NC), ("BoltBase", N_BB)]:
        t0 = time.time()
        them(name, o, ve_q(pred_zs.predict(ctx, model=ag), o, live), t0)
    t0 = time.time()
    them("C2_tu_tuan_ban_dau", o, ve_q(pred_zs.predict(tsdf(ngu_canh_tu(o, HIST_DAU, R)), model=N_ZS), o,
                                       first_idx < o), t0)
    t0 = time.time()
    gia_truoc = np.nan_to_num(P[:, o - 1])
    them("C2_so_luong", o, ve_q(pred_zs.predict(tsdf(ngu_canh_tu(o, HIST, S)), model=N_ZS), o, live, gia_truoc), t0)
    t0 = time.time()
    them("C2_co_gia", o, ve_q(pred_gia.predict(tsdf(ngu_canh(o, True)), known_covariates=tsdf(gia_tuong_lai(o)),
                                                model=N_GIA), o, live), t0)

    t0 = time.time()
    path = f"{WORK}/tinh_chinh_{o}"
    pr = TimeSeriesPredictor(prediction_length=H, target="target", freq="W-MON", quantile_levels=QL, path=path).fit(
        ctx, hyperparameters={"Chronos2": [{"fine_tune": True, "ag_args": {"name_suffix": "TC1000"}},
                                           {"fine_tune": True, "fine_tune_steps": 300, "ag_args": {"name_suffix": "TC300"}}]},
        enable_ensemble=False)
    t_fit = (time.time() - t0) / 2
    for name, key in [("C2_tc1000", "TC1000"), ("C2_tc300", "TC300")]:
        t1 = time.time()
        them(name, o, ve_q(pr.predict(ctx, model=pick(pr.model_names(), key)), o, live), t1 - t_fit)
    del pr
    shutil.rmtree(path, ignore_errors=True)
    print(f"mốc {weeks[o].date()} xong;", {k: round(v / 60, 1) for k, v in phut.items()}, "phút", flush=True)
    if o in TEST_ORIGINS:
        print("   điểm kỳ này (mean):", {k: round(cham(v[o]["mean"], o)[2] * 100, 1) for k, v in fc.items()}, flush=True)

# %% [markdown]
# ## 6. Ghi dự báo (chọn phân vị, hệ số và cách trộn làm trên máy, chỉ dựa trên mốc xác thực)

# %%
for name, fcs in fc.items():
    parts = []
    for o in ORIGINS:
        d = {"id": np.repeat(ids, H), "origin": weeks[o], "week": np.tile(weeks[o:o + H].values, len(ids))}
        for c in COLS:
            d["yhat" if c == "mean" else f"q{c}"] = fcs[o][c].ravel().astype(np.float32)
        parts.append(pd.DataFrame(d))
    pd.concat(parts).to_parquet(f"{OUT}/thu_nghiem_{name}.parquet", index=False)
json.dump({"thoi_gian_phut": {k: round(v / 60, 2) for k, v in phut.items()}, "phan_cung": "Kaggle T4",
           "origins": [str(weeks[o].date()) for o in ORIGINS], "quantiles": QL},
          open(f"{OUT}/thoi_gian_thu_nghiem.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
shutil.rmtree(WORK, ignore_errors=True)
print(sorted(os.listdir(OUT)))
