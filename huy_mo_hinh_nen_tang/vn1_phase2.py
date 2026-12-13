# %% [markdown]
# # Mô hình nền tảng trên đề VN1 chính thức (Phase 2, phần của Huy)
#
# Đề thi VN1: dùng toàn bộ lịch sử Phase 0 + 1 (đến tuần 01/01/2024), dự báo SỐ LƯỢNG bán 13 tuần của Phase 2
# (08/01/2024 đến 01/04/2024) cho mọi chuỗi, chấm bằng `Phase 2 - Sales.csv`.
#
# Điểm chính thức = (tổng |F - A| + |tổng (F - A)|) / tổng A, trên mọi chuỗi x tuần (đơn vị: số lượng).
# Naive (giữ nguyên số lượng tuần cuối Phase 1) phải ra 50,70%.
#
# Mô hình: naive, Chronos-Bolt Small zero-shot, Chronos-2 zero-shot, Chronos-2 tinh chỉnh (LoRA, mặc định)
# trên toàn bộ lịch sử Phase 0 + 1 (AutoGluon tự giữ 13 tuần cuối làm tập xác thực), Chronos-2 + giá
# (giá tương lai giữ bằng giá cuối cùng quan sát được).
#
# Chấm một lần sau khi cuộc thi đã kết thúc, không phải bài nộp thật.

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

RAW_ROOT = "/kaggle/input"
OUT = "/kaggle/working/ket_qua/Huy_phase2"
WORK = "/kaggle/working/ag_models_phase2"
H = 13
os.makedirs(OUT, exist_ok=True)

# %% [markdown]
# ## 1. Làm sạch dữ liệu thô (giống hệt notebook `huy_mo_hinh_nen_tang`)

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
# ## 2. Ma trận chuỗi x tuần và dữ liệu Phase 2

# %%
weeks = pd.DatetimeIndex(sorted(df["week"].unique()))
ids = np.sort(df["unique_id"].unique())
piv = lambda c: df.pivot(index="unique_id", columns="week", values=c).reindex(index=ids, columns=weeks)
meta = df.groupby("unique_id").agg(start=("history_start_week", "first")).loc[ids]
S = piv("sales").fillna(0.0).to_numpy()
P = piv("price").to_numpy()
start = np.searchsorted(weeks.values, meta["start"].values)
HIST = np.arange(len(weeks))[None, :] >= start[:, None]
del df

s2 = pd.read_csv(os.path.join(RAW, "Phase 2 - Sales.csv"))
s2_ids = unique_ids(s2.set_index(KEYS).index)
fut = pd.DatetimeIndex(pd.to_datetime(s2.columns[len(KEYS):]))
A = s2.iloc[:, len(KEYS):].to_numpy(dtype=float)
assert len(fut) == H and fut[0] == weeks[-1] + pd.Timedelta(days=7)
# Chuỗi có trong Phase 2 mà không có lịch sử thì dự báo 0
A_df = pd.DataFrame(A, index=s2_ids, columns=fut)
moi = np.setdiff1d(s2_ids, ids)
print(f"{len(ids)} chuỗi có lịch sử x {len(weeks)} tuần (đến {weeks[-1].date()}); Phase 2: {len(s2_ids)} chuỗi,"
      f" {len(moi)} chuỗi không có lịch sử, {fut[0].date()} đến {fut[-1].date()}")


def cham(F_df):
    """F_df: DataFrame dự báo index unique_id, cột = 13 tuần Phase 2. Chấm trên mọi chuỗi của Phase 2."""
    F = F_df.reindex(index=s2_ids, columns=fut).fillna(0.0).to_numpy()
    m = ~np.isnan(A)
    e = np.where(m, F - A, 0.0)
    tong = np.where(m, A, 0.0).sum()
    mae, bias = np.abs(e).sum() / tong, e.sum() / tong
    return {"diem_chinh_thuc": (mae + abs(bias)) * 100, "mae_pct": mae * 100, "bias_pct": bias * 100}


def ve_df(m):
    return pd.DataFrame(m, index=ids, columns=fut)


# Naive: số lượng tuần cuối Phase 1 (lấy từ dữ liệu thô, như cách ban tổ chức chấm)
s1 = pd.read_csv(os.path.join(RAW, "Phase 1 - Sales.csv"))
last = pd.Series(s1.iloc[:, -1].to_numpy(dtype=float), index=unique_ids(s1.set_index(KEYS).index))
fc = {"naive": pd.DataFrame(np.repeat(last.to_numpy()[:, None], H, axis=1), index=last.index, columns=fut)}
r = cham(fc["naive"])
print("Naive:", {k: round(v, 2) for k, v in r.items()})
assert abs(r["diem_chinh_thuc"] - 50.70) < 0.02, "naive phải ra 50,70% như bảng xếp hạng chính thức"

# %% [markdown]
# ## 3. Dữ liệu đầu vào cho mô hình
#
# Mỗi chuỗi đưa vào các tuần từ `history_start_week` đến hết Phase 1. Mục tiêu là số lượng bán.

# %%
r_, c_ = np.nonzero(HIST)
ctx = pd.DataFrame({"item_id": ids[r_], "timestamp": weeks[c_], "target": S[r_, c_]})
ctx_gia = ctx.assign(price=np.nan_to_num(P[r_, c_]))
gia_tl = pd.DataFrame({"item_id": np.repeat(ids, H), "timestamp": np.tile(fut, len(ids)),
                       "price": np.repeat(np.nan_to_num(P[:, -1]), H)})
print("Ngữ cảnh:", len(ctx), "dòng,", ctx["item_id"].nunique(), "chuỗi")


def ve_ma_tran(pred_mean):
    m = pred_mean.unstack().reindex(index=ids, columns=fut).to_numpy()
    return ve_df(np.clip(np.nan_to_num(m), 0, None))


# %% [markdown]
# ## 4. Huấn luyện (tinh chỉnh) và dự báo

# %%
run_time = {}
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

tsdf = lambda d: TimeSeriesDataFrame.from_data_frame(d, id_column="item_id", timestamp_column="timestamp")

t0 = time.time()
pred_uni = TimeSeriesPredictor(prediction_length=H, target="target", freq="W-MON",
                               path=f"{WORK}/khong_gia").fit(
    tsdf(ctx),
    hyperparameters={
        "Chronos": {"model_path": "autogluon/chronos-bolt-small", "ag_args": {"name_suffix": "BoltSmall"}},
        "Chronos2": [{"ag_args": {"name_suffix": "ZeroShot"}},
                     {"fine_tune": True, "ag_args": {"name_suffix": "FineTuned"}}],
    },
    enable_ensemble=False)
run_time["fit_khong_gia"] = time.time() - t0
print(pred_uni.model_names())

t0 = time.time()
pred_gia = TimeSeriesPredictor(prediction_length=H, target="target", freq="W-MON",
                               known_covariates_names=["price"], path=f"{WORK}/co_gia").fit(
    tsdf(ctx_gia), hyperparameters={"Chronos2": [{"ag_args": {"name_suffix": "ZeroShotPrice"}}]},
    enable_ensemble=False)
run_time["fit_co_gia"] = time.time() - t0
print(pred_gia.model_names())

pick = lambda names, key: next(n for n in names if key in n)
MODELS = [  # tên lưu, cách dùng, predictor, tên mô hình trong AutoGluon, có giá
    ("bolt_small_zeroshot", "zero-shot", pred_uni, pick(pred_uni.model_names(), "BoltSmall"), False),
    ("chronos2_zeroshot", "zero-shot", pred_uni, pick(pred_uni.model_names(), "ZeroShot"), False),
    ("chronos2_tinhchinh", "tinh chỉnh", pred_uni, pick(pred_uni.model_names(), "FineTuned"), False),
    ("chronos2_gia_zeroshot", "zero-shot có biến phụ", pred_gia, pick(pred_gia.model_names(), "ZeroShotPrice"), True),
]
for name, cach, pr, ag_name, with_price in MODELS:
    t0 = time.time()
    p = pr.predict(tsdf(ctx_gia if with_price else ctx),
                   known_covariates=tsdf(gia_tl) if with_price else None, model=ag_name)
    fc[name] = ve_ma_tran(p["mean"])
    run_time[name] = time.time() - t0
    print(f"{name}: {run_time[name]:.0f}s", {k: round(v, 2) for k, v in cham(fc[name]).items()})

# %% [markdown]
# ## 5. Ghi kết quả

# %%
CACH = {"naive": "mốc so sánh", "bolt_small_zeroshot": "zero-shot", "chronos2_zeroshot": "zero-shot",
        "chronos2_tinhchinh": "tinh chỉnh", "chronos2_gia_zeroshot": "zero-shot có biến phụ"}
rows = []
for name, F_df in fc.items():
    row = {"thanh_vien": "Huy", "mo_hinh": name, "cach_dung": CACH[name]}
    row.update(cham(F_df))
    row["thoi_gian_du_bao_giay"] = round(run_time.get(name, 0.0))
    rows.append(row)
ket_qua = pd.DataFrame(rows).round(2)
ket_qua.to_csv(f"{OUT}/ket_qua_phase2.csv", index=False)
print(ket_qua.to_string(index=False))
print("Thời gian fit:", {k: round(v) for k, v in run_time.items() if k.startswith("fit")})

for name, F_df in fc.items():
    F = F_df.reindex(index=s2_ids, columns=fut).fillna(0.0)
    d = F.stack().rename("du_bao").reset_index()
    d.columns = ["unique_id", "tuan", "du_bao"]
    d["thuc_te"] = A_df.stack().to_numpy()
    d.to_parquet(f"{OUT}/du_bao_phase2_{name}.parquet", index=False)
print(sorted(os.listdir(OUT)))
