# -*- coding: utf-8 -*-
"""DATA ENGINEERING V2 - toàn bộ xử lý dữ liệu VN1 TRƯỚC KHI huấn luyện mô hình dự báo doanh thu 13 tuần.

MỤC ĐÍCH
  Biến 5 file CSV gốc (bảng rộng, mỗi cột một tuần) thành tập huấn luyện dạng bảng (X, y, trọng số) cho mô hình GBM
  toàn cục, cùng bảng nhóm kiểu nhu cầu của từng chuỗi. File tự chứa: không cần scripts/01_clean.py, 06_forecast.py,
  07_forecast_v2.py hay thu_nghiem_toi_uu/b1_thanh_phan.py (logic được chép NGUYÊN từ các file đó và đã kiểm tra
  cho ra đúng cùng kết quả). Thư viện cần: numpy, pandas, pyarrow.

ĐẦU VÀO   raw/Phase 0 - Sales.csv, Phase 0 - Price.csv, Phase 1 - Sales.csv, Phase 1 - Price.csv, Phase 2 - Sales.csv
          (15.053 chuỗi = nhà bán hàng x kho x sản phẩm; Phase 0+1 là 183 tuần 2020-07-06 .. 2024-01-01)

ĐẦU RA    clean/vn1_long.parquet           bảng dài đã làm sạch, 1.615.437 dòng chuỗi-tuần, 17 cột
          clean/vn1_phase2_sales.parquet   Phase 2 (13 tuần, chỉ có số lượng)
          clean/series_summary.csv         một dòng mỗi chuỗi: tuần bán đầu, số tuần, cờ dormant / thiếu giá / quá ngắn
          clean/cleaning_report.md         nhật ký làm sạch kèm số liệu
          <cache>/X_<mốc>.npy, y_<mốc>.npy  ma trận đặc trưng và mục tiêu tại từng mốc (54 cột, mỗi dòng = chuỗi x tầm h)
          <cache>/s_<mốc>.npy, idx_<mốc>.npy  scale (mức bán gần đây) và chỉ số chuỗi của từng dòng
          <cache>/nhom_nhu_cau.parquet     nhóm nhu cầu của mọi chuỗi ở 9 mốc (4 xác thực, 4 kiểm tra, quý tới)
          (<cache> mặc định là data_engineer_v2/_cache)

CÁC BƯỚC
  Bước 0  LÀM SẠCH raw -> clean                                                         lam_sach()
          - Ghép Phase 0 và Phase 1 thành chuỗi 183 tuần liên tục; bỏ chuỗi không bán gì.
          - Bỏ các tuần trước tuần bán đầu tiên của mỗi chuỗi (chuỗi chưa ra mắt, không phải "bán 0").
          - Phát hiện GIAI ĐOẠN PHẲNG: nhà bán hàng có >= 26 tuần mà >= 50% ô có bán là bội số của 7 (số tuần được chia
            đều từ số liệu thô hơn). Nhà bán hàng 0 bị gắn cờ is_flat_period đến 2022-08-22; dòng được giữ nhưng không chấm điểm.
          - Giá: 0 hoặc trống coi là thiếu, điền forward fill rồi backward fill trong chuỗi; 64 chuỗi không có giá nào.
          - Doanh thu = số lượng x giá ở tuần có bán, 0 ở tuần không bán. Số 0 sau tuần bán đầu được giữ nguyên.
          - Gắn cờ (không sửa giá trị): đột biến is_spike (> 20 lần trung vị), price_was_zero, is_test (52 tuần cuối),
            zero_run (số tuần 0 liên tiếp TRƯỚC tuần hiện tại).
  Bước 1  BẢNG DÀI -> MA TRẬN chuỗi x tuần                                              load_data()
          Doanh thu R, số lượng Q, giá P (đã điền) và Praw (gốc), cờ phẳng F; mã số nhà bán hàng / kho / sản phẩm;
          tháng và tuần trong năm (kéo dài thêm 13 tuần cho tầm dự báo).
  Bước 2  CHỌN ĐIỂM BẮT ĐẦU LỊCH SỬ                                                     lich_su_tu_tuan_ban_dau()
          Mặc định lịch sử mỗi chuỗi tính từ tuần bán đầu tiên, giữ cả giai đoạn phẳng (cấu hình của mô hình cuối,
          tốt hơn trên mốc xác thực). --lich-su-cat: cắt bỏ giai đoạn phẳng (cấu hình của 06/07).
  Bước 3  TRẠNG THÁI VÀ NHÓM NHU CẦU tại mỗi mốc dự báo                                 series_state(), phan_nhom_nhu_cau()
          Tính tuổi chuỗi, ADI (khoảng cách trung bình giữa hai lần bán), CV² (độ biến động lượng bán), số tuần không bán,
          tỷ trọng quý 4, rồi gán nhóm Syntetos-Boylan (giống label_A của scripts/03_cluster.py):
            chưa ra mắt -> new (< 26 tuần) -> dormant (26 tuần không bán) -> no_price -> smooth / erratic / intermittent / lumpy
            (ngưỡng ADI 1,32 và CV² 0,49). Nhóm vừa là đặc trưng của GBM vừa quyết định trọng số trộn theo nhóm.
          Hệ số mùa vụ toàn thị trường và theo nhà bán hàng từ cùng kỳ năm trước                season_ratios()
          (K-means / label_B chỉ dùng để phân tích RQ1, mô hình không dùng nên không có ở đây.)
  Bước 4  TẠO ĐẶC TRƯNG, 54 cột, một dòng cho mỗi (chuỗi, tầm h = 1..13)                 features()
          Chỉ lấy chuỗi đã ra mắt, có mức bán > 0 và không dormant. Doanh thu chia cho scale = trung bình 13 tuần
          (hoặc 52 tuần nếu 13 tuần bằng 0) để một mô hình học chung được chuỗi lớn lẫn nhỏ.
            Mức bán         last, lag2-4, m4, m8, m13, m26, m52, max13, max52, std13, log_scale
            Tần suất bán    nz4, nz13, nz26, nz52, zero_run, adi, cv2, age
            Xu hướng        trend_4_13, trend_13_52
            Giá             log_price, price_rel (so với trung vị), price_chg (so với 13 tuần)
            Nhóm, mùa vụ    group, client, q4_share, flag_q4, season_global, season_client, season_global_2y,
                            season_own (cùng kỳ năm trước của chính chuỗi), season_own_h13
            Bối cảnh        {client, wh, prod}_log13 / _mom_4_13 / _mom_13_52 / _n / _share (quy mô, đà, số chuỗi, tỷ trọng
                            của nhà bán hàng, kho, sản phẩm), prod_sibling_level (cùng sản phẩm ở kho khác)
            Lịch            h, woy (tuần trong năm), is_bf (Black Friday, tuần 47-48)
          Mục tiêu y = doanh thu 13 tuần tới / scale.
  Bước 5  CACHE VÀ GHÉP TẬP HUẤN LUYỆN                                                  cache_origin(), training_set()
          Tính đặc trưng ở các mốc huấn luyện 30, 33, 36, ... (cách 3 tuần) và lưu .npy. Tập huấn luyện của mốc o ghép
          mọi mốc t <= o - 13, lấy mẫu còn khoảng 1,2 triệu dòng; trọng số w = scale của chuỗi (khi huấn luyện dùng
          w^0,5 chuẩn hóa về trung bình 1).

CHỐNG RÒ RỈ DỮ LIỆU
  - Tại mốc o, mọi đặc trưng và nhóm chỉ dùng các tuần < o; mục tiêu là 13 tuần o .. o+12.
  - Mô hình ở mốc o chỉ học từ các mốc t có t + 13 <= o (mục tiêu của tập huấn luyện kết thúc trước mốc).
  - Không dùng price_raw (chỉ có giá trị ở tuần có bán) làm đặc trưng.
  - Mốc xác thực 79, 92, 105, 118 (2022) để chọn phương pháp; mốc kiểm tra 131, 144, 157, 170 (2023) chỉ để báo cáo;
    mốc 183 là quý tới (chưa có đáp án).

CÁCH CHẠY
  python scripts/data_engineer_v2.py                  chạy hết bước 0-5 (bước 0 chỉ chạy nếu chưa có clean/vn1_long.parquet)
  python scripts/data_engineer_v2.py --lam-sach       luôn làm sạch lại từ raw/
  python scripts/data_engineer_v2.py --lich-su-cat    lịch sử cắt giai đoạn phẳng thay vì từ tuần bán đầu tiên
  python scripts/data_engineer_v2.py --out <thư mục>  nơi ghi cache
  Khoảng 30-60 giây trên CPU.

DÙNG TRONG CODE KHÁC
  de = (nạp file này bằng importlib)
  D, ids, weeks, seller0 = de.chuan_bi_du_lieu()             # bước 1-2 (đọc clean/, hoặc truyền df=de.lam_sach())
  nhom = de.phan_nhom_nhu_cau(o, D, ids, weeks)               # bước 3
  cols, X, y, idx, s = de.features(o, D, with_target=True)    # bước 4
  de.cache_origin(t, D, True, cache_dir); X, y, w = de.training_set(o, cache_dir)   # bước 5
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "raw")
CLEAN = os.path.join(ROOT, "clean")
CACHE = os.path.join(ROOT, "data_engineer_v2", "_cache")

# ----- tham số làm sạch (bước 0) -----
KEYS = ["Client", "Warehouse", "Product"]
TEST_WEEKS = 52          # 52 tuần cuối của Phase 0+1 là tập kiểm tra doanh thu
DORMANT_WEEKS = 26
MIN_TRAIN_WEEKS = 26
SPIKE_RATIO = 20
FLAT_SHARE = 0.5         # tuần "phẳng": >= 50% ô có bán của nhà bán hàng là bội số của 7
FLAT_MIN_CELLS = 50      # chỉ xét tuần mà nhà bán hàng có >= 50 chuỗi bán
FLAT_MIN_WEEKS = 26      # nhà bán hàng bị coi là có giai đoạn phẳng nếu có >= 26 tuần như vậy

# ----- tham số đặc trưng và tập huấn luyện (bước 1-5) -----

H = 13                                            # tầm dự báo (tuần)
VAL_ORIGINS = [79, 92, 105, 118]                  # mốc xác thực (chọn phương pháp)
TEST_ORIGINS = [131, 144, 157, 170]               # mốc kiểm tra (báo cáo)
TRAIN_MIN, TRAIN_STEP, MAX_ROWS, SEED = 30, 3, 1_200_000, 0
GROUPS = ["smooth", "erratic", "intermittent", "lumpy", "new", "dormant", "no_price", "chua_ra_mat"]
CAT_FEATURES = ["group", "client"]                # đặc trưng phân loại cho HistGradientBoosting
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ================================================================ Bước 0: làm sạch raw -> clean
def _load_wide(raw_dir, name):
    return pd.read_csv(os.path.join(raw_dir, name)).set_index(KEYS)


def _save_table(df, out_dir, stem):
    """Ghi parquet; nếu thiếu engine thì ghi csv. Trả về tên file đã ghi."""
    for ext in (".parquet", ".csv"):
        stale = os.path.join(out_dir, stem + ext)
        if os.path.exists(stale):
            os.remove(stale)
    try:
        df.to_parquet(os.path.join(out_dir, stem + ".parquet"), index=False)
        return stem + ".parquet"
    except ImportError:
        df.to_csv(os.path.join(out_dir, stem + ".csv"), index=False)
        return stem + ".csv"


def _unique_ids(index):
    c, w, p = (index.get_level_values(k).astype(str) for k in KEYS)
    return (c + "_" + w + "_" + p).to_numpy()


def lam_sach(raw_dir=None, clean_dir=None, ghi=True):
    """raw/*.csv (bảng rộng) -> bảng dài. Logic giữ nguyên scripts/01_clean.py.
    ghi=True: ghi vào clean_dir vn1_long.parquet, vn1_phase2_sales.parquet, series_summary.csv, cleaning_report.md.
    Trả về DataFrame vn1_long (mỗi dòng một chuỗi-tuần kể từ tuần bán đầu tiên).

    Lưu ý rò rỉ: price_raw chỉ có giá trị ở tuần có bán hàng, và revenue là biến mục tiêu;
    không dùng price_raw (hay việc nó trống) làm đặc trưng dự báo. zero_run chỉ đếm các tuần TRƯỚC tuần hiện tại."""
    raw_dir, out = raw_dir or RAW, clean_dir or CLEAN
    if ghi:
        os.makedirs(out, exist_ok=True)
    s0, s1 = _load_wide(raw_dir, "Phase 0 - Sales.csv"), _load_wide(raw_dir, "Phase 1 - Sales.csv")
    p0, p1 = _load_wide(raw_dir, "Phase 0 - Price.csv"), _load_wide(raw_dir, "Phase 1 - Price.csv")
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
    #     history_start = tuần đầu sau giai đoạn phẳng.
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
    uid = _unique_ids(index)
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
    assert long["sales"].sum() == sales.to_numpy().sum()
    if not ghi:
        return long
    long_name = _save_table(long, out, "vn1_long")

    # Phase 2 (chỉ số lượng)
    s2 = _load_wide(raw_dir, "Phase 2 - Sales.csv").sort_index()
    r2, c2 = np.indices(s2.shape)
    r2, c2 = r2.ravel(), c2.ravel()
    weeks2 = pd.to_datetime(s2.columns)
    phase2 = pd.DataFrame({
        "client": s2.index.get_level_values("Client").to_numpy()[r2],
        "warehouse": s2.index.get_level_values("Warehouse").to_numpy()[r2],
        "product": s2.index.get_level_values("Product").to_numpy()[r2],
        "unique_id": _unique_ids(s2.index)[r2],
        "week": weeks2.values[c2],
        "sales": s2.to_numpy(dtype=np.int64).ravel(),
    })
    p2_name = _save_table(phase2, out, "vn1_phase2_sales")

    # Bảng tóm tắt theo chuỗi
    n_active = n_weeks - first
    n_history = n_weeks - start
    summary = pd.DataFrame({
        "client": index.get_level_values("Client"),
        "warehouse": index.get_level_values("Warehouse"),
        "product": index.get_level_values("Product"),
        "unique_id": uid,
        "first_sale_week": weeks.values[first],
        "n_weeks_active": n_active,
        "history_start_week": weeks.values[start],
        "n_weeks_history": n_history,
        "n_flat_weeks": is_flat.sum(axis=1),
        "n_zero_weeks": (active & (S == 0)).sum(axis=1),
        "total_sales": S.sum(axis=1).astype(np.int64),
        "total_revenue": np.where(no_valid_price, np.nan, np.nansum(revenue, axis=1)),
        "train_median_nonzero_sales": med,
        "n_spikes": is_spike.sum(axis=1),
        "n_price_was_zero": price_was_zero.sum(axis=1),
        "ends_with_zero_run_length": trailing_zero,
        "is_dormant": trailing_zero >= DORMANT_WEEKS,
        "too_short_for_backtest": n_history < TEST_WEEKS + MIN_TRAIN_WEEKS,
        "no_valid_price": no_valid_price,
    })
    summary.to_csv(os.path.join(out, "series_summary.csv"), index=False)

    # Nhật ký
    cells_raw = n_series_raw * n_weeks
    n_rows = len(long)
    sold = long["sales"] > 0
    n_zero_price = int(long["price_was_zero"].sum())
    n_filled = int((long["price_raw"].isna() & long["price"].notna()).sum()) + int((long["price_was_zero"] & long["price"].notna()).sum())
    n_no_price_rows = int(long["price"].isna().sum())
    rev_nan = int(long["revenue"].isna().sum())
    by_year = long.assign(year=long["week"].dt.year).groupby("year").agg(
        rows=("sales", "size"), sales=("sales", "sum"), revenue=("revenue", "sum"))
    split = long.groupby("is_test").agg(rows=("sales", "size"), series=("unique_id", "nunique"),
                                        sales=("sales", "sum"), revenue=("revenue", "sum"))
    fmt = lambda x: f"{x:,.0f}".replace(",", ".")
    L = [
        "# Nhật ký làm sạch dữ liệu VN1", "",
        f"Tạo bởi `scripts/data_engineer_v2.py` (bước làm sạch, cùng logic `scripts/01_clean.py`). Nguồn: `raw/` (không bị thay đổi).", "",
        "## Đầu vào", "",
        f"- Phase 0 + Phase 1 ghép liên tục: {fmt(n_series_raw)} chuỗi x {n_weeks} tuần "
        f"({weeks[0].date()} .. {weeks[-1].date()}) = {fmt(cells_raw)} ô chuỗi-tuần.",
        f"- Phase 2: {fmt(len(s2))} chuỗi x {s2.shape[1]} tuần ({weeks2[0].date()} .. {weeks2[-1].date()}), chỉ có số lượng.", "",
        "## Các bước", "",
        f"1. **Bỏ chuỗi không bán gì:** {n_all_zero} chuỗi bị bỏ; còn {fmt(len(S))} chuỗi.",
        f"2. **Bỏ các tuần trước tuần bán đầu tiên:** bỏ {fmt(cells_raw - n_all_zero * n_weeks - n_rows)} ô; "
        f"còn {fmt(n_rows)} dòng ({n_rows / cells_raw:.1%} số ô ban đầu).",
        f"3. **Giá bằng 0 khi có bán hàng coi là thiếu:** {fmt(n_zero_price)} ô (cờ `price_was_zero`), "
        f"thuộc {fmt(int((summary['n_price_was_zero'] > 0).sum()))} chuỗi.",
        f"4. **Điền giá (forward fill rồi backward fill trong chuỗi):** {fmt(n_filled)} ô được điền "
        f"({n_filled / n_rows:.1%} số dòng). {fmt(n_no_price_rows)} dòng thuộc {int(no_valid_price.sum())} chuỗi "
        f"không có giá hợp lệ nào nên `price` để trống (cờ `no_valid_price` trong bảng tóm tắt).",
        f"5. **Doanh thu:** `revenue = sales x price` ở tuần có bán, bằng 0 ở tuần không bán. "
        f"{fmt(rev_nan)} dòng có bán nhưng không tính được doanh thu (thuộc các chuỗi không có giá).",
        f"6. **Số 0 sau tuần bán đầu tiên được giữ nguyên:** {fmt(int((~sold).sum()))} dòng "
        f"({(~sold).mean():.1%}). `zero_run` = số tuần liên tiếp bằng 0 ngay trước tuần hiện tại.",
        f"7. **Đột biến (`is_spike`):** sales > {SPIKE_RATIO} x trung vị các tuần có bán trong giai đoạn huấn luyện "
        f"({n_train} tuần đầu). {fmt(int(long['is_spike'].sum()))} dòng thuộc "
        f"{fmt(int((summary['n_spikes'] > 0).sum()))} chuỗi; giá trị không bị sửa. "
        f"{fmt(int(np.isnan(med).sum()))} chuỗi chưa bán gì trong giai đoạn huấn luyện (ngoài giai đoạn phẳng) nên không xét đột biến.",
        "8. **Giai đoạn phẳng (`is_flat_period`):** " + ("; ".join(
            f"nhà bán hàng {cl}: số lượng là bội số của 7 ở phần lớn ô có bán cho đến {weeks[k - 1].date()}, "
            f"lịch sử dùng được bắt đầu từ {weeks[k].date()} ({fmt(int((client == cl).sum()))} chuỗi, "
            f"{fmt(int(is_flat[client == cl].sum()))} dòng bị gắn cờ)" for cl, k in flat_cut.items()) or "không phát hiện nhà bán hàng nào")
        + ". Các dòng này được giữ trong file nhưng không dùng cho đặc trưng, phân nhóm và huấn luyện; "
          "cột `history_start_week` cho biết lịch sử dùng được của từng chuỗi bắt đầu từ đâu. "
          f"`zero_run`, ngưỡng đột biến và cờ `too_short_for_backtest` đều tính từ `history_start_week`.", "",
        "## Chia tập", "",
        f"Tập kiểm tra doanh thu là {TEST_WEEKS} tuần cuối của Phase 0+1 "
        f"({weeks[n_train].date()} .. {weeks[-1].date()}), cột `is_test`.", "",
        "| Tập | Dòng | Chuỗi | Số lượng | Doanh thu |", "|---|---:|---:|---:|---:|",
    ]
    for flag, name in ((False, "Huấn luyện"), (True, "Kiểm tra")):
        row = split.loc[flag]
        L.append(f"| {name} | {fmt(row['rows'])} | {fmt(row['series'])} | {fmt(row['sales'])} | {fmt(row['revenue'])} |")
    L += ["", "## Doanh thu theo năm", "", "| Năm | Dòng | Số lượng | Doanh thu |", "|---|---:|---:|---:|"]
    for year, row in by_year.iterrows():
        L.append(f"| {year} | {fmt(row['rows'])} | {fmt(row['sales'])} | {fmt(row['revenue'])} |")
    L += [
        f"| Tổng | {fmt(n_rows)} | {fmt(long['sales'].sum())} | {fmt(long['revenue'].sum())} |", "",
        "## Cờ theo chuỗi (`series_summary.csv`)", "",
        f"- `is_dormant` (bằng 0 suốt {DORMANT_WEEKS} tuần cuối): {fmt(int(summary['is_dormant'].sum()))} chuỗi.",
        f"- `too_short_for_backtest` (ít hơn {TEST_WEEKS + MIN_TRAIN_WEEKS} tuần hoạt động): "
        f"{fmt(int(summary['too_short_for_backtest'].sum()))} chuỗi.",
        f"- `no_valid_price`: {int(no_valid_price.sum())} chuỗi.",
        f"- Không có cờ nào trong ba cờ trên: "
        f"{fmt(int((~(summary['is_dormant'] | summary['too_short_for_backtest'] | summary['no_valid_price'])).sum()))} chuỗi.", "",
        "## File đầu ra", "",
        f"- `{long_name}`: {fmt(n_rows)} dòng, {long.shape[1]} cột.",
        f"- `{p2_name}`: {fmt(len(phase2))} dòng, tổng {fmt(phase2['sales'].sum())} đơn vị.",
        f"- `series_summary.csv`: {fmt(len(summary))} dòng.", "",
        "## Lưu ý khi dùng", "",
        "- `price_raw` chỉ có giá trị ở tuần có bán hàng; không dùng nó (hay việc nó trống) làm đặc trưng.",
        "- `price` ở tuần không bán là giá của lần bán gần nhất, không phải giá niêm yết của tuần đó.",
        "- Tổng số lượng sau làm sạch bằng đúng tổng của raw vì chỉ bỏ các ô bằng 0.",
    ]
    with open(os.path.join(out, "cleaning_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[0] làm sạch: {long_name} ({n_rows:,} dòng), {p2_name} ({len(phase2):,} dòng), "
          f"series_summary.csv ({len(summary):,} dòng) -> {out}", flush=True)
    return long


def doc_bang_sach(clean_dir=None):
    """Đọc clean/vn1_long.parquet (hoặc .csv nếu máy không có engine parquet)."""
    clean_dir = clean_dir or CLEAN
    p = os.path.join(clean_dir, "vn1_long.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    return pd.read_csv(os.path.join(clean_dir, "vn1_long.csv"),
                       parse_dates=["week", "first_sale_week", "history_start_week"])


# ================================================================ Bước 1: ma trận chuỗi x tuần
def load_data(df):
    """Từ bảng dài (vn1_long) dựng các ma trận (số chuỗi x số tuần).
    R/Q: doanh thu/số lượng; Rh/Qh: chỉ giữ phần thuộc lịch sử (trước history_start = 0); P: giá đã điền; Praw: giá gốc;
    F: ô thuộc giai đoạn phẳng (không chấm điểm); client/wh/prod: mã số; woy_ext: tuần trong năm, kéo dài thêm H tuần."""
    weeks = pd.DatetimeIndex(sorted(df["week"].unique()))
    ids = np.sort(df["unique_id"].unique())
    piv = lambda col: df.pivot(index="unique_id", columns="week", values=col).reindex(index=ids, columns=weeks)
    meta = df.groupby("unique_id").agg(client=("client", "first"), warehouse=("warehouse", "first"), product=("product", "first"),
                                       start=("history_start_week", "first")).loc[ids]
    R = piv("revenue").fillna(0.0).to_numpy()
    Q = piv("sales").fillna(0.0).to_numpy()
    F = piv("is_flat_period").fillna(False).to_numpy(dtype=bool)
    start = np.searchsorted(weeks.values, meta["start"].values)
    hist = np.arange(len(weeks))[None, :] >= start[:, None]
    ext = pd.date_range(weeks[0], periods=len(weeks) + H, freq="7D")
    D = {"R": R, "F": F, "Rh": np.where(hist, R, 0.0), "Qh": np.where(hist, Q, 0.0), "P": piv("price").to_numpy(),
         "Praw": np.where(hist, piv("price_raw").to_numpy(), np.nan), "start": start, "client": pd.factorize(meta["client"])[0],
         "weeks": weeks, "month": weeks.month.to_numpy(), "woy_ext": ext.isocalendar().week.to_numpy().astype(int)}
    D["wh"] = pd.factorize(meta["warehouse"])[0]
    D["prod"] = pd.factorize(meta["product"])[0]
    seller0 = (meta["client"] == 0).to_numpy()
    return D, ids, weeks, seller0


# ================================================================ Bước 2: lịch sử từ tuần bán đầu tiên
def lich_su_tu_tuan_ban_dau(D, ids, weeks, df):
    """Đổi điểm bắt đầu lịch sử của mỗi chuỗi từ history_start_week sang tuần bán đầu tiên (giữ cả giai đoạn phẳng).
    Ô dùng để chấm điểm (D["F"]) không đổi. Đây là cấu hình của mô hình cuối (scripts/14_luu_mo_hinh.py)."""
    first = df.groupby("unique_id")["first_sale_week"].first().loc[ids].values
    start = np.searchsorted(weeks.values, first)
    piv = lambda c: df.pivot(index="unique_id", columns="week", values=c).reindex(index=ids, columns=weeks).to_numpy()
    hist = np.arange(len(weeks))[None, :] >= start[:, None]
    D = dict(D)
    D["start"] = start
    D["Rh"] = np.where(hist, np.nan_to_num(piv("revenue")), 0.0)
    D["Qh"] = np.where(hist, np.nan_to_num(piv("sales")), 0.0)
    D["Praw"] = np.where(hist, piv("price_raw"), np.nan)
    return D


def chuan_bi_du_lieu(clean_dir=None, tu_tuan_ban_dau=True, df=None):
    """Bước 1 + 2: trả về (D, ids, weeks, seller0) sẵn sàng cho features().
    df: bảng dài có sẵn (ví dụ kết quả lam_sach()); nếu không có thì đọc từ clean_dir."""
    if df is None:
        df = doc_bang_sach(clean_dir)
    D, ids, weeks, seller0 = load_data(df)
    if tu_tuan_ban_dau:
        D = lich_su_tu_tuan_ban_dau(D, ids, weeks, df)
    return D, ids, weeks, seller0


# ================================================================ Bước 3: trạng thái chuỗi tại mốc
def wmean(M, o, w, age):
    """Trung bình w tuần cuối trước mốc o, chỉ tính các tuần thuộc lịch sử (M đã bằng 0 trước history_start)."""
    return M[:, max(0, o - w):o].sum(axis=1) / np.maximum(np.minimum(w, age), 1)


def series_state(o, D):
    """Tuổi, ADI, CV², số tuần không bán liên tiếp và nhóm nhu cầu tại mốc o (quy tắc của scripts/03_cluster.py).
    group: 0 smooth, 1 erratic, 2 intermittent, 3 lumpy, 4 new (<26 tuần), 5 dormant (26 tuần không bán), 6 no_price, 7 chưa ra mắt."""
    Q, start = D["Qh"][:, :o], D["start"]
    exists = start < o
    age = np.where(exists, o - start, 0)
    nz = Q > 0
    n_nz = nz.sum(axis=1)
    mean_nz = Q.sum(axis=1) / n_nz
    cv2 = ((Q ** 2).sum(axis=1) / n_nz - mean_nz ** 2) / mean_nz ** 2
    adi = age / n_nz
    last_sale = np.where(n_nz > 0, o - 1 - np.argmax(nz[:, ::-1], axis=1), -1)
    zero_run = np.where(exists, np.minimum(o - 1 - last_sale, age), 0)
    has_price = ((D["Praw"][:, :o] > 0) & nz).any(axis=1)
    sb = np.where(adi < 1.32, np.where(cv2 < 0.49, 0, 1), np.where(cv2 < 0.49, 2, 3))
    g = np.where(~exists, 7, np.where(age < 26, 4, np.where(zero_run >= 26, 5, np.where(~has_price, 6, sb))))
    r52 = D["Rh"][:, o - 52:o]
    q4 = np.isin(D["month"][o - 52:o], [10, 11, 12])
    q4_share = np.where((age >= 52) & (r52.sum(axis=1) > 0), r52[:, q4].sum(axis=1) / r52.sum(axis=1), np.nan)
    return {"exists": exists, "age": age, "zero_run": zero_run, "group": g, "adi": adi, "cv2": cv2, "q4_share": q4_share,
            "flag_q4": (g < 4) & (q4_share >= 0.40)}


def phan_nhom_nhu_cau(o, D, ids, weeks):
    """Phân nhóm kiểu nhu cầu Syntetos-Boylan tại mốc o (nhãn label_A của scripts/03_cluster.py), dạng bảng.
    Nhóm này vừa là đặc trưng `group` của GBM, vừa quyết định trọng số trộn theo nhóm của mô hình cuối.
    Ngưỡng: ADI < 1,32 và CV² < 0,49 -> smooth; ADI < 1,32, CV² >= 0,49 -> erratic; ADI >= 1,32, CV² < 0,49 -> intermittent;
    còn lại lumpy. Trước đó: chưa ra mắt; new (< 26 tuần lịch sử); dormant (26 tuần không bán); no_price (chưa từng có giá)."""
    st = series_state(o, D)
    tuan_moc = weeks[o] if o < len(weeks) else weeks[-1] + pd.Timedelta(days=7 * (o - len(weeks) + 1))
    return pd.DataFrame({"unique_id": ids, "origin": o, "tuan_moc": tuan_moc, "group": st["group"],
                         "nhom": np.array(GROUPS)[st["group"]], "age": st["age"], "zero_run": st["zero_run"],
                         "adi": np.where(st["exists"], st["adi"], np.nan), "cv2": np.where(st["exists"], st["cv2"], np.nan),
                         "q4_share": st["q4_share"], "flag_q4": st["flag_q4"]})


def season_ratios(o, D):
    """Hệ số mùa vụ từ cùng kỳ năm trước trên một nhóm chuỗi CỐ ĐỊNH (đã có lịch sử từ tuần o-65):
    doanh thu tuần o-52+h chia mức nền 13 tuần trước đó. Toàn cục và theo nhà bán hàng (co về toàn cục)."""
    cohort = D["start"] <= o - 65
    Rc = np.where(cohort[:, None], D["Rh"], 0.0)
    tot = Rc.sum(axis=0)
    g = tot[o - 52:o - 52 + H] / tot[o - 65:o - 52].mean()
    n_clients = D["client"].max() + 1
    cr = np.zeros((n_clients, D["Rh"].shape[1]))
    np.add.at(cr, D["client"], Rc)
    base = cr[:, o - 65:o - 52].mean(axis=1)
    c = cr[:, o - 52:o - 52 + H] / base[:, None]
    c = np.where(np.isfinite(c) & (base[:, None] > 0), c, g[None, :])
    return np.clip(g, 0.5, 3.0), np.clip(0.5 * c + 0.5 * g[None, :], 0.5, 3.0)


# ================================================================ Bước 4: tạo đặc trưng
def features(o, D, with_target):
    """Một dòng cho mỗi (chuỗi, tầm h). Mọi đại lượng chỉ dùng các tuần < o và được chia cho mức bán gần đây của chuỗi.
    Chỉ giữ chuỗi đã ra mắt, có scale > 0 và không dormant. Trả về (tên cột, X, y, chỉ số chuỗi, scale)."""
    st = series_state(o, D)
    age, g, R = st["age"], st["group"], D["Rh"]
    m13_all, m52_all = wmean(R, o, 13, age), wmean(R, o, 52, age)
    scale = np.where(m13_all > 0, m13_all, m52_all)
    idx = np.flatnonzero(st["exists"] & (scale > 0) & (g != 5))
    s, a, Ri = scale[idx], age[idx], R[idx]
    nzf = (Ri > 0).astype(float)
    wm = lambda M, w: wmean(M, o, w, a)
    # ----- mức bán, tần suất bán, hình dạng nhu cầu -----
    f = {"age": np.minimum(a, 156), "zero_run": st["zero_run"][idx], "group": g[idx], "client": D["client"][idx],
         "log_scale": np.log1p(s), "last": Ri[:, o - 1] / s, "m4": wm(Ri, 4) / s, "m13": wm(Ri, 13) / s, "m26": wm(Ri, 26) / s,
         "m52": wm(Ri, 52) / s, "max13": Ri[:, o - 13:o].max(axis=1) / s, "nz4": wm(nzf, 4), "nz13": wm(nzf, 13), "nz52": wm(nzf, 52),
         "adi": np.minimum(st["adi"][idx], 60), "cv2": np.minimum(np.nan_to_num(st["cv2"][idx]), 20), "q4_share": st["q4_share"][idx]}
    # ----- giá -----
    P = D["P"][idx]
    price_last = P[:, o - 1]
    price_med = np.nanmedian(np.where(D["Qh"][idx, :o] > 0, P[:, :o], np.nan), axis=1)
    f["log_price"] = np.log(np.where(price_last > 0, price_last, np.nan))
    f["price_rel"] = np.clip(price_last / price_med, 1 / 3, 3)
    # ----- trễ, dao động, xu hướng -----
    for k in (2, 3, 4):
        f[f"lag{k}"] = np.where(a >= k, Ri[:, o - k], np.nan) / s
    f["m8"] = wm(Ri, 8) / s
    f["std13"] = Ri[:, o - 13:o].std(axis=1) / s
    f["max52"] = Ri[:, max(0, o - 52):o].max(axis=1) / s
    f["trend_4_13"] = np.log((f["m4"] + 0.1) / (f["m13"] + 0.1))
    f["trend_13_52"] = np.log((f["m13"] + 0.1) / (f["m52"] + 0.1))
    f["nz26"] = wm(nzf, 26)
    f["price_chg"] = np.clip(np.log(price_last / np.nanmean(P[:, o - 13:o], axis=1)), -1, 1)
    f["flag_q4"] = st["flag_q4"][idx].astype(float)
    # ----- đà và quy mô của nhà bán hàng, kho, sản phẩm -----
    ex = st["exists"].astype(float)
    for name in ("client", "wh", "prod"):
        codes = D[name]
        n = codes.max() + 1
        t4 = np.bincount(codes, weights=R[:, o - 4:o].sum(axis=1), minlength=n) / 4
        t13 = np.bincount(codes, weights=R[:, o - 13:o].sum(axis=1), minlength=n) / 13
        t52 = np.bincount(codes, weights=R[:, max(0, o - 52):o].sum(axis=1), minlength=n) / min(52, o)
        cnt = np.bincount(codes, weights=ex, minlength=n)
        c = codes[idx]
        f[name + "_log13"] = np.log1p(t13[c])
        f[name + "_mom_4_13"] = np.log((t4[c] + 1) / (t13[c] + 1))
        f[name + "_mom_13_52"] = np.log((t13[c] + 1) / (t52[c] + 1))
        f[name + "_n"] = cnt[c]
        f[name + "_share"] = m13_all[idx] / (t13[c] + 1e-9)
        if name == "prod":                                       # mức bán của cùng sản phẩm ở các kho khác
            f["prod_sibling_level"] = np.log1p(np.maximum(t13[c] - m13_all[idx], 0) / np.maximum(cnt[c] - 1, 1) / s)
    # ----- đặc trưng theo tầm h: lịch và mùa vụ -----
    n = len(idx)
    hh = np.arange(1, H + 1)
    tw = o + hh - 1
    per_h = {"h": np.tile(hh, n), "woy": np.tile(D["woy_ext"][tw], n),
             "is_bf": np.tile(np.isin(D["woy_ext"][tw], [47, 48]).astype(float), n)}
    nan_h = np.full(n * H, np.nan)
    if o >= 65:
        sg, sc = season_ratios(o, D)
        per_h["season_global"] = np.tile(sg, n)
        per_h["season_client"] = sc[D["client"][idx]].ravel()
        base_lvl = Ri[:, o - 65:o - 52].mean(axis=1)
        ok = (a >= 65) & (base_lvl > 0)
        safe = np.where(base_lvl > 0, base_lvl, 1.0)
        own = np.stack([Ri[:, o - 52 + h - 2:o - 52 + h + 1].mean(axis=1) for h in hh], axis=1)   # 3 tuần quanh tuần cùng kỳ năm trước
        per_h["season_own"] = np.where(ok[:, None], np.clip(own / safe[:, None], 0, 10), np.nan).ravel()
        f["season_own_h13"] = np.where(ok, np.clip(Ri[:, o - 52:o - 39].mean(axis=1) / safe, 0, 10), np.nan)
        sg2 = season_ratios(o - 52, D)[0] if o - 52 >= 65 else sg
        per_h["season_global_2y"] = np.tile((sg + sg2) / 2, n)
    else:
        per_h["season_global"] = nan_h; per_h["season_client"] = nan_h; per_h["season_own"] = nan_h
        f["season_own_h13"] = np.full(n, np.nan); per_h["season_global_2y"] = nan_h
    # ----- ghép thành ma trận (n chuỗi x H) dòng -----
    cols = list(f) + list(per_h)
    X = np.empty((n * H, len(cols)), dtype=np.float32)
    for j, k in enumerate(f):
        X[:, j] = np.repeat(np.asarray(f[k], dtype=np.float64), H)
    for j, k in enumerate(per_h):
        X[:, len(f) + j] = per_h[k]
    y = (Ri[:, o:o + H] / s[:, None]).ravel().astype(np.float32) if with_target else None
    return cols, X, y, idx, s


# ================================================================ Bước 5: cache và tập huấn luyện
def train_origins(o):
    """Các mốc huấn luyện được phép dùng cho mô hình ở mốc o (mục tiêu kết thúc trước o)."""
    return list(range(TRAIN_MIN, o - H + 1, TRAIN_STEP))


def cache_origin(o, D, with_target, cache_dir=None):
    """Tính đặc trưng ở mốc o và lưu X_o, s_o, idx_o (và y_o) ra .npy. Trả về danh sách tên cột."""
    cache_dir = cache_dir or CACHE
    os.makedirs(cache_dir, exist_ok=True)
    cols, X, y, idx, s = features(o, D, with_target and o + H <= D["Rh"].shape[1])
    np.save(os.path.join(cache_dir, f"X_{o}.npy"), X)
    np.save(os.path.join(cache_dir, f"s_{o}.npy"), s)
    np.save(os.path.join(cache_dir, f"idx_{o}.npy"), idx)
    if y is not None:
        np.save(os.path.join(cache_dir, f"y_{o}.npy"), y)
    return cols


def training_set(o, cache_dir=None, seed=SEED):
    """Ghép các mốc huấn luyện <= o - 13 thành (X, y, w). Lấy mẫu ngẫu nhiên nếu vượt MAX_ROWS dòng.
    w = scale của chuỗi; khi huấn luyện dùng trọng số w ** p (mô hình cuối p = 0,5), chuẩn hóa về trung bình 1."""
    cache_dir = cache_dir or CACHE
    rng = np.random.default_rng(seed + o)
    ts = train_origins(o)
    sizes = [np.load(os.path.join(cache_dir, f"y_{t}.npy"), mmap_mode="r").shape[0] for t in ts]
    frac = min(1.0, MAX_ROWS / sum(sizes))
    Xs, ys, ws = [], [], []
    for t, m in zip(ts, sizes):
        keep = np.flatnonzero(rng.random(m) < frac) if frac < 1 else np.arange(m)
        Xs.append(np.load(os.path.join(cache_dir, f"X_{t}.npy"), mmap_mode="r")[keep])
        ys.append(np.load(os.path.join(cache_dir, f"y_{t}.npy"), mmap_mode="r")[keep])
        ws.append(np.repeat(np.load(os.path.join(cache_dir, f"s_{t}.npy")), H)[keep])
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws)


# ================================================================ chạy toàn bộ
def main():
    args = sys.argv[1:]
    cache_dir = args[args.index("--out") + 1] if "--out" in args else CACHE
    t0 = time.time()
    co_san = any(os.path.exists(os.path.join(CLEAN, "vn1_long" + e)) for e in (".parquet", ".csv"))
    df = lam_sach() if ("--lam-sach" in args or not co_san) else None
    tu_dau = "--lich-su-cat" not in args
    D, ids, weeks, _ = chuan_bi_du_lieu(tu_tuan_ban_dau=tu_dau, df=df)
    print(f"[1-2] ma trận {D['Rh'].shape[0]:,} chuỗi x {len(weeks)} tuần "
          f"({weeks[0].date()} .. {weeks[-1].date()}), lịch sử {'từ tuần bán đầu tiên' if tu_dau else 'đã cắt giai đoạn phẳng'}", flush=True)
    du_bao = TEST_ORIGINS + [len(weeks)]                   # 4 mốc kiểm tra + mốc quý tới
    moc = sorted(set(train_origins(max(du_bao))) | set(VAL_ORIGINS) | set(du_bao))
    os.makedirs(cache_dir, exist_ok=True)
    nhom = pd.concat([phan_nhom_nhu_cau(o, D, ids, weeks) for o in VAL_ORIGINS + du_bao], ignore_index=True)
    nhom.to_parquet(os.path.join(cache_dir, "nhom_nhu_cau.parquet"), index=False)
    dem = nhom[nhom["origin"] == du_bao[-1]]["nhom"].value_counts()
    print(f"[3] nhóm nhu cầu ở {len(VAL_ORIGINS + du_bao)} mốc -> nhom_nhu_cau.parquet; mốc quý tới: "
          + ", ".join(f"{k} {v:,}" for k, v in dem.items()), flush=True)
    cols = None
    for o in moc:
        c = cache_origin(o, D, True, cache_dir)
        assert cols is None or c == cols
        cols = c
    print(f"[3-4] đặc trưng {len(cols)} cột ở {len(moc)} mốc, cache tại {cache_dir}: {time.time() - t0:.0f}s", flush=True)
    for o in du_bao:
        X, y, w = training_set(o, cache_dir)
        print(f"[5] mốc {o}: tập huấn luyện {X.shape[0]:,} dòng x {X.shape[1]} cột, {len(train_origins(o))} mốc", flush=True)
    print(f"xong: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
