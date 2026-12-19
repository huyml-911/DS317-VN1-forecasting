"""Bộ chấm điểm VN1 dùng cho Moirai FT và bootstrap.

Quy ước
  - origin = tuần dự báo đầu tiên (h = 1); chỉ dùng các tuần < origin.
  - Điểm VN1 mỗi kỳ 13 tuần = MAE% + |Bias%|, tính trên mọi ô hợp lệ của mọi chuỗi; điểm cuối = trung bình các kỳ
    (không gộp kỳ). mae / bias báo cáo cũng là trung bình theo kỳ, bias giữ dấu.
  - Ô is_flat_period (người bán 0 đến 2022-08-22) bị loại khỏi chấm điểm; chuỗi chưa ra mắt vẫn được chấm (dự báo 0).
  - Dự báo thiếu ô -> báo lỗi, không tự điền 0.

Dữ liệu và hàm dựng lưới lấy từ repo gốc (scripts/06_forecast.py), không viết lại để khỏi lệch.
"""
import importlib.util
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("VN1_REPO", os.path.dirname(HERE))   # gốc repo (có scripts/06_forecast.py và clean/)
CACHE = os.path.join(HERE, "_cache")

H = 13
CODES = ["smooth", "erratic", "intermittent", "lumpy", "new", "dormant", "no_price", "chua_ra_mat"]
VAL_ORIGINS = [79, 92, 105, 118]
TEST_ORIGINS = [131, 144, 157, 170]
ALL_ORIGINS = VAL_ORIGINS + TEST_ORIGINS
# cột phụ: vn1_new chỉ nhóm new; chua_ra_mat luôn bị dự báo 0 (= 200 điểm) nên gộp vào khac cùng dormant + no_price
EXTRA_GROUPS = {"khac": [5, 6, 7]}


def load_base():
    spec = importlib.util.spec_from_file_location("vn1_base", os.path.join(REPO, "scripts", "06_forecast.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Grid:
    """Lưới chuẩn 15.053 chuỗi x 183 tuần (tuần chưa ra mắt có doanh thu 0)."""

    def __init__(self, ids, weeks, R, Rh, F, start, seller0, groups):
        self.ids, self.weeks, self.R, self.Rh, self.F = ids, weeks, R, Rh, F
        self.start, self.seller0, self.groups = start, seller0, groups
        self.id_index = pd.Index(ids)

    def origin_date(self, o):
        return pd.Timestamp(self.weeks[o])


def load_grid(rebuild=False):
    path = os.path.join(CACHE, "luoi.npz")
    if os.path.exists(path) and not rebuild:
        z = np.load(path, allow_pickle=True)
        groups = {int(o): z[f"g{o}"] for o in ALL_ORIGINS}
        return Grid(z["ids"], pd.DatetimeIndex(z["weeks"]), z["R"], z["Rh"], z["F"], z["start"], z["seller0"], groups)
    base = load_base()
    D, ids, weeks, seller0 = base.load_data()
    groups = {o: base.series_state(o, D)["group"].astype(np.int8) for o in ALL_ORIGINS}
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(path, ids=np.asarray(ids, dtype=object), weeks=weeks.values, R=D["R"], Rh=D["Rh"], F=D["F"], start=D["start"],
                        seller0=seller0, **{f"g{o}": g for o, g in groups.items()})
    return Grid(np.asarray(ids, dtype=object), weeks, D["R"], D["Rh"], D["F"], D["start"], seller0, groups)


# ---------------------------------------------------------------- dự báo mốc
def exists_at(g, o):
    return g.start < o


def naive(g, origins, hist="Rh"):
    """Doanh thu tuần o-1 lặp lại 13 tuần; chuỗi chưa ra mắt = 0. hist='R' dùng doanh thu thô chưa cắt phẳng (chỉ để tái tạo 63,0)."""
    if hist == "R":      # doanh thu thô đã bằng 0 trước tuần bán đầu tiên, không cần mặt nạ "đã ra mắt" (mặt nạ dùng history_start đã cắt phẳng)
        return {o: np.repeat(g.R[:, o - 1][:, None], H, axis=1) for o in origins}
    return {o: np.where(exists_at(g, o)[:, None], np.repeat(g.Rh[:, o - 1][:, None], H, axis=1), 0.0) for o in origins}


def mean13(g, origins):
    out = {}
    for o in origins:
        age = np.where(exists_at(g, o), o - g.start, 0)
        m = g.Rh[:, o - 13:o].sum(axis=1) / np.maximum(np.minimum(13, age), 1)
        out[o] = np.where(exists_at(g, o)[:, None], np.repeat(m[:, None], H, axis=1), 0.0)
    return out


# ---------------------------------------------------------------- chấm điểm
def _periods(g, yhat, origins, mask=None, mask_flat=True):
    rows = []
    for o in origins:
        if o not in yhat:
            raise KeyError(f"thiếu dự báo cho mốc {o}")
        y = np.asarray(yhat[o], dtype=float)
        if y.shape != (len(g.ids), H):
            raise ValueError(f"mốc {o}: kích thước {y.shape}, cần {(len(g.ids), H)}")
        if not np.isfinite(y).all():
            raise ValueError(f"mốc {o}: có NaN hoặc vô cực")
        a = g.R[:, o:o + H]
        valid = np.ones_like(a, dtype=bool) if not mask_flat else ~g.F[:, o:o + H]
        if mask is not None:
            valid = valid & np.asarray(mask(o), dtype=bool)[:, None]
        e = np.where(valid, y - a, 0.0)
        s = np.where(valid, a, 0.0).sum()
        if s <= 0:
            continue
        rows.append((float(np.abs(e).sum() / s), float(e.sum() / s)))
    return rows


def cham(g, yhat, origins, mask=None, mask_flat=True):
    """yhat: dict origin_index -> ma trận (n_chuỗi, 13). Trả về điểm VN1 (trung bình theo kỳ), MAE%, Bias% (giữ dấu), chi tiết kỳ."""
    rows = _periods(g, yhat, origins, mask, mask_flat)
    if not rows:
        return {"vn1": None, "mae": None, "bias": None, "ky": []}
    vn1_k = [100 * (m + abs(b)) for m, b in rows]
    return {"vn1": float(np.mean(vn1_k)), "mae": 100 * float(np.mean([m for m, _ in rows])), "bias": 100 * float(np.mean([b for _, b in rows])),
            "ky": vn1_k}


def cham_theo_nhom(g, yhat, origins):
    """Điểm VN1 cho 8 nhóm thô và nhóm gộp khac (dormant + no_price + chua_ra_mat)."""
    out = {}
    for c, name in enumerate(CODES):
        out[name] = cham(g, yhat, origins, mask=lambda o, c=c: g.groups[o] == c)["vn1"]
    for name, codes in EXTRA_GROUPS.items():
        out[name] = cham(g, yhat, origins, mask=lambda o, codes=codes: np.isin(g.groups[o], codes))["vn1"]
    return out


def cham_nbh0(g, yhat, origins):
    return {"nha_ban_hang_0": cham(g, yhat, origins, mask=lambda o: g.seller0)["vn1"],
            "con_lai": cham(g, yhat, origins, mask=lambda o: ~g.seller0)["vn1"]}


# ---------------------------------------------------------------- vào/ra file dự báo
def to_long(g, yhat, origins):
    """dict -> bảng dài id, origin, week, yhat (định dạng nộp)."""
    frames = []
    for o in origins:
        n = len(g.ids)
        wk = [pd.Timestamp(g.weeks[o]) + pd.Timedelta(days=7 * h) for h in range(H)]
        frames.append(pd.DataFrame({"id": np.repeat(g.ids, H), "origin": pd.Timestamp(g.weeks[o]), "week": np.tile(wk, n),
                                    "yhat": np.asarray(yhat[o], dtype=float).ravel()}))
    return pd.concat(frames, ignore_index=True)


def doc_du_bao(path):
    """Đọc file dự báo, đưa về 4 cột chuẩn. Trả về (bảng, ghi chú lệch định dạng)."""
    df = pd.read_parquet(path)
    note = []
    if "id" not in df.columns and "unique_id" in df.columns:
        df = df.rename(columns={"unique_id": "id"}); note.append("cột unique_id thay cho id")
    if "yhat" not in df.columns and "forecast" in df.columns:
        df = df.rename(columns={"forecast": "yhat"}); note.append("cột forecast thay cho yhat")
    extra = [c for c in df.columns if c not in ("id", "origin", "week", "yhat")]
    if extra:
        note.append("cột thừa: " + ", ".join(extra))
    out = df[["id", "origin", "week", "yhat"]].copy()
    out["origin"] = pd.to_datetime(out["origin"]).astype("datetime64[ns]")
    out["week"] = pd.to_datetime(out["week"]).astype("datetime64[ns]")
    out["yhat"] = out["yhat"].astype(float)
    return out, note, df


def from_long(g, df, origins):
    """Bảng dài -> dict ma trận. Báo lỗi nếu thiếu ô, trùng khóa, id lạ hoặc tuần lệch mốc."""
    need = {"id", "origin", "week", "yhat"}
    if set(df.columns) != need:
        raise ValueError(f"cột phải là {sorted(need)}, đang là {sorted(df.columns)}")
    df = df[df["origin"].isin([pd.Timestamp(g.weeks[o]) for o in origins])]
    if df.duplicated(["id", "origin", "week"]).any():
        raise ValueError("trùng khóa (id, origin, week)")
    pos = g.id_index.get_indexer(df["id"])
    if (pos < 0).any():
        raise ValueError("có id không thuộc 15.053 chuỗi")
    out = {}
    for o in origins:
        sub = df[df["origin"] == pd.Timestamp(g.weeks[o])]
        h = ((sub["week"] - sub["origin"]).dt.days // 7).to_numpy()
        if (((sub["week"] - sub["origin"]).dt.days % 7) != 0).any() or h.min() < 0 or h.max() >= H:
            raise ValueError(f"mốc {o}: week - origin ngoài 0..{H - 1} tuần")
        M = np.full((len(g.ids), H), np.nan)
        M[g.id_index.get_indexer(sub["id"]), h] = sub["yhat"].to_numpy()
        miss = int(np.isnan(M).sum())
        if miss:
            raise ValueError(f"mốc {o}: thiếu {miss} ô dự báo")
        out[o] = M
    return out
