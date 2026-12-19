"""Dựng tập fine-tune, tập dừng sớm và ngữ cảnh dự báo của Moirai ở một mốc o. Chỉ dùng tuần < o.

Hàng:
  S1  cửa sổ <= 113 tuần cuối trước o (số 0 đầu chuỗi giữ), bỏ khỏi tập fine-tune chuỗi có > 50% tuần bằng 0 trong cửa sổ (T1)
  S2  lịch sử từ tuần 0 (L1), không giới hạn, không lọc (chỉ bỏ chuỗi toàn 0 khỏi tập học vì không mang thông tin)
  V2  lịch sử từ tuần bán đầu của từng chuỗi (L0); chuỗi dài khác nhau
  Ma trận R do du_lieu.py dựng (V2 dùng R_v2, S1/S2 dùng R_p1); first = tuần bán đầu.
Trả về dict:
  train   list (item_id, start_week_idx, values float32)  tập học = bỏ 16 tuần cuối
  val     list (...)                                       tập dừng sớm = cả chuỗi (đủ dài cho cửa sổ)
  ctx     list (row_idx, start_week_idx, values)           ngữ cảnh dự báo (<= 65 tuần cuối) cho chuỗi đã ra mắt
  val_offset, val_context   tham số cho yaml (offset dương cho hàng căn lề; None = dùng offset -16)
  stats   thống kê để kiểm
"""
import numpy as np

H = 13
VAL_LEN = 16          # 16 tuần cuối làm tập dừng sớm
CTX = 65
CAP_S1 = 113
MIN_TRAIN_V2 = 32     # chuỗi V2 ngắn hơn (sau khi bỏ 16 tuần cuối) quá ít để cắt cửa sổ, không đưa vào tập học


def xay(row, o, R, first):
    n_series = R.shape[0]
    ids_pos = np.arange(n_series)
    exist = first < o
    st = {"row": row, "o": o}
    train, val, ctx = [], [], []
    if row in ("S1", "S2"):
        w0 = max(0, o - CAP_S1) if row == "S1" else 0
        W = R[:, w0:o].astype(np.float32)
        n = W.shape[1]
        zr = (W == 0).mean(axis=1)
        if row == "S1":
            keep = zr <= 0.5
            st["n_loc_T1"] = int((~keep).sum())
        else:
            keep = (W != 0).any(axis=1)
            st["n_toan_0"] = int((~keep).sum())
        st["n_tap_hoc"] = int(keep.sum())
        for i in ids_pos[keep]:
            train.append((i, w0, W[i, :n - VAL_LEN]))
            val.append((i, w0, W[i]))
        val_offset, val_context = n - VAL_LEN, min(CTX, n - VAL_LEN)
        for i in ids_pos[exist]:
            c0 = max(w0, o - CTX)
            ctx.append((i, c0, R[i, c0:o].astype(np.float32)))
        st["window"] = (w0, o)
    elif row == "V2":
        val_context = min(CTX, o - VAL_LEN)        # như hàng căn lề: mốc 79 chỉ đủ 63 tuần ngữ cảnh
        for i in ids_pos[exist]:
            v = R[i, first[i]:o].astype(np.float32)
            L = len(v)
            if L - VAL_LEN >= MIN_TRAIN_V2 and (v != 0).any():
                train.append((i, int(first[i]), v[:L - VAL_LEN]))
            if L >= VAL_LEN + val_context and (v != 0).any():     # đủ dài cho cửa sổ dừng sớm với offset -16
                val.append((i, int(first[i]), v))
            c0 = max(int(first[i]), o - CTX)
            ctx.append((i, c0, R[i, c0:o].astype(np.float32)))
        val_offset = None
        st["n_tap_hoc"], st["n_val"] = len(train), len(val)
    else:
        raise ValueError(row)
    st["n_ctx"] = len(ctx)
    return {"train": train, "val": val, "ctx": ctx, "val_offset": val_offset, "val_context": val_context, "stats": st}
