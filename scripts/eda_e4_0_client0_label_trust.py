"""E4.0 Client 0 label-trust check (read-only EDA).

Run from the project root with Git Bash:  python scripts/eda_e4_0_client0_label_trust.py
Only weeks with index <= 130 (2023-01-02) are loaded, so no holdout label is ever read.
Thresholds are pre-registered in reports/2026-11-29_e4_0_client0_label_trust.md section 0.
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
LONG = ROOT / "clean" / "vn1_long.parquet"
ORIGIN_DIR = ROOT / "kaggle_final_baseline" / "pulled" / "baseline_tron_nhom" / "du_bao"
OUT_JSON = ROOT / "reports" / "2026-11-29_e4_0_client0_label_trust.json"

# Pre-registered constants
WEEK0 = pd.Timestamp("2020-07-06")
LAST_WEEK = 130            # last selection target week, hard data cutoff
ARTIFACT_SHARE = 0.5       # repository flat rule: share of positive cells that are multiples of 7
MIN_CELLS = 50             # minimum selling series for the weekly share to count
CLEAN_MAX_SHARE = 0.35     # T1: clean weeks must stay below this share
K_CONFIRM = 8              # clean weeks needed to confirm the flat period ended
MIN_HISTORY = 26           # repository MIN_TRAIN_WEEKS
HORIZON = 13
MIN_FIT = 8                # minimum trusted fit origins
T2A_BAND = (0.75, 1.25)
T2B_BAND = (0.80, 1.25)
T3_MAX = 0.10
T4_MAX = 0.10
T5_MAX = 0.10
SLICES = {"kho 3": ("warehouse", 3), "sản phẩm 1154": ("product", 1154)}


def widx(ts):
    """Week index counted from 2020-07-06."""
    return ((ts - WEEK0).dt.days // 7).astype(int)


def mult7_share(frame):
    """Weekly share of positive-sale cells that are exact multiples of 7, with selling-series counts."""
    pos = frame[frame.sales > 0].assign(m7=lambda x: (x.sales % 7 == 0))
    g = pos.groupby("w")
    return g.m7.mean().rename("share"), g.size().rename("n")


def partitions(origins):
    return {
        "chọn (29)": [o for o in origins if o <= 118],
        "xác thực cũ (4)": [o for o in (79, 92, 105, 118) if o in origins],
        "đệm (6)": [o for o in origins if 120 <= o <= 130],
        "xác nhận (22)": [o for o in origins if o >= 131],
        "kiểm tra cũ (4)": [o for o in (131, 144, 157, 170) if o in origins],
    }


def verdict(ok):
    return "ĐẠT" if ok else "KHÔNG ĐẠT"


def main():
    # Load only weeks <= LAST_WEEK; holdout weeks are never read.
    cutoff = WEEK0 + pd.Timedelta(days=7 * LAST_WEEK)
    cols = ["client", "warehouse", "product", "unique_id", "week", "sales", "revenue", "first_sale_week"]
    df = pd.read_parquet(LONG, columns=cols, filters=[("week", "<=", cutoff)])
    df["w"] = widx(df.week)
    df["fw"] = widx(df.first_sale_week)
    assert df.w.max() == LAST_WEEK
    c0 = df[df.client == 0]
    oth = df[df.client != 0]

    print("=" * 78)
    print("E4.0 KIỂM TRA ĐỘ TIN CẬY NHÃN CLIENT 0 (chỉ đọc, tuần <= 130)")
    print("=" * 78)
    print("\nĐƠN VỊ DỮ LIỆU")
    print("- File nguồn raw/Phase 0 - Sales.csv: mỗi dòng là một chuỗi client x warehouse x product; "
          "cột Client, Warehouse, Product (int64) và 173 cột tuần (float64, số lượng bán).")
    print("- Bảng dài clean/vn1_long.parquet: mỗi dòng là một chuỗi-tuần "
          "(client, warehouse, product, unique_id, week, sales, revenue, is_flat_period, ...).")
    one = c0[c0.w == 0].iloc[0]
    two = c0[(c0.unique_id == one.unique_id) & (c0.w == 120)].iloc[0]
    for lab, r in (("tuần 0, giai đoạn phẳng", one), ("tuần 120, giai đoạn tin cậy", two)):
        print(f"  Ví dụ thật ({lab}): unique_id={r.unique_id}, client={r.client}, warehouse={r.warehouse}, "
              f"product={r['product']}, week={r.week.date()}, sales={r.sales}, revenue={r.revenue:.2f}")

    # T1 flat boundary
    share0, n0 = mult7_share(c0)
    share_o, n_o = mult7_share(oth)
    art = share0[(n0 >= MIN_CELLS) & (share0 >= ARTIFACT_SHARE)].index.values
    B = int(art.max()) + 1
    contiguous = bool(set(art) == set(range(int(art.min()), int(art.max()) + 1)) and art.min() == 0)
    clean_weeks = list(range(B, LAST_WEEK + 1))
    clean_max = float(share0.reindex(clean_weeks).max())
    t1 = bool(contiguous and len(clean_weeks) >= K_CONFIRM and clean_max < CLEAN_MAX_SHARE)
    oth_art = int(((share_o >= ARTIFACT_SHARE) & (n_o >= MIN_CELLS)).sum())
    print("\nT1. RANH GIỚI GIAI ĐOẠN PHẲNG")
    print(f"- Tuần nhiễm (>= 50% ô bán là bội số của 7): {len(art)} tuần, từ {art.min()} đến {art.max()}, liên tục từ tuần 0: {contiguous}.")
    print(f"- Tuần sạch đầu tiên B = {B} ({(WEEK0 + pd.Timedelta(days=7 * B)).date()}); số tuần sạch quan sát được: {len(clean_weeks)}.")
    print(f"- Tỷ lệ bội số của 7 lớn nhất trong tuần sạch: {clean_max:.3f} (ngưỡng < {CLEAN_MAX_SHARE}).")
    print(f"- Tỷ lệ trung bình: tuần phẳng {share0.loc[art].mean():.3f}, tuần sạch {share0.reindex(clean_weeks).mean():.3f}.")
    print(f"- Đối chứng 45 client khác: {oth_art} tuần nhiễm; tỷ lệ lớn nhất {share_o.max():.3f}.")
    print(f"- Kết quả T1: {verdict(t1)}")

    rev = c0.groupby("w").revenue.sum()
    zero = c0.assign(z=(c0.sales == 0)).groupby("w").z.mean()

    # T2a boundary continuity (informational) and T2b stability inside trusted weeks
    pre = rev.loc[B - 8:B - 1].mean()
    post = rev.loc[B:B + 7].mean()
    r_a = float(post / pre)
    mid = B + (LAST_WEEK - B + 1) // 2
    h1, h2 = list(range(B, mid)), list(range(mid, LAST_WEEK + 1))
    r_b = float(rev.loc[h1].mean() / rev.loc[h2].mean())
    t2b = T2B_BAND[0] <= r_b <= T2B_BAND[1]
    print("\nT2. LIÊN TỤC DOANH THU")
    print(f"- T2a (thông tin): doanh thu tuần TB {B}-{B + 7} / {B - 8}-{B - 1} = {post:,.0f} / {pre:,.0f} = {r_a:.3f} "
          f"({'trong' if T2A_BAND[0] <= r_a <= T2A_BAND[1] else 'ngoài'} dải {T2A_BAND}).")
    print(f"- T2b: nửa đầu ({h1[0]}-{h1[-1]}) / nửa sau ({h2[0]}-{h2[-1]}) giai đoạn tin cậy = {r_b:.3f} "
          f"(dải {T2B_BAND}). Kết quả: {verdict(t2b)}")

    # T3 zero-filled history
    z1, z2 = float(zero.loc[h1].mean()), float(zero.loc[h2].mean())
    t3 = abs(z1 - z2) <= T3_MAX
    print("\nT3. LỊCH SỬ ĐIỀN SỐ 0")
    print(f"- Tỷ lệ ô bán 0: giai đoạn phẳng {zero.loc[:B - 1].mean():.3f}; tin cậy nửa đầu {z1:.3f}, nửa sau {z2:.3f}; "
          f"chênh {abs(z1 - z2):.3f} (ngưỡng {T3_MAX}). Kết quả: {verdict(t3)}")

    # T4 sudden start of real sales
    ser = c0.groupby("unique_id").fw.first()
    started = int(((ser >= B) & (ser <= B + 3)).sum())
    active = int((ser <= B + 3).sum())
    t4v = started / active
    t4 = t4v <= T4_MAX
    print("\nT4. BẮT ĐẦU BÁN THẬT ĐỘT NGỘT")
    print(f"- Chuỗi có lần bán đầu tiên trong tuần {B}-{B + 3}: {started} / {active} chuỗi đang hoạt động = {t4v:.3%} "
          f"(ngưỡng {T4_MAX:.0%}). Kết quả: {verdict(t4)}")
    print(f"- Chuỗi mới theo tuần trong giai đoạn tin cậy: tối đa {int(ser[ser >= B].value_counts().max())} chuỗi/tuần.")

    # T5 warehouse 3 and product 1154
    t5_all = True
    print("\nT5. KHO 3 VÀ SẢN PHẨM 1154")
    for name, (col, val) in SLICES.items():
        sl = c0[c0[col] == val]
        srev = sl.groupby("w").revenue.sum().reindex(range(B, LAST_WEEK + 1), fill_value=0)
        sh = srev / rev.loc[B:LAST_WEEK]
        d = float(abs(sh.loc[h1].mean() - sh.loc[h2].mean()))
        m7, mn = mult7_share(sl[sl.w >= B])
        m7v = float((m7 * mn).sum() / mn.sum())
        ok = d <= T5_MAX and m7v < CLEAN_MAX_SHARE
        t5_all &= ok
        pre_sh = sl.groupby("w").revenue.sum().reindex(range(B - 8, B), fill_value=0).sum() / rev.loc[B - 8:B - 1].sum()
        print(f"- {name}: tỷ trọng doanh thu nửa đầu {sh.loc[h1].mean():.3f}, nửa sau {sh.loc[h2].mean():.3f}, chênh {d:.3f}; "
              f"tỷ lệ bội số của 7 trong tuần tin cậy {m7v:.3f}. {verdict(ok)}")
        print(f"  (thông tin) tỷ trọng doanh thu 8 tuần trước ranh giới: {pre_sh:.3f}")

    trust = bool(t1 and t2b and t3 and t4 and t5_all)
    print(f"\nKẾT LUẬN ĐỘ TIN CẬY (T1, T2b, T3, T4, T5 cùng đạt): {'XÁC NHẬN' if trust else 'KHÔNG XÁC NHẬN'}")

    # T6 origin coverage (origin numbers only, taken from file names)
    origins = sorted(int(re.search(r"o(\d+)\.npz", f.name).group(1)) for f in ORIGIN_DIR.glob("o*.npz"))
    parts = partitions(origins)
    defs = {"L_hind (o>=B)": lambda o: o >= B,
            "L_real (o>=B+8)": lambda o: o >= B + K_CONFIRM,
            "P (o>=B+26)": lambda o: o >= B + MIN_HISTORY}
    print(f"\nT6. SỐ MỐC TIN CẬY THEO TẬP (tổng số mốc: {len(origins)}; B = {B})")
    cover = {}
    print(f"{'Tập':18s}{'số mốc':>8s}" + "".join(f"{d:>18s}" for d in defs))
    for pn, pl in parts.items():
        row = {d: sum(f(o) for o in pl) for d, f in defs.items()}
        cover[pn] = {"n": len(pl), **row}
        print(f"{pn:18s}{len(pl):>8d}" + "".join(f"{row[d]:>18d}" for d in defs))
    partial = [o for o in origins if o < B <= o + HORIZON - 1]
    print(f"- Mốc có cửa sổ 13 tuần cắt ngang ranh giới (nhãn lẫn tuần phẳng): {partial}")

    print("\nCỔNG E4.1 THEO GIAO THỨC CHUẨN (fit trên tập chọn, chấm kiểm tra cũ và xác nhận)")
    gate = {}
    for d in defs:
        n = cover["chọn (29)"][d]
        gate[d] = {"selection_trusted_fit_origins": n, "pass": bool(trust and n >= MIN_FIT)}
        print(f"- {d}: {n} mốc tin cậy trong tập chọn (cần >= {MIN_FIT}) -> {'ĐẠT' if gate[d]['pass'] else 'BỊ CHẶN'}")

    print("\nPHƯƠNG ÁN THAY THẾ: WALK-FORWARD (mốc fit p cần p + 13 <= o, tối thiểu 8 mốc fit)")
    wf = {}
    for d, f in defs.items():
        fits = [p for p in origins if f(p)]
        first_eval = next((o for o in origins if sum(1 for p in fits if p + HORIZON <= o) >= MIN_FIT), None)
        evc = [o for o in origins if first_eval is not None and o >= max(first_eval, 131)]
        old_test = [o for o in evc if o in (131, 144, 157, 170)]
        wf[d] = {"first_eval_origin": first_eval, "eval_origins_confirmation": len(evc),
                 "eval_origins_old_test": len(old_test), "eval_origin_list": evc}
        print(f"- {d}: mốc chấm đầu tiên {first_eval}; số mốc chấm {len(evc)} (xác nhận), trong đó kiểm tra cũ {len(old_test)}")
    # Origins >= 131 whose matured fit origins (p >= B, p + 13 <= o) all lie in selection: no holdout label in the fit
    clean_eval = [o for o in origins if o >= 131 and
                  max([p for p in origins if B <= p and p + HORIZON <= o] + [-1]) <= 118]
    print(f"- Mốc >= 131 mà mọi mốc fit (p >= B, đã trưởng thành) đều thuộc tập chọn: {clean_eval} "
          f"(số mốc fit tối đa {len([p for p in origins if B <= p <= 118])}).")

    res = {"B": B, "B_date": str((WEEK0 + pd.Timedelta(days=7 * B)).date()),
           "artifact_weeks": [int(art.min()), int(art.max())],
           "tests": {"T1": t1, "T2a_ratio": r_a, "T2b_ratio": r_b, "T2b": bool(t2b), "T3_diff": abs(z1 - z2),
                     "T3": bool(t3), "T4_share": t4v, "T4": bool(t4), "T5": bool(t5_all)},
           "trust_confirmed": trust, "coverage": cover, "partial_window_origins": partial,
           "gate": gate, "walk_forward": wf}
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã ghi {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
