"""Hình và số liệu bổ sung cho báo cáo họ học sâu, đọc kết quả của scripts/10_hoc_sau.py (không chạy lại mô hình).

Chạy:  python scripts/11_bao_cao_hoc_sau.py              (đọc ket_qua/Quyen/)
       python scripts/11_bao_cao_hoc_sau.py --smoke      (đọc ket_qua/Quyen/_smoke/)

Ghi vào cùng thư mục:
  hinh_so_sanh.png       điểm VN1 kiểm tra của mọi mô hình, kèm mô hình cây và naive
  hinh_theo_nhom.png     điểm VN1 theo nhóm kiểu nhu cầu
  hinh_gia.png           có giá và không có giá
  hinh_theo_tam.png      MAE% và Bias% theo tầm dự báo h = 1..13
  so_lieu_bo_sung.json   số liệu theo tầm dự báo, theo mốc
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "ket_qua", "Quyen", "_smoke" if "--smoke" in sys.argv else "")
GROUPS = ["smooth", "erratic", "intermittent", "lumpy", "new"]
BLUE, ORANGE, AQUA, GRAY, PURPLE, INK, MUTED, GRID, SURF = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#7d5bd6", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLOR = {"RNN": BLUE, "CNN": BLUE, "MLP": BLUE, "Transformer": BLUE, "Nền tảng (Transformer)": PURPLE, "Cây / cơ sở": GRAY}
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 10, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 130, "legend.frameon": False})


def label(r):
    return r["nhan"] if r["nhanh"] == "Cây / cơ sở" else f"{r['nhan']} [{r['nhanh'].split(' (')[0]}]"


def main():
    df = pd.read_csv(os.path.join(OUT, "ket_qua.csv"), encoding="utf-8-sig").sort_values("diem_vn1_test").reset_index(drop=True)

    # 1. so sánh chung
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(df) + 1.2))
    v = df["diem_vn1_test"] * 100
    colors = [GRAY if r["nhanh"] == "Cây / cơ sở" else COLOR.get(r["nhanh"], BLUE) for _, r in df.iterrows()]
    bars = ax.barh(range(len(df)), v, color=colors, height=0.68)
    for b, x, (_, r) in zip(bars, v, df.iterrows()):
        ax.text(x + 0.4, b.get_y() + b.get_height() / 2, f"{x:.1f}  (bias {r['bias_pct_test'] * 100:+.1f})", va="center", fontsize=8)
    ax.set_yticks(range(len(df)), [label(r) for _, r in df.iterrows()], fontsize=9); ax.invert_yaxis()
    ax.set_xlim(0, v.max() * 1.25); ax.set_xlabel("điểm VN1 = MAE% + |Bias%|, trung bình 4 kỳ kiểm tra 2023 (thấp hơn là tốt hơn)")
    ax.set_title("Họ học sâu so với mô hình cây và naive")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "hinh_so_sanh.png")); plt.close(fig)

    # 2. theo nhóm: mô hình học sâu huấn luyện tốt nhất (theo xác thực), Chronos-2 tốt nhất, cây
    dl = df[df["nhanh"].isin(["RNN", "CNN", "MLP", "Transformer"]) & (df["bien_gia"] == "không")]
    best = dl.loc[dl["diem_vn1_val"].idxmin()]
    fm = df[df["nhanh"].str.startswith("Nền tảng")]
    trio = [(best, BLUE)] + ([(fm.loc[fm["diem_vn1_val"].idxmin()], PURPLE)] if len(fm) else [])
    trio += [(r, c) for k, c in (("v2_mo_hinh_trung_binh", GRAY), ("naive", "#c9c8c3")) for _, r in df[df["mo_hinh"] == k].iterrows()]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(GROUPS))
    wdt = 0.8 / len(trio)
    for j, (r, c) in enumerate(trio):
        vals = [r[f"diem_vn1_{g}"] * 100 for g in GROUPS]
        bs = ax.bar(x + (j - (len(trio) - 1) / 2) * wdt, vals, width=wdt * 0.92, color=c, label=r["nhan"])
        for b, val in zip(bs, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + 1, f"{val:.0f}", ha="center", fontsize=7)
    top = max(r[f"diem_vn1_{g}"] for r, _ in trio for g in GROUPS) * 100
    ax.set_ylim(0, top * 1.22)
    ax.set_xticks(x, GROUPS); ax.set_ylabel("điểm VN1"); ax.legend(fontsize=8, ncol=len(trio), loc="upper left")
    ax.set_title("Điểm VN1 theo nhóm kiểu nhu cầu (4 kỳ kiểm tra)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "hinh_theo_nhom.png")); plt.close(fig)

    # 3. có giá / không giá
    pairs = [(a, a + "_gia") for a in df["mo_hinh"] if a + "_gia" in set(df["mo_hinh"])]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for j, (a, b) in enumerate(pairs):
        ra, rb = df[df["mo_hinh"] == a].iloc[0], df[df["mo_hinh"] == b].iloc[0]
        for k, (r, c, t) in enumerate(((ra, GRAY, "không giá"), (rb, AQUA, "có giá"))):
            val = r["diem_vn1_test"] * 100
            ax.bar(j + (k - 0.5) * 0.36, val, width=0.34, color=c, label=t if j == 0 else None)
            ax.text(j + (k - 0.5) * 0.36, val + 0.5, f"{val:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(pairs)), [df[df["mo_hinh"] == a].iloc[0]["nhan"].split(" (")[0] for a, _ in pairs])
    ax.set_ylim(0, df[df["mo_hinh"].isin([m for p in pairs for m in p])]["diem_vn1_test"].max() * 100 * 1.3)
    ax.set_ylabel("điểm VN1 kiểm tra"); ax.legend(fontsize=8, ncol=2, loc="upper left"); ax.set_title("Thêm giá làm biến phụ quá khứ")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "hinh_gia.png")); plt.close(fig)

    # 4. theo tầm dự báo (từ dự báo chi tiết, 4 mốc kiểm tra)
    extra = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    show = [m for m in (best["mo_hinh"], trio[1][0]["mo_hinh"] if len(trio) > 1 and trio[1][1] == PURPLE else None) if m]
    for m, c in zip(show, (BLUE, PURPLE)):
        d = pd.read_parquet(os.path.join(OUT, f"du_bao_{m}.parquet"))
        d = d[(d["tap"] == "test") & d["valid"]]
        d["err"] = d["forecast"] - d["actual"]
        by = d.groupby("h").apply(lambda g: pd.Series({"mae": g["err"].abs().sum() / g["actual"].sum(), "bias": g["err"].sum() / g["actual"].sum()}))
        extra[m] = {"theo_tam": by.round(4).to_dict(orient="index")}
        axes[0].plot(by.index, by["mae"] * 100, marker="o", color=c, label=m)
        axes[1].plot(by.index, by["bias"] * 100, marker="o", color=c, label=m)
    axes[0].set_title("MAE% theo tầm dự báo"); axes[1].set_title("Bias% theo tầm dự báo"); axes[1].axhline(0, color=MUTED, lw=1)
    for ax in axes:
        ax.set_xlabel("h (tuần sau mốc)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "hinh_theo_tam.png")); plt.close(fig)
    json.dump(extra, open(os.path.join(OUT, "so_lieu_bo_sung.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("đã ghi hình vào", OUT)


if __name__ == "__main__":
    main()
