"""Phân rã xu hướng – mùa vụ (STL, chu kỳ 52 tuần, cửa sổ mùa vụ 51) và tự tương quan (ACF) của doanh thu tuần.

Phân tích ở cấp tổng (toàn bộ, nhà bán hàng 0, các nhà còn lại, 4 nhóm kiểu nhu cầu xếp tại mốc 2023-10-09)
và ở cấp từng chuỗi (chuỗi có >= 156 tuần lịch sử), để so mùa vụ ở cấp tổng với mùa vụ ở cấp chuỗi.

Đầu ra (reports/bo_sung/): phan_ra_acf.json, phan_ra_acf.csv, fig_phan_ra_tong.png, fig_acf.png
Chạy: python bo_sung/13_phan_ra_acf.py   (trong thư mục VN1/huy-forecasting/; cần statsmodels)
"""
import importlib.util
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "bo_sung")
_spec = importlib.util.spec_from_file_location("forecast_base", os.path.join(ROOT, "scripts", "06_forecast.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
BLUE, ORANGE, INK, MUTED, GRID, SURF = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
LAGS = (1, 4, 13, 26, 52)


def strengths(y):
    """Độ mạnh xu hướng và mùa vụ theo Hyndman & Athanasopoulos (FPP3, mục 4.3), trong [0, 1]."""
    r = STL(y, period=52, seasonal=51, robust=False).fit()   # chỉ có 3,5 năm: mùa vụ gần như cố định giữa các năm
    var_r = np.var(r.resid)
    ft = max(0.0, 1 - var_r / np.var(r.trend + r.resid))
    fs = max(0.0, 1 - var_r / np.var(r.seasonal + r.resid))
    return r, ft, fs


def series_acf(X, nlags):
    """ACF của từng hàng trong ma trận (chuỗi x tuần), tính bằng FFT."""
    Xc = X - X.mean(axis=1, keepdims=True)
    T = X.shape[1]
    f = np.fft.rfft(Xc, n=2 * T, axis=1)
    ac = np.fft.irfft(f * np.conj(f), axis=1)[:, :nlags + 1]
    return ac / ac[:, :1]


def main():
    os.makedirs(OUT, exist_ok=True)
    D, ids, weeks, seller0 = base.load_data()
    R, Rh = D["R"], D["Rh"]
    g = base.series_state(170, D)["group"]
    sets = {"Toàn bộ": np.ones(len(ids), bool), "Nhà bán hàng 0": seller0, "45 nhà còn lại": ~seller0}
    sets.update({f"Nhóm {base.GROUPS[c]}": g == c for c in range(4)})
    rows, fits = [], {}
    for name, m in sets.items():
        y = pd.Series(R[m].sum(axis=0), index=weeks)
        fit, ft, fs = strengths(y)
        a = acf(y, nlags=60, fft=True)
        fits[name] = (y, fit, a)
        rows.append({"chuoi_tong": name, "so_chuoi": int(m.sum()), "do_manh_xu_huong": round(ft, 3), "do_manh_mua_vu": round(fs, 3),
                     **{f"acf_lag{k}": round(float(a[k]), 3) for k in LAGS}})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "phan_ra_acf.csv"), index=False, encoding="utf-8-sig")

    age_end = R.shape[1] - D["start"]
    long_ok = (age_end >= 156) & (Rh[:, -156:].std(axis=1) > 0)
    sa = series_acf(Rh[long_ok][:, -156:], 60)
    bound = 1.96 / np.sqrt(156)
    lvl = {f"lag{k}": {"trung_vi": float(np.median(sa[:, k])), "pct_chuoi_vuot_nguong": float((sa[:, k] > bound).mean() * 100)} for k in LAGS}
    out = {"cap_tong": rows, "cap_chuoi": {"so_chuoi": int(long_ok.sum()), "so_tuan": 156, "nguong_y_nghia": bound, "theo_do_tre": lvl}}
    json.dump(out, open(os.path.join(OUT, "phan_ra_acf.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 10, "text.color": INK,
                         "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 130, "legend.frameon": False})
    y, fit, a = fits["Toàn bộ"]
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 6.6), sharex=True)
    axes[0].plot(y.index, y / 1e6, color=BLUE, lw=1.6, label="Doanh thu tuần")
    axes[0].plot(y.index, fit.trend / 1e6, color=ORANGE, lw=2, label="Xu hướng")
    axes[0].legend(loc="upper left", ncol=2, fontsize=9)
    axes[0].set_title(f"Doanh thu tuần toàn bộ và xu hướng, triệu (độ mạnh xu hướng {t.iloc[0]['do_manh_xu_huong']:.2f})".replace(".", ","))
    axes[1].plot(y.index, fit.seasonal / 1e6, color=BLUE, lw=1.6)
    axes[1].set_title(f"Thành phần mùa vụ, chu kỳ 52 tuần (độ mạnh {t.iloc[0]['do_manh_mua_vu']:.2f})".replace('.', ','))
    axes[2].plot(y.index, fit.resid / 1e6, color=BLUE, lw=1.2)
    axes[2].axhline(0, color=MUTED, lw=1)
    axes[2].set_title("Phần còn lại")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_phan_ra_tong.png")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    lags = np.arange(1, 61)
    ax.axhspan(-bound, bound, color=GRID, alpha=0.6, lw=0)
    ax.plot(lags, a[1:], color=BLUE, lw=2, label="Doanh thu tổng")
    ax.plot(lags, np.median(sa[:, 1:], axis=0), color=ORANGE, lw=2, label=f"Trung vị {long_ok.sum():,} chuỗi".replace(",", "."))
    ax.axhline(0, color=MUTED, lw=1)
    for k in (13, 26, 52):
        ax.axvline(k, color=GRID, lw=1, ls="--")
    ax.set_xlabel("độ trễ (tuần)"); ax.set_ylabel("tự tương quan")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Tự tương quan theo độ trễ: cấp tổng so với cấp từng chuỗi (dải xám: không có ý nghĩa)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_acf.png")); plt.close(fig)
    print(t.to_string(index=False))
    print(json.dumps(out["cap_chuoi"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
