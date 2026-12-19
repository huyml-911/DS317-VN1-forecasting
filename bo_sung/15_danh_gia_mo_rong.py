"""Đánh giá mở rộng của bản cải tiến trên 4 kỳ kiểm tra 2023, bổ sung cho scripts/09_phan_tich_sai_so.py.

  1. Bảng độ đo đầy đủ theo từng quý: MAE, RMSE (đơn vị doanh thu), MAE%, Bias%, điểm VN1, MASE (mô hình và naive).
  2. Quy đổi sai số ra tiền ở cấp ra quyết định (nhà bán hàng x quý) và cấp chuỗi x quý: phần dự báo thiếu, phần dự báo dư.
     Chi phí = c_thiếu x thiếu + c_dư x dư; nhóm tự chọn c_thiếu, c_dư.
  3. Phần dư: phân vị của sai số tương đối tổng quý theo chuỗi, theo nhóm.
  4. Rò rỉ điền giá ngược: điểm VN1 khi bỏ các chuỗi dính giá tương lai (từ bo_sung/11).

Cần 06, 07 và bo_sung/11 đã chạy. Đầu ra: reports/bo_sung/danh_gia_mo_rong.json, do_do_theo_quy.csv, quy_doi_tien.csv,
fig_quy_doi_tien.png
"""
import importlib.util
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "bo_sung")
_spec = importlib.util.spec_from_file_location("forecast_base", os.path.join(ROOT, "scripts", "06_forecast.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
BLUE, ORANGE, INK, MUTED, GRID, SURF = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def metrics(d, fc="fc"):
    e = d[fc] - d["actual"]
    a = d["actual"].sum()
    return {"mae": float(e.abs().mean()), "rmse": float(np.sqrt((e ** 2).mean())), "mae_pct": float(e.abs().sum() / a * 100),
            "bias_pct": float(e.sum() / a * 100), "doanh_thu_thuc": float(a)}


def main():
    os.makedirs(OUT, exist_ok=True)
    D, ids, weeks, seller0 = base.load_data()
    df = pd.read_parquet(os.path.join(ROOT, "reports", "forecast_v2", "forecasts_test_v2.parquet")).rename(columns={"forecast": "fc"})
    v1 = pd.read_parquet(os.path.join(ROOT, "reports", "forecast", "forecasts_test.parquet"), columns=["unique_id", "origin", "week", "naive"])
    df = df.merge(v1, on=["unique_id", "origin", "week"], validate="one_to_one")
    meta = pd.read_parquet(os.path.join(ROOT, "clean", "vn1_long.parquet"), columns=["unique_id", "client"]).drop_duplicates("unique_id")
    df = df.merge(meta, on="unique_id", how="left")
    df["quy"] = df["origin"].dt.strftime("%Y-%m-%d")

    # MASE: MAE 13 tuần chia cho trung bình |chênh lệch tuần liền nhau| trong lịch sử trước mốc
    pos = {u: i for i, u in enumerate(ids)}
    scales = []
    for o_date in sorted(df["origin"].unique()):
        o = int(np.searchsorted(weeks.values, o_date))
        t = np.arange(1, o)
        m = (t[None, :] >= D["start"][:, None] + 1)
        dif = np.abs(D["Rh"][:, 1:o] - D["Rh"][:, :o - 1])
        sc = np.where(m.sum(axis=1) > 0, (dif * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1), np.nan)
        scales.append(pd.DataFrame({"unique_id": ids, "origin": o_date, "scale": sc}))
    blk = df.groupby(["unique_id", "origin", "quy", "group", "client"], as_index=False).agg(
        fc=("fc", "sum"), naive=("naive", "sum"), actual=("actual", "sum"))
    ae = df.assign(ae_fc=(df["fc"] - df["actual"]).abs(), ae_nv=(df["naive"] - df["actual"]).abs()).groupby(["unique_id", "origin"], as_index=False)[["ae_fc", "ae_nv"]].mean()
    blk = blk.merge(ae, on=["unique_id", "origin"]).merge(pd.concat(scales), on=["unique_id", "origin"])
    ok = blk["scale"] > 0
    blk.loc[ok, "mase_fc"] = blk.loc[ok, "ae_fc"] / blk.loc[ok, "scale"]
    blk.loc[ok, "mase_nv"] = blk.loc[ok, "ae_nv"] / blk.loc[ok, "scale"]

    rows = []
    for q, d in list(df.groupby("quy")) + [("4 quý", df)]:
        b = blk[blk["quy"] == q] if q != "4 quý" else blk
        bo = b[b["scale"] > 0]
        w = bo["actual"] / bo["actual"].sum()
        r = {"quy": q, **metrics(d), "mase_trung_vi": float(bo["mase_fc"].median()), "mase_trong_so_doanh_thu": float((bo["mase_fc"] * w).sum()),
             "mase_naive_trung_vi": float(bo["mase_nv"].median()), "mase_naive_trong_so_doanh_thu": float((bo["mase_nv"] * w).sum())}
        rows.append(r)
    t = pd.DataFrame(rows)
    per_q = t[t["quy"] != "4 quý"]
    t.loc[t["quy"] == "4 quý", "diem_vn1"] = float((per_q["mae_pct"] + per_q["bias_pct"].abs()).mean())
    t.loc[t["quy"] != "4 quý", "diem_vn1"] = per_q["mae_pct"] + per_q["bias_pct"].abs()
    t.to_csv(os.path.join(OUT, "do_do_theo_quy.csv"), index=False, encoding="utf-8-sig")

    # Quy đổi ra tiền: cấp nhà bán hàng x quý và cấp chuỗi x quý
    money = []
    for level, keys in (("nhà bán hàng x quý", ["client", "quy"]), ("chuỗi x quý", ["unique_id", "quy"]), ("chuỗi x tuần", ["unique_id", "quy", "week"])):
        g = df.groupby(keys, as_index=False)[["fc", "actual"]].sum()
        g["thieu"] = (g["actual"] - g["fc"]).clip(lower=0)
        g["du"] = (g["fc"] - g["actual"]).clip(lower=0)
        for q, d in list(g.groupby("quy")) + [("4 quý", g)]:
            a = d["actual"].sum()
            money.append({"cap": level, "quy": q, "doanh_thu_thuc": float(a), "du_bao_thieu": float(d["thieu"].sum()), "du_bao_du": float(d["du"].sum()),
                          "thieu_pct": float(d["thieu"].sum() / a * 100), "du_pct": float(d["du"].sum() / a * 100)})
    m = pd.DataFrame(money)
    m.to_csv(os.path.join(OUT, "quy_doi_tien.csv"), index=False, encoding="utf-8-sig")

    # Phần dư: sai số tương đối của tổng quý theo chuỗi
    pb = blk[blk["actual"] > 0].copy()
    pb["rel"] = (pb["fc"] - pb["actual"]) / pb["actual"]
    resid = {"tat_ca": {f"p{int(p * 100)}": float(pb["rel"].quantile(p)) for p in (0.1, 0.25, 0.5, 0.75, 0.9)}}
    for g, d in pb.groupby("group"):
        resid[g] = {f"p{int(p * 100)}": float(d["rel"].quantile(p)) for p in (0.1, 0.5, 0.9)}

    # Rò rỉ điền giá ngược: bỏ các chuỗi dính giá tương lai tại từng mốc
    leak = json.load(open(os.path.join(OUT, "dien_gia_nguoc.json"), encoding="utf-8"))["chuoi_dinh_o_moc_kiem_tra"]
    bad = pd.DataFrame([(pd.Timestamp(k), u) for k, us in leak.items() for u in us], columns=["origin", "unique_id"]).assign(bad=True)
    dl = df.merge(bad, on=["origin", "unique_id"], how="left")
    dl["bad"] = dl["bad"].fillna(False).astype(bool)
    vn = lambda d: float(np.mean([(x["fc"] - x["actual"]).abs().sum() / x["actual"].sum() + abs((x["fc"] - x["actual"]).sum() / x["actual"].sum())
                                  for _, x in d.groupby("quy")]) * 100)
    leak_test = {"diem_vn1_tat_ca": vn(dl), "diem_vn1_bo_chuoi_dinh": vn(dl[~dl["bad"]]), "so_o_bo": int(dl["bad"].sum()),
                 "pct_doanh_thu_bo": float(dl.loc[dl["bad"], "actual"].sum() / dl["actual"].sum() * 100)}

    out = {"do_do": t.to_dict("records"), "quy_doi_tien": m.to_dict("records"), "phan_du_sai_so_tuong_doi_tong_quy": resid,
           "ro_ri_dien_gia_nguoc": leak_test}
    json.dump(out, open(os.path.join(OUT, "danh_gia_mo_rong.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 10, "text.color": INK,
                         "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 130, "legend.frameon": False})
    s = m[(m["cap"] == "nhà bán hàng x quý") & (m["quy"] != "4 quý")]
    x = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    b1 = ax.bar(x - 0.2, s["thieu_pct"], width=0.38, color=BLUE, label="Dự báo thiếu")
    b2 = ax.bar(x + 0.2, s["du_pct"], width=0.38, color=ORANGE, label="Dự báo dư")
    for bars in (b1, b2):
        for bb in bars:
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.2, f"{bb.get_height():.1f}".replace(".", ","), ha="center", fontsize=8)
    ax.set_xticks(x, [f"quý bắt đầu {pd.Timestamp(q).strftime('%d/%m/%Y')}" for q in s["quy"]], fontsize=8)
    ax.set_ylabel("% doanh thu thực tế của quý")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    ax.set_title("Lệch tổng quý ở cấp nhà bán hàng, tách phần thiếu và phần dư")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_quy_doi_tien.png")); plt.close(fig)
    print(t.round(3).to_string(index=False))
    print(m[m["quy"] == "4 quý"].round(2).to_string(index=False))
    print(json.dumps({"phan_du": resid["tat_ca"], "ro_ri": leak_test}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
