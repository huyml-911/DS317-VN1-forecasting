"""Bootstrap 95% chênh lệch điểm VN1 kiểm tra giữa hàng C và ô ★ tốt nhất.

Dùng:  python bootstrap_hang_c.py <thư mục C> <tiền tố C> <thư mục ★> <tiền tố ★> [số lần] [seed]
Ví dụ: python bootstrap_hang_c.py du_bao_C V2_Tron ../du_bao S1_MoiraiFT 10000 0

Cách làm: lấy mẫu có hoàn lại các CHUỖI (cặp: cả hai ô dùng chung mẫu), giữ nguyên 4 quý của mỗi chuỗi.
Mỗi lần lấy mẫu tính lại điểm VN1 kiểm tra (trung bình 4 quý của MAE% + |Bias%|, như cham_diem.cham)
cho cả hai ô, rồi lấy hiệu (★ - C; dương nghĩa là C tốt hơn). Khoảng tin cậy = phân vị 2,5% và 97,5%.
Chỉ dùng mốc kiểm tra 131-170, chấm một lần, không chỉnh gì theo kết quả.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cham_diem as c

QUY = {131: "2023Q1", 144: "2023Q2", 157: "2023Q3", 170: "2023Q4"}


def doc(g, d, pre):
    y = {}
    for o, q in QUY.items():
        df = pd.read_csv(f"{d}/{pre}_{q}_0.csv", parse_dates=["origin", "week"])
        y.update(c.from_long(g, df, [o]))
    return y


def tong_theo_chuoi(g, y):
    """Mỗi mốc: (|sai số| theo chuỗi, sai số có dấu theo chuỗi, doanh thu thực theo chuỗi), đã áp mặt nạ như bộ chấm."""
    out = []
    for o in QUY:
        a = g.R[:, o:o + c.H]
        valid = ~g.F[:, o:o + c.H]
        e = np.where(valid, np.asarray(y[o], float) - a, 0.0)
        out.append((np.abs(e).sum(1), e.sum(1), np.where(valid, a, 0.0).sum(1)))
    return out


def diem(T, w):
    """T: danh sách theo mốc; w: số lần mỗi chuỗi xuất hiện trong mẫu."""
    k = []
    for ae, se, s in T:
        S = (w * s).sum()
        k.append(100 * ((w * ae).sum() / S + abs((w * se).sum() / S)))
    return float(np.mean(k)), k


def main(dc, pc, ds, ps, B=10000, seed=0):
    g = c.load_grid()
    yc, ys = doc(g, dc, pc), doc(g, ds, ps)
    Tc, Ts = tong_theo_chuoi(g, yc), tong_theo_chuoi(g, ys)
    n = len(g.ids)
    one = np.ones(n)
    # đối chiếu với bộ chấm chung
    for nm, y, T in (("C", yc, Tc), ("★", ys, Ts)):
        ref = c.cham(g, y, list(QUY))["vn1"]
        mine = diem(T, one)[0]
        assert abs(ref - mine) < 1e-9, (nm, ref, mine)
        print(f"{nm}: điểm kiểm tra {mine:.2f} (khớp bộ chấm chung); từng quý {[round(x, 2) for x in diem(T, one)[1]]}")
    d0 = diem(Ts, one)[0] - diem(Tc, one)[0]
    rng = np.random.default_rng(seed)
    d = np.empty(B)
    for b in range(B):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        d[b] = diem(Ts, w)[0] - diem(Tc, w)[0]
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"Chênh lệch ★ - C = {d0:.2f} điểm; KTC 95% [{lo:.2f}; {hi:.2f}] ({B} lần, seed {seed}); "
          f"{'không chứa 0' if lo > 0 or hi < 0 else 'CHỨA 0'}")
    # từng quý, để báo cáo
    for i, q in enumerate(QUY.values()):
        print(f"  {q}: C {diem(Tc, one)[1][i]:.2f}  ★ {diem(Ts, one)[1][i]:.2f}  (★-C {diem(Ts, one)[1][i] - diem(Tc, one)[1][i]:+.2f})")
    return d0, lo, hi


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], a[4], int(a[5]) if len(a) > 5 else 10000, int(a[6]) if len(a) > 6 else 0)
