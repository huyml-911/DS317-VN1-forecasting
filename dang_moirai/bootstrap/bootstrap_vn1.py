"""Khoảng tin cậy 95% (bootstrap) cho chênh lệch điểm VN1 giữa hệ của nhóm và các ô ★.

Đầu vào: MỘT file .csv hoặc .parquet, mỗi dòng là một chuỗi × một tuần dự báo × một mốc, có các cột
  unique_id   mã chuỗi (Client-Warehouse-Product)
  moc         mốc kiểm tra: 131, 144, 157, 170 (hoặc 2023Q1 ... 2023Q4)
  y           doanh thu thực tế gốc của tuần đó
  C, S1, S2   dự báo doanh thu của từng hệ (tên cột khai báo ở --he)

Chạy:
  python bootstrap_vn1.py ghep_du_bao.parquet --he C S1 S2 --so C:S1 C:S2

Cách tính: điểm VN1 của một quý = MAE% + |Bias%| (tổng trên mọi chuỗi, chia tổng doanh thu thực tế);
điểm của một hệ = trung bình 4 quý. Mỗi lần bootstrap lấy mẫu có hoàn lại toàn bộ chuỗi, dùng CÙNG một mẫu
cho mọi hệ và cả 4 quý, tính lại điểm rồi lấy chênh lệch. Khoảng tin cậy 95% = phân vị 2,5% và 97,5%.
"""
import argparse
import json

import numpy as np
import pandas as pd


def doc(path):
    return pd.read_parquet(path) if path.endswith('.parquet') else pd.read_csv(path)


def tong_theo_chuoi(df, he, ids, mocs):
    """Trả về 3 ma trận (số chuỗi × số mốc): tổng |sai số|, tổng sai số, tổng doanh thu thực tế."""
    e = df[he].to_numpy(float) - df['y'].to_numpy(float)
    g = pd.DataFrame({'unique_id': df['unique_id'], 'moc': df['moc'], 'abs_e': np.abs(e), 'e': e,
                      'y': df['y'].to_numpy(float)}).groupby(['unique_id', 'moc']).sum()
    A = g['abs_e'].unstack('moc').reindex(index=ids, columns=mocs).fillna(0).to_numpy()
    B = g['e'].unstack('moc').reindex(index=ids, columns=mocs).fillna(0).to_numpy()
    Y = g['y'].unstack('moc').reindex(index=ids, columns=mocs).fillna(0).to_numpy()
    return A, B, Y


def diem(w, A, B, Y):
    """w: (số lần, số chuỗi) số lần mỗi chuỗi được chọn. Trả về điểm VN1 trung bình 4 quý cho từng lần."""
    y = w @ Y
    return (100 * (w @ A) / y + np.abs(100 * (w @ B) / y)).mean(axis=1)


def so(x):
    return f'{x:.2f}'.replace('.', ',')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('file')
    ap.add_argument('--he', nargs='+', required=True, help='tên cột dự báo, ví dụ C S1 S2')
    ap.add_argument('--so', nargs='+', required=True, help='cặp so A:B, ví dụ C:S1 C:S2')
    ap.add_argument('--B', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='bootstrap_ket_qua.json')
    a = ap.parse_args()

    df = doc(a.file)
    thieu = [c for c in ['unique_id', 'moc', 'y'] + a.he if c not in df.columns]
    assert not thieu, f'Thiếu cột: {thieu}'
    assert not df[['y'] + a.he].isna().any().any(), 'Có ô trống trong y hoặc dự báo'
    ids = np.sort(df['unique_id'].unique())
    mocs = sorted(df['moc'].unique())
    n = len(ids)
    dem = df.groupby(['unique_id', 'moc']).size()
    print(f'{n} chuỗi, {len(mocs)} mốc: {[str(m) for m in mocs]}; số tuần mỗi chuỗi × mốc: {sorted(int(x) for x in dem.unique())}')

    M = {h: tong_theo_chuoi(df, h, ids, mocs) for h in a.he}
    mot = np.ones((1, n))
    goc = {h: float(diem(mot, *M[h])[0]) for h in a.he}
    tung_quy = {}
    for h in a.he:
        A, B, Y = M[h]
        q = 100 * A.sum(0) / Y.sum(0) + np.abs(100 * B.sum(0) / Y.sum(0))
        tung_quy[h] = [round(float(v), 2) for v in q]
        print(f'Điểm gốc {h}: {so(goc[h])}; từng quý: {[so(v) for v in q]}')

    rng = np.random.default_rng(a.seed)
    chenh = {p: [] for p in a.so}
    for bat_dau in range(0, a.B, 200):
        r = min(200, a.B - bat_dau)
        w = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(r)]).astype(float)
        d = {h: diem(w, *M[h]) for h in a.he}
        for p in a.so:
            x, z = p.split(':')
            chenh[p].append(d[x] - d[z])

    kq = {'B': a.B, 'seed': a.seed, 'diem_goc': {h: round(v, 2) for h, v in goc.items()}, 'tung_quy': tung_quy, 'so_sanh': {}}
    for p in a.so:
        x, z = p.split(':')
        v = np.concatenate(chenh[p])
        lo, hi = np.percentile(v, [2.5, 97.5])
        thang = sum(tq_x < tq_z for tq_x, tq_z in zip(tung_quy[x], tung_quy[z]))
        kq['so_sanh'][p] = {'chenh_lech': round(goc[x] - goc[z], 2), 'ktc95': [round(float(lo), 2), round(float(hi), 2)],
                            'ti_le_lan_A_tot_hon': round(float((v < 0).mean()), 4), 'so_quy_A_tot_hon': thang}
        ket = 'khác nhau rõ' if hi < 0 or lo > 0 else 'chưa khác nhau rõ'
        print(f'{x} so với {z}: chênh lệch {so(goc[x] - goc[z])} điểm, KTC 95% [{so(lo)}; {so(hi)}], '
              f'{x} tốt hơn ở {thang}/{len(mocs)} quý: {ket}')
    json.dump(kq, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('Đã ghi', a.out)


if __name__ == '__main__':
    main()
