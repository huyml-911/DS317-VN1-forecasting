"""Tạo thư mục dữ liệu để đưa lên Kaggle cho kaggle/chay.py.

Dùng:  python tao_du_lieu_kaggle.py <thư mục ra> <thư mục uni2ts/project/vn1_competition>

Ghi vào thư mục ra:
  ids.npy, weeks.npy, first.npy     mã chuỗi, 183 tuần, chỉ số tuần bán đầu
  R_v2.npy, R_p1.npy                ma trận doanh thu (15.053 x 183) của hàng V2 và S1/S2 (du_lieu.py)
  xay_tap.py                        dựng tập fine-tune, tập dừng sớm, ngữ cảnh ở từng mốc
  phase_{0,1,2}_sales.csv           số lượng gốc (raw/), dùng cho ô ★ S1
  src/                              mã và cấu hình của bài gốc (uni2ts, project/vn1_competition)
"""
import os, shutil, sys
import numpy as np
import du_lieu as d

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(os.path.dirname(HERE), "raw")


def main(out, vn1_src):
    os.makedirs(out, exist_ok=True)
    df = d.nap_bang(); ids, weeks = d.luoi(df); m = d.ma_tran(df, ids, weeks)
    np.save(os.path.join(out, "ids.npy"), ids.astype(str))
    np.save(os.path.join(out, "weeks.npy"), weeks.values.astype("datetime64[D]"))
    np.save(os.path.join(out, "first.npy"), m["first"].astype(np.int32))
    np.save(os.path.join(out, "R_v2.npy"), m["R_v2"].astype(np.float32))
    np.save(os.path.join(out, "R_p1.npy"), m["R_p1"].astype(np.float32))
    shutil.copy(os.path.join(HERE, "xay_tap.py"), out)
    for n in (0, 1, 2):
        shutil.copy(os.path.join(RAW, f"Phase {n} - Sales.csv"), os.path.join(out, f"phase_{n}_sales.csv"))
    shutil.copytree(vn1_src, os.path.join(out, "src"), dirs_exist_ok=True)
    print("đã ghi", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
