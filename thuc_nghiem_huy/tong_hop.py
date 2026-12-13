"""Tổng hợp điểm cột GBM và Trộn, áp luật chọn hàng C trên cột GBM, xuất bảng để điền trang "Theo dõi ô".

Chạy:  python thuc_nghiem_huy/tong_hop.py
Ghi:   ket_qua/bang_huy.csv           một dòng mỗi ô (hàng, mô hình): Kiểm tra, Xác thực, Ghi chú (điểm từng quý)
       ket_qua/de_xuat_C_gbm.json     lựa chọn từng bước theo luật hàng C (chỉ dùng điểm XÁC THỰC)
Luật hàng C: ở mỗi bước chọn cách có điểm xác thực thấp nhất; chỉ nhận cách khác V2 khi tốt hơn V2 quá 0,8 điểm
và tốt hơn ở ít nhất 3/4 quý xác thực.
"""
import glob
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
KQ = os.path.join(HERE, "ket_qua")
VAL_Q = ["2022Q1", "2022Q2", "2022Q3", "2022Q4"]
BUOC = {"L": ["L1"], "Z": ["Z1"], "P": ["P1", "P2", "P3", "P4", "P5"], "O": ["O1", "O2", "O3", "O4", "O5"],
        "F": ["F1", "F2"], "T": ["T1", "T2"], "N": ["N1", "N2"]}
GHI_CHU_HANG = {
    "P1": "bỏ đặc trưng giá log_price/price_rel/price_chg (giá trống = tuần không bán)",
    "S1": "bỏ đặc trưng giá; 113 tuần gần nhất, D dựng lại ở từng mốc", "S2": "bỏ đặc trưng giá",
    "S3": "bỏ đặc trưng giá; N1 cắt mục tiêu 30 lần mẫu số như V2",
    "P4": "nội suy chỉ bằng giá trước mốc, D dựng lại ở từng mốc",
    "P5": "trung vị kho khác cùng nhà bán hàng, còn thiếu để trống (khớp Naive/TSB của Vân)",
    "O1": "ngưỡng 20 lần trung vị tính trên tuần trước mốc", "O2": "ngưỡng 20 lần trung vị tính trên tuần trước mốc",
    "O3": "ngưỡng 20 lần trung vị tính trên tuần trước mốc",
    "O4": "Q3 + 3 IQR (chuỗi >= 8 tuần bán), thay bằng trung vị; chờ đối chiếu pipeline của Vi",
    "O5": "Isolation Forest toàn cục, contamination 0,2%, chỉ đột biến tăng, thay bằng trung vị; chờ đối chiếu pipeline của Vi",
    "F2": "tuần phẳng trước mốc thay bằng mức trung bình của chính giai đoạn phẳng",
    "T1": "tỷ lệ tuần 0 tính tại từng mốc huấn luyện",
    "T2": "tập con tự tính (series_state, nhóm intermittent+lumpy tại mốc); thay bằng danh sách Quyền khi có",
    "N1": "cắt mục tiêu 30 lần mẫu số như V2 (không cắt thì Poisson phân kỳ)",
    "N2": "trọng số mẫu và ngưỡng cắt 30 x mức 13 tuần giữ như V2"}
SO_CU = {("V2", "GBM"): "56,62 (58,08)", ("F1", "GBM"): "59,25 (64,04)", ("V2", "Trộn"): "52,73 (57,98)",
         ("P1", "Trộn"): "52,32 (57,92)", ("P2", "Trộn"): "52,14 (58,06)", ("P3", "Trộn"): "51,85 (57,94)",
         ("O1", "Trộn"): "52,76 (58,12)", ("O2", "Trộn"): "52,19 (58,26)", ("O3", "Trộn"): "52,90 (57,88)",
         ("F1", "Trộn"): "55,45 (?)"}


def vn(x):
    return f"{x:.2f}".replace(".", ",")


def ghi_chu(r):
    q = "; ".join(f"{k} {vn(v)}" for k, v in r["theo_quy"].items())
    parts = []
    if r["mo_hinh"] == "GBM":
        seeds = ", ".join(f"seed {s}: {vn(v['kiem_tra'])} ({vn(v['xac_thuc'])})" for s, v in r["theo_seed"].items())
        parts.append(f"TB {len(r['theo_seed'])} seed; {seeds}")
    if r["mo_hinh"] == "GBM" and r["hang"] in GHI_CHU_HANG:
        parts.append(GHI_CHU_HANG[r["hang"]])
    if (r["hang"], r["mo_hinh"]) in SO_CU:
        parts.append(f"số cũ: {SO_CU[(r['hang'], r['mo_hinh'])]}")
    if r["hang"] in ("S3", "T2"):
        parts.append(f"† tập con ADI>1,32 (tự tính, chờ đối chiếu tập con của Quyền): "
                     f"{vn(r['tap_con']['kiem_tra'])} ({vn(r['tap_con']['xac_thuc'])})")
    if r["mo_hinh"] == "Trộn":
        c2 = r["chronos2"].replace("\\", "/")
        nguon = (f"Chronos-2 của Vi hàng {'V2' if r['hang'] in ('T1', 'T2', 'N1', 'N2') else r['hang']}"
                 if "thuc_nghiem_huy/chronos2/" in c2 else f"Chronos-2 dùng: {os.path.basename(c2)}")
        parts.append(f"GBM TB 3 seed; {nguon} = {vn(r['chronos2_diem']['kiem_tra'])} "
                     f"({vn(r['chronos2_diem']['xac_thuc'])}); trọng số V2 (Bảng 4.2)")
    parts.append(f"điểm từng quý: {q}")
    return "; ".join(parts)


def main():
    rows = [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(os.path.join(KQ, "*_GBM.json")) +
                                                              glob.glob(os.path.join(KQ, "*_Tron.json")))]
    rows = [r for r in rows if "hang" in r]                    # glob Windows không phân biệt hoa thường
    bang = pd.DataFrame([{"Hàng": r["hang"], "Mô hình": r["mo_hinh"], "Kiểm tra": vn(r["kiem_tra"]),
                          "Xác thực": vn(r["xac_thuc"]), "Ghi chú": ghi_chu(r)} for r in rows])
    bang.to_csv(os.path.join(KQ, "bang_huy.csv"), index=False, encoding="utf-8-sig")
    gbm = {r["hang"]: r for r in rows if r["mo_hinh"] == "GBM"}
    if "V2" not in gbm:
        print(bang.to_string(index=False))
        return
    v2 = gbm["V2"]
    chon = {}
    for b, opts in BUOC.items():
        ung = [o for o in opts if o in gbm]
        cand = {"V2": v2["xac_thuc"], **{o: gbm[o]["xac_thuc"] for o in ung}}
        best = min(cand, key=cand.get)
        thang = {o: sum(gbm[o]["theo_quy"][q] < v2["theo_quy"][q] for q in VAL_Q) for o in ung}
        nhan = best != "V2" and v2["xac_thuc"] - cand[best] > 0.8 and thang[best] >= 3
        chon[b] = {"thieu": [o for o in opts if o not in gbm], "tot_nhat_xac_thuc": best,
                   "chenh_voi_V2": round(v2["xac_thuc"] - cand[best], 2), "so_quy_tot_hon": thang.get(best),
                   "chon": best if nhan else "V2"}
    json.dump(chon, open(os.path.join(KQ, "de_xuat_C_gbm.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    print(bang[["Hàng", "Mô hình", "Kiểm tra", "Xác thực"]].to_string(index=False))
    print(json.dumps(chon, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
