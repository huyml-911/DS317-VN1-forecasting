-- KPI tính thẳng từ fact_du_bao (chỉ các ô đã có thực tế, bỏ giai đoạn số liệu phẳng)
-- 1. Điểm VN1 của từng kỳ 13 tuần = MAE% + |Bias%|
SELECT moc_tuan_id,
       SUM(ABS(du_bao - thuc_te)) / SUM(thuc_te)                                   AS mae_pct,
       SUM(du_bao - thuc_te) / SUM(thuc_te)                                        AS bias_pct,
       SUM(ABS(du_bao - thuc_te)) / SUM(thuc_te) + ABS(SUM(du_bao - thuc_te)) / SUM(thuc_te) AS diem_vn1,
       1 - SUM(ABS(du_bao - thuc_te)) / NULLIF(SUM(ABS(du_bao_naive - thuc_te)), 0) AS muc_giam_so_voi_naive
FROM fact_du_bao f JOIN dim_chuoi c USING (chuoi_id)
WHERE thuc_te IS NOT NULL AND phien_ban_id = :phien_ban
GROUP BY moc_tuan_id;

-- 2. Bias% cộng dồn theo nhóm, từng tuần trong quý (đầu vào của cổng quyết định)
SELECT f.moc_tuan_id, n.kieu_ban, f.tuan_id,
       SUM(SUM(du_bao - thuc_te)) OVER w / NULLIF(SUM(SUM(thuc_te)) OVER w, 0) AS bias_cong_don
FROM fact_du_bao f JOIN dim_nhom_nhu_cau n USING (nhom_id)
WHERE thuc_te IS NOT NULL
GROUP BY f.moc_tuan_id, n.kieu_ban, f.tuan_id
WINDOW w AS (PARTITION BY f.moc_tuan_id, n.kieu_ban ORDER BY f.tuan_id);

-- 3. Độ phủ khoảng 80%
SELECT moc_tuan_id, AVG(CASE WHEN thuc_te BETWEEN can_duoi_80 AND can_tren_80 THEN 1.0 ELSE 0 END) AS do_phu_80
FROM fact_du_bao WHERE thuc_te IS NOT NULL GROUP BY moc_tuan_id;

-- 4. Chi phí sai số quy ra tiền (tham số biên lợi nhuận m, chi phí tồn kho mỗi quý h, tỷ lệ giá vốn g)
SELECT moc_tuan_id,
       SUM(GREATEST(tong_du_bao - tong_thuc_te, 0)) * :g * :h  AS chi_phi_ton_du,
       SUM(GREATEST(tong_thuc_te - tong_du_bao, 0)) * :m       AS loi_nhuan_mat
FROM (SELECT chuoi_id, moc_tuan_id, SUM(du_bao) tong_du_bao, SUM(thuc_te) tong_thuc_te
      FROM fact_du_bao WHERE thuc_te IS NOT NULL GROUP BY chuoi_id, moc_tuan_id) q
GROUP BY moc_tuan_id;
