-- Lược đồ hình sao cho kho dữ liệu dự báo VN1 (cú pháp PostgreSQL)
CREATE TABLE dim_tuan (tuan_id INT PRIMARY KEY, ngay_dau_tuan DATE, tuan_iso SMALLINT, thang SMALLINT, quy SMALLINT, nam SMALLINT,
                       co_cao_diem BOOLEAN, co_black_friday BOOLEAN);
CREATE TABLE dim_nha_ban_hang (nha_ban_hang_id INT PRIMARY KEY, so_kho INT, so_chuoi INT, nguong_canh_bao_rieng NUMERIC(5,3));
CREATE TABLE dim_kho (kho_id INT PRIMARY KEY, nha_ban_hang_id INT REFERENCES dim_nha_ban_hang, so_chuoi_dang_ban INT);
CREATE TABLE dim_chuoi (chuoi_id VARCHAR(40) PRIMARY KEY, san_pham_id INT, kho_id INT REFERENCES dim_kho,
                        nha_ban_hang_id INT REFERENCES dim_nha_ban_hang, ngay_ra_mat DATE, ngay_bat_dau_ls DATE, co_giai_doan_phang BOOLEAN);
CREATE TABLE dim_nhom_nhu_cau (nhom_id BIGSERIAL PRIMARY KEY, chuoi_id VARCHAR(40) REFERENCES dim_chuoi, moc_tuan_id INT REFERENCES dim_tuan,
                               kieu_ban VARCHAR(20), adi NUMERIC, cv2 NUMERIC, cum_kmeans VARCHAR(40), co_mua_vu_q4 BOOLEAN, co_ngoai_lai BOOLEAN,
                               hieu_luc_tu DATE, hieu_luc_den DATE);                       -- SCD loại 2: nhãn đổi theo từng mốc
CREATE TABLE dim_phien_ban_mo_hinh (phien_ban_id INT PRIMARY KEY, ngay_huan_luyen DATE, cua_so_tu DATE, cua_so_den DATE, cau_hinh JSONB,
                                    ty_le_tron JSONB, diem_vn1_validation NUMERIC(6,4), trang_thai VARCHAR(12), ly_do_huan_luyen VARCHAR(40));
CREATE TABLE fact_doanh_thu_tuan (chuoi_id VARCHAR(40) REFERENCES dim_chuoi, tuan_id INT REFERENCES dim_tuan, so_luong INT, gia NUMERIC,
                                  doanh_thu NUMERIC, co_dot_bien BOOLEAN, co_gia_dien BOOLEAN, PRIMARY KEY (chuoi_id, tuan_id));
CREATE TABLE fact_du_bao (chuoi_id VARCHAR(40) REFERENCES dim_chuoi, tuan_id INT REFERENCES dim_tuan, moc_tuan_id INT REFERENCES dim_tuan,
                          phien_ban_id INT REFERENCES dim_phien_ban_mo_hinh, nhom_id BIGINT REFERENCES dim_nhom_nhu_cau, h SMALLINT,
                          du_bao NUMERIC, can_duoi_80 NUMERIC, can_tren_80 NUMERIC, du_bao_naive NUMERIC,
                          thuc_te NUMERIC,                                               -- điền khi số thực tế về
                          co_hieu_chinh BOOLEAN DEFAULT FALSE, he_so NUMERIC DEFAULT 1,
                          PRIMARY KEY (chuoi_id, tuan_id, moc_tuan_id, phien_ban_id));
CREATE TABLE fact_giam_sat (tuan_id INT REFERENCES dim_tuan, kieu_ban VARCHAR(20), phien_ban_id INT REFERENCES dim_phien_ban_mo_hinh,
                            mae_pct NUMERIC, bias_cong_don NUMERIC, psi NUMERIC, diem_dq NUMERIC, canh_bao VARCHAR(40), hanh_dong VARCHAR(40),
                            PRIMARY KEY (tuan_id, kieu_ban, phien_ban_id));
