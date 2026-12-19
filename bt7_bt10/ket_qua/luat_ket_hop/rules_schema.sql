-- Lưu luật kết hợp: một bảng chiều cho luật (mỗi phiên bản một dòng), một bảng sự kiện cho kết quả theo dõi.
-- Nối vào lược đồ hình sao của kho dữ liệu dự báo (dim_tuan, dim_chuoi, dim_phien_ban_mo_hinh).
CREATE TABLE dim_luat (
    luat_id          VARCHAR(40) PRIMARY KEY,      -- băm của (vế trái, vế phải, loại luật)
    phien_ban        INTEGER     NOT NULL,         -- tăng 1 mỗi lần khai phá lại
    loai             VARCHAR(20) NOT NULL,         -- 'trang_thai' | 'san_pham'
    ve_trai          TEXT        NOT NULL,         -- danh sách mục, nối bằng ' & ', sắp xếp chữ cái
    ve_phai          VARCHAR(60) NOT NULL,
    so_muc_ve_trai   SMALLINT    NOT NULL,
    do_ho_tro        DECIMAL(6,4) NOT NULL,        -- trên cửa sổ khai phá
    do_tin_cay       DECIMAL(6,4) NOT NULL,
    lift             DECIMAL(8,3) NOT NULL,
    so_giao_dich     INTEGER     NOT NULL,
    cua_so_tu        DATE        NOT NULL,         -- cửa sổ dữ liệu dùng để khai phá
    cua_so_den       DATE        NOT NULL,
    hieu_luc_tu      DATE        NOT NULL,         -- ngày luật bắt đầu được dùng
    hieu_luc_den     DATE,                         -- NULL = còn hiệu lực
    trang_thai       VARCHAR(12) NOT NULL,         -- 'dang_dung' | 'theo_doi' | 'loai_bo'
    tham_so          JSON                          -- min_sup, min_conf, min_lift, max_len
);

CREATE TABLE fact_luat_theo_doi (                  -- một dòng cho mỗi luật x kỳ kiểm tra
    luat_id          VARCHAR(40) REFERENCES dim_luat(luat_id),
    tuan_id          INTEGER     NOT NULL,         -- khóa tới dim_tuan (tuần đầu của kỳ)
    so_khop          INTEGER,                      -- số giao dịch khớp vế trái
    so_dung          INTEGER,                      -- số giao dịch khớp cả hai vế
    do_tin_cay_ky    DECIMAL(6,4),
    lift_ky          DECIMAL(8,3),
    PRIMARY KEY (luat_id, tuan_id)
);

CREATE TABLE bridge_chuoi_luat (                   -- chuỗi nào đang khớp luật nào tại mốc nào (dùng làm đặc trưng / giải thích dự báo)
    chuoi_id         VARCHAR(40),
    luat_id          VARCHAR(40) REFERENCES dim_luat(luat_id),
    moc_tuan_id      INTEGER,
    PRIMARY KEY (chuoi_id, luat_id, moc_tuan_id)
);
