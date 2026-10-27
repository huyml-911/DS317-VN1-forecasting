# Chạy lại thí nghiệm họ học sâu

Mã: `scripts/10_hoc_sau.py` (chạy mô hình, chấm điểm, ghi kết quả), `scripts/hoc_sau_mo_hinh.py` (ModernTCN, TimeXer viết lại), `scripts/11_bao_cao_hoc_sau.py` (hình cho báo cáo).

## 1. Môi trường (Windows, Python 3.12, GPU NVIDIA)

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python -m pip install -r requirements-hoc-sau.txt
```

Trên Linux thay `.venv/Scripts/python` bằng `.venv/bin/python`.
Không cần cài CUDA toolkit: xLSTM chỉ dùng khối mLSTM (thuần PyTorch); script tự đặt `CUDA_HOME` tạm để gói `xlstm` import được.
Lần chạy đầu tải trọng số Chronos-2 (`amazon/chronos-2`, khoảng 480 MB) từ Hugging Face.

## 2. Dữ liệu

```bash
.venv/Scripts/python -m kaggle datasets download santoshkumarpuvvada/vn1-forecasting-competition-data-set -p raw --unzip
.venv/Scripts/python scripts/01_clean.py
```

Cần `~/.kaggle/kaggle.json` hoặc `~/.kaggle/access_token`.
Kết quả: `clean/vn1_long.parquet` (đầu vào chung của mọi mô hình).

## 3. Chạy thử (khoảng 2 phút trên GPU)

```bash
.venv/Scripts/python scripts/10_hoc_sau.py --smoke
```

1.500 chuỗi, 1 mốc xác thực + 1 mốc kiểm tra, 30 bước huấn luyện; ghi vào `ket_qua/Quyen/_smoke/`.
Điểm của chạy thử không có ý nghĩa so sánh, chỉ để biết mọi bước chạy được.

## 4. Chạy đầy đủ

```bash
.venv/Scripts/python scripts/10_hoc_sau.py
.venv/Scripts/python scripts/11_bao_cao_hoc_sau.py
```

Thời gian đo được trên GTX 1660 Ti 6 GB: xem `bao_cao.md`, mục "Chi phí chạy".
Chỉ chạy CPU được (`--device cpu`) nhưng chậm hơn rất nhiều (xLSTM chậm khoảng 16 lần).
Mỗi (giai đoạn, mô hình, mốc) được lưu ngay vào `ket_qua/Quyen/_cache/` sau khi xong; nếu bị ngắt, chạy lại đúng lệnh trên sẽ bỏ qua phần đã có.

Tùy chọn hữu ích:

- `--models tide,chronos2`: chỉ chạy vài mô hình.
- `--protocol mse_p0`: bỏ bước chọn cấu hình huấn luyện, dùng luôn cấu hình này.
- `--scaler window_robust`: chuẩn hóa theo cửa sổ như mặc định của neuralforecast (để so; không khuyến nghị, xem báo cáo).

## 5. Trên Kaggle (nếu không có GPU)

Trong notebook Kaggle (bật GPU, bật Internet), gắn dataset `santoshkumarpuvvada/vn1-forecasting-competition-data-set`:

```bash
git clone https://github.com/huyml-911/DS317-VN1-forecasting.git && cd DS317-VN1-forecasting
mkdir -p raw && cp /kaggle/input/vn1-forecasting-competition-data-set/*.csv raw/
pip install neuralforecast==3.3.0 xlstm==2.0.6 chronos-forecasting==2.3.2 mlflow==3.17.2
python scripts/01_clean.py && python scripts/10_hoc_sau.py && python scripts/11_bao_cao_hoc_sau.py
```

Các lệnh Kaggle chưa được chạy thử (chỉ chạy thử trên máy local); Kaggle có sẵn torch CUDA nên không cài lại torch.
Thư mục `ket_qua/Quyen/_cache/` là checkpoint; lưu nó vào output của notebook để phiên sau chạy tiếp.

## 6. Theo dõi thí nghiệm

```bash
.venv/Scripts/mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

Mỗi run MLflow là một (giai đoạn, mô hình, cấu hình): tham số, phiên bản thư viện, commit git, mã băm dữ liệu và mã nguồn, điểm từng mốc, thời gian huấn luyện, bản sao mã nguồn.
`ket_qua/Quyen/tom_tat_chay.json` ghi cấu hình được chọn và môi trường của lần chạy.
