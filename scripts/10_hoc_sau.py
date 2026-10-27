"""Họ học sâu cho dự báo doanh thu 13 tuần (VN1): RNN, CNN, MLP, Transformer và một mô hình nền tảng.

Chạy (trong .venv, xem ket_qua/Quyen/HUONG_DAN.md):
  python scripts/10_hoc_sau.py --smoke                 thử nhanh: 1.500 chuỗi, 1 mốc xác thực + 1 mốc kiểm tra, 30 bước
  python scripts/10_hoc_sau.py                         chạy đủ: chọn cấu hình huấn luyện -> 4 mốc xác thực -> 4 mốc kiểm tra -> báo cáo
  Chạy lại cùng lệnh sẽ đọc checkpoint đã có (ket_qua/Quyen/_cache) và chỉ chạy phần còn thiếu.

Đọc clean/vn1_long.parquet (không sửa), ghi vào ket_qua/Quyen/:
  ket_qua.csv              điểm từng mô hình (kèm dòng tham chiếu của mô hình cây và naive)
  du_bao_<mo_hinh>.parquet dự báo từng chuỗi x tuần, cả mốc xác thực (tap = val) và mốc kiểm tra (tap = test)
  hinh_intermittent_*.png  3 chuỗi intermittent minh họa
  _cache/                  checkpoint: một file cho mỗi (giai đoạn, mô hình, mốc); chạy lại sẽ bỏ qua phần đã xong
Theo dõi thí nghiệm: MLflow, mlruns/mlflow.db (xem bằng: mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db)

Mô hình (lý do chọn: ket_qua/Quyen/bao_cao.md)
  xlstm      RNN          xLSTM, khối mLSTM (Beck và cộng sự, NeurIPS 2024)        neuralforecast.models.xLSTM
  moderntcn  CNN          ModernTCN (Luo & Wang, ICLR 2024)                          scripts/hoc_sau_mo_hinh.py
  tide       MLP          TiDE (Das và cộng sự, TMLR 2023)                           neuralforecast.models.TiDE
  timexer    Transformer  TimeXer (Wang và cộng sự, NeurIPS 2024)                    scripts/hoc_sau_mo_hinh.py
  chronos2   Transformer, mô hình nền tảng, không huấn luyện (Chronos-2, Ansari và cộng sự, 2025)
  *_gia      cùng mô hình, thêm giá làm biến phụ quá khứ (tide_gia, timexer_gia, chronos2_gia)

Nguyên tắc chống rò rỉ và quá khớp (giống scripts/06, 07 để điểm so sánh được với mô hình cây)
  - Cùng mốc: xác thực 79, 92, 105, 118; kiểm tra 131, 144, 157, 170. Mốc kiểm tra không dùng để chọn gì cả.
  - Tại mốc o: dữ liệu bị cắt ở tuần o - 1 TRƯỚC khi dựng bất cứ thứ gì; mô hình được huấn luyện lại từ đầu ở mỗi mốc.
  - Dừng sớm dựa trên 13 tuần cuối TRƯỚC mốc (val_size = 13), không nhìn sang tương lai.
  - Giá: chỉ dùng giá quá khứ (hist_exog). Giá tương lai không biết trước, và price_raw chỉ có ở tuần có bán nên giá tương lai
    sẽ làm lộ việc có bán hay không. Giá được điền tiến (ffill) trong lịch sử; các tuần trước lần có giá đầu tiên lấy giá đầu tiên
    nếu nó có trước mốc, nếu không thì 0. Không dùng cột price của file sạch vì cột đó đã điền lùi (bfill) qua cả tương lai.
  - Trọng số huấn luyện (sample_weight) của một cửa sổ chỉ dùng doanh thu trước điểm cắt của cửa sổ đó (trễ 13 tuần).
  - Cùng một đầu vào cho mọi mô hình: chuỗi doanh thu tuần từ history_start (bỏ giai đoạn phẳng), cửa sổ 52 tuần;
    biến thể *_gia thêm đúng một cột giá. Chronos-2 nhận toàn bộ lịch sử trước mốc (cách dùng của mô hình nền tảng).
  - Chuẩn hóa: theo từng chuỗi, tính trên toàn bộ lịch sử TRƯỚC mốc (local_scaler_type = standard), không chuẩn hóa lại
    theo cửa sổ. Chuẩn hóa theo cửa sổ (mặc định của neuralforecast) hỏng với chuỗi gián đoạn: cửa sổ 52 tuần toàn 0 có
    thang = 1 nên mục tiêu 13 tuần sau thành số hàng nghìn, làm loss bùng nổ (xLSTM ra NaN). Giữ lại để so: --scaler window_robust.
  - Cùng quy tắc hậu xử lý như mô hình cây: chuỗi chưa ra mắt, dormant, no_price dự báo 0; cắt âm về 0.
  - Cấu hình huấn luyện chung (hàm mất mát, trọng số) chọn MỘT lần trên 4 mốc xác thực bằng TiDE (mô hình rẻ nhất),
    rồi dùng nguyên cho mọi mô hình huấn luyện. Kiểu dự báo điểm của Chronos-2 (trung vị hay trung bình) chọn trên mốc xác thực.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

# Gói xlstm đọc CUDA_HOME lúc import để chuẩn bị biên dịch kernel sLSTM. Ta chỉ dùng khối mLSTM (thuần PyTorch) nên không cần
# CUDA toolkit; đặt CUDA_HOME tạm vào thư mục torch để import qua được. Đây là cách lách, không ảnh hưởng tính toán.
os.environ.setdefault("CUDA_HOME", os.path.dirname(torch.__file__))
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
_spec = importlib.util.spec_from_file_location("forecast_v2", os.path.join(ROOT, "scripts", "07_forecast_v2.py"))
fv2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fv2)
base = fv2.base
H, GROUPS, VAL_ORIGINS, TEST_ORIGINS = base.H, base.GROUPS, base.VAL_ORIGINS, base.TEST_ORIGINS
INPUT_SIZE, LEVEL_LAG, MIN_TRAIN_LEN, SEED = 52, 13, 27, 0
FREQ = "W-MON"

MODELS = {   # tên: (nhánh, có giá, nhãn)
    "xlstm": ("RNN", False, "xLSTM (NeurIPS 2024)"),
    "moderntcn": ("CNN", False, "ModernTCN (ICLR 2024)"),
    "tide": ("MLP", False, "TiDE (TMLR 2023)"),
    "tide_gia": ("MLP", True, "TiDE + giá"),
    "timexer": ("Transformer", False, "TimeXer (NeurIPS 2024)"),
    "timexer_gia": ("Transformer", True, "TimeXer + giá"),
    "chronos2": ("Nền tảng (Transformer)", False, "Chronos-2 (2025, không huấn luyện)"),
    "chronos2_gia": ("Nền tảng (Transformer)", True, "Chronos-2 + giá"),
}
# Cấu hình huấn luyện ứng viên (chọn một lần trên mốc xác thực bằng TiDE). p = mũ của trọng số theo mức doanh thu.
PROTOCOLS = {"mae_p0": ("MAE", 0.0), "mae_p1": ("MAE", 1.0), "mse_p0": ("MSE", 0.0), "mse_p1": ("MSE", 1.0)}


# ---------------------------------------------------------------- dữ liệu
def load(n_series=None):
    D, ids, weeks, seller0 = base.load_data()
    keep = np.ones(len(ids), dtype=bool)
    if n_series:                                                    # tập con cố định cho chạy thử
        rng = np.random.default_rng(SEED)
        keep[:] = False
        keep[rng.choice(len(ids), n_series, replace=False)] = True
    n, T = D["Rh"].shape
    # giá quá khứ: điền tiến các giá hợp lệ trong lịch sử dùng được
    valid = np.where(D["Praw"] > 0, D["Praw"], np.nan)
    pff = pd.DataFrame(valid).ffill(axis=1).to_numpy()
    has = ~np.isnan(valid)
    first_valid = np.where(has.any(axis=1), has.argmax(axis=1), T)
    first_price = np.where(first_valid < T, valid[np.arange(n), np.minimum(first_valid, T - 1)], 0.0)
    # mức doanh thu trễ: trung bình 13 tuần [t - 26, t - 13), dùng làm trọng số cửa sổ (chỉ nhìn trước điểm cắt)
    c = np.concatenate([np.zeros((n, 1)), np.cumsum(D["Rh"], axis=1)], axis=1)
    t = np.arange(T)
    hi, lo = np.clip(t - LEVEL_LAG, 0, T), np.clip(t - LEVEL_LAG - 13, 0, T)
    level = (c[:, hi] - c[:, lo]) / 13.0
    rr, tt = np.nonzero((t[None, :] >= D["start"][:, None]) & keep[:, None])
    long = pd.DataFrame({"unique_id": ids[rr], "ds": weeks.values[tt], "t": tt.astype(np.int32), "row": rr.astype(np.int32),
                         "y": D["Rh"][rr, tt], "pff": pff[rr, tt], "level": level[rr, tt]})
    return {"D": D, "ids": ids, "weeks": weeks, "seller0": seller0, "keep": keep, "long": long,
            "first_valid": first_valid, "first_price": first_price}


def panel(data, o, with_price, weight_p=None):
    """Bảng dài cho mốc o: mọi tuần t < o của các chuỗi đã có lịch sử. Mọi cột chỉ phụ thuộc vào các tuần < o."""
    d = data["long"][data["long"]["t"] < o]
    out = d[["unique_id", "ds", "y"]].copy()
    if with_price:
        fv = data["first_valid"][d["row"].to_numpy()]
        fill = np.where(fv < o, data["first_price"][d["row"].to_numpy()], 0.0)
        out["price"] = np.where(d["t"].to_numpy() >= fv, d["pff"].to_numpy(), fill)
    if weight_p is not None:
        w = np.power(d["level"].to_numpy() + 1e-9, weight_p) if weight_p > 0 else np.ones(len(d))
        out["sample_weight"] = w / w.mean()
    return out


# ---------------------------------------------------------------- mô hình
def make_model(name, loss_name, steps, device, scaler, seed=SEED):
    from neuralforecast.losses.pytorch import MAE, MSE
    from neuralforecast.models import TiDE, xLSTM
    from hoc_sau_mo_hinh import ModernTCN, TimeXer
    loss = {"MAE": MAE, "MSE": MSE}[loss_name]()
    common = dict(h=H, input_size=INPUT_SIZE, loss=loss, valid_loss=MAE(), max_steps=steps, learning_rate=1e-3, num_lr_decays=3,
                  early_stop_patience_steps=5, val_check_steps=max(10, min(100, steps // 10)), batch_size=256,
                  windows_batch_size=1024, inference_windows_batch_size=-1, start_padding_enabled=True,
                  scaler_type="robust" if scaler == "window_robust" else "identity",
                  random_seed=seed, alias=name, accelerator=device, devices=1, enable_progress_bar=False,
                  enable_model_summary=False, logger=False)
    exog = {"hist_exog_list": ["price"]} if MODELS[name][1] else {}
    kind = name.replace("_gia", "")
    if kind == "xlstm":
        return xLSTM(encoder_n_blocks=2, encoder_hidden_size=128, encoder_dropout=0.1, decoder_hidden_size=128, decoder_layers=2,
                     backbone="mLSTM", **exog, **common)
    if kind == "moderntcn":
        return ModernTCN(patch_size=8, patch_stride=4, d_model=64, num_blocks=2, large_size=13, small_size=5, ffn_ratio=2,
                         dropout=0.2, head_dropout=0.1, **exog, **common)
    if kind == "tide":
        return TiDE(hidden_size=256, decoder_output_dim=16, temporal_decoder_dim=64, dropout=0.3, num_encoder_layers=2,
                    num_decoder_layers=2, temporal_width=4, layernorm=True, **exog, **common)
    if kind == "timexer":
        return TimeXer(patch_len=4, d_model=128, n_heads=4, e_layers=2, d_ff=256, dropout=0.1, **exog, **common)
    raise ValueError(name)


def to_matrix(fc, data, col):
    """Dự báo dạng dài -> ma trận [số chuỗi, H] theo thứ tự ids (chuỗi không có dự báo = 0)."""
    pos = pd.Series(np.arange(len(data["ids"])), index=data["ids"])
    out = np.zeros((len(data["ids"]), H))
    fc = fc.sort_values(["unique_id", "ds"])
    r = pos.loc[fc["unique_id"].to_numpy()].to_numpy().reshape(-1, H)[:, 0]
    out[r] = fc[col].to_numpy().reshape(-1, H)
    return out


def fit_predict_nf(data, o, name, protocol, steps, device, scaler):
    from neuralforecast import NeuralForecast
    loss_name, p = PROTOCOLS[protocol]
    df = panel(data, o, MODELS[name][1], p)
    n_len = df.groupby("unique_id").size()
    train_df = df[df["unique_id"].isin(n_len.index[n_len >= MIN_TRAIN_LEN])]   # chuỗi quá ngắn chỉ được dự báo, không huấn luyện
    model = make_model(name, loss_name, steps, device, scaler)
    nf = NeuralForecast(models=[model], freq=FREQ, local_scaler_type="standard" if scaler == "local_standard" else None)
    t0 = time.time()
    nf.fit(train_df, val_size=H)
    fit_s = time.time() - t0
    tr, va = nf.models[0].train_trajectories, nf.models[0].valid_trajectories
    steps_done = int(tr[-1][0]) if tr else -1
    best_val = float(min(v for _, v in va)) if va else None      # MAE trên 13 tuần cuối trước mốc (dùng để dừng sớm)
    fc = nf.predict(df=df.drop(columns="sample_weight"))
    fc = fc.reset_index() if "unique_id" not in fc.columns else fc
    fitted = nf.models[0]
    info = {"fit_s": fit_s, "predict_s": time.time() - t0 - fit_s, "n_params": int(sum(x.numel() for x in fitted.parameters())),
            "steps_done": steps_done, "best_internal_val_mae": best_val,
            "n_train_series": int(train_df["unique_id"].nunique())}
    return to_matrix(fc, data, name), info


_CHRONOS = {}


def fit_predict_chronos(data, o, name, device):
    from chronos import Chronos2Pipeline
    if "pipe" not in _CHRONOS:
        _CHRONOS["pipe"] = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda" if device == "gpu" else "cpu")
    df = panel(data, o, MODELS[name][1])
    t0 = time.time()
    q = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    fc = _CHRONOS["pipe"].predict_df(df, id_column="unique_id", timestamp_column="ds", target="y", prediction_length=H,
                                     quantile_levels=q, batch_size=256)
    fc = fc.rename(columns={c: str(c) for c in fc.columns})
    fc["mean_q"] = fc[[str(x) for x in q]].mean(axis=1)            # trung bình 9 phân vị ~ kỳ vọng
    out = {"median": to_matrix(fc, data, "0.5"), "mean": to_matrix(fc, data, "mean_q")}
    return out, {"fit_s": 0.0, "predict_s": time.time() - t0, "n_params": int(sum(x.numel() for x in _CHRONOS["pipe"].model.parameters())),
                 "steps_done": 0, "n_train_series": 0}


def postprocess(fc, store):
    """Cùng quy tắc với mô hình cây: chưa ra mắt / dormant / no_price -> 0; không âm."""
    return np.where(np.isin(store["group"], [5, 6, 7])[:, None], 0.0, np.clip(np.nan_to_num(fc), 0, None))


# ---------------------------------------------------------------- chạy, checkpoint, theo dõi
CODE_FILES = [os.path.join(ROOT, "scripts", f) for f in ("10_hoc_sau.py", "hoc_sau_mo_hinh.py", "06_forecast.py", "07_forecast_v2.py")]


def git_commit():
    try:
        head = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", ROOT, "status", "--porcelain", "--", "scripts"], text=True).strip()
        return head + ("+sua_doi_chua_commit" if dirty else "")
    except Exception:
        return "unknown"


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Runner:
    def __init__(self, args):
        self.args = args
        self.out = os.path.join(ROOT, "ket_qua", "Quyen") if not args.smoke else os.path.join(ROOT, "ket_qua", "Quyen", "_smoke")
        self.cache = os.path.join(self.out, "_cache")
        os.makedirs(self.cache, exist_ok=True)
        self.data = load(args.series)
        self.stores = {}
        self.meta = {"git_commit": git_commit(), "data_md5": file_md5(os.path.join(ROOT, "clean", "vn1_long.parquet")),
                     "code_md5": hashlib.md5(b"".join(open(f, "rb").read() for f in CODE_FILES)).hexdigest(),
                     "python": platform.python_version(), "torch": torch.__version__,
                     "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"}
        for mod in ("neuralforecast", "chronos", "mlflow", "pandas", "numpy"):
            try:
                self.meta[mod] = __import__(mod).__version__
            except Exception:
                pass
        import mlflow
        self.mlflow = mlflow
        db = os.path.join(ROOT, "mlruns", "mlflow.db").replace("\\", "/")
        os.makedirs(os.path.dirname(db), exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{db}")
        exp_name = "VN1-hoc-sau" + ("-smoke" if args.smoke else "")
        if mlflow.get_experiment_by_name(exp_name) is None:
            mlflow.create_experiment(exp_name, artifact_location=os.path.join(ROOT, "mlruns", "artifacts").replace("\\", "/"))
        mlflow.set_experiment(exp_name)

    def store(self, o):
        if o not in self.stores:
            s = fv2.init_store(o, self.data["D"])
            if self.args.series:                                     # chạy thử: chỉ chấm trên tập con
                s["valid"] = s["valid"] & self.data["keep"][:, None]
            self.stores[o] = s
        return self.stores[o]

    def run_one(self, stage, name, o, protocol):
        """Một (giai đoạn, mô hình, mốc). Trả về ma trận dự báo đã hậu xử lý; lưu checkpoint sau mỗi mốc."""
        a = self.args
        cfg = {"name": name, "protocol": protocol, "steps": a.max_steps, "series": a.series, "input_size": INPUT_SIZE, "seed": SEED,
               "scaler": a.scaler if not name.startswith("chronos2") else None, "v": 3}
        key = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]
        path = os.path.join(self.cache, f"{stage}__{name}__{protocol}__o{o}__{key}.npz")
        if os.path.exists(path):
            z = np.load(path, allow_pickle=True)
            return {k: z[k] for k in z.files if k != "info"}, json.loads(str(z["info"]))
        if name.startswith("chronos2"):
            fcs, info = fit_predict_chronos(self.data, o, name, a.device)
        else:
            fc, info = fit_predict_nf(self.data, o, name, protocol, a.max_steps, a.device, a.scaler)
            fcs = {"point": fc}
        fcs = {k: postprocess(v, self.store(o)) for k, v in fcs.items()}
        info.update(cfg=cfg, origin=int(o), stage=stage)
        np.savez_compressed(path, info=json.dumps(info), **fcs)
        print(f"[{stage}] {name:13s} {protocol:7s} mốc {o}: huấn luyện {info['fit_s']:.0f}s, dự báo {info['predict_s']:.0f}s, "
              f"{info['steps_done']} bước, {info['n_params']:,} tham số", flush=True)
        return fcs, info

    def run_stage(self, stage, name, origins, protocol, point="point"):
        a = self.args
        with self.mlflow.start_run(run_name=f"{stage}/{name}/{protocol}"):
            self.mlflow.set_tags({"stage": stage, "model": name, "branch": MODELS[name][0], "smoke": str(a.smoke)})
            self.mlflow.log_params({"model": name, "protocol": protocol, "max_steps": a.max_steps, "input_size": INPUT_SIZE, "h": H,
                                    "seed": SEED, "scaler": a.scaler, "origins": ",".join(map(str, origins)), "series": a.series or "all",
                                    "with_price": MODELS[name][1], "device": a.device, **{f"env_{k}": v for k, v in self.meta.items()}})
            fcs, infos = {}, []
            for o in origins:
                f, info = self.run_one(stage, name, o, protocol)
                fcs[o] = f
                infos.append(info)
                self.mlflow.log_metrics({"fit_s": info["fit_s"], "predict_s": info["predict_s"], "steps_done": info["steps_done"]}, step=int(o))
            st = {o: self.store(o) for o in origins}
            if name.startswith("chronos2"):
                for k in ("median", "mean"):
                    self.mlflow.log_metric(f"diem_vn1_{k}", fv2.vn1(st, origins, lambda o, k=k: fcs[o][k]))
                if point == "point":                                   # chỉ xảy ra ở mốc xác thực: chọn trung vị hay trung bình
                    point = min(("median", "mean"), key=lambda k: fv2.vn1(st, origins, lambda o: fcs[o][k]))
                self.mlflow.log_param("point_forecast", point)
            pick = lambda o: fcs[o][point]
            res = fv2.summarize(st, origins, pick)
            self.mlflow.log_metrics({k: v for k, v in res.items() if isinstance(v, float)})
            for o in origins:
                v = fv2.vn1(st, [o], pick)
                if v is not None:
                    self.mlflow.log_metric("diem_vn1_moc", v, step=int(o))
            self.mlflow.log_dict({"infos": infos, "score": res}, "chi_tiet.json")
            for f in CODE_FILES:
                self.mlflow.log_artifact(f, "ma_nguon")
        return fcs, infos, res, point


# ---------------------------------------------------------------- báo cáo
def smoothness(store_by_o, origins, pick):
    """Ở nhóm intermittent: dự báo có bị trơn không? So độ dao động 13 tuần của dự báo với thực tế (trọng số doanh thu thực tế)."""
    cvf, cva, w, pos_on_zero, n_zero = [], [], [], 0, 0
    for o in origins:
        s = store_by_o[o]
        m = (s["group"] == 2) & s["valid"].all(axis=1)
        f, a = pick(o)[m], s["actual"][m]
        ok = (a.sum(axis=1) > 0) & (f.sum(axis=1) > 0)
        f, a = f[ok], a[ok]
        cvf.append(f.std(axis=1) / f.mean(axis=1)); cva.append(a.std(axis=1) / a.mean(axis=1)); w.append(a.sum(axis=1))
        z = a == 0
        n_zero += z.sum()
        pos_on_zero += (f[z] > 0.05 * np.repeat(f.mean(axis=1, keepdims=True), H, axis=1)[z]).sum()
    cvf, cva, w = np.concatenate(cvf), np.concatenate(cva), np.concatenate(w)
    return {"intermittent_cv_du_bao": float((cvf * w).sum() / w.sum()), "intermittent_cv_thuc_te": float((cva * w).sum() / w.sum()),
            "intermittent_ty_le_tuan_thuc_te_0": float(n_zero / (len(cvf) * H)),
            "intermittent_tuan_0_bi_du_bao_duong": float(pos_on_zero / max(n_zero, 1))}


def write_outputs(R, results, chosen):
    data, out = R.data, R.out
    weeks, ids = data["weeks"], data["ids"]
    rows = []
    for name, r in results.items():
        branch, price, label = MODELS[name]
        point = r["point"]
        test_st = {o: R.store(o) for o in r["test_origins"]}
        pick = lambda o: r["test"][o][point]
        full = fv2.full_scores(test_st, r["test_origins"], pick, data["seller0"], weeks)
        row = {"mo_hinh": name, "nhan": label, "nhanh": branch, "bien_gia": "có" if price else "không", "du_bao_diem": point,
               "cau_hinh_huan_luyen": chosen if not name.startswith("chronos2") else "không huấn luyện",
               "diem_vn1_test": full["toan_bo"]["diem_vn1"], "mae_pct_test": full["toan_bo"]["wmape"], "bias_pct_test": full["toan_bo"]["bias"],
               "diem_vn1_val": r["val_score"]["diem_vn1"] if r.get("val_score") else None}
        for g in GROUPS[:5]:
            row[f"diem_vn1_{g}"] = full["theo_nhom"][g]["diem_vn1"]
        for k, v in full["theo_moc"].items():
            row[f"diem_vn1_moc_{k}"] = v["diem_vn1"]
        row.update(smoothness(test_st, r["test_origins"], pick))
        row["giay_huan_luyen_moi_moc"] = float(np.mean([i["fit_s"] for i in r["test_infos"]]))
        row["so_tham_so"] = r["test_infos"][0]["n_params"]
        row["nguon"] = "ket_qua/Quyen (scripts/10_hoc_sau.py)"
        rows.append(row)
        # dự báo chi tiết
        parts = []
        for tap, fcs in (("val", r.get("val", {})), ("test", r["test"])):
            for o, f in fcs.items():
                s = R.store(o)
                m = data["keep"]
                parts.append(pd.DataFrame({"unique_id": np.repeat(ids[m], H), "tap": tap, "origin": weeks[o], "h": np.tile(np.arange(1, H + 1), m.sum()),
                                           "week": np.tile(weeks[o:o + H].values, m.sum()), "group": np.repeat(np.array(GROUPS)[s["group"][m]], H),
                                           "forecast": f[point][m].ravel(), "actual": s["actual"][m].ravel(), "valid": s["valid"][m].ravel()}))
        pd.concat(parts, ignore_index=True).to_parquet(os.path.join(out, f"du_bao_{name}.parquet"), index=False)
    # tham chiếu: mô hình cây (scripts/07_forecast_v2.py, cùng mốc, cùng cách chấm)
    if not R.args.smoke:
        ref = json.load(open(os.path.join(ROOT, "reports", "forecast_v2", "results.json"), encoding="utf-8"))
        for key, label in (("v2_mo_hinh_trung_binh", "Cây (GBM v2, một mô hình)"), ("v2_tron_theo_nhom", "Cây (GBM v2, trộn theo nhóm)"), ("naive", "Naive")):
            t = ref["test"][key]
            row = {"mo_hinh": key, "nhan": label, "nhanh": "Cây / cơ sở", "bien_gia": "có" if key != "naive" else "không",
                   "diem_vn1_test": t["toan_bo"]["diem_vn1"], "mae_pct_test": t["toan_bo"]["wmape"], "bias_pct_test": t["toan_bo"]["bias"],
                   "nguon": "reports/forecast_v2/results.json"}
            for g in GROUPS[:5]:
                row[f"diem_vn1_{g}"] = t["theo_nhom"][g]["diem_vn1"]
            for k, v in t["theo_moc"].items():
                row[f"diem_vn1_moc_{k}"] = v["diem_vn1"]
            rows.append(row)
    df = pd.DataFrame(rows).sort_values("diem_vn1_test")
    df.to_csv(os.path.join(out, "ket_qua.csv"), index=False, encoding="utf-8-sig")
    return df


def plot_intermittent(R, results, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data, weeks = R.data, R.data["weeks"]
    r = results[name]
    o = r["test_origins"][-1]
    s = R.store(o)
    f = r["test"][o][r["point"]]
    a = s["actual"]
    m = (s["group"] == 2) & s["valid"].all(axis=1) & data["keep"]
    zeros = (a == 0).sum(axis=1)
    cand = np.flatnonzero(m & (zeros >= 5) & (zeros <= 10) & (a.sum(axis=1) > 0))
    cand = cand[np.argsort(-a[cand].sum(axis=1))][:3]                    # 3 chuỗi doanh thu lớn nhất có 5-10 tuần bằng 0
    naive = R.store(o)["fc"]["naive"]
    paths = []
    for k, i in enumerate(cand, 1):
        fig, ax = plt.subplots(figsize=(9, 3.2), dpi=130)
        lo = max(data["D"]["start"][i], o - 52)
        ax.plot(weeks[lo:o], data["D"]["Rh"][i, lo:o], color="#8a8984", lw=1.2, label="lịch sử")
        ax.plot(weeks[o:o + H], a[i], color="#0b0b0b", lw=1.6, marker="o", ms=3, label="thực tế")
        ax.plot(weeks[o:o + H], f[i], color="#2a78d6", lw=2, marker="s", ms=3, label=MODELS[name][2])
        ax.plot(weeks[o:o + H], naive[i], color="#eb6834", lw=1, ls="--", label="naive")
        ax.axvline(weeks[o], color="#c9c8c3", lw=1)
        ax.set_title(f"{data['ids'][i]} (intermittent), mốc {weeks[o].date()}: thực tế có {zeros[i]}/13 tuần bằng 0", loc="left", fontsize=10)
        ax.set_ylabel("doanh thu"); ax.legend(frameon=False, fontsize=8, ncol=4); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        p = os.path.join(R.out, f"hinh_intermittent_{k}.png")
        fig.savefig(p); plt.close(fig)
        paths.append(p)
    return paths


# ---------------------------------------------------------------- chính
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="chạy thử nhỏ")
    ap.add_argument("--series", type=int, default=None, help="chỉ dùng N chuỗi (chọn ngẫu nhiên cố định)")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--scaler", choices=["local_standard", "window_robust"], default="local_standard",
                    help="chuẩn hóa theo cả chuỗi trước mốc (mặc định) hay theo từng cửa sổ 52 tuần")
    ap.add_argument("--protocol", default=None, help="bỏ qua bước chọn cấu hình huấn luyện, dùng cấu hình này")
    a = ap.parse_args()
    if a.smoke:
        a.series = a.series or 1500
        a.max_steps = 30 if a.max_steps == 2000 else a.max_steps
    val_o, test_o = (VAL_ORIGINS[-1:], TEST_ORIGINS[-1:]) if a.smoke else (VAL_ORIGINS, TEST_ORIGINS)
    names = [m for m in a.models.split(",") if m]
    t_all = time.time()
    R = Runner(a)
    print(f"dữ liệu: {len(R.data['long']):,} dòng chuỗi-tuần, {int(R.data['keep'].sum()):,} chuỗi; thiết bị: {a.device} ({R.meta['cuda']})", flush=True)

    # 1. Chọn cấu hình huấn luyện chung bằng TiDE trên mốc xác thực
    pilot = {}
    if a.protocol:
        chosen = a.protocol
    else:
        for p in PROTOCOLS:
            pilot[p] = R.run_stage("chon_cau_hinh", "tide", val_o, p)[2]["diem_vn1"]
            print(f"[chọn cấu hình] tide {p}: điểm VN1 xác thực {pilot[p]:.4f}", flush=True)
        chosen = min(pilot, key=pilot.get)
    print(f"cấu hình huấn luyện dùng chung: {chosen} (hàm mất mát {PROTOCOLS[chosen][0]}, mũ trọng số {PROTOCOLS[chosen][1]})", flush=True)

    # 2. Mốc xác thực rồi 3. mốc kiểm tra cho từng mô hình
    results = {}
    for name in names:
        protocol = chosen if not name.startswith("chronos2") else "zero_shot"
        stage_val = "chon_cau_hinh" if (name == "tide" and not a.protocol) else "val"
        val_fc, val_info, _, point = R.run_stage(stage_val, name, val_o, protocol)
        val_score = fv2.summarize({o: R.store(o) for o in val_o}, val_o, lambda o: val_fc[o][point])
        test_fc, test_info, test_score, _ = R.run_stage("test", name, test_o, protocol, point)
        results[name] = {"val": val_fc, "test": test_fc, "point": point, "val_score": val_score, "test_infos": test_info,
                         "test_origins": test_o}
        print(f"==> {name}: điểm VN1 xác thực {val_score['diem_vn1']:.4f}, kiểm tra {test_score['diem_vn1']:.4f} "
              f"(MAE% {test_score['wmape']:.4f}, Bias% {test_score['bias']:+.4f})", flush=True)

    df = write_outputs(R, results, chosen)
    trained = [n for n in results if not n.startswith("chronos2") and not MODELS[n][1]]
    best = min(trained or list(results), key=lambda n: results[n]["val_score"]["diem_vn1"])     # chọn theo XÁC THỰC
    figs = plot_intermittent(R, results, best)
    summary = {"chosen_protocol": chosen, "pilot_val_scores": pilot, "best_by_val": best, "env": R.meta, "minutes": (time.time() - t_all) / 60,
               "figures": [os.path.relpath(p, ROOT) for p in figs]}
    json.dump(summary, open(os.path.join(R.out, "tom_tat_chay.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    pd.set_option("display.width", 200)
    print(df[["mo_hinh", "nhanh", "bien_gia", "diem_vn1_val", "diem_vn1_test", "mae_pct_test", "bias_pct_test", "diem_vn1_intermittent"]].to_string(index=False))
    print(f"xong sau {(time.time() - t_all) / 60:.1f} phút; mô hình tốt nhất theo xác thực: {best}")


if __name__ == "__main__":
    main()
