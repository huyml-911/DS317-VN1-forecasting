# -*- coding: utf-8 -*-
"""Moirai FT cho VN1. Chạy trên Kaggle. Chỉnh khối CAU_HINH rồi push.
MODE: "smoke" (CPU, kiểm môi trường + huấn luyện 2 lô + dự báo 20 chuỗi), "star" (★ S1), "run" (hàng x mốc)."""
import json, os, shutil, subprocess, sys, time, glob, traceback

# ============================== CAU_HINH ==============================
CAU_HINH = {
    "MODE": "nam",
    "JOBS": [("S1", 118)],            # dùng cho MODE run: danh sách (hàng, mốc)
    "SEED": 0,
    "PRECISION": "32",                # bài gốc: 32. fp16-mixed đã thử: NaN ở logits (v11, v12), bỏ
    "N_GPU": 2,                       # 0 = CPU (smoke); GPU: 2
    "MICRO_BATCH": 32,                 # batch mỗi GPU mỗi lần
    "ACCUM": 8,                       # tích lũy gradient; batch toàn cục = N_GPU x MICRO_BATCH x ACCUM = 2x32x8 = 512 (như bài gốc 4x128)
    "BATCHES_PER_EPOCH": 100,           # số lô mỗi epoch trên MỖI GPU (bài gốc: 100, với 4 GPU x batch 128 = 100 bước tối ưu x 512)
    "MAX_EPOCHS": 25,
    "PATIENCE": 5,
    "NUM_SAMPLES": 500,
    "N_FORECAST": 20,                 # smoke: chỉ dự báo 20 chuỗi đầu
    "N_PRED": 5,                      # ★ S1: số lần dự báo
    "NAM_JOBS": [("V2", 2022), ("V2", 2023)],       # MODE nam: 1 phần tử mỗi phiên
    "ZS_ROWS": ["V2", "S2"],          # zeroshot: S1 có ngữ cảnh y hệt S2 (65 tuần cuối) nên dùng chung
    "ZS_ORIGINS": [79, 92, 105, 118, 131, 144, 157, 170],
    "BENCH_MB": [32, 48],
    "BENCH_N": [4, 14],
}
# =======================================================================
_c = glob.glob("/kaggle/input/**/R_p1.npy", recursive=True)
IN = os.path.dirname(_c[0]) if _c else "/kaggle/input/vn1-moirai-data"
W = "/kaggle/working"
REPO = f"{W}/uni2ts"
VENV = f"{W}/venv311"      # Python 3.11 do uv dựng (Kaggle mặc định 3.13, uni2ts không cài được)
PY = f"{VENV}/bin/python"
DATA = f"{W}/data"
CONF = f"{W}/conf"
OUT = f"{W}/ket_qua"
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def sh(cmd, cwd=None, tail=2500, check=True, env=None):
    log("$", cmd)
    e = dict(os.environ); e["HYDRA_FULL_ERROR"] = "1"; e.update(env or {})
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, env=e)
    out = (r.stdout or "") + (r.stderr or "")
    print(out[:1500] + "\n...\n" + out[-tail:] if len(out) > tail + 1500 else out, flush=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"lenh that bai ({r.returncode}): {cmd}")
    return r


sys.path.insert(0, IN)


def moi_truong():
    """Kaggle hiện dùng Python 3.13 + torch 2.11, không cài được uni2ts (cần torch<2.5, numpy 1.26, scipy 1.11).
    Dựng venv Python 3.11 bằng uv, cài uni2ts đúng commit vào đó, rồi chạy lại chính script này trong venv."""
    log("python", sys.version.split()[0])
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv", check=False)
    if not os.path.exists(PY):
        sh("pip install -q uv 2>&1 | tail -2", check=False)
        sh(f"uv venv {VENV} --python 3.11 2>&1 | tail -5")
    if not os.path.isdir(REPO):
        sh(f"git clone -q https://github.com/SalesforceAIResearch/uni2ts.git {REPO}")
    sh("git checkout -q 10c1b4c4d168601e90f44a83e772d379c4834534 && git log -1 --oneline", cwd=REPO)
    sh(f"uv pip install --python {PY} -e {REPO} 'pyarrow<21' setuptools 'omegaconf==2.3.0' 2>&1 | tail -25", cwd=REPO, tail=5000)
    sh(f"uv pip list --python {PY} 2>/dev/null | grep -i -E '^(torch|numpy|pandas|lightning|gluonts|datasets|hydra-core|omegaconf|scipy|jax|uni2ts|pyarrow) '", check=False)
    sh(f"{PY} -c \"import torch,sys; print(sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())\"")
    # fp16-mixed: giữ đầu ra phân phối (param_proj + tham số phân phối) ở fp32; transformer vẫn fp16
    mp = f"{REPO}/src/uni2ts/model/moirai/module.py"
    t = open(mp).read()
    a = "        distr_param = self.param_proj(reprs, patch_size)\n"
    if "VN1_FP32_HEAD" not in t and str(CAU_HINH.get("PRECISION", "32")) != "32":
        assert a in t
        t = t.replace(a, "        with torch.autocast(device_type=reprs.device.type, enabled=False):  # VN1_FP32_HEAD\n"
                         "            distr_param = self.param_proj(reprs.float(), patch_size)\n"
                         "            distr_param = tree_map(lambda x: x.float(), distr_param)\n", 1)
        open(mp, "w").write(t)
    sh(f"grep -n -A3 VN1_FP32_HEAD {mp}", check=False)
    with open(f"{REPO}/.env", "w") as f:
        f.write("CUSTOM_DATA_PATH=" + DATA + chr(10))
    os.makedirs(DATA, exist_ok=True)


def nap_du_lieu():
    import numpy as np
    sys.path.insert(0, IN)
    ids = np.load(f"{IN}/ids.npy")
    weeks = np.load(f"{IN}/weeks.npy")
    first = np.load(f"{IN}/first.npy")
    R = {"S1": np.load(f"{IN}/R_p1.npy"), "S2": np.load(f"{IN}/R_p1.npy"), "V2": np.load(f"{IN}/R_v2.npy")}
    return ids, weeks, first, R


def ghi_hf(name, items, ids, weeks):
    import datasets, pandas as pd
    from datasets import Features, Sequence, Value
    feats = Features(dict(target=Sequence(Value("float32")), start=Value("timestamp[s]"), freq=Value("string"), item_id=Value("string")))

    def gen():
        for i, w0, v in items:
            yield {"target": v, "start": pd.Timestamp(weeks[w0]), "freq": "W-MON", "item_id": str(ids[i])}
    ds = datasets.Dataset.from_generator(gen, features=feats)
    ds.save_to_disk(f"{DATA}/{name}")
    log("HF dataset", name, len(ds))


def viet_yaml(job, val_offset, val_ctx, train_name=None, val_name=None):
    if os.path.isdir(CONF):
        shutil.rmtree(CONF)
    shutil.copytree(f"{IN}/src", CONF, ignore=shutil.ignore_patterns("*.py"))
    open(f"{CONF}/VN1.yaml", "w").write(f"_target_: uni2ts.data.builder.simple.SimpleDatasetBuilder\ndataset: {train_name or 'train_' + job}\nweight: 1")
    open(f"{CONF}/VN1_val.yaml", "w").write(
        "_target_: uni2ts.data.builder.ConcatDatasetBuilder\n_args_:\n  _target_: uni2ts.data.builder.simple.generate_eval_builders\n"
        f"  dataset: {val_name or 'val_' + job}\n  offset: {val_offset}\n  eval_length: 16\n  prediction_lengths: [13]\n  context_lengths: [{val_ctx}]\n  patch_sizes: [8,16]\n")


def huan_luyen(job, val_offset, val_ctx, cfg, train_name=None, val_name=None, extra=None):
    viet_yaml(job, val_offset, val_ctx, train_name, val_name)
    n_gpu = cfg["N_GPU"]
    dev = f"{n_gpu}" if n_gpu > 0 else "1"
    nw = 2
    ov = [f"run_name={job}", f"seed={cfg['SEED']}", f"trainer.devices={dev}", f"trainer.accumulate_grad_batches={cfg['ACCUM']}",
          f"trainer.max_epochs={cfg['MAX_EPOCHS']}", f"trainer.precision={cfg.get('PRECISION', '32')}", f"train_dataloader.batch_size={cfg['MICRO_BATCH']}",
          f"train_dataloader.num_batches_per_epoch={cfg['BATCHES_PER_EPOCH']}", f"val_dataloader.batch_size={cfg['MICRO_BATCH']}",
          f"train_dataloader.num_workers={nw}", f"val_dataloader.num_workers={nw}",
          f"trainer.callbacks.2.patience={cfg['PATIENCE']}", "hydra.run.dir=" + f"{W}/outputs/{job}"]
    if str(cfg.get("PRECISION", "32")) != "32":
        ov.append("tf32=false")       # uni2ts assert precision==32 khi tf32; T4 không có tf32 nên tắt không đổi gì
    if n_gpu == 0:
        ov.append("trainer.accelerator=cpu")
    ov += (extra or [])
    sh(f"{PY} -m cli.train -cp {CONF} -cn config " + " ".join(ov), cwd=REPO, tail=6000)
    ck = sorted(glob.glob(f"{W}/outputs/{job}/checkpoints/*.ckpt"))
    log("checkpoint:", ck)
    return ck[-1]


def zs_model(Forecast, **kw):
    """Moirai-1.1-R-base gốc (chưa fine-tune), cùng lớp Forecast và cùng tham số dự báo của bài."""
    from uni2ts.model.moirai import MoiraiModule
    return Forecast(module=MoiraiModule.from_pretrained("Salesforce/moirai-1.1-R-base"), **kw)


def du_bao(ckpt, ctx_items, ids, weeks, n_samples, n_max=None):
    import numpy as np, pandas as pd, torch
    sys.path.insert(0, f"{IN}/src")
    from forecast import Forecast
    from gluonts.dataset.pandas import PandasDataset
    items = ctx_items if n_max is None else ctx_items[:n_max]
    d = {}
    for i, c0, v in items:
        d[str(ids[i])] = pd.Series(v.astype("float32"), index=pd.DatetimeIndex(weeks[c0:c0 + len(v)]).astype("datetime64[ns]"))
    ds = PandasDataset(d, freq="W-MON")
    kw = dict(prediction_length=13, context_length=65, patch_size="auto", num_samples=n_samples, target_dim=1,
              feat_dynamic_real_dim=ds.num_feat_dynamic_real, past_feat_dynamic_real_dim=ds.num_past_feat_dynamic_real)
    model = Forecast.load_from_checkpoint(checkpoint_path=ckpt, **kw) if ckpt else zs_model(Forecast, **kw)
    pred = model.create_predictor(batch_size=128)
    out = {}
    for f in pred.predict(ds):
        out[f.item_id] = np.round(np.median(f.samples, axis=0), 4)
    log("du bao", len(out), "chuoi")
    return out


def smoke(cfg):
    import numpy as np
    sys.path.insert(0, IN)
    import xay_tap as x
    cfg = dict(cfg, N_GPU=0, BATCHES_PER_EPOCH=2, MAX_EPOCHS=1, ACCUM=1, MICRO_BATCH=8)   # smoke: rất ngắn, CPU
    ids, weeks, first, R = nap_du_lieu()
    for row, o in (("S1", 79), ("V2", 79), ("S1", 131)):
        job = f"smoke_{row}_{o}"
        r = x.xay(row, o, R[row], first)
        log(row, o, r["stats"])
        # chỉ lấy 64 chuỗi cho nhanh
        ghi_hf(f"train_{job}", r["train"][:64], ids, weeks)
        ghi_hf(f"val_{job}", r["val"][:64], ids, weeks)
        ck = huan_luyen(job, r["val_offset"] if r["val_offset"] is not None else -16, r["val_context"], cfg)
        out = du_bao(ck, r["ctx"], ids, weeks, cfg["NUM_SAMPLES"], cfg["N_FORECAST"])
        k = next(iter(out)); log("mau", k, out[k][:5])
        assert all(np.isfinite(v).all() for v in out.values())
    log("SMOKE XONG")

def goi_goc():
    """Dựng đúng bố cục thư mục của project/vn1_competition và chạy prepare_data.py nguyên bản."""
    P = f"{W}/vn1proj"
    os.makedirs(f"{P}/src", exist_ok=True); os.makedirs(f"{P}/data", exist_ok=True)
    for n in (0, 1, 2):
        shutil.copy(f"{IN}/phase_{n}_sales.csv", f"{P}/data/")
    for f in ("main.py", "forecast.py"):
        shutil.copy(f"{IN}/src/{f}", f"{P}/src/")
    shutil.copy(f"{IN}/src/prepare_data.py", P)
    sh(f"{PY} prepare_data.py", cwd=P)
    for n in ("train_dataset", "val_dataset"):
        if os.path.isdir(f"{DATA}/{n}"):
            shutil.rmtree(f"{DATA}/{n}")
        shutil.move(f"{P}/{n}", f"{DATA}/{n}")
    return P


def nvidia_max(stop, box):
    import threading
    def run():
        while not stop.is_set():
            r = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True, capture_output=True, text=True)
            try:
                box["mem"] = max(box.get("mem", 0), max(int(x) for x in r.stdout.split()))
            except Exception:
                pass
            time.sleep(3)
    t = threading.Thread(target=run, daemon=True); t.start(); return t


def bench(cfg):
    """Đo giây mỗi lô và bộ nhớ GPU ở vài cỡ lô, trên dữ liệu thật của ★ S1."""
    import threading
    goi_goc()
    res = []
    for mb in cfg["BENCH_MB"]:
        tm = {}
        for nb in (cfg["BENCH_N"][0], cfg["BENCH_N"][1]):
            c = dict(cfg, MICRO_BATCH=mb, BATCHES_PER_EPOCH=nb, MAX_EPOCHS=1)
            stop, box = threading.Event(), {}
            nvidia_max(stop, box)
            t = time.time()
            try:
                huan_luyen(f"bench_{mb}_{nb}", 97, 65, c, "train_dataset", "val_dataset")
                ok = True
            except Exception as e:
                ok = False; log("loi bench", mb, nb, e)
            stop.set()
            tm[nb] = (time.time() - t, box.get("mem"), ok)
        n0, n1 = cfg["BENCH_N"]
        if tm[n0][2] and tm[n1][2]:
            per = (tm[n1][0] - tm[n0][0]) / (n1 - n0)
            res.append({"micro_batch": mb, "giay_moi_lo": per, "bo_nho_MB": tm[n1][1]})
        else:
            res.append({"micro_batch": mb, "loi": True, "bo_nho_MB": tm[n1][1]})
        log("BENCH", res[-1])
    json.dump(res, open(f"{OUT}/bench.json", "w"), indent=1)


def star(cfg):
    """★ S1: nguyên mã bài gốc. Fine-tune trên Phase 0-1 (prepare_data.py), dự báo bằng main.py, chấm với Phase 2."""
    import numpy as np, torch
    P = goi_goc()
    t = time.time()
    ck = huan_luyen("star", 97, 65, cfg, "train_dataset", "val_dataset")
    log("fine-tune xong", round(time.time() - t), "giay;", ck)
    sys.path.insert(0, f"{P}/src")
    import main as m
    ctx, fut = m.load_context(f"{P}/data/phase_0_sales.csv", f"{P}/data/phase_1_sales.csv")
    scores = []
    for k in range(cfg["N_PRED"]):
        torch.manual_seed(1000 + k); np.random.seed(1000 + k)
        df = m.predict(ctx, fut.copy(), ck)
        sc = m.vn1_competition_evaluation(df)
        scores.append(float(sc)); log("★ S1 lan", k, sc)
        df.to_csv(f"{OUT}/star_pred_{k}.csv", index=False)
    log("★ S1 trung binh", float(np.mean(scores)), "so voi 0.4629")
    json.dump({"scores": scores, "mean": float(np.mean(scores)), "ckpt": os.path.basename(ck)}, open(f"{OUT}/star.json", "w"))
    shutil.copy(ck, f"{OUT}/star.ckpt")


def zeroshot(cfg):
    """Zero-shot: không fine-tune. (a) đúng bố cục ★ S1 (main.py của bài, chấm Phase 2); (b) V2, S2 x 8 mốc, lưu npz để chấm bằng cham_diem.py."""
    import numpy as np, torch
    ids, weeks, first, R = nap_du_lieu()
    sys.path.insert(0, IN)
    import xay_tap as x
    # (a) ★ zero-shot, nguyên main.py
    P = f"{W}/vn1proj"
    os.makedirs(f"{P}/src", exist_ok=True); os.makedirs(f"{P}/data", exist_ok=True)
    for n in (0, 1, 2):
        shutil.copy(f"{IN}/phase_{n}_sales.csv", f"{P}/data/")
    for f in ("main.py", "forecast.py"):
        shutil.copy(f"{IN}/src/{f}", f"{P}/src/")
    sys.path.insert(0, f"{P}/src")
    import main as m
    m.Forecast.load_from_checkpoint = staticmethod(lambda checkpoint_path=None, **kw: zs_model(m.Forecast, **kw))
    ctx, fut = m.load_context(f"{P}/data/phase_0_sales.csv", f"{P}/data/phase_1_sales.csv")
    sc = []
    for k in range(cfg["N_PRED"]):
        torch.manual_seed(1000 + k); np.random.seed(1000 + k)
        df = m.predict(ctx, fut.copy(), None)
        sc.append(float(m.vn1_competition_evaluation(df))); log("ZERO-SHOT bo cuc ★ lan", k, sc[-1])
    json.dump({"scores": sc, "mean": float(np.mean(sc))}, open(f"{OUT}/zeroshot_star.json", "w"))
    log("ZERO-SHOT ★ trung binh", float(np.mean(sc)), "(fine-tune bai goc 0.4629; fine-tune batch64 0.4802)")
    # (b) 8 mốc
    for row in cfg["ZS_ROWS"]:
        for o in cfg["ZS_ORIGINS"]:
            f = f"{OUT}/ZS_{row}_{o}.npz"
            if os.path.exists(f):
                continue
            t = time.time()
            r = x.xay(row, o, R[row], first)
            torch.manual_seed(1000); np.random.seed(1000)
            out = du_bao(None, r["ctx"], ids, weeks, cfg["NUM_SAMPLES"])
            Y = np.zeros((len(ids), 13), dtype=np.float32)
            for i, c0, v in r["ctx"]:
                Y[i] = np.maximum(out[str(ids[i])], 0.0)
            np.savez_compressed(f, yhat=Y)
            log("ZS XONG", row, o, round(time.time() - t), "giay")


def chay_job(row, o, cfg, ids, weeks, first, R):
    import numpy as np, sys
    sys.path.insert(0, IN)
    import xay_tap as x
    job = f"{row}_{o}"
    r = x.xay(row, o, R[row], first)
    log("JOB", job, r["stats"])
    ghi_hf(f"train_{job}", r["train"], ids, weeks)
    ghi_hf(f"val_{job}", r["val"], ids, weeks)
    t = time.time()
    ck = huan_luyen(job, r["val_offset"] if r["val_offset"] is not None else -16, r["val_context"], cfg)
    tt = time.time() - t
    out = du_bao(ck, r["ctx"], ids, weeks, cfg["NUM_SAMPLES"])
    Y = np.zeros((len(ids), 13), dtype=np.float32)
    for i, c0, v in r["ctx"]:
        Y[i] = np.maximum(out[str(ids[i])], 0.0)
    np.savez_compressed(f"{OUT}/{job}.npz", yhat=Y)
    json.dump({"job": job, "stats": r["stats"], "giay_huan_luyen": tt, "ckpt": os.path.basename(ck)}, open(f"{OUT}/{job}.json", "w"), default=str)
    shutil.rmtree(f"{W}/outputs/{job}", ignore_errors=True); shutil.rmtree(f"{DATA}/train_{job}", ignore_errors=True); shutil.rmtree(f"{DATA}/val_{job}", ignore_errors=True)
    log("JOB XONG", job)


NAM = {2022: (79, [79, 92, 105, 118]), 2023: (131, [131, 144, 157, 170])}


def chay_nam(row, nam, cfg, ids, weeks, first, R):
    import numpy as np, torch
    sys.path.insert(0, IN)
    import xay_tap as x
    o_ft, ors = NAM[nam]
    job = f"{row}_{nam}"
    r = x.xay(row, o_ft, R[row], first)
    # AUDIT ro ri: moi tuan dung de fine-tune / dung som phai < o_ft
    end_tr = max(w0 + len(v) for _, w0, v in r["train"])
    end_va = max(w0 + len(v) for _, w0, v in r["val"])
    assert end_tr <= o_ft - 16 and end_va <= o_ft, (end_tr, end_va, o_ft)
    log("AUDIT", job, "o_ft", o_ft, "tuan cuoi train", end_tr - 1, "tuan cuoi val", end_va - 1,
        "val_offset", r["val_offset"], "val_context", r["val_context"], r["stats"])
    ghi_hf(f"train_{job}", r["train"], ids, weeks)
    ghi_hf(f"val_{job}", r["val"], ids, weeks)
    t = time.time()
    ck = huan_luyen(job, r["val_offset"] if r["val_offset"] is not None else -16, r["val_context"], cfg)
    tt = time.time() - t
    log("FT XONG", job, round(tt), "giay", os.path.basename(ck))
    for o in ors:
        rc = x.xay(row, o, R[row], first)          # chi dung ngu canh (tuan < o); trong so tu o_ft
        torch.manual_seed(1000); np.random.seed(1000)
        out = du_bao(ck, rc["ctx"], ids, weeks, cfg["NUM_SAMPLES"])
        Y = np.zeros((len(ids), 13), dtype=np.float32)
        for i, c0, v in rc["ctx"]:
            Y[i] = np.maximum(out[str(ids[i])], 0.0)
        assert np.isfinite(Y).all()
        np.savez_compressed(f"{OUT}/{row}_{o}.npz", yhat=Y)
        log("DU BAO XONG", row, o, "n_ctx", len(rc["ctx"]))
    json.dump({"job": job, "o_ft": o_ft, "origins": ors, "stats": r["stats"], "giay_huan_luyen": tt,
               "ckpt": os.path.basename(ck), "cfg": {k: cfg[k] for k in ("N_GPU", "MICRO_BATCH", "ACCUM", "BATCHES_PER_EPOCH", "MAX_EPOCHS", "PATIENCE", "SEED")}},
              open(f"{OUT}/{job}.json", "w"), default=str)


def chay_nam_all(cfg):
    ids, weeks, first, R = nap_du_lieu()
    for row, nam in cfg["NAM_JOBS"]:
        chay_nam(row, nam, cfg, ids, weeks, first, R)


def run(cfg):
    ids, weeks, first, R = nap_du_lieu()
    for row, o in cfg["JOBS"]:
        if os.path.exists(f"{OUT}/{row}_{o}.npz"):
            continue
        chay_job(row, o, cfg, ids, weeks, first, R)


if __name__ == "__main__":
    try:
        if "--inner" not in sys.argv:
            moi_truong()
            r = subprocess.run([PY, os.path.abspath(__file__), "--inner"], env=dict(os.environ, PATH=f"{VENV}/bin:" + os.environ["PATH"]))
            for d in (REPO, VENV, f"{W}/outputs", DATA, CONF, f"{W}/vn1proj"):
                shutil.rmtree(d, ignore_errors=True)
            for f in glob.glob(f"{OUT}/*.ckpt"):
                os.remove(f)
            sys.exit(r.returncode)
        else:
            {"smoke": smoke, "bench": bench, "star": star, "run": run, "zeroshot": zeroshot, "nam": chay_nam_all}[CAU_HINH["MODE"]](CAU_HINH)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        raise
