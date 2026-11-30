"""Read-only audit: provenance of the final group blend weights and their train-side headroom.

Run from the project root with Git Bash:
    .venv/Scripts/python.exe -I scripts/eda_blend_weight_provenance.py

Part 1 reads `VN1/mo_hinh/trong_so_tron.json` straight from `results/goi_demo_VN1.zip` (no extraction) and
scans code for the places that write, read or fit blend weights.
Part 2 is a train-side headroom diagnostic. It loads ONLY the saved forecast files o66..o118 (29 selection origins).
Files o119 and later (confirmation / old test) are never opened: the loader asserts this.
Nothing here trains a model, pushes a kernel or modifies a file.
"""
import itertools
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "results" / "goi_demo_VN1.zip"
FC_DIR = ROOT / "kaggle_final_baseline" / "pulled" / "baseline_tron_nhom" / "du_bao"

BLOCKS = (66, 79, 92, 105, 118)
SELECT = sorted({o for c in BLOCKS for o in range(c, c + 13, 2)})
SELECT = [o for o in SELECT if o <= 118]  # 29 selection origins; origins above 118 are never touched
OLD_VAL = (79, 92, 105, 118)
assert len(SELECT) == 29 and max(SELECT) == 118

COMPS = ("gbm", "chronos2", "naive", "tsb")  # npz array names of the four blend components
JSON_NAMES = {"gbm": "gbm", "chronos2": "C2", "naive": "naive", "tsb": "tsb_a0.2"}
GROUP_NAMES = ("smooth", "erratic", "intermittent", "lumpy", "new")
GRID_STEP = 0.1  # coarse simplex grid for the in-sample optimum


def show_json():
    """Print the structure and values of trong_so_tron.json."""
    with zipfile.ZipFile(ZIP) as z:
        w = json.loads(z.read("VN1/mo_hinh/trong_so_tron.json"))
    print("=== 1. Cấu trúc trong_so_tron.json ===")
    print("Khóa cấp cao nhất:", list(w.keys()))
    print("Nguồn ghi trong file:", w["nguon"])
    print("Số nhóm có trọng số riêng:", len(w["theo_nhom"]), "| trọng số chung (nhóm khác):", w["chung"])
    n_free = 0
    for g, d in w["theo_nhom"].items():
        print(f"  {g:13s}", d)
        n_free += len(COMPS) - 1  # each group is a point on a 4-component simplex (3 free numbers)
    print(f"Số tham số tự do tối đa: {n_free} (5 nhóm x 3) + {len(COMPS) - 1} (trọng số chung) = {n_free + len(COMPS) - 1}")
    return w


def scan_code():
    """List code lines that write, read or fit the weights (zip scripts and repo scripts)."""
    pat = re.compile(r"trong_so_tron|blend_weights|BLEND_STEP|so_sanh_cong_bang|tron_theo_nhom\"\]|tron_toan_cuc")
    print("\n=== 1b. Mã nguồn liên quan đến trọng số trộn ===")
    with zipfile.ZipFile(ZIP) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".py"):
                continue
            for i, line in enumerate(z.read(name).decode("utf-8").splitlines(), 1):
                if pat.search(line):
                    print(f"  zip:{name}:{i}: {line.strip()[:150]}")
    skip = re.compile(r"e6_|phase1_signal")
    for p in sorted((ROOT / "scripts").glob("*.py")):
        if skip.search(p.name) or p.name == Path(__file__).name:
            continue
        if p.name not in ("31_baseline_tron_nhom.py", "07_forecast_v2.py"):
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if pat.search(line):
                print(f"  repo:scripts/{p.name}:{i}: {line.strip()[:150]}")


def load_selection():
    """Load the saved forecasts of the 29 selection origins only."""
    data = {}
    for o in SELECT:
        assert o <= 118, "bảo vệ: không được mở mốc sau 118"
        z = np.load(FC_DIR / f"o{o}.npz")
        data[o] = {k: z[k] for k in z.files}
    return data


def per_origin_scores(data, pred, origins, mask_group=None):
    """Mean over origins of MAE%, signed bias% and VN1% (VN1 = MAE + |bias| per origin, as in base.score)."""
    mae, bias, vn1 = [], [], []
    for o in origins:
        d = data[o]
        m = d["valid"] if mask_group is None else d["valid"] & mask_group(d)[:, None]
        a = np.where(m, d["actual"], 0.0)
        if a.sum() <= 0:
            continue
        e = np.where(m, pred[o] - d["actual"], 0.0)
        w, b = np.abs(e).sum() / a.sum(), e.sum() / a.sum()
        mae.append(100 * w); bias.append(100 * b); vn1.append(100 * (w + abs(b)))
    return {"mae": float(np.mean(mae)), "bias": float(np.mean(bias)), "vn1": float(np.mean(vn1)), "n": len(vn1)}


def blend_predictions(data, origins, group_w, default_w):
    """group_w: {group code 0..4: {component: weight}}; other group codes use default_w."""
    out = {}
    for o in origins:
        d = data[o]
        p = sum(default_w.get(c, 0.0) * d[c].astype(np.float64) for c in COMPS)
        for code, w in group_w.items():
            take = d["group"] == code
            p[take] = sum(w.get(c, 0.0) * d[c][take].astype(np.float64) for c in COMPS)
        out[o] = p
    return out


def simplex_grid(k, step):
    n = int(round(1 / step))
    return [np.array(c) / n for c in itertools.product(range(n + 1), repeat=k) if sum(c) == n]


def group_parts(data, origins, code):
    parts, acts = [], []
    for o in origins:
        d = data[o]
        m = (d["group"] == code)[:, None] & d["valid"]
        parts.append(np.stack([d[c].astype(np.float64)[m] for c in COMPS]))
        acts.append(d["actual"].astype(np.float64)[m])
    return parts, acts


def objective(w, parts, acts):
    """Group-level VN1 as in scripts/07_forecast_v2.py blend_weights: mean over origins of (sum|e| + |sum e|) / sum actual."""
    per = []
    for p, a in zip(parts, acts):
        if a.sum() > 0:
            e = w @ p - a
            per.append((np.abs(e).sum() + abs(e.sum())) / a.sum())
    return float(np.mean(per))


def fit_group_weights(data, origins, single=False):
    """Per group grid search on `origins`. single=True restricts to one-hot weights (best single component)."""
    grid = simplex_grid(len(COMPS), GRID_STEP)
    if single:
        grid = [g for g in grid if g.max() == 1.0]
    fitted = {}
    for code in range(5):
        parts, acts = group_parts(data, origins, code)
        scores = [objective(w, parts, acts) for w in grid]
        best = grid[int(np.argmin(scores))]  # first minimum wins on ties
        fitted[code] = {c: float(x) for c, x in zip(COMPS, best) if x > 0}
    return fitted


def published_weights(w):
    gw = {code: {{v: k for k, v in JSON_NAMES.items()}[c]: x for c, x in w["theo_nhom"][name].items()}
          for code, name in enumerate(GROUP_NAMES)}
    dw = {{v: k for k, v in JSON_NAMES.items()}[c]: x for c, x in w["chung"].items()}
    return gw, dw


def fmt(w):
    return {GROUP_NAMES[c]: {k: round(v, 2) for k, v in d.items()} for c, d in w.items()}


def row(label, s_sel, s_val):
    print(f"| {label:44s} | {s_sel['mae']:6.2f} | {s_sel['bias']:+6.2f} | {s_sel['vn1']:6.2f} "
          f"| {s_val['mae']:6.2f} | {s_val['bias']:+6.2f} | {s_val['vn1']:6.2f} |")


def reproduce_on_old_validation(data, w):
    """Supplementary test: does a grid search with step 0.05 on the four old validation origins alone return the published weights?

    Only origins 79, 92, 105, 118 are used. Exact agreement for every group supports a val-only fit.
    The original generator script is not available, so this is a consistency test, not a proof.
    """
    print("\n=== 3. Kiểm tra tái lập: tìm lưới bước 0,05 chỉ trên 4 mốc xác thực cũ (79, 92, 105, 118) ===")
    grid = simplex_grid(len(COMPS), 0.05)
    gw_pub, dw_pub = published_weights(w)
    vec = lambda d: np.array([d.get(c, 0.0) for c in COMPS])
    val = list(OLD_VAL)
    cases = [(GROUP_NAMES[c], group_parts(data, val, c), vec(gw_pub[c])) for c in range(5)]
    parts, acts = [], []
    for o in val:
        d = data[o]
        parts.append(np.stack([d[c].astype(np.float64)[d["valid"]] for c in COMPS]))
        acts.append(d["actual"].astype(np.float64)[d["valid"]])
    cases.append(("chung (mọi chuỗi)", (parts, acts), vec(dw_pub)))
    n_match = 0
    for name, (pp, aa), pub in cases:
        sc = np.array([objective(g, pp, aa) for g in grid])
        best = sc.min()
        ties = [g for g, v in zip(grid, sc) if v <= best + 1e-12]
        v_pub = objective(pub, pp, aa)
        ok = abs(v_pub - best) <= 1e-9
        n_match += ok
        print(f"  {name:18s} mục tiêu công bố {100 * v_pub:7.3f} | tối thiểu lưới {100 * best:7.3f} | số nghiệm hòa {len(ties)} | "
              f"công bố là nghiệm tối ưu: {'có' if ok else 'không'} | nghiệm đầu: {dict(zip(COMPS, np.round(ties[0], 2).tolist()))}")
    print(f"  Số bộ trọng số công bố trùng nghiệm tối ưu của lưới 0,05 trên xác thực cũ: {n_match}/{len(cases)}")


def describe_files(data):
    o = SELECT[0]
    d = data[o]
    print("\n=== 2a. Đơn vị một dòng trong file npz dự báo ===")
    print("Mỗi file o{mốc}.npz là một mốc dự báo; mỗi dòng là một chuỗi (client x kho x sản phẩm), 13 cột là 13 tuần dự báo kế tiếp.")
    for k, v in d.items():
        print(f"  {k:9s} shape {v.shape} dtype {v.dtype}")
    i = int(np.argmax(np.where(d["valid"], d["actual"], 0).sum(axis=1)))
    print(f"Một bản ghi thật: mốc {o}, dòng {i}, nhóm {GROUP_NAMES[d['group'][i]] if d['group'][i] < 5 else d['group'][i]}, client0={bool(d['client0'][i])}")
    for k in COMPS + ("actual", "valid"):
        print(f"  {k:9s}", np.round(d[k][i].astype(float), 1).tolist())


def main():
    w = show_json()
    scan_code()
    data = load_selection()
    describe_files(data)
    gw_pub, dw_pub = published_weights(w)
    all_origins = SELECT
    val = list(OLD_VAL)
    non_val = [o for o in SELECT if o not in OLD_VAL]
    eq = {c: 0.25 for c in COMPS}

    variants = {}
    variants["(a) trọng số công bố"] = blend_predictions(data, all_origins, gw_pub, dw_pub)
    variants["(b) bốn thành phần đều nhau"] = blend_predictions(data, all_origins, {c: eq for c in range(5)}, eq)
    variants["(c) chỉ GBM"] = blend_predictions(data, all_origins, {c: {"gbm": 1.0} for c in range(5)}, {"gbm": 1.0})
    gw_d = fit_group_weights(data, all_origins, single=True)
    variants["(d) thành phần đơn tốt nhất mỗi nhóm [in-sample]"] = blend_predictions(data, all_origins, gw_d, dw_pub)
    gw_e = fit_group_weights(data, all_origins)
    variants["(e) tối ưu theo nhóm, lưới 0,1 [in-sample, cận trên lạc quan]"] = blend_predictions(data, all_origins, gw_e, dw_pub)

    print("\n=== 2b. Bảng headroom (VN1, MAE, bias, %), chỉ trên mốc chọn 66..118 ===")
    print("Giá trị là trung bình theo mốc. Nhóm dormant/no_price/chua_ra_mat luôn dùng trọng số chung công bố ở (d) và (e).")
    print("Bốn mốc xác thực cũ 79,92,105,118 nằm trong 29 mốc chọn, nên (d) và (e) đều là in-sample ở cả hai cột.")
    print("| Phương án | Chọn MAE | Chọn bias | Chọn VN1 | Xác thực cũ MAE | Xác thực cũ bias | Xác thực cũ VN1 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, pred in variants.items():
        row(name, per_origin_scores(data, pred, all_origins), per_origin_scores(data, pred, val))
    print("Trọng số (d):", fmt(gw_d))
    print("Trọng số (e):", fmt(gw_e))
    print("Số mốc:", len(all_origins), "chọn;", len(val), "xác thực cũ;", len(non_val), "mốc chọn ngoài xác thực cũ")

    print("\nTheo nhóm, VN1 trên 29 mốc chọn (nhóm có quy mô nhỏ nên nhiễu hơn):")
    print("| Nhóm | (a) | (b) | (c) | (d) | (e) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for code, gname in enumerate(GROUP_NAMES):
        cells = [per_origin_scores(data, p, all_origins, lambda d, c=code: d["group"] == c)["vn1"] for p in variants.values()]
        print(f"| {gname} | " + " | ".join(f"{x:.2f}" for x in cells) + " |")

    print("\n=== 2c. Mốc chọn ngoài xác thực cũ (25 mốc): kiểm tra trọng số công bố trên dữ liệu nó có thể chưa thấy ===")
    print("| Phương án | MAE | Bias | VN1 |")
    print("| --- | ---: | ---: | ---: |")
    for name in list(variants)[:3]:
        s = per_origin_scores(data, variants[name], non_val)
        print(f"| {name} | {s['mae']:.2f} | {s['bias']:+.2f} | {s['vn1']:.2f} |")

    print("\n=== 2d. Kiểm tra chia theo thời gian (khớp trên một nửa, chấm trên nửa còn lại) ===")
    print("Chia A (theo yêu cầu): khớp 66-92, chấm 94-118, và ngược lại. Hai nửa có cửa sổ 13 tuần chồng lấp ở biên.")
    print("Chia B (có khoảng cách 13 tuần, sạch hơn): khớp mốc <=92, chấm mốc >=105, và ngược lại (khớp >=105, chấm <=92).")
    splits = {
        "A: khớp 66-92 -> chấm 94-118": ([o for o in SELECT if o <= 92], [o for o in SELECT if o >= 94]),
        "A: khớp 94-118 -> chấm 66-92": ([o for o in SELECT if o >= 94], [o for o in SELECT if o <= 92]),
        "B: khớp <=92 -> chấm >=105": ([o for o in SELECT if o <= 92], [o for o in SELECT if o >= 105]),
        "B: khớp >=105 -> chấm <=92": ([o for o in SELECT if o >= 105], [o for o in SELECT if o <= 92]),
    }
    print("| Chia | Số mốc khớp/chấm | (a) công bố | (c) GBM | (d) đơn tốt nhất | (e) lưới 0,1 | (e) trừ (a) | (e) trừ (c) |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, (fit_o, test_o) in splits.items():
        gd = fit_group_weights(data, fit_o, single=True)
        ge = fit_group_weights(data, fit_o)
        res = {}
        res["a"] = per_origin_scores(data, blend_predictions(data, test_o, gw_pub, dw_pub), test_o)
        res["c"] = per_origin_scores(data, blend_predictions(data, test_o, {c: {"gbm": 1.0} for c in range(5)}, {"gbm": 1.0}), test_o)
        res["d"] = per_origin_scores(data, blend_predictions(data, test_o, gd, dw_pub), test_o)
        res["e"] = per_origin_scores(data, blend_predictions(data, test_o, ge, dw_pub), test_o)
        print(f"| {name} | {len(fit_o)}/{len(test_o)} | {res['a']['vn1']:.2f} | {res['c']['vn1']:.2f} | {res['d']['vn1']:.2f} "
              f"| {res['e']['vn1']:.2f} | {res['e']['vn1'] - res['a']['vn1']:+.2f} | {res['e']['vn1'] - res['c']['vn1']:+.2f} |")
        print(f"|   trọng số (e) khớp được | {fmt(ge)} |")
    print("Ghi chú: (e) trừ (a) âm nghĩa là trọng số khớp ở nửa kia tốt hơn trọng số công bố trên nửa chấm.")
    print("Trọng số công bố có thể đã nhìn thấy bốn mốc xác thực cũ 79,92,105,118 nằm ở cả hai nửa, nên (a) không hoàn toàn out-of-sample.")
    reproduce_on_old_validation(data, w)


if __name__ == "__main__":
    main()
