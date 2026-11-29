"""Diagnose and calibrate top-contributor forecasts on Kaggle CPU.

Do not retrain models. Use only the 57 saved baseline forecasts, blend weights,
and synchronized VN1 demo data.
"""
from __future__ import annotations

import glob
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(os.environ.get("VN1_CALIBRATION_OUT", "/kaggle/working/top_contributor_calibration"))
OUT.mkdir(parents=True, exist_ok=True)
H = 13
BLOCKS = (66, 79, 92, 105, 118, 131, 144, 157, 170)
ORIGINS = tuple(sorted({o for b in BLOCKS for o in range(b, b + 13, 2) if o + H <= 183}))
OLD_VAL = (79, 92, 105, 118)
OLD_TEST = (131, 144, 157, 170)
SELECT = tuple(o for o in ORIGINS if o <= 118)
CONFIRM = tuple(o for o in ORIGINS if o >= 131)
SPLITS = {
    "old_validation_2022": OLD_VAL,
    "old_test_2023": OLD_TEST,
    "new_selection": SELECT,
    "new_confirmation": CONFIRM,
}
CALIBRATION_PROTOCOLS = {
    "old": {"fit": OLD_VAL, "evaluate": {"old_validation_2022": OLD_VAL, "old_test_2023": OLD_TEST}},
    "new": {"fit": SELECT, "evaluate": {"new_selection": SELECT, "new_confirmation": CONFIRM}},
}
TARGET_CLIENTS = (18, 14, 21, 5)
DIAGNOSTIC_CLIENTS = (0, 18, 14, 21, 5, 38, 41, 22)
CONTROL_CLIENT = 38
SCALE_BOUNDS = (0.0, 3.0)
EXPECTED_SOURCE_SHA256 = "1028A28AA64DEE8588F93F24CF3F9BE5D895F8213ECAE1B22A26A559E6F99736"
EXPECTED_MEMBER_SHA256 = {
    "clean/vn1_long.parquet": "f7a328f23d183f5bb32e951bb16dbeda2e72247b592177af3ee46b0618cc5ded",
    "mo_hinh/trong_so_tron.json": "7c3d69dd4b8f2ebebce43a8eae2cf6d00c8823a75a6fe27bb9e0bdaed3445c4b",
    "mo_hinh/thong_tin_mo_hinh.json": "683fdade3c1c6ffa73fe589951dafab874afe02103983f565a2ad7628bb547f6",
}

assert len(ORIGINS) == 57 and len(OLD_VAL) == len(OLD_TEST) == 4
assert len(SELECT) == 29 and len(CONFIRM) == 22
assert set(OLD_VAL).isdisjoint(OLD_TEST) and set(SELECT).isdisjoint(CONFIRM)


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def locate_inputs():
    explicit_bundle = os.environ.get("VN1_SOURCE_BUNDLE")
    explicit_baseline = os.environ.get("VN1_FINAL_BASELINE_DIR")
    if explicit_bundle and explicit_baseline:
        source_bundle, baseline_dir = Path(explicit_bundle), Path(explicit_baseline)
        assert source_bundle.is_file() and baseline_dir.is_dir()
        files = sorted(int(p.stem[1:]) for p in baseline_dir.glob("o*.npz"))
        assert tuple(files) == ORIGINS, f"Mốc baseline thiếu/thừa: {files}"
        result_path = baseline_dir.parent / "results.json"
        assert result_path.exists(), f"Thiếu metadata baseline: {result_path}"
        baseline_result = json.loads(result_path.read_text(encoding="utf-8"))
        assert baseline_result["status"] == "complete"
        assert baseline_result["seed"] == 0 and baseline_result["sklearn"] == "1.8.0"
        return source_bundle, baseline_dir, baseline_result
    inputs = Path("/kaggle/input")
    zips = [Path(p) for p in glob.glob(str(inputs / "**" / "bundle.zip"), recursive=True)
            if "final-baseline-source" in p]
    assert len(zips) == 1, f"Cần đúng 1 bundle baseline source, tìm thấy: {zips}"
    baseline_files = [Path(p) for p in glob.glob(
        str(inputs / "**" / "baseline_tron_nhom" / "du_bao" / "o66.npz"), recursive=True)]
    assert len(baseline_files) == 1, f"Cần đúng 1 output kernel baseline, tìm thấy: {baseline_files}"
    baseline_dir = baseline_files[0].parent
    found = sorted(int(Path(p).stem[1:]) for p in baseline_dir.glob("o*.npz"))
    assert tuple(found) == ORIGINS, f"Mốc baseline thiếu/thừa: {found}"
    result_path = baseline_dir.parent / "results.json"
    assert result_path.exists(), f"Thiếu metadata baseline: {result_path}"
    baseline_result = json.loads(result_path.read_text(encoding="utf-8"))
    assert baseline_result["status"] == "complete"
    assert baseline_result["seed"] == 0 and baseline_result["sklearn"] == "1.8.0"
    return zips[0], baseline_dir, baseline_result


def load_package(bundle_zip: Path):
    with zipfile.ZipFile(bundle_zip) as z:
        names = set(z.namelist())
        prefix = "VN1/" if "VN1/clean/vn1_long.parquet" in names else ""
        required = {prefix + "clean/vn1_long.parquet", prefix + "mo_hinh/trong_so_tron.json",
                    prefix + "mo_hinh/thong_tin_mo_hinh.json"}
        assert required <= names, f"Thiếu file trong gói baseline: {required - names}"
        import hashlib
        # Kaggle's source bundle contains the synchronized inner files. Verify the
        # original package hash through its published protocol metadata instead of
        # pretending this extracted subset is the original archive.
        weights = json.loads(z.read(prefix + "mo_hinh/trong_so_tron.json"))
        info = json.loads(z.read(prefix + "mo_hinh/thong_tin_mo_hinh.json"))
        member_bytes = {
            "clean/vn1_long.parquet": z.read(prefix + "clean/vn1_long.parquet"),
            "mo_hinh/trong_so_tron.json": z.read(prefix + "mo_hinh/trong_so_tron.json"),
            "mo_hinh/thong_tin_mo_hinh.json": z.read(prefix + "mo_hinh/thong_tin_mo_hinh.json"),
        }
        import hashlib
        for member, content in member_bytes.items():
            actual_hash = hashlib.sha256(content).hexdigest()
            assert actual_hash == EXPECTED_MEMBER_SHA256[member], f"Hash gói demo sai ở {member}: {actual_hash}"
        frame = pd.read_parquet(io.BytesIO(member_bytes["clean/vn1_long.parquet"]))
    assert 0 < frame.shape[0] < 15053 * 183, frame.shape
    assert frame["unique_id"].nunique() == 15053
    assert frame["week"].nunique() == 183
    assert info["so_chuoi"] == 15053
    return frame, weights, info


def score(pred, actual, valid, row_mask=None, cell_mask=None):
    use = valid.copy()
    if row_mask is not None:
        use &= row_mask[:, None]
    if cell_mask is not None:
        use &= cell_mask
    denominator = float(np.where(use, actual, 0.0).sum(dtype=np.float64))
    if denominator <= 0:
        return None
    err = np.where(use, pred.astype(np.float64) - actual.astype(np.float64), 0.0)
    mae = float(np.abs(err).sum(dtype=np.float64) / denominator * 100)
    bias = float(err.sum(dtype=np.float64) / denominator * 100)
    return {"mae": mae, "bias": bias, "vn1": mae + abs(bias),
            "doanh_thu_thuc": denominator, "so_o_hop_le": int(use.sum())}


def blend(z, weights):
    components = {"gbm": z["gbm"].astype(np.float64),
                  "C2": z["chronos2"].astype(np.float64),
                  "naive": z["naive"].astype(np.float64),
                  "tsb_a0.2": z["tsb"].astype(np.float64)}
    result = sum(float(w) * components[k] for k, w in weights["chung"].items())
    group_names = ("smooth", "erratic", "intermittent", "lumpy", "new")
    for code, name in enumerate(group_names):
        mask = z["group"] == code
        for k, w in weights["theo_nhom"][name].items():
            result[mask] = sum(float(ww) * components[kk][mask]
                               for kk, ww in weights["theo_nhom"][name].items())
    assert result.shape == (15053, H) and np.all(np.isfinite(result))
    return result, components


def split_metric(predictions, records, origins, row_masks, trusted_client0=True):
    per_origin = {key: [] for key in row_masks}
    for origin in origins:
        z = records[origin]
        for name, mask in row_masks.items():
            if name == "client0" and trusted_client0 and origin < 138:
                continue
            value = score(predictions[origin], z["actual"], z["valid"], mask)
            if value is not None:
                per_origin[name].append(value)
    output = {}
    for name, values in per_origin.items():
        if not values:
            output[name] = None
            continue
        output[name] = {k: float(np.mean([v[k] for v in values]))
                        for k in ("mae", "bias", "vn1")}
        output[name]["so_moc"] = len(values)
    return output


def scalar_objective(scale, records, predictions, origins, target_mask):
    values = []
    for origin in origins:
        z = records[origin]
        candidate = predictions[origin].copy()
        candidate[target_mask] *= scale
        metric = score(candidate, z["actual"], z["valid"], target_mask)
        if metric is None:
            raise AssertionError(f"Client không có doanh thu hợp lệ tại mốc {origin}")
        values.append(metric["vn1"])
    return float(np.mean(values))


def fit_scalar(records, predictions, origins, target_mask):
    """Exhaustive prescribed grid 0.00..3.00 by 0.01; exact tie rule near 1."""
    assert origins and all(o in predictions for o in origins)
    grid = np.round(np.arange(0.0, 3.0001, 0.01), 2)
    objective = np.zeros(len(grid), dtype=np.float64)
    for origin in origins:
        z = records[origin]
        use = z["valid"].astype(bool) & target_mask[:, None]
        y = z["actual"].astype(np.float64)[use]
        p = predictions[origin].astype(np.float64)[use]
        denominator = float(y.sum(dtype=np.float64))
        assert denominator > 0, (origin, "no positive client revenue")
        error = grid[:, None] * p[None, :] - y[None, :]
        objective += (np.abs(error).sum(axis=1, dtype=np.float64)
                      + np.abs(error.sum(axis=1, dtype=np.float64))) / denominator * 100
    objective /= len(origins)
    best_value = float(objective.min())
    tied = np.flatnonzero(np.isclose(objective, best_value, rtol=0, atol=1e-10))
    best_index = min(tied.tolist(), key=lambda i: (abs(float(grid[i]) - 1.0), float(grid[i])))
    return float(grid[best_index]), float(objective[best_index]), True


def diagnostic_rows(records, predictions, components, client_by_id, wh_by_id, product_by_id):
    rows_origin, rows_horizon, rows_dimension, rows_component = [], [], [], []
    for origin in ORIGINS:
        z = records[origin]
        for client in DIAGNOSTIC_CLIENTS:
            if client == 0 and origin < 138:
                # Before this cutoff, flat-period labels are untrusted for
                # standalone Client 0 scores; omit rather than score as valid.
                continue
            idx = np.flatnonzero(client_by_id == client)
            actual, valid = z["actual"][idx], z["valid"][idx].astype(bool)
            for name, p in [("blend", predictions[origin]), *components[origin].items()]:
                p_client = p[idx]
                metric = score(p_client, actual, valid)
                rows_origin.append({"origin": origin, "client": client, "model": name, **(metric or {})})
                for h in range(H):
                    hv = score(p_client[:, h:h + 1], actual[:, h:h + 1], valid[:, h:h + 1])
                    rows_horizon.append({"origin": origin, "client": client, "horizon": h + 1,
                                         "model": name, **(hv or {})})

        # Detailed blended forecast errors by warehouse and product for eight
        # named clients, by origin. All dimensions come from the synchronized
        # long parquet and are verified against the ID convention below.
        p = predictions[origin]
        for dimension, codes in (("warehouse", wh_by_id), ("product", product_by_id)):
            for client in DIAGNOSTIC_CLIENTS:
                if client == 0 and origin < 138:
                    continue
                idx = np.flatnonzero(client_by_id == client)
                category_codes = codes[idx]
                actual, valid = z["actual"][idx], z["valid"][idx].astype(bool)
                err = np.where(valid, p[idx].astype(np.float64) - actual.astype(np.float64), 0.0)
                revenue = np.where(valid, actual, 0.0).sum(axis=1, dtype=np.float64)
                absolute = np.abs(err).sum(axis=1, dtype=np.float64)
                signed = err.sum(axis=1, dtype=np.float64)
                totals = np.bincount(category_codes, weights=revenue)
                absolutes = np.bincount(category_codes, weights=absolute)
                signed_totals = np.bincount(category_codes, weights=signed)
                counts = np.bincount(category_codes, weights=valid.sum(axis=1))
                for code in np.unique(category_codes):
                    denominator = totals[code]
                    if denominator <= 0:
                        continue
                    mae = float(absolutes[code] / denominator * 100)
                    bias = float(signed_totals[code] / denominator * 100)
                    rows_dimension.append({"origin": origin, "client": client,
                                           "dimension": dimension, "code": int(code),
                                           "mae": mae, "bias": bias, "vn1": mae + abs(bias),
                                           "doanh_thu_thuc": float(denominator),
                                           "so_o_hop_le": int(counts[code])})

        # A component comparison pooled by client and origin, same labels/mask.
        for client in DIAGNOSTIC_CLIENTS:
            if client == 0 and origin < 138:
                continue
            idx = np.flatnonzero(client_by_id == client)
            for name, p_component in [("blend", p), *components[origin].items()]:
                metric = score(p_component[idx], z["actual"][idx], z["valid"][idx])
                if metric is not None:
                    rows_component.append({"origin": origin, "client": client,
                                           "component": name, **metric})
    return rows_origin, rows_horizon, rows_dimension, rows_component


def main():
    bundle_zip, baseline_dir, baseline_result = locate_inputs()
    print("Đã tìm đúng gói baseline và output kernel.", flush=True)
    frame, weights, info = load_package(bundle_zip)
    ids = np.sort(frame["unique_id"].unique())
    metadata = frame.sort_values(["unique_id", "week"]).drop_duplicates("unique_id")
    metadata = metadata.set_index("unique_id").reindex(ids)
    client_by_id = metadata["client"].to_numpy(dtype=np.int64)
    wh_by_id = metadata["warehouse"].to_numpy(dtype=np.int64)
    product_by_id = metadata["product"].to_numpy(dtype=np.int64)
    assert len(ids) == 15053 and len(client_by_id) == 15053
    assert np.array_equal(np.array([int(x.split("_")[0]) for x in ids]), client_by_id)
    weeks = np.sort(pd.to_datetime(frame["week"].unique()))
    assert len(weeks) == 183

    # Rebuild package labels in baseline row order to prove ID and horizon alignment.
    frame = frame.copy()
    frame["week"] = pd.to_datetime(frame["week"])
    actual_matrix = frame.pivot(index="unique_id", columns="week", values="revenue").reindex(index=ids, columns=weeks).fillna(0).to_numpy(dtype=np.float64)
    flat_matrix = frame.pivot(index="unique_id", columns="week", values="is_flat_period").reindex(index=ids, columns=weeks).fillna(False).to_numpy(dtype=bool)

    records, predictions, components = {}, {}, {}
    expected_keys = {"gbm", "chronos2", "naive", "tsb", "group", "client0", "actual", "valid"}
    for origin in ORIGINS:
        path = baseline_dir / f"o{origin}.npz"
        with np.load(path) as z:
            assert set(z.files) == expected_keys, (origin, z.files)
            rec = {k: z[k] for k in expected_keys}
        assert rec["actual"].shape == (15053, H) and rec["valid"].shape == (15053, H), origin
        assert rec["group"].shape == (15053,) and rec["client0"].shape == (15053,), origin
        assert np.array_equal(rec["client0"].astype(bool), client_by_id == 0), f"ID mask lệch mốc {origin}"
        assert np.array_equal(rec["valid"].astype(bool), ~flat_matrix[:, origin:origin + H]), f"valid mask lệch mốc {origin}"
        # Archives store targets as float32, so compare against the exact cast
        # used when writing the frozen baseline NPZ (rather than full float64).
        expected_actual = actual_matrix[:, origin:origin + H].astype(rec["actual"].dtype)
        assert np.array_equal(rec["actual"], expected_actual), f"Nhãn lệch mốc {origin}"
        pred, parts = blend(rec, weights)
        records[origin], predictions[origin], components[origin] = rec, pred, parts

    # Alignment and protocol-level integrity gates; baseline predictions were
    # generated with sklearn 1.8.0/seed 0 at each origin (see package report).
    all_origins_in_bundle = tuple(sorted(int(p.stem[1:]) for p in baseline_dir.glob("o*.npz")))
    assert all_origins_in_bundle == ORIGINS
    assert info["so_chuoi"] == 15053
    assert weights["chung"] and weights["theo_nhom"]
    row_masks = {
        "all": np.ones(len(ids), dtype=bool),
        "client0": client_by_id == 0,
        "45_clients": client_by_id != 0,
        "control_client38": client_by_id == CONTROL_CLIENT,
        "control_client41": client_by_id == 41,
        "control_client22": client_by_id == 22,
    }
    for client in TARGET_CLIENTS:
        row_masks[f"client{client}"] = client_by_id == client

    # Baseline values are recomputed from exact saved float32 component arrays,
    # so every before/after comparison uses identical mốc, masks and blend.
    baseline_rows = {}
    for split, origins in SPLITS.items():
        baseline_rows[split] = split_metric(predictions, records, origins, row_masks)

    # Verify every reconstructed blend score against the exact baseline job's
    # per-origin row. Differences only come from float32 serialization in NPZ.
    archived_rows = {int(row["moc"]): row for row in baseline_result["rows"]}
    assert set(archived_rows) == set(ORIGINS)
    origin_validation = []
    for origin in ORIGINS:
        z = records[origin]
        checks = {"all": np.ones(len(ids), dtype=bool), "45_clients": row_masks["45_clients"]}
        if origin >= 138:
            checks["client0"] = row_masks["client0"]
        current = {}
        for name, mask in checks.items():
            current[name] = score(predictions[origin], z["actual"], z["valid"], mask)
            stored_name = {"all": "tat_ca", "45_clients": "45_client_khac", "client0": "client0"}[name]
            stored = archived_rows[origin][stored_name]
            assert stored is not None and current[name] is not None
            for metric_name in ("mae", "bias", "vn1"):
                difference = abs(current[name][metric_name] - stored[metric_name])
                assert difference <= 0.03, (origin, name, metric_name, difference)
        origin_validation.append({"origin": origin, "validations": current})
    # The bundled protocol reports these as useful reproduction gates, with
    # small tolerance for float32 archive storage.
    assert abs(baseline_rows["old_test_2023"]["all"]["vn1"] - 52.14) < 0.03
    assert abs(baseline_rows["new_confirmation"]["all"]["vn1"] - 50.47) < 0.03

    calibrations = {}
    for protocol_name, protocol in CALIBRATION_PROTOCOLS.items():
        fit_origins = protocol["fit"]
        calibrations[protocol_name] = {}
        for client in TARGET_CLIENTS:
            mask = client_by_id == client
            scalar, fit_vn1, converged = fit_scalar(records, predictions, fit_origins, mask)
            calibrations[protocol_name][client] = {
                "scalar": scalar, "fit_vn1": fit_vn1, "fit_origins": list(fit_origins),
                "optimizer_success": converged,
            }

    experiment_summaries = {}
    for protocol_name, protocol in CALIBRATION_PROTOCOLS.items():
        for client in TARGET_CLIENTS:
            scalar = calibrations[protocol_name][client]["scalar"]
            adjusted = {}
            target_mask = client_by_id == client
            for origin in ORIGINS:
                candidate = predictions[origin].copy()
                candidate[target_mask] *= scalar
                adjusted[origin] = candidate
            experiment_name = f"{protocol_name}_client{client}_scalar"
            experiment_summaries[experiment_name] = {
                "protocol": protocol_name, "target_client": client,
                "only_change": f"Nhân dự báo trộn của Client {client} với hệ số {scalar:.8f}; mọi client khác giữ nguyên.",
                "selection": calibrations[protocol_name][client],
                "evaluations": {},
            }
            for split in protocol["evaluate"]:
                origins = protocol["evaluate"][split]
                before = split_metric(predictions, records, origins, row_masks)
                after = split_metric(adjusted, records, origins, row_masks)
                experiment_summaries[experiment_name]["evaluations"][split] = {
                    "before": before, "after": after,
                    "delta_vn1_percentage_points": {
                        k: (None if before[k] is None or after[k] is None else after[k]["vn1"] - before[k]["vn1"])
                        for k in row_masks
                    },
                }

    detailed = diagnostic_rows(records, predictions, components,
                               client_by_id, wh_by_id, product_by_id)
    diagnostic_names = ("by_origin", "by_horizon", "by_warehouse_product", "by_model_component")
    diagnostic_cols = (
        ["origin", "client", "model", "mae", "bias", "vn1", "doanh_thu_thuc", "so_o_hop_le"],
        ["origin", "client", "horizon", "model", "mae", "bias", "vn1", "doanh_thu_thuc", "so_o_hop_le"],
        ["origin", "client", "dimension", "code", "mae", "bias", "vn1", "doanh_thu_thuc", "so_o_hop_le"],
        ["origin", "client", "component", "mae", "bias", "vn1", "doanh_thu_thuc", "so_o_hop_le"],
    )
    for name, rows, cols in zip(diagnostic_names, detailed, diagnostic_cols):
        pd.DataFrame(rows).reindex(columns=cols).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")

    result = {
        "status": "complete", "method": "posthoc client-specific scalar calibration on frozen group-blend baseline",
        "data_source": "results/goi_demo_VN1.zip synchronized package; baseline kernel output NPZ",
        "reported_package_sha256": EXPECTED_SOURCE_SHA256,
        "verified_package_member_sha256": EXPECTED_MEMBER_SHA256,
        "package_info": {"series": len(ids), "weeks": len(weeks), "horizon": H,
                         "scikit_learn_baseline": baseline_result["sklearn"], "seed": baseline_result["seed"],
                         "note": "Không huấn luyện lại; dùng dự báo baseline đã lưu."},
        "origins": {"all": list(ORIGINS), "old_validation_2022": list(OLD_VAL),
                    "old_test_2023": list(OLD_TEST), "new_selection": list(SELECT),
                    "new_confirmation": list(CONFIRM)},
        "calibration": {"targets": list(TARGET_CLIENTS), "controls": [CONTROL_CLIENT],
                        "bounds": list(SCALE_BOUNDS), "grid_step": 0.01,
                        "objective": "mean per-origin VN1 on fit origins; exhaustive grid with nearest-1 tie break",
                        "protocols": calibrations},
        "baseline": baseline_rows,
        "baseline_per_origin_archive_validation": {
            "tolerance_percentage_points": 0.03, "verified_origins": len(origin_validation),
            "verified_groups": ["all", "45_clients", "client0_from_origin_138"],
        },
        "experiments": experiment_summaries,
        "diagnostic_outputs": [f"{name}.csv" for name in diagnostic_names],
    }
    write_json(OUT / "results.json", result)
    write_summary(result, OUT / "summary_vi.md")
    print("ĐÃ HOÀN THÀNH JOB CHẨN ĐOÁN VÀ HIỆU CHỈNH.", flush=True)
    print(json.dumps({"baseline": baseline_rows, "calibration": calibrations,
                      "experiment_names": list(experiment_summaries)}, ensure_ascii=False), flush=True)
    print(f"Kết quả tại {OUT}", flush=True)


def write_summary(result, path):
    lines = [
        "# Chẩn đoán top contributors và hiệu chỉnh hệ số riêng",
        "",
        "Job dùng CPU Kaggle, không huấn luyện lại mô hình. Mọi dự báo baseline được đọc từ 57 NPZ đã lưu.",
        "Dữ liệu, ID, mặt nạ hợp lệ, nhãn và trọng số trộn được xác minh với gói demo VN1 đồng bộ.",
        "",
        "## Giao thức",
        "",
        "- Đối chứng cũ: fit hệ số riêng trên 4 mốc xác thực 2022, khóa hệ số, đánh giá trên 4 mốc kiểm tra 2023.",
        "- Đối chứng mới: fit riêng hệ số trên 29 mốc chọn, khóa hệ số, đánh giá trên 22 mốc xác nhận.",
        "- Mỗi biến thể chỉ nhân dự báo trộn của một client mục tiêu với một hệ số; không ghép hiệu chỉnh nhiều client.",
        "- Hệ số được quét lưới [0, 3] bước 0,01, tối thiểu hóa trung bình VN1 theo từng mốc trên tập fit; nếu hòa chọn hệ số gần 1 nhất.",
        "- Client 0 chỉ được chấm riêng từ mốc 138 trở đi; score toàn bộ vẫn dùng cùng valid mask baseline.",
        "- Client 38, 41 và 22 là đối chứng bất biến. Client 0 được giữ làm chẩn đoán/tham chiếu, không hiệu chỉnh trong job này.",
        "- Báo cáo này lưu cả MAE, bias và VN1; bảng Trước/Sau gộp bên dưới dùng trung bình metric theo mốc.",
        "",
        "## Baseline được tính lại từ cùng NPZ",
        "",
        "| Tập | VN1 toàn bộ | Client 0 | 45 client khác | Client 38 |",
        "|---|---:|---:|---:|---:|",
    ]
    mapping = [("old_validation_2022", "Cũ, xác thực 2022"), ("old_test_2023", "Cũ, kiểm tra 2023"),
               ("new_selection", "Mới, chọn"), ("new_confirmation", "Mới, xác nhận")]
    for key, label in mapping:
        values = result["baseline"][key]
        def fmt(v): return "không đủ nhãn" if v is None else f"{v['vn1']:.2f}%"
        lines.append(f"| {label} | {fmt(values['all'])} | {fmt(values['client0'])} | {fmt(values['45_clients'])} | {fmt(values['control_client38'])} |")
    for protocol_name, protocol in result["calibration"]["protocols"].items():
        lines += ["", f"## Hiệu chỉnh theo giao thức {protocol_name}", "",
                  "| Client | Hệ số khóa | VN1 fit | Nguồn fit |", "|---:|---:|---:|---|"]
        for client in TARGET_CLIENTS:
            item = protocol[client]
            lines.append(f"| {client} | {item['scalar']:.8f} | {item['fit_vn1']:.2f}% | {len(item['fit_origins'])} mốc chỉ dùng để fit |")
        lines += ["", "### Trước/Sau theo biến thể", ""]
        for client in TARGET_CLIENTS:
            name = f"{protocol_name}_client{client}_scalar"
            item = result["experiments"][name]
            lines += [f"#### Client {client}", "",
                      "| Metric | Trước | Sau |", "|---|---:|---:|"]
            for split, evaluation in item["evaluations"].items():
                b, a = evaluation["before"], evaluation["after"]
                metric_rows = [("VN1 toàn bộ", "all", "vn1"), ("MAE toàn bộ", "all", "mae"),
                               ("Bias toàn bộ", "all", "bias"),
                               (f"VN1 Client {client}", f"client{client}", "vn1"),
                               (f"MAE Client {client}", f"client{client}", "mae"),
                               (f"Bias Client {client}", f"client{client}", "bias"),
                               ("VN1 Client 0", "client0", "vn1"),
                               ("VN1 45 client khác", "45_clients", "vn1"),
                               ("VN1 Client 38 (đối chứng)", "control_client38", "vn1"),
                               ("VN1 Client 41 (đối chứng)", "control_client41", "vn1"),
                               ("VN1 Client 22 (đối chứng)", "control_client22", "vn1")]
                for metric_name, metric_key, field in metric_rows:
                    bv, av = b[metric_key], a[metric_key]
                    valb = "không đủ nhãn" if bv is None else f"{bv[field]:.2f}%"
                    vala = "không đủ nhãn" if av is None else f"{av[field]:.2f}%"
                    lines.append(f"| {split} - {metric_name} | {valb} | {vala} |")
            lines.append("")
    lines += ["## File chẩn đoán", "",
              "- `by_origin.csv`: sai số mỗi mốc cho client 0, 18, 14, 21, 5, 38 theo blend và từng thành phần.",
              "- `by_horizon.csv`: sai số theo horizon 1–13 tuần, theo client, mốc và mô hình.",
              "- `by_warehouse_product.csv`: sai số blend theo kho/sản phẩm từng client và mốc.",
              "- `by_model_component.csv`: thành phần GBM, Chronos-2, Naive, TSB và blend theo mốc/client.",
              "",
              "Các đánh giá tập fit là mô tả in-sample của hệ số đã chọn; chỉ old test và new confirmation là holdout tương ứng.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
