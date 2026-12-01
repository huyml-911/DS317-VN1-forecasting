"""Score only the permitted E13 B1 selection and old-validation origins."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np


HORIZON = 13
MAX_ORIGIN = 117
TARGET_CUTOFF = np.datetime64("2022-12-26")
SEEDS = (0, 1, 2)
FOLD_F_ORIGINS = (66, 68, 70, 72, 74, 76, 78, 79, 105, 107, 109, 111, 113, 115, 117)
SELECTION_EXPECTED = (
    66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91,
    92, 94, 96, 98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117,
)
OLD_VALIDATION_EXPECTED = (79, 92, 105)
GROUP_NAMES = ("smooth", "erratic", "intermittent", "lumpy", "new")
VARIANTS = ("before", "R")
REQUIRED_SHARED = ("c2", "naive", "tsb", "group", "actual", "valid")


class UnsafeInput(ValueError):
    """Raised when an input violates the allowlist or artifact contract."""


def allowed_target_dates(origin: int) -> np.ndarray:
    """Derive dates only for an allowlisted origin, anchored at week index 129."""
    if isinstance(origin, bool) or not isinstance(origin, int) or not 66 <= origin <= MAX_ORIGIN:
        raise UnsafeInput(f"Origin {origin!r} is outside the allowed range 66..117")
    if origin + HORIZON - 1 > 129:
        raise UnsafeInput(f"Origin {origin} includes target indices after the allowed cutoff")
    cutoff = dt.date.fromisoformat("2022-12-26")
    dates = np.array([np.datetime64(cutoff - dt.timedelta(weeks=129 - i))
                      for i in range(origin, origin + HORIZON)])
    if np.any(dates > TARGET_CUTOFF) or np.isnat(dates).any():
        raise UnsafeInput(f"Origin {origin} includes invalid or post-cutoff target dates")
    return dates


def allowed_path(root: Path, relative: Path) -> Path:
    """Resolve a single allowlisted path without following a symlink."""
    path = root / relative
    if path.is_symlink():
        raise UnsafeInput(f"Symlink input refused: {relative.as_posix()}")
    resolved_root = root.resolve(strict=True)
    resolved = path.resolve(strict=False)
    if resolved_root not in resolved.parents:
        raise UnsafeInput(f"Input escapes the selected output folder: {relative.as_posix()}")
    return path


def load_array(path: Path, required: tuple[str, ...]) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        missing = set(required) - set(archive.files)
        if missing:
            raise UnsafeInput(f"{path.name} is missing required arrays: {sorted(missing)}")
        return {name: np.asarray(archive[name]) for name in required}


def blend(shared: dict[str, np.ndarray], gbm: np.ndarray, weights: dict) -> np.ndarray:
    parts = {"gbm": gbm, "C2": shared["c2"].astype(np.float64),
             "naive": shared["naive"].astype(np.float64), "tsb_a0.2": shared["tsb"].astype(np.float64)}
    result = sum(float(w) * parts[name] for name, w in weights["chung"].items())
    group = shared["group"]
    for code, group_name in enumerate(GROUP_NAMES):
        mask = group == code
        if mask.any():
            result[mask] = sum(float(w) * parts[name][mask]
                               for name, w in weights["theo_nhom"][group_name].items())
    if result.ndim != 2 or result.shape[1] != HORIZON:
        raise UnsafeInput("Blended forecast shape must be (series, 13)")
    if not np.isfinite(result).all() or (result < 0).any():
        raise UnsafeInput("Forecasts must be finite and non-negative")
    return result


def score_scope(prediction: np.ndarray, shared: dict[str, np.ndarray], scope: np.ndarray,
                week_mask: np.ndarray | None = None) -> dict[str, float] | None:
    actual = shared["actual"].astype(np.float64)
    valid = shared["valid"].astype(bool) & scope[:, None]
    if week_mask is not None:
        valid &= week_mask[None, :]
    denominator = float(actual[valid].sum())
    if not math.isfinite(denominator) or denominator <= 0:
        return None
    error = prediction - actual
    mae = float(np.abs(error[valid]).sum() / denominator * 100.0)
    bias = float(error[valid].sum() / denominator * 100.0)
    return {"mae": mae, "bias": bias, "vn1": mae + abs(bias)}


def mean_scores(rows: list[dict[str, float] | None]) -> dict[str, float] | None:
    present = [row for row in rows if row is not None]
    if not present:
        return None
    return {key: float(np.mean([row[key] for row in present])) for key in ("mae", "bias", "vn1")}


def origin_files(root: Path, origin: int, seed: int) -> dict[str, Path]:
    # Exact paths only: no recursive discovery and no access to origin 118 or later.
    return {
        "shared": allowed_path(root, Path("shared") / f"o{origin}.npz"),
        "before": allowed_path(root, Path("variants") / "before" / f"seed{seed}" / f"o{origin}.npz"),
        "R": allowed_path(root, Path("variants") / "R" / f"seed{seed}" / f"o{origin}.npz"),
    }


def quarter_score_rows(cohort: str, origins: tuple[int, ...], paired_by_seed: dict,
                       scope_name: str, scope: np.ndarray) -> list[dict]:
    quarters = sorted({(str(date)[:4], (int(str(date)[5:7]) - 1) // 3 + 1)
                       for origin in origins for date in allowed_target_dates(origin)})
    rows = []
    for year, quarter in quarters:
        per_variant: dict[str, list[dict[str, float] | None]] = {name: [] for name in VARIANTS}
        contributing_origins: set[int] = set()
        partial_origins: set[int] = set()
        for seed in SEEDS:
            seed_scores: dict[str, list[dict[str, float] | None]] = {name: [] for name in VARIANTS}
            paired = paired_by_seed[seed]
            for origin in origins:
                origin_dates = allowed_target_dates(origin)
                mask = np.array([(str(date)[:4] == year and (int(str(date)[5:7]) - 1) // 3 + 1 == quarter)
                                 for date in origin_dates], dtype=bool)
                if not mask.any():
                    continue
                per_origin = paired.get(origin)
                if per_origin is None:
                    continue
                contributing_origins.add(origin)
                if int(mask.sum()) < HORIZON:
                    partial_origins.add(origin)
                for variant in VARIANTS:
                    shared, prediction = per_origin[variant]
                    seed_scores[variant].append(score_scope(prediction, shared, scope, mask))
            for variant in VARIANTS:
                per_variant[variant].append(mean_scores(seed_scores[variant]))
        before, after = (mean_scores(per_variant[name]) for name in VARIANTS)
        rows.append({"cohort": cohort, "quarter": f"{year}Q{quarter}", "scope": scope_name, "origins": len(contributing_origins),
                     "partial_horizon_origins": len(partial_origins),
                     "before": before, "after": after,
                     "status": "incomplete" if len(contributing_origins) < 3 or before is None or after is None else "scored"})
    return rows


def score_job(root: Path) -> dict:
    root = root.resolve(strict=True)
    meta_path = allowed_path(root, Path("meta.npz"))
    if not meta_path.is_file():
        raise UnsafeInput("meta.npz is required")
    with np.load(meta_path, allow_pickle=False) as meta:
        if "client" not in meta.files:
            raise UnsafeInput("meta.npz must contain client metadata")
        client = np.asarray(meta["client"])
    if client.ndim != 1 or len(client) == 0:
        raise UnsafeInput("Client metadata must be a non-empty one-dimensional array")
    allowed_origins = tuple(sorted(set(SELECTION_EXPECTED) | set(OLD_VALIDATION_EXPECTED)))
    for origin in allowed_origins:
        allowed_target_dates(origin)

    weights_path = allowed_path(root, Path("trong_so_tron.json"))
    if not weights_path.is_file():
        raise UnsafeInput("trong_so_tron.json is required")
    weights = json.loads(weights_path.read_text(encoding="utf-8"))
    if not isinstance(weights, dict) or "chung" not in weights or "theo_nhom" not in weights:
        raise UnsafeInput("Blend weights do not match the E13 B1 schema")

    expected_sets = {"selection": (SELECTION_EXPECTED, 29), "old_validation": (OLD_VALIDATION_EXPECTED, 4)}
    coverage: dict[str, dict] = {}
    scores: dict[str, dict] = {}
    quarter_rows: list[dict] = []
    # Client 0 labels are not trusted in E13 B1, so do not publish its score.
    scopes = {"Full VN1": np.ones(len(client), dtype=bool),
              "Other 45 clients": client != 0}

    loaded: dict[tuple[int, int], dict] = {}
    fold_f_scores: dict[tuple[int, int], dict[str, float]] = {}
    availability: dict[tuple[int, int], bool] = {}
    for seed in SEEDS:
        for origin in allowed_origins:
            paths = origin_files(root, origin, seed)
            availability[(seed, origin)] = all(path.is_file() for path in paths.values())
            if not availability[(seed, origin)]:
                continue
            shared = load_array(paths["shared"], REQUIRED_SHARED)
            before = load_array(paths["before"], ("gbm",))["gbm"].astype(np.float64)
            after = load_array(paths["R"], ("gbm",))["gbm"].astype(np.float64)
            expected_shape = (len(client), HORIZON)
            if any(shared[name].shape != expected_shape for name in ("c2", "naive", "tsb", "actual", "valid")):
                raise UnsafeInput(f"Shared origin {origin}, seed {seed} has an unexpected array shape")
            if shared["group"].shape != (len(client),):
                raise UnsafeInput(f"Shared origin {origin}, seed {seed} has an unexpected group shape")
            if not np.issubdtype(shared["group"].dtype, np.integer) or (shared["group"] < 0).any():
                raise UnsafeInput(f"Shared origin {origin}, seed {seed} has invalid group codes")
            if before.shape != expected_shape or after.shape != expected_shape:
                raise UnsafeInput(f"Forecast origin {origin}, seed {seed} has an unexpected array shape")
            if not np.isfinite(shared["actual"]).all() or (shared["actual"] < 0).any():
                raise UnsafeInput(f"Actual values at origin {origin} are invalid")
            blended = {
                "before": (shared, blend(shared, before, weights)),
                "R": (shared, blend(shared, after, weights)),
            }
            loaded[(seed, origin)] = {
                "shared": shared,
                "predictions": blended,
                "scores": {variant: {scope_name: score_scope(prediction, shared, scope)
                                     for scope_name, scope in scopes.items()}
                           for variant, (_, prediction) in blended.items()},
            }
            if origin in FOLD_F_ORIGINS:
                fold_f_path = allowed_path(root, Path("variants") / "F" / f"seed{seed}" / f"o{origin}.npz")
                if not fold_f_path.is_file():
                    continue
                fold_f = load_array(fold_f_path, ("gbm",))["gbm"].astype(np.float64)
                if fold_f.shape != expected_shape:
                    raise UnsafeInput(f"Fold F forecast origin {origin}, seed {seed} has an unexpected shape")
                fold_f_pred = blend(shared, fold_f, weights)
                fold_f_scores[(seed, origin)] = score_scope(fold_f_pred, shared, scopes["Full VN1"])

    for split_name, (expected, protocol_count) in expected_sets.items():
        split_coverage = {}
        paired_by_seed: dict[int, dict[int, dict[str, tuple[dict, np.ndarray]]]] = {}
        for seed in SEEDS:
            present = [origin for origin in expected if availability[(seed, origin)]]
            missing = [origin for origin in expected if origin not in present]
            paired_by_seed[seed] = {origin: loaded[(seed, origin)]["predictions"] for origin in present}
            split_coverage[str(seed)] = {"protocol_origins": protocol_count, "expected_origins": len(expected), "present_origins": len(present),
                                         "missing_origins": missing, "excluded_by_cutoff": [118],
                                         "complete": len(present) == protocol_count}
        common = sorted(set.intersection(*(set(paired_by_seed[seed]) for seed in SEEDS)))
        split_coverage["common_across_seeds"] = {"protocol_origins": protocol_count, "expected_origins": len(expected), "present_origins": len(common),
                                                 "missing_origins": [origin for origin in expected if origin not in common],
                                                 "excluded_by_cutoff": [118],
                                                 "complete": len(common) == protocol_count}
        coverage[split_name] = split_coverage
        for scope_name, scope in scopes.items():
            for variant in VARIANTS:
                by_seed = []
                for seed in SEEDS:
                    origin_rows = []
                    per_seed = paired_by_seed[seed]
                    for origin in expected:
                        if origin not in per_seed:
                            continue
                        shared, prediction = per_seed[origin][variant]
                        origin_rows.append(score_scope(prediction, shared, scope))
                    by_seed.append(mean_scores(origin_rows))
                scores[f"{split_name}|{scope_name}|{variant}"] = mean_scores(by_seed)
            quarter_rows.extend(quarter_score_rows(split_name, tuple(common), paired_by_seed, scope_name, scope))

    complete = all(coverage[split]["common_across_seeds"]["complete"] for split in expected_sets)
    complete = complete and all(value is not None for value in scores.values())

    def gain(after_variant: str, origins: tuple[int, ...], scope_name: str = "Full VN1") -> tuple[float, list[float]]:
        per_seed = []
        for seed in SEEDS:
            before_rows = [scores_for_origin(seed, "before", origin, scope_name) for origin in origins]
            after_rows = [scores_for_origin(seed, after_variant, origin, scope_name) for origin in origins]
            before_mean, after_mean = mean_scores(before_rows), mean_scores(after_rows)
            if before_mean is None or after_mean is None:
                raise UnsafeInput(f"Cannot compute paired gain for {after_variant} on {origins}")
            per_seed.append(after_mean["vn1"] - before_mean["vn1"])
        return float(np.mean(per_seed)), per_seed

    def scores_for_origin(seed: int, variant: str, origin: int, scope_name: str) -> dict[str, float] | None:
        return loaded[(seed, origin)]["scores"][variant][scope_name]

    # Reconstruct fold F paired gains only where its safe outputs exist.
    def fold_f_gain(origins: tuple[int, ...]) -> tuple[float, list[float]]:
        per_seed = []
        for seed in SEEDS:
            deltas = []
            for origin in origins:
                before_row = scores_for_origin(seed, "before", origin, "Full VN1")
                fold_row = fold_f_scores.get((seed, origin))
                if before_row is None or fold_row is None:
                    raise UnsafeInput(f"Missing safe fold F pair at origin {origin}, seed {seed}")
                deltas.append(fold_row["vn1"] - before_row["vn1"])
            per_seed.append(float(np.mean(deltas)))
        return float(np.mean(per_seed)), per_seed

    early = tuple(o for o in SELECTION_EXPECTED if o in (66, 68, 70, 72, 74, 76, 78, 79))
    late = tuple(o for o in SELECTION_EXPECTED if o in (105, 107, 109, 111, 113, 115, 117))
    TF, perTF = fold_f_gain(early)
    CF, perCF = fold_f_gain(late)
    TR, perTR = gain("R", late)
    CR, perCR = gain("R", early)
    dS, perS = gain("R", SELECTION_EXPECTED)
    g3s, _ = gain("R", SELECTION_EXPECTED, "Other 45 clients")
    g3o, _ = gain("R", OLD_VALIDATION_EXPECTED, "Other 45 clients")
    g4a, _ = gain("R", tuple(o for o in SELECTION_EXPECTED if o >= 78))
    g4b, _ = gain("R", tuple(o for o in SELECTION_EXPECTED if o <= 76))
    sf = max(0.30, float(np.std(perCF, ddof=1)))
    sr = max(0.30, float(np.std(perCR, ddof=1)))
    eps = 1e-9
    gates = {
        "G2_full_selection": dS <= 0.005,
        "G3_other45_selection": g3s <= 0.10,
        "G3_other45_old_validation": g3o <= 0.10,
        "G4_without_2021_origins": g4a <= -0.10,
        "G4_without_2022_origins": g4b <= -0.10,
    }
    r1_by_fold = {"F": TF < 0 and CF <= 0.5 * TF + eps,
                  "R": TR < 0 and CR <= 0.5 * TR + eps}
    r2_by_fold = {"F": CF <= -2.0 * sf + eps,
                  "R": CR <= -2.0 * sr + eps}
    gate_results = {
        "R1": {"coverage": "incomplete", "by_fold_partial": r1_by_fold,
               "quantities": {"T_F": TF, "C_F": CF, "T_R": TR, "C_R": CR}},
        "R2": {"coverage": "incomplete", "by_fold_partial": r2_by_fold,
               "quantities": {"C_F": CF, "s_F": sf, "required_C_F": -2.0 * sf,
                              "C_R": CR, "s_R": sr, "required_C_R": -2.0 * sr}},
        "R3": {"coverage": "incomplete", "subchecks_partial": gates,
               "quantities": {"delta_selection_full": dS, "delta_selection_other45": g3s,
                              "delta_old_validation_other45": g3o, "delta_without_2021": g4a,
                              "delta_without_2022": g4b}},
        "R4": {"coverage": "28/29 selection origins", "seeds_improved": int(sum(x < 0 for x in perS)),
               "required": 2, "selection_gain_by_seed": perS},
        "verdict": "NOT ASSESSED: origin 118 was excluded to honor the 2022 target-date cutoff",
    }
    return {"status": "complete" if complete else "incomplete coverage",
            "scope": {"origin_min": 66, "origin_max": 117, "target_date_max": "2022-12-26",
                      "seeds": list(SEEDS), "variants": list(VARIANTS)},
            "coverage": coverage, "scores": scores, "quarterly": quarter_rows,
            "registered_rules": gate_results}


def markdown_report(result: dict) -> str:
    lines = ["# E13 B1 Safe Scoring Report", "", f"Status: **{result['status']}**", "",
             "Allowed origins: 66 through 117.", "Allowed target dates: through 2022-12-26.",
             "Origin 118 and later, 2023 targets, confirmation, and holdout artifacts are outside this job.", "",
             "## Coverage", "", "| Split | Seed | Present safe / protocol expected | Missing safe origins | Excluded by cutoff | Status |",
             "| --- | ---: | --- | --- | --- | --- |"]
    for split, by_seed in result["coverage"].items():
        for seed in ("0", "1", "2"):
            row = by_seed[seed]
            status = "complete" if row["complete"] else "incomplete"
            lines.append(f"| {split} | {seed} | {row['present_origins']}/{row['protocol_origins']} | "
                         f"{row['missing_origins']} | {row['excluded_by_cutoff']} | {status} |")
        common = by_seed["common_across_seeds"]
        status = "complete" if common["complete"] else "incomplete"
        lines.append(f"| {split} common across seeds | all | {common['present_origins']}/{common['protocol_origins']} "
                     f"| {common['missing_origins']} | {common['excluded_by_cutoff']} | {status} |")
    lines += ["", "Expected coverage is 28 of 29 selection origins and 3 of 4 old-validation origins after excluding origin 118.",
              "This report is explicitly incomplete by protocol because origin 118 is excluded to honor the target-date cutoff.",
              "Any additional missing required file further reduces safe coverage.", "", "## Paired scores", "",
              "Scores are origin-level actual-revenue-weighted MAE and signed bias; VN1 is MAE plus absolute bias, averaged over origins and seeds.", "",
              "| Split | Scope | Variant | MAE | Bias | VN1 |", "| --- | --- | --- | ---: | ---: | ---: |"]
    for key, value in sorted(result["scores"].items()):
        split, scope, variant = key.split("|", 2)
        if value is None:
            lines.append(f"| {split} | {scope} | {variant} | n/a | n/a | n/a |")
        else:
            lines.append(f"| {split} | {scope} | {variant} | {value['mae']:.4f} | {value['bias']:.4f} | {value['vn1']:.4f} |")
    rules = result["registered_rules"]
    lines += ["", "## Preregistered R1-R4 diagnostics", "",
              "The following values use only safe origins and are partial diagnostics.",
              "No R1-R4 rule is declared passed or failed because origin 118 is excluded.", "",
              "| Rule | Safe diagnostic | Status |", "| --- | --- | --- |",
              f"| R1 retention | F: T={rules['R1']['quantities']['T_F']:+.4f}, C={rules['R1']['quantities']['C_F']:+.4f}; R: T={rules['R1']['quantities']['T_R']:+.4f}, C={rules['R1']['quantities']['C_R']:+.4f} | incomplete coverage |",
              f"| R2 minimum effect | F: C={rules['R2']['quantities']['C_F']:+.4f}, threshold={rules['R2']['quantities']['required_C_F']:+.4f}; R: C={rules['R2']['quantities']['C_R']:+.4f}, threshold={rules['R2']['quantities']['required_C_R']:+.4f} | incomplete coverage |",
              f"| R3 no-harm subchecks | {rules['R3']['subchecks_partial']} | incomplete coverage |",
              f"| R4 seed consistency | {rules['R4']['seeds_improved']}/3 seeds improved on 28/29 selection origins | partial, not a gate verdict |",
              f"| Overall | {rules['verdict']} | not assessed |"]
    lines += ["", "## Quarterly scores", "", "Quarterly values use actual-revenue weights within each origin and quarter.",
              "Partial-horizon origin counts identify forecasts that cross a quarter boundary.", "Fewer than three contributing origins are flagged.", "",
             "| Split | Quarter | Scope | Origins | Partial horizons | Before MAE | After MAE | Before VN1 | After VN1 | Status |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    seen = set()
    for row in result["quarterly"]:
        key = (row["cohort"], row["quarter"], row["scope"])
        if key in seen:
            continue
        seen.add(key)
        status = row["status"]
        if row["origins"] < 3:
            status += " (fewer than 3 origins)"
        before, after = row["before"], row["after"]
        values = ("n/a", "n/a", "n/a", "n/a") if before is None or after is None else (
            f"{before['mae']:.4f}", f"{after['mae']:.4f}", f"{before['vn1']:.4f}", f"{after['vn1']:.4f}")
        lines.append(f"| {row['cohort']} | {row['quarter']} | {row['scope']} | {row['origins']} | {row['partial_horizon_origins']} | "
                     f"{values[0]} | {values[1]} | {values[2]} | {values[3]} | {status} |")
    if result["status"] != "complete":
        lines += ["", "## Incomplete coverage report", "", "This scoring run is incomplete and must not be treated as a completed experiment.",
                  "The coverage table lists absent allowlisted origin files by split and seed, and identifies origin 118 as excluded."]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True, help="Exact E13 B1 output folder containing meta.npz")
    parser.add_argument("--report-md", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = score_job(args.input_root)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        result = {"status": "refused", "reason": str(exc), "scope": {"origin_min": 66, "origin_max": 117,
                   "target_date_max": "2022-12-26"}, "coverage": {}, "scores": {}, "quarterly": []}
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text(markdown_report(result), encoding="utf-8")
    args.report_json.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Trạng thái chấm điểm: {result['status']}")
    if result["status"] == "incomplete coverage":
        print("Báo cáo coverage chưa đầy đủ đã được ghi; không xem đây là thí nghiệm hoàn tất.")
    elif result["status"] == "refused":
        print(f"Đã từ chối dữ liệu không an toàn: {result['reason']}")
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
