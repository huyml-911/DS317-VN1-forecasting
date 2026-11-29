"""Read-only Top 10 client error EDA from synchronized saved group-blend forecasts."""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "results" / "goi_demo_VN1.zip"
PRED_DIR = ROOT / "kaggle_final_baseline" / "pulled" / "baseline_tron_nhom" / "du_bao"
BASELINE_RESULTS = ROOT / "kaggle_final_baseline" / "pulled" / "baseline_tron_nhom" / "results.json"
REPORT_DIR = ROOT / "reports" / "client_feature_eda_2026-11-29"
REPORT = ROOT / "reports" / "report_2026-11-29_top10_client_feature_eda.md"
TODO = ROOT / "todos" / "todo_2026-11-29_top10_client_feature_eda.md"
CLIENTS = (0, 5, 14, 18, 21, 22, 26, 38, 41, 42)
GROUP_NAMES = ("smooth", "erratic", "intermittent", "lumpy", "new")
SPLITS = {
    "old_2022_validation": None,
    "old_2023_test": (131, 144, 157, 170),
    "new_selection": None,
    "new_confirmation": None,
    "all_saved_origins": None,
}


def score(pred: np.ndarray, actual: np.ndarray, valid: np.ndarray) -> dict[str, float | int]:
    use = valid.astype(bool)
    den = float(np.where(use, actual, 0.0).sum())
    if den <= 0:
        return {"mae_pct": float("nan"), "bias_pct": float("nan"), "vn1_pct": float("nan"), "valid_cells": 0}
    error = np.where(use, pred - actual, 0.0)
    mae = float(np.abs(error).sum() / den * 100.0)
    bias = float(error.sum() / den * 100.0)
    return {"mae_pct": mae, "bias_pct": bias, "vn1_pct": mae + abs(bias), "valid_cells": int(use.sum())}


def blend(saved: np.lib.npyio.NpzFile, weights: dict) -> np.ndarray:
    parts = {
        "gbm": saved["gbm"].astype(np.float64),
        "C2": saved["chronos2"].astype(np.float64),
        "naive": saved["naive"].astype(np.float64),
        "tsb_a0.2": saved["tsb"].astype(np.float64),
    }
    pred = sum(float(w) * parts[k] for k, w in weights["chung"].items())
    group = saved["group"]
    for code, name in enumerate(GROUP_NAMES):
        use = group == code
        candidate = sum(float(w) * parts[k] for k, w in weights["theo_nhom"][name].items())
        pred[use] = candidate[use]
    return pred


def dump_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def main() -> None:
    with zipfile.ZipFile(PACKAGE) as archive:
        weights = json.loads(archive.read("VN1/mo_hinh/trong_so_tron.json"))
        long = pd.read_parquet(io.BytesIO(archive.read("VN1/clean/vn1_long.parquet")))
    baseline = json.loads(BASELINE_RESULTS.read_text(encoding="utf-8"))
    SPLITS["old_2022_validation"] = tuple(baseline["origins"]["old_val"])
    SPLITS["new_selection"] = tuple(baseline["origins"]["new_selection"])
    SPLITS["new_confirmation"] = tuple(baseline["origins"]["new_confirmation"])
    saved_origins = tuple(sorted(int(path.stem[1:]) for path in PRED_DIR.glob("o*.npz")))
    SPLITS["all_saved_origins"] = saved_origins
    assert len(SPLITS["old_2023_test"]) == 4
    assert len(SPLITS["old_2022_validation"]) == 4
    assert len(SPLITS["new_selection"]) == 29
    assert len(SPLITS["new_confirmation"]) == 22
    assert len(saved_origins) == 57

    weeks = pd.DatetimeIndex(sorted(pd.to_datetime(long["week"].unique())))
    ids = np.sort(long["unique_id"].unique())
    meta = (long.groupby("unique_id", sort=True)
            .agg(client=("client", "first"), warehouse=("warehouse", "first"),
                 product=("product", "first"))
            .reindex(ids))
    clients = meta["client"].to_numpy(dtype=np.int64)
    warehouses = meta["warehouse"].to_numpy(dtype=np.int64)
    products = meta["product"].to_numpy(dtype=np.int64)
    source_actual = (long.pivot(index="unique_id", columns="week", values="revenue")
                     .reindex(index=ids, columns=weeks).fillna(0.0).to_numpy(dtype=np.float64))
    source_flat = (long.pivot(index="unique_id", columns="week", values="is_flat_period")
                   .reindex(index=ids, columns=weeks).fillna(False).to_numpy(dtype=bool))
    assert len(ids) == 15053 and len(weeks) == 183

    split_origins = {name: set(values) for name, values in SPLITS.items()}
    all_origins = list(saved_origins)
    horizon_rows: list[dict] = []
    quarter_rows: list[dict] = []
    dimension_rows: list[dict] = []
    origin_rows: list[dict] = []
    overall_by_origin: dict[int, dict] = {}
    client_by_origin: dict[int, dict[int, dict]] = {}
    dimension_acc: dict[tuple[str, int, str, int], list[float]] = {}
    dimension_totals: dict[tuple[str, int, str], list[float]] = {}
    mask_checks = 0
    label_checks = 0

    for origin in all_origins:
        path = PRED_DIR / f"o{origin}.npz"
        with np.load(path) as saved:
            pred = blend(saved, weights)
            actual = saved["actual"].astype(np.float64)
            valid = saved["valid"].astype(bool)
            expected_actual = source_actual[:, origin:origin + 13]
            expected_valid = ~source_flat[:, origin:origin + 13]
            assert actual.shape == (len(ids), 13) and valid.shape == actual.shape
            assert np.allclose(actual, expected_actual, rtol=1e-7, atol=1e-2), f"Source label mismatch at origin {origin}"
            assert np.array_equal(valid, expected_valid), f"Valid-mask mismatch at origin {origin}"
            label_checks += actual.size
            mask_checks += valid.size
            full = score(pred, actual, valid)
            overall_by_origin[origin] = full
            client_by_origin[origin] = {}
            protocols = [name for name, origins in split_origins.items() if origin in origins]

            for client in CLIENTS:
                row_mask = clients == client
                trusted = not (client == 0 and origin < 138)
                if not trusted:
                    client_by_origin[origin][client] = {"trusted": False}
                    continue
                cvalid = valid & row_mask[:, None]
                cscore = score(pred, actual, cvalid)
                client_by_origin[origin][client] = {"trusted": True, **cscore}
                for protocol in protocols:
                    origin_rows.append({
                        "split": protocol,
                        "origin": origin,
                        "origin_date": str(weeks[origin].date()),
                        "client": client,
                        **cscore,
                    })

                for h in range(13):
                    hs = valid[:, h] & row_mask
                    item = score(pred[:, h], actual[:, h], hs)
                    for protocol in protocols:
                        horizon_rows.append({
                            "split": protocol,
                            "origin": origin,
                            "origin_date": str(weeks[origin].date()),
                            "client": client,
                            "horizon": h + 1,
                            "target_week": str(weeks[origin + h].date()),
                            "target_quarter": str(weeks[origin + h].to_period("Q")),
                            **item,
                        })

                quarters = sorted({str(weeks[origin + h].to_period("Q")) for h in range(13)})
                for quarter in quarters:
                    hs_idx = [h for h in range(13) if str(weeks[origin + h].to_period("Q")) == quarter]
                    qvalid = valid[:, hs_idx] & row_mask[:, None]
                    item = score(pred[:, hs_idx], actual[:, hs_idx], qvalid)
                    for protocol in protocols:
                        quarter_rows.append({
                            "split": protocol,
                            "origin": origin,
                            "origin_date": str(weeks[origin].date()),
                            "client": client,
                            "target_quarter": quarter,
                            "target_weeks": len(hs_idx),
                            "partial_horizon": len(hs_idx) < 13,
                            **item,
                        })

                for split, origins in split_origins.items():
                    if origin not in origins or not trusted:
                        continue
                    for dimension, codes in (("warehouse", warehouses), ("product", products)):
                        group_codes = codes[row_mask]
                        unique_codes, inverse = np.unique(group_codes, return_inverse=True)
                        group_valid = valid[row_mask]
                        group_actual = actual[row_mask]
                        group_error = pred[row_mask] - group_actual
                        revenue_by_code = np.bincount(
                            inverse, weights=np.where(group_valid, group_actual, 0.0).sum(axis=1)
                        )
                        abs_error_by_code = np.bincount(
                            inverse, weights=np.where(group_valid, np.abs(group_error), 0.0).sum(axis=1)
                        )
                        signed_error_by_code = np.bincount(
                            inverse, weights=np.where(group_valid, group_error, 0.0).sum(axis=1)
                        )
                        total_key = (split, client, dimension)
                        totals = dimension_totals.setdefault(total_key, [0.0, 0.0, 0.0])
                        totals[0] += float(revenue_by_code.sum())
                        totals[1] += float(abs_error_by_code.sum())
                        totals[2] += 1.0
                        for i, code in enumerate(unique_codes):
                            key = (split, client, dimension, int(code))
                            accum = dimension_acc.setdefault(key, [0.0, 0.0, 0.0, 0.0])
                            accum[0] += float(revenue_by_code[i])
                            accum[1] += float(abs_error_by_code[i])
                            accum[2] += float(signed_error_by_code[i])
                            accum[3] += 1.0

    for (split, client, dimension, code), vals in dimension_acc.items():
        totals = dimension_totals[(split, client, dimension)]
        dimension_rows.append({
            "split": split,
            "client": client,
            "dimension": dimension,
            "code": code,
            "revenue": vals[0],
            "revenue_share_pct": 100.0 * vals[0] / totals[0] if totals[0] else float("nan"),
            "absolute_error": vals[1],
            "absolute_error_share_pct": 100.0 * vals[1] / totals[1] if totals[1] else float("nan"),
            "signed_bias_pct": 100.0 * vals[2] / vals[0] if vals[0] else float("nan"),
            "contributing_origins": int(vals[3]),
        })

    # Split-level control scores and per-client signed-bias behavior.
    split_rows: list[dict] = []
    reversal_rows: list[dict] = []
    for split, origins in SPLITS.items():
        full_scores = [overall_by_origin[o] for o in origins]
        split_rows.append({
            "split": split,
            "origin_count": len(origins),
            "full_mae_pct": float(np.mean([x["mae_pct"] for x in full_scores])),
            "full_vn1_pct": float(np.mean([x["vn1_pct"] for x in full_scores])),
        })
        for client in CLIENTS:
            rows = [(o, client_by_origin[o][client]) for o in origins
                    if client_by_origin[o][client].get("trusted", False)]
            if not rows:
                continue
            biases = [(o, float(item["bias_pct"])) for o, item in rows]
            signs = [int(np.sign(b)) for _, b in biases if abs(b) > 1e-12]
            reversals = sum(1 for a, b in zip(signs, signs[1:]) if a != b)
            pos = sum(b > 0 for _, b in biases)
            neg = sum(b < 0 for _, b in biases)
            worst_low = min(biases, key=lambda x: x[1])
            worst_high = max(biases, key=lambda x: x[1])
            reversal_rows.append({
                "split": split,
                "client": client,
                "contributing_origins": len(biases),
                "positive_bias_origins": pos,
                "negative_bias_origins": neg,
                "sign_reversals": reversals,
                "most_negative_origin": worst_low[0],
                "most_negative_bias_pct": worst_low[1],
                "most_positive_origin": worst_high[0],
                "most_positive_bias_pct": worst_high[1],
                "mean_origin_bias_pct": float(np.mean([b for _, b in biases])),
            })

    report_dir = REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    dump_csv(report_dir / "top10_horizon.csv", horizon_rows)
    dump_csv(report_dir / "top10_target_quarter.csv", quarter_rows)
    dump_csv(report_dir / "top10_warehouse_product.csv", dimension_rows)
    dump_csv(report_dir / "top10_origin_bias.csv", origin_rows)
    dump_csv(report_dir / "top10_split_scores.csv", split_rows)
    dump_csv(report_dir / "top10_bias_reversals.csv", reversal_rows)

    old_score = next(r["full_vn1_pct"] for r in split_rows if r["split"] == "old_2023_test")
    confirmation_score = next(r["full_vn1_pct"] for r in split_rows if r["split"] == "new_confirmation")
    published_old = float(baseline["old_reproduction"]["tai_lap"])
    assert abs(old_score - 52.14) <= 0.03, f"Old test baseline mismatch: {old_score}"
    assert abs(old_score - published_old) <= 0.03, f"Old test differs from saved baseline: {old_score} vs {published_old}"
    assert abs(confirmation_score - 50.47) <= 0.03, f"Confirmation baseline mismatch: {confirmation_score}"
    assert label_checks == len(all_origins) * len(ids) * 13
    assert mask_checks == label_checks

    # One compact horizon chart makes lead-time differences across all contributors visible.
    confirm_h = pd.DataFrame(horizon_rows)
    confirm_h = confirm_h[confirm_h["split"] == "new_confirmation"]
    fig, ax = plt.subplots(figsize=(10, 6))
    for client in CLIENTS:
        values = confirm_h[confirm_h["client"] == client].groupby("horizon")["vn1_pct"].mean()
        if len(values):
            ax.plot(values.index, values.values, marker="o", linewidth=1.5, label=f"Client {client}")
    ax.set_title("Top 10 clients: confirmation VN1 by forecast horizon")
    ax.set_xlabel("Forecast horizon (weeks)")
    ax.set_ylabel("Origin-mean VN1 (%)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    chart = report_dir / "top10_horizon_confirmation.png"
    fig.savefig(chart, dpi=160)
    plt.close(fig)

    # The written report keeps conclusions separate from the measured CSV evidence.
    feature_map = [
        "| Client | Error evidence and candidate feature | Coverage and caveat |",
        "|---:|---|---|",
        "| 0 | Confirmation H1→H13 VN1 falls 77.7→63.2%; quarterly scores are 51.4% in Q2, 62.3% in Q3, 58.6% in Q4, but only 1 origin reaches 2024Q1. Existing detailed EDA found December forecast 34.24% above actual. Consider month-position conditional on assortment mix only if it adds signal beyond seasonal features. | Already has week-of-year, Q4 flag/share, seasonal terms, and warehouse/product aggregate context. Trusted labels start at origin 138; there are no trusted selection labels and only two Q4 observations. No promotion or inventory covariates. |",
        "| 5 | Confirmation bias is negative on 21/22 origins and H1→H13 VN1 worsens 38.0→72.8%; quarter scores rise to 71.8% in Q4. Broad underforecast does not isolate one missing feature. | Recent levels/lags, trend, occurrence, price, seasonality, and hierarchy context already exist. Availability and promotion history are absent; scale/conditional forecast behavior may be a model issue. |",
        "| 14 | H1→H13 rises 131.6→170.5%; every confirmation revenue/error cell is in warehouse 198, while no product dominates. Error persists across quarters. Prior zero-vs-positive EDA suggests occurrence and positive-size decomposition, not a clear missing history feature. | Zero frequency/run, age, price, and hierarchy context already exist. Verify labels, revenue mapping, and availability; one warehouse prevents estimating a warehouse contrast. |",
        "| 18 | H1→H13 rises 65.3→153.7%; Q4 is 137.7% over 8 origins. Warehouse 177 contributes 73.3% of absolute error vs 71.4% of revenue, with +26.3% bias. A target-quarter-by-lead conditional is a weak candidate, not a warehouse-177-by-lead feature. | Calendar, horizon, and aggregate context exist; categorical warehouse ID does not. Explicit warehouse-177×h previously failed heldout checks. No promotion/inventory covariates. |",
        "| 21 | H1→H13 rises 55.3→103.0%, with 6 bias sign reversals. Warehouse 136 carries 22.8% of error vs 9.1% revenue; the prior EDA found excess remains after removing two largest products. Candidate: client-conditional warehouse×lead. | Aggregate warehouse context and series age exist, but no categorical warehouse ID. Warehouse effect must replicate by split; age routing reverses. |",
        "| 22 | H1→H13 rises 30.2→58.1%, and Q4 is 62.9% vs Q1 29.8%; however old-test H1→H13 worsens only 49.5→52.2%. Warehouse/product shares are not disproportionate to revenue. Low-priority candidate: client-conditional quarter-position×lead. | Horizon/calendar features and hierarchy aggregates already exist. Confirmation trend is not replicated on old test; no operational covariates. |",
        "| 26 | H1→H13 worsens by 22.5 pp in old test, 33.8 pp in selection, and 37.0 pp in confirmation; confirmation bias changes sign 8 times. Q4 is 62.5% (8 origins), but no warehouse/product has a clear excess share. Candidate: client-conditional lead×recent-trend. | Lead, trend, and calendar main effects exist; explicit interaction is untested. High bias instability argues for caution; no inventory/promotion data. |",
        "| 38 | H1→H13 worsens 18.3→55.6% across protocols; leading warehouse/product error shares are only mildly above revenue shares. Candidate identity×lead is low priority; 2024Q1 score 172.8% comes from one origin. | Aggregate hierarchy features exist; no explicit IDs. Quarter endpoint is one-origin and overall error remains comparatively low. |",
        "| 41 | H1→H13 rises 29.6→46.8%; Q4 is 47.1% over 8 origins. Leading warehouse/product error shares do not exceed revenue shares. Keep as a control. | Horizon, calendar, and hierarchy aggregate features exist; no evidence-backed addition and no operational covariates. |",
        "| 42 | H1→H13 worsens 32.2→66.7% in confirmation, +24.2 pp old test and +28.3 pp selection; bias changes sign 10 times. Q4 is 54.9% over 8 origins. Candidate: client-conditional lead×recent-trend, low confidence because direction is unstable. | Lead, trend, and calendar main effects exist; interaction is untested. 2024Q1 has one origin; no inventory/promotion data. |",
    ]
    confirm_h = pd.DataFrame(horizon_rows)
    confirm_h = confirm_h[confirm_h["split"] == "new_confirmation"]
    horizon_summary = []
    for client in CLIENTS:
        rows = confirm_h[confirm_h["client"] == client]
        h1 = rows[rows["horizon"] == 1]["vn1_pct"].mean()
        h13 = rows[rows["horizon"] == 13]["vn1_pct"].mean()
        horizon_summary.append(f"| {client} | {h1:.1f}% | {h13:.1f}% | {h13-h1:+.1f} pp |")
    confirm_q = pd.DataFrame(quarter_rows)
    confirm_q = confirm_q[confirm_q["split"] == "new_confirmation"]
    quarter_summary = []
    for client in CLIENTS:
        bits = []
        for quarter in ("2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1"):
            rows = confirm_q[(confirm_q["client"] == client) & (confirm_q["target_quarter"] == quarter)]
            if len(rows):
                bits.append(f"{quarter} {rows['vn1_pct'].mean():.1f}% (n={rows['origin'].nunique()})")
        quarter_summary.append(f"| {client} | " + "; ".join(bits) + " |")
    confirm_dim = pd.DataFrame(dimension_rows)
    confirm_dim = confirm_dim[confirm_dim["split"] == "new_confirmation"]
    dimension_summary = []
    for client in CLIENTS:
        bits = []
        for dimension in ("warehouse", "product"):
            rows = confirm_dim[(confirm_dim["client"] == client) & (confirm_dim["dimension"] == dimension)]
            if len(rows):
                top = rows.sort_values("absolute_error_share_pct", ascending=False).iloc[0]
                bits.append(f"{dimension} {int(top['code'])}: error {top['absolute_error_share_pct']:.1f}%, revenue {top['revenue_share_pct']:.1f}%, bias {top['signed_bias_pct']:+.1f}%")
        dimension_summary.append(f"| {client} | " + "; ".join(bits) + " |")
    lines = [
        "# Top 10 Client Feature Engineering EDA (2026-11-29)",
        "",
        "## Scope and integrity checks",
        "",
        "This read-only study scores saved group-blend forecasts for the fixed Top 10 client set 0, 5, 14, 18, 21, 22, 26, 38, 41, and 42.",
        "No model was trained or changed.",
        f"The source package is `results/goi_demo_VN1.zip`, and {len(all_origins)} saved origins were checked against the synchronized revenue labels and flat-period validity masks.",
        f"The old 2023 test reproduces full VN1 at {old_score:.4f}% and the new confirmation reproduces {confirmation_score:.4f}%, within 0.03 pp of the expected 52.14% and 50.47%.",
        "Client 0 is included only from origin 138, following the existing trusted-label cutoff.",
        "The old 2023 test origins are also members of new confirmation, so the two scores are retrospective checks rather than independent replication.",
        "",
        "## Current shared feature coverage",
        "",
        "The global v2 GBM has 54 features covering recent levels and lags, 4/8/13/26/52-week summaries, trend and volatility, zero frequency and zero-run state, series age, price and price change, horizon and calendar seasonality, and client/warehouse/product aggregate context.",
        "The feature inventory also includes product sibling level and client identity, while the final blend combines the GBM with Chronos-2, naive, and TSB forecasts.",
        "The shared GBM feature inventory does not list categorical warehouse or product IDs, explicit client-by-warehouse-by-horizon interactions, promotion history, or inventory/availability history.",
        "These are candidate gaps only, because a feature inventory does not measure feature importance or prove that a feature would improve forecasts.",
        "",
        "## Baseline score verification",
        "",
        "| Protocol | Origins | Full VN1 |",
        "|---|---:|---:|",
    ]
    for row in split_rows:
        lines.append(f"| {row['split']} | {row['origin_count']} | {row['full_vn1_pct']:.2f}% |")
    lines += [
        "",
        "## Client feature map",
        "",
        *feature_map,
        "",
        "## Quantitative diagnostic summaries",
        "",
        "The horizon table reports origin-mean client VN1 at H1 and H13 in the 22-origin confirmation set; a positive change means degradation with lead.",
        "| Client | H1 | H13 | H13-H1 |",
        "|---:|---:|---:|---:|",
        *horizon_summary,
        "",
        "Quarter VN1 averages origin-level scores; all 13-week forecast windows intersect quarter boundaries, so the target-week count is partial. Q4 has eight contributing origins and 2024Q1 only one.",
        "| Client | Target quarter VN1 (contributing origins) |",
        "|---:|---|",
        *quarter_summary,
        "",
        "The following warehouse/product codes have the largest confirmation absolute-error shares; shares are accumulated across origin×horizon cells and compared with corresponding revenue shares.",
        "| Client | Highest warehouse and product buckets |",
        "|---:|---|",
        *dimension_summary,
        "",
        "Bias direction is not stable for all clients: confirmation origins have 8 sign reversals for Client 26 and 10 for Client 42. See `top10_bias_reversals.csv` for every client and split.",
        "",
        "## Evidence files",
        "",
        "`top10_horizon.csv` contains split-tagged per-origin MAE, signed bias, and VN1 for H1-H13.",
        "`top10_target_quarter.csv` contains split-tagged target-calendar-quarter metrics, contributing-origin counts, target-week counts, and partial-horizon flags.",
        "`top10_warehouse_product.csv` contains per-split revenue share, absolute-error share, and signed bias by warehouse and product.",
        "`top10_origin_bias.csv` contains per-origin client bias for sign-reversal checks.",
        "`top10_bias_reversals.csv` summarizes positive/negative origins, sign reversals, and extreme origins by split.",
        "`top10_split_scores.csv` contains the full-panel baseline controls.",
        "",
        f"![Confirmation VN1 by horizon]({report_dir.name}/{chart.name})",
        "",
        "## Recommended comparison scope",
        "",
        "Any follow-up should add one client-conditional feature at a time to the same global GBM while holding data, origins, masks, seed, weights, and all other settings fixed.",
        "Score the old split and the new split, report trusted Client 0 only where available, and retain full VN1 as the global guardrail.",
        "The detailed quarter table flags quarters with fewer than three origins and horizons that cross calendar-quarter boundaries.",
        "No experiment is completed or approved by this diagnostic report.",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")

    todo_lines = [
        "# Top 10 Client Feature Follow-Up TODO (2026-11-29)",
        "",
        "This TODO records candidate one-factor comparisons from the read-only Top 10 client EDA.",
        "No model experiment has been run.",
        "Every experiment must use the frozen synchronized final-blend source, seed 0, scikit-learn 1.8.0, and per-origin GBM training protocol.",
        "Every experiment must score old 2022 validation and 2023 test plus new selection and confirmation, with unchanged baselines recomputed on the same origins.",
        "Every experiment must report full VN1, trusted Client 0, the target client, other clients, target-quarter MAE/VN1, origin counts, partial-quarter flags, and the warehouse/product diagnostic slices.",
        "The old 2023 test overlaps new confirmation and must be described as a retrospective cross-check.",
        "",
        "## Experiment 1: Client 0 quarter-position by assortment context",
        "",
        "Hypothesis: target month-in-quarter conditioned on recent warehouse/product revenue mix will help capture the observed December forecast-shape error.",
        "One-factor comparison: add one client-0-conditional target-month-position feature to the global GBM while keeping every existing feature and model setting fixed.",
        "Protocol coverage: old validation, old test, new selection, and new confirmation, with Client 0 scored only where labels are trusted.",
        "Status: hypothesis only; two Q4 observations and the lack of Client 0 selection labels limit confirmation.",
        "",
        "## Experiment 2: Client 18 target quarter by lead conditional",
        "",
        "Hypothesis: an explicit target-quarter-by-lead feature conditioned on Client 18 warehouse/product context may reflect the matched late-horizon and quarter pattern.",
        "One-factor comparison: add one Client-18-conditional target-quarter-by-lead feature to the global GBM; do not repeat the previously failed warehouse-177-by-lead indicator.",
        "Protocol coverage: old validation, old test, new selection, and new confirmation, with Client 0 and other clients reported as controls.",
        "Status: hypothesis only; quarter and warehouse effects are descriptive and the confirmation windows overlap.",
        "",
        "## Experiment 3: Client 21 warehouse identity by lead",
        "",
        "Hypothesis: a categorical warehouse identity by lead can represent the stable warehouse-136 error excess that remains after removing the two largest products.",
        "One-factor comparison: add one Client-21-conditional warehouse-by-lead feature to the global GBM.",
        "Protocol coverage: old validation, old test, new selection, and new confirmation, with the same scorer and baseline recomputation.",
        "Status: hypothesis only; warehouse contribution varies substantially by split and must reproduce on both protocols.",
        "",
        "## Experiment 4: Client 26 lead by recent trend",
        "",
        "Hypothesis: the repeated H1-to-H13 degradation may depend on recent trend differently at longer leads.",
        "One-factor comparison: add one Client-26-conditional horizon-by-existing-trend interaction to the global GBM.",
        "Protocol coverage: old validation, old test, new selection, and new confirmation.",
        "Status: hypothesis only; confirmation bias changes sign eight times, and no warehouse/product concentration supports identity-specific features.",
        "",
        "## Experiment 5: Client 42 lead by recent trend",
        "",
        "Hypothesis: repeated lead degradation may be reduced by conditioning lead on recent trend for Client 42.",
        "One-factor comparison: add one Client-42-conditional horizon-by-existing-trend interaction to the global GBM.",
        "Protocol coverage: old validation, old test, new selection, and new confirmation.",
        "Status: low-confidence hypothesis because confirmation bias changes sign ten times and 2024Q1 has one origin.",
        "",
        "## Clients without an evidence-backed feature addition",
        "",
        "Clients 5 and 14 already have broad level, trend, occurrence, price, and hierarchy inputs; current evidence supports investigating conditional forecast behavior or missing operational covariates before adding more history features.",
        "Clients 22 and 41 have no disproportionate warehouse/product contribution in confirmation; keep them as controls unless quarter×lead signal replicates on old test.",
        "Client 38's slight lead degradation and mild dimension concentration are lower priority than candidates for clients 18, 21, 26, and 42.",
        "",
    ]
    TODO.write_text("\n".join(todo_lines), encoding="utf-8")

    # Print concise terminal diagnostics in Vietnamese, as required for inspection scripts.
    print("EDA TOP 10 CLIENT: ĐÃ KIỂM TRA NHÃN, MẶT NẠ VÀ ĐIỂM BASELINE.")
    print(f"Cũ test VN1: {old_score:.4f}% (kỳ vọng 52,14%); mới xác nhận: {confirmation_score:.4f}% (kỳ vọng 50,47%).")
    print(f"Đã đối chiếu {label_checks:,} nhãn và {mask_checks:,} ô mặt nạ hợp lệ với gói nguồn đồng bộ.")
    print("Client | Horizon H1→H13 VN1 xác nhận | Bias dương/âm | Đảo dấu")
    conf_h = pd.DataFrame(horizon_rows)
    conf_h = conf_h[conf_h["split"] == "new_confirmation"]
    reversal_df = pd.DataFrame(reversal_rows)
    for client in CLIENTS:
        h = conf_h[conf_h["client"] == client].groupby("horizon")["vn1_pct"].mean()
        r = reversal_df[(reversal_df["split"] == "new_confirmation") & (reversal_df["client"] == client)]
        if h.empty or r.empty:
            print(f"{client:>6} | Không đủ nhãn tin cậy")
            continue
        row = r.iloc[0]
        print(f"{client:>6} | {h.iloc[0]:.1f}%→{h.iloc[-1]:.1f}% | {int(row.positive_bias_origins)}/{int(row.negative_bias_origins)} | {int(row.sign_reversals)}")
    print(f"Báo cáo: {REPORT.relative_to(ROOT)}")
    print(f"TODO: {TODO.relative_to(ROOT)}")
    print(f"CSV/biểu đồ: {report_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
