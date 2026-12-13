"""Create Quyền's author-ADI subset from the raw VN1 prefix only."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "raw" / "Phase 0 - Sales.csv"
SUMMARY = ROOT / "clean" / "series_summary.csv"
OUTPUT = ROOT / "results" / "quyen_tweediegp_subset"
SELECTION_ORIGINS = (
    66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92,
    94, 96, 98, 100, 102, 104, 105, 107, 109, 111, 113, 115, 117, 118,
)
OLD_VALIDATION_ORIGINS = (79, 92, 105, 118)
OLD_TEST_ORIGINS = (131, 144, 157, 170)
PROTOCOLS = {
    "new_selection": SELECTION_ORIGINS,
    "old_validation": OLD_VALIDATION_ORIGINS,
    "old_test": OLD_TEST_ORIGINS,
}
# Origin o uses weeks 0..o-1, so the longest prefix needed is max origin.
N_PREFIX_WEEKS = max(max(origins) for origins in PROTOCOLS.values())
ID_COLUMNS = ("Client", "Warehouse", "Product")
ADI_THRESHOLD = 1.32
EXPECTED_SUMMARY_IDS = 15_053


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_prefix() -> tuple[pd.DataFrame, list[str], str]:
    """Materialize IDs and only sales columns 0 through N_PREFIX_WEEKS - 1."""
    header = list(pd.read_csv(SOURCE, nrows=0, encoding="utf-8-sig").columns)
    if tuple(header[:3]) != ID_COLUMNS:
        raise ValueError(f"Unexpected source identifiers: {header[:3]}")
    all_weeks = header[3:]
    dates = pd.to_datetime(all_weeks, errors="raise")
    n = N_PREFIX_WEEKS
    if len(dates) < n or not (dates[:n].to_series().diff().dropna() == pd.Timedelta(days=7)).all():
        raise ValueError(f"Source does not contain {n} chronological weekly history columns")
    selected = header[:3] + header[3:3 + n]
    if len(selected) != 3 + n or selected[-1] != header[2 + n]:
        raise ValueError(f"Prefix selection is not exactly ID plus sales weeks 0..{n - 1}")
    frame = pd.read_csv(
        SOURCE,
        usecols=selected,
        encoding="utf-8-sig",
        dtype={key: "int64" for key in ID_COLUMNS},
    )
    if list(frame.columns[:3]) != list(ID_COLUMNS):
        frame = frame.loc[:, selected]
    if frame.loc[:, list(ID_COLUMNS)].isna().any().any():
        raise ValueError("Source ID fields contain missing values")
    if frame.duplicated(list(ID_COLUMNS)).any():
        raise ValueError("Raw source contains duplicate ID triples")
    if len(frame) != EXPECTED_SUMMARY_IDS:
        raise ValueError(f"Raw source has {len(frame)} rows; expected 15,053")
    ids = frame["Client"].astype(str) + "_" + frame["Warehouse"].astype(str) + "_" + frame["Product"].astype(str)
    if ids.duplicated().any():
        raise ValueError("Unique ID serialization collides")
    sales_columns = selected[3:]
    sales = frame[sales_columns].apply(pd.to_numeric, errors="raise")
    if sales.isna().any().any() or (sales < 0).any().any():
        raise ValueError("Pre-origin sales must be present and nonnegative")
    if not np.equal(sales.to_numpy(), np.floor(sales.to_numpy())).all():
        raise ValueError("Pre-origin sales must be whole units")
    frame[sales_columns] = sales.astype(np.int64)
    digest = sha256_bytes(frame.loc[:, selected].to_csv(index=False, lineterminator="\n").encode("utf-8"))
    return frame, sales_columns, digest


def build() -> tuple[pd.DataFrame, dict]:
    frame, week_columns, prefix_hash = load_prefix()
    summary = pd.read_csv(SUMMARY, usecols=["client", "warehouse", "product", "unique_id"])
    summary_ids = summary["unique_id"].astype(str)
    if len(summary_ids) != EXPECTED_SUMMARY_IDS or summary_ids.nunique() != EXPECTED_SUMMARY_IDS:
        raise ValueError("Series summary does not contain the expected 15,053 unique IDs")
    raw_ids = frame["Client"].astype(str) + "_" + frame["Warehouse"].astype(str) + "_" + frame["Product"].astype(str)
    raw_set, summary_set = set(raw_ids), set(summary_ids)
    if summary_set != raw_set:
        raise ValueError("Raw Phase 0 IDs differ from the 15,053-ID clean summary")

    values = frame[week_columns].to_numpy(dtype=np.int64, copy=True)
    n_series, n_weeks = values.shape
    if n_weeks != N_PREFIX_WEEKS:
        raise ValueError(f"Loaded {n_weeks} weeks; expected exactly 0..{N_PREFIX_WEEKS - 1}")
    positive = values > 0
    cumulative_count = np.cumsum(positive, axis=1, dtype=np.int32)
    positions = np.arange(n_weeks, dtype=np.int32)
    last_positive = np.maximum.accumulate(np.where(positive, positions[None, :], -1), axis=1)
    raw_ids_array = raw_ids.to_numpy()
    clients = frame["Client"].to_numpy()
    warehouses = frame["Warehouse"].to_numpy()
    products = frame["Product"].to_numpy()
    protocol_data: dict[str, dict] = {}
    outputs: list[pd.DataFrame] = []
    origin_dates: dict[str, str] = {}

    for protocol, origins in PROTOCOLS.items():
        counts: dict[str, int] = {}
        for origin in origins:
            count = cumulative_count[:, origin - 1]
            last = last_positive[:, origin - 1]
            adi = np.divide(last + 1, count, out=np.full(n_series, np.nan), where=count > 0)
            eligible = np.isfinite(adi) & (adi > ADI_THRESHOLD)
            origin_date = (pd.Timestamp(week_columns[0]) + pd.Timedelta(weeks=origin)).date().isoformat()
            origin_dates[str(origin)] = origin_date
            counts[str(origin)] = int(eligible.sum())
            outputs.append(pd.DataFrame({
                "protocol": protocol,
                "origin_index": origin,
                "origin_date": origin_date,
                "unique_id": raw_ids_array[eligible],
                "client": clients[eligible],
                "warehouse": warehouses[eligible],
                "product": products[eligible],
                "adi": adi[eligible],
                "positive_count": count[eligible],
                "last_positive_index": last[eligible],
            }))
        protocol_data[protocol] = {"origins": list(origins), "eligible_rows_by_origin": counts}

    subset = pd.concat(outputs, ignore_index=True)
    payload = {
        "purpose": "Shared origin-specific T2 subset manifest; selection only, no fitting or scoring",
        "excluded_prior_artifact": {
            "path": "results/quyen_tweediegp_subset/quarantine_e13_11326/",
            "status": "invalid for full-VN1 sharing; derived from an 11,326-series filtered archive and quarantined",
        },
        "source": "raw/Phase 0 - Sales.csv",
        "source_row_unit": "One Client-Warehouse-Product series, with one sales value per weekly date column",
        "source_rows_read": int(len(frame)),
        "source_unique_id_count": int(raw_ids.nunique()),
        "clean_summary_ids_validated": int(len(summary_ids)),
        "summary_ids_present_in_raw": int(len(summary_set & raw_set)),
        "summary_ids_missing_from_raw": int(len(summary_set - raw_set)),
        "loaded_week_indices": [0, N_PREFIX_WEEKS - 1],
        "loaded_week_count": n_weeks,
        "loaded_week_dates": [week_columns[0], week_columns[-1]],
        "loaded_source_columns": list(ID_COLUMNS) + week_columns,
        "loaded_dtype_by_column": {name: str(frame[name].dtype) for name in list(ID_COLUMNS) + week_columns},
        "loaded_prefix_sha256": prefix_hash,
        "adi_definition": "(last positive zero-based calendar index + 1) / positive week count",
        "eligibility": "strict ADI > 1.32; positive sales > 0; no CV2 or other group gate",
        "history_rule": "For each origin index o, use only week indices 0..o-1; unobserved calendar positions are zero sales",
        "origin_dates": origin_dates,
        "protocols": {
            name: {
                **details,
                "origin_dates": {str(o): origin_dates[str(o)] for o in details["origins"]},
                "csv_rows": int(sum(details["eligible_rows_by_origin"].values())),
            }
            for name, details in protocol_data.items()
        },
        "long_form_schema_source": "clean/vn1_long.parquet metadata only; no long-form values read",
        "long_form_row_unit": "One active Client-Warehouse-Product series at one weekly date",
        "long_form_expected_columns": {
            "client": "integer client identifier",
            "warehouse": "warehouse identifier",
            "product": "product identifier",
            "unique_id": "Client_Warehouse_Product key",
            "week": "weekly calendar date",
            "sales": "integer units sold",
            "price_raw": "source unit price (not used)",
            "price": "filled unit price (not used)",
            "revenue": "sales multiplied by price (not used)",
        },
        "total_manifest_rows": int(len(subset)),
    }
    return subset, payload


def main() -> None:
    subset, payload = build()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT / "t2_eligible_by_origin.csv"
    json_path = OUTPUT / "t2_manifest.json"
    csv_tmp = OUTPUT / "t2_eligible_by_origin.csv.tmp"
    json_tmp = OUTPUT / "t2_manifest.json.tmp"
    subset.to_csv(csv_tmp, index=False, float_format="%.12g")
    json_tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(csv_tmp, csv_path)
    os.replace(json_tmp, json_path)
    print(f"Nguồn rộng: {payload['source_rows_read']:,} dòng, mỗi dòng là một chuỗi hàng hóa; đọc đúng {N_PREFIX_WEEKS} tuần 0..{N_PREFIX_WEEKS - 1}.")
    print(f"Bảng dài: mỗi dòng là một chuỗi-tuần; xác nhận {payload['clean_summary_ids_validated']:,} mã chuỗi từ metadata tóm tắt.")
    print(f"Mã nguồn sạch hiện diện trong raw: {payload['summary_ids_present_in_raw']:,}/{payload['clean_summary_ids_validated']:,}.")
    for name, info in payload["protocols"].items():
        print(f"{name}: {len(info['origins'])} mốc, {info['csv_rows']:,} dòng đủ điều kiện.")
    print(f"Tệp CSV: {csv_path}")
    print(f"Tệp manifest: {json_path}")


if __name__ == "__main__":
    main()
