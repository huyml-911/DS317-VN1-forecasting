"""Read-only verification of the Quyen TweedieGP T2 subset manifest.

Prints only match/mismatch flags and per-origin counts. No sales values, ADI
values or IDs are printed for any origin (holdout protection).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_quyen_tweediegp_subset as mk  # noqa: E402

CSV = mk.OUTPUT / "t2_eligible_by_origin.csv"
KEY = ["protocol", "origin_index", "unique_id"]


def eligible_ids_loop(rows: np.ndarray, ids: np.ndarray, origin: int) -> dict[str, float]:
    """Independent per-row implementation: ADI from the prefix rows[:origin] only."""
    out: dict[str, float] = {}
    for uid, row in zip(ids, rows):
        pos = np.flatnonzero(row[:origin] > 0)
        if len(pos) == 0:
            continue
        adi = (int(pos[-1]) + 1) / len(pos)
        if adi > mk.ADI_THRESHOLD:
            out[uid] = adi
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backup-csv", required=True, help="CSV saved before the 2023 extension")
    args = parser.parse_args()

    new = pd.read_csv(CSV, dtype={"unique_id": str})
    old = pd.read_csv(args.backup_csv, dtype={"unique_id": str})

    # (a) regression guard on the protocols that existed before the extension
    guard_ok = True
    for protocol in ("new_selection", "old_validation"):
        a = new[new["protocol"] == protocol].sort_values(KEY).reset_index(drop=True)
        b = old[old["protocol"] == protocol].sort_values(KEY).reset_index(drop=True)
        same_keys = len(a) == len(b) and a[KEY].equals(b[KEY])
        same_adi = same_keys and np.allclose(a["adi"].to_numpy(), b["adi"].to_numpy(), rtol=0, atol=1e-12)
        guard_ok &= bool(same_keys and same_adi)
        print(f"(a) {protocol}: {len(a):,} dòng; khóa trùng={same_keys}; ADI trùng={same_adi}")
    print(f"(a) Regression guard: {'KHỚP' if guard_ok else 'LỆCH'}")

    # (b) independent recomputation for all protocol-origins
    frame, week_cols, _ = mk.load_prefix()
    ids = (frame["Client"].astype(str) + "_" + frame["Warehouse"].astype(str) + "_" + frame["Product"].astype(str)).to_numpy()
    values = frame[week_cols].to_numpy(dtype=np.int64)
    all_ok = True
    n_checked = 0
    for protocol, origins in mk.PROTOCOLS.items():
        for origin in origins:
            expected = eligible_ids_loop(values, ids, origin)
            got = new[(new["protocol"] == protocol) & (new["origin_index"] == origin)]
            ok = set(got["unique_id"]) == set(expected) and len(got) == len(expected)
            ok &= bool(np.allclose(
                got.set_index("unique_id")["adi"].reindex(list(expected)).to_numpy(),
                np.fromiter(expected.values(), dtype=float, count=len(expected)),
                rtol=0, atol=1e-9,
            ))
            all_ok &= ok
            n_checked += 1
            if protocol == "old_test":
                print(f"(d) old_test mốc {origin}: {len(got):,} dòng đủ điều kiện; khớp độc lập={ok}")
            elif not ok:
                print(f"(b) LỆCH tại {protocol} mốc {origin}")
    print(f"(b) Kiểm tra độc lập {n_checked} cặp protocol-mốc: {'KHỚP' if all_ok else 'LỆCH'}")

    # (c) boundary check: scrambling every week >= origin must not change the result
    rng = np.random.default_rng(0)
    boundary_ok = True
    for origin in sorted({o for origins in mk.PROTOCOLS.values() for o in origins}):
        scrambled = values.copy()
        scrambled[:, origin:] = rng.integers(0, 50, size=scrambled[:, origin:].shape)
        boundary_ok &= eligible_ids_loop(values, ids, origin).keys() == eligible_ids_loop(scrambled, ids, origin).keys()
    print(f"(c) Đổi toàn bộ tuần >= mốc không làm đổi kết quả: {boundary_ok}")
    print(f"(c) Tuần cuối cùng được đọc (mốc 170 dùng tuần 0..169): {week_cols[169][:10]} (số tuần nạp={len(week_cols)})")

    for protocol in mk.PROTOCOLS:
        print(f"Tổng {protocol}: {int((new['protocol'] == protocol).sum()):,} dòng")
    print(f"Tổng cộng: {len(new):,} dòng")
    if not (guard_ok and all_ok and boundary_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
