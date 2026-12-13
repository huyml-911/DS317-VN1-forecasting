"""Origin-safe, subset-only VN1 S3 adapter for the pinned upstream TweedieGP."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

HORIZON = 13
ADI_CUTOFF = 1.32
# Matches the default in third_party/TweedieGP/src/tweediegp/intermittent_gp.py.
UPSTREAM_N_SAMPLES = 50_000
UPSTREAM_SRC = Path(__file__).resolve().parents[1] / "third_party" / "TweedieGP" / "src"


def pre_origin(series: np.ndarray, origin: int) -> np.ndarray:
    """Return all observed weeks before the positional origin, including leading zeros."""
    values = np.asarray(series, dtype=float)
    if values.ndim != 1 or not 0 < origin <= len(values):
        raise ValueError("Expected a one-dimensional series and an in-range origin")
    return values[:origin]


def authors_adi(sales: np.ndarray, origin: int) -> float:
    """Mean intervals from week zero through positive-sale indices, excluding trailing zeros."""
    history = pre_origin(sales, origin)
    if not np.all(np.isfinite(history)) or np.any(history < 0):
        raise ValueError("Sales history must be finite and nonnegative")
    positive = np.flatnonzero(history > 0)
    return float((positive[-1] + 1) / len(positive)) if len(positive) else float("nan")


def median_sale_scale(sales: np.ndarray, origin: int) -> float:
    history = pre_origin(sales, origin)
    if not np.all(np.isfinite(history)) or np.any(history < 0):
        raise ValueError("Sales history must be finite and nonnegative")
    positive = history[history > 0]
    return float(np.median(positive)) if len(positive) else float("nan")


def latest_observed_price(prices: np.ndarray, origin: int) -> float:
    history = pre_origin(prices, origin)
    observed = history[~np.isnan(history)]
    if np.any(~np.isfinite(observed)) or np.any(observed < 0):
        raise ValueError("Observed prices must be finite and nonnegative")
    return float(observed[-1]) if len(observed) else float("nan")


def revenue_from_units(units: np.ndarray, price: float) -> np.ndarray:
    units = np.asarray(units, dtype=float)
    if units.shape != (HORIZON,):
        raise ValueError("Expected thirteen weekly unit predictions")
    return units * price if np.isfinite(price) else np.full(HORIZON, np.nan)


def forecast_origin(
    sales: np.ndarray,
    price_raw: np.ndarray,
    origin: int,
    *,
    predictor=None,
    seed: int = 42,
) -> dict[str, np.ndarray | str]:
    """Return aligned unit/revenue forecasts; predictor takes normalized history and horizon.

    The default predictor calls pinned upstream TweedieGP. An injected predictor supports
    deterministic contract tests without fitting a model.
    """
    sales = np.asarray(sales, dtype=float)
    price_raw = np.asarray(price_raw, dtype=float)
    if sales.ndim != 2 or sales.shape != price_raw.shape or not 0 < origin <= sales.shape[1]:
        raise ValueError("Sales and raw prices must be aligned two-dimensional arrays")
    n = sales.shape[0]
    units = np.full((n, HORIZON), np.nan)
    revenue = np.full((n, HORIZON), np.nan)
    adi = np.full(n, np.nan)
    scale = np.full(n, np.nan)
    price = np.full(n, np.nan)
    status = np.empty(n, dtype="U40")
    for i in range(n):
        history = pre_origin(sales[i], origin)
        adi[i] = authors_adi(sales[i], origin)
        price[i] = latest_observed_price(price_raw[i], origin)
        if not np.isfinite(adi[i]) or adi[i] <= ADI_CUTOFF:
            status[i] = "excluded_t2_no_forecast_policy"
            continue
        scale[i] = median_sale_scale(sales[i], origin)
        if not np.isfinite(scale[i]) or scale[i] <= 0:
            status[i] = "invalid_n1_scale"
            continue
        try:
            normalized = history / scale[i]
            prediction = np.asarray(
                (predictor or upstream_predictor)(normalized, HORIZON, seed=seed + i),
                dtype=float,
            )
            if prediction.shape != (HORIZON,) or not np.all(np.isfinite(prediction)) or np.any(prediction < 0):
                status[i] = "invalid_unit_prediction"
                continue
            units[i] = prediction * scale[i]
            revenue[i] = revenue_from_units(units[i], price[i])
            status[i] = "forecast_ok" if np.isfinite(price[i]) else "units_only_no_observed_price"
        except Exception:
            status[i] = "upstream_fit_or_predict_failed"
    return {"units": units, "revenue": revenue, "adi": adi, "n1_scale": scale,
            "origin_price": price, "status": status, "scoring_scope": "t2_subset_only"}


def upstream_predictor(normalized_history: np.ndarray, horizon: int, *, seed: int) -> np.ndarray:
    """Fit the authors' per-series variational Tweedie GP on already N1-scaled units."""
    import torch

    if str(UPSTREAM_SRC) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_SRC))
    from tweediegp.intermittent_gp import intermittentGP

    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = intermittentGP("tweedie", scaling=None, n_samples=UPSTREAM_N_SAMPLES)
    train_x = torch.arange(len(normalized_history), dtype=torch.float32) / 52.1
    test_x = torch.arange(len(normalized_history), len(normalized_history) + horizon, dtype=torch.float32) / 52.1
    train_y = torch.as_tensor(normalized_history, dtype=torch.float32)
    model.build(train_x, train_y)
    model.fit(train_x, train_y)
    if model._iter < model.min_iter:
        raise RuntimeError("Upstream fit stopped before minimum iterations")
    mean, _samples = model.predict(test_x)
    return mean.detach().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="S3 subset-only forecasts from aligned raw weekly arrays")
    parser.add_argument("input", type=Path, help="NPZ containing sales and price_raw [series, week]")
    parser.add_argument("output", type=Path, help="Output NPZ with aligned units, revenue, and status")
    parser.add_argument("--origin", type=int, required=True, help="First forecast week, zero-based")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as source:
        result = forecast_origin(source["sales"], source["price_raw"], args.origin, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **result)
    print(json.dumps({"scoring_scope": result["scoring_scope"],
                      "status_counts": {s: int(np.sum(result["status"] == s))
                                        for s in np.unique(result["status"])}}))


if __name__ == "__main__":
    main()
