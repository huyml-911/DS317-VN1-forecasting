"""Per-series input construction and forecasting for the four locked TweedieGP VN1 rows (S3, S2, S1, V2).

All builders are pure numpy functions and never read an index >= origin of the sales or price arrays.
Row definitions (locked, do not tune):
  S3: history 0..o-1 (leading zeros kept), N1 scale = median of positive pre-origin weeks, price = latest observed
      raw price before the origin (a zero price is valid).
  S2: as S3 but without scaling (raw units).
  S1: as S2 but only the most recent min(113, o) weeks. The T1 training-pool filter of the study does not change a
      per-series local model, so it has no effect on subset forecasts.
  V2: history from the V2 history start to o-1; N0 scale = m13 (mean units over the last 13 weeks inside the history,
      divided by max(min(13, age), 1)); fall back to the m52 analog; if both are not positive the forecast is 0 units.
      Price = latest strictly positive raw price before the origin (origin-safe; V2's own backfill uses future prices).
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HORIZON = 13
ROWS = ("S3", "S2", "S1", "V2")
S1_WINDOW = 113
X_PERIOD = 52.1
MAX_ATTEMPTS = 100  # upstream main.py retries failed series for at most 100 passes
UPSTREAM_SRC = Path(__file__).resolve().parents[1] / "third_party" / "TweedieGP" / "src"

STATUS_OK = "ok"
STATUS_NO_PRICE = "no_preorigin_price"
STATUS_FALLBACK = "fit_failed_fallback"
STATUS_ZERO_SCALE = "v2_zero_scale_zero_forecast"
STATUS_NO_POSITIVE = "no_positive_history_zero_forecast"


@dataclass(frozen=True)
class SeriesInput:
    plan: str  # "fit" | "zero" | "no_price"
    status: str
    history: np.ndarray  # unscaled pre-origin units used for fitting
    scale: float  # divide history by this; 1.0 means no scaling
    price: float  # nan when no usable price


def _check_origin(sales: np.ndarray, price_raw: np.ndarray, origin: int) -> None:
    if sales.ndim != 1 or sales.shape != price_raw.shape:
        raise ValueError("sales and price_raw must be aligned one-dimensional arrays")
    if not 0 < origin <= len(sales):
        raise ValueError("origin out of range")


def latest_price(price_raw: np.ndarray, origin: int, strictly_positive: bool) -> float:
    """Latest raw price strictly before origin. Zero is valid unless strictly_positive. nan when none."""
    past = np.asarray(price_raw, dtype=float)[:origin]
    ok = past > 0 if strictly_positive else ~np.isnan(past)
    ok &= ~np.isnan(past)
    idx = np.flatnonzero(ok)
    return float(past[idx[-1]]) if len(idx) else float("nan")


def v2_scale(units: np.ndarray, origin: int, start: int) -> float:
    """V2 N0 scale: m13, else the m52 analog, else 0 (series excluded by V2)."""
    age = origin - start
    for window in (13, 52):
        lo = max(origin - window, start)
        total = float(np.sum(units[lo:origin])) if lo < origin else 0.0
        m = total / max(min(window, age), 1)
        if m > 0:
            return m
    return 0.0


def build_input(row: str, sales: np.ndarray, price_raw: np.ndarray, start: int, origin: int) -> SeriesInput:
    """Build history, scale and price of one series for one row at one origin."""
    if row not in ROWS:
        raise ValueError(f"unknown row {row}")
    sales = np.nan_to_num(np.asarray(sales, dtype=float), nan=0.0)
    price_raw = np.asarray(price_raw, dtype=float)
    _check_origin(sales, price_raw, origin)
    price = latest_price(price_raw, origin, strictly_positive=(row == "V2"))
    if row == "V2":
        lo = int(np.clip(start, 0, origin))
        history = sales[lo:origin].copy()
        scale = v2_scale(sales, origin, lo)
    elif row == "S1":
        history = sales[max(0, origin - S1_WINDOW):origin].copy()
        scale = 1.0
    else:
        history = sales[:origin].copy()
        if row == "S3":
            positive = history[history > 0]
            scale = float(np.median(positive)) if len(positive) else 0.0
        else:
            scale = 1.0
    if not np.isfinite(price):
        return SeriesInput("no_price", STATUS_NO_PRICE, history, scale, price)
    if scale <= 0:
        status = STATUS_ZERO_SCALE if row == "V2" else STATUS_NO_POSITIVE
        return SeriesInput("zero", status, history, scale, price)
    return SeriesInput("fit", STATUS_OK, history, scale, price)


def fallback_units(sales: np.ndarray, origin: int) -> np.ndarray:
    """Mean of the last 13 pre-origin weeks repeated over the horizon."""
    past = np.nan_to_num(np.asarray(sales, dtype=float)[:origin], nan=0.0)
    return np.full(HORIZON, float(np.mean(past[-13:])) if len(past) else 0.0)


def revenue_from_units(units: np.ndarray, price: float) -> np.ndarray:
    return np.clip(np.asarray(units, dtype=float) * price, 0.0, None)


def upstream_predictor(scaled_history: np.ndarray, horizon: int, *, seed: int, n_samples: int) -> np.ndarray:
    """Authors' per-series variational Tweedie GP, retried like upstream main.py until the fit passes min_iter.

    Returns the point forecast softplus(latent mean) in scaled units. Raises RuntimeError when all attempts fail.
    """
    import torch

    if str(UPSTREAM_SRC) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_SRC))
    from tweediegp.intermittent_gp import intermittentGP

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    n = len(scaled_history)
    train_x = torch.arange(n, dtype=torch.float32) / X_PERIOD
    test_x = torch.arange(n, n + horizon, dtype=torch.float32) / X_PERIOD
    train_y = torch.as_tensor(scaled_history, dtype=torch.float32)
    model = intermittentGP("tweedie", scaling=None, n_samples=n_samples)
    for _ in range(MAX_ATTEMPTS):
        model.build(train_x, train_y)
        model.fit(train_x, train_y)
        if model._iter < model.min_iter:
            continue
        try:
            mean, _samples = model.predict(test_x)
        except Exception:
            continue
        out = mean.detach().cpu().numpy().astype(float)
        if out.shape == (horizon,) and np.all(np.isfinite(out)):
            return out
    raise RuntimeError("upstream fit failed after all attempts")


def forecast_series(row: str, sales: np.ndarray, price_raw: np.ndarray, start: int, origin: int,
                    fit_seed: int, n_samples: int, predictor=None) -> tuple[np.ndarray, np.ndarray, str]:
    """Return (revenue[13], units[13], status) for one series. predictor allows injection in tests."""
    inp = build_input(row, sales, price_raw, start, origin)
    zeros = np.zeros(HORIZON)
    if inp.plan == "no_price":
        return zeros, zeros, inp.status
    if inp.plan == "zero":
        return zeros, zeros, inp.status
    predict = predictor or (lambda h, k, seed: upstream_predictor(h, k, seed=seed, n_samples=n_samples))
    try:
        pred = np.asarray(predict(inp.history / inp.scale, HORIZON, fit_seed), dtype=float)
        if pred.shape != (HORIZON,) or not np.all(np.isfinite(pred)):
            raise RuntimeError("invalid prediction")
        units = np.clip(pred * inp.scale, 0.0, None)
        status = STATUS_OK
    except Exception:
        units = fallback_units(sales, origin)
        status = STATUS_FALLBACK
    return revenue_from_units(units, inp.price), units, status
