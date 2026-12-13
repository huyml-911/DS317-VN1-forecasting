"""Synthetic-array contract tests for the TweedieGP VN1 row builders (no model fitting, no VN1 data)."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tweediegp_vn1_rows import (  # noqa: E402
    build_input, fallback_units, forecast_series, latest_price, v2_scale,
)


def poisoned(sales, price, origin):
    """Copy with NaN-free garbage at indices >= origin, to prove the future is never read."""
    s, p = sales.astype(float).copy(), price.astype(float).copy()
    s[origin:] = 9999.0
    p[origin:] = 7777.0
    return s, p


class RowTests(unittest.TestCase):
    def setUp(self):
        self.n = 40
        self.sales = np.zeros(self.n)
        self.sales[[5, 8, 12, 20, 30]] = [2, 4, 6, 8, 10]
        self.price = np.full(self.n, 3.0)

    def test_s3_keeps_leading_zeros_and_median_scale(self):
        inp = build_input("S3", self.sales, self.price, 0, 25)
        self.assertEqual(len(inp.history), 25)
        self.assertEqual(inp.scale, 5.0)  # median of [2, 4, 6, 8]
        self.assertEqual(inp.plan, "fit")

    def test_s2_no_scaling(self):
        inp = build_input("S2", self.sales, self.price, 0, 25)
        self.assertEqual(inp.scale, 1.0)
        self.assertEqual(len(inp.history), 25)

    def test_s1_window_is_113_or_origin(self):
        long_sales = np.ones(200)
        long_price = np.ones(200)
        inp = build_input("S1", long_sales, long_price, 0, 150)
        self.assertEqual(len(inp.history), 113)
        self.assertEqual(inp.scale, 1.0)
        short = build_input("S1", long_sales, long_price, 0, 60)
        self.assertEqual(len(short.history), 60)

    def test_v2_starts_at_history_start_and_uses_m13(self):
        inp = build_input("V2", self.sales, self.price, 10, 25)
        self.assertEqual(len(inp.history), 15)
        # last 13 weeks before 25 are 12..24 -> units 6 + 8 = 14, age 15 -> divide by 13
        self.assertAlmostEqual(inp.scale, 14 / 13)

    def test_v2_m13_denominator_uses_age_when_young(self):
        # start 20, origin 25: age 5, units in 20..24 = 8 -> 8 / 5
        self.assertAlmostEqual(v2_scale(self.sales, 25, 20), 8 / 5)

    def test_v2_falls_back_to_m52_then_zero(self):
        sales = np.zeros(80)
        sales[10] = 52.0
        # origin 70: 13-week window 57..69 is empty, 52-week window 18..69 also empty -> zero
        self.assertEqual(v2_scale(sales, 70, 0), 0.0)
        # origin 60: 52-week window 8..59 has the sale, 13-week window 47..59 does not
        self.assertAlmostEqual(v2_scale(sales, 60, 0), 52.0 / 52)
        inp = build_input("V2", sales, np.ones(80), 0, 70)
        self.assertEqual(inp.plan, "zero")
        rev, units, status = forecast_series("V2", sales, np.ones(80), 0, 70, 0, 1, predictor=lambda *a: 1 / 0)
        self.assertEqual(status, "v2_zero_scale_zero_forecast")
        self.assertTrue(np.all(rev == 0) and np.all(units == 0))

    def test_price_s_rows_accept_zero_and_skip_nan(self):
        price = np.full(30, np.nan)
        price[3], price[9], price[10] = 5.0, 4.0, 0.0
        price[11:] = np.nan
        self.assertEqual(latest_price(price, 20, strictly_positive=False), 0.0)
        self.assertEqual(latest_price(price, 20, strictly_positive=True), 4.0)

    def test_price_none_gives_zero_revenue_status(self):
        price = np.full(self.n, np.nan)
        for row in ("S3", "S2", "S1", "V2"):
            rev, _, status = forecast_series(row, self.sales, price, 0, 25, 0, 1, predictor=lambda *a: np.ones(13))
            self.assertEqual(status, "no_preorigin_price")
            self.assertTrue(np.all(rev == 0))
        zero_price = np.zeros(self.n)  # valid for S rows, not for V2
        _, _, s_status = forecast_series("S3", self.sales, zero_price, 0, 25, 0, 1, predictor=lambda *a: np.ones(13))
        _, _, v_status = forecast_series("V2", self.sales, zero_price, 0, 25, 0, 1, predictor=lambda *a: np.ones(13))
        self.assertEqual(s_status, "ok")
        self.assertEqual(v_status, "no_preorigin_price")

    def test_no_index_at_or_after_origin_is_used(self):
        origin = 25
        s2, p2 = poisoned(self.sales, self.price, origin)
        for row in ("S3", "S2", "S1", "V2"):
            a = build_input(row, self.sales, self.price, 10, origin)
            b = build_input(row, s2, p2, 10, origin)
            np.testing.assert_array_equal(a.history, b.history)
            self.assertEqual((a.scale, a.price, a.status), (b.scale, b.price, b.status))
        np.testing.assert_array_equal(fallback_units(self.sales, origin), fallback_units(s2, origin))

    def test_inverse_scaling_and_revenue(self):
        seen = {}

        def predictor(history, horizon, seed):
            seen["h"], seen["seed"] = history, seed
            return np.full(horizon, 2.0)

        rev, units, status = forecast_series("S3", self.sales, self.price, 0, 25, 77, 1, predictor=predictor)
        self.assertEqual(seen["seed"], 77)
        np.testing.assert_allclose(seen["h"], self.sales[:25] / 5.0)
        np.testing.assert_allclose(units, 10.0)  # 2 * scale 5
        np.testing.assert_allclose(rev, 30.0)  # * price 3
        self.assertEqual(status, "ok")

    def test_fit_failure_uses_last_13_week_mean_times_price(self):
        rev, units, status = forecast_series("S2", self.sales, self.price, 0, 25, 0, 1, predictor=lambda *a: 1 / 0)
        self.assertEqual(status, "fit_failed_fallback")
        expected = self.sales[12:25].mean()
        np.testing.assert_allclose(units, expected)
        np.testing.assert_allclose(rev, expected * 3.0)


if __name__ == "__main__":
    unittest.main()
