"""Small origin and alignment contract tests; no upstream fitting or VN1 data."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tweediegp_s3_adapter import (  # noqa: E402
    authors_adi,
    forecast_origin,
    latest_observed_price,
    median_sale_scale,
)


class S3AdapterTests(unittest.TestCase):
    def test_authors_adi_ignores_trailing_zeros_and_future_sales(self):
        sales = np.array([0, 0, 3, 0, 5, 0, 0, 7])
        self.assertEqual(authors_adi(sales, 7), 2.5)
        self.assertEqual(authors_adi(sales, 8), 8 / 3)
        self.assertTrue(np.isnan(authors_adi(np.zeros(5), 5)))

    def test_n1_uses_positive_sale_week_median_and_inverse(self):
        sales = np.array([0, 2, 0, 10, 6, 100])
        scale = median_sale_scale(sales, 5)
        self.assertEqual(scale, 6)
        np.testing.assert_array_equal(sales[:5] / scale * scale, sales[:5])

    def test_price_zero_is_observed_but_future_and_missing_are_not(self):
        self.assertEqual(latest_observed_price(np.array([4, np.nan, 0, 99]), 3), 0)
        self.assertEqual(latest_observed_price(np.array([4, np.nan, np.nan, 99]), 3), 4)
        self.assertTrue(np.isnan(latest_observed_price(np.array([np.nan, np.nan, 99]), 2)))

    def test_aligned_status_and_revenue_with_excluded_series(self):
        sales = np.array([[0, 2, 0, 0, 4, 0], [2, 3, 4, 5, 6, 7], [0, 1, 0, 0, 3, 0]])
        prices = np.array([[np.nan, 5, np.nan, 0, np.nan, 100],
                           [1, 1, 1, 1, 1, 1],
                           [np.nan, np.nan, np.nan, np.nan, np.nan, 20]])
        seen = []

        def predictor(history, horizon, *, seed):
            seen.append(history.copy())
            return np.ones(horizon)

        out = forecast_origin(sales, prices, 5, predictor=predictor)
        self.assertEqual(out["status"].tolist(), ["forecast_ok", "excluded_t2_no_forecast_policy",
                                                    "units_only_no_observed_price"])
        np.testing.assert_array_equal(seen[0], [0, 2 / 3, 0, 0, 4 / 3])
        np.testing.assert_array_equal(out["units"][0], np.full(13, 3))
        np.testing.assert_array_equal(out["revenue"][0], np.zeros(13))
        self.assertTrue(np.isnan(out["units"][1]).all())
        self.assertTrue(np.isnan(out["revenue"][2]).all())
        self.assertEqual(len(seen), 2)
        self.assertEqual(out["scoring_scope"], "t2_subset_only")


if __name__ == "__main__":
    unittest.main()
