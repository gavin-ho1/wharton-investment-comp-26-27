"""V4 unit tests: expense ratio, expected return, alpha scale, redundancy.

    python -m unittest discover -s tests -v

All offline — no network, no pytest needed.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data_loader as dl  # noqa: E402
import selector as sel  # noqa: E402
from factor_engine import (compute_expected_returns, expected_factor_returns,  # noqa: E402
                           gross_alpha, significance_shrink)


# ---------------------------------------------------------------------------
# Expense ratio
# ---------------------------------------------------------------------------
class TestExpenseRatio(unittest.TestCase):
    """yfinance 1.0 reports `netExpenseRatio` in PERCENT units."""

    def _with_info(self, info):
        orig = dl.get_ticker_info
        dl.get_ticker_info = lambda t: info
        self.addCleanup(lambda: setattr(dl, "get_ticker_info", orig))
        return dl.fetch_expense_ratio("TEST")

    def test_percent_units_converted_to_decimal(self):
        # SPY's real value: 0.0945 (percent) == 0.000945 (decimal)
        v = self._with_info({"netExpenseRatio": 0.0945})
        self.assertAlmostEqual(v, 0.000945, places=10)

    def test_known_values(self):
        for raw, expected in [(0.03, 0.0003), (0.15, 0.0015), (0.25, 0.0025)]:
            v = self._with_info({"netExpenseRatio": raw})
            self.assertAlmostEqual(v, expected, places=10)

    def test_missing_field_returns_nan(self):
        self.assertTrue(np.isnan(self._with_info({})))

    def test_absurd_value_rejected_not_imported(self):
        # 250% would be 2.5 as a decimal -> outside the sanity band
        self.assertTrue(np.isnan(self._with_info({"netExpenseRatio": 250.0})))

    def test_zero_rejected(self):
        self.assertTrue(np.isnan(self._with_info({"netExpenseRatio": 0.0})))

    def test_cost_dimension_prefers_the_cheaper_fund(self):
        """A 3bps all-in cost fund must out-score a 25bps one."""
        df = pd.DataFrame({
            "ticker": ["CHEAP", "MID", "PRICEY"],
            "all_in_cost_bps": [3.0, 15.0, 25.0],
        })
        out = sel.compute_all_metric_scores(df, ["cost"])
        cheap = out.loc[out["ticker"] == "CHEAP", "score_cost"].iloc[0]
        pricey = out.loc[out["ticker"] == "PRICEY", "score_cost"].iloc[0]
        self.assertGreater(cheap, pricey)

    def test_cost_dimension_is_inverted(self):
        df = pd.DataFrame({
            "ticker": ["A", "B", "C"],
            "all_in_cost_bps": [10.0, 5.0, 20.0],
        })
        out = sel.compute_all_metric_scores(df, ["cost"])
        # A has a higher all-in cost than B -> must score lower
        a = out.loc[out["ticker"] == "A", "score_cost__all_in_cost_bps"].iloc[0]
        b = out.loc[out["ticker"] == "B", "score_cost__all_in_cost_bps"].iloc[0]
        self.assertLess(a, b)

    def test_all_in_cost_is_fee_plus_spread_and_impact(self):
        from fundamental_engine import _all_in_cost_bps
        # 20bps fee + 4bps spread (half = 2) + 3bps impact = 25bps
        v = _all_in_cost_bps(0.0020, 4.0, 3.0)
        self.assertAlmostEqual(v, 25.0, places=6)

    def test_all_in_cost_degrades_gracefully_when_spread_missing(self):
        from fundamental_engine import _all_in_cost_bps
        v = _all_in_cost_bps(0.0015, float("nan"), float("nan"))
        self.assertAlmostEqual(v, 15.0, places=6)

    def test_market_impact_scales_with_size_and_illiquidity(self):
        from fundamental_engine import _market_impact_bps
        liquid = _market_impact_bps(0.15, 5_000_000_000.0)
        illiquid = _market_impact_bps(0.15, 2_000_000.0)
        self.assertGreater(illiquid, liquid * 10)
        self.assertGreater(liquid, 0.0)


# ---------------------------------------------------------------------------
# Alpha scaling
# ---------------------------------------------------------------------------
class TestAlphaScale(unittest.TestCase):
    """V4: the alpha metric must live on the SAME scale as every other
    dimension. V3 fed a raw [-3, +3] t-stat score into a composite whose
    other dimensions were percentile ranks spanning [-0.5, +0.5]."""

    def _frame(self):
        return pd.DataFrame({
            "ticker": ["A", "B", "C", "D", "E", "F", "G", "H"],
            "alpha_annualized": [0.02, 0.01, 0.00, -0.01, -0.02, 0.015, -0.005, 0.005],
            "alpha_pvalue": [0.20, 0.30, 0.50, 0.40, 0.25, 0.22, 0.35, 0.28],
        })

    def test_alpha_score_uses_the_percentile_scale(self):
        df = self._frame()
        s = sel.compute_alpha_score(df, method="percentile")
        # A percentile-rank dimension spans [-0.5, +0.5] before the
        # significance shrink; the alpha metric must not exceed that.
        self.assertLessEqual(float(np.nanmax(np.abs(s))), 0.5 + 1e-12)

    def test_alpha_score_uses_the_zscale_in_zscore_mode(self):
        df = self._frame()
        s = sel.compute_alpha_score(df, method="zscore")
        self.assertLessEqual(float(np.nanmax(np.abs(s))), 3.0 + 1e-12)

    def test_significance_shrink_pulls_toward_zero(self):
        df = self._frame()
        strong = df.copy()
        strong["alpha_pvalue"] = 0.001
        weak = df.copy()
        weak["alpha_pvalue"] = 0.90
        s_strong = sel.compute_alpha_score(strong, method="zscore")
        s_weak = sel.compute_alpha_score(weak, method="zscore")
        self.assertGreater(float(np.nanmax(np.abs(s_strong))),
                           float(np.nanmax(np.abs(s_weak))))

    def test_p_equal_one_scores_zero(self):
        df = self._frame()
        df["alpha_pvalue"] = 1.0
        s = sel.compute_alpha_score(df, method="zscore")
        self.assertTrue(np.allclose(s.fillna(0.0), 0.0))

    def test_gross_alpha_is_preferred_over_net(self):
        df = self._frame()
        df["alpha_gross_annualized"] = df["alpha_annualized"] + 0.001
        s = sel.compute_alpha_score(df, method="zscore")
        self.assertTrue(s.notna().all())

    def test_falls_back_to_precomputed_column(self):
        df = pd.DataFrame({"ticker": list("ABC"), "alpha_score": [0.1, 0.2, 0.3]})
        s = sel.compute_alpha_score(df, method="zscore")
        self.assertTrue(np.allclose(s, [0.1, 0.2, 0.3]))

    def test_significance_shrink_bounds(self):
        self.assertAlmostEqual(significance_shrink(1.0), 0.0)
        self.assertAlmostEqual(significance_shrink(0.001), 1.0)
        self.assertAlmostEqual(significance_shrink(0.5), 0.30103 / 3.0, places=5)
        self.assertEqual(significance_shrink(0.0), 0.0)
        self.assertEqual(significance_shrink(1.5), 0.0)
        self.assertEqual(significance_shrink(float("nan")), 0.0)


# ---------------------------------------------------------------------------
# Expected return
# ---------------------------------------------------------------------------
class TestExpectedReturn(unittest.TestCase):
    def _factors(self):
        idx = pd.period_range("2000-01", periods=120, freq="M")
        rng = np.random.default_rng(7)
        return pd.DataFrame({
            "RF": rng.normal(0.003, 0.0005, len(idx)),
            "Mkt-RF": rng.normal(0.006, 0.02, len(idx)),
            "SMB": rng.normal(0.002, 0.01, len(idx)),
            "HML": rng.normal(0.003, 0.01, len(idx)),
            "RMW": rng.normal(0.003, 0.01, len(idx)),
            "CMA": rng.normal(0.003, 0.01, len(idx)),
            "Mom": rng.normal(0.004, 0.02, len(idx)),
        }, index=idx)

    def test_factor_returns_are_annualized(self):
        f = self._factors()
        exp = expected_factor_returns(f)
        self.assertAlmostEqual(exp["Mkt-RF"], f["Mkt-RF"].mean() * 12, places=10)
        self.assertAlmostEqual(exp["RF"], f["RF"].mean() * 12, places=10)

    def test_explicit_assumptions_override_the_sample(self):
        f = self._factors()
        exp = expected_factor_returns(f, {"RF": 0.03, "Mkt-RF": 0.07})
        self.assertEqual(exp["RF"], 0.03)
        self.assertEqual(exp["Mkt-RF"], 0.07)

    def test_expected_return_matches_the_formula(self):
        f = self._factors()
        exp = expected_factor_returns(f)
        fr = pd.DataFrame([{
            "ticker": "A", "alpha_annualized": 0.01, "alpha_pvalue": 0.001,
            "beta_mkt": 1.0, "beta_smb": 0.0, "beta_hml": 0.0,
            "beta_rmw": 0.0, "beta_cma": 0.0, "beta_mom": 0.0,
        }])
        got = compute_expected_returns(fr, f, shrink=1.0).iloc[0]
        want = exp["RF"] + 0.01 * significance_shrink(0.001) + 1.0 * exp["Mkt-RF"]
        self.assertAlmostEqual(got, want, places=10)

    def test_betas_are_shrunk_toward_the_median(self):
        f = self._factors()
        rows = []
        for i, bm in enumerate([0.5, 1.0, 1.5]):
            rows.append({"ticker": f"T{i}", "alpha_annualized": 0.0,
                         "alpha_pvalue": 1.0, "beta_mkt": bm, "beta_smb": 0.0,
                         "beta_hml": 0.0, "beta_rmw": 0.0, "beta_cma": 0.0,
                         "beta_mom": 0.0})
        fr = pd.DataFrame(rows)
        full = compute_expected_returns(fr, f, shrink=1.0)
        half = compute_expected_returns(fr, f, shrink=0.5)
        # With shrinkage the spread across funds must narrow.
        self.assertLess(float(half.max() - half.min()), float(full.max() - full.min()))

    def test_noisy_alpha_is_not_capitalized(self):
        f = self._factors()
        fr = pd.DataFrame([{
            "ticker": "A", "alpha_annualized": 0.10, "alpha_pvalue": 0.95,
            "beta_mkt": 1.0, "beta_smb": 0.0, "beta_hml": 0.0,
            "beta_rmw": 0.0, "beta_cma": 0.0, "beta_mom": 0.0,
        }])
        got = compute_expected_returns(fr, f, shrink=1.0).iloc[0]
        exp = expected_factor_returns(f)
        want = exp["RF"] + 0.10 * significance_shrink(0.95) + exp["Mkt-RF"]
        self.assertAlmostEqual(got, want, places=10)
        self.assertLess(got, exp["RF"] + 0.10 * 0.1 + exp["Mkt-RF"])


# ---------------------------------------------------------------------------
# Gross alpha
# ---------------------------------------------------------------------------
class TestGrossAlpha(unittest.TestCase):
    def test_fee_is_added_back(self):
        a = pd.Series([0.01, -0.02])
        e = pd.Series([0.0015, 0.0003])
        g = gross_alpha(a, e)
        self.assertAlmostEqual(g.iloc[0], 0.0115, places=10)
        self.assertAlmostEqual(g.iloc[1], -0.0197, places=10)

    def test_missing_expense_ratio_is_treated_as_zero(self):
        a = pd.Series([0.01])
        e = pd.Series([np.nan])
        g = gross_alpha(a, e)
        self.assertAlmostEqual(g.iloc[0], 0.01, places=10)


# ---------------------------------------------------------------------------
# Redundancy
# ---------------------------------------------------------------------------
class TestRedundancy(unittest.TestCase):
    def _scores(self):
        return pd.DataFrame({
            "ticker": ["A", "B", "C"],
            "rank": [1.0, 2.0, 3.0],
            "composite_score": [1.0, 0.5, 0.1],
        })

    def _corr(self, a_b, a_c, b_c):
        return pd.DataFrame(
            [[1.0, a_b, a_c], [a_b, 1.0, b_c], [a_c, b_c, 1.0]],
            index=["A", "B", "C"], columns=["A", "B", "C"])

    def test_clone_is_flagged_against_the_better_ranked_fund(self):
        from redundancy import find_redundant
        out = find_redundant(self._scores(), self._corr(0.999, 0.90, 0.88))
        self.assertEqual(len(out), 1)
        dropped, kept, c = out[0]
        self.assertEqual(dropped, "B")
        self.assertEqual(kept, "A")
        self.assertAlmostEqual(c, 0.999, places=6)

    def test_distinct_funds_are_not_flagged(self):
        from redundancy import find_redundant
        out = find_redundant(self._scores(), self._corr(0.90, 0.85, 0.80))
        self.assertEqual(out, [])

    def test_a_fund_is_only_dropped_once(self):
        from redundancy import find_redundant
        out = find_redundant(self._scores(), self._corr(0.999, 0.999, 0.999))
        dropped = [d for d, _, _ in out]
        self.assertEqual(len(dropped), len(set(dropped)))

    def test_correlation_matrix_uses_pairwise_overlap(self):
        from redundancy import correlation_matrix
        idx = pd.period_range("2020-01", periods=30, freq="M")
        rng = np.random.default_rng(3)
        base = pd.Series(rng.normal(0.001, 0.02, 30), index=idx)
        pm = {
            "A": base,
            "B": base * 1.0 + 1e-9,          # effectively identical
            "C": pd.Series(rng.normal(0.001, 0.02, 30), index=idx),   # unrelated
        }
        corr = correlation_matrix(pm)
        self.assertGreater(corr.loc["A", "B"], 0.999)
        self.assertLess(abs(corr.loc["A", "C"]), 0.6)

    def test_short_overlap_is_not_flagged(self):
        from redundancy import correlation_matrix
        idx = pd.period_range("2020-01", periods=10, freq="M")
        rng = np.random.default_rng(3)
        base = pd.Series(rng.normal(0.001, 0.02, 10), index=idx)
        corr = correlation_matrix({"A": base, "B": base}, min_obs=24)
        self.assertTrue(np.isnan(corr.loc["A", "B"]))


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
class TestValidationHelpers(unittest.TestCase):
    def test_spearman_detects_monotone_relationship(self):
        from validation import spearman
        x = pd.Series([1, 2, 3, 4, 5])
        y = pd.Series([10, 20, 30, 40, 50])
        self.assertAlmostEqual(spearman(x, y), 1.0, places=9)

    def test_spearman_detects_inverse_relationship(self):
        from validation import spearman
        x = pd.Series([1, 2, 3, 4, 5])
        y = pd.Series([50, 40, 30, 20, 10])
        self.assertAlmostEqual(spearman(x, y), -1.0, places=9)

    def test_spearman_is_nan_on_too_few_points(self):
        from validation import spearman
        self.assertTrue(np.isnan(spearman(pd.Series([1, 2]), pd.Series([3, 4]))))

    def test_spearman_handles_nan(self):
        from validation import spearman
        x = pd.Series([1.0, 2.0, 3.0, np.nan, 5.0])
        y = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(spearman(x, y), 1.0, places=9)

    def test_ic_table_reports_per_dimension(self):
        from validation import compute_ic_table
        rows = []
        for date in pd.period_range("2020-01", periods=3, freq="M"):
            for i in range(5):
                rows.append({
                    "date": date, "ticker": f"T{i}",
                    "score_momentum": float(i),
                    "fwd_h": float(i) * 0.01,
                    "beta_mkt": 1.0, "beta_smb": 0.0,
                })
        frame = pd.DataFrame(rows)
        ic = compute_ic_table(frame, ["momentum"])
        self.assertEqual(len(ic), 1)
        self.assertAlmostEqual(ic.iloc[0]["ic_mean"], 1.0, places=6)

    def test_ic_table_neutralises_when_control_present(self):
        """With a control column present, a second IC column appears."""
        from validation import compute_ic_table
        rows = []
        for date in pd.period_range("2020-01", periods=3, freq="M"):
            for i in range(5):
                rows.append({
                    "date": date, "ticker": f"T{i}",
                    "score_momentum": float(i),
                    "fwd_h": float(i) * 0.01,
                    "beta_mkt": 1.0, "beta_smb": 0.0,
                })
        ic = compute_ic_table(pd.DataFrame(rows), ["momentum"])
        self.assertIn("ic_mkt_neutral", ic.columns)
        self.assertIn("ic_mkt_smb_neutral", ic.columns)

    def test_missing_control_raises_instead_of_silently_degrading(self):
        """A missing control must NOT fall back to a plain de-mean: that
        residual is a monotone transform of the target, so the 'neutralised'
        IC would come back identical to the raw IC and the check would look
        like it worked while measuring nothing."""
        from validation import cross_sectional_residual
        frame = pd.DataFrame({
            "date": list(pd.period_range("2020-01", periods=2, freq="M")) * 2,
            "fwd_h": [0.01, 0.02, 0.03, 0.04],
            "score_x": [1.0, 2.0, 3.0, 4.0],
        })
        with self.assertRaises(KeyError):
            cross_sectional_residual(frame, "fwd_h", ["beta_mkt"])


if __name__ == "__main__":
    unittest.main()
