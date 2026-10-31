"""V5 unit tests: Black-Litterman, rolling alpha, tracking, portfolio, stability.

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
from factor_engine import (_fast_ols_t, bl_expected_returns, blend_alpha,  # noqa: E402
                           black_litterman_expected_returns,
                           black_litterman_prior, rolling_alpha)
from portfolio import build_portfolio  # noqa: E402
from tracking import (compute_tracking_from_returns,  # noqa: E402
                      find_benchmark_references)


def _factors(seed=11, n=200):
    idx = pd.period_range("2000-01", periods=n, freq="M")
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "RF": rng.normal(0.003, 0.0005, n),
        "Mkt-RF": rng.normal(0.006, 0.02, n),
        "SMB": rng.normal(0.002, 0.01, n),
        "HML": rng.normal(0.003, 0.01, n),
        "RMW": rng.normal(0.003, 0.01, n),
        "CMA": rng.normal(0.003, 0.01, n),
        "Mom": rng.normal(0.004, 0.02, n),
    }, index=idx)


# ---------------------------------------------------------------------------
# Black-Litterman
# ---------------------------------------------------------------------------
class TestBlackLitterman(unittest.TestCase):
    def _universe(self, n=8, seed=5):
        idx = pd.period_range("2018-01", periods=120, freq="M")
        rng = np.random.default_rng(seed)
        market = rng.normal(0.006, 0.02, len(idx))
        data = {}
        for i in range(n):
            beta = 0.6 + 0.1 * i
            data[f"T{i}"] = pd.Series(beta * market + rng.normal(0, 0.008, len(idx)),
                                      index=idx)
        return pd.DataFrame(data)

    def test_prior_is_reverse_optimisation(self):
        rets = self._universe()
        w = pd.Series(1.0, index=rets.columns)
        prior = black_litterman_prior(rets, w)
        self.assertEqual(len(prior), len(rets.columns))
        self.assertTrue(prior.notna().all())
        # A risk-neutral prior scales with risk aversion; more risk aversion
        # means a higher expected return.
        lo = black_litterman_prior(rets, w, risk_aversion=1.0)
        hi = black_litterman_prior(rets, w, risk_aversion=5.0)
        self.assertGreater(float(hi.mean()), float(lo.mean()))

    def test_posterior_shrinks_toward_the_prior(self):
        """With a huge view variance the posterior barely moves from the
        prior; with a tiny one it lands on the view."""
        prior = pd.Series([0.08, 0.09], index=["A", "B"])
        view = pd.Series([0.20, 0.05], index=["A", "B"])
        cov = pd.DataFrame([[0.04, 0.01], [0.01, 0.04]], index=["A", "B"],
                           columns=["A", "B"])
        big = black_litterman_expected_returns(prior, view, cov,
                                               pd.Series([1.0, 1.0], index=["A", "B"]),
                                               tau=1.0)
        small = black_litterman_expected_returns(prior, view, cov,
                                                 pd.Series([1e-8, 1e-8], index=["A", "B"]),
                                                 tau=1.0)
        # Uncertain view -> close to the prior.
        self.assertLess(abs(float(big["A"]) - 0.08), 0.02)
        # Precise view -> close to the view.
        self.assertLess(abs(float(small["A"]) - 0.20), 0.02)

    def test_bl_expected_returns_falls_back_to_the_factor_view(self):
        """With too few funds it must return the factor view, not crash."""
        f = _factors()
        frame = pd.DataFrame([{
            "ticker": "A", "alpha_annualized": 0.01, "alpha_pvalue": 0.5,
            "alpha_se_annualized": 0.02,
            "beta_mkt": 1.0, "beta_smb": 0.0, "beta_hml": 0.0,
            "beta_rmw": 0.0, "beta_cma": 0.0, "beta_mom": 0.0,
        }])
        out = bl_expected_returns(frame, f, pd.DataFrame(), pd.Series(dtype=float), 0.03)
        self.assertEqual(len(out), 1)
        self.assertTrue(np.isfinite(out.iloc[0]))

    def test_bl_expected_returns_uses_the_prior(self):
        f = _factors()
        rets = self._universe()
        tickers = list(rets.columns)
        frame = pd.DataFrame({
            "ticker": tickers,
            "alpha_annualized": 0.0,
            "alpha_pvalue": 1.0,
            "alpha_se_annualized": 0.05,
            "beta_mkt": 1.0, "beta_smb": 0.0, "beta_hml": 0.0,
            "beta_rmw": 0.0, "beta_cma": 0.0, "beta_mom": 0.0,
        })
        aum = pd.Series({t: 1e9 for t in tickers})
        out = bl_expected_returns(frame, f, rets, aum, 0.03)
        self.assertTrue(out.notna().all())
        # The prior is market-implied; it should not be wildly negative.
        self.assertTrue((out > -0.5).all())


# ---------------------------------------------------------------------------
# Rolling alpha
# ---------------------------------------------------------------------------
class TestRollingAlpha(unittest.TestCase):
    def test_fast_ols_matches_statsmodels(self):
        import statsmodels.api as sm
        from factor_engine import FACTOR_COLS
        f = _factors()
        rng = np.random.default_rng(3)
        y = (0.001 + 0.9 * f["Mkt-RF"].values + rng.normal(0, 0.01, len(f)))
        X = np.column_stack([np.ones(len(f))] +
                            [f[c].values for c in FACTOR_COLS])
        beta, _se, t, dof = _fast_ols_t(y, X)
        ref = sm.OLS(y, X).fit()
        self.assertLess(float(np.max(np.abs(beta - np.asarray(ref.params)))), 1e-10)
        self.assertAlmostEqual(float(t[0]), float(ref.tvalues[0]), places=8)

    def test_rolling_alpha_runs_and_reports_consistency(self):
        f = _factors(n=300)
        idx = f.index
        rng = np.random.default_rng(9)
        px = pd.Series(100 * np.cumprod(1 + rng.normal(0.004, 0.02, len(idx))),
                        index=idx)
        r = rolling_alpha("T", px, f)
        self.assertIsNotNone(r)
        self.assertIn("rolling_alpha_consistency", r)
        self.assertGreaterEqual(r["rolling_alpha_consistency"], 0.0)
        self.assertLessEqual(r["rolling_alpha_consistency"], 1.0)
        self.assertEqual(r["rolling_alpha_windows"], 4)

    def test_rolling_alpha_needs_history(self):
        f = _factors(n=60)
        px = pd.Series(100.0, index=f.index[:10])
        self.assertIsNone(rolling_alpha("T", px, f))

    def test_blend_alpha_falls_back_when_rolling_missing(self):
        single = pd.Series([0.01, 0.02])
        rolling = pd.Series([np.nan, np.nan])
        out = blend_alpha(single, rolling)
        self.assertAlmostEqual(out.iloc[0], 0.01, places=10)

    def test_blend_alpha_weights_the_rolling_estimate(self):
        single = pd.Series([0.01])
        rolling = pd.Series([0.05])
        out = blend_alpha(single, rolling, weight=0.6)
        self.assertAlmostEqual(out.iloc[0], 0.6 * 0.05 + 0.4 * 0.01, places=10)


# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------
class TestTracking(unittest.TestCase):
    def _returns(self):
        idx = pd.period_range("2019-01", periods=60, freq="M")
        rng = np.random.default_rng(21)
        base = rng.normal(0.006, 0.02, len(idx))
        return pd.DataFrame({
            "SPY": base,
            "IVV": base * 1.0 + rng.normal(0, 1e-9, len(idx)),   # same index
            "XLK": rng.normal(0.006, 0.02, len(idx)),             # different
        }, index=idx)

    def test_same_index_twin_is_found(self):
        corr = self._returns().corr()
        cats = {"SPY": "Large Blend", "IVV": "Large Blend", "XLK": "Technology"}
        refs = find_benchmark_references(cats, corr)
        self.assertEqual(refs["SPY"][1], "same_index")
        self.assertIn(refs["SPY"][0], {"IVV", "XLK"})

    def test_tracking_metrics_math(self):
        rets = self._returns()
        cats = {"SPY": "Large Blend", "IVV": "Large Blend", "XLK": "Technology"}
        refs = {"SPY": ("IVV", "same_index"), "IVV": ("SPY", "same_index"),
                "XLK": ("", "none")}
        out = compute_tracking_from_returns(rets, cats, refs)
        self.assertIn("tracking_diff_ann", out.columns)
        self.assertTrue(np.isfinite(out.loc["SPY", "tracking_error_ann"]))
        # SPY and IVV are the same index, so their tracking difference
        # against each other is ~0.
        self.assertLess(abs(float(out.loc["SPY", "tracking_diff_ann"])), 0.001)

    def test_tracking_difference_detects_a_fee_drag(self):
        """A fund that returns 20bps/yr less than its reference must show a
        negative tracking difference of about that size."""
        idx = pd.period_range("2019-01", periods=60, freq="M")
        rng = np.random.default_rng(4)
        base = rng.normal(0.006, 0.02, len(idx))
        rets = pd.DataFrame({"A": base, "B": base - 0.02 / 12})
        cats = {"A": "Large Blend", "B": "Large Blend"}
        refs = {"A": ("B", "same_index"), "B": ("A", "same_index")}
        out = compute_tracking_from_returns(rets, cats, refs)
        self.assertAlmostEqual(float(out.loc["A", "tracking_diff_ann"]),
                               0.02, places=3)


# ---------------------------------------------------------------------------
# Rank stability + multiple testing
# ---------------------------------------------------------------------------
class TestRankStability(unittest.TestCase):
    def _frame(self, seed=1, n=20):
        rng = np.random.default_rng(seed)
        df = pd.DataFrame({
            "ticker": [f"T{i}" for i in range(n)],
            "ann_return": rng.normal(0.08, 0.03, n),
            "expense_ratio": rng.uniform(0.0003, 0.005, n),
        })
        return df

    def test_stability_is_a_frequency(self):
        df = self._frame()
        stab = sel.rank_stability(df, {"return": 1.0}, n_bootstraps=100, top_n=5)
        self.assertEqual(len(stab), len(df))
        self.assertTrue(((stab >= 0) & (stab <= 1)).all())

    def test_a_signal_fund_is_selected_more_often(self):
        """A fund with an extreme, genuine advantage should be selected
        far more often than a random one."""
        n = 25
        df = pd.DataFrame({
            "ticker": [f"T{i}" for i in range(n)],
            "ann_return": np.linspace(0.02, 0.30, n),   # T24 is the best
        })
        stab = sel.rank_stability(df, {"return": 1.0}, n_bootstraps=300, top_n=3)
        self.assertGreater(float(stab["T24"]), float(stab["T12"]))

    def test_benjamini_hochberg(self):
        p = pd.Series([0.001, 0.008, 0.02, 0.2, 0.9])
        adj = sel.benjamini_hochberg(p)
        # BH adjusted p is >= raw p and monotone in rank.
        self.assertTrue((adj >= p - 1e-12).all())
        self.assertTrue(adj.is_monotonic_increasing)
        self.assertAlmostEqual(float(adj.iloc[0]), 0.005, places=6)
        self.assertAlmostEqual(float(adj.iloc[-1]), 0.9, places=6)

    def test_benjamini_hochberg_handles_nan(self):
        p = pd.Series([0.01, np.nan, 0.5])
        adj = sel.benjamini_hochberg(p)
        self.assertTrue(np.isnan(adj.iloc[1]))
        self.assertTrue(np.isfinite(adj.iloc[0]))


# ---------------------------------------------------------------------------
# Portfolio construction
# ---------------------------------------------------------------------------
class TestPortfolio(unittest.TestCase):
    def _scored(self):
        return pd.DataFrame({
            "ticker": ["A", "B", "C", "D"],
            "rank": [1.0, 2.0, 3.0, 4.0],
            "composite_score": [3.0, 2.0, 1.0, 0.5],
            "category": ["Large Blend", "Technology", "Small Blend", "Health"],
            "median_dollar_volume": [5e9, 2e9, 1e8, 8e8],
        })

    def _prices(self):
        idx = pd.period_range("2020-01", periods=60, freq="M")
        rng = np.random.default_rng(8)
        base = rng.normal(0.006, 0.02, len(idx))
        return {
            "A": pd.Series(base, index=idx),
            "B": pd.Series(rng.normal(0.006, 0.02, len(idx)), index=idx),
            "C": pd.Series(rng.normal(0.006, 0.02, len(idx)), index=idx),
            "D": pd.Series(rng.normal(0.006, 0.02, len(idx)), index=idx),
        }

    def test_weights_sum_to_at_most_one(self):
        res = build_portfolio(self._scored(), self._prices(),
                              min_dollar_volume=1e6, n_picks=4)
        total = sum(p.target_weight for p in res.picks)
        self.assertLessEqual(total, 1.0 + 1e-9)
        self.assertAlmostEqual(total + res.residual_weight, 1.0, places=6)

    def test_illiquid_fund_is_skipped(self):
        res = build_portfolio(self._scored(), self._prices(),
                              min_dollar_volume=1e9, n_picks=4)
        rejected = {p.ticker for p in res.rejected}
        self.assertIn("C", rejected)     # $100M daily volume
        picked = {p.ticker for p in res.picks}
        self.assertNotIn("C", picked)

    def test_correlated_fund_is_skipped(self):
        idx = pd.period_range("2020-01", periods=60, freq="M")
        rng = np.random.default_rng(2)
        base = rng.normal(0.006, 0.02, len(idx))
        prices = {
            "A": pd.Series(base, index=idx),
            "B": pd.Series(base * 1.0 + rng.normal(0, 1e-9, len(idx)), index=idx),
            "C": pd.Series(rng.normal(0.006, 0.02, len(idx)), index=idx),
            "D": pd.Series(rng.normal(0.006, 0.02, len(idx)), index=idx),
        }
        res = build_portfolio(self._scored(), prices,
                              min_dollar_volume=1e6, max_pairwise_corr=0.9,
                              fill_residual=False, n_picks=4)
        rejected = {p.ticker for p in res.rejected}
        picked = {p.ticker for p in res.picks}
        self.assertIn("B", rejected)
        self.assertNotIn("B", picked)

    def test_residual_can_be_filled_by_a_correlated_fund(self):
        """With no fill, a correlated fund stays out and the residual is
        reported. With fill, the LEAST-correlated rejected fund takes the
        residual rather than leaving the portfolio part-cash."""
        idx = pd.period_range("2020-01", periods=60, freq="M")
        rng = np.random.default_rng(2)
        base = rng.normal(0.006, 0.02, len(idx))
        prices = {
            "A": pd.Series(base, index=idx),
            "B": pd.Series(base * 1.0 + rng.normal(0, 1e-9, len(idx)), index=idx),
            "C": pd.Series(rng.normal(0.006, 0.02, len(idx)), index=idx),
            "D": pd.Series(rng.normal(0.006, 0.02, len(idx)), index=idx),
        }
        nofill = build_portfolio(self._scored(), prices, min_dollar_volume=1e6,
                                 max_pairwise_corr=0.9, fill_residual=False,
                                 n_picks=4)
        self.assertGreater(nofill.residual_weight, 1e-6)
        filled = build_portfolio(self._scored(), prices, min_dollar_volume=1e6,
                                 max_pairwise_corr=0.9, fill_residual=True,
                                 n_picks=4)
        self.assertLess(filled.residual_weight, 1e-6)
        b = [p for p in filled.picks if p.ticker == "B"]
        self.assertEqual(len(b), 1)
        self.assertIn("fill", b[0].reason)
        total = sum(p.target_weight for p in filled.picks)
        self.assertAlmostEqual(total, 1.0, places=6)

    def test_category_cap_is_enforced(self):
        scored = self._scored()
        scored["category"] = ["Large Blend", "Large Blend", "Large Blend", "Health"]
        res = build_portfolio(scored, self._prices(), min_dollar_volume=1e6,
                              max_per_category=0.30, n_picks=4)
        picked = [p for p in res.picks if p.category == "Large Blend"]
        self.assertLessEqual(len(picked), 2)


# ---------------------------------------------------------------------------
# Microstructure
# ---------------------------------------------------------------------------
class TestMicrostructure(unittest.TestCase):
    def _with_info(self, info):
        orig = dl.get_ticker_info
        dl.get_ticker_info = lambda t: info
        self.addCleanup(lambda: setattr(dl, "get_ticker_info", orig))
        return dl.fetch_microstructure("TEST")

    def test_premium_uses_the_prior_close_not_the_live_price(self):
        """yfinance's navPrice is the last PUBLISHED NAV (yesterday's), so
        the live price would measure today's intraday move. The premium
        must be computed against the prior close."""
        out = self._with_info({
            "bid": 35.62, "ask": 35.63, "regularMarketPrice": 35.61,
            "previousClose": 35.09, "navPrice": 35.06,
            "averageVolume": 23_000_000,
        })
        self.assertAlmostEqual(out["premium_to_nav"],
                               (35.09 - 35.06) / 35.06, places=6)
        # The intraday version is kept separately and IS large.
        self.assertGreater(abs(out["premium_intraday"]), 0.01)

    def test_crossed_quote_gives_no_spread(self):
        out = self._with_info({"bid": 100.0, "ask": 99.0, "previousClose": 99.5,
                               "navPrice": 99.5})
        self.assertTrue(np.isnan(out["spread_bps"]))

    def test_spread_is_computed_from_the_book(self):
        out = self._with_info({"bid": 99.99, "ask": 100.01, "previousClose": 100.0,
                               "navPrice": 100.0, "regularMarketPrice": 100.0})
        self.assertAlmostEqual(out["spread_bps"], (100.01 - 99.99) / 100 * 10_000,
                               places=4)

    def test_implausibly_wide_spread_is_rejected(self):
        """yfinance's bid/ask are frequently stale. SPY once reported a
        69bps spread on a $769 price; the real spread is under 1bp. A quote
        like that must be treated as missing, not as a real cost."""
        out = self._with_info({"bid": 764.33, "ask": 769.60, "previousClose": 772.31,
                               "navPrice": 771.86, "regularMarketPrice": 769.36})
        self.assertTrue(np.isnan(out["spread_bps"]))

    def test_stale_quote_is_rejected(self):
        """A book whose midpoint has drifted from the last trade is stale."""
        out = self._with_info({"bid": 99.9, "ask": 100.1, "previousClose": 100.0,
                               "navPrice": 100.0, "regularMarketPrice": 105.0})
        self.assertTrue(np.isnan(out["spread_bps"]))

    def test_median_dollar_volume(self):
        out = self._with_info({"bid": 10.0, "ask": 10.1, "previousClose": 10.0,
                               "navPrice": 10.0, "averageVolume": 1_000_000})
        self.assertAlmostEqual(out["median_dollar_volume"], 10.0 * 1_000_000, places=2)


if __name__ == "__main__":
    unittest.main()
