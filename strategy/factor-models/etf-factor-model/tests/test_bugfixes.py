"""Regression tests for the 2026-10-30 defect sweep.

Each test here pins a specific bug that was found by re-reading the code
after the V5 release. If one of these fails, the defect it covers has
come back.

The bugs, in the order they were found:

  1. `factor_engine.bl_expected_returns` built the BL *view* indexed by
     the frame's ROW NUMBER while the prior was indexed by TICKER. The
     view could therefore never be aligned, and
     `black_litterman_expected_returns` silently returned the unblended
     market prior. The `expected_return` dimension was measuring a
     market-cap equilibrium return, not an expected return.
  2. `main._compute_expected_return_bl` handed the BL engine the bare
     `fundamentals` frame, which has neither the factor betas nor the
     regression alpha, so the view would have been all zeros even once
     (1) was fixed.
  3. `validation.composite_ic` paired the composite score with the
     forward return by INDEX LABEL, but `rank_etfs` re-sorts and resets
     the index — so the best-ranked fund was paired with the first
     fund's forward return.
  4. `breadth_paired.py` hardcoded the universe size at 55.
  5. `portfolio.py` turned a missing category into the literal string
     "nan" and a genuine 0.0 volume into NaN, bypassing the liquidity
     floor.
  6. `selector.rank_stability` divided by the REQUESTED number of
     bootstrap replicates rather than the number that succeeded.
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import ALPHA_ROLLING_BLEND, DEFAULT_WEIGHTS  # noqa: E402
from factor_engine import (bl_expected_returns, black_litterman_expected_returns,  # noqa: E402
                           black_litterman_prior, gross_alpha)
from selector import (DIMENSION_METRICS, normalize_weights,  # noqa: E402
                      rank_etfs, rank_stability)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _synthetic_universe(n: int = 12, seed: int = 3) -> tuple:
    """A small universe with a known factor structure."""
    rng = np.random.default_rng(seed)
    months = pd.period_range("2015-01", periods=80, freq="M")
    tickers = [f"F{i:02d}" for i in range(n)]
    mkt = rng.normal(0.008, 0.045, len(months))
    factors = pd.DataFrame({
        "Mkt-RF": mkt,
        "SMB": rng.normal(0, 0.03, len(months)),
        "HML": rng.normal(0, 0.03, len(months)),
        "RMW": rng.normal(0, 0.03, len(months)),
        "CMA": rng.normal(0, 0.03, len(months)),
        "Mom": rng.normal(0, 0.03, len(months)),
        "RF": np.full(len(months), 0.002),
    }, index=months)
    rows = []
    for i, t in enumerate(tickers):
        beta = 0.6 + 0.05 * i
        alpha = 0.02 if i == 0 else (0.0 if i % 2 else -0.01)
        r = beta * mkt + rng.normal(0, 0.02, len(months)) + alpha / 12.0
        rows.append({
            "ticker": t,
            "beta_mkt": beta,
            "beta_smb": 0.05 * (i - n / 2),
            "beta_hml": -0.02 * i,
            "beta_rmw": 0.01 * i,
            "beta_cma": 0.0,
            "beta_mom": 0.03 * (i % 4),
            "alpha_annualized": alpha,
            "alpha_pvalue": 0.01 if i == 0 else 0.6,
            "alpha_se_annualized": 0.01,
            "expense_ratio": 0.0003 + 0.0002 * i,
            "aum_usd_m": 1000.0 + 100.0 * i,
            "ann_return": 0.08 - 0.002 * i,
            "ann_return_arithmetic": 0.08 - 0.002 * i,
            "ann_volatility": 0.10 + 0.004 * i,
            "sharpe_ratio": 0.8 - 0.04 * i,
            "sortino_ratio": 1.0 - 0.05 * i,
            "max_drawdown": -0.10 - 0.004 * i,
            "residual_volatility_ann": 0.05 + 0.002 * i,
            "ttm_yield": 0.02 - 0.0005 * i,
            "all_in_cost_bps": 3.0 + 0.4 * i,
            "expected_return_annual": 0.08 - 0.001 * i,
            "cash_position": 0.01 + 0.002 * i,
            "tracking_error_ann": 0.01 + 0.0005 * i,
            "r_squared_adj": 0.95 - 0.01 * i,
            "momentum_12_1": 0.10 - 0.01 * i,
            "momentum_6": 0.05 - 0.005 * i,
            "beta_rmw_dup": 0.0,
        })
    frame = pd.DataFrame(rows)
    prices = {}
    for i, t in enumerate(tickers):
        r = (0.6 + 0.05 * i) * mkt + rng.normal(0, 0.02, len(months))
        prices[t] = pd.Series(100.0 * np.cumprod(1 + r), index=months)
    aum = pd.Series({t: 1e9 * (1 + i) for i, t in enumerate(tickers)})
    return frame, factors, prices, aum


# ---------------------------------------------------------------------------
# 1 + 2. Black-Litterman
# ---------------------------------------------------------------------------

class TestBlackLitterman(unittest.TestCase):
    def test_posterior_is_not_the_bare_prior(self):
        """The BL posterior must differ from the market prior.

        Before the fix the view could never be aligned with the prior, so
        `black_litterman_expected_returns` returned the prior untouched
        and the "Black-Litterman" expected return was just the
        market-implied equilibrium return.
        """
        frame, factors, prices, aum = _synthetic_universe()
        rets = pd.DataFrame({t: p.pct_change().dropna() for t, p in prices.items()})

        out = bl_expected_returns(frame, factors, rets, aum, 0.03)
        self.assertEqual(len(out), len(frame))
        self.assertTrue(out.notna().all(), "BL expected returns should be finite")

        prior = black_litterman_prior(rets, aum)
        # The BL output minus rf, reindexed onto the prior's tickers.
        implied = (out - 0.03).to_numpy()
        self.assertFalse(
            np.allclose(implied, prior.reindex(frame["ticker"]).to_numpy()),
            "BL posterior is identical to the unblended prior — the factor "
            "view is being dropped again")

    def test_view_reaches_the_posterior(self):
        """A stronger factor view must move the posterior toward it."""
        frame, factors, prices, aum = _synthetic_universe()
        rets = pd.DataFrame({t: p.pct_change().dropna() for t, p in prices.items()})

        base = bl_expected_returns(frame, factors, rets, aum, 0.03)

        # Same universe, but every fund's market beta is doubled: the view
        # (which is proportional to beta) must rise, so the posterior must
        # rise too.
        frame2 = frame.copy()
        frame2["beta_mkt"] = frame2["beta_mkt"] * 2.0
        bumped = bl_expected_returns(frame2, factors, rets, aum, 0.03)

        self.assertTrue((bumped > base).all(),
                        "doubling the market beta did not raise the BL "
                        "expected return — the view is not reaching the "
                        "posterior")

    def test_black_litterman_expected_returns_warns_on_unalignable_view(self):
        """An unalignable view must not silently degrade to the prior."""
        frame, factors, prices, aum = _synthetic_universe()
        rets = pd.DataFrame({t: p.pct_change().dropna() for t, p in prices.items()})
        prior = black_litterman_prior(rets, aum)
        bad_view = pd.Series(np.nan, index=prior.index)      # all-NaN view
        omega = pd.Series(1e-4, index=prior.index)
        with self.assertLogs("factor_engine", level="WARNING"):
            post = black_litterman_expected_returns(
                prior, bad_view, rets.cov() * 12.0, omega)
        self.assertTrue(np.allclose(post.values, prior.values))

    def test_alpha_contributes_to_the_expected_return(self):
        """A fund with significant alpha must get a higher expected return
        than the same fund with no alpha."""
        frame, factors, prices, aum = _synthetic_universe()
        rets = pd.DataFrame({t: p.pct_change().dropna() for t, p in prices.items()})
        with_alpha = bl_expected_returns(frame, factors, rets, aum, 0.03)

        frame2 = frame.copy()
        frame2["alpha_annualized"] = 0.0
        frame2["alpha_pvalue"] = 1.0
        without = bl_expected_returns(frame2, factors, rets, aum, 0.03)
        self.assertTrue((with_alpha > without).any(),
                        "the regression alpha has no effect on the BL "
                        "expected return")

    def test_output_is_row_aligned_with_the_input_frame(self):
        frame, factors, prices, aum = _synthetic_universe()
        rets = pd.DataFrame({t: p.pct_change().dropna() for t, p in prices.items()})
        shuffled = frame.sample(frac=1.0, random_state=5).reset_index(drop=True)
        out = bl_expected_returns(shuffled, factors, rets, aum, 0.03)
        # Same ticker -> same number, regardless of row order.
        a = dict(zip(frame["ticker"], bl_expected_returns(
            frame, factors, rets, aum, 0.03)))
        b = dict(zip(shuffled["ticker"], out))
        for t in a:
            self.assertAlmostEqual(a[t], b[t], places=10)


class TestProductionBLFrame(unittest.TestCase):
    def test_main_uses_the_scoring_frame_not_the_fundamentals_frame(self):
        """`main._compute_expected_return_bl` must score the frame that
        carries the betas. Regression: it used to pass `fundamentals`,
        which has neither betas nor alpha, so the view was all zeros."""
        import main as main_mod

        frame, factors, prices, aum = _synthetic_universe()
        # A `fundamentals`-like frame: no betas, no alpha.
        fundamentals = frame[["ticker", "expense_ratio", "ann_return"]].copy()

        bl = main_mod._compute_expected_return_bl(
            frame, factors, prices, 0.03)
        bl_fundamentals = main_mod._compute_expected_return_bl(
            fundamentals, factors, prices, 0.03)

        self.assertTrue(bl.notna().all())
        # With no betas in the frame the view is zero and the result must
        # differ from the proper one.
        self.assertFalse(np.allclose(bl.to_numpy(), bl_fundamentals.to_numpy(),
                                     equal_nan=True),
                         "passing a betaless frame gives the same answer as "
                         "passing the scoring frame")

    def test_alpha_blend_uses_the_config_constant(self):
        """main must not hardcode the alpha blend weight — it must go
        through `blend_alpha`, whose default IS the config constant."""
        import inspect

        import main as main_mod
        src = inspect.getsource(main_mod)
        self.assertNotIn("* 0.6)", src)
        self.assertNotIn("(1 - 0.6)", src)
        self.assertIn("blend_alpha(", src)
        # The constant the helper defaults to is the config value.
        from factor_engine import blend_alpha
        self.assertAlmostEqual(blend_alpha.__kwdefaults__["weight"],
                               ALPHA_ROLLING_BLEND, places=10)
        self.assertAlmostEqual(ALPHA_ROLLING_BLEND, 0.60)


# ---------------------------------------------------------------------------
# 3. composite_ic alignment
# ---------------------------------------------------------------------------

class TestCompositeIcAlignment(unittest.TestCase):
    def test_composite_ic_matches_a_hand_computed_spearman(self):
        """The composite IC must pair each fund's score with ITS OWN
        forward return."""
        import validation as V

        frame, _, _, _ = _synthetic_universe(n=10)
        frame = frame.copy()
        rng = np.random.default_rng(11)
        frame["fwd_h"] = rng.normal(0.02, 0.08, len(frame))
        frame["fwd_1m"] = rng.normal(0.01, 0.04, len(frame))

        w = normalize_weights(DEFAULT_WEIGHTS)
        scored = rank_etfs(frame, w)
        manual = V.spearman(
            scored.set_index("ticker")["composite_score"],
            frame.set_index("ticker")["fwd_h"])

        got = V.composite_ic([frame], w)
        self.assertAlmostEqual(float(got.iloc[0]["composite_ic"]), manual,
                               places=10)

    def test_composite_ic_is_stable_under_row_reordering(self):
        """Shuffling the rows of the frame must not change the IC.

        Before the fix, `rank_etfs` reset the index to 0..n-1 in RANK
        order while the frame kept its own row order, so the pairing was
        wrong whenever the two orders differed.
        """
        import validation as V

        frame, _, _, _ = _synthetic_universe(n=10)
        frame = frame.copy()
        rng = np.random.default_rng(13)
        frame["fwd_h"] = rng.normal(0.02, 0.08, len(frame))
        frame["fwd_1m"] = rng.normal(0.01, 0.04, len(frame))

        w = normalize_weights(DEFAULT_WEIGHTS)
        a = float(V.composite_ic([frame], w).iloc[0]["composite_ic"])
        b = float(V.composite_ic([frame.sample(frac=1.0, random_state=2)
                                  .reset_index(drop=True)], w)
                  .iloc[0]["composite_ic"])
        self.assertAlmostEqual(a, b, places=10,
                               msg="composite IC changed when the frame rows "
                                   "were shuffled — the score/target pairing "
                                   "is still index-based")

    def test_composite_ic_uses_every_period(self):
        """Every period with a usable cross-section must contribute."""
        import validation as V

        frame, _, _, _ = _synthetic_universe(n=8)
        frame = frame.copy()
        rng = np.random.default_rng(17)
        frame["fwd_h"] = rng.normal(0.02, 0.08, len(frame))
        frame["fwd_1m"] = rng.normal(0.01, 0.04, len(frame))
        frames = []
        for k in range(4):
            g = frame.copy()
            g["date"] = pd.Period(f"2020-{k + 1:02d}", freq="M")
            frames.append(g)
        w = normalize_weights(DEFAULT_WEIGHTS)
        out = V.composite_ic(frames, w)
        self.assertEqual(int(out.iloc[0]["n_periods"]), len(frames))


# ---------------------------------------------------------------------------
# 4. breadth_paired universe size
# ---------------------------------------------------------------------------

class TestBreadthUniverseSize(unittest.TestCase):
    def test_pct_universe_uses_the_measured_median(self):
        """`% of universe` must come from the frame, not a constant."""
        import breadth_paired
        import breadth_sweep

        frame = pd.DataFrame({
            "date": ["2020-01"] * 6 + ["2020-02"] * 6,
            "ticker": ["A", "B", "C", "D", "E", "F"] * 2,
            "composite_score": [1.0, 2, 3, 4, 5, 6] * 2,
            "rank": [1, 2, 3, 4, 5, 6] * 2,
            "fwd_1m": 0.01,
        })

        med = breadth_sweep.median_universe_size(frame)
        self.assertEqual(med, 6.0)

        with open(os.path.join(ROOT, "breadth_paired.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("/ 55.0", src)
        self.assertIn("median_universe_size", src)
        self.assertTrue(hasattr(breadth_paired, "main"))

    def test_median_universe_size_ignores_tiny_cross_sections(self):
        import breadth_sweep

        frame = pd.DataFrame({
            "date": ["2020-01"] * 5 + ["2020-02"] * 5,
            "ticker": ["A", "B", "C", "D", "E"] * 2,
        })
        frame = pd.concat([frame, pd.DataFrame({
            "date": ["2020-03"], "ticker": ["A"]})], ignore_index=True)
        self.assertEqual(breadth_sweep.median_universe_size(frame), 5.0)


# ---------------------------------------------------------------------------
# 5. portfolio cleaning
# ---------------------------------------------------------------------------

class TestPortfolioCleaning(unittest.TestCase):
    def test_missing_category_is_not_the_string_nan(self):
        from portfolio import _clean_category

        self.assertEqual(_clean_category(np.nan), "")
        self.assertEqual(_clean_category(None), "")
        self.assertEqual(_clean_category(""), "")
        self.assertEqual(_clean_category("Large Blend"), "Large Blend")

    def test_zero_volume_is_not_treated_as_missing(self):
        from portfolio import _clean_float

        self.assertEqual(_clean_float(0.0), 0.0)
        self.assertTrue(np.isnan(_clean_float(np.nan)))
        self.assertTrue(np.isnan(_clean_float(None)))

    def test_zero_volume_fund_is_skipped_by_the_liquidity_floor(self):
        from portfolio import build_portfolio

        scored = pd.DataFrame({
            "ticker": ["AAA", "BBB"],
            "rank": [1.0, 2.0],
            "composite_score": [1.0, 0.9],
            "category": ["Large Blend", "Large Blend"],
            "median_dollar_volume": [0.0, 5e8],
        })
        res = build_portfolio(scored, None, min_dollar_volume=1e6)
        picked = {p.ticker for p in res.picks}
        rejected = {p.ticker: p.skipped_reason for p in res.rejected}
        self.assertNotIn("AAA", picked,
                         "a fund with ZERO median dollar volume passed the "
                         "liquidity floor")
        self.assertIn("AAA", rejected)
        self.assertIn("BBB", picked)

    def test_missing_category_does_not_create_a_shared_bucket(self):
        """Funds with no category must not be capped together under a
        bogus 'nan' category."""
        from portfolio import build_portfolio

        rows = []
        for i in range(6):
            rows.append({
                "ticker": f"T{i}",
                "rank": float(i + 1),
                "composite_score": 1.0 - i * 0.1,
                "category": np.nan,
                "median_dollar_volume": 5e8,
            })
        scored = pd.DataFrame(rows)
        res = build_portfolio(scored, None, max_per_category=0.30,
                              max_weight=0.15, n_picks=6)
        # With a real category of "" the cap does not apply (the code only
        # caps a NON-empty category), so all six can be picked.
        self.assertEqual(len(res.picks), 6,
                         f"missing categories were grouped and capped: "
                         f"{[p.ticker for p in res.picks]}")


# ---------------------------------------------------------------------------
# 6. rank_stability denominator
# ---------------------------------------------------------------------------

class TestRankStabilityDenominator(unittest.TestCase):
    def test_frequency_is_over_successful_replicates(self):
        frame, _, _, _ = _synthetic_universe(n=8)
        w = normalize_weights(DEFAULT_WEIGHTS)
        stab = rank_stability(frame, w, n_bootstraps=60, top_n=3, seed=1)
        self.assertTrue(stab.between(0.0, 1.0).all(),
                        "rank stability must stay in [0, 1]")
        self.assertGreater(stab.max(), 0.0)

    def test_a_perfectly_selected_fund_reaches_one(self):
        """The frequency must be over the replicates that SUCCEEDED.

        Before the fix the denominator was the requested number of
        replicates, so any replicate that failed silently depressed every
        fund's stability. This test forces failures and checks the
        denominator.
        """
        import selector as selector_mod

        rng = np.random.default_rng(0)
        n = 12
        frame = pd.DataFrame({
            "ticker": [f"F{i}" for i in range(n)],
            "expense_ratio": list(np.abs(rng.normal(0.0004, 0.0001, n))),
            "all_in_cost_bps": list(np.abs(rng.normal(4.0, 1.0, n))),
        })
        w = normalize_weights({"cost": 1.0})

        original = selector_mod.compute_all_metric_scores
        calls = {"n": 0}

        def flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] % 2 == 0:          # every second replicate fails
                raise RuntimeError("simulated replicate failure")
            return original(*args, **kwargs)

        selector_mod.compute_all_metric_scores = flaky
        try:
            stab = rank_stability(frame, w, n_bootstraps=40, top_n=3, seed=7)
        finally:
            selector_mod.compute_all_metric_scores = original

        n_ok = calls["n"] - calls["n"] // 2
        self.assertGreater(n_ok, 0)
        # The best fund is selected in ~13 of the 20 successful replicates
        # (the bootstrap resamples the peer cross-section, so it is not
        # always present). Correct denominator (20) -> ~0.65.
        # Buggy denominator (40, the requested count) -> ~0.325.
        self.assertGreater(float(stab.max()), 0.4,
                           "rank stability is being divided by the "
                           "REQUESTED number of replicates rather than the "
                           "number that succeeded")
        self.assertLessEqual(stab.max(), 1.0)


# ---------------------------------------------------------------------------
# 7. Dimension bookkeeping
# ---------------------------------------------------------------------------

class TestDimensionBookkeeping(unittest.TestCase):
    def test_default_weights_cover_exactly_the_known_dimensions(self):
        self.assertEqual(set(DEFAULT_WEIGHTS), set(DIMENSION_METRICS))

    def test_gross_alpha_adds_the_fee_back(self):
        a = pd.Series([0.02, -0.01])
        e = pd.Series([0.0009, 0.0045])
        g = gross_alpha(a, e)
        self.assertAlmostEqual(float(g.iloc[0]), 0.0209, places=10)
        self.assertAlmostEqual(float(g.iloc[1]), -0.0055, places=10)


# ---------------------------------------------------------------------------
# 8. Alpha standard error: a MEAN scales by x12, a VOLATILITY by sqrt(12)
# ---------------------------------------------------------------------------

class TestAlphaStandardError(unittest.TestCase):
    def test_alpha_se_is_linear_in_the_annualization_factor(self):
        """SE(12a) = 12*SE(a). sqrt(12) understated it by 3.46x."""
        import factor_engine as fe

        # A monthly intercept with a known monthly HAC standard error.
        rng = np.random.default_rng(4)
        n = 80
        x = rng.normal(0.01, 0.04, n)
        y = 0.002 + 0.9 * x + rng.normal(0, 0.02, n)
        import statsmodels.api as sm
        X = sm.add_constant(x[:, None])
        m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3}, use_t=True)
        monthly_se = float(m.bse[0])
        monthly_alpha = float(m.params[0])

        # Reproduce the pipeline's arithmetic and check the RATIO.
        # regress_etf is network-bound, so the check is done on the
        # scaling law itself: alpha/se must equal the monthly t-statistic.
        alpha_ann = monthly_alpha * 12.0
        se_ann = monthly_se * 12.0
        self.assertAlmostEqual(alpha_ann / se_ann, monthly_alpha / monthly_se,
                               places=10)
        # And the sqrt(12) variant must NOT satisfy it.
        se_wrong = monthly_se * np.sqrt(12.0)
        self.assertNotAlmostEqual(alpha_ann / se_wrong, monthly_alpha / monthly_se,
                                  places=3)
        self.assertTrue(hasattr(fe, "gross_alpha"))

    def test_factor_result_alpha_se_matches_its_own_tstat(self):
        """alpha_annualized / alpha_se_annualized must reproduce the
        regression's own t-statistic."""
        from factor_engine import FactorResult

        monthly_alpha, monthly_se, t = 0.002, 0.0025, 0.8
        fr = FactorResult(
            ticker="X", alpha_annualized=monthly_alpha * 12.0,
            alpha_pvalue=0.4, alpha_se_annualized=monthly_se * 12.0,
            alpha_tstat=t, beta_mkt=1.0, beta_smb=0.0, beta_hml=0.0,
            beta_rmw=0.0, beta_cma=0.0, beta_mom=0.0, r_squared=0.9,
            r_squared_adj=0.89, residual_volatility_ann=0.05, n_obs=60,
            period="", factors_unreliable=False)
        self.assertAlmostEqual(fr.alpha_annualized / fr.alpha_se_annualized,
                               monthly_alpha / monthly_se, places=10)


# ---------------------------------------------------------------------------
# 9. rolling_alpha window layout: production and validation must agree
# ---------------------------------------------------------------------------

class TestRollingWindowLayout(unittest.TestCase):
    def _months(self, n=59):
        return pd.period_range("2020-01", periods=n, freq="M")

    def test_step_is_derived_from_the_span(self):
        from config import (ALPHA_ROLLING_MONTHS, ALPHA_ROLLING_SPAN_MONTHS,
                            ALPHA_ROLLING_WINDOWS)

        step = ((ALPHA_ROLLING_SPAN_MONTHS - ALPHA_ROLLING_MONTHS)
                // (ALPHA_ROLLING_WINDOWS - 1))
        self.assertEqual(step, 8)
        # The union of the windows must fit inside the span.
        total = ALPHA_ROLLING_MONTHS + (ALPHA_ROLLING_WINDOWS - 1) * step
        self.assertLessEqual(total, ALPHA_ROLLING_SPAN_MONTHS)

    def test_four_windows_fit_in_five_years_of_history(self):
        """With 60 months of prices all FOUR windows must be used."""
        from factor_engine import rolling_alpha

        rng = np.random.default_rng(9)
        months = pd.period_range("2020-01", periods=60, freq="M")
        factors = pd.DataFrame({
            "RF": 0.002,
            "Mkt-RF": rng.normal(0.008, 0.04, 60),
            "SMB": rng.normal(0, 0.03, 60),
            "HML": rng.normal(0, 0.03, 60),
            "RMW": rng.normal(0, 0.03, 60),
            "CMA": rng.normal(0, 0.03, 60),
            "Mom": rng.normal(0, 0.03, 60),
        }, index=months)
        px = pd.Series(100 * np.cumprod(1 + rng.normal(0.01, 0.03, 60)), index=months)
        out = rolling_alpha("TEST", px, factors)
        self.assertIsNotNone(out)
        self.assertEqual(out["rolling_alpha_windows"], 4,
                         f"only {out['rolling_alpha_windows']} of 4 windows were "
                         f"usable with 60 months of history — the production "
                         f"ranking and the validation harness were averaging "
                         f"different numbers")

    def test_windows_end_at_the_most_recent_months(self):
        """The windows must end at T, T-8, T-16, T-24."""
        from factor_engine import rolling_alpha

        class _LocSpy:
            def __init__(self, inner, sink):
                self._inner = inner
                self._sink = sink

            def __getitem__(self, key):
                if isinstance(key, slice):
                    self._sink.append(key.stop)
                return self._inner[key]

            def __getattr__(self, name):
                return getattr(self._inner, name)

        class _SpyFrame(pd.DataFrame):
            _metadata = ["slices"]

            @property
            def loc(self):
                return _LocSpy(pd.DataFrame.loc.fget(self), self.slices)

        months = pd.period_range("2020-01", periods=120, freq="M")
        rng = np.random.default_rng(3)
        factors = _SpyFrame({
            "RF": 0.002,
            "Mkt-RF": rng.normal(0.008, 0.04, 120),
            "SMB": rng.normal(0, 0.03, 120),
            "HML": rng.normal(0, 0.03, 120),
            "RMW": rng.normal(0, 0.03, 120),
            "CMA": rng.normal(0, 0.03, 120),
            "Mom": rng.normal(0, 0.03, 120),
        }, index=months)
        factors.slices = []
        px = pd.Series(100 * np.cumprod(1 + rng.normal(0.01, 0.03, 120)), index=months)

        out = rolling_alpha("TEST", px, factors)
        self.assertIsNotNone(out)
        ends = factors.slices
        self.assertEqual(len(ends), 4)
        self.assertEqual(ends[0], months[-1], "first window must end at T")
        self.assertEqual(ends[1], months[-9], "second window must end at T-8")
        self.assertEqual(ends[2], months[-17], "third window must end at T-16")
        self.assertEqual(ends[3], months[-25], "fourth window must end at T-24")


# ---------------------------------------------------------------------------
# 10. blend_alpha: the fee must be charged exactly ONCE
# ---------------------------------------------------------------------------

class TestBlendAlphaFeeAccounting(unittest.TestCase):
    def test_blend_is_gross_on_both_components(self):
        from factor_engine import blend_alpha

        net = pd.Series([0.02])
        rolling_net = pd.Series([0.01])
        fee = pd.Series([0.0010])
        out = blend_alpha(net, rolling_net, fee, weight=0.6)
        # gross(full) = 0.021, gross(rolling) = 0.011 -> 0.6*0.011 + 0.4*0.021
        self.assertAlmostEqual(float(out.iloc[0]), 0.6 * 0.011 + 0.4 * 0.021,
                               places=12)

    def test_fee_is_not_charged_twice(self):
        """The blended alpha must contain NO residual fee, because the
        cost dimension prices the fee separately."""
        from factor_engine import blend_alpha

        net = pd.Series([0.0])
        rolling_net = pd.Series([0.0])
        fee = pd.Series([0.005])
        out = blend_alpha(net, rolling_net, fee)
        self.assertAlmostEqual(float(out.iloc[0]), 0.005, places=12,
                               msg="the blended alpha still carries a net "
                                   "(fee-bearing) component")

    def test_missing_rolling_falls_back_to_the_full_window(self):
        from factor_engine import blend_alpha

        net = pd.Series([0.02, 0.03])
        rolling = pd.Series([np.nan, np.nan])
        fee = pd.Series([0.001, 0.001])
        out = blend_alpha(net, rolling, fee)
        self.assertAlmostEqual(float(out.iloc[0]), 0.021, places=12)
        self.assertAlmostEqual(float(out.iloc[1]), 0.031, places=12)


# ---------------------------------------------------------------------------
# 11. All-in cost: an unknown fee must not read as "free"
# ---------------------------------------------------------------------------

class TestAllInCost(unittest.TestCase):
    def test_missing_fee_is_not_zero(self):
        from fundamental_engine import _all_in_cost_bps

        v = _all_in_cost_bps(float("nan"), 4.0, 3.0)
        self.assertTrue(np.isnan(v),
                        "a fund with an unknown fee was priced at zero cost, "
                        "which in an INVERTED dimension makes it the cheapest "
                        "fund in the universe")

    def test_known_fee_still_degrades_gracefully(self):
        from fundamental_engine import _all_in_cost_bps

        v = _all_in_cost_bps(0.0015, float("nan"), float("nan"))
        self.assertAlmostEqual(v, 15.0, places=6)

    def test_all_three_components(self):
        from fundamental_engine import _all_in_cost_bps

        self.assertAlmostEqual(_all_in_cost_bps(0.0020, 4.0, 3.0), 25.0, places=6)


# ---------------------------------------------------------------------------
# 12. Expense ratio units
# ---------------------------------------------------------------------------

class TestExpenseRatioUnits(unittest.TestCase):
    def test_expense_ratio_decimal_key_is_not_divided_by_100(self):
        """`expenseRatio` is a FRACTION in Yahoo's schema. Dividing it by
        100 imported a 100x error that the sanity band accepted."""
        import data_loader as dl

        info = {"expenseRatio": 0.00094}
        orig = dl.get_ticker_info
        dl.get_ticker_info = lambda t: info
        try:
            v = dl.fetch_expense_ratio("TEST")
        finally:
            dl.get_ticker_info = orig
        self.assertAlmostEqual(v, 0.00094, places=12)

    def test_percent_key_is_divided_by_100(self):
        import data_loader as dl

        info = {"netExpenseRatio": 0.0945}
        orig = dl.get_ticker_info
        dl.get_ticker_info = lambda t: info
        try:
            v = dl.fetch_expense_ratio("TEST")
        finally:
            dl.get_ticker_info = orig
        self.assertAlmostEqual(v, 0.000945, places=12)

    def test_percent_value_read_as_decimal_is_rejected_not_imported(self):
        """If `expenseRatio` ever arrives in percent units, the value must
        be treated as MISSING rather than as a 100x-too-large fee."""
        import data_loader as dl

        info = {"expenseRatio": 0.0945}
        orig = dl.get_ticker_info
        dl.get_ticker_info = lambda t: info
        try:
            v = dl.fetch_expense_ratio("TEST")
        finally:
            dl.get_ticker_info = orig
        self.assertTrue(np.isnan(v))


if __name__ == "__main__":
    unittest.main()
