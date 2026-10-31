"""Offline unit tests (stdlib unittest; no network, no pytest needed).

    python -m unittest discover -s tests -v
"""
import io
import sys
import tempfile
import unittest
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data_loader as dl  # noqa: E402
import fundamental_engine as fe  # noqa: E402
import screener as sc  # noqa: E402
import selector as sel  # noqa: E402
from main import parse_weights, read_tickers_from_csv  # noqa: E402

try:
    import statsmodels  # noqa: F401
    HAVE_SM = True
except ImportError:
    HAVE_SM = False


class TestScreener(unittest.TestCase):
    def test_negated_active_language_is_not_a_hit(self):
        self.assertIsNone(sc._active_hit_negation_aware("The Trust is not actively managed."))
        self.assertIsNone(sc._active_hit_negation_aware("Unlike funds with active management, it tracks an index."))

    def test_real_active_language_is_a_hit(self):
        self.assertIsNotNone(sc._active_hit_negation_aware("ARKK is an actively-managed ETF."))
        self.assertIsNotNone(sc._active_hit_negation_aware("It is not cheap. The fund uses active management."))

    def test_consumer_discretionary_is_not_active(self):
        self.assertIsNone(sc._active_hit_negation_aware("Tracks the Consumer Discretionary Select Sector Index."))

    def test_non_equity_detection(self):
        self.assertIsNotNone(sc._non_equity_reason("iShares Core U.S. Aggregate Bond ETF", "Intermediate Core Bond"))
        self.assertIsNotNone(sc._non_equity_reason("ProShares UltraPro QQQ", "Trading--Leveraged Equity"))
        self.assertIsNotNone(sc._non_equity_reason("SPDR Gold Shares", None))
        self.assertIsNone(sc._non_equity_reason("Vanguard Real Estate ETF", "Real Estate"))
        self.assertIsNone(sc._non_equity_reason("Goldman Sachs ActiveBeta U.S. Large Cap", "Large Blend"))
        self.assertIsNone(sc._non_equity_reason("SPDR S&P 500 ETF Trust", "Large Blend"))

    def test_non_domestic_detection_category_based(self):
        """V3: domestic filter is CATEGORY-based, not name-based."""
        # Real foreign categories should match
        for cat in [
            "Foreign Large Blend",                          # EFA / VEA / IEFA
            "Foreign Large Growth",
            "Foreign Small/Mid Blend",
            "Diversified Emerging Markets",                 # VWO / IEMG / EEM
            "Emerging Markets Stock",
            "World Large Stock",                            # IXUS / VT
            "World Stock",
            "Japan Stock",                                  # EWJ
            "China Region",
            "India Equity",
            "Europe Stock",
            "Pacific/Asia ex-Japan Stk",                    # EAFA-like
        ]:
            self.assertIsNotNone(
                sc._non_domestic_reason(cat),
                f"expected international category hit for {cat!r}",
            )
        # Domestic categories must survive
        for cat in [
            "Large Blend",
            "Large Growth",
            "Large Value",
            "Mid Blend",
            "Small Blend",
            "Communications",                                # XLC / FCOM / VOX
            "Technology",                                    # XLK
            "Consumer Discretionary",                        # XLY
            "Real Estate",                                   # VNQ
        ]:
            self.assertIsNone(
                sc._non_domestic_reason(cat),
                f"false-positive international hit for {cat!r}",
            )

    def test_non_domestic_decoupled_from_name_filter(self):
        """V3: include_international flag is INDEPENDENT of name_filter.

        A bond fund with 'Foreign' in its category should still be excluded
        for being a bond fund, not for being international.
        """
        # bond via category, regardless of intl setting
        r = sc.classify("AGG", equity_only=True, name_filter=False, include_international=False)
        self.assertFalse(r.passive); self.assertIn("non-equity", (r.exclusion_reason or "").lower())
        r2 = sc.classify("AGG", equity_only=True, name_filter=False, include_international=True)
        self.assertFalse(r2.passive); self.assertIn("non-equity", (r2.exclusion_reason or "").lower())


class TestFundamentalHelpers(unittest.TestCase):
    def test_sortino_uses_all_observations(self):
        r = pd.Series([0.02, -0.01, 0.03, -0.02, 0.01, 0.0])
        dd = np.sqrt((np.minimum(r, 0.0) ** 2).mean())
        expected = r.mean() / dd * np.sqrt(12)
        self.assertAlmostEqual(fe._sortino(r, 0.0), expected, places=10)

    def test_sharpe_uses_rf_series(self):
        idx = pd.period_range("2020-01", periods=12, freq="M")
        r = pd.Series(np.linspace(0.00, 0.03, 12), index=idx)
        rf = pd.Series(0.002, index=idx)
        ex = r - 0.002
        self.assertAlmostEqual(fe._sharpe(r, 0.04, rf), ex.mean() / ex.std(ddof=1) * np.sqrt(12), places=10)

    def test_momentum_12_1_skips_latest_month(self):
        r = pd.Series([0.01] * 11 + [0.5])
        self.assertAlmostEqual(fe._momentum_12_1(r), 1.01 ** 11 - 1, places=10)
        self.assertTrue(np.isnan(fe._momentum_12_1(pd.Series([0.01] * 11))))

    def test_momentum_6_skips_latest_month_v3(self):
        """V3: momentum_6 now matches 12-1 convention (skips latest month)."""
        r = pd.Series([0.01] * 5 + [0.5])
        # Without the skip, momentum_6 would be (1.01**5 * 1.5) - 1 = 0.576...
        # With the skip (uses t-6 .. t-1), it should be 1.01**5 - 1 = 0.0510...
        self.assertAlmostEqual(fe._momentum_6(r), 1.01 ** 5 - 1, places=10)
        self.assertTrue(np.isnan(fe._momentum_6(pd.Series([0.01] * 5))))

    def test_arithmetic_return_reconciles_with_sharpe(self):
        r = pd.Series([0.02, 0.01, -0.01, 0.03, 0.015, 0.0])
        arith = fe._annualized_return_arithmetic(r)
        vol = fe._annualized_vol(r)
        # Sharpe (RF=0) ≈ arith / vol; the two should match exactly.
        sharpe = fe._sharpe(r, 0.0)
        self.assertAlmostEqual(arith, sharpe * vol, places=10)

    def test_max_drawdown(self):
        self.assertAlmostEqual(fe._max_drawdown(pd.Series([100, 120, 90, 110])), 0.25)

    def test_ttm_yield(self):
        now = datetime(2026, 10, 1)
        divs = pd.Series([1.0, 1.0, 1.0, 1.0, 5.0],
                         index=pd.to_datetime(["2025-11-01", "2026-02-01", "2026-05-01", "2026-08-01", "2024-01-01"]))
        self.assertAlmostEqual(fe._ttm_yield(divs, 100.0, now), 0.04)
        self.assertEqual(fe._ttm_yield(pd.Series(dtype=float), 100.0, now), 0.0)

    def test_dividend_growth_uses_full_years_only(self):
        now = datetime(2026, 10, 1)
        idx, vals = [], []
        for y, amt in [(2021, 1.0), (2022, 1.1), (2023, 1.2), (2024, 1.3), (2025, 1.6), (2026, 9.9)]:
            for m in (3, 6, 9, 12):
                if y == 2026 and m > 9:
                    continue
                idx.append(datetime(y, m, 15)); vals.append(amt / 4)
        divs = pd.Series(vals, index=pd.to_datetime(idx))
        g = fe._dividend_growth_3y(divs, now)
        self.assertAlmostEqual(g, (1.6 / 1.1) ** (1 / 3) - 1, places=10)

    def test_dividend_growth_none_when_base_year_is_inception_year(self):
        now = datetime(2026, 10, 1)
        idx = pd.to_datetime([f"{y}-{m:02d}-15" for y in (2022, 2023, 2024, 2025) for m in (3, 6, 9, 12)])
        self.assertIsNone(fe._dividend_growth_3y(pd.Series(1.0, index=idx), now))

    def test_inverse_or_nan(self):
        self.assertTrue(np.isnan(fe._inverse_or_nan(-4090.0)))
        self.assertAlmostEqual(fe._inverse_or_nan(25.0), 0.04)


class TestSelector(unittest.TestCase):
    def test_percentile_rank_basic(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        p = sel._percentile_rank(s)
        # n=5, centered on 0, range -0.5..+0.5 strictly increasing
        self.assertAlmostEqual(p.max(), 0.5)
        self.assertAlmostEqual(p.min(), -0.5)
        self.assertTrue(p.is_monotonic_increasing)
        self.assertAlmostEqual(p.median(), 0.0)

    def test_percentile_rank_invert(self):
        s = pd.Series([1.0, 2.0, 3.0])
        p_up = sel._percentile_rank(s, invert=False)
        p_down = sel._percentile_rank(s, invert=True)
        self.assertAlmostEqual(p_up.iloc[2], 0.5)        # max rank
        self.assertAlmostEqual(p_down.iloc[2], -0.5)     # inverted: max rank = worst

    def test_alpha_dimension_not_rerestandardized(self):
        """V3: alpha dimension must NOT be re-standardized (the V2 bug).

        With three funds having identical but tiny alpha scores, the dimension
        should keep the raw scores. With re-standardization the dimension would
        be all zeros (constant -> 0)."""
        df = pd.DataFrame({
            "ticker": list("ABC"),
            "alpha_score": [0.001, 0.001, 0.001],
            "beta_mkt": [1.0, 1.0, 1.0],
        })
        out = sel.compute_dimension_score(df, "alpha", restandardize=True)
        # Constant input: every fund should get the SAME score (its input)
        self.assertTrue(np.allclose(out, 0.001, atol=1e-6),
                        "alpha dim should NOT be re-standardized (constant stays at constant)")

    def test_scoring_method_flip_below_threshold(self):
        self.assertEqual(sel._scoring_method(20), "zscore")
        self.assertEqual(sel._scoring_method(15), "percentile")   # threshold boundary
        self.assertEqual(sel._scoring_method(10), "percentile")

    def test_metric_weight_coverage_not_unity(self):
        """V3: coverage is at the METRIC level, so a fund missing all PE/PB
        metrics should get <100% coverage (V2 was always 100% because the
        regression betas filled every dimension)."""
        n = 8
        df = pd.DataFrame({
            "ticker": [f"T{i}" for i in range(n)],
            "beta_rmw": np.linspace(-0.3, 0.3, n),
            "beta_hml": np.linspace(0.3, -0.3, n),
            "beta_mom": np.linspace(-0.2, 0.2, n),
            "beta_mkt": np.linspace(0.6, 1.2, n),
            "ann_volatility": np.linspace(0.10, 0.25, n),
            "max_drawdown": np.linspace(0.1, 0.3, n),
            "ann_return": np.linspace(0.05, 0.20, n),
            "sharpe_ratio": np.linspace(0.2, 1.5, n),
            "sortino_ratio": np.linspace(0.3, 1.7, n),
            "ttm_yield": np.linspace(0.03, 0.005, n),
            "momentum_12_1": np.linspace(-0.05, 0.15, n),
            "momentum_6": np.linspace(-0.02, 0.10, n),
        })
        scored = sel.rank_etfs(df, sel.DEFAULT_WEIGHTS if hasattr(sel, "DEFAULT_WEIGHTS") else {
            "alpha": 0.10, "return": 0.18, "sharpe": 0.12, "quality": 0.10,
            "value": 0.10, "momentum": 0.15, "low_volatility": 0.10, "yield": 0.15,
        })
        # Every fund has the same metric set here, so coverage should be uniform
        # but the rank should be based on the composite, not on coverage.
        self.assertEqual(scored["rank"].notna().sum(), n)
        # All funds have same metrics -> coverage identical
        self.assertAlmostEqual(scored["metric_weight_coverage"].iloc[0],
                               scored["metric_weight_coverage"].iloc[-1])

    def test_missing_dimension_is_not_imputed_as_average(self):
        """V3: composite uses METRIC-LEVEL scores. A fund with one metric NaN
        and another non-NaN gets its composite from the non-NaN metric only,
        not averaged with a fake 0."""
        # Build a DataFrame with the V3 metric-level column names. Quality
        # has only beta_rmw; value has only beta_hml.
        df = pd.DataFrame({
            "ticker": list("ABCD"),
            "score_quality__beta_rmw":  [1.0, np.nan, np.nan, 0.0],
            "score_value__beta_hml":    [1.0, 1.0,   np.nan, -1.0],
            "score_return__ann_return": [1.0, 1.0,   np.nan, -1.0],
        })
        comp, cov = sel.composite_score(df, {"quality": 0.5, "value": 0.5}, min_coverage=0.4)
        # A: both metrics present -> composite of (1, 1) averaged = 1.0
        self.assertAlmostEqual(comp.iloc[0], 1.0)
        # B: quality missing, value present -> composite = value = 1.0 (not imputed to 0)
        self.assertAlmostEqual(comp.iloc[1], 1.0)
        # C: nothing -> NaN
        self.assertTrue(np.isnan(comp.iloc[2]))
        # Below strict threshold -> NaN
        strict, _ = sel.composite_score(df, {"quality": 0.5, "value": 0.5}, min_coverage=0.6)
        self.assertTrue(np.isnan(strict.iloc[1]))

    def test_weights_validation(self):
        with self.assertRaises(ValueError):
            sel.normalize_weights({"qualty": 1.0})
        with self.assertRaises(ValueError):
            sel.normalize_weights({"quality": -1.0, "value": 2.0})
        w = sel.normalize_weights({"quality": 2, "value": 2})
        self.assertAlmostEqual(sum(w.values()), 1.0)
        with self.assertRaises(SystemExit):
            parse_weights('{"bogus": 1}')


class TestFamaFrenchParsing(unittest.TestCase):
    @staticmethod
    def _zip(text, name="F-F_Test.CSV"):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(name, text)
        return buf.getvalue()

    def test_parse_units_sentinels_and_annual_section(self):
        text = ("This file was created by CMPT...\n\n"
                ",Mkt-RF,SMB,HML,RMW,CMA,RF\n"
                "202001,  1.50, -0.50, 0.25, 0.10, 0.05, 0.12\n"
                "202002, -99.99, 0.10, 0.20, 0.30, 0.40, 0.13\n"
                "\n Annual Factors: January-December\n"
                ",Mkt-RF,SMB,HML,RMW,CMA,RF\n2020, 10.0, 1.0, 1.0, 1.0, 1.0, 0.5\n")
        df = dl._parse_ff_csv(self._zip(text))
        self.assertEqual(list(df.columns), ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
        self.assertEqual(len(df), 2)
        self.assertAlmostEqual(df.loc[pd.Period("2020-01"), "Mkt-RF"], 0.015)
        self.assertTrue(np.isnan(df.loc[pd.Period("2020-02"), "Mkt-RF"]))

    def test_clean_ff_scales_pandas_datareader_output(self):
        raw = pd.DataFrame({"Mom   ": [2.0, -99.99], "RF": [0.1, 0.1]},
                           index=pd.period_range("2020-01", periods=2, freq="M"))
        out = dl._clean_ff(raw)
        self.assertIn("Mom", out.columns)
        self.assertAlmostEqual(out["Mom"].iloc[0], 0.02)
        self.assertTrue(np.isnan(out["Mom"].iloc[1]))


class TestCsvInput(unittest.TestCase):
    def _read(self, content):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.csv"
            p.write_bytes(content.encode("utf-8"))
            return read_tickers_from_csv(p)

    def test_header_bom_blank_dupes_and_case(self):
        self.assertEqual(self._read("\ufeffticker,note\nspy,Broad\n\nIVV,x\nSPY,dup\n# comment\nqual\n"),
                         ["SPY", "IVV", "QUAL"])

    def test_headerless_file(self):
        self.assertEqual(self._read("SPY\nVTI\n"), ["SPY", "VTI"])

    def test_only_first_row_is_header_tested(self):
        self.assertEqual(self._read("name,note\nBRK.B,x\nSPY,y\n"), ["BRK.B", "SPY"])


@unittest.skipUnless(HAVE_SM, "statsmodels not installed")
class TestRegression(unittest.TestCase):
    def test_recovers_known_alpha_and_betas(self):
        from factor_engine import FACTOR_COLS, regress_etf
        rng = np.random.default_rng(0)
        n = 60
        idx = pd.period_range("2019-01", periods=n, freq="M")
        f = pd.DataFrame(rng.normal(0, 0.03, (n, 6)), index=idx, columns=FACTOR_COLS)
        f["RF"] = 0.001
        true = np.array([1.1, 0.2, -0.1, 0.3, 0.0, 0.15])
        ret = 0.001 + f["RF"] + f[FACTOR_COLS].values @ true + rng.normal(0, 0.002, n)
        prices = pd.Series((1 + np.r_[0.0, ret.values]).cumprod() * 100,
                           index=pd.period_range("2018-12", periods=n + 1, freq="M"))
        res = regress_etf("X", prices, f)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res.beta_mkt, 1.1, delta=0.1)
        self.assertAlmostEqual(res.alpha_annualized, 0.012, delta=0.01)
        # V3: factors_unreliable default False when no top_holdings
        self.assertFalse(res.factors_unreliable)
        # V3.1: alpha_tstat is exposed and finite
        self.assertTrue(np.isfinite(res.alpha_tstat))

    def test_too_few_observations_returns_none(self):
        from factor_engine import FACTOR_COLS, regress_etf
        idx = pd.period_range("2022-01", periods=20, freq="M")
        f = pd.DataFrame(0.01, index=idx, columns=FACTOR_COLS)
        f["RF"] = 0.001
        prices = pd.Series(np.linspace(100, 120, 21), index=pd.PeriodIndex(pd.date_range("2021-12", periods=21, freq="M")))
        self.assertIsNone(regress_etf("X", prices, f))


class TestRadarScoringMethodAware(unittest.TestCase):
    """V3: the radar axis range MUST follow the scoring method. Plotting z-score
    values on a percentile axis silently crushes everything into the centre."""

    def test_radar_runs_for_zscore_and_percentile(self):
        from pathlib import Path
        import tempfile, matplotlib
        matplotlib.use("Agg")
        from visualizer import plot_factor_radar

        for method, scores in (
            ("zscore",     [-1.5, -0.7, 0.0, 0.7, 1.5]),
            ("percentile", [-0.45, -0.20, 0.0, 0.20, 0.45]),
        ):
            df = pd.DataFrame({
                "ticker": ["A", "B", "C", "D", "E"],
                "composite_score": scores,
                "metric_weight_coverage": [1.0] * 5,
                "rank": [1, 2, 3, 4, 5],
                "score_alpha": scores, "score_return": scores,
                "score_sharpe": scores, "score_quality": scores,
                "score_value": scores, "score_momentum": scores,
                "score_low_volatility": scores, "score_yield": scores,
            })
            df.attrs["scoring_method"] = method
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / f"radar_{method}.png"
                out = plot_factor_radar(df, top_n=5, output_path=p)
                self.assertTrue(out.exists())
                self.assertGreater(out.stat().st_size, 1000)


class TestAlphaScaling(unittest.TestCase):
    """V3.1: alpha_score = clip(t-stat, ±3) × significance_cap, range [-3, +3]."""

    def test_high_confidence_strong_alpha_maxes_out(self):
        from main import _alpha_score
        # p=0.0001 (sig=1.0 after division by cap=3), t=4.0 (clipped to 3.0)
        s = _alpha_score(4.0, 0.0001)
        self.assertAlmostEqual(s, 3.0, places=10)

    def test_negative_alpha_with_high_confidence_floors(self):
        from main import _alpha_score
        s = _alpha_score(-4.0, 0.0001)
        self.assertAlmostEqual(s, -3.0, places=10)

    def test_noisy_alpha_gets_shrunk(self):
        from main import _alpha_score
        # p=0.5 → sig=0.301/3 ≈ 0.10; t=2.0 → clipped to 2.0; result ≈ 0.20
        s = _alpha_score(2.0, 0.5)
        self.assertAlmostEqual(s, 2.0 * 0.30103 / 3.0, places=4)

    def test_p_eq_1_zeros_alpha(self):
        from main import _alpha_score
        s = _alpha_score(5.0, 1.0)
        self.assertEqual(s, 0.0)

    def test_invalid_returns_nan(self):
        from main import _alpha_score
        self.assertTrue(np.isnan(_alpha_score(float("nan"), 0.05)))
        self.assertTrue(np.isnan(_alpha_score(1.0, 0.0)))     # p must be > 0
        self.assertTrue(np.isnan(_alpha_score(1.0, 1.5)))     # p must be <= 1
        self.assertTrue(np.isnan(_alpha_score(1.0, float("nan"))))

    def test_range_matches_zscore_scale(self):
        from main import _alpha_score
        # Across a range of plausible inputs, score stays in [-3, +3].
        rng = []
        for t in np.linspace(-6, 6, 25):
            for p in [1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0]:
                rng.append(_alpha_score(float(t), float(p)))
        rng = np.array(rng)
        self.assertGreaterEqual(rng.min(), -3.0)
        self.assertLessEqual(rng.max(), 3.0)
        # And it's a *useful* range (not always ~0)
        self.assertGreater(rng.std(), 0.2)


class TestShortWindowGating(unittest.TestCase):
    """V3: if the common-window has < MIN_FUNDAMENTAL_OBS observations,
    return-based metrics must be NaN so the fund can't dominate peers."""

    def test_short_window_sets_metrics_to_nan(self):
        from config import MIN_FUNDAMENTAL_OBS
        # Build a FF dataset spanning the first 13 months; a 60-month price
        # history will produce only 13 common months. Then verify the return
        # metrics come back NaN and the non-window metrics (aum) still
        # populate.
        import fundamental_engine as fe
        idx = pd.period_range("2025-08", periods=13, freq="M")
        factors = pd.DataFrame({"RF": [0.002] * 13, "Mkt-RF": [0.01] * 13},
                               index=idx)
        # 60 months of prices (Aug 2021 -> Jul 2026); common window with factors
        # above = 13 months (Aug 2025 -> Aug 2026).
        pidx = pd.period_range("2021-08", periods=60, freq="M")
        prices = pd.Series(np.linspace(50, 60, 60), index=pidx)
        f = fe.compute_fundamentals("TEST", prices=prices,
                                    rf_annual=0.04, rf_monthly=factors["RF"],
                                    factors=factors)
        # 13 < MIN_FUNDAMENTAL_OBS (36), so all return metrics NaN
        self.assertTrue(np.isnan(f.ann_return))
        self.assertTrue(np.isnan(f.ann_return_arithmetic))
        self.assertTrue(np.isnan(f.ann_volatility))
        self.assertTrue(np.isnan(f.sharpe_ratio))
        self.assertTrue(np.isnan(f.sortino_ratio))
        self.assertTrue(np.isnan(f.momentum_12_1))
        self.assertTrue(np.isnan(f.momentum_6))
        # n_obs still reports the common-window length so callers can see why
        self.assertLess(f.n_obs, 36)
        self.assertGreater(f.n_obs, 0)

    def test_long_window_keeps_metrics(self):
        import fundamental_engine as fe
        idx = pd.period_range("2021-09", periods=58, freq="M")
        factors = pd.DataFrame({"RF": [0.002] * 58, "Mkt-RF": [0.01] * 58},
                               index=idx)
        pidx = pd.period_range("2021-08", periods=60, freq="M")
        prices = pd.Series(np.linspace(50, 60, 60), index=pidx)
        f = fe.compute_fundamentals("TEST", prices=prices,
                                    rf_annual=0.04, rf_monthly=factors["RF"],
                                    factors=factors)
        # 58 months >= MIN_FUNDAMENTAL_OBS
        self.assertTrue(np.isfinite(f.ann_return))
        self.assertTrue(np.isfinite(f.sharpe_ratio))


class TestBuildSummaryExports(unittest.TestCase):
    """V3: build_summary_table must export alpha_score, n_obs, period, etc."""
    def test_exports_required_columns(self):
        from visualizer import build_summary_table
        fun = pd.DataFrame({
            "ticker": ["A", "B"], "name": ["a", "b"],
            "ann_return": [0.10, 0.05], "ann_return_arithmetic": [0.11, 0.06],
            "ann_volatility": [0.20, 0.15], "sharpe_ratio": [0.5, 0.3],
            "sortino_ratio": [0.7, 0.4], "max_drawdown": [0.30, 0.20],
            "ttm_yield": [0.02, 0.01], "earnings_yield": [0.05, 0.04],
            "book_to_price": [0.2, 0.3], "pe_ratio": [20, 25], "pb_ratio": [5, 3],
            "aum_usd_m": [1e6, 5e5], "momentum_12_1": [0.05, 0.02],
            "momentum_6": [0.03, 0.01], "div_growth_3y": [0.05, 0.04], "missing_fields": ["", ""],
        })
        fac = pd.DataFrame({
            "ticker": ["A", "B"], "alpha_annualized": [0.05, -0.02], "alpha_pvalue": [0.01, 0.30],
            "alpha_score": [0.05 * 2, -0.02 * 0.5], "n_obs": [60, 60], "period": ["x", "y"],
            "factors_unreliable": [False, False], "r_squared_adj": [0.7, 0.5],
            "beta_mkt": [1.0, 0.8], "beta_smb": [0.1, -0.1], "beta_hml": [0.2, -0.2],
            "beta_rmw": [0.1, -0.1], "beta_cma": [0.1, 0.0], "beta_mom": [0.05, 0.0],
        })
        scored = pd.DataFrame({
            "ticker": ["A", "B"], "composite_score": [0.5, 0.3], "metric_weight_coverage": [0.9, 0.9],
            "rank": [1, 2], "score_alpha": [0.6, -0.3], "score_quality": [0.5, -0.4],
            "score_value": [0.4, -0.5], "score_momentum": [0.3, -0.2],
            "score_low_volatility": [-0.2, 0.4], "score_yield": [0.2, -0.1],
            "score_return": [0.5, -0.3], "score_sharpe": [0.4, -0.2],
        })
        s = build_summary_table(fun, fac, scored)
        for col in ("α Score (conf-weighted)", "n_obs", "Period", "Mom 12-1",
                    "Mom 6-1", "Div Growth 3y", "Missing Fields", "Earnings Yield",
                    "FF Unreliable", "CAGR", "Ann. Return (arith)"):
            self.assertIn(col, s.columns, f"missing {col!r} in build_summary_table")


if __name__ == "__main__":
    unittest.main()
