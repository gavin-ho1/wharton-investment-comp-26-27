"""Command-line executable.

    python main.py
    python main.py --tickers SPY IVV QUAL MTUM VTI
    python main.py --csv-in my_etfs.csv --csv-out rankings.csv
    python main.py --weights '{"return":0.4,"sharpe":0.3,"value":0.15,"yield":0.15}'
    python main.py --portfolio --csv-portfolio-out picks.csv
    python main.py --validate --validation-universe
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import (ALPHA_SIGNIFICANCE_CAP,
                    CLOSURE_MIN_AUM_NICHE_USD,
                    CLOSURE_MIN_AUM_USD, DEFAULT_UNIVERSE, DEFAULT_WEIGHTS,
                    EXPECTED_RETURN_ASSUMPTIONS, MAX_ABS_PREMIUM_TO_NAV,
                    RANK_STABILITY_BOOTSTRAPS, RANK_STABILITY_TOP_N,
                    REDUNDANCY_CORR_THRESHOLD, TOP_N_FOR_PLOTS)
from selector import normalize_weights

logger = logging.getLogger(__name__)

_TICKER_RE = re.compile(r"^[A-Za-z0-9.\-\^]{1,12}$")
_HEADER_HINT_RE = re.compile(r"^\s*(ticker|tickers|symbol|symbols|etf|etfs|name|fund)$", re.IGNORECASE)


def read_tickers_from_csv(path: Path) -> List[str]:
    if not path.exists():
        raise SystemExit(f"CSV input file not found: {path}")

    out: List[str] = []
    seen_first_row = False
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        for row in csv.reader(fh):
            cells = [c.strip() for c in row]
            if not cells or not cells[0] or cells[0].startswith("#"):
                continue
            first = cells[0]
            if not seen_first_row:
                seen_first_row = True
                if _HEADER_HINT_RE.match(first) or not _TICKER_RE.fullmatch(first):
                    logger.info("Skipping CSV header row: %s", cells[:3])
                    continue
            if not _TICKER_RE.fullmatch(first):
                logger.warning("Ignoring non-ticker token in CSV: %r", first)
                continue
            out.append(first.upper())
    return list(dict.fromkeys(out))


def parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FF5 + momentum ETF factor screener.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--tickers", nargs="+", default=None)
    p.add_argument("--csv-in", type=Path, default=None)
    p.add_argument("--weights", type=str, default=None,
                   help="JSON dict of dimension weights; rescaled to sum to 1.")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--csv-out", type=Path, default=None, help="Write the NUMERIC summary table to CSV.")
    p.add_argument("--csv-excluded-out", type=Path, default=None,
                   help="Write every excluded ticker + reason to CSV (V3 addition).")
    p.add_argument("--csv-portfolio-out", type=Path, default=None,
                   help="Write the diversified shortlist (with target weights) to CSV. (V5)")
    p.add_argument("--plot-dir", type=Path, default=Path("."))
    p.add_argument("--allow-non-equity", action="store_true",
                   help="Do not exclude bond/commodity/crypto/leveraged/inverse/vol ETFs (not recommended).")
    p.add_argument("--no-name-filter", action="store_true",
                   help="Skip the fund-NAME non-equity filter. The category filter still applies.")
    p.add_argument("--include-international", action="store_true",
                   help="Do not exclude international/foreign-domiciled funds (V3 addition).")
    p.add_argument("--strict-passive", action="store_true")
    p.add_argument("--alpha-weight", type=float, default=None,
                   help="Override the default weight of the FF alpha dimension. "
                        "Set to 0 to disable. The remaining weights are renormalised.")
    p.add_argument("--no-dedupe", action="store_true",
                   help="Keep near-duplicate funds (e.g. SPY/IVV/VOO) in the ranking.")
    p.add_argument("--dedupe-threshold", type=float, default=None,
                   help="Override the return-correlation threshold for the redundancy filter "
                        f"(default {REDUNDANCY_CORR_THRESHOLD}).")
    p.add_argument("--min-aum", type=float, default=None,
                   help=f"Hard AUM floor in dollars (default {CLOSURE_MIN_AUM_USD:.0f}). "
                        "Funds below it are excluded as closure risks. 0 disables the screen.")
    p.add_argument("--max-premium", type=float, default=None,
                   help=f"Max absolute premium/discount to NAV allowed "
                        f"(default {MAX_ABS_PREMIUM_TO_NAV*100:.2f} percent). "
                        "0 disables the screen.")
    p.add_argument("--portfolio", action="store_true",
                   help="Build the diversified shortlist (liquidity, correlation and "
                        "category constraints). (V5)")
    p.add_argument("--no-stability", action="store_true",
                   help="Skip the bootstrap rank-stability calculation (V5). It is the "
                        "multiple-testing defence: how often each fund stays in the top N "
                        "when the peer group is resampled.")
    p.add_argument("--validate", action="store_true",
                   help="Run the walk-forward validation harness instead of the ranking.")
    p.add_argument("--validation-universe", action="store_true",
                   help="With --validate, use the wider VALIDATION_UNIVERSE from config.py.")
    p.add_argument("--verbose", "-v", action="count", default=0)
    return p.parse_args(argv)


def configure_logging(verbosity: int) -> None:
    level = logging.WARNING if verbosity == 0 else logging.INFO if verbosity == 1 else logging.DEBUG
    logging.basicConfig(level=level, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("yfinance", "peewee", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.CRITICAL if verbosity < 2 else logging.WARNING)


def parse_weights(spec: Optional[str]) -> Dict[str, float]:
    if not spec:
        return normalize_weights(DEFAULT_WEIGHTS)
    try:
        weights = json.loads(spec)
        if not isinstance(weights, dict):
            raise ValueError("--weights must be a JSON object")
        return normalize_weights({k: float(v) for k, v in weights.items()})
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise SystemExit(f"--weights: {exc}")


def _alpha_score(alpha_tstat: float, pvalue: float) -> float:
    """FF alpha as a fixed-scale z-style score (diagnostic export).

    The composite does NOT use this — it uses `selector.compute_alpha_score`,
    which standardizes cross-sectionally and then applies the significance
    shrink, so the dimension lands on the same scale as every other one.
    This form is kept for the exported diagnostic column and for the
    unit tests that pin its behaviour.
    """
    if not (np.isfinite(alpha_tstat) and np.isfinite(pvalue)) \
            or not (0.0 < pvalue <= 1.0):
        return np.nan
    clipped = float(np.clip(alpha_tstat, -3.0, 3.0))
    sig = min(ALPHA_SIGNIFICANCE_CAP, -np.log10(pvalue)) / ALPHA_SIGNIFICANCE_CAP
    return clipped * sig


def _safe_alpha_score(series_t: pd.Series, series_p: pd.Series, n: int) -> pd.Series:
    """Vectorized alpha-score assignment that handles the empty-merger case."""
    if n == 0:
        return pd.Series([], dtype=float)
    if len(series_t) == 0 or len(series_p) == 0:
        return pd.Series([np.nan] * n)
    out = []
    for t, p in zip(series_t, series_p):
        out.append(_alpha_score(t, p) if (np.isfinite(t) and np.isfinite(p)) else np.nan)
    return pd.Series(out, dtype=float)


def _market_annual_return(factors: pd.DataFrame, window: Optional[pd.PeriodIndex] = None) -> float:
    """Annualized total market return over the given window (or all of it)."""
    f = factors
    if window is not None and len(window):
        f = factors.reindex(window).dropna()
    if f is None or f.empty:
        return 0.0
    if "Mkt-RF" in f.columns and "RF" in f.columns:
        return float((f["Mkt-RF"].mean() + f["RF"].mean()) * 12.0)
    return 0.0


def _compute_expected_return_bl(scoring_input: pd.DataFrame,
                                factors: pd.DataFrame,
                                price_map: Dict[str, pd.Series],
                                rf_annual: float) -> pd.Series:
    """Black-Litterman posterior expected return per fund (R7).

    Thin wrapper around `factor_engine.bl_expected_returns`, which is
    shared with the walk-forward harness so the validation measures
    exactly what ships.

    The frame handed to the BL engine MUST be the one carrying the factor
    betas and the regression alpha. Passing the bare `fundamentals` frame
    (which has neither) silently produces a ZERO factor view, so the
    posterior collapses to the market prior and the `expected_return`
    dimension stops measuring an expected return at all.
    """
    from factor_engine import bl_expected_returns

    if scoring_input is None or len(scoring_input) < 3:
        return pd.Series(np.nan, index=(scoring_input.index if scoring_input is not None
                                         else None), dtype=float)
    rets = {}
    for t, p in price_map.items():
        if p is None or p.empty:
            continue
        r = p.pct_change().dropna()
        if len(r) >= 24:
            rets[t] = r
    ret_window = pd.DataFrame(rets) if len(rets) >= 3 else pd.DataFrame()
    if "aum_usd_m" in scoring_input.columns:
        aum = (scoring_input.drop_duplicates("ticker")
               .set_index("ticker")["aum_usd_m"].astype(float) * 1e6)
    else:
        aum = pd.Series(dtype=float)
    return bl_expected_returns(scoring_input, factors, ret_window, aum, rf_annual,
                                assumptions=EXPECTED_RETURN_ASSUMPTIONS)


def run_pipeline(tickers: List[str], weights: Dict[str, float], *, plot_dir: Path,
                 generate_plots: bool, csv_out: Optional[Path],
                 csv_excluded_out: Optional[Path] = None,
                 csv_portfolio_out: Optional[Path] = None,
                 equity_only: bool = True, strict: bool = False,
                 name_filter: bool = True,
                 include_international: bool = False,
                 dedupe: bool = True,
                 dedupe_threshold: Optional[float] = None,
                 min_aum: Optional[float] = None,
                 max_premium: Optional[float] = None,
                 build_portfolio: bool = False,
                 rank_stability: bool = True) -> pd.DataFrame:
    from data_loader import (fetch_etf_prices, fetch_fama_french_factors,
                             fetch_risk_free_rate)
    from factor_engine import (blend_alpha, compute_expected_returns, gross_alpha,
                               regress_universe, rolling_alpha)
    from fundamental_engine import compute_universe
    from portfolio import build_portfolio as build_portfolio_list
    from redundancy import correlation_matrix, find_redundant
    from screener import screen
    from selector import benjamini_hochberg, rank_etfs
    from tracking import compute_tracking_metrics
    from visualizer import (build_summary_table, plot_factor_radar,
                            plot_risk_return_scatter, print_summary,
                            write_excluded_csv)

    log = logging.getLogger("main")
    min_aum = CLOSURE_MIN_AUM_USD if min_aum is None else float(min_aum)
    max_premium = MAX_ABS_PREMIUM_TO_NAV if max_premium is None else float(max_premium)

    # 1. Screen
    kept, excluded = screen(tickers, equity_only=equity_only, strict=strict,
                            name_filter=name_filter,
                            include_international=include_international)
    log.info("Kept %d of %d tickers", len(kept), len(tickers))
    if not kept:
        for r in excluded:
            print(f"  {r.ticker:<8s} {r.exclusion_reason}")
        raise SystemExit("No passive ETFs survived the screen — nothing to analyze.")
    kept_tickers = [r.ticker for r in kept]

    # 2. Rates + factors
    rf_annual = fetch_risk_free_rate()
    factors = fetch_fama_french_factors()
    log.info("Risk-free (10Y): %.2f%% | FF rows: %d (%s -> %s)", rf_annual * 100,
             len(factors), factors.index[0], factors.index[-1])

    # 3. Regression
    factor_results = regress_universe(kept_tickers, factors)
    n_ok = int((factor_results["n_obs"] > 0).sum()) if "n_obs" in factor_results else 0
    log.info("Regression OK for %d/%d tickers", n_ok, len(kept_tickers))

    # 3b. Rolling-window alpha (R8)
    price_map: Dict[str, pd.Series] = {}
    for t in kept_tickers:
        try:
            price_map[t] = fetch_etf_prices(t)
        except Exception as exc:  # noqa: BLE001
            logger.warning("no prices for %s: %s", t, exc)
    rolling_rows = []
    for t in kept_tickers:
        try:
            r = rolling_alpha(t, price_map.get(t), factors)
        except Exception as exc:  # noqa: BLE001
            logger.warning("rolling alpha failed for %s: %s", t, exc)
            r = None
        rolling_rows.append({"ticker": t, **(r or {
            "rolling_alpha_annualized": np.nan, "rolling_alpha_t": np.nan,
            "rolling_alpha_p": np.nan, "rolling_alpha_consistency": np.nan,
            "rolling_alpha_windows": 0})})
    rolling_df = pd.DataFrame(rolling_rows)

    # 4. Fundamentals
    fundamentals = compute_universe(kept_tickers, rf_annual=rf_annual,
                                     rf_monthly=factors["RF"], factors=factors)

    # 4b. Closure-risk and NAV-premium screens (R3, R5)
    from fundamental_engine import _is_niche_category
    extra_excluded = []
    survivors = []
    for t in kept_tickers:
        row = fundamentals.loc[fundamentals["ticker"] == t]
        if row.empty:
            survivors.append(t)
            continue
        r = row.iloc[0]
        aum = (r.get("aum_usd_m") or 0.0) * 1e6
        # Niche and thematic funds get a higher bar: their closure risk is
        # higher than a broad index's at the same AUM.
        floor = (CLOSURE_MIN_AUM_NICHE_USD
                 if _is_niche_category(str(r.get("category") or ""))
                 else min_aum)
        if min_aum > 0 and np.isfinite(aum) and aum < floor:
            extra_excluded.append((t, f"closure risk: AUM ${aum/1e6:.1f}M below the "
                                      f"${floor/1e6:.0f}M floor"))
            continue
        prem = r.get("premium_to_nav")
        if max_premium > 0 and np.isfinite(prem) and abs(prem) > max_premium:
            extra_excluded.append((t, f"trading at a {prem*100:+.2f}% "
                                      f"{'premium' if prem > 0 else 'discount'} to NAV "
                                      f"(limit {max_premium*100:.1f}%)"))
            continue
        survivors.append(t)
    for t, why in extra_excluded:
        log.info("Excluded %s: %s", t, why)
    if extra_excluded:
        from screener import ScreenedETF
        for t, why in extra_excluded:
            excluded.append(ScreenedETF(ticker=t, exclusion_reason=why))
        kept = [k for k in kept if k.ticker in survivors]
        kept_tickers = survivors
        if not kept_tickers:
            raise SystemExit("Every fund was excluded by the AUM / NAV-premium screens.")

    # 5. Tracking metrics vs a total-return reference (R1)
    categories = dict(zip(fundamentals["ticker"], fundamentals.get("category", "")))
    corr_matrix = correlation_matrix({t: price_map[t] for t in kept_tickers
                                       if t in price_map})
    tracking = compute_tracking_metrics(price_map, categories, corr_matrix)

    # 6. Merge + derived metrics
    fac_cols = ["ticker", "alpha_annualized", "alpha_pvalue", "alpha_tstat",
                "alpha_se_annualized", "beta_mkt", "beta_smb", "beta_hml",
                "beta_rmw", "beta_cma", "beta_mom", "r_squared_adj",
                "residual_volatility_ann", "expected_return_annual",
                "alpha_gross_annualized"]
    scoring_input = fundamentals.copy()
    if n_ok:
        scoring_input = fundamentals.merge(
            factor_results[[c for c in fac_cols if c in factor_results.columns]],
            on="ticker", how="left")
        scoring_input = scoring_input.merge(
            rolling_df, on="ticker", how="left")
        scoring_input = scoring_input.merge(
            tracking.reset_index()[["ticker", "tracking_ref", "tracking_ref_kind",
                                    "tracking_diff_ann", "tracking_error_ann",
                                    "tracking_n_obs"]], on="ticker", how="left")
        # Factor-implied expected return (the BL posterior replaces it below).
        er = compute_expected_returns(factor_results, factors,
                                      assumptions=EXPECTED_RETURN_ASSUMPTIONS)
        scoring_input["expected_return_annual"] = scoring_input["ticker"].map(
            dict(zip(factor_results["ticker"], er)))
        # Gross alpha: the fee is charged once, in the cost dimension.
        scoring_input["alpha_gross_annualized"] = gross_alpha(
            scoring_input.get("alpha_annualized", pd.Series(dtype=float)),
            scoring_input.get("expense_ratio", pd.Series(dtype=float)))
        # Blended alpha: full-window estimate mixed with the rolling average.
        # `blend_alpha` adds the fee back to BOTH components so the blended
        # number is gross — the same convention as `alpha_gross_annualized`
        # — and the fee is priced exactly once, in the cost dimension.
        scoring_input["alpha_blended_annualized"] = blend_alpha(
            scoring_input.get("alpha_annualized", pd.Series(dtype=float)),
            scoring_input.get("rolling_alpha_annualized", pd.Series(dtype=float)),
            scoring_input.get("expense_ratio", pd.Series(dtype=float)))
        # Trailing return net of market exposure (R6).
        mkt = _market_annual_return(factors)
        bm = scoring_input.get("beta_mkt", pd.Series(np.nan, index=scoring_input.index))
        ar = scoring_input.get("ann_return_arithmetic",
                               pd.Series(np.nan, index=scoring_input.index))
        scoring_input["ann_return_excess"] = ar - bm.fillna(0.0) * mkt
        # Black-Litterman posterior expected return (R7).
        bl = _compute_expected_return_bl(scoring_input, factors, price_map, rf_annual)
        if bl.notna().any():
            scoring_input["expected_return_annual"] = bl

    sa = scoring_input.get("alpha_tstat", pd.Series(dtype=float))
    sp = scoring_input.get("alpha_pvalue", pd.Series(dtype=float))
    scoring_input["alpha_score"] = _safe_alpha_score(sa, sp, len(scoring_input))

    # 7. Rank
    scored = rank_etfs(scoring_input, weights)
    # Two different numbers live under the name "alpha score" and the
    # overwrite used to hide one of them:
    #   alpha_score      -- fixed-scale diagnostic: clipped t-stat x the
    #                       significance shrink (what _alpha_score documents)
    #   alpha_score_xsec -- the cross-sectionally standardized score the
    #                       composite actually consumes
    # Export both, under their own names.
    if "score_alpha__alpha_score" in scored.columns:
        scored["alpha_score_xsec"] = scored["score_alpha__alpha_score"]

    # 7b. Multiple-testing defence (R9): rank stability + BH-adjusted p-values
    if rank_stability:
        from selector import rank_stability as _rank_stability
        stab = _rank_stability(scoring_input, weights,
                               n_bootstraps=RANK_STABILITY_BOOTSTRAPS,
                               top_n=RANK_STABILITY_TOP_N)
        scored["rank_stability"] = scored["ticker"].map(stab)
    if "alpha_pvalue" in scored.columns:
        scored["alpha_pvalue_bh"] = benjamini_hochberg(scored["alpha_pvalue"])
        scored["alpha_significant_bh"] = (scored["alpha_pvalue_bh"] <= 0.10).fillna(False)

    # 8. Redundancy filter
    redundant: List = []
    if dedupe:
        threshold = dedupe_threshold if dedupe_threshold is not None else REDUNDANCY_CORR_THRESHOLD
        redundant = find_redundant(scored, corr_matrix, threshold=threshold)
        if redundant:
            log.info("Redundancy filter: %d duplicate fund(s) flagged", len(redundant))
            scored["redundant_with"] = ""
            for drop, keep, c in redundant:
                scored.loc[scored["ticker"] == drop, "redundant_with"] = keep
                scored.loc[scored["ticker"] == drop, "composite_score"] = np.nan
            scored = scored.drop_duplicates("ticker")
            scored["rank"] = scored["composite_score"].rank(ascending=False, method="min")
            scored = scored.sort_values(["rank", "ticker"],
                                        na_position="last").reset_index(drop=True)

    # 9. Portfolio construction (R11)
    portfolio_result = None
    if build_portfolio:
        portfolio_result = build_portfolio_list(scored, price_map)
        if portfolio_result.picks:
            print("\n=== DIVERSIFIED SHORTLIST ===")
            for p in portfolio_result.picks:
                print(f"  {p.ticker:<8s} {p.target_weight:6.1%}  "
                      f"({p.category or 'n/a'})")
            for p in portfolio_result.rejected:
                print(f"  {p.ticker:<8s} skipped: {p.skipped_reason}")
            if portfolio_result.residual_weight > 1e-6:
                print(f"  residual weight unallocated: "
                      f"{portfolio_result.residual_weight:.1%}")

    # 10. Summary
    summary = build_summary_table(fundamentals, factor_results, scored)
    print("\n=== EXCLUDED ===")
    for r in excluded:
        print(f"  {r.ticker:<8s} {r.exclusion_reason}")
    if redundant:
        print("\n=== REDUNDANT (near-duplicate exposure, ranked lower) ===")
        for drop, keep, c in redundant:
            print(f"  {drop:<8s} duplicates {keep} (corr {c:.3f})")
    unranked = summary["Rank"].isna().sum()
    n_redundant = len(redundant)
    n_uncovered = int(unranked) - n_redundant
    method = scored.attrs.get("scoring_method", "?")
    print(f"\n=== PASSIVE EQUITY ETF RANKINGS (FF5 + momentum; scoring: {method}) ==="
          if equity_only else f"\n=== PASSIVE ETF RANKINGS (FF5 + momentum; scoring: {method}) ===")
    print_summary(summary)
    if n_redundant:
        print(f"\n{n_redundant} fund(s) unranked as redundant duplicates of a better-ranked fund.")
    if n_uncovered > 0:
        print(f"{n_uncovered} fund(s) unranked (insufficient data coverage).")
    if "rank_stability" in scored.columns:
        top = scored.dropna(subset=["rank"]).nsmallest(RANK_STABILITY_TOP_N, "rank")
        if len(top):
            print(f"\nRank stability (bootstrap selection frequency in the top "
                  f"{RANK_STABILITY_TOP_N}):")
            for _, r in top.iterrows():
                print(f"  {r['ticker']:<8s} {r['rank_stability']:.0%}")

    if csv_out:
        summary.to_csv(csv_out, index=False)
        log.info("Wrote numeric summary CSV to %s", csv_out)
    if csv_excluded_out:
        write_excluded_csv(excluded, csv_excluded_out)
        log.info("Wrote excluded CSV to %s", csv_excluded_out)
    if csv_portfolio_out and portfolio_result is not None:
        portfolio_result.to_frame().to_csv(csv_portfolio_out, index=False)
        log.info("Wrote portfolio shortlist to %s", csv_portfolio_out)

    # 11. Plots
    if generate_plots:
        for label, fn, arg, fname in (
            ("radar", plot_factor_radar, scored, "factor_radar.png"),
            ("scatter", plot_risk_return_scatter, summary, "risk_return_scatter.png"),
        ):
            try:
                kwargs = {"top_n": TOP_N_FOR_PLOTS} if label == "radar" else {}
                fn(arg, output_path=plot_dir / fname, **kwargs)
            except Exception as exc:  # noqa: BLE001
                log.warning("Could not render %s chart: %s", label, exc)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    configure_logging(args.verbose)

    if args.csv_in is not None:
        tickers = read_tickers_from_csv(args.csv_in)
        logger.info("Loaded %d tickers from %s", len(tickers), args.csv_in)
    elif args.tickers:
        tickers = list(dict.fromkeys(t.upper() for t in args.tickers))
    else:
        tickers = list(DEFAULT_UNIVERSE)
    if not tickers:
        raise SystemExit("No tickers to analyze.")

    weights = parse_weights(args.weights)
    if args.alpha_weight is not None:
        if args.alpha_weight < 0:
            raise SystemExit("--alpha-weight must be >= 0 (use 0 to disable abnormal-return factor)")
        others = {k: v for k, v in weights.items() if k != "alpha"}
        weights = normalize_weights({"alpha": args.alpha_weight, **others})

    if args.validate:
        from validation import run_validation
        run_validation(
            tickers=tickers,
            weights=weights,
            use_config_universe=args.validation_universe,
            csv_out=args.csv_out,
        )
        return 0

    args.plot_dir.mkdir(parents=True, exist_ok=True)
    run_pipeline(tickers, weights, plot_dir=args.plot_dir,
                 generate_plots=not args.no_plots,
                 csv_out=args.csv_out, csv_excluded_out=args.csv_excluded_out,
                 csv_portfolio_out=args.csv_portfolio_out,
                 equity_only=not args.allow_non_equity, strict=args.strict_passive,
                 name_filter=not args.no_name_filter,
                 include_international=args.include_international,
                 dedupe=not args.no_dedupe,
                 dedupe_threshold=args.dedupe_threshold,
                 min_aum=args.min_aum,
                 max_premium=args.max_premium,
                 build_portfolio=args.portfolio,
                 rank_stability=not args.no_stability)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
