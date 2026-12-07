"""Walk-forward tests of ETF scores against forward factor-neutral returns."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (EXPECTED_RETURN_ASSUMPTIONS,
                    MIN_REGRESSION_OBS, VALIDATION_HORIZON_MONTHS,
                    VALIDATION_LOOKBACK_MONTHS, VALIDATION_PRICE_YEARS,
                    VALIDATION_REBALANCE_MONTHS, VALIDATION_TOP_N,
                    VALIDATION_UNIVERSE)
from data_loader import (fetch_etf_prices, fetch_etf_raw_history,
                         fetch_expense_ratio, fetch_fama_french_factors,
                         fetch_fund_profile, fetch_microstructure,
                         get_ticker_info)
from factor_engine import (blend_alpha, compute_expected_returns, gross_alpha,
                           regress_etf, rolling_alpha)
from fundamental_engine import (_all_in_cost_bps, _annualized_return,
                                 _annualized_vol, _market_impact_bps,
                                 _max_drawdown, _momentum_6, _momentum_12_1,
                                 _sharpe, _sortino)
from selector import DIMENSION_METRICS, rank_etfs
from tracking import find_benchmark_references

logger = logging.getLogger(__name__)


def spearman(a: pd.Series, b: pd.Series) -> float:
    """Spearman rank correlation, NaN-safe. Implemented via ranks so we do
    not depend on scipy being installed."""
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(j) < 3:
        return float("nan")
    ra, rb = j["a"].rank(), j["b"].rank()
    sa, sb = ra.std(ddof=1), rb.std(ddof=1)
    if not np.isfinite(sa) or not np.isfinite(sb) or sa == 0 or sb == 0:
        return float("nan")
    c = float(ra.corr(rb))
    return c if np.isfinite(c) else float("nan")


def _market_annual_return(factors: pd.DataFrame,
                          window: Optional[pd.PeriodIndex] = None) -> float:
    """Annualized total market return over the window (or the whole sample)."""
    f = factors
    if window is not None and len(window):
        f = factors.reindex(window).dropna()
    if f is None or f.empty:
        return 0.0
    if "Mkt-RF" in f.columns and "RF" in f.columns:
        return float((f["Mkt-RF"].mean() + f["RF"].mean()) * 12.0)
    return 0.0


def _ttm_yield_at(raw: Optional[pd.DataFrame], period: pd.Period) -> float:
    """Trailing-12-month cash yield at `period`, from the RAW price series."""
    if raw is None or raw.empty:
        return float("nan")
    end_ts = period.to_timestamp() + pd.offsets.MonthEnd(0)
    start_ts = end_ts - pd.DateOffset(months=12)
    idx_ts = raw.index.to_timestamp()
    dist = raw.loc[(idx_ts > start_ts) & (idx_ts <= end_ts), "dist"].sum()
    prior = raw.loc[raw.index <= period, "close"]
    if prior.empty:
        return float("nan")
    price = float(prior.iloc[-1])
    if not np.isfinite(price) or price <= 0:
        return float("nan")
    return float(dist / price)


# Weight-set sensitivity
# Candidate weight sets used by `evaluate_weight_sets`. Each is a complete,
# normalized weight vector over the model's dimensions.
CANDIDATE_WEIGHT_SETS: Dict[str, Dict[str, float]] = {
    "V5 (as shipped)": {
        "alpha": 0.1455, "tracking_quality": 0.1123, "low_volatility": 0.1123,
        "index_quality": 0.1021, "cost": 0.1021, "sharpe": 0.1021,
        "sortino": 0.0919, "return": 0.0817, "expected_return": 0.03,
        "momentum": 0.03, "quality": 0.03, "value": 0.03, "yield": 0.03,
    },
    "V4.1 (previous)": {
        "alpha": 0.22, "cost": 0.20, "sharpe": 0.15, "return": 0.13,
        "low_volatility": 0.08, "value": 0.04, "momentum": 0.04,
        "quality": 0.04, "yield": 0.05, "expected_return": 0.05,
    },
    # V3's WEIGHTS, but scored with V5's metric definitions. The true V3
    # model (its own low-volatility triple, its own cost metric) measured
    # IR -0.082 on the same walk-forward.
    "V3 weights (V5 metrics)": {
        "alpha": 0.10, "return": 0.18, "sharpe": 0.12, "quality": 0.10,
        "value": 0.10, "momentum": 0.15, "low_volatility": 0.10, "yield": 0.15,
    },
    # Weights proportional to the raw information coefficients (positive IC only,
    # 3% floor), measured on the 2026-10-30 walk-forward after the Black-Litterman
    # dimension was fixed to return the posterior rather than the prior.
    "Raw-IC tilted": {
        "alpha": 0.1095, "tracking_quality": 0.1291, "low_volatility": 0.1317,
        "index_quality": 0.1301, "sortino": 0.0962, "sharpe": 0.0934,
        "cost": 0.0765, "return": 0.0836, "expected_return": 0.03,
        "momentum": 0.03, "quality": 0.03, "value": 0.03, "yield": 0.03,
    },
    # Weights proportional to the market-and-size-neutralised ICs (positive only,
    # 3% floor): selection signal net of beta.
    "Neutralised-IC tilted": {
        "alpha": 0.1225, "sortino": 0.1534, "sharpe": 0.1478,
        "low_volatility": 0.0951, "index_quality": 0.0733,
        "tracking_quality": 0.1278, "return": 0.1033, "cost": 0.0499,
        "quality": 0.007, "expected_return": 0.03, "momentum": 0.03,
        "value": 0.03, "yield": 0.03,
    },
    "IC-hard (no floor)": {
        "alpha": 0.1288, "tracking_quality": 0.1518, "low_volatility": 0.1549,
        "index_quality": 0.153, "sortino": 0.1131, "sharpe": 0.1099,
        "cost": 0.09, "return": 0.0983, "expected_return": 0.0,
        "momentum": 0.0, "quality": 0.0, "value": 0.0, "yield": 0.0,
    },
    "Cost + alpha only": {
        "alpha": 0.45, "cost": 0.55, "return": 0.0, "sharpe": 0.0,
        "sortino": 0.0, "expected_return": 0.0, "momentum": 0.0,
        "low_volatility": 0.0, "value": 0.0, "quality": 0.0, "yield": 0.0,
        "tracking_quality": 0.0, "index_quality": 0.0,
    },
    "Cost only": {
        "alpha": 0.0, "cost": 1.0, "return": 0.0, "sharpe": 0.0,
        "sortino": 0.0, "expected_return": 0.0, "momentum": 0.0,
        "low_volatility": 0.0, "value": 0.0, "quality": 0.0, "yield": 0.0,
        "tracking_quality": 0.0, "index_quality": 0.0,
    },
    "Alpha only": {
        "alpha": 1.0, "cost": 0.0, "return": 0.0, "sharpe": 0.0,
        "sortino": 0.0, "expected_return": 0.0, "momentum": 0.0,
        "low_volatility": 0.0, "value": 0.0, "quality": 0.0, "yield": 0.0,
        "tracking_quality": 0.0, "index_quality": 0.0,
    },
    "Trailing only": {
        "alpha": 0.0, "cost": 0.0, "return": 0.34, "sharpe": 0.33,
        "sortino": 0.33, "expected_return": 0.0, "momentum": 0.0,
        "low_volatility": 0.0, "value": 0.0, "quality": 0.0, "yield": 0.0,
        "tracking_quality": 0.0, "index_quality": 0.0,
    },
    "Equal weight": {
        "alpha": 1/13, "cost": 1/13, "return": 1/13, "sharpe": 1/13,
        "sortino": 1/13, "expected_return": 1/13, "momentum": 1/13,
        "low_volatility": 1/13, "value": 1/13, "quality": 1/13,
        "yield": 1/13, "tracking_quality": 1/13, "index_quality": 1/13,
    },
}

def composite_ic(per_date_frames: List[pd.DataFrame],
                 weights: Dict[str, float], *, target: str = "fwd_h") -> pd.DataFrame:
    """Information coefficient of the full composite ranking."""
    from selector import normalize_weights
    w = normalize_weights(weights)
    ics = []
    for frame in per_date_frames:
        if frame is None or frame.empty:
            continue
        try:
            scored = rank_etfs(frame, w)
        except Exception:
            continue
        sc = scored.set_index("ticker")["composite_score"]
        tgt = frame.set_index("ticker")[target]
        ics.append(spearman(sc, tgt))
    ics = pd.Series(ics, dtype=float).dropna()
    if len(ics) == 0:
        return pd.DataFrame()
    sd = float(ics.std(ddof=1)) if len(ics) > 1 else float("nan")
    mean = float(ics.mean())
    return pd.DataFrame([{
        "composite_ic": mean,
        "composite_ic_std": sd,
        "composite_ic_ir": mean / sd if sd and sd > 0 else float("nan"),
        "composite_ic_pct_positive": float((ics > 0).mean()),
        "n_periods": len(ics),
    }])


def evaluate_weight_sets(per_date_frames: List[pd.DataFrame], *,
                          top_n: int = 3,
                          weight_sets: Optional[Dict[str, Dict[str, float]]] = None
                          ) -> pd.DataFrame:
    """Re-rank the universe under each candidate weight set and measure the top-N active
    return.
    """
    from selector import normalize_weights

    sets = weight_sets or CANDIDATE_WEIGHT_SETS
    rows = []
    for name, w in sets.items():
        try:
            weights = normalize_weights(w)
        except ValueError:
            continue
        act_1m, act_h = [], []
        for frame in per_date_frames:
            if frame is None or frame.empty:
                continue
            scored = rank_etfs(frame, weights)
            g = scored.dropna(subset=["composite_score"])
            if len(g) < top_n + 2:
                continue
            for label, col, bucket in (("1m", "fwd_1m", act_1m),
                                       ("h", "fwd_h", act_h)):
                gg = g.dropna(subset=[col])
                if len(gg) < top_n + 2:
                    continue
                tt = gg.nsmallest(top_n, "rank")
                bucket.append(float(tt[col].mean() - gg[col].mean()))
        a1 = pd.Series(act_1m, dtype=float)
        ah = pd.Series(act_h, dtype=float)
        sd1 = a1.std(ddof=1) if len(a1) > 1 else float("nan")
        sdh = ah.std(ddof=1) if len(ah) > 1 else float("nan")
        rows.append({
            "weight_set": name,
            "active_1m_mean": float(a1.mean()) if len(a1) else float("nan"),
            "ir_1m": float(a1.mean() / sd1) if sd1 and sd1 > 0 else float("nan"),
            "hit_1m": float((a1 > 0).mean()) if len(a1) else float("nan"),
            "active_h_mean": float(ah.mean()) if len(ah) else float("nan"),
            "ir_h": float(ah.mean() / sdh) if sdh and sdh > 0 else float("nan"),
            "n_dates": len(a1),
        })
    return pd.DataFrame(rows).sort_values("ir_1m", ascending=False) if rows \
        else pd.DataFrame()


@dataclass
class ValidationOutput:
    frame: pd.DataFrame
    ic_table: pd.DataFrame
    active: pd.DataFrame
    summary: Dict[str, float]
    weight_table: pd.DataFrame = None
    metric_ic: pd.DataFrame = None
    composite_ic: pd.DataFrame = None


RAW_METRIC_COLUMNS = [
    "ann_return", "ann_return_arithmetic", "ann_return_excess",
    "sharpe_ratio", "sortino_ratio", "beta_rmw", "beta_hml",
    "beta_mom", "momentum_12_1", "momentum_6", "ann_volatility",
    "max_drawdown", "residual_volatility_ann", "ttm_yield", "expense_ratio",
    "all_in_cost_bps", "expected_return_annual", "alpha_annualized",
    "alpha_pvalue", "alpha_gross_annualized", "alpha_blended_annualized",
    "tracking_diff_ann", "tracking_error_ann", "r_squared_adj",
    "top10_weight", "cash_position",
    # Retained as CONTROLS for the neutralised IC, not as scoring metrics.
    "beta_mkt", "beta_smb",
]


def _metrics_at(ticker: str, px: pd.Series, raw: Optional[pd.DataFrame],
                factors: pd.DataFrame, T: pd.Period, *,
                lookback_months: int, min_obs: int) -> Optional[dict]:
    """All trailing metrics for one fund as of rebalance date T.

    Returns None when the fund lacks enough overlapping history.
    """
    if T not in px.index:
        return None
    px_trunc = px[px.index <= T]
    if len(px_trunc) < 3:
        return None
    rets = px_trunc.pct_change().dropna()
    fac_win = factors[(factors.index <= T) & (factors.index > T - lookback_months)]
    common = fac_win.index.intersection(rets.index)
    if len(common) < min_obs:
        return None

    r = rets.loc[common]
    rf_m = factors["RF"].reindex(common)
    rf_ann = float(rf_m.mean() * 12.0) if rf_m.notna().any() else 0.0
    px_common = px_trunc.reindex(common).dropna()

    rec = {
        "ticker": ticker,
        "ann_return": _annualized_return(r),
        "ann_return_arithmetic": float(r.mean() * 12.0),
        "ann_volatility": _annualized_vol(r),
        "sharpe_ratio": _sharpe(r, rf_ann, rf_m),
        "sortino_ratio": _sortino(r, rf_ann, rf_m),
        "max_drawdown": _max_drawdown(px_common),
        "momentum_12_1": _momentum_12_1(r),
        "momentum_6": _momentum_6(r),
        "ttm_yield": _ttm_yield_at(raw, T),
        "n_obs": len(common),
    }

    res = regress_etf(ticker, px_trunc, factors.loc[common],
                      min_obs=min_obs, check_foreign=False)
    if res is None:
        rec.update({c: np.nan for c in ("alpha_annualized", "alpha_pvalue",
                                         "alpha_se_annualized",
                                         "beta_mkt", "beta_smb", "beta_hml",
                                         "beta_rmw", "beta_cma", "beta_mom",
                                         "residual_volatility_ann",
                                         "r_squared_adj")})
        return rec
    rec.update({
        "alpha_annualized": res.alpha_annualized,
        "alpha_pvalue": res.alpha_pvalue,
        "alpha_se_annualized": res.alpha_se_annualized,
        "beta_mkt": res.beta_mkt, "beta_smb": res.beta_smb,
        "beta_hml": res.beta_hml, "beta_rmw": res.beta_rmw,
        "beta_cma": res.beta_cma, "beta_mom": res.beta_mom,
        "residual_volatility_ann": res.residual_volatility_ann,
        "r_squared_adj": res.r_squared_adj,
    })
    return rec


def walk_forward(tickers: List[str], factors: pd.DataFrame, weights: Dict[str, float], *,
                 lookback_months: int = VALIDATION_LOOKBACK_MONTHS,
                 horizon_months: int = VALIDATION_HORIZON_MONTHS,
                 rebalance_months: int = VALIDATION_REBALANCE_MONTHS,
                 top_n: int = VALIDATION_TOP_N,
                 min_obs: int = MIN_REGRESSION_OBS) -> ValidationOutput:
    """Replay the ranking through history and measure its forward performance."""
    tickers = [t.strip().upper() for t in tickers if t.strip()]
    if not tickers:
        raise ValueError("no tickers to validate")

    logger.info("Fetching %d price series (%d years)...", len(tickers),
                VALIDATION_PRICE_YEARS)
    from data_loader import fetch_risk_free_rate
    rf_annual = fetch_risk_free_rate()
    prices: Dict[str, pd.Series] = {}
    raws: Dict[str, pd.DataFrame] = {}
    expense: Dict[str, float] = {}
    micro: Dict[str, dict] = {}
    profile: Dict[str, dict] = {}
    aum: Dict[str, float] = {}
    categories: Dict[str, str] = {}
    for t in tickers:
        try:
            prices[t] = fetch_etf_prices(t, years=VALIDATION_PRICE_YEARS)
        except Exception as exc:
            logger.warning("no prices for %s: %s", t, exc)
            continue
        try:
            raws[t] = fetch_etf_raw_history(t, years=VALIDATION_PRICE_YEARS)
        except Exception as exc:
            logger.warning("no raw history for %s: %s", t, exc)
        expense[t] = fetch_expense_ratio(t)
        micro[t] = fetch_microstructure(t)
        profile[t] = fetch_fund_profile(t)
        try:
            info = get_ticker_info(t)
            categories[t] = info.get("category") or ""
            aum[t] = float(info.get("totalAssets") or info.get("netAssets") or 0.0)
        except Exception:
            categories[t] = ""
            aum[t] = 0.0

    if len(prices) < 3:
        raise RuntimeError("fewer than 3 funds with usable price history")

    rets_by_ticker = {}
    for t, p in prices.items():
        r = p.pct_change().dropna()
        if len(r):
            rets_by_ticker[t] = r
    returns_df = pd.DataFrame(rets_by_ticker)
    # Resolve tracking references at each rebalance using only data available then.
    refs: Dict[str, Tuple[str, str]] = {t: ("", "none") for t in prices}

    months = sorted(set().union(*[set(p.index) for p in prices.values()]))
    # A rebalance date needs `horizon_months` of forward history for at
    # least a handful of funds, otherwise the forward return is undefined.
    last_usable = months[-horizon_months - 1] if len(months) > horizon_months else months[0]

    rows: List[dict] = []
    per_date_frames: List[pd.DataFrame] = []
    dates = [m for m in months if m <= last_usable]
    for idx, T in enumerate(dates):
        if idx % rebalance_months != 0:
            continue
        recs = []
        for t, px in prices.items():
            m = _metrics_at(t, px, raws.get(t), factors, T,
                            lookback_months=lookback_months, min_obs=min_obs)
            if m is None:
                continue
            m["expense_ratio"] = expense.get(t, np.nan)
            m["top10_weight"] = profile.get(t, {}).get("top10_weight", np.nan)
            m["cash_position"] = profile.get(t, {}).get("cash_position", np.nan)
            recs.append(m)
        if len(recs) < 3:
            continue
        frame = pd.DataFrame(recs)

        try:
            from tracking import compute_tracking_from_returns
            win = returns_df[(returns_df.index <= T) &
                              (returns_df.index > T - lookback_months)]
            # Reference selection uses the correlation of everything up to
            # T (no future data); the tracking metrics themselves are
            # measured on the same trailing window as every other metric.
            refs = find_benchmark_references(
                categories, returns_df[returns_df.index <= T].corr())
            track = compute_tracking_from_returns(win, categories, refs)
            if len(track):
                frame = frame.merge(track.reset_index()[
                    ["ticker", "tracking_diff_ann", "tracking_error_ann",
                     "tracking_ref", "tracking_ref_kind"]], on="ticker", how="left")
        except Exception as exc:
            logger.debug("tracking metrics failed at %s: %s", T, exc)

        roll_ann, roll_t = [], []
        for t in frame["ticker"]:
            try:
                ra = rolling_alpha(t, prices[t][prices[t].index <= T], factors)
            except Exception:
                ra = None
            roll_ann.append(ra["rolling_alpha_annualized"] if ra else np.nan)
            roll_t.append(ra["rolling_alpha_t"] if ra else np.nan)
        frame["rolling_alpha_annualized"] = roll_ann
        frame["rolling_alpha_t"] = roll_t

        # `blend_alpha` adds the fee back to both components, so alpha is gross and the
        # fee is priced once, in the cost dimension.
        frame["alpha_gross_annualized"] = gross_alpha(frame["alpha_annualized"],
                                                       frame["expense_ratio"])
        frame["alpha_blended_annualized"] = blend_alpha(
            frame["alpha_annualized"], frame["rolling_alpha_annualized"],
            frame["expense_ratio"])

        # All-in cost: fee (current) + half spread (current) + impact
        # (historical vol, current ADV). The spread and volume are current
        # snapshots — the same look-ahead the expense ratio already carries.
        spreads = [micro.get(t, {}).get("spread_bps", np.nan) for t in frame["ticker"]]
        advs = [micro.get(t, {}).get("median_dollar_volume", np.nan)
                for t in frame["ticker"]]
        impacts = [_market_impact_bps(v, a) for v, a in
                   zip(frame["ann_volatility"], advs)]
        frame["all_in_cost_bps"] = [
            _all_in_cost_bps(e, s, i) for e, s, i in
            zip(frame["expense_ratio"], spreads, impacts)]

        # Trailing return net of market exposure. The market return is
        # measured over the same trailing window as the fund's own return —
        # using the full factor history here would leak future returns into
        # a score that is supposed to be computable at T.
        mkt = _market_annual_return(factors, factors.index[factors.index <= T])
        frame["ann_return_excess"] = (frame["ann_return_arithmetic"]
                                       - frame["beta_mkt"].fillna(0.0) * mkt)

        try:
            from factor_engine import bl_expected_returns
            win2 = returns_df[(returns_df.index <= T) &
                               (returns_df.index > T - lookback_months)]
            bl = bl_expected_returns(frame, factors, win2,
                                      pd.Series(aum, dtype=float), rf_annual,
                                      assumptions=EXPECTED_RETURN_ASSUMPTIONS)
            if bl.notna().any():
                frame["expected_return_annual"] = bl
            else:
                er = compute_expected_returns(frame, factors,
                                               assumptions=EXPECTED_RETURN_ASSUMPTIONS)
                frame["expected_return_annual"] = er
        except Exception as exc:
            logger.debug("BL expected return failed at %s: %s", T, exc)
            er = compute_expected_returns(frame, factors,
                                           assumptions=EXPECTED_RETURN_ASSUMPTIONS)
            frame["expected_return_annual"] = er

        scored = rank_etfs(frame, weights)

        for t in scored["ticker"]:
            px = prices[t]
            fwd = px.loc[T + horizon_months] / px.loc[T] - 1.0 \
                if (T + horizon_months) in px.index else np.nan
            fwd1 = px.loc[T + 1] / px.loc[T] - 1.0 \
                if (T + 1) in px.index else np.nan
            scored.loc[scored["ticker"] == t, "fwd_h"] = fwd
            scored.loc[scored["ticker"] == t, "fwd_1m"] = fwd1
        scored["date"] = T
        keep = ["date", "ticker", "rank", "composite_score", "metric_weight_coverage",
                "fwd_h", "fwd_1m", "n_obs", "expense_ratio",
                "expected_return_annual", "alpha_annualized", "alpha_pvalue",
                "alpha_gross_annualized"]
        keep += [c for c in scored.columns if c.startswith("score_")]
        keep += [c for c in RAW_METRIC_COLUMNS if c in scored.columns]
        keep = list(dict.fromkeys(c for c in keep if c in scored.columns))
        rows.append(scored[keep])
        per_date_frames.append(scored[keep])

    if not rows:
        raise RuntimeError("walk-forward produced no rebalance dates")
    out = pd.concat(rows, ignore_index=True)

    dims = [d for d in DIMENSION_METRICS if f"score_{d}" in out.columns]
    ic_table = compute_ic_table(out, dims)
    active = compute_active_returns(out, top_n=top_n)
    summary = summarize(out, ic_table, active, top_n=top_n)
    weight_table = evaluate_weight_sets(per_date_frames, top_n=top_n)
    metric_ic = compute_metric_ic_table(out, dims)
    comp_ic = composite_ic(per_date_frames, weights)
    if len(comp_ic):
        summary.update({k: float(v) for k, v in comp_ic.iloc[0].items()})
    return ValidationOutput(frame=out, ic_table=ic_table, active=active,
                            summary=summary, weight_table=weight_table,
                            metric_ic=metric_ic, composite_ic=comp_ic)


def cross_sectional_residual(frame: pd.DataFrame, target: str,
                            controls: List[str]) -> pd.Series:
    """De-mean `target` on `controls` WITHIN each rebalance date."""
    out = pd.Series(np.nan, index=frame.index, dtype=float)
    usable = [c for c in controls if c in frame.columns]
    missing = [c for c in controls if c not in frame.columns]
    if missing:
        # A plain de-mean would leave a monotone transform of the target, making every
        # neutralised IC equal the raw IC.
        raise KeyError(
            f"control column(s) {missing} not present in the frame; "
            f"available: {sorted(frame.columns)[:12]}...")
    for _, g in frame.groupby("date"):
        mask = g[target].notna()
        if usable:
            mask = mask & g[usable].notna().all(axis=1)
        if int(mask.sum()) < 5:
            continue
        idx = g.index[mask]
        y = g.loc[idx, target].astype(float).values
        if not usable:
            out.loc[idx] = y - y.mean()
            continue
        X = np.column_stack([np.ones(len(idx))] +
                            [g.loc[idx, c].astype(float).values for c in usable])
        try:
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        except np.linalg.LinAlgError:
            continue
        out.loc[idx] = y - X @ coef
    return out


def compute_ic_table(frame: pd.DataFrame, dims: List[str],
                     *, target: str = "fwd_h",
                     control_sets: Optional[Dict[str, List[str]]] = None
                     ) -> pd.DataFrame:
    """Per-dimension information coefficient vs the forward return."""
    control_sets = control_sets or {"mkt": ["beta_mkt"],
                                     "mkt_smb": ["beta_mkt", "beta_smb"]}
    resid_targets = {}
    for name, ctrls in control_sets.items():
        resid_targets[name] = cross_sectional_residual(frame, target, ctrls)

    rows = []
    for d in dims:
        col = f"score_{d}"
        if col not in frame.columns:
            continue
        ics = []
        for _, g in frame.groupby("date"):
            ics.append(spearman(g[col], g[target]))
        ics = pd.Series(ics, dtype=float).dropna()
        if len(ics) == 0:
            continue
        mean = float(ics.mean())
        sd = float(ics.std(ddof=1)) if len(ics) > 1 else float("nan")
        row = {
            "dimension": d,
            "ic_mean": mean,
            "ic_std": sd,
            "ic_ir": mean / sd if sd and np.isfinite(sd) and sd > 0 else float("nan"),
            "ic_t": mean / (sd / np.sqrt(len(ics))) if sd and sd > 0 else float("nan"),
            "pct_positive": float((ics > 0).mean()),
            "n_periods": len(ics),
        }
        for name, resid in resid_targets.items():
            vals = []
            for _, g in frame.groupby("date"):
                r = resid.loc[g.index]
                vals.append(spearman(g[col], r))
            v = pd.Series(vals, dtype=float).dropna()
            row[f"ic_{name}_neutral"] = float(v.mean()) if len(v) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows).sort_values("ic_mean", ascending=False) if rows \
        else pd.DataFrame(columns=["dimension", "ic_mean", "ic_std", "ic_ir",
                                    "ic_t", "pct_positive", "n_periods"])


def compute_metric_ic_table(frame: pd.DataFrame, dims: List[str], *,
                            target: str = "fwd_h") -> pd.DataFrame:
    """Information coefficient for each INDIVIDUAL metric, not just each dimension."""
    rows = []
    for d in dims:
        for c in frame.columns:
            if not c.startswith(f"score_{d}__"):
                continue
            vals = []
            for _, g in frame.groupby("date"):
                vals.append(spearman(g[c], g[target]))
            vals = pd.Series(vals, dtype=float).dropna()
            if len(vals) == 0:
                continue
            sd = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
            mean = float(vals.mean())
            rows.append({
                "dimension": d,
                "metric": c.split("__", 1)[1],
                "ic_mean": mean,
                "ic_std": sd,
                "ic_ir": mean / sd if sd and np.isfinite(sd) and sd > 0 else float("nan"),
                "pct_positive": float((vals > 0).mean()),
                "n_periods": len(vals),
            })
    return pd.DataFrame(rows).sort_values("ic_mean", ascending=False) if rows \
        else pd.DataFrame(columns=["dimension", "metric", "ic_mean", "ic_std",
                                   "ic_ir", "pct_positive", "n_periods"])


def compute_active_returns(frame: pd.DataFrame, *, top_n: int = 3) -> pd.DataFrame:
    """Top-N vs equal-weight universe active return at each rebalance date."""
    rows = []
    for date, g in frame.groupby("date"):
        g = g.dropna(subset=["composite_score"])
        if len(g) < top_n + 2:
            continue
        for label, col in (("1m", "fwd_1m"), ("h", "fwd_h")):
            gg = g.dropna(subset=[col])
            if len(gg) < top_n + 2:
                continue
            tt = gg.nsmallest(top_n, "rank")
            rows.append({
                "date": date, "horizon": label,
                "top_n_ret": float(tt[col].mean()),
                "universe_ret": float(gg[col].mean()),
                "active_ret": float(tt[col].mean() - gg[col].mean()),
                "n_funds": len(gg),
            })
    return pd.DataFrame(rows)


def summarize(frame: pd.DataFrame, ic_table: pd.DataFrame,
              active: pd.DataFrame, *, top_n: int = 3) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for label in ("1m", "h"):
        a = active[active["horizon"] == label] if len(active) else active
        if not len(a):
            continue
        act = a["active_ret"].astype(float)
        sd = act.std(ddof=1)
        out[f"active_{label}_mean"] = float(act.mean())
        out[f"active_{label}_hit"] = float((act > 0).mean())
        out[f"active_{label}_ir"] = float(act.mean() / sd) if sd and sd > 0 else float("nan")
        if label == "1m":
            out["active_1m_ir_annualized"] = float(act.mean() * 12 / (sd * np.sqrt(12))) \
                if sd and sd > 0 else float("nan")
        out[f"top_n_{label}_mean"] = float(a["top_n_ret"].mean())
        out[f"universe_{label}_mean"] = float(a["universe_ret"].mean())
    if len(ic_table):
        out["best_dimension"] = str(ic_table.iloc[0]["dimension"])
        out["best_ic"] = float(ic_table.iloc[0]["ic_mean"])
        out["worst_dimension"] = str(ic_table.iloc[-1]["dimension"])
        out["worst_ic"] = float(ic_table.iloc[-1]["ic_mean"])
    out["n_dates"] = int(frame["date"].nunique())
    out["n_funds"] = int(frame["ticker"].nunique())
    return out


def format_report(output: ValidationOutput, *, top_n: int = 3) -> str:
    ic = output.ic_table
    lines = []
    lines.append("=== WALK-FORWARD VALIDATION ===")
    lines.append(f"rebalance dates: {output.summary.get('n_dates', 0)}   "
                 f"funds: {output.summary.get('n_funds', 0)}   "
                 f"top-N basket: {top_n}")
    lines.append("")
    lines.append("Per-dimension information coefficient (Spearman, cross-sectional,")
    lines.append("vs forward return; averaged over rebalance dates):")
    if len(ic):
        show = ic.copy()
        for c in ("ic_mean", "ic_mkt_neutral", "ic_mkt_smb_neutral"):
            if c in show.columns:
                show[c] = show[c].map(lambda v: f"{v:+.4f}")
        show["ic_ir"] = show["ic_ir"].map(lambda v: f"{v:+.3f}")
        show["ic_t"] = show["ic_t"].map(lambda v: f"{v:+.2f}")
        show["pct_positive"] = show["pct_positive"].map(lambda v: f"{v:.0%}")
        lines.append(show.to_string(index=False))
        lines.append("")
        lines.append("ic_mkt_neutral      = IC after removing each fund's market beta")
        lines.append("ic_mkt_smb_neutral  = IC after removing market beta AND size beta")
        lines.append("(if `cost` survives neutralisation it is a fee effect, not a")
        lines.append(" mega-cap proxy; if it collapses, it was a market bet)")
    else:
        lines.append("  (no dimensions could be scored)")

    ci = getattr(output, "composite_ic", None)
    if ci is not None and len(ci):
        c = ci.iloc[0]
        lines.append("")
        lines.append(f"COMPOSITE ranking IC = {c['composite_ic']:+.4f} "
                     f"(IR {c['composite_ic_ir']:+.3f}, "
                     f"{c['composite_ic_pct_positive']:.0%} of periods positive, "
                     f"n={int(c['n_periods'])})")
        lines.append("  -- the rank correlation of the FULL ranking against forward returns.")
        lines.append("     Not the same as the top-N active return below: a concentrated")
        lines.append("     3-fund basket carries far more idiosyncratic risk.")
    lines.append("")
    lines.append("Top-N vs equal-weight universe:")
    for label, note in (("1m", "non-overlapping 1-month forward returns"),
                         ("h", "12-month forward returns (overlapping)")):
        if f"active_{label}_ir" not in output.summary:
            continue
        lines.append(
            f"  {label:>3s}: mean active {output.summary[f'active_{label}_mean']*100:+.3f}%/mo"
            f" | IR {output.summary[f'active_{label}_ir']:+.3f}"
            f" | hit rate {output.summary[f'active_{label}_hit']:.0%}"
            f" | top-N {output.summary[f'top_n_{label}_mean']*100:+.2f}%"
            f" vs universe {output.summary[f'universe_{label}_mean']*100:+.2f}%"
            f"   [{note}]")
    n_dates = output.summary.get("n_dates", 0)
    lines.append("")
    lines.append("Caveats: the expense ratio is the CURRENT value (no historical fee data);")
    lines.append("the universe is screened with today's Morningstar categories; the 12m")
    lines.append("forward returns OVERLAP, so the ic_t column is inflated by roughly sqrt(12)")
    lines.append(f"— {n_dates} monthly observations are not {n_dates} independent ones. The 1m")
    lines.append("active-return figures are the ones to trust.")

    wt = getattr(output, "weight_table", None)
    if wt is not None and len(wt):
        lines.append("")
        lines.append("Candidate weight sets (IN-SAMPLE — the sets were chosen after")
        lines.append("seeing these ICs, so this is a decision aid, not proof):")
        show = wt.copy()
        for c in ("active_1m_mean", "active_h_mean"):
            show[c] = show[c].map(lambda v: f"{v*100:+.3f}%")
        for c in ("ir_1m", "ir_h", "hit_1m"):
            show[c] = show[c].map(lambda v: f"{v:+.3f}")
        lines.append(show.to_string(index=False))

    mic = getattr(output, "metric_ic", None)
    if mic is not None and len(mic):
        lines.append("")
        lines.append("Per-METRIC information coefficient (diagnostic: shows which")
        lines.append("component drives each dimension's IC):")
        show = mic.copy()
        show["ic_mean"] = show["ic_mean"].map(lambda v: f"{v:+.4f}")
        show["ic_ir"] = show["ic_ir"].map(lambda v: f"{v:+.3f}")
        show["pct_positive"] = show["pct_positive"].map(lambda v: f"{v:.0%}")
        lines.append(show[["dimension", "metric", "ic_mean", "ic_ir",
                           "pct_positive", "n_periods"]].to_string(index=False))
    return "\n".join(lines)


def run_validation(*, tickers: Optional[List[str]] = None,
                   weights: Optional[Dict[str, float]] = None,
                   use_config_universe: bool = False,
                   csv_out: Optional[Path] = None,
                   lookback_months: int = VALIDATION_LOOKBACK_MONTHS,
                   horizon_months: int = VALIDATION_HORIZON_MONTHS,
                   top_n: int = VALIDATION_TOP_N) -> ValidationOutput:
    """CLI entry point for ``--validate``."""
    from config import DEFAULT_WEIGHTS
    from selector import normalize_weights

    if use_config_universe:
        tickers = list(VALIDATION_UNIVERSE)
    if not tickers:
        raise SystemExit("--validate needs a universe (pass --tickers or --validation-universe)")
    weights = normalize_weights(weights or DEFAULT_WEIGHTS)

    logger.info("Loading Fama-French factors...")
    factors = fetch_fama_french_factors()
    out = walk_forward(tickers, factors, weights,
                       lookback_months=lookback_months,
                       horizon_months=horizon_months, top_n=top_n)
    print("\n" + format_report(out, top_n=top_n))
    if csv_out:
        out.frame.to_csv(csv_out, index=False)
        logger.info("Wrote per-date validation detail to %s", csv_out)
    return out
