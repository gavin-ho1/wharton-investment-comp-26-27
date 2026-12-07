"""ETF return, risk, yield, valuation, liquidity and cost metrics."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta, timezone
from typing import List, Optional

import numpy as np
import pandas as pd

from config import (COST_IMPACT_K, COST_NOTIONAL_USD, MAX_IMPACT_BPS,
                    MIN_FUNDAMENTAL_OBS, NICHE_CATEGORY_TOKENS,
                    SECURITIES_LENDING_OFFSET)
from data_loader import (compute_monthly_returns, fetch_dividends, fetch_etf_prices,
                         fetch_expense_ratio, fetch_fund_profile,
                         fetch_microstructure, get_ticker_info)

logger = logging.getLogger(__name__)

NAN = float("nan")


@dataclass
class Fundamentals:
    ticker: str
    name: str = ""

    ann_return: float = NAN          # geometric CAGR (compound)
    ann_return_arithmetic: float = NAN   # arithmetic mean monthly × 12
    ann_volatility: float = NAN
    sharpe_ratio: float = NAN
    sortino_ratio: float = NAN
    max_drawdown: float = NAN
    n_obs: int = 0
    period: str = ""

    # yield
    ttm_yield: float = NAN
    div_growth_3y: float = NAN

    # quality (yfinance rarely populates these for ETFs; FF RMW beta backs them up)
    roe: float = NAN
    roa: float = NAN
    debt_to_equity: float = NAN
    operating_margin: float = NAN

    # value
    pe_ratio: float = NAN
    pb_ratio: float = NAN
    earnings_yield: float = NAN
    book_to_price: float = NAN

    # size / momentum
    aum_usd_m: float = NAN
    average_daily_volume: float = NAN
    momentum_12_1: float = NAN
    momentum_6: float = NAN

    expense_ratio: float = NAN        # annual, decimal (0.0003 == 0.03%)
    net_expense_ratio: float = NAN    # after the securities-lending offset
    expense_ratio_missing: bool = False

    # cost, all-in: fee + half-spread + market impact, in basis points
    spread_bps: float = NAN
    impact_bps: float = NAN
    all_in_cost_bps: float = NAN

    # liquidity
    median_dollar_volume: float = NAN

    # tradability / health
    premium_to_nav: float = NAN
    cash_position: float = NAN        # fraction of the portfolio in cash
    top10_weight: float = NAN         # combined weight of disclosed top-10

    category: str = ""
    fund_family: str = ""
    inception_date: str = ""

    missing_fields: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["missing_fields"] = ",".join(self.missing_fields)
        return d


def _safe(info: dict, *keys: str) -> Optional[float]:
    for k in keys:
        v = info.get(k)
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f):
            return f
    return None


def _annualized_return(r: pd.Series) -> float:
    if r.empty:
        return NAN
    return float((1.0 + r).prod() ** (12.0 / len(r)) - 1.0)


def _annualized_return_arithmetic(r: pd.Series) -> float:
    if r.empty:
        return NAN
    return float(r.mean() * 12.0)


def _annualized_vol(r: pd.Series) -> float:
    return NAN if len(r) < 2 else float(r.std(ddof=1) * np.sqrt(12.0))


def _excess(r: pd.Series, rf_annual: float, rf_monthly: Optional[pd.Series]) -> pd.Series:
    if rf_monthly is not None:
        rf = rf_monthly.reindex(r.index)
        if rf.notna().sum() >= 0.8 * len(r):
            return (r - rf.fillna(rf.mean())).dropna()
    return r - rf_annual / 12.0


def _sharpe(r: pd.Series, rf_annual: float, rf_monthly: Optional[pd.Series] = None) -> float:
    ex = _excess(r, rf_annual, rf_monthly)
    if len(ex) < 2:
        return NAN
    sd = ex.std(ddof=1)
    return NAN if (sd == 0 or np.isnan(sd)) else float(ex.mean() / sd * np.sqrt(12.0))


def _sortino(r: pd.Series, rf_annual: float, rf_monthly: Optional[pd.Series] = None) -> float:
    ex = _excess(r, rf_annual, rf_monthly)
    if len(ex) < 2:
        return NAN
    dd = float(np.sqrt((np.minimum(ex, 0.0) ** 2).mean()))
    return NAN if dd == 0 else float(ex.mean() / dd * np.sqrt(12.0))


def _max_drawdown(prices: pd.Series) -> float:
    if prices.empty:
        return NAN
    return float(-(prices / prices.cummax() - 1.0).min())


def _momentum_12_1(r: pd.Series) -> float:
    """Return over months t-11 .. t-1 (skips the latest month)."""
    if len(r) < 12:
        return NAN
    return float((1.0 + r.iloc[-12:-1]).prod() - 1.0)


def _momentum_6(r: pd.Series) -> float:
    """Return over months t-6 .. t-1, skipping the latest month like 12-1."""
    if len(r) < 6:
        return NAN
    return float((1.0 + r.iloc[-7:-1]).prod() - 1.0)


def _ttm_yield(divs: pd.Series, price: float, now: Optional[datetime] = None) -> float:
    if not price or not np.isfinite(price) or price <= 0:
        return NAN
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    ttm = divs[divs.index > now - timedelta(days=365)].sum()
    return float(ttm / price)


def _dividend_growth_3y(divs: pd.Series, now: Optional[datetime] = None) -> Optional[float]:
    if divs is None or divs.empty:
        return None
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    y_last = now.year - 1
    y_base = y_last - 3
    by_year = divs.groupby(divs.index.year)
    sums, counts = by_year.sum(), by_year.count()
    if y_base not in sums.index or y_last not in sums.index:
        return None
    if y_base <= divs.index.min().year:
        return None
    if counts[y_base] != counts[y_last] or sums[y_base] <= 0 or sums[y_last] <= 0:
        return None
    return float((sums[y_last] / sums[y_base]) ** (1.0 / 3.0) - 1.0)


def _inverse_or_nan(x: Optional[float], lo: float = 0.0, hi: float = 1000.0) -> float:
    if x is None or not np.isfinite(x) or not (lo < x < hi):
        return NAN
    return 1.0 / x


def _holdings_multiples(ticker: str) -> dict:
    try:
        import yfinance as yf
        eh = yf.Ticker(ticker).funds_data.equity_holdings
        if eh is None or len(eh) == 0:
            return {}
        col = eh.columns[0]
        out = {}
        for key, label in (("pe", "Price/Earnings"), ("pb", "Price/Book")):
            if label in eh.index and pd.notna(eh.loc[label, col]):
                v = float(eh.loc[label, col])
                if v > 0 and ((key == "pe" and v < 1) or (key == "pb" and v < 0.5)):
                    v = 1.0 / v
                out[key] = v
        return out
    except Exception as exc:
        logger.debug("funds_data unavailable for %s: %s", ticker, exc)
        return {}


def _common_window_returns(prices: pd.Series, factors: pd.DataFrame) -> pd.Series:
    """Returns indexed to months present in BOTH `prices` and `factors`."""
    rets = compute_monthly_returns(prices)
    if rets.empty or factors.empty:
        return rets
    common = rets.index.intersection(factors.index)
    return rets.loc[common]


def _market_impact_bps(ann_volatility: float, median_dollar_volume: float,
                       *, notional: float = COST_NOTIONAL_USD,
                       k: float = COST_IMPACT_K) -> float:
    """Square-root-law market impact, in basis points."""
    if not (np.isfinite(ann_volatility) and np.isfinite(median_dollar_volume)):
        return NAN
    if median_dollar_volume <= 0 or ann_volatility < 0:
        return NAN
    sigma_daily = ann_volatility / np.sqrt(252.0)
    frac = max(notional / median_dollar_volume, 0.0)
    raw = float(k * sigma_daily * np.sqrt(frac) * 10_000.0)
    # Cap it: an almost-untraded fund would otherwise produce an impact
    # estimate large enough to swamp the entire cost dimension.
    return float(min(raw, MAX_IMPACT_BPS))


def _all_in_cost_bps(expense_ratio: float, spread_bps: float,
                     impact_bps: float) -> float:
    """Fee + half the spread + impact, in basis points per year."""
    if not np.isfinite(expense_ratio):
        return NAN
    er_bps = expense_ratio * 10_000.0
    half_spread = spread_bps / 2.0 if np.isfinite(spread_bps) else 0.0
    imp = impact_bps if np.isfinite(impact_bps) else 0.0
    return float(er_bps + half_spread + imp)


def _is_niche_category(category: str) -> bool:
    c = (category or "").lower()
    return any(tok.lower() in c for tok in NICHE_CATEGORY_TOKENS)


def compute_fundamentals(ticker: str, *, prices: pd.Series, rf_annual: float,
                         rf_monthly: Optional[pd.Series] = None,
                         factors: Optional[pd.DataFrame] = None,
                         use_holdings: bool = True) -> Fundamentals:
    """If ``factors`` is supplied, Sharpe/vol/yield/return are computed on the
    common window between ``prices`` and ``factors`` so they reconcile with
    the regression window."""
    info = get_ticker_info(ticker)
    divs_full = fetch_dividends(ticker)

    if factors is not None:
        rets = _common_window_returns(prices, factors)
        common_window = True
    else:
        rets = compute_monthly_returns(prices)
        common_window = False

    # if the common window has too few obs, set every return-based metric
    # to NaN. The fund still appears in the output (alpha / rank = NaN) but
    # cannot dominate comparisons with peers who have a full 60-month window.
    short_window = (common_window and 0 < len(rets) < MIN_FUNDAMENTAL_OBS)
    if short_window:
        logger.info("%s: only %d common-window obs (< %d) — return-based metrics NaN",
                    ticker, len(rets), MIN_FUNDAMENTAL_OBS)

    def _gate(v):
        return float("nan") if short_window else v

    missing: List[str] = []

    f = Fundamentals(
        ticker=ticker,
        name=info.get("longName") or info.get("shortName") or ticker,
        category=info.get("category") or "",
        fund_family=info.get("fundFamily") or "",
        inception_date=str(info.get("fund inception date") or
                           info.get("inceptionDate") or ""),
        ann_return=_gate(_annualized_return(rets)),
        ann_return_arithmetic=_gate(_annualized_return_arithmetic(rets)),
        ann_volatility=_gate(_annualized_vol(rets)),
        sharpe_ratio=_gate(_sharpe(rets, rf_annual, rf_monthly)),
        sortino_ratio=_gate(_sortino(rets, rf_annual, rf_monthly)),
        max_drawdown=_max_drawdown(prices),
        n_obs=len(rets),
        period=f"{prices.index[0]} -> {prices.index[-1]}" if not prices.empty else "",
    )

    price = _safe(info, "regularMarketPrice", "navPrice", "previousClose")
    if price is None and not prices.empty:
        price = float(prices.iloc[-1])
    if divs_full is not None:
        if common_window and not rets.empty:
            # Truncate dividends to the common window for TTM coherence
            last_month = rets.index[-1]
            divs = divs_full[divs_full.index <= (last_month.to_timestamp() + pd.offsets.MonthEnd(0))]
        else:
            divs = divs_full
        # Match the dividend window to the live price date, not the older factor-data
        # cutoff.
        f.ttm_yield = _ttm_yield(divs_full, price or NAN)
        g = _dividend_growth_3y(divs)
    else:
        y = _safe(info, "trailingAnnualDividendYield", "yield")
        f.ttm_yield = NAN if y is None else (y / 100.0 if y > 0.5 else y)
        g = None
    if np.isnan(f.ttm_yield): missing.append("ttm_yield")
    f.div_growth_3y = NAN if g is None else g
    if g is None: missing.append("div_growth_3y")

    for attr, keys in (("roe", ("returnOnEquity",)), ("roa", ("returnOnAssets",)),
                       ("operating_margin", ("operatingMargins",))):
        v = _safe(info, *keys)
        setattr(f, attr, NAN if v is None else v)
        if v is None: missing.append(attr)
    de = _safe(info, "debtToEquity")
    f.debt_to_equity = NAN if de is None else de / 100.0
    if de is None: missing.append("debt_to_equity")

    pe = _safe(info, "trailingPE")
    pb = _safe(info, "priceToBook")
    if (pe is None or pb is None) and use_holdings:
        h = _holdings_multiples(ticker)
        pe = pe if pe is not None else h.get("pe")
        pb = pb if pb is not None else h.get("pb")
    f.pe_ratio = NAN if (pe is None or pe <= 0) else pe
    f.pb_ratio = NAN if (pb is None or pb <= 0) else pb
    f.earnings_yield = _inverse_or_nan(pe)
    f.book_to_price = _inverse_or_nan(pb, hi=100.0)
    if np.isnan(f.pe_ratio): missing.append("pe_ratio")
    if np.isnan(f.pb_ratio): missing.append("pb_ratio")

    aum = _safe(info, "totalAssets", "netAssets")
    f.aum_usd_m = NAN if aum is None else aum / 1e6
    volume = _safe(info, "averageVolume")
    f.average_daily_volume = NAN if volume is None else volume
    if aum is None: missing.append("aum")

    f.expense_ratio = fetch_expense_ratio(ticker)
    if np.isnan(f.expense_ratio):
        f.expense_ratio_missing = True
        f.net_expense_ratio = NAN
        missing.append("expense_ratio")
    else:
        f.net_expense_ratio = f.expense_ratio * (1.0 - SECURITIES_LENDING_OFFSET)

    micro = fetch_microstructure(ticker)
    profile = fetch_fund_profile(ticker)
    f.spread_bps = micro.get("spread_bps", NAN)
    f.median_dollar_volume = micro.get("median_dollar_volume", NAN)
    f.premium_to_nav = micro.get("premium_to_nav", NAN)
    f.cash_position = profile.get("cash_position", NAN)
    f.top10_weight = profile.get("top10_weight", NAN)
    f.impact_bps = _market_impact_bps(f.ann_volatility, f.median_dollar_volume)
    f.all_in_cost_bps = _all_in_cost_bps(f.expense_ratio, f.spread_bps,
                                          f.impact_bps)
    if np.isnan(f.spread_bps): missing.append("spread_bps")
    if np.isnan(f.impact_bps): missing.append("impact_bps")
    if np.isnan(f.all_in_cost_bps): missing.append("all_in_cost_bps")
    if np.isnan(f.all_in_cost_bps): missing.append("all_in_cost_bps")
    if np.isnan(f.premium_to_nav): missing.append("premium_to_nav")
    if np.isnan(f.cash_position): missing.append("cash_position")
    if np.isnan(f.top10_weight): missing.append("top10_weight")

    f.momentum_12_1 = _momentum_12_1(rets) if not short_window else float("nan")
    f.momentum_6 = _momentum_6(rets) if not short_window else float("nan")
    if np.isnan(f.momentum_12_1): missing.append("momentum_12_1")
    if np.isnan(f.momentum_6): missing.append("momentum_6")

    f.missing_fields = missing
    return f


def compute_universe(tickers: List[str], *, rf_annual: float,
                     rf_monthly: Optional[pd.Series] = None,
                     factors: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Fundamentals for every ticker."""
    rows = []
    total = len(tickers)
    t0 = time.time()
    for i, sym in enumerate(tickers, start=1):
        try:
            f = compute_fundamentals(sym, prices=fetch_etf_prices(sym),
                                     rf_annual=rf_annual, rf_monthly=rf_monthly,
                                     factors=factors)
            rows.append(f.as_dict())
        except Exception as exc:
            logger.warning("Fundamentals skipped for %s: %s", sym, exc)
            rows.append(Fundamentals(ticker=sym).as_dict())
        if total >= 20 and (i % max(1, total // 20) == 0 or i == total):
            logger.info("fundamentals %d/%d (%.0fs elapsed)", i, total,
                        time.time() - t0)
    return pd.DataFrame(rows)
