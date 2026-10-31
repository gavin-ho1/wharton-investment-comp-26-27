"""External data loaders: ETF prices/dividends/info, Fama-French factors, risk-free rate.

yfinance is imported lazily so the pure-computation modules can be imported
and unit-tested without network libraries installed.
"""
from __future__ import annotations

import io
import logging
import time
import zipfile
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from config import (
    EXPENSE_RATIO_INFO_KEYS,
    EXPENSE_RATIO_KEY_UNITS,
    EXPENSE_RATIO_MAX,
    EXPENSE_RATIO_MIN,
    FF5_DATASET,
    FF5_URL,
    FF_CACHE_DIR,
    FF_CACHE_TTL_DAYS,
    FF_MOMENTUM_DATASET,
    FF_MOMENTUM_URL,
    MAX_PLAUSIBLE_SPREAD_BPS,
    MAX_STALE_QUOTE_PCT,
    PRICE_CACHE_DIR,
    PRICE_CACHE_TTL_DAYS,
    PRICE_HISTORY_YEARS,
    PRICE_INTERVAL,
    RISK_FREE_TICKER,
)

logger = logging.getLogger(__name__)


def _yf():
    import yfinance as yf  # lazy
    return yf


# ---------------------------------------------------------------------------
# Per-process caches. The pipeline touches each ticker in the screener, the
# regression and the fundamentals; without caching that is 3x the requests.
# ---------------------------------------------------------------------------
_INFO_CACHE: Dict[str, dict] = {}
_PRICE_CACHE: Dict[Tuple[str, int, str], pd.Series] = {}
_DIV_CACHE: Dict[str, Optional[pd.Series]] = {}

# ---------------------------------------------------------------------------
# Rate limiter. Yahoo Finance serves an unauthenticated client roughly
# 30 requests/minute before it starts returning errors. The validation
# harness pulls ~70 funds x (info + adjusted history + raw history), which
# is far over that line, so every outbound call is spaced out.
# ---------------------------------------------------------------------------
_NET_MIN_INTERVAL: float = 0.6
_LAST_NET_CALL: List[float] = [0.0]


def _throttle() -> None:
    now = time.monotonic()
    wait = _LAST_NET_CALL[0] + _NET_MIN_INTERVAL - now
    if wait > 0:
        time.sleep(wait)
    _LAST_NET_CALL[0] = time.monotonic()


def clear_caches() -> None:
    _INFO_CACHE.clear()
    _PRICE_CACHE.clear()
    _DIV_CACHE.clear()


def get_ticker_info(ticker: str) -> dict:
    """yfinance ``info`` dict (cached). Returns {} on failure."""
    key = ticker.upper()
    if key not in _INFO_CACHE:
        try:
            _throttle()
            _INFO_CACHE[key] = dict(_yf().Ticker(key).info or {})
        except Exception as exc:  # noqa: BLE001
            logger.warning("info fetch failed for %s: %s", key, exc)
            _INFO_CACHE[key] = {}
    return _INFO_CACHE[key]


# ---------------------------------------------------------------------------
# ETF price history
# ---------------------------------------------------------------------------
def _price_cache_path(ticker: str, years: int, interval: str):
    return PRICE_CACHE_DIR / f"{ticker.upper()}_{interval}_{years}.csv"


def _read_price_cache(ticker: str, years: int, interval: str) -> Optional[pd.Series]:
    """Read a cached monthly close series, or None if absent/stale/corrupt."""
    path = _price_cache_path(ticker, years, interval)
    if not path.exists():
        return None
    age = datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)
    if age > timedelta(days=PRICE_CACHE_TTL_DAYS):
        return None
    try:
        df = pd.read_csv(path, index_col=0)
        idx = pd.PeriodIndex(df.index.astype(str), freq="M")
        s = pd.Series(pd.to_numeric(df.iloc[:, 0], errors="coerce").values,
                      index=idx, name="Close").dropna()
        return s if len(s) else None
    except Exception as exc:  # noqa: BLE001
        logger.debug("price cache unreadable for %s: %s", ticker, exc)
        return None


def _write_price_cache(ticker: str, years: int, interval: str, close: pd.Series) -> None:
    try:
        PRICE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        out = close.copy()
        out.index = out.index.astype(str)
        out.to_frame(name="Close").to_csv(_price_cache_path(ticker, years, interval))
    except OSError as exc:
        logger.warning("could not write price cache for %s: %s", ticker, exc)


def fetch_etf_prices(
    ticker: str,
    *,
    years: int = PRICE_HISTORY_YEARS,
    interval: str = PRICE_INTERVAL,
    retries: int = 3,
    retry_sleep: float = 1.0,
    use_cache: bool = True,
) -> pd.Series:
    """Monthly total-return-adjusted closes for the trailing ``years`` window.

    Returns a Series indexed by PeriodIndex['M']. The *current, incomplete*
    month is dropped: yfinance returns a partial bar for it, which would
    otherwise be treated as a full month of return in every metric.

    V4: results are cached on disk (``.cache/prices``) so repeated runs and
    the walk-forward harness do not re-download the whole universe.
    """
    key = (ticker.upper(), years, interval)
    if key in _PRICE_CACHE:
        return _PRICE_CACHE[key].copy()

    if use_cache:
        cached = _read_price_cache(ticker, years, interval)
        if cached is not None:
            _PRICE_CACHE[key] = cached
            return cached.copy()

    end = datetime.now(timezone.utc).replace(tzinfo=None)
    start = end - timedelta(days=int(365.25 * years) + 31)  # +1 month: partial bar is dropped

    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            _throttle()
            df = _yf().Ticker(ticker).history(
                start=start.strftime("%Y-%m-%d"),
                end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
                interval=interval,
                auto_adjust=True,
            )
            if df is None or df.empty:
                raise RuntimeError("empty price history")
            close = df["Close"].dropna().copy()
            idx = pd.to_datetime(close.index)
            if getattr(idx, "tz", None) is not None:
                idx = idx.tz_localize(None)
            close.index = idx.to_period("M")
            close = close.groupby(level=0).last()
            if len(close) and close.index[-1] == pd.Period(end, freq="M"):
                close = close.iloc[:-1]            # drop the partial month
            _PRICE_CACHE[key] = close
            if use_cache:
                _write_price_cache(ticker, years, interval, close)
            return close.copy()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            logger.warning("Price fetch attempt %d/%d failed for %s: %s",
                           attempt + 1, retries, ticker, exc)
            time.sleep(retry_sleep * (attempt + 1))
    raise RuntimeError(f"fetch_etf_prices({ticker}) failed: {last_exc}")


def compute_monthly_returns(prices: pd.Series) -> pd.Series:
    """Arithmetic monthly returns from a price series."""
    return prices.pct_change().dropna()


def fetch_etf_raw_history(ticker: str, *, years: int = PRICE_HISTORY_YEARS,
                          use_cache: bool = True) -> pd.DataFrame:
    """Monthly RAW close plus cash distributions (dividends + capital gains).

    Returns a DataFrame indexed by PeriodIndex['M'] with columns
    ``close`` (unadjusted) and ``dist`` (cash paid that month).

    Why this exists: ``fetch_etf_prices`` returns a TOTAL-RETURN (adjusted)
    series, which is what returns and Sharpe need. But an adjusted price is
    scaled down by every dividend paid up to that date, so dividing a RAW
    dividend by an ADJUSTED price overstates the yield badly (for SPY over
    a 6-year window the distortion is ~25%). The dividend yield metric
    therefore needs the raw price. Capital gains are included because
    equity ETFs distribute them, and they are part of the shareholder's
    cash return.
    """
    key = ("raw", ticker.upper(), years)
    if key in _PRICE_CACHE:
        return _PRICE_CACHE[key].copy()

    path = PRICE_CACHE_DIR / f"{ticker.upper()}_raw_{years}.csv"
    if use_cache and path.exists():
        try:
            df = pd.read_csv(path, index_col=0)
            df.index = pd.PeriodIndex(df.index.astype(str), freq="M")
            df = df.astype(float)
            _PRICE_CACHE[key] = df
            return df.copy()
        except Exception as exc:  # noqa: BLE001
            logger.debug("raw price cache unreadable for %s: %s", ticker, exc)

    end = datetime.now(timezone.utc).replace(tzinfo=None)
    start = end - timedelta(days=int(365.25 * years) + 31)
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        try:
            _throttle()
            h = _yf().Ticker(ticker).history(
                start=start.strftime("%Y-%m-%d"),
                end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
                interval=PRICE_INTERVAL,
                auto_adjust=False,
            )
            if h is None or h.empty:
                raise RuntimeError("empty raw history")
            idx = pd.to_datetime(h.index)
            if getattr(idx, "tz", None) is not None:
                idx = idx.tz_localize(None)
            per = idx.to_period("M")
            close = h["Close"].astype(float).groupby(per).last()
            dist = pd.Series(0.0, index=close.index)
            for col in ("Dividends", "Capital Gains"):
                if col in h.columns:
                    dist = dist.add(h[col].astype(float).groupby(per).sum(),
                                    fill_value=0.0)
            out = pd.DataFrame({"close": close, "dist": dist}).dropna(subset=["close"])
            if len(out) and out.index[-1] == pd.Period(end, freq="M"):
                out = out.iloc[:-1]
            _PRICE_CACHE[key] = out
            if use_cache:
                try:
                    PRICE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    to_save = out.copy()
                    to_save.index = to_save.index.astype(str)
                    to_save.to_csv(path)
                except OSError as exc:
                    logger.warning("could not write raw price cache for %s: %s", ticker, exc)
            return out.copy()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"fetch_etf_raw_history({ticker}) failed: {last_exc}")


def fetch_dividends(ticker: str) -> Optional[pd.Series]:
    """Full per-share dividend history (raw, tz-naive). Empty Series = no
    dividends; ``None`` = the fetch failed (so callers can tell the difference)."""
    key = ticker.upper()
    if key not in _DIV_CACHE:
        try:
            _throttle()
            d = _yf().Ticker(key).dividends
            if d is None:
                d = pd.Series(dtype=float)
            d = d.copy()
            if getattr(d.index, "tz", None) is not None:
                d.index = d.index.tz_localize(None)
            _DIV_CACHE[key] = d.astype(float)
        except Exception as exc:  # noqa: BLE001
            logger.warning("dividend fetch failed for %s: %s", key, exc)
            _DIV_CACHE[key] = None
    return _DIV_CACHE[key]


# ---------------------------------------------------------------------------
# Expense ratio
# ---------------------------------------------------------------------------
def fetch_expense_ratio(ticker: str) -> float:
    """Annual expense ratio as a DECIMAL (0.0003 == 0.03%).

    yfinance 1.0 populates exactly one expense field, ``netExpenseRatio``,
    quoted in PERCENT units (SPY -> 0.0945). We divide by 100 and sanity
    check against [EXPENSE_RATIO_MIN, EXPENSE_RATIO_MAX]; anything outside
    the band (or absent) returns NaN so the coverage mechanism in
    selector.composite_score handles it instead of a silent imputation.
    """
    info = get_ticker_info(ticker)
    if not info:
        return float("nan")
    for key in EXPENSE_RATIO_INFO_KEYS:
        raw = info.get(key)
        if raw is None:
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(val) or val <= 0:
            continue
        # Unit is PER KEY. Verified in yfinance 1.0 — `netExpenseRatio`
        # is 0.0945 for SPY (i.e. 0.0945%), 1.01 for SVXY, 0.72 for EEM.
        # `expenseRatio` follows Yahoo's own schema and is already a
        # FRACTION (0.00094); dividing it by 100 imported a 100x error
        # that the sanity band happily accepted, because 0.0000094 is
        # inside [0, 0.05]. Reading a percent value as a decimal is the
        # safe direction: 0.0945 falls outside the band and is treated as
        # missing rather than as a wrong number.
        unit = EXPENSE_RATIO_KEY_UNITS.get(key, "percent")
        dec = val / 100.0 if unit == "percent" else val
        if EXPENSE_RATIO_MIN < dec <= EXPENSE_RATIO_MAX:
            return dec
        logger.debug("expense ratio for %s out of band: %s=%s (%s, read as %.5f%%)",
                     ticker, key, raw, unit, dec * 100)
    return float("nan")


# ---------------------------------------------------------------------------
# Market microstructure (V5)
# ---------------------------------------------------------------------------
def fetch_microstructure(ticker: str) -> dict:
    """Bid/ask, volume, NAV and the premium/discount to NAV.

    All fields come from the cached ``info`` dict, so this costs no extra
    network calls. Keys:
        bid, ask, mid                 — quotes (may be None for stale books)
        spread_bps                    — (ask-bid)/mid * 10_000, NaN if the
                                        quote is crossed or missing
        price                         — regular market price
        prev_close                    — prior day's closing price
        nav                           — most recently PUBLISHED NAV per share
        premium_to_nav                — (prev_close - nav) / nav
        avg_volume                    — 3-month average daily share volume
        median_dollar_volume          — avg_volume * price
    """
    info = get_ticker_info(ticker)
    out = {k: float("nan") for k in (
        "bid", "ask", "mid", "spread_bps", "price", "prev_close", "nav",
        "premium_to_nav", "premium_intraday", "avg_volume",
        "median_dollar_volume")}
    if not info:
        return out

    def _num(key):
        v = info.get(key)
        try:
            f = float(v)
        except (TypeError, ValueError):
            return float("nan")
        return f if np.isfinite(f) else float("nan")

    bid, ask = _num("bid"), _num("ask")
    price = _num("regularMarketPrice")
    prev_close = _num("previousClose")
    nav = _num("navPrice")
    if not np.isfinite(price):
        # Fall back to the prior close: some quotes omit the live price, and
        # the prior close is a perfectly good proxy for a dollar-volume
        # estimate.
        price = prev_close
    vol = _num("averageVolume")
    if not np.isfinite(vol):
        vol = _num("averageDailyVolume3Month")

    out["bid"], out["ask"], out["price"], out["nav"] = bid, ask, price, nav
    out["prev_close"] = prev_close
    out["avg_volume"] = vol

    if np.isfinite(bid) and np.isfinite(ask) and bid > 0 and ask > 0:
        mid = (bid + ask) / 2.0
        out["mid"] = mid
        # Guard against crossed/stale quotes: a negative book is not a
        # negative spread, it is missing data.
        if ask > bid:
            spread = (ask - bid) / mid * 10_000.0
            # yfinance's bid/ask are frequently stale or broken (SPY once
            # reported a 69bps spread on a 769 price; IWD 526bps). A quote
            # that is implausibly wide, or whose midpoint has drifted away
            # from the last trade, is unusable — mark it missing rather
            # than let it become a fake cost.
            stale = (np.isfinite(price) and price > 0 and
                     abs(mid - price) / price > MAX_STALE_QUOTE_PCT)
            if spread <= MAX_PLAUSIBLE_SPREAD_BPS and not stale:
                out["spread_bps"] = spread
    if np.isfinite(price) and np.isfinite(nav) and nav > 0:
        # INTRADAY version: live price vs the last PUBLISHED NAV. This is
        # NOT a premium/discount — the NAV is stale by one day, so this
        # mostly measures today's market move. Kept for reference only.
        out["premium_intraday"] = (price - nav) / nav
    if np.isfinite(prev_close) and np.isfinite(nav) and nav > 0:
        # The CORRECT premium/discount proxy: prior day's close against the
        # most recently published NAV. Both are prior-day numbers, so the
        # fund's intraday move cancels out and what is left is the genuine
        # premium the market is charging over NAV.
        out["premium_to_nav"] = (prev_close - nav) / nav
    if np.isfinite(vol) and np.isfinite(price) and price > 0:
        out["median_dollar_volume"] = vol * price
    return out


def fetch_fund_profile(ticker: str) -> dict:
    """Index-implementation characteristics from yfinance ``funds_data``.

        cash_position     — fraction of the portfolio in cash. A passive
                            equity index fund should hold almost none; a
                            high figure means cash drag, which shows up as
                            negative tracking difference.
        top10_weight     — combined weight of the disclosed top-10 holdings,
                            as a proxy for index concentration/breadth.
        median_market_cap — median market cap of the fund's equity holdings.
        portfolio_pe/pb   — portfolio-level valuation (diagnostic only).
    """
    out = {"cash_position": float("nan"), "top10_weight": float("nan"),
           "median_market_cap": float("nan"), "portfolio_pe": float("nan"),
           "portfolio_pb": float("nan"), "n_disclosed_holdings": float("nan")}
    try:
        import yfinance as yf
        fd = yf.Ticker(ticker).funds_data
    except Exception as exc:  # noqa: BLE001
        logger.debug("funds_data unavailable for %s: %s", ticker, exc)
        return out

    try:
        ac = fd.asset_classes
        if isinstance(ac, dict):
            cash = ac.get("cashPosition")
            if cash is not None:
                out["cash_position"] = float(cash)
    except Exception:  # noqa: BLE001
        pass

    try:
        th = fd.top_holdings
        if th is not None and len(th):
            col = next((c for c in th.columns if "percent" in str(c).lower()), None)
            if col is not None:
                vals = pd.to_numeric(th[col], errors="coerce").dropna()
                if len(vals):
                    # Holding Percent may be a fraction (0.07) or a percent
                    # (7.0); normalise to a fraction.
                    total = float(vals.sum())
                    if total > 1.5:
                        total = total / 100.0
                    out["top10_weight"] = total
            out["n_disclosed_holdings"] = float(len(th))
    except Exception:  # noqa: BLE001
        pass

    try:
        eh = fd.equity_holdings
        if eh is not None and len(eh):
            col = eh.columns[0]
            for label, key in (("Price/Earnings", "portfolio_pe"),
                               ("Price/Book", "portfolio_pb"),
                               ("Median Market Cap", "median_market_cap")):
                if label in eh.index:
                    v = pd.to_numeric(pd.Series([eh.loc[label, col]]), errors="coerce").iloc[0]
                    if pd.notna(v):
                        out[key] = float(v)
    except Exception:  # noqa: BLE001
        pass

    return out


# ---------------------------------------------------------------------------
# Fama-French factors
# ---------------------------------------------------------------------------
def _clean_ff(df: pd.DataFrame) -> pd.DataFrame:
    """Percent -> decimal, with Ken French's missing-value sentinels -> NaN.

    Used for BOTH download paths: pandas_datareader also returns percent units
    (the original code only rescaled the direct-download path, which would have
    made the regression off by 100x whenever pandas_datareader succeeded).
    """
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.where(~df.isin([-99.99, -999.0, -99.9]))
    df.columns = [str(c).strip() for c in df.columns]
    return df.dropna(how="all") / 100.0


def _parse_ff_csv(raw_bytes: bytes) -> pd.DataFrame:
    """Parse a zipped Ken French CSV into a monthly decimal DataFrame."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith((".csv", ".txt"))]
        if not names:
            raise RuntimeError("No CSV inside FF zip")
        with zf.open(names[0]) as fh:
            text = io.TextIOWrapper(fh, encoding="latin-1").read()

    lines = text.splitlines()

    def _is_month_row(s: str) -> bool:
        tok = s.strip().split(",")[0].strip()
        return tok.isdigit() and len(tok) == 6

    first = next((i for i, ln in enumerate(lines) if _is_month_row(ln)), None)
    if first is None:
        raise RuntimeError("Could not locate FF monthly table")
    hdr = first - 1
    while hdr >= 0 and not lines[hdr].strip():
        hdr -= 1
    if hdr < 0:
        raise RuntimeError("Could not locate FF header row")

    rows = []
    for ln in lines[first:]:
        if not _is_month_row(ln):       # blank line or the annual section
            break
        rows.append(ln)

    df = pd.read_csv(io.StringIO("\n".join([lines[hdr]] + rows)), index_col=0,
                     skipinitialspace=True)
    df.index = pd.to_datetime(df.index.astype(str).str.strip(), format="%Y%m").to_period("M")
    return _clean_ff(df)


def _download_ff(url: str) -> pd.DataFrame:
    logger.info("Direct download FF data: %s", url)
    resp = requests.get(url, timeout=30, headers={"User-Agent": "etf-screener/1.0"})
    resp.raise_for_status()
    return _parse_ff_csv(resp.content)


def _read_ff_pandas_datareader(dataset: str) -> pd.DataFrame:
    """pandas_datareader fallback. Often broken on recent pandas; optional."""
    from pandas_datareader.famafrench import FamaFrenchReader  # type: ignore

    data = FamaFrenchReader(dataset).read()
    df = data[0] if isinstance(data, dict) else data        # table 0 = monthly
    if not isinstance(df.index, pd.PeriodIndex):
        df.index = pd.to_datetime(df.index.astype(str), format="%Y%m").to_period("M")
    return _clean_ff(df)                                    # percent -> decimal


def _load_one_ff(url: str, dataset: str) -> pd.DataFrame:
    try:
        return _download_ff(url)
    except Exception as exc:  # noqa: BLE001
        logger.warning("direct FF download failed (%s); trying pandas_datareader", exc)
        return _read_ff_pandas_datareader(dataset)


def _cache_path():
    return FF_CACHE_DIR / "ff5_mom_monthly.csv"


def fetch_fama_french_factors(*, start: Optional[str] = None, use_cache: bool = True) -> pd.DataFrame:
    """Monthly FF5 + Momentum, decimals. Columns: Mkt-RF SMB HML RMW CMA RF Mom.

    Order: fresh on-disk cache -> direct download -> pandas_datareader ->
    stale cache (with a warning).
    """
    path = _cache_path()

    def _read_cache() -> pd.DataFrame:
        df = pd.read_csv(path, index_col=0)
        df.index = pd.PeriodIndex(df.index, freq="M")
        return df

    if use_cache and path.exists():
        age = datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)
        if age < timedelta(days=FF_CACHE_TTL_DAYS):
            merged = _read_cache()
            return merged.loc[start:] if start else merged

    try:
        five = _load_one_ff(FF5_URL, FF5_DATASET)
        mom = _load_one_ff(FF_MOMENTUM_URL, FF_MOMENTUM_DATASET)
        mom = mom.rename(columns={"WML": "Mom"})
        merged = five.join(mom, how="inner")
        wanted = [c for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF", "Mom"] if c in merged.columns]
        missing = {"Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF", "Mom"} - set(wanted)
        if missing:
            raise RuntimeError(f"FF data missing columns: {sorted(missing)}")
        merged = merged[wanted]
        if use_cache:
            try:
                FF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                merged.to_csv(path)
            except OSError as exc:
                logger.warning("could not write FF cache: %s", exc)
    except Exception as exc:  # noqa: BLE001
        if use_cache and path.exists():
            logger.warning("FF download failed (%s); using STALE cache", exc)
            merged = _read_cache()
        else:
            raise

    if start:
        merged = merged.loc[start:]
    logger.info("FF factors loaded: %s rows, %s -> %s", len(merged), merged.index[0], merged.index[-1])
    return merged


# ---------------------------------------------------------------------------
# Risk-free rate (fallback scalar only; Sharpe/Sortino use the FF monthly RF)
# ---------------------------------------------------------------------------
def fetch_risk_free_rate(ticker: str = RISK_FREE_TICKER) -> float:
    """Current 10Y Treasury yield as a decimal; 0.04 if the fetch fails.

    Only a display value / fallback. Return statistics use the historical
    monthly T-bill rate from the Fama-French file so the risk-free rate matches
    the sample period.
    """
    try:
        _throttle()
        h = _yf().Ticker(ticker).history(period="5d")
        if h is not None and not h.empty:
            val = float(h["Close"].dropna().iloc[-1])
            if np.isfinite(val):
                return val / 100.0          # ^TNX quotes percent (4.5 == 4.5%)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to fetch risk-free rate (%s); using 4%% default", exc)
    return 0.04
