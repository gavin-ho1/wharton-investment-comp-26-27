"""
data_collection.py
==================

Phase 1 of the FactorModel pipeline.

Reads a clean one-column CSV of tickers and produces the data files that
Phases 2 and 3 expect:

  data/prices_adj_close_usd.csv     ~3 years of daily Adj Close, USD-converted
  data/fundamentals_YYYY-MM-DD.pkl  per-ticker info / financials / balance_sheet / cashflow

Input format
------------
A CSV with header 'tickers' (case-insensitive), one ticker per row:

    tickers
    AAPL
    MSFT
    TSLA
    ...

Blank lines and lines starting with '#' are ignored. Extra columns are
ignored — only the first column matching 'tickers' is read.

Usage
-----
    from data_collection import run_data_collection
    run_data_collection('my_tickers.csv')

    # or via main.py:
    python main.py --tickers my_tickers.csv
"""
from __future__ import annotations

import os
import time
import contextlib
import io
import random
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf


# --------------------------------------------------------------------------- #
# yfinance configuration                                                      #
# --------------------------------------------------------------------------- #
# yfinance 1.x requires curl_cffi for impersonation. We deliberately do NOT
# pass `session=` — yfinance 1.x rejects requests.Session with YFDataException.
# Disable multi_thread to avoid the curl thread-pool exhaustion we hit on
# macOS during large runs (the "curl: (6) getaddrinfo() thread failed to
# start" error that broke the 504-ticker run on 2026-10-20).
try:
    yf.config.multi_thread = False
except AttributeError:
    pass  # older yfinance without a config object

# Import the specific rate-limit exception so we can detect it cleanly.
try:
    from yfinance.exceptions import YFRateLimitError
except ImportError:  # yfinance < 0.2.40 fallback
    YFRateLimitError = None


# --------------------------------------------------------------------------- #
# yfinance cache self-heal                                                    #
# --------------------------------------------------------------------------- #
# yfinance 1.x stores cookies, timezones, and ISIN lookups in a SQLite
# database at ~/Library/Caches/py-yfinance/. Under concurrent access (parallel
# `yf.download` runs, or a previous run that crashed mid-transaction) the
# database can lock up or stay in a corrupted WAL state, and yfinance then
# raises `peewee.OperationalError('unable to open database file')` plus
# `TypeError('NoneType' object is not subscriptable)` cascades.
#
# We self-heal at module load: if any yfinance cache file fails a basic
# integrity check, remove it so yfinance recreates it on first use.
def _self_heal_yfinance_cache():
    import sqlite3
    import pathlib
    cache_dir = pathlib.Path.home() / "Library" / "Caches" / "py-yfinance"
    if not cache_dir.exists():
        return
    healed = []
    for db_file in cache_dir.glob("*.db"):
        try:
            with sqlite3.connect(str(db_file)) as conn:
                conn.execute("PRAGMA quick_check").fetchone()
        except sqlite3.DatabaseError as e:
            try:
                db_file.unlink()
                for ext in ("-shm", "-wal", "-journal"):
                    sibling = db_file.with_name(db_file.name + ext)
                    if sibling.exists():
                        sibling.unlink()
                healed.append(db_file.name)
            except OSError as oe:
                print(f"  (could not delete {db_file.name}: {oe})")
    if healed:
        print(
            f"  ⚠ Healed yfinance cache: removed {', '.join(healed)} "
            f"(was corrupted by prior interrupted run)"
        )

_self_heal_yfinance_cache()


# --------------------------------------------------------------------------- #
# Adaptive rate limiter                                                       #
# --------------------------------------------------------------------------- #
class RateLimiter:
    """Adaptive throttle + global circuit breaker for yfinance.

    Yahoo Finance enforces an undocumented rate limit (≈30 req/min for
    unauthenticated sessions, more for curl_cffi with impersonation).
    Sustained traffic of ~5-7 req/s trips the limit within ~30 seconds.
    Once tripped, the rate-limit window lasts anywhere from 30s to 5min
    depending on how hard we pushed. The fix is:

      - Start at a SAFE baseline (1.0s/call = 1 req/s).
      - Slow further (multiplicative) on consecutive failures, capped.
      - Record rate-limit errors globally and trigger a COOLDOWN when
        rate-limit errors cluster (so we stop hammering the API).
      - Reset back to baseline after sustained success.

    This is NOT thread-safe — one RateLimiter per single-threaded run.
    """

    BASE_THROTTLE = 1.0          # seconds between successful fetches
    MAX_THROTTLE = 5.0           # hard cap — don't go slower than this
    MULTIPLIER_ON_FAILURE = 1.5  # each failure multiplies current_throttle
    MULTIPLIER_ON_SUCCESS = 0.95 # gentle decay toward baseline

    RATE_LIMIT_BURST_THRESHOLD = 3   # trigger cooldown after N rate-limit errors
    COOLDOWN_BASE_SECONDS = 60.0     # first cooldown length
    COOLDOWN_MAX_SECONDS = 240.0     # cap on subsequent cooldowns

    def __init__(self, base_throttle: float = None):
        self.current_throttle = (
            base_throttle if base_throttle is not None else self.BASE_THROTTLE
        )
        self.consecutive_rate_limit_errors = 0
        self.cooldown_until: float = 0.0  # epoch seconds; 0 = no cooldown
        self._cooldown_count = 0
        self.total_cooldowns = 0
        self.total_cooldown_seconds = 0.0

    def wait_between_calls(self):
        """Sleep `current_throttle` seconds. Call after every ticker."""
        time.sleep(self.current_throttle)

    def is_rate_limit_error(self, exception) -> bool:
        """True if `exception` looks like a Yahoo rate-limit response."""
        if YFRateLimitError is not None and isinstance(exception, YFRateLimitError):
            return True
        msg = (str(exception) or "").lower()
        return (
            "rate limit" in msg
            or "too many requests" in msg
            or "yfratelimit" in msg
        )

    def register_error(self, exception) -> float:
        """Record a failure; return (additional) cooldown seconds to apply.

        Returns the number of seconds the calling code should sleep BEFORE the
        next ticker fetch. Returns 0 if no global cooldown needed.
        """
        if self.is_rate_limit_error(exception):
            self.consecutive_rate_limit_errors += 1
            # Slow down for subsequent calls.
            self.current_throttle = min(
                self.MAX_THROTTLE,
                self.current_throttle * self.MULTIPLIER_ON_FAILURE,
            )
            if self.consecutive_rate_limit_errors >= self.RATE_LIMIT_BURST_THRESHOLD:
                self._cooldown_count += 1
                cooldown = min(
                    self.COOLDOWN_BASE_SECONDS * (2 ** (self._cooldown_count - 1)),
                    self.COOLDOWN_MAX_SECONDS,
                )
                self.cooldown_until = time.time() + cooldown
                self.total_cooldowns += 1
                self.total_cooldown_seconds += cooldown
                return cooldown
            return 0.0
        # Non-rate-limit error: still slow down (capped at MAX), don't trip
        # the breaker. The retry helper handles per-ticker backoff.
        self.current_throttle = min(
            self.MAX_THROTTLE,
            max(self.BASE_THROTTLE, self.current_throttle * self.MULTIPLIER_ON_FAILURE),
        )
        return 0.0

    def register_success(self):
        """Call after a successful fetch."""
        self.consecutive_rate_limit_errors = 0
        # Decay throttle toward baseline.
        self.current_throttle = max(
            self.BASE_THROTTLE,
            self.current_throttle * self.MULTIPLIER_ON_SUCCESS,
        )
        # If a cooldown has elapsed and we just succeeded, reset the counter
        # so the NEXT cooldown starts fresh (60s, not 120s).
        if self.cooldown_until and time.time() > self.cooldown_until:
            self._cooldown_count = max(0, self._cooldown_count - 1)
            self.cooldown_until = 0.0

    def maybe_wait_for_cooldown(self) -> float:
        """If we're still inside a cooldown window, return the wait time.
        The caller is responsible for actually sleeping."""
        if not self.cooldown_until:
            return 0.0
        now = time.time()
        if now >= self.cooldown_until:
            return 0.0
        return self.cooldown_until - now

    def clear_cooldown(self):
        """Force-clear an active cooldown (call after sleeping it out)."""
        self.cooldown_until = 0.0


# --------------------------------------------------------------------------- #
# Ticker list loading                                                         #
# --------------------------------------------------------------------------- #

def load_tickers(csv_path: str) -> list[str]:
    """Load tickers from a CSV with a ticker-style header (case-insensitive).

    Accepted header names: 'ticker', 'tickers', 'symbol', 'symbols', 'sym'.
    Anything else: falls back to the first column with a warning.

    Tolerates blank lines, '#' comments (anywhere, INCLUDING before the header),
    and stray whitespace. De-dupes while preserving first-seen order. Strips a
    UTF-8 BOM if present — Excel-saved CSVs often carry one, which would
    otherwise make the header come back as '\ufeffTicker' instead of 'Ticker'.

    Comment lines are stripped from the raw text BEFORE the header is
    inferred. Reading the file with pandas first would make a leading comment
    line become the header, which in turn turned the real header ('tickers')
    into a DATA ROW and sent it to Yahoo as a ticker symbol.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Ticker CSV not found: {csv_path}")

    # utf-8-sig strips a leading BOM byte sequence (EF BB BF).
    with open(csv_path, "r", encoding="utf-8-sig") as fh:
        lines = fh.readlines()
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        cleaned.append(stripped)
    if not cleaned:
        return []

    df = pd.read_csv(pd.io.common.StringIO("\n".join(cleaned)),
                     dtype=str, keep_default_na=False, header=None)

    ticker_aliases = {"ticker", "tickers", "symbol", "symbols", "sym"}
    first = str(df.iloc[0, 0]).strip() if not df.empty else ""
    if first.lower() in ticker_aliases:
        # First row is a header: promote it and drop it from the data.
        df = df.iloc[1:].reset_index(drop=True)
        df.columns = [first]
    elif not df.empty:
        # No header: every row is a ticker. Use the first column.
        df.columns = [f"col{0}"]
        print("  - Note: no ticker-style header found; treating every row as a ticker.")

    col = df.columns[0]
    raw = df[col].astype(str).str.strip()
    tickers = [t for t in raw if t and not t.startswith("#")]
    seen, unique = set(), []
    for t in tickers:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return unique


# --------------------------------------------------------------------------- #
# Price fetch (bulk, chunked)                                                 #
# --------------------------------------------------------------------------- #

def fetch_bulk_prices(
    tickers: list[str],
    lookback_years: int = 3,
    chunk_size: int = 50,
) -> pd.DataFrame:
    """Bulk-download Adj Close for all tickers + SPY benchmark.

    The download is split into chunks of `chunk_size` (default 50) and
    concatenated. yfinance 1.x crashes with `TypeError: 'NoneType' object is
    not subscriptable` on large batches (>= ~250 tickers we hit this on
    2026-10-20); chunks keep each batch well below that threshold. Each
    chunk is retried once on transient transport error.
    """
    end = datetime.now()
    start = end - timedelta(days=lookback_years * 365)
    full = sorted(set(tickers) | {"SPY"})

    chunks = [full[i:i + chunk_size] for i in range(0, len(full), chunk_size)]
    print(
        f"  - Bulk-downloading {lookback_years}y of prices for {len(full)} symbols "
        f"({len(chunks)} chunk(s) of <= {chunk_size})..."
    )
    pieces: list[pd.DataFrame] = []
    for ci, chunk in enumerate(chunks, 1):
        print(f"    chunk {ci}/{len(chunks)}: {len(chunk)} symbols")
        for attempt in range(1, 3):
            try:
                piece = yf.download(
                    chunk, start=start, end=end,
                    auto_adjust=False, progress=False,
                    # CRITICAL: yfinance 1.x defaults to threads=True which fires
                    # ~1008 parallel requests for 504 tickers. They all hammer the
                    # local SQLite cookie/timezone cache concurrently and lock it
                    # up ("unable to open database file" → cascade of NoneType
                    # errors). threads=False = sequential, completely sidesteps
                    # the SQLite-contention failure mode.
                    threads=False,
                )
                pieces.append(piece)
                break
            except Exception as e:
                if attempt == 2:
                    print(
                        f"      ⚠ chunk {ci} failed twice "
                        f"({type(e).__name__}: {str(e)[:120]}); skipping chunk"
                    )
                else:
                    print(
                        f"      ⚠ chunk {ci} failed ({type(e).__name__}); "
                        f"retrying in 2s"
                    )
                    time.sleep(2.0)
        # Politeness between chunks (rate-limit posture).
        time.sleep(0.5)

    bulk = pd.concat(pieces, axis=1) if pieces else pd.DataFrame()
    if "Adj Close" in bulk.columns.get_level_values(0):
        prices = bulk["Adj Close"]
    else:
        prices = bulk
    prices.index.name = "Date"
    return prices


# --------------------------------------------------------------------------- #
# Fundamentals fetch (per-ticker, deep-retry + rate limit aware)             #
# --------------------------------------------------------------------------- #

# Market-data markers a real Yahoo response must contain AT LEAST ONE of.
# If none are present, yfinance returned an empty/blank response even without
# raising an exception — the most common cause of the "every ticker silently
# disappears" pattern from the 504-ticker run on 2026-10-20.
_MARKET_MARKERS = (
    "symbol",
    "marketCap",
    "regularMarketPrice",
    "previousClose",
    "longName",
    "shortName",
    "lastPrice",
)


@contextlib.contextmanager
def _capture_stderr():
    """Capture stderr during a block so yfinance's noise is suppressible.

    yfinance 1.x prints '$BMY: possibly delisted; no timezone found' to
    stderr even when the underlying API call returned an empty response.
    We capture the buffer so we can (a) suppress it on success and (b)
    surface the relevant lines on failure for diagnosis.
    """
    original = sys.stderr
    buf = io.StringIO()
    sys.stderr = buf
    try:
        yield buf
    finally:
        sys.stderr = original


def _looks_like_real_response(info) -> bool:
    """True if `info` has at least one market-data marker."""
    if not isinstance(info, dict) or not info:
        return False
    return any(info.get(m) for m in _MARKET_MARKERS)


def _statement_dates(**frames) -> dict:
    """Record the as-of date of every statement that was fetched.

    Every downstream metric declares which vintage it is computed on. Without
    this the pipeline cannot tell a genuinely current figure from a stale one,
    and cannot detect that two metrics in the same score were computed from
    different periods (audit D0).
    """
    out: dict[str, str | None] = {}
    for name, df in frames.items():
        if df is None or getattr(df, "empty", True):
            out[name] = None
            continue
        try:
            out[name] = str(pd.Timestamp(df.columns[0]))[:10]
        except Exception:
            out[name] = None
    return out


def _is_rate_limit(exc) -> bool:
    """True if `exc` looks like a Yahoo rate-limit error."""
    if YFRateLimitError is not None and isinstance(exc, YFRateLimitError):
        return True
    msg = (str(exc) or "").lower()
    return "rate limit" in msg or "too many requests" in msg or "yfratelimit" in msg


def _fetch_with_deep_retry(
    ticker: str,
    max_attempts: int = 5,
    base_backoff: float = 1.5,
    throttle: float = 1.0,
) -> tuple[dict | None, str | None]:
    """Robust per-ticker yfinance fetch with deep retry.

    Per attempt:
      1. Capture yfinance's stderr (so "possibly delisted" / curl warnings
         surface only when they actually matter).
      2. Fetch info + 3 statements with PER-FIELD exception tolerance —
         partial data beats no data, and yfinance's failure mode is often
         "info works, financials times out" rather than uniform.
      3. Validate the response contains at least one market-data marker.
      4. If primary returned empty, fall back to tk.fast_info (different
         endpoint, no "delisted" false-positive rate).

    Retries with exponential backoff + jitter. Treats BOTH "raised
    exception" AND "empty response" as failures. For rate-limit errors
    specifically (YFRateLimitError or "Too Many Requests"), uses a much
    LONGER per-ticker backoff (30s, 60s, 90s) — Yahoo's rate-limit window
    is much longer than a normal transport blip.

    Returns
    -------
    (data_dict, None)    on the first attempt that returns real data
    (None, error_str)    after all attempts fail

    Notes
    -----
    yfinance 1.x requires curl_cffi and rejects `requests.Session` with
    `YFDataException`. Do NOT pass `session=` here — let yfinance pick
    its transport.
    """
    last_err = "unknown"
    last_stderr = ""
    last_was_rate_limit = False

    for attempt in range(1, max_attempts + 1):
        with _capture_stderr() as stderr_buf:
            try:
                tk = yf.Ticker(ticker)

                # Per-field tolerance — partial data beats no data.
                try:
                    info = tk.info or {}
                except Exception as e:
                    raise RuntimeError(
                        f".info raised: {type(e).__name__}: {str(e)[:120]}"
                    )

                try:
                    financials = tk.financials
                except Exception:
                    financials = pd.DataFrame()

                try:
                    balance_sheet = tk.balance_sheet
                except Exception:
                    balance_sheet = pd.DataFrame()

                try:
                    cashflow = tk.cashflow
                except Exception:
                    cashflow = pd.DataFrame()

                # Quarterly statements — needed for TTM-based metrics
                # (P/E, P/FCF, EV/EBITDA) so that ratios match what users see
                # on Morningstar and Yahoo Finance. TTM uses the last 4
                # quarters, not the most recent fiscal year.
                try:
                    quarterly_financials = tk.quarterly_financials
                except Exception:
                    quarterly_financials = pd.DataFrame()

                try:
                    quarterly_cashflow = tk.quarterly_cashflow
                except Exception:
                    quarterly_cashflow = pd.DataFrame()

                # Quarterly balance sheet. REQUIRED, not optional: yfinance's
                # `.balance_sheet` property returns the last FISCAL YEAR only,
                # while `info.*` fields reflect the LATEST QUARTER. Without this
                # the pipeline mixes two vintages inside a single score (audit
                # D0) — D/E from a current vendor field next to an Equity
                # Multiplier computed from a two-quarter-old balance sheet.
                try:
                    quarterly_balance_sheet = tk.quarterly_balance_sheet
                except Exception:
                    quarterly_balance_sheet = pd.DataFrame()

                # Validate primary path.
                if _looks_like_real_response(info):
                    time.sleep(throttle)
                    return (
                        {
                            "info": info,
                            "financials": financials,
                            "balance_sheet": balance_sheet,
                            "cashflow": cashflow,
                            "quarterly_financials": quarterly_financials,
                            "quarterly_cashflow": quarterly_cashflow,
                            "quarterly_balance_sheet": quarterly_balance_sheet,
                            "as_of": _statement_dates(
                                financials=financials,
                                balance_sheet=balance_sheet,
                                cashflow=cashflow,
                                quarterly_financials=quarterly_financials,
                                quarterly_cashflow=quarterly_cashflow,
                                quarterly_balance_sheet=quarterly_balance_sheet,
                            ),
                        },
                        None,
                    )

                # Fallback: fast_info (different endpoint / code path).
                info_merged = dict(info)
                try:
                    fast = tk.fast_info
                    if fast:
                        fi = fast if isinstance(fast, dict) else dict(fast)
                        for k, v in fi.items():
                            if v is not None and k not in info_merged:
                                info_merged[k] = v
                except Exception:
                    pass

                if _looks_like_real_response(info_merged):
                    time.sleep(throttle)
                    return (
                        {
                            "info": info_merged,
                            "financials": financials,
                            "balance_sheet": balance_sheet,
                            "cashflow": cashflow,
                            "quarterly_financials": quarterly_financials,
                            "quarterly_cashflow": quarterly_cashflow,
                            "quarterly_balance_sheet": quarterly_balance_sheet,
                            "as_of": _statement_dates(
                                financials=financials,
                                balance_sheet=balance_sheet,
                                cashflow=cashflow,
                                quarterly_financials=quarterly_financials,
                                quarterly_cashflow=quarterly_cashflow,
                                quarterly_balance_sheet=quarterly_balance_sheet,
                            ),
                        },
                        None,
                    )

                # Both paths empty.
                captured = stderr_buf.getvalue().strip()
                raise RuntimeError(
                    f"empty response (no market markers); yfinance: "
                    f"{captured[:200]!r}"
                )

            except Exception as e:
                err_msg = f"{type(e).__name__}: {str(e)[:160]}"
                captured = stderr_buf.getvalue().strip()
                last_err = err_msg
                last_stderr = captured[:400]

                # Rate-limit specific backoff: Yahoo's window is minutes, not
                # seconds. 30s/60s/90s gives the rate-limit envelope time to clear.
                rl = _is_rate_limit(e)
                if rl:
                    last_was_rate_limit = True

                if attempt < max_attempts:
                    if rl:
                        backoff = 30.0 + (attempt - 1) * 30.0 + random.uniform(0, 5.0)
                    else:
                        backoff = (
                            base_backoff * (2 ** (attempt - 1))
                            + random.uniform(0, base_backoff * 0.3)
                        )
                    noise = (
                        captured.replace("\n", " ")[:120]
                        if captured
                        else "(no stderr captured)"
                    )
                    rate_tag = " [RATE LIMIT]" if rl else ""
                    print(
                        f"    ⚠ {ticker}: attempt {attempt}/{max_attempts} "
                        f"failed ({err_msg}; yfinance: {noise}); "
                        f"retrying in {backoff:.1f}s...{rate_tag}"
                    )
                    time.sleep(backoff)
                else:
                    noise = (
                        captured.replace("\n", " ")[:120]
                        if captured
                        else "(no stderr captured)"
                    )
                    rate_tag = " [RATE LIMIT]" if last_was_rate_limit else ""
                    print(
                        f"    ✗ {ticker}: dropped after {max_attempts} "
                        f"failed attempts ({err_msg}; yfinance: {noise}){rate_tag}"
                    )

    return None, last_err


def fetch_fundamentals(
    tickers: list[str],
    throttle: float = 1.0,
    progress_every: int = 25,
    max_attempts: int = 5,
    base_backoff: float = 1.5,
) -> tuple[dict, list[tuple[str, str]]]:
    """Fetch info / financials / balance_sheet / cashflow per ticker.

    Each ticker goes through deep retry (5 attempts by default, exponential
    backoff + jitter for normal errors; 30s/60s/90s for rate-limit errors,
    fast_info fallback on empty response). An adaptive RateLimiter tracks
    failures ACROSS the whole run and triggers a global cooldown (60s,
    120s, 240s, capped) when rate-limit errors cluster.

    Tickers that fail every attempt are dropped from the run entirely —
    they will not appear in the fundamentals pickle.
    """
    print(
        f"  - Fetching fundamentals for {len(tickers)} tickers "
        f"(up to {max_attempts} attempts each, adaptive throttle, "
        f"global cooldown on rate-limit bursts)..."
    )
    fundamentals: dict = {}
    failures: list[tuple[str, str]] = []
    t0 = time.time()

    # Single adaptive limiter for the whole run.
    limiter = RateLimiter(base_throttle=throttle)

    for i, t in enumerate(tickers, 1):
        # Honor any pending global cooldown first.
        cd = limiter.maybe_wait_for_cooldown()
        if cd > 0:
            print(
                f"  ⏸  global cooldown: sleeping {cd:.0f}s "
                f"(rate-limit circuit breaker)"
            )
            time.sleep(cd)
            limiter.clear_cooldown()

        data, err = _fetch_with_deep_retry(
            t,
            max_attempts=max_attempts,
            base_backoff=base_backoff,
            throttle=throttle,
        )

        if data is not None:
            limiter.register_success()
            fundamentals[t] = data
        else:
            # _fetch_with_deep_retry already printed ⚠/✗ lines. Update the
            # limiter's aggregate state so it can trigger cooldowns when
            # rate-limit errors cluster.
            class _PseudoExc(Exception):
                def __init__(self, msg): self.msg = msg
                def __str__(self): return self.msg
            cooldown_sleep = limiter.register_error(_PseudoExc(err or ""))
            if cooldown_sleep > 0:
                print(
                    f"  ⏸  rate-limit burst detected; pausing {cooldown_sleep:.0f}s "
                    f"before continuing (this is the circuit breaker — Yahoo "
                    f"told us to back off)"
                )
                time.sleep(cooldown_sleep)
                limiter.clear_cooldown()
            failures.append((t, err))

        # Per-call throttle (separate from retry/backoff sleeps).
        if i < len(tickers):
            limiter.wait_between_calls()

        if i % progress_every == 0 or i == len(tickers):
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0
            eta = (len(tickers) - i) / rate if rate > 0 else 0
            throttle_now = limiter.current_throttle
            print(
                f"    [{i}/{len(tickers)}]  {elapsed:.0f}s elapsed, "
                f"~{eta:.0f}s remaining, {len(failures)} dropped so far, "
                f"throttle {throttle_now:.2f}s/call, "
                f"{limiter.total_cooldowns} cooldown(s) totalling "
                f"{limiter.total_cooldown_seconds:.0f}s"
            )

    print(
        f"  - Done: {len(fundamentals)} ok, {len(failures)} dropped "
        f"({time.time() - t0:.0f}s)"
    )
    print(
        f"  - Adaptive throttle summary: {limiter.total_cooldowns} cooldown(s) "
        f"totalling {limiter.total_cooldown_seconds:.0f}s, final rate "
        f"{limiter.current_throttle:.2f}s/call"
    )

    # Group failures by category so the user can tell at a glance whether
    # the pattern is systemic (DNS / rate limit) or ticker-specific
    # (delisted / no data). Only print the breakdown when failures are
    # numerous enough to be worth diagnosing.
    if failures and len(failures) >= max(3, len(tickers) // 10):
        from collections import Counter

        def _categorize(err: str) -> str:
            e = err.lower()
            if "rate limit" in e or "too many requests" in e or "yfratelimit" in e:
                return "rate_limit"
            if "no market markers" in e or "empty response" in e:
                return "empty_response"
            if "getaddrinfo" in e or "could not resolve" in e or "curl: (6)" in e:
                return "dns_or_curl_failure"
            if "delisted" in e or "no timezone" in e:
                return "delisted_or_timezone"
            if "timed out" in e or "timeout" in e:
                return "timeout"
            if "nonetype" in e:
                return "yfinance_internal_bug"
            return "other"

        breakdown = Counter(_categorize(e) for _, e in failures)
        print(f"  - Failure breakdown: {dict(breakdown)}")
        if len(failures) == len(tickers):
            print(
                f"  - ⚠ ALL tickers failed. Common causes:\n"
                f"      • Yahoo Finance rate-limited you (most likely) — wait 5-10 min, try --refresh\n"
                f"      • no internet / DNS broken (curl: getaddrinfo)\n"
                f"      • Yahoo Finance degraded (check https://finance.yahoo.com)\n"
                f"      • yfinance too old (have {yf.__version__}, try `pip install -U yfinance`)"
            )

    return fundamentals, failures


# --------------------------------------------------------------------------- #
# Currency conversion                                                         #
# --------------------------------------------------------------------------- #

def get_fx_rates(currencies: set[str]) -> dict[str, float]:
    """USD-conversion rates via yfinance forex tickers (CUR=X)."""
    rates: dict[str, float] = {"USD": 1.0}
    for cur in currencies:
        if not cur or cur in ("USD", "?"):
            continue
        try:
            h = yf.Ticker(f"{cur}=X").history(period="5d")
            if not h.empty:
                rates[cur] = float(h["Close"].iloc[-1])
                print(f"    FX  1 {cur} = {rates[cur]:.4f} USD")
            else:
                rates[cur] = np.nan
        except Exception:
            rates[cur] = np.nan
        time.sleep(0.2)
    return rates


def convert_prices_to_usd(
    prices: pd.DataFrame,
    fundamentals: dict,
) -> pd.DataFrame:
    """Multiply each non-USD column by its FX rate.

    Uses `financialCurrency` first (catches ADRs reporting in home currency),
    falls back to `currency`.
    """
    currencies: set[str] = set()
    for t in prices.columns:
        info = fundamentals.get(t, {}).get("info") or {}
        cur = (info.get("financialCurrency") or info.get("currency") or "USD").upper()
        currencies.add(cur)
    print(f"  - Currencies detected: {sorted(currencies)}")

    rates = get_fx_rates(currencies)

    out = prices.copy()
    for t in prices.columns:
        info = fundamentals.get(t, {}).get("info") or {}
        cur = (info.get("financialCurrency") or info.get("currency") or "USD").upper()
        if cur != "USD" and cur in rates and pd.notna(rates.get(cur)) and rates[cur] > 0:
            out[t] = out[t] * rates[cur]
    return out


# --------------------------------------------------------------------------- #
# Save                                                                        #
# --------------------------------------------------------------------------- #

def save_data(
    prices_usd: pd.DataFrame,
    fundamentals: dict,
    output_dir: str,
) -> str:
    """Write the prices CSV and the fundamentals pickle. Returns pickle path."""
    os.makedirs(output_dir, exist_ok=True)

    prices_path = os.path.join(output_dir, "prices_adj_close_usd.csv")
    prices_usd.to_csv(prices_path)
    print(f"  - Wrote {prices_path}")

    ts = datetime.now().strftime("%Y-%m-%d")
    pk_path = os.path.join(output_dir, f"fundamentals_{ts}.pkl")
    pd.to_pickle(fundamentals, pk_path)
    print(f"  - Wrote {pk_path}")

    # Side-car data-quality report: one row per ticker, every defect class the
    # collector can see at fetch time. Cheap to write, and it turns a silent
    # data gap into a visible one.
    try:
        qa_path = os.path.join(output_dir, "data_quality_report.csv")
        _write_fetch_quality_report(fundamentals, qa_path)
        print(f"  - Wrote {qa_path}")
    except Exception as e:  # never fail a run because of the report
        print(f"  (could not write data quality report: {e})")
    return pk_path


def _write_fetch_quality_report(fundamentals: dict, path: str) -> None:
    rows = []
    for t, pkt in fundamentals.items():
        as_of = pkt.get("as_of") or {}
        info = pkt.get("info") or {}
        qbs = pkt.get("quarterly_balance_sheet")
        rows.append({
            "Ticker": t,
            "quoteType": info.get("quoteType"),
            "has_info": bool(info),
            "has_financials": _nonempty(pkt.get("financials")),
            "has_balance_sheet": _nonempty(pkt.get("balance_sheet")),
            "has_quarterly_balance_sheet": _nonempty(qbs),
            "has_cashflow": _nonempty(pkt.get("cashflow")),
            "has_quarterly_financials": _nonempty(pkt.get("quarterly_financials")),
            "has_quarterly_cashflow": _nonempty(pkt.get("quarterly_cashflow")),
            "balance_sheet_as_of": as_of.get("quarterly_balance_sheet") or as_of.get("balance_sheet"),
            "balance_sheet_vintage": ("quarterly" if _nonempty(qbs) else
                                      ("annual" if _nonempty(pkt.get("balance_sheet")) else "none")),
            "financials_as_of": as_of.get("financials"),
            "quarterly_financials_as_of": as_of.get("quarterly_financials"),
            "cashflow_as_of": as_of.get("cashflow"),
            "quarterly_cashflow_as_of": as_of.get("quarterly_cashflow"),
        })
    pd.DataFrame(rows).sort_values("Ticker").to_csv(path, index=False)


def _nonempty(df) -> bool:
    return df is not None and not getattr(df, "empty", True)


# --------------------------------------------------------------------------- #
# Phase 1 entrypoint                                                          #
# --------------------------------------------------------------------------- #

def _ticker_index_path(pickle_path: str) -> str:
    """Sidecar file recording which tickers a fundamentals pickle actually covers."""
    return pickle_path.replace(".pkl", ".tickers.json")


def _write_ticker_index(pickle_path: str, tickers) -> None:
    try:
        import json
        with open(_ticker_index_path(pickle_path), "w") as f:
            json.dump(sorted(set(tickers)), f)
    except Exception as e:
        print(f"  (could not write ticker index: {e})")


def _read_ticker_index(pickle_path: str) -> set | None:
    """Tickers covered by a cached pickle, or None if the index is unavailable."""
    idx_path = _ticker_index_path(pickle_path)
    try:
        import json
        if os.path.exists(idx_path):
            with open(idx_path) as f:
                return set(json.load(f))
    except Exception:
        pass
    # Legacy pickle with no index: read the keys from the pickle itself.
    try:
        data = pd.read_pickle(pickle_path)
        if isinstance(data, dict):
            return set(data.keys())
    except Exception:
        pass
    return None


def run_data_collection(
    tickers_csv: str,
    output_dir: str = "data",
    lookback_years: int = 3,
    refresh: bool = False,
    throttle: float = 1.0,
    max_attempts: int = 5,
    base_backoff: float = 1.5,
) -> str:
    """End-to-end Phase 1: ticker CSV → prices + fundamentals on disk.

    Parameters
    ----------
    tickers_csv : str
        Path to the input CSV (header 'tickers', one ticker per row).
    output_dir : str
        Where to write the data files. Defaults to './data'.
    lookback_years : int
        Years of price history to fetch. Default 3.
    refresh : bool
        If True, re-fetch even when today's pickle already exists.
    throttle : float
        Seconds between per-ticker yfinance calls. Default 1.0 — safely
        below Yahoo's rate limit. Lower for fast runs (you may hit
        rate-limiting); the adaptive limiter will slow down automatically
        if you do.
    max_attempts : int
        Per-ticker retry budget before the ticker is dropped from the run.
        Default 5.
    base_backoff : float
        Seconds for the first retry backoff (rate-limit errors use a much
        larger schedule: 30s/60s/90s). Default 1.5.

    Returns
    -------
    Path to the saved fundamentals pickle.
    """
    print("=== Phase 1: Data Collection ===")

    tickers = load_tickers(tickers_csv)
    print(f"  - {len(tickers)} unique tickers from {os.path.basename(tickers_csv)}")

    # Cache check. The cache is keyed on the DATE, so a second run with a
    # DIFFERENT ticker list would otherwise silently reuse the first list's
    # fundamentals and drop the new names. The cache therefore records which
    # tickers it covers, and only the MISSING ones are fetched.
    today_pkl = os.path.join(
        output_dir, f"fundamentals_{datetime.now().strftime('%Y-%m-%d')}.pkl"
    )
    if not refresh and os.path.exists(today_pkl):
        cached = _read_ticker_index(today_pkl)
        if cached is None:
            print(f"  - Today's cache exists at {today_pkl} but its ticker index is "
                  f"unreadable; reusing it. Pass --refresh to re-fetch.")
            return today_pkl
        missing = [t for t in tickers if t not in cached]
        if not missing:
            print(f"  - Today's cache covers all {len(tickers)} requested tickers "
                  f"({today_pkl}).")
            print(f"    Pass --refresh to re-fetch anyway.")
            return today_pkl
        print(f"  - Today's cache covers {len(tickers) - len(missing)}/{len(tickers)} "
              f"requested tickers; fetching the {len(missing)} missing one(s) only.")
        print(f"    Pass --refresh to re-fetch everything.")

        # Merge the newly fetched tickers into the existing cache.
        prices = fetch_bulk_prices(missing, lookback_years)
        prices = prices.ffill().dropna(axis=1, how="all")
        new_fundamentals, failures = fetch_fundamentals(
            missing,
            throttle=throttle,
            max_attempts=max_attempts,
            base_backoff=base_backoff,
        )
        if failures:
            print(f"  - {len(failures)} tickers dropped after {max_attempts} failed attempts:")
            for t, e in failures[:15]:
                print(f"      {t}: {e}")
        existing = pd.read_pickle(today_pkl)
        merged = dict(existing)
        merged.update(new_fundamentals)
        merged_prices = _merge_price_frames(
            pd.read_csv(os.path.join(output_dir, "prices_adj_close_usd.csv"),
                        index_col="Date", parse_dates=True),
            prices,
        )
        merged_prices = convert_prices_to_usd(merged_prices, merged)
        save_data(merged_prices, merged, output_dir)
        _write_ticker_index(today_pkl, merged.keys())
        print("=== Phase 1 done (cache merged) ===\n")
        return today_pkl

    # Bulk prices (fast, chunked) + per-ticker fundamentals (slow, rate-aware).
    prices = fetch_bulk_prices(tickers, lookback_years)
    prices = prices.ffill().dropna(axis=1, how="all")

    fundamentals, failures = fetch_fundamentals(
        tickers,
        throttle=throttle,
        max_attempts=max_attempts,
        base_backoff=base_backoff,
    )
    if failures:
        print(f"  - {len(failures)} tickers dropped after {max_attempts} failed attempts:")
        for t, e in failures[:15]:
            print(f"      {t}: {e}")
        if len(failures) > 15:
            print(f"      ... and {len(failures) - 15} more")

    # Currency conversion + write (no-op for USD-only lists).
    prices_usd = convert_prices_to_usd(prices, fundamentals)
    pk = save_data(prices_usd, fundamentals, output_dir)
    _write_ticker_index(pk, fundamentals.keys())

    print("=== Phase 1 done ===\n")
    return pk


def _merge_price_frames(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Combine cached and freshly downloaded price frames (new wins on overlap)."""
    if old is None or old.empty:
        return new
    if new is None or new.empty:
        return old
    merged = old.combine_first(new)
    # Prefer the fresh download where both exist.
    overlap = [c for c in new.columns if c in merged.columns]
    if overlap:
        merged.loc[new.index, overlap] = new[overlap]
    return merged.sort_index()
