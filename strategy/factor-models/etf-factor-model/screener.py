"""Active/passive (and equity-only / domestic-only) ETF classifier.

V3 changes:
  * Domestic-only filter is now CATEGORY-based (Morningstar via yfinance),
    not NAME-based. The V2 name filter wrongly caught US-themed "Global X"
    funds (IXP/SOCL/HERO/GXPC) but missed EFA/VEA/IEFA/EEM/IEMG/VWO which
    have no international token in their names. The category filter reliably
    excludes "Foreign ..." / "... Emerging Markets" / "World ..." categories.
  * Domestic filter is decoupled from `--no-name-filter`: a new
    `--include-international` flag controls it independently, so users can
    keep the non-equity name check while passing a curated international list.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from config import (
    ACTIVE_NAME_RE,
    NON_DOMESTIC_CATEGORY_RE,
    NON_EQUITY_CATEGORY_RE,
    NON_EQUITY_NAME_RE,
)
from data_loader import get_ticker_info

logger = logging.getLogger(__name__)

ACTIVE_PATTERNS: List[str] = [
    r"actively[\s-]managed",
    r"active\s+management",
    r"active\s+strateg(y|ies)",
    r"discretionary\s+(management|portfolio|approach)",
    r"manager.{0,40}discretion",
    r"portfolio\s+manager.{0,40}selects",
    r"manager.{0,40}(selects|picks|chooses)\s+the\s+(portfolio|securities|holdings)",
]

PASSIVE_AFFIRMATIONS: List[str] = [
    r"tracks?\s+(the\s+)?[A-Za-z0-9 &\-]+?\s+index",
    r"index\s+fund",
    r"passive(ly)?\s+managed",
    r"indexed\s+(strategy|fund|approach)",
    r"replicates?\s+(the\s+)?[A-Za-z0-9 &\-]+?\s+index",
    r"seeks?\s+to\s+(track|reflect|replicate|correspond)",
    r"designed\s+to\s+track",
    r"replication",
    r"reflects?\s+(the\s+)?performance\s+of",
]

_ACTIVE_RE = re.compile("|".join(ACTIVE_PATTERNS), re.IGNORECASE)
_PASSIVE_RE = re.compile("|".join(PASSIVE_AFFIRMATIONS), re.IGNORECASE)
_ACTIVE_NAME_RE = re.compile(ACTIVE_NAME_RE, re.IGNORECASE)
_NON_EQ_CAT_RE = re.compile(NON_EQUITY_CATEGORY_RE, re.IGNORECASE)
_NON_EQ_NAME_RE = re.compile(NON_EQUITY_NAME_RE, re.IGNORECASE)
_NON_DOMESTIC_CAT_RE = re.compile(NON_DOMESTIC_CATEGORY_RE, re.IGNORECASE)

_NEGATION_RE = re.compile(
    r"\b(isn't|is\s+not|are\s+not|aren't|does\s+not|doesn't|do\s+not|don't|"
    r"has\s+not|have\s+not|had\s+not|never|no\s+longer|not|no|without|neither|nor|unlike)\b",
    re.IGNORECASE,
)
_NEGATION_LOOKBACK = 60


@dataclass
class ScreenedETF:
    ticker: str
    name: str = ""
    passive: bool = False
    exclusion_reason: Optional[str] = None
    passive_signal: bool = False
    category: Optional[str] = None
    fund_family: Optional[str] = None
    expense_ratio: Optional[float] = None
    total_assets: Optional[float] = None


def _first(info: dict, *keys: str):
    for k in keys:
        if info.get(k) is not None:
            return info[k]
    return None


def _active_hit_negation_aware(summary: str) -> Optional[str]:
    for m in _ACTIVE_RE.finditer(summary):
        window = summary[max(0, m.start() - _NEGATION_LOOKBACK):m.start()]
        last_break = max(window.rfind("."), window.rfind("!"), window.rfind("?"))
        if last_break >= 0:
            window = window[last_break + 1:]
        if not _NEGATION_RE.search(window):
            return m.group(0)
    return None


def _non_equity_reason(name: str, category: Optional[str], *,
                       name_filter: bool = True) -> Optional[str]:
    """Heuristic: why this fund is not a plain long-only equity ETF (or None)."""
    if category and _NON_EQ_CAT_RE.search(category):
        return f"non-equity / leveraged / specialty category: '{category}'"
    if name_filter:
        m = _NON_EQ_NAME_RE.search(name or "")
        if m:
            return f"non-equity / leveraged / specialty name (matched '{m.group(0)}')"
    return None


def _non_domestic_reason(category: Optional[str]) -> Optional[str]:
    """CATEGORY-based international detection. Catches EFA/VEA/IEFA/EEM/IEMG/VWO.

    The V2 name-based filter caught US-themed "Global X" funds but missed
    these because the literal names don't carry "international"/"global" tokens.
    """
    if not category:
        return None
    m = _NON_DOMESTIC_CAT_RE.search(category)
    if m:
        return f"international / foreign-domiciled category: '{category}'"
    return None


def classify(ticker: str, *, equity_only: bool = True, strict: bool = False,
             name_filter: bool = True, include_international: bool = False) -> ScreenedETF:
    """Classify one ticker. Never raises; failures become exclusions.

    Args:
      include_international: when True, the domestic-only filter is suppressed
        (independent of ``name_filter``). Allows curated international lists to
        keep their non-equity name checks while bypassing the domestic filter.
    """
    sym = ticker.upper().strip()
    info = get_ticker_info(sym)
    if not info:
        return ScreenedETF(ticker=sym, exclusion_reason="yfinance returned empty info (bad ticker, delisted, or fetch error)")

    name = _first(info, "longName", "shortName") or ""
    quote_type = info.get("quoteType")
    if quote_type not in {"ETF", "ETP"}:
        return ScreenedETF(ticker=sym, name=name, exclusion_reason=f"quoteType={quote_type} (not an ETF)")

    summary = info.get("longBusinessSummary") or ""
    category = info.get("category")
    base = dict(
        ticker=sym, name=name, category=category, fund_family=info.get("fundFamily"),
        expense_ratio=_first(info, "annualReportExpenseRatio", "netExpenseRatio", "expenseRatio"),
        total_assets=_first(info, "totalAssets", "netAssets"),
    )
    passive_signal = bool(_PASSIVE_RE.search(summary))

    active_hit = _active_hit_negation_aware(summary)
    if active_hit:
        return ScreenedETF(**base, passive_signal=passive_signal,
                           exclusion_reason=f"Actively managed (matched: '{active_hit}')")
    if _ACTIVE_NAME_RE.search(name):
        return ScreenedETF(**base, passive_signal=passive_signal,
                           exclusion_reason=f"Actively managed (fund name: '{name}')")

    if equity_only:
        why = _non_equity_reason(name, category, name_filter=name_filter)
        if why:
            return ScreenedETF(**base, passive_signal=passive_signal, exclusion_reason=why)
        if not include_international:
            # V3: domestic-only filter is category-based and INDEPENDENT of
            # name_filter (which only governs bond/leveraged name tokens).
            why = _non_domestic_reason(category)
            if why:
                return ScreenedETF(**base, passive_signal=passive_signal, exclusion_reason=why)

    if strict and not passive_signal:
        return ScreenedETF(**base, passive_signal=False,
                           exclusion_reason="strict mode: no affirmative index-tracking language found")

    return ScreenedETF(**base, passive=True, passive_signal=passive_signal)


def screen(universe: Iterable[str], *, equity_only: bool = True,
           strict: bool = False, name_filter: bool = True,
           include_international: bool = False) -> Tuple[List[ScreenedETF], List[ScreenedETF]]:
    """Apply ``classify`` to every ticker. Returns (kept, excluded)."""
    kept: List[ScreenedETF] = []
    excluded: List[ScreenedETF] = []
    for sym in universe:
        sym = sym.strip().upper()
        if not sym:
            continue
        r = classify(sym, equity_only=equity_only, strict=strict,
                     name_filter=name_filter, include_international=include_international)
        (kept if r.passive else excluded).append(r)
        logger.info("%s — %s%s", sym, "PASSIVE" if r.passive else "EXCLUDED",
                    f" ({r.exclusion_reason})" if r.exclusion_reason else "")
    return kept, excluded
