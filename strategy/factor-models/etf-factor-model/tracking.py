"""Tracking difference and tracking error, measured against a reference.

**Why peer-relative.** R1 asked for tracking difference and tracking error
against the fund's stated benchmark index. yfinance does not expose
benchmark index series for ETFs, and pulling them by hand from index
providers is a large, brittle, per-fund maintenance burden. There is also a
trap: index price series like ``^GSPC`` are PRICE-ONLY, while ETF returns
are TOTAL RETURN. Comparing the two produces a spurious tracking
difference of roughly the dividend yield (~1.3%/yr) — a number that looks
like a finding and is entirely an artefact.

So this module measures the fund against a **total-return reference built
from other ETFs**, which is both computable and more directly useful:

1. If another fund in the universe correlates ≥ ``SAME_INDEX_CORR`` with
   this one, it is almost certainly tracking the same index, and it
   becomes the reference. SPY / IVV / VOO / SCHB resolve to each other;
   the tracking difference between them is pure implementation quality
   (fees, cash drag, sampling error) with the index risk differenced out.
2. Otherwise the reference is the **equal-weighted mean of the fund's
   Morningstar-category peers**. For a category whose funds track the same
   index this is a close proxy for the index total return.
3. Otherwise there is no reference and the metric is NaN — the coverage
   mechanism in ``selector.composite_score`` handles that, rather than the
   metric being silently imputed.

**What the numbers mean.**

    tracking difference = mean(fund return - reference return) x 12
                         -> negative means the fund lags its peers
    tracking error     = std(fund return - reference return) x sqrt(12)
                         -> how noisy the gap is; high means the fund does
                            not behave like the thing it claims to track

A fund with TD -0.05% and TE 1.2% is *worse* than one with TD -0.06% and
TE 0.05%, even though the first has the better-looking average. Both
numbers are needed; the model scores them separately.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Correlation at or above which two funds are treated as tracking the same
# index. Below this, "same index" is not a safe assumption.
SAME_INDEX_CORR: float = 0.98

# Minimum overlapping months for a tracking estimate.
MIN_TRACKING_OBS: int = 24


def _monthly_returns(prices: pd.Series) -> pd.Series:
    if prices is None or prices.empty:
        return pd.Series(dtype=float)
    return prices.pct_change().dropna()


def find_benchmark_references(categories: Dict[str, str],
                              corr: pd.DataFrame,
                              *, same_index_corr: float = SAME_INDEX_CORR
                              ) -> Dict[str, Tuple[str, str]]:
    """Pick a reference fund for each fund.

    Returns ``{ticker: (reference_ticker, kind)}`` where kind is
    ``"same_index"`` or ``"category_peer"``. Funds with neither get
    ``"none"`` as the kind.
    """
    refs: Dict[str, Tuple[str, str]] = {}
    if not corr is None and len(corr):
        for t in corr.index:
            best, best_c = None, float("nan")
            for other in corr.columns:
                if other == t:
                    continue
                c = corr.loc[t, other]
                if not np.isfinite(c):
                    continue
                if best_c != best_c or c > best_c:      # NaN-safe max
                    best, best_c = other, float(c)
            if best is not None and np.isfinite(best_c) and best_c >= same_index_corr:
                refs[t] = (best, "same_index")
                continue
    for t, cat in categories.items():
        if t in refs:
            continue
        peers = [p for p, c in categories.items()
                 if p != t and c == cat and c]
        if peers:
            refs[t] = (peers[0], "category_peer")
        else:
            refs[t] = ("", "none")
    return refs


def category_peer_returns(price_map: Dict[str, pd.Series],
                          categories: Dict[str, str]) -> Dict[str, pd.Series]:
    """Equal-weighted monthly return of each fund's category peers.

    The peer mean is computed month by month over whichever peers have
    data for that month, so a fund that launched late does not poison the
    reference for its peers.
    """
    rets = {t: _monthly_returns(p) for t, p in price_map.items()}
    out: Dict[str, pd.Series] = {}
    by_cat: Dict[str, List[str]] = {}
    for t, c in categories.items():
        by_cat.setdefault(c or "", []).append(t)
    for t, c in categories.items():
        peers = [p for p in by_cat.get(c or "", []) if p != t]
        frames = [rets[p].rename(p) for p in peers if p in rets and not rets[p].empty]
        if not frames:
            out[t] = pd.Series(dtype=float)
            continue
        joined = pd.concat(frames, axis=1)
        out[t] = joined.mean(axis=1, skipna=True)
    return out


def compute_tracking_from_returns(rets: pd.DataFrame,
                                 categories: Dict[str, str],
                                 refs: Dict[str, Tuple[str, str]],
                                 *, min_obs: int = MIN_TRACKING_OBS) -> pd.DataFrame:
    """Tracking difference / tracking error from a returns matrix.

    ``rets`` is funds x months. Split out from `compute_tracking_metrics`
    so the walk-forward harness can compute the SAME metric on a trailing
    window at every rebalance date.
    """
    tickers = [t for t in rets.columns if t in categories]
    if not tickers:
        return pd.DataFrame(columns=["tracking_ref", "tracking_ref_kind",
                                     "tracking_diff_ann", "tracking_error_ann",
                                     "tracking_n_obs"])
    by_cat: Dict[str, List[str]] = {}
    for t in tickers:
        by_cat.setdefault(categories.get(t) or "", []).append(t)

    rows = []
    for t in tickers:
        ref_t, kind = refs.get(t, ("", "none"))
        r = rets[t].dropna()
        if kind == "same_index" and ref_t in rets.columns:
            ref = rets[ref_t]
        elif kind == "category_peer":
            peers = [p for p in by_cat.get(categories.get(t) or "", []) if p != t]
            if peers:
                ref = rets[peers].mean(axis=1, skipna=True)
            else:
                ref = pd.Series(dtype=float)
        else:
            ref = pd.Series(dtype=float)
        if r.empty or ref.empty:
            rows.append({"ticker": t, "tracking_ref": ref_t,
                         "tracking_ref_kind": kind, "tracking_diff_ann": np.nan,
                         "tracking_error_ann": np.nan, "tracking_n_obs": 0})
            continue
        joined = pd.concat([r.rename("f"), ref.rename("r")], axis=1,
                           join="inner").dropna()
        if len(joined) < min_obs:
            rows.append({"ticker": t, "tracking_ref": ref_t,
                         "tracking_ref_kind": kind, "tracking_diff_ann": np.nan,
                         "tracking_error_ann": np.nan,
                         "tracking_n_obs": len(joined)})
            continue
        diff = joined["f"] - joined["r"]
        rows.append({
            "ticker": t, "tracking_ref": ref_t, "tracking_ref_kind": kind,
            "tracking_diff_ann": float(diff.mean() * 12.0),
            "tracking_error_ann": float(diff.std(ddof=1) * np.sqrt(12.0)),
            "tracking_n_obs": int(len(joined)),
        })
    return pd.DataFrame(rows).set_index("ticker") if rows else pd.DataFrame()


def compute_tracking_metrics(price_map: Dict[str, pd.Series],
                              categories: Dict[str, str],
                              corr: Optional[pd.DataFrame] = None,
                              *, min_obs: int = MIN_TRACKING_OBS
                              ) -> pd.DataFrame:
    """Tracking difference / tracking error for every fund.

    Returns a DataFrame indexed by ticker with columns
    ``tracking_ref``, ``tracking_ref_kind``, ``tracking_diff_ann``,
    ``tracking_error_ann`` and ``tracking_n_obs``.
    """
    tickers = [t for t in price_map if price_map[t] is not None]
    if not tickers:
        return pd.DataFrame(columns=["tracking_ref", "tracking_ref_kind",
                                     "tracking_diff_ann", "tracking_error_ann",
                                     "tracking_n_obs"])
    refs = find_benchmark_references(categories, corr if corr is not None
                                     else pd.DataFrame())
    rets: Dict[str, pd.Series] = {}
    for t in tickers:
        r = _monthly_returns(price_map[t])
        if len(r):
            rets[t] = r
    if not rets:
        return pd.DataFrame(columns=["tracking_ref", "tracking_ref_kind",
                                     "tracking_diff_ann", "tracking_error_ann",
                                     "tracking_n_obs"])
    out = compute_tracking_from_returns(pd.DataFrame(rets), categories, refs,
                                        min_obs=min_obs)
    return out
