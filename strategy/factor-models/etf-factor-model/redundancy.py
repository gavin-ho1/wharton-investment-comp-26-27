"""Identify clone ETFs from return correlation and factor exposures."""
from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import REDUNDANCY_CORR_THRESHOLD, REDUNDANCY_MIN_OBS

logger = logging.getLogger(__name__)


def _monthly_returns(prices: pd.Series) -> pd.Series:
    if prices is None or prices.empty:
        return pd.Series(dtype=float)
    return prices.pct_change().dropna()


def correlation_matrix(price_map: Dict[str, pd.Series],
                       *, min_obs: int = REDUNDANCY_MIN_OBS) -> pd.DataFrame:
    """Pairwise correlation of monthly returns over the common history."""
    tickers = list(price_map)
    rets = {t: _monthly_returns(price_map[t]) for t in tickers}
    out = pd.DataFrame(np.nan, index=tickers, columns=tickers, dtype=float)
    for i, a in enumerate(tickers):
        for b in tickers[i:]:
            ra, rb = rets.get(a), rets.get(b)
            if ra is None or rb is None or ra.empty or rb.empty:
                continue
            joined = pd.concat([ra.rename("a"), rb.rename("b")], axis=1, join="inner").dropna()
            if len(joined) < min_obs:
                continue
            if a == b:
                out.loc[a, b] = out.loc[b, a] = 1.0
                continue
            sd_a, sd_b = joined["a"].std(ddof=1), joined["b"].std(ddof=1)
            if not np.isfinite(sd_a) or not np.isfinite(sd_b) or sd_a == 0 or sd_b == 0:
                continue
            c = float(joined["a"].corr(joined["b"]))
            if np.isfinite(c):
                out.loc[a, b] = out.loc[b, a] = c
    return out


def find_redundant(scored: pd.DataFrame, corr: pd.DataFrame, *,
                   threshold: float = REDUNDANCY_CORR_THRESHOLD
                   ) -> List[Tuple[str, str, float]]:
    """Return (dropped, kept, correlation) triples."""
    out: List[Tuple[str, str, float]] = []
    if scored is None or len(scored) == 0 or corr is None or corr.empty:
        return out
    if "rank" not in scored.columns:
        return out

    rank_map = scored.set_index("ticker")["rank"].to_dict()
    dropped: set = set()
    tickers = [t for t in corr.index if t in rank_map and pd.notna(rank_map[t])]
    tickers.sort(key=lambda t: (rank_map[t], t))
    for i, a in enumerate(tickers):
        if a in dropped:
            continue
        for b in tickers[i + 1:]:
            if b in dropped:
                continue
            c = corr.loc[a, b] if (a in corr.index and b in corr.columns) else np.nan
            if not np.isfinite(c) or c < threshold:
                continue
            dropped.add(b)
            out.append((b, a, float(c)))
    return out
