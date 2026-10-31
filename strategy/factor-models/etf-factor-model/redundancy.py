"""Redundancy ("clone fund") detection.

V4 addition.

SPY, IVV, VOO and SCHB all track the S&P 500. Their monthly returns
correlate at ~0.999, their factor betas are identical to two decimals, and
their expense ratios differ by a few basis points. A ranked screen that
returns four of them in the top six is not telling the user anything useful
about relative attractiveness — it is telling them the S&P 500 has been a
good index for five years.

This module finds funds that are statistically indistinguishable from a
better-ranked fund and flags the lower-ranked one as redundant. It is a
*filter*, not a re-weighting: the ranking itself is untouched, and a
redundant fund is reported with the fund it duplicates and the correlation
that triggered the flag.

Threshold rationale: the default is 0.99 (see
``config.REDUNDANCY_CORR_THRESHOLD``), not the 0.95 an earlier draft of
this docstring quoted. At 0.95 the filter also caught QUAL (0.975 vs SPY)
and IUSG (0.956) — genuinely different exposures that merely share the
market's risk profile. At 0.99 the only pairs caught are the genuine
clones: SPY/IVV/VOO (1.000) and SCHB/VTI (0.996).

Note on what the filter DOES: `find_redundant` only reports the
duplicate pairs. The caller (`main.run_pipeline`) is what un-ranks the
lower-ranked member by blanking its composite score, so the fund is
reported with the fund it duplicates and the correlation that triggered
the flag.
"""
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
    """Pairwise correlation of monthly returns over the common history.

    Each pair is computed over ITS OWN overlapping months (not a global
    intersection) so that a fund with a shorter history is still comparable
    with the peers it does overlap with. Pairs with fewer than ``min_obs``
    overlapping months get NaN and are never flagged.
    """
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
    """Return (dropped, kept, correlation) triples.

    `scored` must carry a `rank` column (1 = best). For each pair above the
    correlation threshold, the WORSE-ranked fund is the one flagged; the
    better-ranked fund is the "kept" one. A fund is only dropped once (the
    first, best-ranked peer it duplicates).
    """
    out: List[Tuple[str, str, float]] = []
    if scored is None or len(scored) == 0 or corr is None or corr.empty:
        return out
    if "rank" not in scored.columns:
        return out

    rank_map = scored.set_index("ticker")["rank"].to_dict()
    dropped: set = set()
    tickers = [t for t in corr.index if t in rank_map and pd.notna(rank_map[t])]
    # Iterate best-ranked first so the "kept" peer is always the strongest.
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
