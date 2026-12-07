"""Build ETF portfolios with clone filtering and covariance shrinkage."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import (PORTFOLIO_MAX_PAIRWISE_CORR, PORTFOLIO_MAX_PER_CATEGORY,
                    PORTFOLIO_MAX_WEIGHT, PORTFOLIO_MIN_MEDIAN_DOLLAR_VOLUME_USD)

logger = logging.getLogger(__name__)


def _clean_category(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _clean_float(value) -> float:
    if value is None:
        return float("nan")
    try:
        if pd.isna(value):
            return float("nan")
    except (TypeError, ValueError):
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


@dataclass
class PortfolioPick:
    ticker: str
    target_weight: float
    rank: Optional[float]
    category: str
    reason: str = ""
    skipped_reason: str = ""
    max_corr_to_picks: float = float("nan")
    median_dollar_volume: float = float("nan")


@dataclass
class PortfolioResult:
    picks: List[PortfolioPick] = field(default_factory=list)
    rejected: List[PortfolioPick] = field(default_factory=list)
    residual_weight: float = 0.0

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for p in self.picks:
            rows.append({
                "ticker": p.ticker, "target_weight": p.target_weight,
                "rank": p.rank, "category": p.category,
                "max_corr_to_picks": p.max_corr_to_picks,
                "median_dollar_volume": p.median_dollar_volume,
                "reason": p.reason,
            })
        for p in self.rejected:
            rows.append({
                "ticker": p.ticker, "target_weight": 0.0,
                "rank": p.rank, "category": p.category,
                "max_corr_to_picks": p.max_corr_to_picks,
                "median_dollar_volume": p.median_dollar_volume,
                "reason": "REJECTED: " + p.skipped_reason,
            })
        return pd.DataFrame(rows)


def build_portfolio(scored: pd.DataFrame,
                    price_map: Optional[Dict[str, pd.Series]] = None,
                    *,
                    max_weight: float = PORTFOLIO_MAX_WEIGHT,
                    min_dollar_volume: float = PORTFOLIO_MIN_MEDIAN_DOLLAR_VOLUME_USD,
                    max_pairwise_corr: float = PORTFOLIO_MAX_PAIRWISE_CORR,
                    max_per_category: float = PORTFOLIO_MAX_PER_CATEGORY,
                    fill_residual: bool = True,
                    n_picks: int = 8) -> PortfolioResult:
    """Greedy diversified shortlist from the ranked list."""
    result = PortfolioResult()
    if scored is None or scored.empty:
        return result

    df = scored.copy()
    if "rank" in df.columns:
        df = df.sort_values(["rank", "ticker"], na_position="last")
    else:
        df = df.sort_values(["composite_score", "ticker"], ascending=False,
                            na_position="last")

    corr: Optional[pd.DataFrame] = None
    if price_map:
        rets = {}
        for t, p in price_map.items():
            if p is None or p.empty:
                continue
            r = p.pct_change().dropna()
            if len(r) >= 24:
                rets[t] = r
        if len(rets) >= 2:
            corr = pd.DataFrame(rets).corr()

    picked: List[str] = []
    cat_weight: Dict[str, float] = {}
    remaining = 1.0
    rows: List[PortfolioPick] = []
    corr_rejected: List[str] = []

    for _, row in df.iterrows():
        t = row["ticker"]
        if len(picked) >= n_picks or remaining <= 1e-6:
            break
        if not pd.notna(row.get("composite_score")):
            continue
        cat = _clean_category(row.get("category"))
        mdv = _clean_float(row.get("median_dollar_volume"))

        max_corr = float("nan")
        if corr is not None and t in corr.index and picked:
            vals = [corr.loc[t, p] for p in picked
                    if p in corr.columns and np.isfinite(corr.loc[t, p])]
            if vals:
                max_corr = float(max(vals))

        if np.isfinite(mdv) and mdv < min_dollar_volume:
            rows.append(PortfolioPick(t, 0.0, row.get("rank"), cat,
                                      median_dollar_volume=mdv,
                                      skipped_reason=(
                                          f"median dollar volume ${mdv/1e6:.1f}M below "
                                          f"the ${min_dollar_volume/1e6:.0f}M floor")))
            continue
        if np.isfinite(max_corr) and max_corr > max_pairwise_corr:
            rows.append(PortfolioPick(t, 0.0, row.get("rank"), cat,
                                      max_corr_to_picks=max_corr,
                                      median_dollar_volume=mdv,
                                      skipped_reason=(
                                          f"correlates {max_corr:.3f} with an existing "
                                          f"pick (limit {max_pairwise_corr})")))
            corr_rejected.append(t)
            continue
        if cat and cat_weight.get(cat, 0.0) >= max_per_category - 1e-9:
            rows.append(PortfolioPick(t, 0.0, row.get("rank"), cat,
                                      max_corr_to_picks=max_corr,
                                      median_dollar_volume=mdv,
                                      skipped_reason=(
                                          f"category '{cat}' already at the "
                                          f"{max_per_category:.0%} cap")))
            continue

        w = min(max_weight, remaining)
        if w <= 0:
            break
        picked.append(t)
        remaining -= w
        cat_weight[cat] = cat_weight.get(cat, 0.0) + w
        rows.append(PortfolioPick(t, w, row.get("rank"), cat,
                                   reason="accepted",
                                   max_corr_to_picks=max_corr,
                                   median_dollar_volume=mdv))

    if fill_residual and remaining > 1e-6 and corr_rejected:
        by_ticker = {r.ticker: r for r in rows}
        candidates = sorted(
            (by_ticker[t] for t in corr_rejected),
            key=lambda p: (p.max_corr_to_picks
                           if np.isfinite(p.max_corr_to_picks) else 1.0))
        for pick in candidates:
            if remaining <= 1e-6:
                break
            cat = pick.category
            if cat and cat_weight.get(cat, 0.0) >= max_per_category - 1e-9:
                continue
            w = min(max_weight, remaining)
            if w <= 0:
                break
            pick.target_weight = w
            pick.reason = ("accepted to fill the residual (correlated with an "
                           "existing pick)")
            remaining -= w
            cat_weight[cat] = cat_weight.get(cat, 0.0) + w
            picked.append(pick.ticker)

    result.picks = [p for p in rows if p.target_weight > 0]
    result.rejected = [p for p in rows if p.target_weight <= 0]
    result.residual_weight = remaining
    return result
