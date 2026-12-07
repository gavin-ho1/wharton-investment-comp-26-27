"""Standardize factor scores and rank ETFs by the configured composite."""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (ALPHA_SIGNIFICANCE_CAP, MIN_WEIGHT_COVERAGE, MIN_ZSCORE_OBS,
                    PERCENTILE_FALLBACK_THRESHOLD, ZSCORE_CLIP)
from factor_engine import significance_shrink

logger = logging.getLogger(__name__)

DIMENSION_METRICS: Dict[str, List[Tuple[str, bool, bool]]] = {
    "alpha": [
        ("alpha_score", False, False),
    ],
    "expected_return": [
        # Factor-implied forward expected return (RF + alpha + Σβ·E[F]).
        # This is the only dimension that does not look backwards at
        # realized performance.
        ("expected_return_annual", False, True),
    ],
    "return": [
        # Retain raw trailing return: its measured forward IC exceeds the beta-adjusted
        # version.
        # Export the adjusted return as a diagnostic.
        ("ann_return", False, True),
    ],
    "sharpe": [
        ("sharpe_ratio", False, True),
    ],
    "sortino": [
        ("sortino_ratio", False, True),
    ],
    "quality": [
        ("beta_rmw", False, True),           # profitability factor loading
        # ROE/ROA/margin/debt_to_equity are intentionally not here: missing
        # for >70% of ETFs. Keeping them would let NaN-fill average silently.
    ],
    "value": [
        ("beta_hml", False, True),
        # PE/PB are intentionally not here: sparse and inverted, the average
        # across whichever-exist compared different baskets.
    ],
    "momentum": [
        ("beta_mom", False, True),
        ("momentum_12_1", False, True),
        ("momentum_6", False, True),
    ],
    "low_volatility": [
        # Use residual volatility to avoid counting market beta repeatedly across risk
        # metrics.
        ("residual_volatility_ann", True, True),
    ],
    "yield": [
        ("ttm_yield", False, True),
        # div_growth_3y deliberately excluded: needs 4 full years of payments.
    ],
    "cost": [
        # Combine fees, half-spread and estimated market impact.
        # Keep headline expense ratio alongside the noisier snapshot-based cost estimate.
        ("expense_ratio", True, True),
        ("all_in_cost_bps", True, True),
    ],
    "tracking_quality": [
        # Tracking measures use a same-index ETF or category peer reference; they are not
        # official index tracking statistics.
        ("cash_position", True, True),
        ("tracking_error_ann", True, True),
    ],
    "index_quality": [
        # Index-fit scores use adjusted R-squared; breadth remains a diversification
        # diagnostic.
        ("r_squared_adj", False, True),
    ],
}

def _dim_metric_weights(dim: str) -> Dict[str, float]:
    metrics = DIMENSION_METRICS.get(dim, [])
    if not metrics:
        return {}
    n = len(metrics)
    return {row[0]: 1.0 / n for row in metrics}


def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    """Validate (known dimensions, non-negative, positive total) and scale to sum 1."""
    if not weights:
        raise ValueError("weights must be non-empty")
    unknown = sorted(set(weights) - set(DIMENSION_METRICS))
    if unknown:
        raise ValueError(f"unknown weight dimension(s) {unknown}; valid: {sorted(DIMENSION_METRICS)}")
    if any(v < 0 for v in weights.values()):
        raise ValueError("weights must be non-negative")
    total = float(sum(weights.values()))
    if total <= 0:
        raise ValueError("weights must have a positive sum")
    return {k: float(v) / total for k, v in weights.items()}


def _zscore(series: pd.Series, *, invert: bool = False, clip: Optional[float] = ZSCORE_CLIP,
            min_obs: int = MIN_ZSCORE_OBS) -> pd.Series:
    """Standardize; NaN stays NaN. All-NaN / too-few-obs -> all NaN."""
    s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    clean = s.dropna()
    out = pd.Series(np.nan, index=s.index, dtype=float)
    if len(clean) < min_obs:
        return out
    mu, sigma = float(clean.mean()), float(clean.std(ddof=1))
    z = (clean - mu) / sigma if (sigma and np.isfinite(sigma) and sigma > 0) else clean * 0.0
    if invert:
        z = -z
    if clip is not None:
        z = z.clip(-clip, clip)
    out.loc[clean.index] = z
    return out


def _percentile_rank(series: pd.Series, *, invert: bool = False,
                     min_obs: int = MIN_ZSCORE_OBS) -> pd.Series:
    """Cross-sectional rank percentile (0..1). Average-rank ties. NaN-safe."""
    s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    clean = s.dropna()
    out = pd.Series(np.nan, index=s.index, dtype=float)
    n = len(clean)
    if n < min_obs:
        return out
    ranks = clean.rank(method="average", ascending=not invert)
    pct = (ranks - 1) / (n - 1) if n > 1 else ranks * 0.0 + 0.5
    pct = pct - 0.5
    out.loc[clean.index] = pct
    return out


def _score_metric(series: pd.Series, *, invert: bool, method: str) -> pd.Series:
    """Pick z-score or percentile-rank depending on universe size."""
    return _percentile_rank(series, invert=invert) if method == "percentile" \
        else _zscore(series, invert=invert)


def _scoring_method(n_funds: int) -> str:
    """`percentile` for small universes (z-scores with n=10 cap at ~2.85),
    `zscore` for larger ones."""
    return "percentile" if n_funds <= PERCENTILE_FALLBACK_THRESHOLD else "zscore"


def compute_alpha_score(df: pd.DataFrame, method: str = "zscore") -> pd.Series:
    """The alpha metric score, on the same scale as every other dimension."""
    value_col = ("alpha_blended_annualized" if "alpha_blended_annualized" in df.columns
                 else ("alpha_gross_annualized" if "alpha_gross_annualized" in df.columns
                       else "alpha_annualized"))
    if value_col in df.columns and "alpha_pvalue" in df.columns:
        base = _score_metric(df[value_col], invert=False, method=method)
        p = df["alpha_pvalue"]
        sig = p.apply(lambda x: significance_shrink(x, ALPHA_SIGNIFICANCE_CAP))
        return base * sig
    if "alpha_score" in df.columns:
        return df["alpha_score"].astype(float)
    return pd.Series(np.nan, index=df.index)


def compute_dimension_score(df: pd.DataFrame, dimension: str, *,
                            restandardize: bool = True,
                            method: str = "zscore") -> pd.Series:
    """Mean of metric scores, optionally re-standardized once."""
    metrics = DIMENSION_METRICS.get(dimension, [])
    if not metrics:
        return pd.Series(np.nan, index=df.index)
    if dimension == "alpha":
        return compute_alpha_score(df, method=method)
    cols = []
    for col, invert, stdz in metrics:
        if col in df.columns:
            cols.append(_score_metric(df[col], invert=invert, method=method) if stdz
                        else df[col].astype(float))
    if not cols:
        return pd.Series(np.nan, index=df.index)
    score = pd.concat(cols, axis=1).mean(axis=1, skipna=True)
    if dimension == "alpha":
        return score
    if not restandardize:
        return score
    return _zscore(score) if method == "zscore" else _percentile_rank(score)


def compute_all_dimensions(df: pd.DataFrame, dimensions: List[str]) -> pd.DataFrame:
    method = _scoring_method(len(df))
    out = df.copy()
    for dim in dimensions:
        out[f"score_{dim}"] = compute_dimension_score(df, dim, method=method)
    return out


def composite_score(df: pd.DataFrame, weights: Dict[str, float], *,
                    min_coverage: float = MIN_WEIGHT_COVERAGE) -> Tuple[pd.Series, pd.Series]:
    """Per-row weighted average over the metrics this row actually has."""
    w = normalize_weights(weights)
    metric_weights = {}
    for d, dw in w.items():
        for col, mw in _dim_metric_weights(d).items():
            metric_weights[(d, col)] = dw * mw
    total = sum(metric_weights.values())
    # Re-normalize so the totals sum to 1.0 (a fund with EVERYTHING available
    # has coverage = 1.0).
    metric_weights = {k: v / total for k, v in metric_weights.items()}

    cols = []
    for dim in w:
        for row in DIMENSION_METRICS[dim]:
            col = row[0]
            score_col = _metric_score_col(dim, col)
            if score_col in df.columns:
                cols.append((dim, col, score_col))
    if not cols:
        nan = pd.Series(np.nan, index=df.index)
        return nan, nan

    coverage = pd.Series(0.0, index=df.index)
    weighted = pd.Series(0.0, index=df.index)
    for dim, col, score_col in cols:
        avail = df[score_col].notna().astype(float)
        coverage += metric_weights[(dim, col)] * avail
        weighted += metric_weights[(dim, col)] * df[score_col].fillna(0.0)

    # Coverage in [0, 1]; sum to 1 across all metric weights (a fund missing
    # an unavailable metric on its dimension is renormalised, not dropped).
    comp = weighted / coverage.where(coverage > 0)
    comp = comp.where(coverage >= min_coverage)
    return comp, coverage


def _metric_score_col(dim: str, col: str) -> str:
    return f"score_{dim}__{col}"


def compute_all_metric_scores(df: pd.DataFrame, dimensions: List[str]) -> pd.DataFrame:
    method = _scoring_method(len(df))
    out = df.copy()
    for dim in dimensions:
        metrics = DIMENSION_METRICS.get(dim, [])
        if not metrics:
            continue
        if dim == "alpha":
            sc = compute_alpha_score(df, method=method)
            out[_metric_score_col(dim, metrics[0][0])] = sc
            out[f"score_{dim}"] = sc
            continue
        cols = []
        for col, invert, stdz in metrics:
            if col in df.columns:
                sc = (_score_metric(df[col], invert=invert, method=method)
                      if stdz else df[col].astype(float))
                out[_metric_score_col(dim, col)] = sc
                cols.append(sc)
        if cols:
            out[f"score_{dim}"] = pd.concat(cols, axis=1).mean(axis=1, skipna=True)
            if dim != "alpha":
                out[f"score_{dim}"] = _score_metric(out[f"score_{dim}"], invert=False, method=method)
    return out


def rank_stability(scored: pd.DataFrame, weights: Dict[str, float], *,
                    n_bootstraps: int = 500, top_n: int = 5,
                    seed: int = 17) -> pd.Series:
    """How often each fund lands in the top N across bootstrap resamples."""
    if scored is None or len(scored) < 3:
        return pd.Series(dtype=float)
    w = normalize_weights(weights)
    dims = list(w)
    rng = np.random.default_rng(seed)
    n = len(scored)
    counts: Dict[str, int] = {t: 0 for t in scored["ticker"]}
    n_ok = 0
    for _ in range(max(1, int(n_bootstraps))):
        idx = rng.integers(0, n, n)
        sample = scored.iloc[idx].reset_index(drop=True)
        try:
            s = compute_all_metric_scores(sample, dims)
            comp, _ = composite_score(s, w)
        except Exception as exc:
            logger.debug("bootstrap replicate failed: %s", exc)
            continue
        valid = comp.dropna()
        if valid.empty:
            continue
        n_ok += 1
        # The bootstrap samples with replacement, so a ticker can be picked more
        # than once per replicate; count it once.
        chosen = {sample.loc[i, "ticker"] for i in
                  valid.nlargest(min(top_n, len(valid))).index}
        for tk in chosen:
            counts[tk] = counts.get(tk, 0) + 1
    # Divide by the replicates that produced a ranking, not the number requested.
    if n_ok == 0:
        logger.warning("rank_stability: no bootstrap replicate produced a ranking")
        return pd.Series({t: 0.0 for t in counts}, dtype=float)
    return pd.Series({t: c / n_ok for t, c in counts.items()}, dtype=float)


def benjamini_hochberg(pvalues: pd.Series, *, alpha: float = 0.05) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values (R9)."""
    p = pd.to_numeric(pvalues, errors="coerce")
    out = pd.Series(np.nan, index=p.index, dtype=float)
    valid = p.dropna()
    if len(valid) == 0:
        return out
    m = len(valid)
    order = valid.sort_values()
    adj = order * m / pd.RangeIndex(1, m + 1)
    adj = adj[::-1].cummin()[::-1].clip(upper=1.0)
    out.loc[adj.index] = adj.values
    return out


def rank_etfs(df: pd.DataFrame, weights: Dict[str, float], *,
              dimensions: Optional[List[str]] = None) -> pd.DataFrame:
    """Score and rank. Output adds per-metric score_<dim>__<col>, the
    per-dimension score_<dim>, composite_score, metric_weight_coverage and
    rank (1 = best; NaN when not rankable)."""
    weights = normalize_weights(weights)
    dims = dimensions or list(weights)
    if len(df) < MIN_ZSCORE_OBS:
        logger.warning("Only %d funds: z-scores need >= %d, ranking will be empty",
                       len(df), MIN_ZSCORE_OBS)
    scored = compute_all_metric_scores(df, dims)
    method = _scoring_method(len(df))
    scored["composite_score"], scored["metric_weight_coverage"] = composite_score(scored, weights)
    scored["rank"] = scored["composite_score"].rank(ascending=False, method="min")
    scored.attrs["scoring_method"] = method
    return scored.sort_values(["rank", "ticker"], na_position="last").reset_index(drop=True)
