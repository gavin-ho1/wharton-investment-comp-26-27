"""Scoring + composite ranking.

V5 (2026-10-29):
  * 13 dimensions. The metric map in DIMENSION_METRICS is the single source
    of truth for what each dimension measures.
  * `compute_alpha_score`: the alpha metric is standardized cross-sectionally
    FIRST and then shrunk by its own significance, so it lands on the same
    scale as every other dimension. (V3 fed a raw clip(t,±3) x significance
    number into a composite whose other dimensions were percentile ranks
    spanning [-0.5,+0.5] — a 6x scale mismatch in the default percentile
    mode.) A fund with p = 1.0 scores exactly 0.
  * `rank_stability`: bootstrap selection frequency, the multiple-testing
    defence. Resamples the peer cross-section WITH replacement and dedupes
    per replicate, so the frequency cannot exceed 100%. The denominator is
    the number of replicates that SUCCEEDED, not the number requested.
  * `benjamini_hochberg`: adjusted p-values for the alpha test.
  * Coverage is still computed at the METRIC level, never imputed.

V3 redesign:
  * Don't cross-sectionally standardize the alpha dimension (the prior code did
    zscore → mean → zscore, undoing the significance-cap shrinkage). Alpha is
    treated as a fixed-scale number: alpha × -log10(p) × t-style scale. We
    zscore it once across the universe, but do NOT then re-standardize the
    dimension on top.
  * New "return" and "sharpe" dimensions carry directly observed return metrics,
    so the composite is less driven by the single noisy FF regression.
  * `value` uses beta_hml only (PE/PB were sparse and the mixed-basket average
    compared different funds).
  * `yield` uses ttm_yield only (div_growth_3y was sparse).
  * `momentum` uses beta_mom + momentum_12_1 + momentum_6, but 6m now also
    skips the latest month (consistent with 12-1).
  * Default scoring flips to percentile-rank below PERCENTILE_FALLBACK_THRESHOLD
    funds — z-scores with n=10 cap at ~2.85, so the clip was dead.
  * Coverage is computed at the METRIC level, not the dimension level: a fund
    that has 5 of 8 metrics gets 5/8, not 100% (because every fund has
    beta_mkt/beta_hml/beta_rmw/beta_mom).
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (ALPHA_SIGNIFICANCE_CAP, MIN_WEIGHT_COVERAGE, MIN_ZSCORE_OBS,
                    PERCENTILE_FALLBACK_THRESHOLD, ZSCORE_CLIP)
from factor_engine import significance_shrink

logger = logging.getLogger(__name__)

# Dimension -> [(metric_col, invert?, standardize_cross_section?)]
#  - invert=True : lower raw values = better (lower z is better → sign flipped)
#  - standardize_cross_section=False (V3, alpha only): do NOT zscore/percentile
#    the metric. The metric is treated as a FIXED-scale quantity and flows
#    directly into the dimension. This is the fix for the V2 bug where the
#    alpha-score significance cap was undone by cross-sectional standardization.
DIMENSION_METRICS: Dict[str, List[Tuple[str, bool, bool]]] = {
    "alpha": [
        # The alpha metric is computed by `compute_alpha_score` (below), not
        # read straight off a column: it needs the cross-sectional METHOD
        # (z-score vs percentile) to stay on the same scale as every other
        # dimension. The metric column name is kept for the composite's
        # metric-weight bookkeeping.
        ("alpha_score", False, False),
    ],
    "expected_return": [
        # Factor-implied FORWARD expected return (RF + alpha + Σβ·E[F]).
        # This is the only dimension that does not look backwards at
        # realized performance.
        ("expected_return_annual", False, True),
    ],
    "return": [
        # V5: `ann_return_excess` (the trailing return NET of market beta)
        # was implemented and measured — its information coefficient is
        # +0.014 against +0.099 for the raw trailing return. Subtracting
        # the market's contribution removes most of the signal, which says
        # the trailing return's edge is largely a market-exposure bet. The
        # raw measure is kept because it is what actually measured; the
        # excess version is still computed and exported.
        ("ann_return", False, True),
    ],
    "sharpe": [
        ("sharpe_ratio", False, True),
    ],
    "sortino": [
        # R10: Sortino was averaged inside the `sharpe` dimension, so the two
        # could never be weighted against each other. Split apart.
        ("sortino_ratio", False, True),
    ],
    "quality": [
        ("beta_rmw", False, True),           # profitability factor loading
        # ROE/ROA/margin/debt_to_equity are intentionally NOT here: missing
        # for >70% of ETFs. Keeping them would let NaN-fill average silently.
    ],
    "value": [
        ("beta_hml", False, True),           # value factor loading
        # PE/PB are intentionally NOT here: sparse and inverted, the average
        # across whichever-exist compared different baskets.
    ],
    "momentum": [
        ("beta_mom", False, True),
        ("momentum_12_1", False, True),
        ("momentum_6", False, True),
    ],
    "low_volatility": [
        # V5: the old triple (-ann_vol, -max_dd, -beta_mkt) collapsed to
        # nothing: ann_volatility measured IC +0.000 and max_drawdown
        # +0.004, because both are ~90% collinear with market beta.
        # IDIOSYNCRATIC volatility measured +0.156 (70% of periods
        # positive) and is the risk a diversified investor cannot
        # diversify away. It replaces all three.
        ("residual_volatility_ann", True, True),
    ],
    "yield": [
        ("ttm_yield", False, True),
        # div_growth_3y deliberately excluded: needs 4 full years of payments.
    ],
    "cost": [
        # V5: ALL-IN cost = fee + half the bid-ask spread + square-root-law
        # market impact for a $10k clip. A cheap but illiquid fund is not
        # cheap. The plain expense ratio is kept alongside it: the spread
        # and impact terms come from single bid/ask and volume snapshots
        # and are noisy, so averaging the two cost measures is more stable
        # than either alone. The fee is not double-counted in the sense
        # that matters — these are two VIEWS of the same cost, averaged,
        # not summed.
        ("expense_ratio", True, True),
        ("all_in_cost_bps", True, True),
    ],
    "tracking_quality": [
        # V5 / R1: implementation quality against a total-return reference
        # (same-index twin if one exists, otherwise the category peer mean).
        #   cash_position      — cash drag. The single strongest metric in
        #                        the whole model (IC +0.157, 74% of periods
        #                        positive): a fund holding cash in a rising
        #                        market lags badly.
        #   tracking_error_ann — how noisily the fund's return differs
        #                        from its reference (IC +0.074).
        # `tracking_diff_ann` measured IC -0.007 — no signal. That is
        # expected in hindsight: for a passive fund the tracking difference
        # IS approximately minus the expense ratio, so it duplicates the
        # cost dimension. It is still computed and exported.
        ("cash_position", True, True),
        ("tracking_error_ann", True, True),
    ],
    "index_quality": [
        # V5 / R4: quality of the INDEX being tracked. `r_squared_adj` — how
        # cleanly the index's returns are described by the factor model —
        # measured IC +0.154 (69% of periods positive): a coherent,
        # rules-based index is well described by the factor model, and a
        # coherent index is what you want to own.
        # `top10_weight` (breadth) measured -0.167, i.e. broad indexes did
        # WORSE than concentrated ones in this sample — a sector/size tilt
        # artefact rather than a quality signal — so it is exported as a
        # diagnostic but does not enter the dimension.
        ("r_squared_adj", False, True),
    ],
}

def _dim_metric_weights(dim: str) -> Dict[str, float]:
    metrics = DIMENSION_METRICS.get(dim, [])
    if not metrics:
        return {}
    n = len(metrics)
    return {row[0]: 1.0 / n for row in metrics}


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------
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
    """Standardize; NaN stays NaN. All-NaN / too-few-obs -> all NaN.

    Zero variance (constant column) -> 0 for everyone (zscore defaults to
    subtracting mean then dividing by sigma; we explicitly check sigma=0).
    """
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
    """Cross-sectional rank percentile (0..1). Average-rank ties. NaN-safe.

    With n=10 the rank spread is {0.05, 0.15, ..., 0.95} which is FAR more
    informative than the clipped z (max ~2.85). Used for small universes.
    """
    s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    clean = s.dropna()
    out = pd.Series(np.nan, index=s.index, dtype=float)
    n = len(clean)
    if n < min_obs:
        return out
    ranks = clean.rank(method="average", ascending=not invert)            # 1..n
    pct = (ranks - 1) / (n - 1) if n > 1 else ranks * 0.0 + 0.5
    pct = pct - 0.5                                                            # center on 0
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
    """The alpha metric score, on the SAME scale as every other dimension.

    V4 fix. V3 computed the alpha metric as ``clip(t-stat, ±3) ×
    significance`` and then fed that RAW number into the composite while
    every other dimension was on the method's scale. The two scales are not
    comparable: a z-score dimension spans roughly ±2, a percentile-rank
    dimension spans ±0.5, and the raw alpha metric spanned ±3. With the
    default universe (14 funds after screening) the model runs in PERCENTILE
    mode, so the alpha dimension was contributing a range up to 6x wider
    than a same-weighted percentile dimension.

    The fix keeps the significance shrink (a noisy alpha must not earn a
    full-size score) but applies it AFTER cross-sectional standardization,
    so the dimension lands on the method's scale:

        score = standardize(alpha) × min(cap, -log10(p)) / cap

    A fund with p = 1.0 scores 0 (no information -> no edge); a fund with
    p <= 0.001 scores its full standardized alpha.

    When ``alpha_blended_annualized`` is present it is preferred over
    ``alpha_gross_annualized`` (which is preferred over
    ``alpha_annualized``): the skill dimension should measure pre-fee
    tracking skill, with the fee charged once in the `cost` dimension, and
    the rolling-window blend (R8) is more stable than the single
    full-sample regression.

    Falls back to a pre-computed ``alpha_score`` column when the raw
    regression outputs are not present (e.g. unit tests that only supply
    the finished metric).
    """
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


# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------
def compute_dimension_score(df: pd.DataFrame, dimension: str, *,
                            restandardize: bool = True,
                            method: str = "zscore") -> pd.Series:
    """Mean of metric scores, optionally re-standardized once.

    V3 exception: metrics flagged with standardize_cross_section=False (alpha)
    are passed through raw. The alpha dimension is NEVER re-standardized —
    the shrinkage was the entire point of capping -log10(p).

    V4: the alpha metric is computed by `compute_alpha_score` so it sits on
    the method's scale (see the docstring there for the bug it fixes). If
    the raw regression outputs are absent we fall back to a pre-computed
    `alpha_score` column, which keeps the "constant stays constant"
    behaviour the V3 unit test pins.
    """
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
        return score                                                         # NO re-stdz
    if not restandardize:
        return score
    return _zscore(score) if method == "zscore" else _percentile_rank(score)


def compute_all_dimensions(df: pd.DataFrame, dimensions: List[str]) -> pd.DataFrame:
    method = _scoring_method(len(df))
    out = df.copy()
    for dim in dimensions:
        out[f"score_{dim}"] = compute_dimension_score(df, dim, method=method)
    return out


# ---------------------------------------------------------------------------
# Coverage at the METRIC level (not dimension level)
# ---------------------------------------------------------------------------
def composite_score(df: pd.DataFrame, weights: Dict[str, float], *,
                    min_coverage: float = MIN_WEIGHT_COVERAGE) -> Tuple[pd.Series, pd.Series]:
    """Per-row weighted average over the metrics this row actually has.

    `weights` is per-dimension. Per-metric weights are uniform within a
    dimension (see `_dim_metric_weights`). Coverage is the fraction of TOTAL
    metric weight present, so a fund missing PE/PB (V2 was silently imputed
    as average) gets a real coverage penalty.

    Returns (composite, metric_weight_coverage). Rows below `min_coverage` get NaN.
    """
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
                # Re-standardize the dimension once after metric aggregation.
                out[f"score_{dim}"] = _score_metric(out[f"score_{dim}"], invert=False, method=method)
    return out


def rank_stability(scored: pd.DataFrame, weights: Dict[str, float], *,
                    n_bootstraps: int = 500, top_n: int = 5,
                    seed: int = 17) -> pd.Series:
    """How often each fund lands in the top N across bootstrap resamples.

    Multiple-testing defence (R9). Picking the best of N noisy candidates
    inflates the winner's apparent quality: the top-ranked fund's score
    contains real information AND the luck of being the luckiest. The
    usual correction is a permutation or bootstrap over the selection
    itself.

    The bootstrap here resamples the PEER CROSS-SECTION with replacement
    and re-scores everything, so it answers: "if the universe had been a
    slightly different set of funds, would this fund still be near the
    top?" A fund whose rank survives that is a rank worth acting on. A
    fund that only wins when the peer group happens to include its
    friends is not.

    Returns a Series of selection frequencies in [0, 1] indexed by
    ticker. A value of 0.0 means the fund was never in the top N.
    """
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
        except Exception as exc:  # noqa: BLE001
            logger.debug("bootstrap replicate failed: %s", exc)
            continue
        valid = comp.dropna()
        if valid.empty:
            continue
        n_ok += 1
        # `set` matters: the bootstrap resamples WITH replacement, so the
        # same ticker can occupy several rows of the sample and be picked
        # more than once in a single replicate. Counting duplicates would
        # push the frequency above 1.0.
        chosen = {sample.loc[i, "ticker"] for i in
                  valid.nlargest(min(top_n, len(valid))).index}
        for tk in chosen:
            counts[tk] = counts.get(tk, 0) + 1
    # The frequency is over the replicates that actually produced a usable
    # ranking. Dividing by the REQUESTED number of replicates instead
    # would silently understate every fund's stability whenever a
    # replicate failed.
    if n_ok == 0:
        logger.warning("rank_stability: no bootstrap replicate produced a ranking")
        return pd.Series({t: 0.0 for t in counts}, dtype=float)
    return pd.Series({t: c / n_ok for t, c in counts.items()}, dtype=float)


def benjamini_hochberg(pvalues: pd.Series, *, alpha: float = 0.05) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values (R9).

    `pvalues` is a Series of raw p-values. Returns the BH-adjusted
    p-value for each, which controls the false discovery rate: the
    expected proportion of rejected nulls that are actually true.
    """
    p = pd.to_numeric(pvalues, errors="coerce")
    out = pd.Series(np.nan, index=p.index, dtype=float)
    valid = p.dropna()
    if len(valid) == 0:
        return out
    m = len(valid)
    order = valid.sort_values()
    adj = order * m / pd.RangeIndex(1, m + 1)
    # Enforce monotonicity from the largest p-value down.
    adj = adj[::-1].cummin()[::-1].clip(upper=1.0)
    out.loc[adj.index] = adj.values
    return out


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------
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
    # stash the method used so callers can label appropriately
    scored.attrs["scoring_method"] = method
    return scored.sort_values(["rank", "ticker"], na_position="last").reset_index(drop=True)
