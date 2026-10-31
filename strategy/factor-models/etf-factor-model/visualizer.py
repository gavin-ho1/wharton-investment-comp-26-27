"""Reporting & visualizations for the ranked ETF universe.

V5 additions — the summary table now also exports:
  * expense ratio, net expense ratio and all-in cost (bps)
  * cash position, tracking difference / error and the reference fund
  * rank stability (bootstrap selection frequency) and the BH-adjusted
    alpha p-value
  * the redundant-fund link (`redundant_with`)
  * `alpha_score` (fixed-scale diagnostic) AND `alpha_score_xsec` (the
    cross-sectionally standardized score the composite consumes) — two
    different numbers that used to share one column name.

V3 changes:
  * Summary table now exports: alpha_score, n_obs, period, earnings_yield,
    momentum_12_1, momentum_6, div_growth_3y, missing_fields, and the
    factors_unreliable flag. V2 dropped most of these silently.
  * "Ann. Return" displays as geometric CAGR; "Ann. Return (arith)" column
    added so Sharpe × vol can be reconciled.
  * Quality renamed to "Profitability Exposure" because the inputs are the
    RMW factor loading (ROE/ROA/margin are NaN for most ETFs).
  * FF-α label changed from "FF α (Laggard)" to "FF α (Abnormal Return)" —
    "Laggard" suggested the dimension only punishes underperformers, but
    positive alpha is rewarded by the same scaling.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import List, Optional

import matplotlib
import matplotlib.ticker  # noqa: F401

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import RADAR_DIMENSIONS, TOP_N_FOR_PLOTS  # noqa: E402

logger = logging.getLogger(__name__)

DIM_LABEL_MAP = {
    "alpha": "FF α (Implementation)",
    "expected_return": "Expected Return (fwd)",
    "cost": "Low All-In Cost",
    "tracking_quality": "Tracking Quality",
    "index_quality": "Index Quality",
    "return": "Return",
    "sharpe": "Sharpe",
    "sortino": "Sortino",
    "quality": "Profitability Exposure",
    "value": "Value",
    "momentum": "Momentum",
    "low_volatility": "Low Volatility",
    "yield": "Yield",
}

_RENAME = {
    "ticker": "Ticker",
    "name": "Fund Name",
    "ann_return": "CAGR",
    "ann_return_arithmetic": "Ann. Return (arith)",
    "ann_volatility": "Ann. Vol",
    "sharpe_ratio": "Sharpe",
    "sortino_ratio": "Sortino",
    "max_drawdown": "Max DD",
    "ttm_yield": "Div Yield",
    "earnings_yield": "Earnings Yield",
    "book_to_price": "Book/Price",
    "pe_ratio": "P/E",
    "pb_ratio": "P/B",
    "aum_usd_m": "AUM ($B)",
    "alpha_annualized": "FF α",
    "alpha_gross_annualized": "FF α (gross)",
    "alpha_pvalue": "α p-val",
    "alpha_score": "α Score (conf-weighted)",
    "alpha_score_xsec": "α Score (x-sec)",
    "expected_return_annual": "Exp. Return (fwd)",
    "expense_ratio": "Expense Ratio",
    "net_expense_ratio": "Net Expense Ratio",
    "residual_volatility_ann": "Resid Vol",
    "all_in_cost_bps": "All-In Cost (bps)",
    "spread_bps": "Spread (bps)",
    "impact_bps": "Impact (bps)",
    "median_dollar_volume": "Med $ Vol",
    "premium_to_nav": "Prem/Disc NAV",
    "cash_position": "Cash Pos",
    "top10_weight": "Top-10 Wt",
    "ann_return_excess": "CAGR ex-Mkt",
    "tracking_diff_ann": "Track Diff",
    "tracking_error_ann": "Track Err",
    "tracking_ref": "Track Ref",
    "tracking_ref_kind": "Track Ref Kind",
    "alpha_blended_annualized": "FF α (blended)",
    "rolling_alpha_annualized": "FF α (rolling)",
    "rolling_alpha_t": "Roll α t",
    "rolling_alpha_consistency": "Roll α Consist",
    "alpha_se_annualized": "α SE",
    "alpha_pvalue_bh": "α p (BH)",
    "rank_stability": "Rank Stability",
    "category": "Category",
    "fund_family": "Fund Family",
    "r_squared_adj": "Adj R²",
    "beta_mkt": "β-Mkt",
    "beta_smb": "β-SMB",
    "beta_hml": "β-HML",
    "beta_rmw": "β-RMW",
    "beta_cma": "β-CMA",
    "beta_mom": "β-Mom",
    "n_obs": "n_obs",
    "period": "Period",
    "factors_unreliable": "FF Unreliable",
    "momentum_12_1": "Mom 12-1",
    "momentum_6": "Mom 6-1",
    "div_growth_3y": "Div Growth 3y",
    "missing_fields": "Missing Fields",
    "composite_score": "Composite Score",
    "metric_weight_coverage": "Coverage",
    "redundant_with": "Redundant With",
    "rank": "Rank",
}


def _coalesce_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse `col_x` / `col_y` pairs produced by a merge into one `col`.

    A column can legitimately live on more than one of the merged frames
    (e.g. `alpha_score` is computed on the scoring frame but is also
    derived on the factor-results frame). pandas suffixes both, which
    would show up as `alpha_score_x` / `alpha_score_y` in the output.
    The later merge (the scored frame) wins where it has a value.
    """
    out = df.copy()
    for col in list(out.columns):
        if not col.endswith("_x"):
            continue
        base = col[:-2]
        other = base + "_y"
        if other not in out.columns:
            continue
        left, right = out[col], out[other]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            out[base] = left.where(left.notna(), right)
        else:
            out[base] = left.where(left.notna(), right)
        out = out.drop(columns=[col, other])
    return out


def build_summary_table(fundamentals: pd.DataFrame, factor_results: pd.DataFrame,
                        scored: pd.DataFrame) -> pd.DataFrame:
    """Merge per-ETF signals into one numeric table sorted by rank.

    V3 exports alpha_score + n_obs + period + earnings_yield + momentum_12_1
    + momentum_6 + div_growth_3y + missing_fields + factors_unreliable so the
    CSV is self-explanatory without the JSON intermediate file.
    """
    fund_cols = ["ticker", "name", "ann_return", "ann_return_arithmetic",
                 "ann_return_excess", "ann_volatility", "sharpe_ratio",
                 "sortino_ratio", "max_drawdown", "ttm_yield", "earnings_yield",
                 "book_to_price", "pe_ratio", "pb_ratio", "aum_usd_m",
                 "expense_ratio", "net_expense_ratio", "all_in_cost_bps",
                 "spread_bps", "impact_bps", "median_dollar_volume",
                 "premium_to_nav", "cash_position", "top10_weight",
                 "category", "fund_family",
                 "momentum_12_1", "momentum_6", "div_growth_3y", "missing_fields"]
    # Columns that live on the FACTOR RESULTS frame.
    fac_cols = ["ticker", "alpha_annualized", "alpha_pvalue",
                "alpha_se_annualized", "alpha_score",
                "n_obs", "period", "factors_unreliable",
                "r_squared_adj", "beta_mkt", "beta_smb", "beta_hml",
                "beta_rmw", "beta_cma", "beta_mom", "residual_volatility_ann"]
    # Columns computed on the SCORED frame (the merged scoring input).
    # These must be listed explicitly: `pick` silently DROPS any column
    # that is not present in the frame it is picking from, so a column
    # that lives on `scored` but is only listed under fac_cols would
    # vanish from the summary without warning.
    scored_extra = [
        "composite_score", "metric_weight_coverage", "rank", "redundant_with",
        "alpha_score", "alpha_score_xsec", "alpha_gross_annualized", "alpha_blended_annualized",
        "rolling_alpha_annualized", "rolling_alpha_t", "rolling_alpha_consistency",
        "alpha_pvalue_bh", "alpha_significant_bh",
        "tracking_diff_ann", "tracking_error_ann", "tracking_ref",
        "tracking_ref_kind", "rank_stability", "expected_return_annual",
    ]
    score_cols = ["ticker"] + [c for c in scored.columns
                               if c.startswith("score_") or c in scored_extra]

    def pick(df, cols):
        return df[[c for c in cols if c in df.columns]].drop_duplicates("ticker")

    merged = pick(fundamentals, fund_cols)
    if len(factor_results) and "ticker" in factor_results.columns:
        merged = merged.merge(pick(factor_results, fac_cols), on="ticker", how="left")
    merged = merged.merge(pick(scored, score_cols), on="ticker", how="left")
    merged = _coalesce_duplicate_columns(merged)
    if "aum_usd_m" in merged.columns:
        merged["aum_usd_m"] = merged["aum_usd_m"] / 1000.0
    merged = merged.sort_values(["rank", "ticker"], na_position="last").reset_index(drop=True)

    rename_map = dict(_RENAME)
    # V4: the dimension labels said "z" even when the model was running in
    # percentile mode (n <= 15), which is the DEFAULT for a small universe.
    # A percentile rank is not a z-score; label it honestly.
    prefix = "pct" if scored.attrs.get("scoring_method") == "percentile" else "z"
    for d in DIM_LABEL_MAP:
        rename_map[f"score_{d}"] = f"{prefix} {DIM_LABEL_MAP[d]}"
    return merged.rename(columns=rename_map)


def format_summary(summary: pd.DataFrame) -> pd.DataFrame:
    d = summary.copy()

    def fmt(cols, f):
        for c in cols:
            if c in d.columns:
                d[c] = d[c].map(lambda v: "" if pd.isna(v) else f(v))

    pct1 = lambda v: f"{v * 100:+.2f}%"
    pct2 = lambda v: f"{v * 100:.1f}%"
    f2   = lambda v: f"{v:.2f}"

    fmt(["CAGR", "Ann. Return (arith)", "FF α", "FF α (gross)", "FF α (blended)",
         "FF α (rolling)", "Exp. Return (fwd)", "CAGR ex-Mkt"], pct1)
    fmt(["Ann. Vol", "Max DD", "Div Yield", "Earnings Yield", "Book/Price", "Coverage",
         "Resid Vol", "Track Diff", "Track Err", "Prem/Disc NAV", "Cash Pos",
         "Top-10 Wt", "Roll α Consist"], pct2)
    fmt(["Expense Ratio", "Net Expense Ratio"], lambda v: f"{v * 100:.3f}%")
    fmt(["All-In Cost (bps)", "Spread (bps)", "Impact (bps)"], lambda v: f"{v:.1f}")
    fmt(["Med $ Vol"], lambda v: f"${v/1e6:,.0f}M")
    fmt(["Rank Stability"], lambda v: f"{v:.0%}")
    fmt(["Mom 12-1", "Mom 6-1", "Div Growth 3y"], pct2)
    fmt(["Sharpe", "Sortino", "Adj R²", "α p-val", "α p (BH)", "Composite Score",
         "β-Mkt", "β-SMB", "β-HML", "β-RMW", "β-CMA", "β-Mom",
         "Roll α t", "α SE", "α Score (conf-weighted)", "α Score (x-sec)"]
        + [c for c in d.columns if c.startswith("z ") or c.startswith("pct ")], f2)
    fmt(["P/E", "P/B"], lambda v: f"{v:.1f}")
    fmt(["AUM ($B)"], lambda v: f"${v:,.1f}B")
    fmt(["Rank"], lambda v: f"{int(v)}")
    fmt(["n_obs"], lambda v: f"{int(v)}")
    fmt(["FF Unreliable"], lambda v: "YES" if bool(v) else "")
    return d


def print_summary(summary: pd.DataFrame) -> None:
    disp = format_summary(summary)
    try:
        from tabulate import tabulate
        print(tabulate(disp, headers="keys", tablefmt="psql", showindex=False))
    except ImportError:
        with pd.option_context("display.max_columns", None, "display.width", 240,
                               "display.max_colwidth", 28):
            print(disp.to_string(index=False))


def write_excluded_csv(excluded: List, output_path: Path) -> None:
    """Write every excluded ticker + reason to CSV."""
    if not excluded:
        # Still write a header so downstream tools see the file exists.
        pd.DataFrame(columns=["ticker", "name", "exclusion_reason"]).to_csv(output_path, index=False)
        return
    rows = [{"ticker": r.ticker, "name": r.name, "exclusion_reason": r.exclusion_reason}
            for r in excluded]
    pd.DataFrame(rows).to_csv(output_path, index=False)


# ---------------------------------------------------------------------------
# Radar
# ---------------------------------------------------------------------------
def plot_factor_radar(scored: pd.DataFrame, *, dimensions: Optional[List[str]] = None,
                      top_n: int = TOP_N_FOR_PLOTS, output_path: Optional[Path] = None,
                      title: str = "Factor Scores — Top Ranked Passive ETFs") -> Path:
    """Polar radar of the top-N ranked ETFs across the configured dimensions.

    The radar uses a "diverging axis" trick (matplotlib polar can't have
    negative radii): we SHIFT every score by +MAX so the natural origin
    (raw 0) becomes radius MAX, and ticks read naturally as -3 ... 0 ... +3
    for z-scores or -50% ... 0 ... +50% for percentile ranks. The first
    dimension is placed at the top (12 o'clock) and axes proceed clockwise.

    Reads ``scored.attrs['scoring_method']`` (set by `rank_etfs`) to pick
    the right axis range — V3 flipped between z-score (`n_funds >= 15`) and
    percentile rank (`n_funds < 15`), and the V2 radar didn't notice.
    """
    dims = [d for d in (dimensions or RADAR_DIMENSIONS) if f"score_{d}" in scored.columns]
    if not dims:
        raise ValueError("No scoring columns found in the ranked DataFrame")
    df = scored[scored["rank"].notna()].sort_values("rank").head(top_n)
    if df.empty:
        raise ValueError("No ranked ETFs to plot")

    method = scored.attrs.get("scoring_method", "zscore")
    if method == "percentile":
        MAX, clip, tick_specs, score_label = 0.5, 0.5, [
            (0.000, "-50%"), (0.167, "-33%"), (0.333, "-17%"),
            (0.500, "0"), (0.667, "+17%"), (0.833, "+33%"), (1.000, "+50%"),
        ], "percentile rank"
    else:
        MAX, clip, tick_specs, score_label = 3.0, 3.0, [
            (0.0, "-3σ"), (1.0, "-2σ"), (2.0, "-1σ"),
            (3.0, "0"), (4.0, "+1σ"), (5.0, "+2σ"), (6.0, "+3σ"),
        ], "z-score"

    n = len(dims)
    angles = np.linspace(0, 2 * math.pi, n, endpoint=False)
    closed = np.append(angles, angles[0])

    fig, ax = plt.subplots(figsize=(11, 11), subplot_kw=dict(polar=True))
    ax.set_theta_offset(math.pi / 2)          # first axis at 12 o'clock
    ax.set_theta_direction(-1)                 # clockwise
    cmap = plt.get_cmap("tab10")
    for i, (_, row) in enumerate(df.iterrows()):
        vals = [float(row[f"score_{d}"]) if not pd.isna(row[f"score_{d}"]) else 0.0
                for d in dims]
        # Negative r is illegal in polar: clip into [-MAX, +MAX] then SHIFT
        # to [0, 2*MAX] so 0 becomes radius MAX (the centre).
        clipped = np.clip(np.array(vals, dtype=float), -clip, clip) + MAX
        wrapped = np.append(clipped, clipped[0])
        ax.plot(closed, wrapped, color=cmap(i % 10), linewidth=2,
                label=f"{row['ticker']} (#{int(row['rank'])})")
        ax.fill(closed, wrapped, color=cmap(i % 10), alpha=0.10)

    ax.set_xticks(angles)
    ax.set_xticklabels([DIM_LABEL_MAP.get(d, d) for d in dims], fontsize=10)
    ax.set_ylim(0, 2 * MAX)
    ticks, labels = zip(*tick_specs)
    ax.set_yticks(list(ticks))
    ax.set_yticklabels(list(labels), fontsize=8)
    # Bold gridline at the centre ("0") so the diverging axis is readable.
    for r, lbl in tick_specs:
        ls = "-" if lbl == "0" else "--"
        ax.grid(axis="y", linestyle=ls, alpha=0.45)
    ax.set_title(f"{title}\n(scoring: {score_label}; centre = universe average)",
                 fontsize=14, pad=24)
    # Push the legend clear of the plot area on the right.
    ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.08), fontsize=9,
              frameon=False)
    output_path = output_path or Path("factor_radar.png")
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Risk / return scatter
# ---------------------------------------------------------------------------
def plot_risk_return_scatter(summary: pd.DataFrame, *, bubble_metric: str = "Div Yield",
                             output_path: Optional[Path] = None,
                             title: str = "Risk vs Return — Passive ETFs") -> Path:
    need = ["Ann. Vol", "CAGR", "Ticker"]
    for c in need:
        if c not in summary.columns:
            raise ValueError(f"Summary table missing column {c!r}")
    df = summary.dropna(subset=["Ann. Vol", "CAGR"]).copy()
    if df.empty:
        raise ValueError("No ETFs with return/vol data to plot")

    fig, ax = plt.subplots(figsize=(11, 7))
    sizes = np.full(len(df), 80.0)
    if bubble_metric in df.columns and df[bubble_metric].notna().any():
        raw = pd.to_numeric(df[bubble_metric], errors="coerce")
        raw = raw.fillna(raw.median()).abs()
        top = raw.max()
        sizes = 40 + 460 * (raw / top if top > 0 else raw * 0)
    ax.scatter(df["Ann. Vol"], df["CAGR"], s=sizes, alpha=0.6,
               c=range(len(df)), cmap="tab10", edgecolor="white")
    for _, r in df.iterrows():
        ax.annotate(r["Ticker"], (r["Ann. Vol"], r["CAGR"]), xytext=(5, 5),
                    textcoords="offset points", fontsize=9, alpha=0.85)
    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Annualized Volatility", fontsize=12)
    ax.set_ylabel("CAGR (geometric)", fontsize=12)
    ax.set_title(title, fontsize=14)
    pct = matplotlib.ticker.PercentFormatter(1.0)
    ax.xaxis.set_major_formatter(pct)
    ax.yaxis.set_major_formatter(pct)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.text(0.99, 0.02, f"Bubble size ∝ {bubble_metric}", transform=ax.transAxes,
            fontsize=9, ha="right", va="bottom", color="grey", style="italic")
    output_path = output_path or Path("risk_return_scatter.png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return output_path
