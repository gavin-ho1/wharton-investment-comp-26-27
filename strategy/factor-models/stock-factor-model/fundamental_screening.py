"""Screen stocks and score value, growth, quality and balance-sheet risk."""
from __future__ import annotations

import os
from glob import glob

import numpy as np
import pandas as pd
from config_loader import load_config

from metrics import (
    METRIC_DEFINITIONS,
    compute_all_metrics,
)




# direction: 'higher' = higher raw value is better, 'lower' = lower is better.
METRIC_DIRECTION: dict[str, str] = {
    m: d.get("direction", "higher") for m, d in METRIC_DEFINITIONS.items()
}

# Transform applied before winsorizing/z-scoring. Multiplicative metrics (a
# multiple or a ratio with a long right tail) are z-scored on a signed log so
# that a P/E of 850 and a P/E of 8 contribute comparable distances.
METRIC_TRANSFORM: dict[str, str] = {
    "P/E": "log",
    "P/FCF": "log",
    "EV/EBITDA": "log",
    "PEG": "log",
    "P/TBV": "log",
    "Earnings Yield": "log",
    "FCF Yield": "linear",
    "Debt/Equity": "log",
    "Equity Multiplier": "log",
    "Net Debt/EBITDA": "log",
    "ROA": "linear",
    "Gross Margin": "linear",
    "Gross Profitability": "linear",
    "Sloan Accruals": "linear",
    "Revenue CAGR": "linear",
    "EPS CAGR": "linear",
}

# EV/EBITDA, PEG and Debt/Equity are computed and reported as diagnostics but
# are not in the composite: their rank correlations with a metric that is
# already scored are 0.93 (EV/EBITDA vs Earnings Yield), 0.88 (PEG vs EPS CAGR)
# and 0.85 (Debt/Equity vs Equity Multiplier) respectively. Scoring them would
# double-count those signals.
DEFAULT_CATEGORIES: dict[str, list[str]] = {
    "Value": ["Earnings Yield", "FCF Yield", "P/TBV"],
    "Growth": ["Revenue CAGR", "EPS CAGR"],
    "Quality": ["ROA", "Gross Profitability", "Gross Margin", "Sloan Accruals"],
    "Risk": ["Net Debt/EBITDA", "Equity Multiplier"],
}




def _normalize_ticker(ticker: str) -> str:
    """Rewrite class-share tickers (BF.A, BRK.B, HEI.A) to yfinance's preferred form."""
    if not isinstance(ticker, str):
        return ticker
    return ticker.replace(".", "-")


def load_latest_fundamental_data(data_dir: str) -> dict:
    """Load the most recent `fundamentals_*.pkl` file in `data_dir`."""
    print("Loading latest fundamental data...")
    files = glob(os.path.join(data_dir, "fundamentals_*.pkl"))
    if not files:
        raise FileNotFoundError(
            f"No fundamentals_*.pkl found in {data_dir!r}. "
            "Run your data collection phase first."
        )
    latest = max(files, key=os.path.getctime)
    print(f"  - Using {os.path.basename(latest)}")
    data = pd.read_pickle(latest)
    return {_normalize_ticker(k): v for k, v in data.items()}


def load_price_data(data_dir: str, prices_filename: str) -> pd.DataFrame:
    """Load the price CSV (USD-converted by the data collection phase)."""
    path = os.path.join(data_dir, prices_filename)
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    df.columns = [_normalize_ticker(c) for c in df.columns]
    return df




def calculate_all_metrics(
    tickers,
    fundamentals_data,
    *,
    min_cagr_years: float = 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute fundamental metrics for every eligible ticker."""
    metric_rows: dict[str, dict] = {}
    prov_rows: list[dict] = []
    qual_rows: list[dict] = []
    excluded: list[str] = []

    for ticker in tickers:
        if ticker not in fundamentals_data:
            excluded.append(f"{ticker} (no fundamentals)")
            continue
        packet = fundamentals_data[ticker]
        info = packet.get("info") or {}
        quote_type = str(info.get("quoteType") or "").upper()
        if quote_type and quote_type != "EQUITY":
            excluded.append(f"{ticker} ({quote_type})")
            continue

        records, flags = compute_all_metrics(ticker, packet, min_cagr_years=min_cagr_years)

        # A ticker with no usable balance sheet cannot produce a credible score.
        if flags["balance_sheet_kind"] == "none":
            excluded.append(f"{ticker} (no balance sheet)")
            continue

        row = {}
        for name, rec in records.items():
            row[name] = rec.value
            prov_rows.append({
                "Ticker": ticker,
                "Metric": name,
                "Value": rec.value,
                "Source": rec.source,
                "Definition": rec.definition or name,
                "AsOf": rec.as_of,
                "Status": rec.status,
                "Detail": rec.detail,
                "VendorValue": rec.vendor_value,
                "VendorPctDiff": rec.vendor_pct_diff,
            })
        metric_rows[ticker] = row

        qual_rows.append({
            "Ticker": ticker,
            "quoteType": quote_type,
            "balance_sheet_vintage": flags["balance_sheet_kind"],
            "balance_sheet_as_of": flags["balance_sheet_as_of"],
            "balance_sheet_stale": flags["balance_sheet_stale"],
            "pro_forma": flags["pro_forma"]["is_pro_forma"],
            "vendor_stmt_share_gap": flags["pro_forma"]["share_count_gap"],
            "earnings_basis": flags["earnings_basis"],
            "special_share_of_ni": flags["special_share_of_ni"],
            "one_off_heavy": flags["one_off_heavy"],
            "net_income_row_conflict": flags["net_income_row"]["conflict"],
            "net_income_row_chosen": flags["net_income_row"]["chosen"],
            "ttm_net_income_quarters": flags["ttm_net_income_quarters"],
            "ttm_fcf_quarters": flags["ttm_fcf_quarters"],
            "ttm_ocf_quarters": flags["ttm_ocf_quarters"],
            "ttm_status": flags["ttm_status_net_income"],
            "annual_fallback_used": flags["annual_fallback_used"],
            "revenue_cagr_years": flags["revenue_cagr_years"],
            "revenue_cagr_status": flags["revenue_cagr_status"],
            "eps_cagr_years": flags["eps_cagr_years"],
            "eps_cagr_status": flags["eps_cagr_status"],
            "vendor_recon_failures": len(flags["vendor_reconciliation_failures"]),
        })

    if excluded:
        print(f"  - Excluded {len(excluded)}: {', '.join(excluded[:10])}"
              + ("..." if len(excluded) > 10 else ""))

    metrics_df = pd.DataFrame(metric_rows).T
    metrics_df.index.name = "Ticker"
    prov_df = pd.DataFrame(prov_rows)
    qual_df = pd.DataFrame(qual_rows).set_index("Ticker")
    return metrics_df, prov_df, qual_df




def _transform(series: pd.Series, kind: str) -> pd.Series:
    if kind == "log":
        return np.sign(series) * np.log1p(series.abs())
    return series


def winsorize(series: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    """Clip a cross-section to its [lower, upper] quantiles."""
    s = series.dropna()
    if s.empty:
        return series
    lo = s.quantile(lower)
    hi = s.quantile(upper)
    if pd.isna(lo) or pd.isna(hi) or hi <= lo:
        return series
    return series.clip(lower=lo, upper=hi)


def zscore(series: pd.Series) -> pd.Series:
    s = series.dropna()
    if len(s) < 2:
        return pd.Series(np.nan, index=series.index)
    sd = s.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(0.0, index=series.index)
    return (series - s.mean()) / sd


def scale_metrics(
    metrics_df: pd.DataFrame,
    *,
    winsor_lower: float = 0.01,
    winsor_upper: float = 0.99,
) -> pd.DataFrame:
    """Produce winsorized z-scores and percentile ranks for every metric."""
    z = pd.DataFrame(index=metrics_df.index)
    ranks = pd.DataFrame(index=metrics_df.index)
    for metric in metrics_df.columns:
        if metric not in METRIC_DIRECTION:
            continue
        raw = pd.to_numeric(metrics_df[metric], errors="coerce")
        t = _transform(raw, METRIC_TRANSFORM.get(metric, "linear"))
        t = winsorize(t, winsor_lower, winsor_upper)
        zscore_col = zscore(t)
        if METRIC_DIRECTION[metric] == "lower":
            zscore_col = -zscore_col
        z[metric] = zscore_col
        r = raw.rank(pct=True)
        if METRIC_DIRECTION[metric] == "lower":
            r = 1 - r
        ranks[f"{metric}_Rank"] = r
    return z, ranks




def calculate_composite_score(
    zscore_df: pd.DataFrame,
    weights: dict,
    categories: dict,
    *,
    min_coverage: int = 6,
    min_per_category: int = 1,
) -> pd.DataFrame:
    """Combine winsorized z-scores into `Fundamental_Score`."""
    scored = zscore_df.copy()
    scored["Fundamental_Score"] = np.nan
    scored["data_coverage"] = 0
    scored["missing_metrics"] = 0

    n_metrics = len(zscore_df.columns)
    contributions = pd.Series(0.0, index=zscore_df.index)
    usable_weight = pd.Series(0.0, index=zscore_df.index)

    for category, members in categories.items():
        available = [m for m in members if m in zscore_df.columns]
        if not available:
            continue
        block = zscore_df[available]
        n_avail = block.notna().sum(axis=1)
        cat_score = block.mean(axis=1)
        scored[f"{category}_Score"] = cat_score
        scored[f"{category}_coverage"] = n_avail
        scored["data_coverage"] = scored["data_coverage"] + n_avail

        w = float(weights[category])
        usable = n_avail >= min_per_category
        contributions = contributions.add(
            pd.Series(np.where(usable, w * cat_score, 0.0), index=zscore_df.index), fill_value=0.0
        )
        usable_weight = usable_weight.add(
            pd.Series(np.where(usable, w, 0.0), index=zscore_df.index), fill_value=0.0
        )

    scored["missing_metrics"] = n_metrics - scored["data_coverage"]
    scored["data_coverage"] = scored["data_coverage"].astype(int)

    with np.errstate(divide="ignore", invalid="ignore"):
        final = contributions / usable_weight.replace(0.0, np.nan)
    scored["Fundamental_Score"] = final.clip(-3, 3)

    # Drop scores built from too few metrics.
    scored.loc[scored["data_coverage"] < min_coverage, "Fundamental_Score"] = np.nan
    scored["weight_coverage"] = usable_weight
    return scored




def filter_by_price(
    prices_df: pd.DataFrame,
    fundamentals_data: dict,
    min_price_usd: float,
) -> list[str]:
    """Keep only stocks priced >= `min_price_usd` AND with valid fundamentals."""
    print(f"Filtering: price<${min_price_usd:.2f} or no fundamentals")
    last_prices = prices_df.iloc[-1]
    to_keep: list[str] = []
    dropped: list[str] = []
    for ticker, price in last_prices.items():
        if pd.isna(price):
            dropped.append(f"{ticker} (no price)")
            continue
        if ticker not in fundamentals_data or not fundamentals_data[ticker].get("info"):
            dropped.append(f"{ticker} (no fundamentals)")
            continue
        if price < min_price_usd:
            dropped.append(f"{ticker} (${price:.2f})")
            continue
        to_keep.append(ticker)

    if dropped:
        preview = ", ".join(dropped[:10])
        suffix = "..." if len(dropped) > 10 else ""
        print(f"  - Dropped {len(dropped)}: {preview}{suffix}")
    print(f"  - Survivors: {len(to_keep)} stocks")
    return to_keep




def print_reconciliation(prov_df: pd.DataFrame, quality_df: pd.DataFrame) -> pd.DataFrame:
    """Print and return the published-vs-vendor reconciliation table."""
    if prov_df.empty or "VendorPctDiff" not in prov_df.columns:
        return pd.DataFrame()
    rec = prov_df[prov_df["VendorPctDiff"].notna()].copy()
    if rec.empty:
        print("  - No vendor cross-checks available.")
        return rec
    summary = (rec.groupby("Metric")
               .agg(published_vs_vendor_n=("VendorPctDiff", "size"),
                    median_abs_pct_diff=("VendorPctDiff", lambda s: round(s.abs().median(), 2)),
                    n_over_5pct=("VendorPctDiff", lambda s: int((s.abs() > 5).sum())))
               .reset_index()
               .sort_values("n_over_5pct", ascending=False))
    print("  - Published metric vs vendor field (cross-check only):")
    for _, r in summary.iterrows():
        print(f"      {r['Metric']:22s} n={r['published_vs_vendor_n']:3d}  "
              f"median |diff| {r['median_abs_pct_diff']:6.2f}%  "
              f">5% disagreements: {r['n_over_5pct']}")
    return summary


def print_quality_summary(quality_df: pd.DataFrame) -> None:
    if quality_df.empty:
        return
    print("  - Data-quality summary:")
    n = len(quality_df)
    stale = int(quality_df["balance_sheet_stale"].sum())
    print(f"      balance sheet vintage : "
          f"{dict(quality_df['balance_sheet_vintage'].value_counts())}")
    if stale:
        print(f"      WARNING: {stale}/{n} tickers still on a FISCAL-YEAR balance sheet "
              f"(quarterly_balance_sheet missing) — re-run Phase 1 with --refresh")
    print(f"      pro-forma entities    : {int(quality_df['pro_forma'].sum())}")
    print(f"      one-off-heavy earnings: {int(quality_df['one_off_heavy'].sum())}")
    print(f"      net-income row conflict: {int(quality_df['net_income_row_conflict'].sum())}")
    print(f"      incomplete TTM (NI)    : "
          f"{int((quality_df['ttm_net_income_quarters'] < 4).sum())}")
    if "annual_fallback_used" in quality_df.columns:
        n_fb = int(quality_df["annual_fallback_used"].sum())
        if n_fb:
            print(f"      annual fallback used   : {n_fb} tickers (labelled, not TTM)")
    print(f"      EPS CAGR window short : "
          f"{int((quality_df['eps_cagr_status'] == 'window_short').sum())}")




def run_fundamental_screening(
    config_path: str = "config.yaml", data_dir: str = None
) -> list[str]:
    """Run Phase 2 end-to-end. Returns the list of tickers with a score."""
    print("\n--- Phase 2: Fundamental Screening (stocks only, statement-first) ---")
    cfg = load_config(config_path, data_dir)
    data_cfg = cfg["data_collection"]
    screen_cfg = cfg["fundamental_screening"]

    out_dir = data_cfg["output_dir"]
    fundamentals = load_latest_fundamental_data(out_dir)
    prices = load_price_data(out_dir, data_cfg["prices_filename"])

    survivors = filter_by_price(
        prices, fundamentals, data_cfg["min_stock_price"]
    )

    min_cagr_years = float(screen_cfg["min_cagr_years"])
    metrics_df, prov_df, qual_df = calculate_all_metrics(
        survivors, fundamentals, min_cagr_years=min_cagr_years
    )
    if metrics_df.empty:
        raise RuntimeError("No tickers produced metrics — check your fundamentals .pkl")

    z, ranks = scale_metrics(
        metrics_df,
        winsor_lower=float(screen_cfg["winsorize_lower"]),
        winsor_upper=float(screen_cfg["winsorize_upper"]),
    )

    categories = screen_cfg["categories"]
    weights = screen_cfg["score_weights"]
    scored = calculate_composite_score(
        z, weights, categories,
        min_coverage=int(screen_cfg["min_metric_coverage"]),
        min_per_category=int(screen_cfg["min_category_coverage"]),
    )

    scored_out = scored.rename(columns={c: f"{c}_Z" for c in z.columns})
    full = metrics_df.join(ranks).join(scored_out)
    full = full.sort_values("Fundamental_Score", ascending=False)

    full.to_csv(os.path.join(out_dir, screen_cfg["output_scores_filename"]))
    print(f"  - Fundamental scores written for {len(full)} tickers "
          f"({int(full['Fundamental_Score'].notna().sum())} scored).")

    if not prov_df.empty:
        prov_df.to_csv(os.path.join(out_dir, screen_cfg["output_provenance_filename"]), index=False)
        print(f"  - Provenance written for {len(prov_df)} (ticker, metric) cells.")
    if not qual_df.empty:
        qual_df.to_csv(os.path.join(out_dir, screen_cfg["output_quality_filename"]))
        print(f"  - Data-quality flags written for {len(qual_df)} tickers.")

    print_quality_summary(qual_df)
    recon = print_reconciliation(prov_df, qual_df)
    if not recon.empty:
        recon.to_csv(os.path.join(out_dir, screen_cfg["output_reconciliation_filename"]), index=False)

    scored_tickers = full.index[full["Fundamental_Score"].notna()].tolist()
    with open(os.path.join(out_dir, screen_cfg["output_tickers_filename"]), "w") as f:
        for t in scored_tickers:
            f.write(f"{t}\n")
    print(f"  - {len(scored_tickers)} tickers carry a Fundamental_Score.")
    print("--- Phase 2 done ---\n")
    return scored_tickers
