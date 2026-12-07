"""Score momentum, residual volatility, Sharpe, drawdown and beta."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from config_loader import load_config

try:
    import yfinance as yf
except Exception:  # pragma: no cover
    yf = None




def load_screened_tickers(data_dir: str, tickers_filename: str) -> list[str]:
    print("Loading screened tickers...")
    with open(os.path.join(data_dir, tickers_filename)) as f:
        return [line.strip() for line in f if line.strip()]


def load_price_data(data_dir: str, prices_filename: str) -> pd.DataFrame:
    print("Loading price data...")
    return pd.read_csv(
        os.path.join(data_dir, prices_filename),
        index_col="Date",
        parse_dates=True,
    )


def get_benchmark_series(ticker: str, prices_df: pd.DataFrame) -> pd.Series:
    """Return the benchmark series from the CACHED price file."""
    if ticker in prices_df.columns:
        print(f"  - Using cached benchmark {ticker} from the price file.")
        return prices_df[ticker].dropna()

    print(f"  - Benchmark {ticker} not in cache; downloading once.")
    if yf is None:
        raise RuntimeError("yfinance unavailable and benchmark not cached")
    df = yf.download(ticker, start=prices_df.index.min(), end=prices_df.index.max(),
                     auto_adjust=False, progress=False, threads=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df["Adj Close"].dropna()


def get_risk_free_rate(configured: float) -> tuple[float, str]:
    return float(configured), "config"




def _log_returns(series) -> pd.Series:
    """log(P_t / P_{t-1}); additive, no drift over multi-day horizons."""
    if isinstance(series, pd.DataFrame):
        if series.shape[1] != 1:
            raise ValueError(
                f"_log_returns expected a single price column, got shape {series.shape}"
            )
        series = series.iloc[:, 0]
    prev = series.shift(1)
    valid = (series > 0) & (prev > 0)
    ratio = (series / prev).where(valid)
    return np.log(ratio)




def calculate_momentum_12_1(series: pd.Series) -> float:
    """12-month price return excluding the most recent month (Jegadeesh-Titman)."""
    if len(series) < 252 + 21:
        return np.nan
    return float(series.iloc[-21] / series.iloc[-252 - 21] - 1)


def calculate_annualized_volatility(series: pd.Series) -> float:
    """Annualised total volatility from daily log returns over the last 252 days."""
    if len(series) < 252:
        return np.nan
    r = _log_returns(series).iloc[-252:]
    return float(r.std() * np.sqrt(252))


def calculate_idiosyncratic_volatility(
    stock_series: pd.Series, benchmark_series: pd.Series
) -> float:
    """Annualised volatility of the market-residual return series."""
    if len(stock_series) < 252:
        return np.nan
    sr = _log_returns(stock_series)
    br = _log_returns(benchmark_series)
    aligned = pd.concat([sr, br], axis=1, join="inner").dropna().iloc[-252:]
    if len(aligned) < 200:
        return np.nan
    stock_r, bench_r = aligned.iloc[:, 0], aligned.iloc[:, 1]
    var_b = float(np.var(bench_r, ddof=1))
    if var_b == 0:
        return np.nan
    beta = float(np.cov(stock_r, bench_r, ddof=1)[0, 1]) / var_b
    resid = stock_r - beta * bench_r
    return float(resid.std(ddof=1) * np.sqrt(252))


def calculate_beta(
    stock_series: pd.Series,
    benchmark_series: pd.Series,
) -> tuple[float, int]:
    """Beta vs benchmark on monthly log returns."""
    stock_m = _log_returns(stock_series.resample("ME").last()).dropna()
    bench_m = _log_returns(benchmark_series.resample("ME").last()).dropna()
    aligned = pd.concat([stock_m, bench_m], axis=1, join="inner").dropna()
    if aligned.empty:
        return np.nan, 0
    for n in (36, 24, 12):
        if len(aligned) >= n:
            window = aligned.iloc[-n:]
            cov = np.cov(window.iloc[:, 0], window.iloc[:, 1], ddof=1)[0, 1]
            var = float(np.var(window.iloc[:, 1], ddof=1))
            if var == 0:
                return np.nan, n
            return float(cov / var), n
    return np.nan, 0


def calculate_sharpe_ratio(
    series: pd.Series, risk_free_rate: float, window_days: int | None = None
) -> float:
    """Annualised Sharpe from log returns."""
    min_days = 504
    if len(series) < min_days:
        return np.nan
    r = _log_returns(series).dropna()
    if window_days is not None:
        r = r.iloc[-window_days:]
    if len(r) < min_days:
        return np.nan
    vol = float(r.std(ddof=1) * np.sqrt(252))
    if vol == 0:
        return np.nan
    ret = float(r.mean() * 252)
    return (ret - risk_free_rate) / vol


def calculate_max_drawdown(series: pd.Series, window_days: int = 252) -> float:
    """Worst peak-to-trough decline over the trailing window (a negative number)."""
    if len(series) < window_days:
        return np.nan
    s = series.iloc[-window_days:]
    if (s <= 0).any():
        s = s[s > 0]
        if s.empty:
            return np.nan
    return float((s / s.cummax() - 1).min())




DEFAULT_QUANT_FACTORS = (
    "Momentum", "IdiosyncraticVolatility", "Sharpe", "MaxDrawdown", "Beta",
)


def calculate_all_factors(
    tickers: list[str],
    prices_df: pd.DataFrame,
    benchmark_series: pd.Series,
    risk_free_rate: float,
) -> pd.DataFrame:
    print("Calculating quant factors...")
    rows = []
    for ticker in tickers:
        if ticker not in prices_df.columns:
            continue
        s = prices_df[ticker].dropna()
        if s.empty:
            continue
        beta, beta_window = calculate_beta(s, benchmark_series)
        rows.append({
            "Ticker": ticker,
            "Momentum": calculate_momentum_12_1(s),
            "IdiosyncraticVolatility": calculate_idiosyncratic_volatility(s, benchmark_series),
            "Volatility": calculate_annualized_volatility(s),
            "Beta": beta,
            "Beta_Window": beta_window,
            "Sharpe": calculate_sharpe_ratio(s, risk_free_rate),
            "MaxDrawdown": calculate_max_drawdown(s),
        })
    df = pd.DataFrame(rows).set_index("Ticker")
    if not df.empty:
        df["data_coverage"] = df[list(DEFAULT_QUANT_FACTORS)].notna().sum(axis=1)
    print(f"  - {len(df)} tickers scored")
    return df




QUANT_DIRECTION = {
    "Momentum": "higher",
    "IdiosyncraticVolatility": "lower",
    "Volatility": "lower",
    "Beta": "lower",
    "Sharpe": "higher",
    "MaxDrawdown": "higher",   # a shallower drawdown is a higher (less negative) number
}


def _winsorize(series: pd.Series, lower: float, upper: float) -> pd.Series:
    s = series.dropna()
    if s.empty:
        return series
    lo, hi = s.quantile(lower), s.quantile(upper)
    if pd.isna(lo) or pd.isna(hi) or hi <= lo:
        return series
    return series.clip(lower=lo, upper=hi)


def rank_factors(
    factors_df: pd.DataFrame,
    *,
    winsor_lower: float = 0.01,
    winsor_upper: float = 0.99,
) -> pd.DataFrame:
    """Winsorized z-scores and percentile ranks for every quant factor."""
    z = pd.DataFrame(index=factors_df.index)
    ranks = pd.DataFrame(index=factors_df.index)
    for factor in factors_df.columns:
        if factor not in QUANT_DIRECTION:
            continue
        raw = pd.to_numeric(factors_df[factor], errors="coerce")
        t = _winsorize(raw, winsor_lower, winsor_upper)
        sd = t.dropna().std(ddof=0)
        if not np.isfinite(sd) or sd == 0:
            zcol = pd.Series(0.0, index=t.index)
        else:
            zcol = (t - t.dropna().mean()) / sd
        if QUANT_DIRECTION[factor] == "lower":
            zcol = -zcol
        z[factor] = zcol
        r = raw.rank(pct=True)
        if QUANT_DIRECTION[factor] == "lower":
            r = 1 - r
        ranks[f"{factor}_Rank"] = r
    return z, ranks


def calculate_quant_score(
    zscore_df: pd.DataFrame, weights: dict, *, min_coverage: int = 4
) -> pd.DataFrame:
    """Weighted sum of winsorized z-scores -> `Quant_Score`."""
    score = pd.Series(0.0, index=zscore_df.index)
    used_weight = 0.0
    for factor, weight in weights.items():
        col = factor
        if col not in zscore_df.columns:
            continue
        score = score.add(zscore_df[col] * weight, fill_value=0.0)
        used_weight += weight
    if used_weight > 0:
        score = score / used_weight
    zscore_df["Quant_Score"] = score
    zscore_df["factor_coverage"] = zscore_df[[f for f in DEFAULT_QUANT_FACTORS
                                               if f in zscore_df.columns]].notna().sum(axis=1)
    zscore_df.loc[zscore_df["factor_coverage"] < min_coverage, "Quant_Score"] = np.nan
    return zscore_df




def save_quant_scores(
    factors_df: pd.DataFrame,
    scored_df: pd.DataFrame,
    data_dir: str,
    filename: str,
) -> None:
    out = factors_df.join(scored_df).sort_values("Quant_Score", ascending=False)
    out.to_csv(os.path.join(data_dir, filename))
    print(f"  - Wrote {os.path.join(data_dir, filename)}")


def combine_final_score(
    fundamental_scores: pd.DataFrame,
    quant_scores: pd.DataFrame,
    weights: dict,
) -> pd.DataFrame:
    """Final_Score = w_f * Fundamental + w_q * Quant."""
    f = fundamental_scores[["Fundamental_Score"]].copy()
    q = quant_scores[["Quant_Score"]].copy()
    out = f.join(q, how="inner").dropna()
    out["Final_Score"] = (
        weights["Fundamental"] * out["Fundamental_Score"]
        + weights["Quant"] * out["Quant_Score"]
    )
    return out.sort_values("Final_Score", ascending=False)


def save_final_scores(
    final_df: pd.DataFrame,
    data_dir: str,
    scores_filename: str,
    ranked_filename: str,
) -> None:
    out_scores = os.path.join(data_dir, scores_filename)
    out_ranked = os.path.join(data_dir, ranked_filename)
    final_df.to_csv(out_scores)
    with open(out_ranked, "w") as f:
        for t in final_df.index.tolist():
            f.write(f"{t}\n")
    print(f"  - Wrote {out_scores}")
    print(f"  - Wrote {out_ranked}")


def print_factor_diagnostics(scored_df: pd.DataFrame, factors: list[str]) -> None:
    """Print the effective-N and max-pair-correlation of the quant block."""
    cols = [f"{f}_Rank" for f in factors if f"{f}_Rank" in scored_df.columns]
    if len(cols) < 2:
        return
    sub = scored_df[cols].dropna()
    if len(sub) < 20:
        return
    corr = sub.corr().values
    w = np.ones(len(cols)) / len(cols)
    m = np.outer(w, w) * corr
    ev = np.linalg.eigvalsh(m)[::-1]
    eff_n = float(ev.sum() ** 2 / (ev ** 2).sum())
    max_pair = max(
        abs(sub[cols[i]].corr(sub[cols[j]])) for i in range(len(cols)) for j in range(i + 1, len(cols))
    )
    print(f"  - Quant block effective N = {eff_n:.3f} of {len(cols)} factors "
          f"(max pairwise rank correlation {max_pair:.3f})")
    worst = sorted(
        ((cols[i], cols[j], sub[cols[i]].corr(sub[cols[j]]))
         for i in range(len(cols)) for j in range(i + 1, len(cols))),
        key=lambda x: -abs(x[2]),
    )[:3]
    for a, b, c in worst:
        print(f"      {a} ~ {b}: {c:+.3f}")




def run_quant_factor_analysis(
    config_path: str = "config.yaml", data_dir: str = None
) -> pd.DataFrame:
    """Phase 3 + final combined ranking."""
    print("\n--- Phase 3: Quant Factor Analysis + Final Ranking ---")
    cfg = load_config(config_path, data_dir)
    data_cfg = cfg["data_collection"]
    screen_cfg = cfg["fundamental_screening"]
    quant_cfg = cfg["quant_factor_analysis"]

    tickers = load_screened_tickers(
        data_cfg["output_dir"], screen_cfg["output_tickers_filename"]
    )
    if not tickers:
        raise RuntimeError(
            "screened_tickers.txt is empty — Phase 2 must run first."
        )
    prices = load_price_data(data_cfg["output_dir"], data_cfg["prices_filename"])
    benchmark = get_benchmark_series(quant_cfg["benchmark_ticker"], prices)

    rf, rf_source = get_risk_free_rate(quant_cfg["risk_free_rate"])
    print(f"  - Risk-free rate: {rf:.4f} ({rf_source})")

    factors_df = calculate_all_factors(tickers, prices, benchmark, rf)

    factors_used = [f for f in quant_cfg["factors"]
                    if f in factors_df.columns]
    z, ranks = rank_factors(
        factors_df,
        winsor_lower=float(quant_cfg["winsorize_lower"]),
        winsor_upper=float(quant_cfg["winsorize_upper"]),
    )
    z_factor_columns = list(z.columns)
    scored_df = calculate_quant_score(
        z,
        quant_cfg["score_weights"],
        min_coverage=int(quant_cfg["min_factor_coverage"]),
    )
    scored_df = scored_df.join(ranks)
    # Keep the z-scores but give them their own column names so the join with
    # the raw factors does not collide.
    scored_df = scored_df.rename(
        columns={f: f"{f}_Z" for f in z_factor_columns if f in scored_df.columns}
    )
    save_quant_scores(
        factors_df, scored_df, data_cfg["output_dir"], quant_cfg["output_filename"]
    )
    print_factor_diagnostics(scored_df, factors_used)

    fund_path = os.path.join(
        data_cfg["output_dir"], screen_cfg["output_scores_filename"]
    )
    if not os.path.exists(fund_path):
        raise RuntimeError(
            f"{fund_path} missing — Phase 2 must run before Phase 3."
        )
    fund_df = pd.read_csv(fund_path, index_col=0)

    combined_w = quant_cfg["combined_score_weights"]
    final_df = combine_final_score(
        fund_df,
        scored_df[["Quant_Score"]],
        combined_w,
    )
    save_final_scores(
        final_df,
        data_cfg["output_dir"],
        quant_cfg["final_scores_filename"],
        quant_cfg["final_ranked_filename"],
    )

    mix = f"{combined_w['Fundamental']:.0%}/{combined_w['Quant']:.0%}"
    print(
        f"  - Final ranking: {len(final_df)} tickers with both scores "
        f"(Fundamental/Quant = {mix})."
    )
    print(f"  - Top 10 by Final_Score:\n{final_df.head(10).to_string()}")
    print("--- Phase 3 done ---\n")
    return factors_df.join(scored_df)
