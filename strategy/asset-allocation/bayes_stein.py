#!/usr/bin/env python3
# portfolio/bayes_stein.py
#
# Bayes-Stein shrinkage of expected returns, with the return vector and the covariance
# coming from a Monte Carlo simulation instead of the historical sample averages.
#
# Why this exists: sample (or simulated-from-history) mean returns are estimated so badly
# that mean-variance optimization piles into whichever names happened to look good. Jorion's
# Bayes-Stein estimator shrinks every expected return toward the return of the minimum-
# variance portfolio, with a data-driven shrinkage intensity (phi). Here the thing being
# shrunk is NOT a historical average: it is the expected return implied by a forward-looking
# Monte Carlo (Bates = Heston stochastic volatility + Merton jumps), whose drift is the
# market-implied equilibrium return rf + delta * Sigma * w_prior (plus optional views).
#
# Two ways to run it (ALLOCATION_MODE):
#
#   forward      the expected returns are forward-looking: equilibrium drift, Bates Monte
#                Carlo, then Bayes-Stein shrinkage of the simulated means.
#   historical   "pure" Bayes-Stein: sample means and the covariance estimator on the same
#                window, then Jorion's shrinkage. No equilibrium, no views, no simulation in
#                the estimate (paths are still drawn for the 7-year outcome distribution).
#
# Both modes share the same risk model, shrinkage and optimizer, and either can be run with
# industry/sector sleeves first:
#
#   stage 1  sector budgets: either supplied by you (SECTOR_ALLOCATION dict) or solved from
#            equal-weight sector portfolios. Each sleeve's total weight is fixed here.
#   stage 2  within each sleeve, assets are optimized subject to that exact budget.
#
# Pipeline:
#   1. download prices and clean them (bad prints and unadjusted splits are the single
#      biggest source of nonsense numbers: one 25,000% day turns into a 3,900% volatility
#      and a 76,000% expected return)
#   2. estimate the correlation: Ledoit-Wolf (default), RMT Marchenko-Pastur clipping, or raw
#   3. calibrate a Bates (Heston vol + jumps) or GARCH(1,1) model per asset from the
#      return history (risk dynamics only; the expected return is always passed in)
#   4. expected returns: equilibrium + Monte Carlo (forward) or sample means (historical)
#   5. Jorion (1986) Bayes-Stein shrinkage toward the minimum-variance return
#   6. stage 1 sector budgets, then stage 2 asset weights inside each sector
#   7. report weights, shrinkage diagnostics, Monte Carlo outcomes, and the same statistics
#      for the S&P 500 so the Sharpe ratio has a real reference point
#
# Setup (Terminal):
#   python3 -m venv venv && source venv/bin/activate
#   pip install numpy pandas scipy matplotlib seaborn yfinance
# Run:
#   python3 portfolio/bayes_stein.py                  # forward mode, OBJECTIVE below
#   python3 portfolio/bayes_stein.py utility          # return minus risk penalty
#   python3 portfolio/bayes_stein.py min_variance     # ignore returns entirely
#   python3 portfolio/bayes_stein.py pure             # pure Bayes-Stein (historical)
#   python3 portfolio/bayes_stein.py pure sectors     # ... sector budgets solved first
#   python3 portfolio/bayes_stein.py --sectors        # forward mode, sector budgets first
#   python3 portfolio/bayes_stein.py --cov rmt --bs jorion
#   python3 portfolio/bayes_stein.py --cov sample --bs classic
#   python3 portfolio/bayes_stein.py garch             # GARCH(1,1) Monte Carlo instead of Bates
#   python3 portfolio/bayes_stein.py pure garch sectors
#   python3 portfolio/bayes_stein.py garch --cov rmt --sectors
#   python3 portfolio/bayes_stein.py garch --no-sectors      # ignore SECTOR_ALLOCATION
#   python3 portfolio/bayes_stein.py garch --sectors=optimize  # solve budgets, replacing it
#
# The Monte Carlo engine is carried in this file (it is the same Bates model the repo used in
# bates_mc.py), so this folder stays a single self-contained script.

import logging
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save figures to file; no window needed
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln

logging.getLogger("yfinance").setLevel(logging.CRITICAL)   # keep Yahoo's noise out of the report

# ============================== EDIT THESE ==============================
# ETFs. Any fund goes here: sector SPDRs, dividend/quality funds, bond funds, etc.
ETF_TICKERS = [
    "GARP", "LRGF", "OEF", "RECS", "FNDX", "FDVV", "SCHG", "SPYG", "SPMO", "VYM",
]

# Individual stocks.
STOCK_TICKERS = [
    "MU", "NVDA", "EXEL", "AU", "OGC", "KGC", "THC", "B", "INCY", "AEM", "PR", "SU", "VLO", "APPF", "VCTR", "SEIC", "NBIX", "EOG", "GRMN", "MLI", "ADBE", "NYT", "WDC", "VRTX", "FAST", "MNST", "CHRD", "EW", "FIX", "PODD", "CNQ", "WTS", "TTD", "RL", "OHI", "META", "RMD", "ROST", "MGY", "GOOG", "LMT", "RTX", "ASML", "TSM", "INOD", "ANET", "AVGO", "VRT", "CLS", "NVT", "AMKR", "CAMT", "KLAC", "PSO", "SCHL", "DIS", "NFLX", "SPOT", "COST", "TGT", "SBUX", "EL",
]

# ---- Sector / industry sleeves ----
# Stage 1 allocates to these groups; stage 2 splits each group's budget across its assets.
# Labels are arbitrary strings: the 11 GICS sectors below, or your own industry names
# (e.g. "Semiconductors", "Software - Infrastructure") - only the string matters. Tickers
# missing here are looked up on Yahoo and cached; anything still unknown goes to
# "Unclassified" and receives no budget, so add new tickers here when you want control.
SECTOR_MAP = {
    # Broad funds span every sector, so they get one sleeve of their own rather than an
    # invented look-through split.
    "GARP": "Broad Equity (ETF)", "LRGF": "Broad Equity (ETF)",
    "OEF": "Broad Equity (ETF)", "RECS": "Broad Equity (ETF)",
    "FNDX": "Broad Equity (ETF)", "FDVV": "Broad Equity (ETF)",
    "SCHG": "Broad Equity (ETF)", "SPYG": "Broad Equity (ETF)",
    "SPMO": "Broad Equity (ETF)", "VYM": "Broad Equity (ETF)",
    # Information Technology
    "MU": "Information Technology", "NVDA": "Information Technology",
    "APPF": "Information Technology", "GRMN": "Information Technology",
    "ADBE": "Information Technology", "WDC": "Information Technology",
    "ASML": "Information Technology", "TSM": "Information Technology",
    "INOD": "Information Technology", "ANET": "Information Technology",
    "AVGO": "Information Technology", "CLS": "Information Technology",
    "AMKR": "Information Technology", "CAMT": "Information Technology",
    "KLAC": "Information Technology",
    # Health Care
    "EXEL": "Health Care", "THC": "Health Care", "INCY": "Health Care",
    "NBIX": "Health Care", "VRTX": "Health Care", "EW": "Health Care",
    "PODD": "Health Care", "RMD": "Health Care",
    # Materials
    "AU": "Materials", "OGC": "Materials", "KGC": "Materials",
    "B": "Materials", "AEM": "Materials",
    # Energy
    "PR": "Energy", "SU": "Energy", "VLO": "Energy", "EOG": "Energy",
    "CHRD": "Energy", "CNQ": "Energy", "MGY": "Energy",
    # Financials
    "VCTR": "Financials", "SEIC": "Financials",
    # Industrials
    "MLI": "Industrials", "FAST": "Industrials", "FIX": "Industrials",
    "WTS": "Industrials", "LMT": "Industrials", "RTX": "Industrials",
    "VRT": "Industrials", "NVT": "Industrials",
    # Communication Services
    "NYT": "Communication Services", "TTD": "Communication Services",
    "META": "Communication Services", "GOOG": "Communication Services",
    "PSO": "Communication Services", "SCHL": "Communication Services",
    "DIS": "Communication Services", "NFLX": "Communication Services",
    "SPOT": "Communication Services",
    # Consumer Discretionary
    "RL": "Consumer Discretionary", "ROST": "Consumer Discretionary",
    "TGT": "Consumer Discretionary", "SBUX": "Consumer Discretionary",
    # Consumer Staples
    "MNST": "Consumer Staples", "COST": "Consumer Staples", "EL": "Consumer Staples",
    # Real Estate
    "OHI": "Real Estate",
}

# Yahoo's sector labels -> the names used above (only needed for tickers not in SECTOR_MAP).
YAHOO_TO_GICS = {
    "Technology": "Information Technology",
    "Healthcare": "Health Care",
    "Financial Services": "Financials",
    "Consumer Cyclical": "Consumer Discretionary",
    "Consumer Defensive": "Consumer Staples",
    "Basic Materials": "Materials",
    "Communication Services": "Communication Services",
    "Industrials": "Industrials",
    "Energy": "Energy",
    "Utilities": "Utilities",
    "Real Estate": "Real Estate",
}

# ---- Data ----
LOOKBACK_YEARS = 7          # estimation window for the risk model
FREQ = "daily"              # 'daily' or 'weekly'
MIN_COVERAGE = 0.95         # drop tickers with less history than this share of the window
RISK_FREE_RATE = 0.0415     # annual, used for Sharpe and for the equilibrium drift
RET_CLIP = 0.50             # single-period move beyond +/-50% is treated as a bad print
MAX_ANN_VOL = 1.50          # drop assets whose cleaned volatility still exceeds this (annual)
MAX_EXPECTED_RETURN = 0.35  # guard rail: equilibrium drift is clipped into this band
MAX_EXPECTED_LOSS = -0.10
BENCHMARK = "SPY"           # S&P 500 proxy used for the Sharpe comparison

# ---- Monte Carlo (Bates: Heston volatility + Merton jumps) ----
MC_PATHS = 2000             # simulated futures
MC_YEARS = 7                # how far ahead each path runs (also the horizon behind every CAGR)
MC_SEED = 42                # same seed = reproducible weights
JUMP_Z = 4.0                # a move this many typical-sizes big counts as a jump

# Volatility engine used for every simulation (estimation, outcomes, S&P projection):
#   'bates'  Heston stochastic volatility + Merton jumps (default)
#   'garch'  GARCH(1,1) conditional variance with Student-t innovations, correlated through
#            the same cleaned correlation matrix (constant conditional correlation)
SIM_ENGINE = "bates"
GARCH_NU_GRID = (4.0, 6.0, 9.0, 15.0, np.inf)   # innovation dof tried (one shared, pooled MLE)

# ---- Forward-looking drift (this is what replaces historical average returns) ----
# Equilibrium (reverse-optimized) returns: mu = rf + RISK_AVERSION * Sigma * w_prior.
# Nothing here looks at how well a ticker did over the lookback window.
PRIOR_WEIGHTS = "equal"     # 'equal', or a dict {ticker: weight} for a custom prior portfolio
RISK_AVERSION = 2.5         # higher = the prior portfolio is assumed to be more risk-averse
# Optional forward views, in annual total return (0.12 = 12%). These override the equilibrium
# drift for that ticker. Leave empty to use equilibrium returns only.
FORWARD_VIEWS = {
    # "NVDA": 0.14,
    # "HDV": 0.06,
}

# ---- Bayes-Stein shrinkage ----
# T = how many independent observations the expected-return estimate is effectively based on.
#   None -> historical mode uses the monthly-equivalent count (T * 12 / periods, e.g. 81 for
#           seven years of daily data: daily means are not 1,710 independent draws).
#           Forward mode uses the full window: the simulated means are model outputs, so
#           shrinking them as if T were small would discard the model's information (they
#           still carry roughly 0.3-0.4% Monte Carlo noise on 2,000 paths).
# Set a number to override both. Lower T = stronger shrinkage toward the min-variance return.
BS_EFFECTIVE_OBS = None

# ---- Allocation architecture ----
# 'forward'    : equilibrium drift -> Bates Monte Carlo -> Bayes-Stein (original pipeline)
# 'historical' : sample means + the covariance estimator -> Bayes-Stein ("pure" BS)
ALLOCATION_MODE = "forward"

# Bayes-Stein variant:
#   'jorion'  Jorion (1986): unbiased Sigma (T/(T-N-2)), target = min-variance return
#   'classic' the previous version (Sigma as estimated); kept for comparison
BS_METHOD = "jorion"

# Correlation estimator, applied BEFORE the shrinkage:
#   'ledoit_wolf' constant-correlation shrinkage (default)
#   'rmt'         Marchenko-Pastur eigenvalue clipping (same cleaner as src/covariance_cleaning.py)
#   'sample'      raw sample matrix
COV_ESTIMATOR = "ledoit_wolf"

# Sector-first allocation. None = one global optimization (no sleeves).
#   'optimize'  stage 1 solves the budgets from equal-weight sector portfolios
#   dict        your own budgets, e.g. {"Information Technology": 0.28, "Health Care": 0.16, ...}
# Every sleeve in the universe needs a key; missing sleeves get 0% (and are listed). Budgets are
# applied first: each sleeve's assets must sum to exactly its budget.
SECTOR_ALLOCATION = {
    "Information Technology": 0.2095, "Health Care": 0.0975, "Industrials": 0.0450,
    "Communication Services": 0.1158, "Energy": 0.0350, "Materials": 0.0250,
    "Consumer Discretionary": 0.0250, "Consumer Staples": 0.0830,
    "Financials": 0.0529, "Real Estate": 0.0113, "Broad Equity (ETF)": 0.3,
}
SECTOR_LOOKUP = True        # look up sectors on Yahoo for tickers missing from SECTOR_MAP
MAX_SECTOR_WEIGHT = 0.35    # cap on one sleeve when stage 1 solves the budgets
MIN_SECTOR_WEIGHT = 0.01    # floor used only when stage 1 solves the budgets

# ---- Optimizer ----
OBJECTIVE = "max_sharpe"    # 'max_sharpe', 'utility' or 'min_variance'
MAX_WEIGHT = 0.05           # cap per position (0.05 = 5%)
MIN_WEIGHT = 0.007          # floor per position; 0 lets some tickers be dropped to 0%
OUTPUT_PREFIX = "bayes_stein"
SHOW_HISTORICAL_REFERENCE = True    # print/keep in-sample averages next to the forward ones

# ---- Contributions (dollars, not returns) ----
# Money added at the START of the given year, 1 = today. {1: 300_000, 2: 150_000} means
# 300k invested now and 150k twelve months from now. None or {} skips the money section.
CONTRIBUTIONS = {1: 300_000, 2: 150_000}
# ========================================================================

PARAM_COLS = ["v0", "theta", "kappa", "xi", "rho", "lam", "mu_j", "sig_j"]


# ----------------------------------------------------------------------
# Small numerical helpers
# ----------------------------------------------------------------------

def _make_psd(matrix, floor=1e-10):
    """Symmetrizes a matrix and clips negative eigenvalues so it is usable in Cholesky."""
    a = np.asarray(matrix, dtype=float)
    a = (a + a.T) / 2.0
    vals, vecs = np.linalg.eigh(a)
    if vals.min() > floor:
        return a
    vals = np.clip(vals, floor, None)
    out = vecs @ np.diag(vals) @ vecs.T
    return (out + out.T) / 2.0


def _feasible_start(lo, hi, total):
    """A starting point that already satisfies lo <= w <= hi and sum(w) = total."""
    x = np.asarray(lo, dtype=float).copy()
    slack = total - x.sum()
    room = hi - lo
    if slack <= 0:
        return x / x.sum() * total if x.sum() > 0 else x
    if room.sum() <= 1e-15:
        return x
    return x + slack * room / room.sum()


def _fit_bounds(values, lo, hi, total, max_iter=500):
    """Projects weights onto [lo, hi] and then shifts them to sum to `total`."""
    w = np.clip(np.asarray(values, dtype=float), lo, hi)
    for _ in range(max_iter):
        gap = total - w.sum()
        if abs(gap) < 1e-11:
            return w
        room = (hi - w) if gap > 0 else (w - lo)
        if room.sum() <= 1e-15:
            break
        w = np.clip(w + gap * room / room.sum(), lo, hi)
    return w / w.sum() * total if w.sum() > 0 else w


def _normalize(weights, max_w=None, min_w=None, total=1.0):
    """Clips to [min_w, max_w], removes dust, and rescales to exactly `total`."""
    w = pd.Series(weights, dtype=float).clip(lower=0.0)
    n = len(w)
    lo = np.zeros(n) if min_w is None else np.full(n, float(min_w))
    hi = np.full(n, total if max_w is None else min(float(max_w), total))
    return pd.Series(_fit_bounds(w.values, lo, hi, total), index=w.index)


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------

def download_prices(tickers, years, chunk_size=20):
    """
    Daily adjusted closes from Yahoo Finance, one column per ticker.

    Downloaded in small batches, because one bad symbol makes the whole yfinance request
    fail (a 70-name list came back with 9 empty columns that way). Failed batches are
    retried ticker by ticker; symbols Yahoo cannot serve land in
    prices.attrs["failed_downloads"] instead of disappearing silently.
    """
    import yfinance as yf
    period = f"{years + 1}y"
    uniq = list(dict.fromkeys(tickers))
    frames, failed = [], []

    def _extract(raw, batch):
        data = raw["Close"] if "Close" in raw else raw
        if isinstance(data, pd.Series):
            data = data.to_frame(batch[0])
        if data is None or data.empty:
            return None
        data = data.dropna(how="all")
        keep = [c for c in data.columns if data[c].notna().any()]
        return data[keep] if keep else None

    for i in range(0, len(uniq), chunk_size):
        batch = uniq[i:i + chunk_size]
        try:
            got = _extract(yf.download(batch, period=period, auto_adjust=True,
                                       progress=False, threads=False), batch)
        except Exception:
            got = None
        if got is not None:
            frames.append(got)
            failed += [t for t in batch if t not in got.columns]
        else:
            failed += batch

    retry, failed = list(failed), []
    for t in retry:
        try:
            got = _extract(yf.download(t, period=period, auto_adjust=True,
                                       progress=False, threads=False), [t])
        except Exception:
            got = None
        if got is not None and t in got.columns:
            frames.append(got[[t]])
        else:
            failed.append(t)

    if not frames:
        raise RuntimeError("Yahoo returned no price data for any ticker.")
    out = pd.concat(frames, axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    out.attrs["failed_downloads"] = failed
    return out.dropna(how="all")


def prepare_returns(prices, tickers, years, min_coverage, freq):
    """
    Simple returns over the last `years`, cleaned of data errors.

    Two things quietly produce impossible numbers if left alone:
      * bad prints and unadjusted splits. CHRD's Yahoo history jumps from $0.07 to $18.84
        in one day (a reverse split that was never back-adjusted). That single observation
        gives the asset a 3,915% annualized volatility, which the equilibrium drift turns
        into a 76,250% expected return and a Sharpe ratio of 19. Single-period moves beyond
        +/-RET_CLIP are treated as errors: replaced with a zero return and reported.
      * series that are broken rather than merely volatile: anything still above
        MAX_ANN_VOL after cleaning is dropped with a reason.

    Returns (returns, report), report = {"dropped": {ticker: reason}, "repaired": {ticker: n}}.
    """
    periods = 252 if freq == "daily" else 52
    report = {"dropped": {}, "repaired": {}}
    uniq = list(dict.fromkeys(tickers))
    cols = [t for t in uniq if t in prices.columns]
    for t in uniq:
        if t not in prices.columns:
            report["dropped"][t] = "no usable price data"
    if not cols:
        raise ValueError("None of the requested tickers returned price data.")

    px = prices[cols].astype(float).copy()
    px = px.loc[px.index >= (px.index.max() - pd.DateOffset(years=years))]
    px = px.where(px > 0)                       # zero / negative prints are data errors

    coverage = px.notna().mean()
    keep = []
    for t in cols:
        if coverage[t] < min_coverage:
            report["dropped"][t] = f"short history ({coverage[t]:.0%} of the window)"
        else:
            keep.append(t)
    if not keep:
        raise ValueError("No ticker has enough history in the lookback window.")
    px = px[keep].ffill()          # a missing print is a stale price, not a lost return

    if freq == "weekly":
        px = px.resample("W-FRI").last()
    ret = px / px.shift(1) - 1.0
    ret = ret.replace([np.inf, -np.inf], np.nan)

    # A split or bad-print day is replaced by zero, not clipped to +/-50%: leaving even a
    # 50% move in the sample roughly triples the measured variance of a normal series.
    extreme = ret.abs() > RET_CLIP
    for t in ret.columns:
        n = int(extreme[t].sum())
        if n > 0:
            report["repaired"][t] = n
    ret = ret.mask(extreme, 0.0)

    # After the forward fill the only gaps left are before a ticker's first print, so trim
    # them instead of inventing a flat 0% stretch that would understate its volatility.
    ret = ret.dropna()

    vol = ret.std() * np.sqrt(periods)
    for t in list(ret.columns):
        if not np.isfinite(vol[t]) or vol[t] > MAX_ANN_VOL:
            report["dropped"][t] = f"implausible volatility ({vol[t]:.0%} annualized)"
            ret = ret.drop(columns=t)
    if ret.shape[1] < 2:
        raise ValueError("Fewer than 2 usable tickers after cleaning.")
    return ret, report


def ledoit_wolf_correlation(returns):
    """
    Ledoit-Wolf shrinkage of the correlation matrix toward a constant-correlation target.
    Keeps each asset's own volatility and pulls only the noisy pairwise correlations in.
    Returns (correlation DataFrame, shrinkage intensity delta).
    """
    X = returns.values.astype(float)
    T, N = X.shape
    if N < 2:                                   # nothing to shrink with one asset
        return pd.DataFrame(np.eye(N), index=returns.columns, columns=returns.columns), 0.0
    sd = X.std(axis=0, ddof=1)
    sd = np.where(sd <= 0, 1.0, sd)
    Z = (X - X.mean(axis=0)) / sd
    S = (Z.T @ Z) / T                                   # sample correlation

    rbar = (S.sum() - np.trace(S)) / (N * (N - 1))
    F = np.full((N, N), rbar)
    np.fill_diagonal(F, 1.0)

    # Ledoit-Wolf (2003) optimal intensity for this target
    diffs = Z[:, :, None] * Z[:, None, :] - S[None, :, :]
    pi_hat = (diffs ** 2).sum() / T
    rho_hat = ((Z ** 2 - 1.0) ** 2).sum() / T
    off = ~np.eye(N, dtype=bool)
    gamma_hat = ((S - F) ** 2)[off].sum()
    delta = 0.0 if gamma_hat <= 0 else float(np.clip(((pi_hat - rho_hat) / gamma_hat) / T, 0.0, 1.0))

    C = _make_psd(delta * F + (1.0 - delta) * S)
    d = np.sqrt(np.diag(C))
    C = C / np.outer(d, d)
    np.fill_diagonal(C, 1.0)
    return pd.DataFrame(C, index=returns.columns, columns=returns.columns), delta


def rmt_clean_correlation(returns):
    """
    Marchenko-Pastur cleaning of the sample correlation matrix, ported from
    src/covariance_cleaning.py (detone=False, fit_sigma2=True, clip_noise=True).

    Eigenvalues above the noise band's upper edge are kept (market mode, sectors, factors).
    Eigenvalues inside the band are replaced by their average, preserving the trace. The
    matrix is rebuilt from the original eigenvectors and rescaled to a unit diagonal.
    """
    T, N = returns.shape
    X = (returns - returns.mean()) / returns.std()
    C = np.corrcoef(X.values, rowvar=False)

    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]

    q = N / T
    sigma2 = max(1.0 - vals[0] / N, 0.05)     # market mode absorbs part of total variance
    lam_plus = sigma2 * (1.0 + np.sqrt(q)) ** 2

    noise = vals <= lam_plus
    cleaned = vals.copy()
    if noise.any():
        cleaned[noise] = vals[noise].mean()

    C_clean = (vecs * cleaned) @ vecs.T
    d = np.sqrt(np.clip(np.diag(C_clean), 1e-12, None))
    C_clean = C_clean / np.outer(d, d)
    C_clean = (C_clean + C_clean.T) / 2.0
    np.fill_diagonal(C_clean, 1.0)

    info = {"method": "rmt", "N": N, "T": T, "q": float(q), "sigma2": float(sigma2),
            "lam_plus": float(lam_plus), "n_signal": int((~noise).sum()),
            "top_eig_share": float(vals[0] / N),
            "top_eigenvalues": np.round(vals[:10], 2).tolist()}
    return pd.DataFrame(C_clean, index=returns.columns, columns=returns.columns), info


def estimate_correlation(returns, method):
    """Correlation matrix from the chosen estimator, with its diagnostics."""
    if method == "ledoit_wolf":
        corr, delta = ledoit_wolf_correlation(returns)
        return corr, {"method": "ledoit_wolf", "delta": float(delta)}
    if method == "rmt":
        return rmt_clean_correlation(returns)
    if method == "sample":
        return returns.corr(), {"method": "sample"}
    raise ValueError(f"Unknown COV_ESTIMATOR '{method}'; use ledoit_wolf, rmt or sample.")


def covariance_from_correlation(corr, vols):
    """Sigma = D C D, with each asset keeping its own volatility."""
    v = vols.reindex(corr.index).values
    return pd.DataFrame(corr.values * np.outer(v, v), index=corr.index, columns=corr.columns)


# ----------------------------------------------------------------------
# Monte Carlo engine (Bates: Heston stochastic volatility + Merton jumps)
# Calibration uses history only for the RISK dynamics; the expected return is passed in.
# ----------------------------------------------------------------------

def _calibrate_one(x, periods, jump_z, rv_window, ewma_lambda):
    """x = array of log returns for one asset."""
    T = len(x)
    dt = 1.0 / periods
    years = T * dt
    s = pd.Series(x)

    # 1) Jumps: moves far bigger than the recent typical move (robust trailing scale)
    glob_med = s.median()
    glob_mad = max((s - glob_med).abs().median() * 1.4826, 1e-8)
    med = s.rolling(63, min_periods=20).median().shift(1).fillna(glob_med)
    dev = (s - med).abs()
    mad = (dev.rolling(63, min_periods=20).median().shift(1) * 1.4826).fillna(glob_mad).clip(lower=1e-8)
    z = (dev / mad).values
    is_jump = z > jump_z
    max_jumps = int(0.03 * T)
    if is_jump.sum() > max_jumps:
        is_jump = z >= (np.sort(z)[::-1][max_jumps - 1] if max_jumps > 0 else np.inf)

    if is_jump.sum() >= 3:
        xj = x[is_jump]
        lam = min(is_jump.sum() / years, 20.0)
        mu_j = float(xj.mean())
        sig_j = float(max(xj.std(ddof=1), 0.01))
    else:
        lam, mu_j, sig_j = 0.0, 0.0, 0.01

    # 2) Diffusive part: demeaned returns with jump days removed
    x_d = x - x[~is_jump].mean()
    x_d[is_jump] = 0.0

    # 3) Variance process from block realized variance
    nb = T // rv_window
    delta = rv_window * dt
    xb = x_d[:nb * rv_window].reshape(nb, rv_window)
    rv = (xb ** 2).sum(axis=1) / delta
    ret_b = xb.sum(axis=1)
    theta = float(max(rv.mean(), 1e-6))

    if nb >= 8 and rv.std() > 0:
        b = float(np.clip(np.polyfit(rv[:-1], rv[1:], 1)[0], 0.1, 0.99))
        kappa = float(np.clip(-np.log(b) / delta, 0.5, 20.0))
        e = rv[1:] - (theta + b * (rv[:-1] - theta))
        noise_var = 2.0 * np.mean(rv ** 2) / rv_window * (1.0 + b ** 2)
        var_true = max(e.var() - noise_var, 0.1 * e.var())
        xi = float(np.clip(np.sqrt(var_true / (theta * delta)), 0.05,
                           max(np.sqrt(2.0 * kappa * theta), 0.06)))
        dv = rv[1:] - rv[:-1]
        c = np.corrcoef(ret_b[1:], dv)[0, 1]
        rho = float(np.clip(c if np.isfinite(c) else -0.5, -0.95, 0.3))
    else:
        kappa, rho = 3.0, -0.5
        xi = float(min(0.5, np.sqrt(2.0 * kappa * theta)))

    # 4) Current variance state
    ew = pd.Series(x_d ** 2).ewm(alpha=1.0 - ewma_lambda, adjust=False).mean().iloc[-1] * periods
    v0 = float(np.clip(ew, 0.2 * theta, 5.0 * theta))

    return {"v0": v0, "theta": theta, "kappa": kappa, "xi": xi, "rho": rho,
            "lam": float(lam), "mu_j": mu_j, "sig_j": sig_j}


def calibrate_bates(returns_df, periods, jump_z=4.0, ewma_lambda=0.94):
    """Per-asset Bates parameters from a DataFrame of simple returns."""
    rv_window = 21 if periods >= 200 else 4
    rows = {}
    for col in returns_df.columns:
        x = np.log1p(returns_df[col].dropna().values)
        rows[col] = _calibrate_one(x, periods, jump_z, rv_window, ewma_lambda)
    return pd.DataFrame.from_dict(rows, orient="index")[PARAM_COLS]


def simulate_bates(params, corr, drift, periods, years, n_paths, seed=42, weight_sets=None,
                   return_cov=True, return_cagr=True):
    """
    Simulates n_paths futures for all assets at once.

    drift        length-N expected ANNUAL simple return per asset (supplied, never estimated here)
    weight_sets  optional {name: length-N weights}, each held constant (rebalanced each step)
    return_cov / return_cagr
                 switch off the per-asset statistics a caller does not need (the covariance
                 accumulation dominates the loop cost)

    Returns {"cov": annualized covariance of simulated returns,
             "mean_annual": per-asset expected annual simple return (from log moments),
             "cagr_annual": per-asset mean CAGR of each path, i.e. geometric growth,
             "cagr_median": per-asset median CAGR of each path,
             "portfolios": {name: array (n_paths, steps) of simple portfolio returns}}
    """
    N = len(params)
    steps = int(round(years * periods))
    dt = 1.0 / periods
    sq = np.sqrt(dt)
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(_make_psd(np.asarray(corr)) + 1e-10 * np.eye(N))

    v0, theta, kappa = params["v0"].values, params["theta"].values, params["kappa"].values
    xi, rho = params["xi"].values, params["rho"].values
    lam, mu_j, sig_j = params["lam"].values, params["mu_j"].values, params["sig_j"].values
    k = np.exp(mu_j + 0.5 * sig_j ** 2) - 1.0            # average jump size (compensator)
    # drift is an ANNUAL SIMPLE return, so it enters as a log drift: E[exp(x)] = 1 + drift.
    comp = np.log1p(np.asarray(drift, dtype=float)) - lam * k
    srho = np.sqrt(1.0 - rho ** 2)

    W = {name: np.asarray(wv, dtype=float) for name, wv in (weight_sets or {}).items()}
    port = {name: np.empty((n_paths, steps), dtype=np.float32) for name in W}
    v = np.tile(v0, (n_paths, 1))
    sum_r = np.zeros(N)
    sum_rr = np.zeros((N, N))
    sum_x = np.zeros(N)
    sum_xx = np.zeros(N)
    log_growth = np.zeros((n_paths, N)) if return_cagr else None

    for t in range(steps):
        vp = np.maximum(v, 0.0)                          # full-truncation Euler scheme
        sv = np.sqrt(vp)
        Z = rng.standard_normal((n_paths, N)) @ L.T      # correlated price shocks
        Zv = rho * Z + srho * rng.standard_normal((n_paths, N))
        nj = rng.poisson(lam * dt, size=(n_paths, N))
        J = nj * mu_j + np.sqrt(nj) * sig_j * rng.standard_normal((n_paths, N))
        x = (comp - 0.5 * vp) * dt + sv * sq * Z + J     # log return
        v = v + kappa * (theta - vp) * dt + xi * sv * sq * Zv
        R = np.expm1(x)                                  # simple return
        if return_cov:
            sum_r += R.sum(axis=0)
            sum_rr += R.T @ R
            sum_x += x.sum(axis=0)
            sum_xx += (x * x).sum(axis=0)
        if return_cagr:
            log_growth += np.log1p(R)                    # per-path, per-asset cumulative growth
        for name, wv in W.items():
            port[name][:, t] = R @ wv

    out = {"portfolios": port}
    if return_cov:
        M = n_paths * steps
        mean = sum_r / M
        m1 = sum_x / M
        v1 = np.maximum(sum_xx / M - m1 ** 2, 0.0)
        # E[annual simple return] implied by the simulated log returns: exact for iid
        # lognormal steps, a moment match otherwise (stochastic volatility makes steps
        # dependent, so this is an approximation, not an identity).
        out["mean_annual"] = np.exp(periods * m1 + 0.5 * periods * v1) - 1.0
        out["cov"] = (sum_rr / M - np.outer(mean, mean)) * periods
    if return_cagr:
        cagr = np.exp(log_growth / years) - 1.0          # path CAGR over the full horizon
        out["cagr_annual"] = cagr.mean(axis=0)
        out["cagr_median"] = np.median(cagr, axis=0)
    return out


# ----------------------------------------------------------------------
# GARCH engine: GARCH(1,1) variance with Student-t innovations
# Same inputs and outputs as simulate_bates, so SIM_ENGINE can swap them freely.
# ----------------------------------------------------------------------

GARCH_COLS = ["omega", "alpha", "beta", "nu", "v0", "uncond", "persistence"]


def _fit_garch_ab(x, nu):
    """MLE of (alpha, beta) for one demeaned log-return series at a fixed innovation dof.

    Variance targeting: omega = unconditional variance * (1 - alpha - beta), so the fitted
    process has exactly the sample's unconditional variance and only two free parameters.
    The recursion is run with scipy.signal.lfilter (an AR(1) filter on alpha*x^2), which
    keeps a full-sample likelihood cheap enough to fit every asset.
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    x2 = x ** 2
    T = len(x)
    uncond = float(x2.mean())
    if not np.isfinite(uncond) or uncond <= 0:
        uncond = 1e-8

    prev = np.empty(T)
    prev[0] = uncond
    prev[1:] = x2[:-1]

    def nll(alpha, beta):
        if alpha + beta >= 0.999:
            return 1e10
        omega = uncond * (1.0 - alpha - beta)
        v = lfilter([1.0], [1.0, -beta], omega + alpha * prev, zi=[beta * uncond])[0]
        v = np.maximum(v, 1e-12)
        if np.isinf(nu):
            return float(0.5 * np.sum(np.log(2.0 * np.pi * v) + x2 / v))
        c = gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log(np.pi * (nu - 2.0))
        return float(-np.sum(c - 0.5 * np.log(v)
                             - 0.5 * (nu + 1.0) * np.log1p(x2 / (v * (nu - 2.0)))))

    res = minimize(lambda p: nll(p[0], p[1]), [0.06, 0.92], method="L-BFGS-B",
                   bounds=[(1e-4, 0.45), (0.50, 0.998)],
                   options={"maxiter": 60, "ftol": 1e-11})
    return float(res.x[0]), float(res.x[1]), float(res.fun)


def calibrate_garch(returns_df, periods, nu_grid=None):
    """
    Per-asset GARCH(1,1) parameters from a DataFrame of simple returns.

    One innovation dof is shared by every asset: alpha/beta are fitted for each candidate
    dof, the pooled log-likelihood picks the dof, and the per-asset fits at that dof are kept.
    A shared dof is what makes the simulated shocks a multivariate Student-t (common tail
    events), and it keeps the simulation to one chi-square draw per path per step.
    """
    nu_grid = GARCH_NU_GRID if nu_grid is None else nu_grid
    logs = {c: np.log1p(returns_df[c].dropna().values) for c in returns_df.columns}
    fits, pooled = {}, {nu: 0.0 for nu in nu_grid}
    for c, x in logs.items():
        fits[c] = {}
        for nu in nu_grid:
            alpha, beta, nll = _fit_garch_ab(x, nu)
            fits[c][nu] = (alpha, beta)
            pooled[nu] += nll
    best_nu = min(pooled, key=pooled.get)

    rows = {}
    for c, x in logs.items():
        alpha, beta = fits[c][best_nu]
        xc = x - x.mean()
        uncond = float(np.mean(xc ** 2)) or 1e-8
        prev = np.empty(len(xc))
        prev[0] = uncond
        prev[1:] = xc[:-1] ** 2
        v = lfilter([1.0], [1.0, -beta], uncond * (1.0 - alpha - beta) + alpha * prev,
                    zi=[beta * uncond])[0]
        rows[c] = {"omega": uncond * (1.0 - alpha - beta) * periods,
                   "alpha": alpha, "beta": beta, "nu": float(best_nu),
                   "v0": float(max(v[-1], 1e-10)) * periods,
                   "uncond": uncond * periods, "persistence": alpha + beta}
    return pd.DataFrame.from_dict(rows, orient="index")[GARCH_COLS]


def simulate_garch(params, corr, drift, periods, years, n_paths, seed=42, weight_sets=None,
                   return_cov=True, return_cagr=True):
    """
    Simulates GARCH(1,1) paths with constant conditional correlation.

    Each asset follows its own variance recursion,
        v_{t+1} = omega + alpha * v_t * eps_t^2 + beta * v_t,
    and the standardized shocks eps are correlated through `corr` (the cleaned matrix).
    Innovations are Student-t with the shared fitted dof (Gaussian if it is infinite), so
    the unconditional variance is preserved and joint tail events are possible. Same
    arguments and return keys as simulate_bates.
    """
    N = len(params)
    steps = int(round(years * periods))
    dt = 1.0 / periods
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(_make_psd(np.asarray(corr)) + 1e-10 * np.eye(N))

    omega = params["omega"].values
    alpha = params["alpha"].values
    beta = params["beta"].values
    nu = float(params["nu"].iloc[0])
    comp = np.log1p(np.asarray(drift, dtype=float))

    W = {name: np.asarray(wv, dtype=float) for name, wv in (weight_sets or {}).items()}
    port = {name: np.empty((n_paths, steps), dtype=np.float32) for name in W}
    v = np.tile(params["v0"].values, (n_paths, 1))
    sum_r = np.zeros(N)
    sum_rr = np.zeros((N, N))
    sum_x = np.zeros(N)
    sum_xx = np.zeros(N)
    log_growth = np.zeros((n_paths, N)) if return_cagr else None

    for t in range(steps):
        Z = rng.standard_normal((n_paths, N))
        if np.isfinite(nu):
            # one chi-square per path per step: multivariate t, standardized to unit variance
            g = rng.standard_gamma(nu / 2.0, size=(n_paths, 1))
            Z = Z * np.sqrt((nu - 2.0) / (2.0 * g))
        E = Z @ L.T                                   # correlated, unit-variance shocks
        x = (comp - 0.5 * v) * dt + np.sqrt(np.maximum(v, 0.0) * dt) * E
        v = omega + alpha * v * E ** 2 + beta * v
        R = np.expm1(x)
        if return_cov:
            sum_r += R.sum(axis=0)
            sum_rr += R.T @ R
            sum_x += x.sum(axis=0)
            sum_xx += (x * x).sum(axis=0)
        if return_cagr:
            log_growth += np.log1p(R)
        for name, wv in W.items():
            port[name][:, t] = R @ wv

    out = {"portfolios": port}
    if return_cov:
        M = n_paths * steps
        mean = sum_r / M
        m1 = sum_x / M
        v1 = np.maximum(sum_xx / M - m1 ** 2, 0.0)
        out["mean_annual"] = np.exp(periods * m1 + 0.5 * periods * v1) - 1.0
        out["cov"] = (sum_rr / M - np.outer(mean, mean)) * periods
    if return_cagr:
        cagr = np.exp(log_growth / years) - 1.0
        out["cagr_annual"] = cagr.mean(axis=0)
        out["cagr_median"] = np.median(cagr, axis=0)
    return out


def calibrate_model(returns_df, periods):
    """Bates or GARCH parameters, depending on SIM_ENGINE."""
    if SIM_ENGINE == "garch":
        return calibrate_garch(returns_df, periods)
    return calibrate_bates(returns_df, periods, JUMP_Z)


def simulate_model(params, corr, drift, periods, years, n_paths, seed=42, weight_sets=None,
                   return_cov=True, return_cagr=True):
    """Routes to the engine selected by SIM_ENGINE (identical inputs and outputs)."""
    engine = simulate_garch if SIM_ENGINE == "garch" else simulate_bates
    return engine(params, corr, drift, periods, years, n_paths, seed, weight_sets,
                  return_cov, return_cagr)


def mc_metrics(R, rf, periods, years, n_batches=10):
    """Path statistics from simulated portfolio returns (paths x steps)."""
    R = np.asarray(R, dtype=float)
    rf_p = rf / periods
    logw = np.log1p(R).sum(axis=1)
    m_ann = float(logw.mean() / years)
    s2_ann = float(logw.var(ddof=1) / years)
    # Expected annual SIMPLE return implied by the path log returns (exact for lognormal,
    # moment-matched otherwise). It is the figure comparable to the model's expected return.
    ann_ret = float(np.exp(m_ann + 0.5 * s2_ann) - 1.0)
    vol = R.std() * np.sqrt(periods)
    dd = np.sqrt((np.minimum(R - rf_p, 0.0) ** 2).mean()) * np.sqrt(periods)
    batches = np.array_split(np.arange(R.shape[0]), n_batches)
    sharpes = np.array([(R[i].mean() * periods - rf) / (R[i].std() * np.sqrt(periods))
                        for i in batches if len(i) > 1])
    se = float(sharpes.std(ddof=1) / np.sqrt(len(sharpes))) if len(sharpes) > 1 else float("nan")
    cagr = np.exp(logw / years) - 1.0
    # Start the curve at the initial capital, otherwise a loss in the first period is
    # invisible to the drawdown (its peak is already the post-loss value).
    curve = np.concatenate([np.ones((R.shape[0], 1)), np.cumprod(1.0 + R, axis=1)], axis=1)
    peakpath = np.maximum.accumulate(curve, axis=1)
    drawdowns = (curve / peakpath - 1.0).min(axis=1)
    return {
        "return": float(ann_ret), "vol": float(vol), "downside": float(dd),
        "sharpe": float((ann_ret - rf) / vol), "sharpe_se": se,
        "sortino": float((ann_ret - rf) / dd) if dd > 0 else float("nan"),
        "mean_cagr": float(cagr.mean()), "median_cagr": float(np.median(cagr)),
        "p5_cagr": float(np.percentile(cagr, 5)), "p95_cagr": float(np.percentile(cagr, 95)),
        "p_loss": float((logw < 0).mean()), "cagr": cagr,
        "median_maxdd": float(np.median(drawdowns)),
    }


def wealth_paths(R, contributions, periods):
    """Dollar value of a portfolio fed by contributions at the start of the given years."""
    R = np.asarray(R, dtype=float)
    paths, steps = R.shape
    contrib = {int(k): float(v) for k, v in (contributions or {}).items()}
    if 0 in contrib:                       # accept {0: ...} as "today" as well
        contrib[1] = contrib.get(1, 0.0) + contrib.pop(0)
    w = np.full(paths, contrib.get(1, 0.0))
    out = np.empty((paths, steps + 1))
    out[:, 0] = w
    for t in range(steps):
        w = w * (1.0 + R[:, t])
        if (t + 1) % periods == 0:         # start of the next year
            year = (t + 1) // periods + 1
            if year <= steps // periods:   # money after the horizon is never invested
                w = w + contrib.get(year, 0.0)
        out[:, t + 1] = w
    return out, contrib


def wealth_metrics(path, contrib, periods, years):
    """Terminal-value distribution and the median path for a set of contribution flows."""
    terminal = path[:, -1]
    invested = float(sum(v for y, v in contrib.items() if y <= years))
    median = float(np.median(terminal))
    return {
        "invested": invested, "median": median, "mean": float(terminal.mean()),
        "p5": float(np.percentile(terminal, 5)),
        "p95": float(np.percentile(terminal, 95)),
        "p_below": float((terminal < invested).mean()),
        "multiple": median / invested if invested else float("nan"),
        "years": [float(np.median(path[:, min(y * periods, path.shape[1] - 1)]))
                  for y in range(1, years + 1)],
    }


# ----------------------------------------------------------------------
# Forward-looking expected returns
# ----------------------------------------------------------------------

def prior_weights(index):
    """The portfolio used to back out equilibrium returns."""
    if isinstance(PRIOR_WEIGHTS, dict):
        w = pd.Series(PRIOR_WEIGHTS, dtype=float).reindex(index).fillna(0.0)
        if w.sum() <= 0:
            raise ValueError("PRIOR_WEIGHTS dict has none of the portfolio's tickers.")
        return w / w.sum()
    return pd.Series(1.0 / len(index), index=index)


def forward_drift(cov_forward, w_prior):
    """
    Market-implied (equilibrium) expected returns: the drift that would make the prior
    portfolio mean-variance optimal at RISK_AVERSION. No historical averages involved.
    """
    names = list(cov_forward.index)
    drift = RISK_FREE_RATE + RISK_AVERSION * (cov_forward.values @ w_prior.reindex(names).values)
    mu = pd.Series(drift, index=names)

    # Guard rail: a near-singular covariance can imply absurd returns even on clean data.
    # Clip into a defensible band and name the tickers, instead of printing 76,000%.
    outside = mu[(mu < MAX_EXPECTED_LOSS) | (mu > MAX_EXPECTED_RETURN)]
    if len(outside):
        clipped = outside.clip(MAX_EXPECTED_LOSS, MAX_EXPECTED_RETURN)
        print(f"  - Clamped {len(outside)} equilibrium return(s) into "
              f"[{MAX_EXPECTED_LOSS:.0%}, {MAX_EXPECTED_RETURN:.0%}]: "
              + ", ".join(f"{t} {v:.0%}->{c:.0%}"
                          for t, v, c in zip(outside.index, outside.values, clipped.values)))
    mu = mu.clip(MAX_EXPECTED_LOSS, MAX_EXPECTED_RETURN)

    for ticker, view in (FORWARD_VIEWS or {}).items():
        if ticker in mu.index:
            mu[ticker] = float(view)
        else:
            print(f"  - Note: view for '{ticker}' ignored (not in the portfolio universe).")
    return mu


# ----------------------------------------------------------------------
# Bayes-Stein shrinkage (Jorion 1986)
# ----------------------------------------------------------------------

def bayes_stein(mu, cov, n_obs, method="jorion"):
    """
    Jorion (1986) Bayes-Stein shrinkage toward the minimum-variance portfolio return.

        Sigma_hat = T / (T - N - 2) * Sigma        (unbiased, Jorion's estimator)
        mu0       = (1' Sigma_hat^-1 mu) / (1' Sigma_hat^-1 1)
        phi       = (N + 2) / ((N + 2) + T * (mu - mu0)' Sigma_hat^-1 (mu - mu0))
        mu_bs     = (1 - phi) * mu + phi * mu0

    phi is the weight given to the shrinkage target: 0 = trust the estimates completely,
    1 = ignore them. The quadratic form is how far the estimates sit from the target in risk
    units, so widely dispersed or aggressively optimistic returns get pulled in harder.

    method 'jorion' applies the unbiased covariance scaling; 'classic' uses Sigma as given
    (the previous behaviour, kept so the two can be compared).
    """
    names = list(cov.index)
    m = mu.reindex(names).values.astype(float)
    N = len(names)
    S = _make_psd(cov.values)

    if method == "jorion":
        if n_obs <= N + 2:
            raise ValueError(f"Jorion needs T > N + 2 (have T={n_obs}, N={N}); "
                             "use BS_METHOD='classic' or a longer window.")
        S = S * (n_obs / (n_obs - N - 2.0))
    elif method != "classic":
        raise ValueError(f"Unknown BS_METHOD '{method}'; use jorion or classic.")

    S_inv = np.linalg.pinv(S)
    ones = np.ones(N)
    mu0 = float(ones @ S_inv @ m / (ones @ S_inv @ ones))
    dev = m - mu0
    stat = float(dev @ S_inv @ dev)

    phi = (N + 2.0) / ((N + 2.0) + n_obs * stat) if stat > 0 else 1.0
    phi = float(np.clip(phi, 0.0, 1.0))
    mu_bs = (1.0 - phi) * m + phi * mu0
    return pd.Series(mu_bs, index=names), mu0, phi


# ----------------------------------------------------------------------
# Optimization
# ----------------------------------------------------------------------

def optimize_weights(mu, cov, max_w, min_w, objective, risk_aversion, rf,
                     total=1.0, bounds=None):
    """
    Long-only weights that maximize Sharpe (or utility), or minimize variance.

    total   what the weights must add up to: 1.0 for the whole book, or a sleeve's budget
    bounds  optional per-asset (lo, hi) list; defaults to [(min_w, max_w)] * N
    """
    n = len(mu)
    if bounds is None:
        if max_w * n < total - 1e-9:
            raise ValueError(f"MAX_WEIGHT={max_w} is too small for {n} assets to reach "
                             f"{total:.0%} (need >= {total / n:.3f}).")
        if min_w * n > total + 1e-9:
            raise ValueError(f"MIN_WEIGHT={min_w} is too large for {n} assets "
                             f"(total minimum {min_w * n:.0%} > {total:.0%}).")
        bounds = [(min_w, max_w)] * n

    S, m = cov.values, mu.values
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    if hi.sum() < total - 1e-9:
        raise ValueError(f"Upper bounds only allow {hi.sum():.0%} of the {total:.0%} budget.")
    x0 = _feasible_start(lo, hi, total)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - total}]

    if objective == "min_variance":
        f = lambda w: w @ S @ w
        jac = lambda w: 2 * S @ w
    elif objective == "utility":
        f = lambda w: -(m @ w - 0.5 * risk_aversion * (w @ S @ w))
        jac = lambda w: -(m - risk_aversion * (S @ w))
    else:  # max_sharpe
        def f(w):
            return -((m @ w - rf * total) / np.sqrt(w @ S @ w))

        def jac(w):
            sd = np.sqrt(w @ S @ w)
            return -(m / sd - (m @ w - rf * total) * (S @ w) / sd ** 3)

    res = minimize(f, x0, jac=jac, bounds=list(zip(lo, hi)), constraints=cons,
                   method="SLSQP", options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        print(f"  - Warning: optimizer message: {res.message}")
    w = pd.Series(np.clip(res.x, 0.0, None), index=cov.index)
    if w.sum() <= 0:
        return pd.Series(total / n, index=cov.index)
    return pd.Series(_fit_bounds(w.values, lo, hi, total), index=cov.index)


# ----------------------------------------------------------------------
# Sector / industry sleeves
# ----------------------------------------------------------------------

def resolve_sectors(tickers, asset_type):
    """
    Ticker -> sleeve label. SECTOR_MAP first, then the cached lookup file, then Yahoo's
    sector field for anything new. Unresolved names go to "Unclassified" (stocks) or
    "Broad Equity (ETF)" (funds), and are named in the output so they can be mapped.
    """
    cache_path = f"{OUTPUT_PREFIX}_sector_map.csv"
    try:
        cached = pd.read_csv(cache_path)
        cache = dict(zip(cached["Ticker"].astype(str), cached["Sector"].astype(str)))
    except Exception:
        cache = {}

    resolved, missing = {}, []
    for t in tickers:
        label = SECTOR_MAP.get(t) or cache.get(t)
        if isinstance(label, str) and label:
            resolved[t] = label
        else:
            missing.append(t)

    fetched = {}
    if missing and SECTOR_LOOKUP:
        import yfinance as yf
        for t in missing:
            try:
                info = yf.Ticker(t).info or {}
            except Exception:
                info = {}
            label = YAHOO_TO_GICS.get(str(info.get("sector") or "").strip())
            if label:
                fetched[t] = label

    unknown = []
    for t in missing:
        label = fetched.get(t) or ("Broad Equity (ETF)" if asset_type.get(t) == "ETF"
                                   else "Unclassified")
        resolved[t] = label
        if label == "Unclassified":
            unknown.append(t)
    if fetched:
        try:
            pd.DataFrame({"Ticker": list(resolved),
                          "Sector": [resolved[t] for t in resolved]}).to_csv(cache_path,
                                                                           index=False)
        except Exception:
            pass
    if unknown:
        print(f"  - {len(unknown)} ticker(s) not in SECTOR_MAP and not found on Yahoo: "
              + ", ".join(unknown[:12]) + ("..." if len(unknown) > 12 else ""))
        print("    they are in 'Unclassified' and get no budget; add them to SECTOR_MAP.")
    return pd.Series(resolved).reindex(tickers)


def _canonical_sleeve(label, names):
    """Maps a budget key onto a sleeve label: exact, Yahoo/GICS alias, or case-insensitive."""
    key = str(label).strip()
    if key in names:
        return key, True
    alias = YAHOO_TO_GICS.get(key)
    if alias in names:
        return alias, True
    lowered = {n.lower(): n for n in names}
    if key.lower() in lowered:
        return lowered[key.lower()], True
    for yahoo, gics in YAHOO_TO_GICS.items():
        if key.lower() == yahoo.lower() and gics in names:
            return gics, True
    broad = [n for n in names if "broad equity" in n.lower() or n.lower() == "etf"]
    if broad and key.lower() in ("etf", "broad equity", "core equity", "broad equity etf"):
        return broad[0], True
    return key, False


def sector_budgets(returns, sectors, n_obs, periods, forward):
    """Stage 1: every sleeve's total weight, either from the config dict or optimized."""
    names = [s for s in dict.fromkeys(sectors.reindex(returns.columns))
             if isinstance(s, str) and s]
    counts = sectors.value_counts()

    if isinstance(SECTOR_ALLOCATION, dict):
        # Keys are matched against the sleeves exactly, then through the Yahoo/GICS aliases
        # ("Technology" -> "Information Technology", "ETF" -> "Broad Equity (ETF)"), then
        # case-insensitively. Nothing is silently dropped: unmatched keys are listed, and a
        # dict that matches no sleeve at all stops the run instead of producing 0% everywhere.
        merged, unknown = {}, []
        for key, value in SECTOR_ALLOCATION.items():
            name, ok = _canonical_sleeve(key, names)
            if not ok:
                unknown.append(str(key))
                continue
            merged[name] = merged.get(name, 0.0) + float(value)
        if unknown:
            print(f"  - {len(unknown)} budget key(s) did not match a sleeve: "
                  + ", ".join(unknown))
        if not merged:
            raise ValueError("SECTOR_ALLOCATION matches none of the sleeves in this universe. "
                             "Use one of: " + ", ".join(names))
        budgets = pd.Series(merged).reindex(names).fillna(0.0).clip(lower=0.0)
        total = float(budgets.sum())
        if total <= 0:
            raise ValueError("SECTOR_ALLOCATION has no positive weight on this universe's "
                             "sleeves.")
        if abs(total - 1.0) > 1e-9:
            print(f"  - budgets total {total:.1%}; rescaled to 100%")
        budgets = budgets / total
        for s in names:
            if budgets[s] <= 0:
                print(f"  - {s}: no budget -> {counts.get(s, 0)} name(s) get 0%")
        return budgets, "fixed in config (renormalized over this universe)"

    agg = pd.DataFrame({s: returns[[t for t in returns.columns if sectors[t] == s]].mean(axis=1)
                        for s in names})
    corr_s, _ = estimate_correlation(agg, COV_ESTIMATOR)
    cov_s = covariance_from_correlation(corr_s, agg.std() * np.sqrt(periods))
    mu_s = (forward_drift(cov_s, prior_weights(cov_s.index)) if forward
            else agg.mean() * periods)
    mu_s_bs, mu0_s, phi_s = bayes_stein(mu_s, cov_s, n_obs, BS_METHOD)
    caps = np.array([min(MAX_SECTOR_WEIGHT, counts.get(s, 0) * MAX_WEIGHT) for s in names])
    if caps.sum() < 1.0:
        raise ValueError(f"sector caps only reach {caps.sum():.0%} of the book; raise "
                         "MAX_SECTOR_WEIGHT or MAX_WEIGHT.")
    bounds = [(min(MIN_SECTOR_WEIGHT, c), c) for c in caps]
    w_s = optimize_weights(mu_s_bs, cov_s, float(caps.max()), 0.0, OBJECTIVE,
                           RISK_AVERSION, RISK_FREE_RATE, total=1.0, bounds=bounds)
    print(f"  - stage 1 solved on {len(names)} equal-weight sleeves: phi = {phi_s:.2f}, "
          f"target {mu0_s:.1%}")
    print(f"  - sleeve caps {MIN_SECTOR_WEIGHT:.0%}-{MAX_SECTOR_WEIGHT:.0%}, "
          f"then {MAX_WEIGHT:.0%} per asset")
    return w_s, "optimized from equal-weight sector portfolios"


def optimize_by_sector(mu, cov, sectors, budgets, max_w, min_w, objective,
                       risk_aversion, rf):
    """Stage 2: optimize each sleeve inside its fixed budget; returns (weights, notes)."""
    w = pd.Series(0.0, index=mu.index)
    notes = []
    for sector, budget in budgets.items():
        names = [t for t in mu.index if sectors.get(t) == sector]
        if not names:
            continue
        n = len(names)
        budget = float(budget)
        if budget <= 1e-12:
            notes.append((sector, n, 0.0, 0.0, "zero"))
            continue
        if budget > n * max_w + 1e-9:
            raise ValueError(
                f"Sleeve '{sector}' is {budget:.1%} of the book but its {n} name(s) can hold "
                f"at most {n * max_w:.1%} at MAX_WEIGHT={max_w:.0%}. Raise MAX_WEIGHT or cut "
                f"that budget.")
        lo = min(min_w, 0.90 * budget / n)
        hi = max(min(max_w, budget), budget / n)
        lo = min(lo, hi)
        ww = optimize_weights(mu[names], cov.loc[names, names], hi, lo, objective,
                              risk_aversion, rf, total=budget, bounds=[(lo, hi)] * n)
        w[names] = ww.values
        notes.append((sector, n, lo, hi, "scaled" if lo < min_w - 1e-12 else ""))
    return w, notes


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def _section(title, width=80):
    print(f"\n{'=' * width}\n {title.upper()}\n{'=' * width}")


def realized_stats(returns, rf, periods):
    """Annualized statistics for a realized return series (no simulation involved)."""
    r = np.asarray(returns, dtype=float)
    if r.size < 3:
        return None
    arith = float(np.mean(r) * periods)
    vol = float(np.std(r, ddof=1) * np.sqrt(periods))
    curve = np.cumprod(1.0 + r)
    path = np.concatenate([[1.0], curve])
    peak = np.maximum.accumulate(path)
    return {
        "return": arith,
        "vol": vol,
        "cagr": float(curve[-1] ** (periods / len(r)) - 1.0) if curve[-1] > 0 else float("nan"),
        "max_dd": float(np.min(path / peak - 1.0)),
        "sharpe": (arith - rf) / vol if vol > 0 else float("nan"),
    }


def benchmark_series(years, freq, index=None):
    """S&P 500 proxy over the same window, or None if it cannot be fetched."""
    try:
        px = download_prices([BENCHMARK], years)
        if BENCHMARK not in px.columns:
            return None
        s = px[BENCHMARK].astype(float)
        s = s[s > 0].dropna()
        s = s.loc[s.index >= (s.index.max() - pd.DateOffset(years=years))]
        if freq == "weekly":
            s = s.resample("W-FRI").last()
        r = (s / s.shift(1) - 1.0).dropna().clip(-RET_CLIP, RET_CLIP)
    except Exception:
        return None
    if len(r) < 3:
        return None
    return r.reindex(index).dropna() if index is not None else r


def _holdings_header(raw_label, cagr_label):
    head = (f"  {'TICKER':<7}{'WEIGHT':>8}{raw_label:>9}{'BS RET':>9}"
            f"{cagr_label:>9}{'VOL':>7}{'RISK':>7}")
    return head + (f"{'HIST':>8}" if SHOW_HISTORICAL_REFERENCE else "")


def _holding_line(ticker, row):
    line = (f"  {ticker:<7}{row['Weight']:>8.1%}{row['MC_Return']:>9.1%}"
            f"{row['BS_Return']:>9.1%}{row['MC_CAGR']:>9.1%}"
            f"{row['AnnVol']:>7.0%}{row['RiskShare']:>7.1%}")
    if "Hist_Return_ref" in row.index:
        line += f"{row['Hist_Return_ref']:>8.1%}"
    return line


def _allocation_block(table, label, raw_label="MC RET", cagr_label="MC CAGR"):
    block = table[(table["Type"] == label) & (table["Weight"] > 0)].sort_values(
        "Weight", ascending=False, kind="mergesort")
    if block.empty:
        return
    print(f"\n  {label}s: {len(block)} holdings, {block['Weight'].sum():.1%} of the portfolio")
    print(_holdings_header(raw_label, cagr_label))
    for ticker, row in block.iterrows():
        print(_holding_line(ticker, row))


def _sector_block(table, sector, target, raw_label, cagr_label):
    block = table[table["Sector"] == sector].sort_values("Weight", ascending=False,
                                                          kind="mergesort")
    if block.empty:
        return
    held = block[block["Weight"] > 0]
    print(f"\n  {sector} | target {target:.1%} | actual {block['Weight'].sum():.1%} "
          f"| {len(held)} of {len(block)} names")
    if held.empty:
        print("    (no weight: no budget)")
        return
    print(_holdings_header(raw_label, cagr_label))
    for ticker, row in held.iterrows():
        print(_holding_line(ticker, row))


def _sector_summary(table, budgets, cov, rf):
    rows = []
    for sector, target in budgets.sort_values(ascending=False).items():
        block = table[table["Sector"] == sector]
        if block.empty:
            continue
        wv = block["Weight"].values
        actual = float(wv.sum())
        ret = float(wv @ block["BS_Return"].values) / actual if actual > 0 else 0.0
        # Per-unit sleeve statistics: the same weights renormalized to 100% of the sleeve,
        # otherwise the volatility (unlike the return) still carries the budget's scale.
        u = wv / actual if actual > 0 else wv
        vol = (float(np.sqrt(u @ cov.loc[block.index, block.index].values @ u))
               if actual > 0 else 0.0)
        rows.append((sector, float(target), actual, int((wv > 0).sum()), ret, vol))
    print(f"  {'SECTOR / INDUSTRY':<28}{'TARGET':>8}{'ACTUAL':>8}{'NAMES':>7}"
          f"{'RET':>8}{'VOL':>7}{'SHARPE':>8}")
    for sector, target, actual, n, ret, vol in rows:
        sharpe = (ret - rf) / vol if vol > 0 else float("nan")
        print(f"  {sector:<28}{target:>8.1%}{actual:>8.1%}{n:>7}{ret:>8.1%}"
              f"{vol:>7.1%}{sharpe:>8.2f}")


def main(prices=None):
    global OBJECTIVE
    tickers, asset_type = [], {}
    for t in ETF_TICKERS:
        if t not in asset_type:
            tickers.append(t)
            asset_type[t] = "ETF"
    for t in STOCK_TICKERS:
        if t not in asset_type:
            tickers.append(t)
            asset_type[t] = "Stock"
    n_etf = sum(1 for t in tickers if asset_type[t] == "ETF")
    duplicates = len(ETF_TICKERS) + len(STOCK_TICKERS) - len(tickers)

    forward = ALLOCATION_MODE == "forward"
    sectors_on = SECTOR_ALLOCATION is not None
    raw_label = "MC RET" if forward else "HIST RET"
    cagr_label = "MC CAGR" if forward else "HIST CAGR"
    bs_desc = ("Jorion 1986 (unbiased Sigma)" if BS_METHOD == "jorion"
               else "classic (Sigma as estimated)")

    _section("Bayes-Stein portfolio | " + ("forward-looking Monte Carlo" if forward
                                           else "pure Bayes-Stein on historical estimates"))
    print(f"  universe     {n_etf} ETFs + {len(tickers) - n_etf} stocks = {len(tickers)} tickers"
          + (f" ({duplicates} duplicate(s) ignored)" if duplicates else ""))
    print(f"  objective    {OBJECTIVE} | {MIN_WEIGHT:.1%} min / {MAX_WEIGHT:.0%} max per position")
    engine_desc = ("Bates jump-diffusion Monte Carlo" if SIM_ENGINE == "bates"
                   else "GARCH(1,1) Monte Carlo")
    print("  expected     " + (f"equilibrium drift -> {engine_desc} (forward-looking)"
                               if forward else "historical sample means (no equilibrium, no views)"))
    print(f"  shrinkage    {COV_ESTIMATOR} correlation -> {bs_desc} -> Bayes-Stein")
    if isinstance(SECTOR_ALLOCATION, dict):
        print("  sectors      budgets supplied in config, applied before asset weights")
        print("               (`sectors` keeps these; `--no-sectors` runs the global book)")
    elif sectors_on:
        print("  sectors      budgets solved first (stage 1), then asset weights (stage 2)")
    else:
        print("  sectors      none (single global optimization)")
    print(f"  simulation   {MC_PATHS:,} paths x {MC_YEARS} years ({FREQ} steps), seed {MC_SEED}, "
          f"{SIM_ENGINE} engine")
    print(f"  risk-free    {RISK_FREE_RATE:.2%} | benchmark {BENCHMARK}")

    if prices is None:
        print("\n  downloading prices from Yahoo Finance...")
        prices = download_prices(tickers, LOOKBACK_YEARS)

    periods = 252 if FREQ == "daily" else 52
    returns, report = prepare_returns(prices, tickers, LOOKBACK_YEARS, MIN_COVERAGE, FREQ)
    if returns.shape[1] < 3:
        raise ValueError("Fewer than 3 usable tickers; widen the window or add tickers.")

    # ---------------------------------------------------------------- data quality
    _section("Data")
    print(f"  window       {returns.index[0].date()} to {returns.index[-1].date()} "
          f"| {len(returns)} {FREQ} observations | common history within {LOOKBACK_YEARS}y")
    print(f"  usable       {returns.shape[1]} of {len(tickers)} tickers")
    if report["dropped"]:
        print("  excluded")
        for t, why in report["dropped"].items():
            print(f"    {t:<6} {why}")
    if report["repaired"]:
        print(f"  repaired     single-period moves beyond +/-{RET_CLIP:.0%} set to 0% "
              f"(bad prints or unadjusted splits)")
        for t, n in report["repaired"].items():
            print(f"    {t:<6} {n} observation(s)")
    vol0 = returns.std() * np.sqrt(periods)
    print(f"  volatility   {vol0.min():.0%} to {vol0.max():.0%} annualized "
          f"(median {vol0.median():.0%})")

    # ---------------------------------------------------------------- risk model
    _section("Risk model")
    corr, cov_info = estimate_correlation(returns, COV_ESTIMATOR)
    if COV_ESTIMATOR == "ledoit_wolf":
        d = float(cov_info.get("delta", 0.0))
        print(f"  correlation  Ledoit-Wolf: {1 - d:.0%} sample / "
              f"{d:.0%} constant-correlation target")
    elif COV_ESTIMATOR == "rmt":
        print(f"  correlation  RMT: N={cov_info['N']} T={cov_info['T']} "
              f"q={cov_info['q']:.2f} noise edge {cov_info['lam_plus']:.2f} | "
              f"{cov_info['n_signal']} eigenvalues kept "
              f"(largest {cov_info['top_eig_share']:.0%} of variance)")
        if cov_info["q"] >= 0.5:
            print(f"  - Note: N/T = {cov_info['q']:.2f} >= 0.5, a very noisy sample matrix; "
                  "RMT cleaning matters a lot here.")
    else:
        print("  correlation  sample (no cleaning)")
    params = calibrate_model(returns, periods)
    if SIM_ENGINE == "garch":
        dof = float(params["nu"].iloc[0]) if len(params) else float("nan")
        cur = np.sqrt(params["v0"] / params["uncond"])
        print(f"  GARCH(1,1)   alpha {params['alpha'].median():.2f} / "
              f"beta {params['beta'].median():.2f} (median), "
              f"persistence {params['persistence'].median():.2f}, "
              f"innovations {'normal' if not np.isfinite(dof) else f't dof {dof:.0f}'}")
        print(f"  state        current vol {cur.median():.2f}x unconditional (median), "
              f"range {cur.min():.2f}-{cur.max():.2f}x")
    else:
        jumped = int((params["lam"] > 0).sum())
        print(f"  Bates        vol-of-vol {params['xi'].median():.2f} (median), "
              f"mean-reversion {params['kappa'].median():.1f}, "
              f"leverage {params['rho'].median():+.2f}, "
              f"jump component on for {jumped}/{len(params)} assets")
    hist_vol = returns.std() * np.sqrt(periods)

    # ---------------------------------------------------------------- expected returns
    _section("Expected returns")
    if forward:
        proxy_cov = covariance_from_correlation(corr, hist_vol)
        w_prior = prior_weights(proxy_cov.index)
        mu_eq = forward_drift(proxy_cov, w_prior)
        print(f"  drift        equilibrium rf + {RISK_AVERSION} x Sigma x w_prior"
              + (f", {len(FORWARD_VIEWS)} view(s)" if FORWARD_VIEWS else ", no views"))
        print(f"               mean {mu_eq.mean():.1%}, range {mu_eq.min():.1%} to "
              f"{mu_eq.max():.1%}")
        print(f"  simulating   {MC_PATHS:,} paths x {MC_YEARS} years...")
        sim = simulate_model(params, corr.values, mu_eq.values, periods, MC_YEARS,
                             MC_PATHS, MC_SEED)
        cov_est = pd.DataFrame(sim["cov"], index=returns.columns, columns=returns.columns)
        mu_raw = pd.Series(sim["mean_annual"], index=returns.columns)
        cagr_raw = pd.Series(sim["cagr_annual"], index=returns.columns)
        print("  simulated    covariance and arithmetic means from the paths")
    else:
        mu_raw = returns.mean() * periods
        cov_est = covariance_from_correlation(corr, hist_vol)
        cagr_raw = mu_raw - 0.5 * pd.Series(np.diag(cov_est), index=cov_est.index)
        print("  drift        historical sample means (no equilibrium, no views)")
        print(f"               mean {mu_raw.mean():.1%}, range {mu_raw.min():.1%} to "
              f"{mu_raw.max():.1%}")
        print("  covariance   same window, annualized")
        if SIM_ENGINE == "garch":
            print("  note         GARCH shapes volatility and tails only; the drift stays the "
                  "sample mean")

    if BS_EFFECTIVE_OBS:
        n_obs, t_basis = int(BS_EFFECTIVE_OBS), "set in config"
    elif forward:
        n_obs, t_basis = len(returns), "full window; simulated means"
    else:
        n_obs = max(2, int(round(len(returns) * 12.0 / periods)))
        t_basis = f"monthly-equivalent of {len(returns):,} {FREQ} observations"
    mu_bs, mu0, phi = bayes_stein(mu_raw, cov_est, n_obs, BS_METHOD)
    print(f"  shrinkage    phi = {phi:.2f} ({(1 - phi):.0%} of the estimate kept), "
          f"target {mu0:.1%}, T = {n_obs:,} ({t_basis})")
    print(f"               cross-sectional spread {mu_raw.std():.1%} -> {mu_bs.std():.1%}")
    if phi < 0.15:
        if forward:
            print("  note         phi is low: the simulated means are treated as if estimated "
                  "on the full window; set BS_EFFECTIVE_OBS (~120) to shrink harder")
        else:
            print("  note         phi is low even at the monthly-equivalent T; lower "
                  "BS_EFFECTIVE_OBS (but above N+2) to shrink harder")

    # ---------------------------------------------------------------- stage 1 sectors
    sectors = resolve_sectors(returns.columns, asset_type) if sectors_on else None
    budgets = None
    if sectors_on:
        _section("Sector allocation (stage 1)")
        budgets, stage1_note = sector_budgets(returns, sectors, n_obs, periods, forward)
        print(f"  budgets      {stage1_note}")
        for sector, b in budgets.sort_values(ascending=False).items():
            n = int((sectors == sector).sum())
            print(f"    {sector:<30}{b:>7.1%}   {n} name(s)")

    # ---------------------------------------------------------------- stage 2 weights
    _section("Weights (stage 2)" if sectors_on else "Weights")
    print(f"  optimizing   {OBJECTIVE}...")
    if sectors_on:
        w, sleeve_notes = optimize_by_sector(mu_bs, cov_est, sectors, budgets,
                                             MAX_WEIGHT, MIN_WEIGHT, OBJECTIVE,
                                             RISK_AVERSION, RISK_FREE_RATE)
        for sector, n, lo, hi, note in sleeve_notes:
            if note == "scaled":
                print(f"  - {sector}: {n} names in {budgets[sector]:.1%} -> per-asset "
                      f"minimum relaxed to {lo:.2%} (was {MIN_WEIGHT:.2%})")
        gap = (w.groupby(sectors).sum().reindex(budgets.index).fillna(0.0) - budgets).abs().max()
        print(f"  check        every sleeve within {gap:.1e} of its budget | "
              f"{int((w > 1e-9).sum())} holdings")
    else:
        w = optimize_weights(mu_bs, cov_est, MAX_WEIGHT, MIN_WEIGHT, OBJECTIVE,
                             RISK_AVERSION, RISK_FREE_RATE)

    S = cov_est.loc[w.index, w.index].values
    mrc = S @ w.values
    risk_share = pd.Series(w.values * mrc / (w.values @ mrc), index=w.index)

    ann_vol = pd.Series(np.sqrt(np.diag(cov_est)), index=cov_est.index)
    table = pd.DataFrame({
        "Type": [asset_type.get(t, "?") for t in w.index],
        "Sector": [sectors.get(t, "") if sectors_on else "" for t in w.index],
        "Weight": w,
        "MC_Return": mu_raw.reindex(w.index),
        "BS_Return": mu_bs.reindex(w.index),
        # Raw estimate as the model produced it (MC arithmetic mean, or the sample mean) and
        # the geometric counterpart of the shrunk arithmetic mean: mu - 0.5 * sigma^2.
        "MC_CAGR": cagr_raw.reindex(w.index),
        "BS_CAGR": (mu_bs - 0.5 * ann_vol ** 2).reindex(w.index),
        "Shrink_bp": (mu_bs - mu_raw).reindex(w.index) * 10000.0,
        "AnnVol": ann_vol.reindex(w.index),
        "RiskShare": risk_share,
    })
    # Capped/floor weights tie exactly; order by ticker first and keep the sort stable so
    # repeat runs on the same data write byte-identical files.
    table = table.reindex(sorted(table.index)).sort_values("Weight", ascending=False,
                                                           kind="mergesort")
    if SHOW_HISTORICAL_REFERENCE:
        table["Hist_Return_ref"] = (returns.mean() * periods).reindex(w.index)

    _section(f"Allocation ({OBJECTIVE})")
    if sectors_on:
        _sector_summary(table, budgets, cov_est, RISK_FREE_RATE)
        for sector in budgets.sort_values(ascending=False).index:
            _sector_block(table, sector, float(budgets[sector]), raw_label, cagr_label)
    else:
        _allocation_block(table, "ETF", raw_label, cagr_label)
        _allocation_block(table, "Stock", raw_label, cagr_label)

    # ---------------------------------------------------------------- portfolio summary
    port_ret = float(w @ mu_bs[w.index])
    port_vol = float(np.sqrt(w.values @ cov_est.loc[w.index, w.index].values @ w.values))
    port_cagr = port_ret - 0.5 * port_vol ** 2
    etf_w = w[[t for t in w.index if asset_type.get(t) == "ETF"]].sum()

    _section("Portfolio, " + ("forward-looking" if forward else "historical estimate"))
    print(f"  expected     {port_ret:.1%} arithmetic | {port_cagr:.1%} CAGR")
    print(f"  volatility   {port_vol:.1%}")
    print(f"  Sharpe       {(port_ret - RISK_FREE_RATE) / port_vol:.2f} "
          f"(excess return over {RISK_FREE_RATE:.2%})")
    print(f"  exposure     ETFs {etf_w:.1%} | stocks {1 - etf_w:.1%} | "
          f"{int((w > 0).sum())} holdings"
          + (f" | {len(budgets[budgets > 0])} sector sleeves" if sectors_on else ""))

    # ---------------------------------------------------------------- simulated outcomes
    cols = list(returns.columns)
    ew = pd.Series(1.0 / len(cols), index=cols)
    sets = {"Optimized": w.reindex(cols).fillna(0.0).values, "Equal-weight": ew.values}
    # Simulate with the same shrunk drift the allocation was sized on, so this section and
    # the portfolio summary describe one model instead of two return assumptions.
    sim_w = simulate_model(params, corr.values, mu_bs.reindex(cols).values, periods, MC_YEARS,
                           MC_PATHS, MC_SEED, sets, return_cov=False, return_cagr=False)
    stats = {label: mc_metrics(sim_w["portfolios"][label], RISK_FREE_RATE, periods, MC_YEARS)
             for label in sets}

    _section(f"Monte Carlo outcomes ({MC_YEARS} years)")
    print("  drift = the shrunk returns used to size the portfolio ('expected' above)\n")
    for label, m in stats.items():
        print(f"  {label:<14} return {m['return']:>6.1%}   CAGR {m['mean_cagr']:>6.1%}   "
              f"vol {m['vol']:>6.1%}   Sharpe {m['sharpe']:>5.2f}   Sortino {m['sortino']:>5.2f}")
        print(f"  {'':<14} CAGR range: 5th {m['p5_cagr']:.1%} / median {m['median_cagr']:.1%} / "
              f"95th {m['p95_cagr']:.1%}   max drawdown (median) {m['median_maxdd']:.0%}   "
              f"chance of loss {m['p_loss']:.0%}")

    # ---------------------------------------------------------------- money
    active_contrib = ({y: v for y, v in CONTRIBUTIONS.items() if y <= MC_YEARS}
                      if CONTRIBUTIONS else {})
    late_contrib = sorted(y for y in (CONTRIBUTIONS or {}) if y > MC_YEARS)
    if CONTRIBUTIONS:
        _section("Money (contributions)")
        wp, contrib = wealth_paths(sim_w["portfolios"]["Optimized"], active_contrib, periods)
        wm = wealth_metrics(wp, contrib, periods, MC_YEARS)
        late = late_contrib
        if late:
            print(f"  - contribution year(s) {late} fall outside the {MC_YEARS}y horizon "
                  "and are ignored")
        print("  schedule     " + " + ".join(
            f"${v:,.0f} at start of year {y}" for y, v in sorted(contrib.items())))
        print(f"  contributed  ${wm['invested']:,.0f}")
        print(f"  terminal     median ${wm['median']:,.0f} | mean ${wm['mean']:,.0f} | "
              f"5th ${wm['p5']:,.0f} | 95th ${wm['p95']:,.0f}")
        print(f"  vs invested  median +${wm['median'] - wm['invested']:,.0f} "
              f"({wm['multiple']:.2f}x) | chance of ending below contributions "
              f"{wm['p_below']:.0%}")
        for i in range(0, MC_YEARS, 4):
            chunk = "  ".join(f"y{y} ${v:,.0f}"
                              for y, v in list(enumerate(wm["years"], start=1))[i:i + 4])
            print(f"  {'median path  ' if i == 0 else '               '}{chunk}")

    # ---------------------------------------------------------------- benchmark
    _section("Versus the S&P 500")
    bench = (returns[BENCHMARK] if BENCHMARK in returns.columns
             else benchmark_series(LOOKBACK_YEARS, FREQ, returns.index))
    hist_port = (returns[w.index] * w).sum(axis=1)
    rows = []
    spy_fwd = None
    spy_wealth = None
    if bench is not None and len(bench) > 2:
        rows.append((f"{BENCHMARK} realized (same window)",
                     realized_stats(bench, RISK_FREE_RATE, periods)))
        # S&P projection on the same engine and horizon. Forward mode uses the equilibrium
        # drift rule (the index is its own prior); pure mode uses its historical mean, so the
        # benchmark is simulated on the same assumption as the portfolio. One asset has
        # nothing to shrink toward, so Bayes-Stein leaves its expected return unchanged.
        spy_params = calibrate_model(bench.to_frame(BENCHMARK), periods)
        spy_var = float(bench.var() * periods)
        if forward:
            spy_mu = float(np.clip(RISK_FREE_RATE + RISK_AVERSION * spy_var,
                                   MAX_EXPECTED_LOSS, MAX_EXPECTED_RETURN))
            spy_basis = "equilibrium"
        else:
            spy_mu = float(np.clip(bench.mean() * periods,
                                   MAX_EXPECTED_LOSS, MAX_EXPECTED_RETURN))
            spy_basis = "historical"
        spy_sim = simulate_model(spy_params, np.eye(1), np.array([spy_mu]),
                                 periods, MC_YEARS, MC_PATHS, MC_SEED,
                                 {BENCHMARK: np.array([1.0])},
                                 return_cov=False, return_cagr=False)
        spy_fwd = mc_metrics(spy_sim["portfolios"][BENCHMARK], RISK_FREE_RATE,
                             periods, MC_YEARS)
        if CONTRIBUTIONS:
            swp, scontrib = wealth_paths(spy_sim["portfolios"][BENCHMARK],
                                         active_contrib, periods)
            spy_wealth = wealth_metrics(swp, scontrib, periods, MC_YEARS)
    else:
        print(f"  {BENCHMARK} history unavailable; benchmark rows skipped.")
    rows.append(("Weights applied backwards (in-sample)",
                 realized_stats(hist_port, RISK_FREE_RATE, periods)))
    m_opt = stats["Optimized"]
    port_label = (f"Portfolio forward ({MC_YEARS}y simulation)" if forward
                  else f"Portfolio simulated ({MC_YEARS}y, historical drift)")
    spy_label = (f"{BENCHMARK} forward ({MC_YEARS}y simulation)" if forward
                 else f"{BENCHMARK} simulated ({MC_YEARS}y, historical drift)")
    rows.append((port_label,
                 {"cagr": m_opt["mean_cagr"], "vol": m_opt["vol"],
                  "sharpe": m_opt["sharpe"], "max_dd": m_opt["median_maxdd"]}))
    if spy_fwd is not None:
        rows.append((spy_label,
                     {"cagr": spy_fwd["mean_cagr"], "vol": spy_fwd["vol"],
                      "sharpe": spy_fwd["sharpe"], "max_dd": spy_fwd["median_maxdd"]}))
    print(f"  {'':<44}{'CAGR':>8}{'VOL':>8}{'SHARPE':>8}{'MAXDD':>8}")
    for label, s in rows:
        if s is None:
            continue
        print(f"  {label:<44}{s['cagr']:>8.1%}{s['vol']:>8.1%}"
              f"{s['sharpe']:>8.2f}{s['max_dd']:>8.0%}")
    if spy_fwd is not None:
        print(f"\n  {BENCHMARK} simulated: drift {spy_mu:.1%} arithmetic ({spy_basis}) | "
              f"{MC_YEARS}y CAGR range 5th {spy_fwd['p5_cagr']:.1%} / "
              f"median {spy_fwd['median_cagr']:.1%} / 95th {spy_fwd['p95_cagr']:.1%} | "
              f"chance of loss {spy_fwd['p_loss']:.0%}")
    if spy_wealth is not None:
        print(f"  {BENCHMARK} with the same contributions: median "
              f"${spy_wealth['median']:,.0f} (5th ${spy_wealth['p5']:,.0f} / "
              f"95th ${spy_wealth['p95']:,.0f})")
    n_real = sum(1 for label, _ in rows if "simulation" not in label and "simulated" not in label)
    n_fwd = len(rows) - n_real
    print(f"\n  First {n_real} row(s): realized history"
          + (" (row 2 is in-sample and rebalanced daily)" if n_real > 1 else "") + ".")
    if n_fwd > 1:
        print(f"  Last {n_fwd} rows: simulations, same engine and {MC_YEARS}-year horizon "
              f"({'equilibrium' if forward else 'historical'} drift).")
    else:
        print("  Last row: simulation on the shrunk returns used for sizing.")
    print("  Sharpe is annualized excess return over the risk-free rate in every row.")

    # ---------------------------------------------------------------- save outputs
    table.to_csv(f"{OUTPUT_PREFIX}_returns.csv")
    table[["Type", "Sector", "Weight", "RiskShare", "AnnVol", "BS_Return"]].to_csv(
        f"{OUTPUT_PREFIX}_weights.csv")
    cov_est.to_csv(f"{OUTPUT_PREFIX}_covariance.csv")
    corr.to_csv(f"{OUTPUT_PREFIX}_correlation.csv")
    params.to_csv(f"{OUTPUT_PREFIX}_{SIM_ENGINE}_params.csv")
    if sectors_on:
        pd.DataFrame({
            "Sector": budgets.index,
            "Target": budgets.values,
            "Actual": [float(table.loc[table["Sector"] == s, "Weight"].sum())
                       for s in budgets.index],
            "Assets": [int((sectors == s).sum()) for s in budgets.index],
        }).to_csv(f"{OUTPUT_PREFIX}_sectors.csv", index=False)

    colors = {"ETF": "#1f77b4", "Stock": "#ff7f0e"}
    nz = table[table.Weight > 0].sort_values("Weight", kind="mergesort")
    fig, ax = plt.subplots(figsize=(9, max(5, 0.3 * len(nz))), facecolor="white")
    bars = ax.barh(nz.index, nz.Weight * 100,
                   color=[colors.get(t, "#7f7f7f") for t in nz.Type])
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in nz.Weight * 100],
                 fontsize=8, padding=2, color="black", fontweight="bold")
    ax.tick_params(axis="y", labelsize=9, labelcolor="black")
    ax.tick_params(axis="x", labelcolor="black")
    ax.set_ylim(-0.7, len(nz) - 0.3)
    ax.set_xlabel("Weight (%)", color="black")
    ax.set_title(f"Allocation ({OBJECTIVE}), "
                 + ("forward Bayes-Stein" if forward else "pure Bayes-Stein"),
                 color="black", fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax.legend(handles, list(colors), frameon=False, loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_PREFIX}_weights.png", dpi=150, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6), facecolor="white")
    ax.scatter(mu_raw * 100, mu_bs.reindex(mu_raw.index) * 100, s=28,
               c=[colors.get(asset_type.get(t), "#7f7f7f") for t in mu_raw.index])
    lo = min(mu_raw.min(), mu_bs.min()) * 100
    hi = max(mu_raw.max(), mu_bs.max()) * 100
    ax.plot([lo, hi], [lo, hi], color="black", linewidth=1, linestyle="--")
    ax.axhline(mu0 * 100, color="#d62728", linewidth=1.2,
               label=f"target: min-variance return {mu0:.1%}")
    ax.set_xlabel("Estimated expected return (%)", color="black")
    ax.set_ylabel("Bayes-Stein expected return (%)", color="black")
    ax.set_title(f"Bayes-Stein shrinkage (phi = {phi:.2f}); dashed = no shrinkage",
                 color="black", fontweight="bold")
    ax.tick_params(colors="black")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_PREFIX}_shrinkage.png", dpi=150, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
    palette = {"Optimized": "#1f77b4", "Equal-weight": "#ff7f0e"}
    lo = min(np.percentile(v["cagr"], 0.5) for v in stats.values()) * 100
    hi = max(np.percentile(v["cagr"], 99.5) for v in stats.values()) * 100
    bins = np.linspace(lo, hi, 50)
    for label, m in stats.items():
        ax.hist(m["cagr"] * 100, bins=bins, alpha=0.45, color=palette.get(label), label=label)
        ax.axvline(m["median_cagr"] * 100, color=palette.get(label), linestyle="--", linewidth=1.5)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel(f"{MC_YEARS}-year annualized return, CAGR (%)", color="black")
    ax.set_ylabel("Number of simulated paths", color="black")
    ax.set_title(("Forward" if forward else "Historical")
                 + " Monte Carlo: CAGR distribution (dashed = median)",
                 color="black", fontweight="bold")
    ax.tick_params(colors="black")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_PREFIX}_monte_carlo.png", dpi=150, facecolor="white")
    plt.close(fig)

    _section("Files written")
    names = ["weights.csv", "returns.csv", "covariance.csv", "correlation.csv",
             f"{SIM_ENGINE}_params.csv", "weights.png", "shrinkage.png", "monte_carlo.png"]
    if sectors_on:
        names.insert(1, "sectors.csv")
    for name in names:
        print(f"  {OUTPUT_PREFIX}_{name}")
    return table


def cli(argv):
    global OBJECTIVE, ALLOCATION_MODE, COV_ESTIMATOR, BS_METHOD, SECTOR_ALLOCATION, SIM_ENGINE
    objectives = {"sharpe": "max_sharpe", "max_sharpe": "max_sharpe",
                  "utility": "utility", "mean_variance": "utility",
                  "mv": "min_variance", "min_variance": "min_variance",
                  "minvar": "min_variance"}
    args = argv[1:]
    i = 0
    while i < len(args):
        arg = args[i]
        if arg.startswith("--"):
            key, sep, val = arg[2:].partition("=")
            key = key.lower().replace("-", "_")
            # `--sectors` / `--no-sectors` are flags: never consume the next keyword as a value.
            if not sep and key not in ("sectors", "sector", "no_sectors", "nosectors"):
                i += 1
                val = args[i] if i < len(args) else ""
            val = val.strip().lower().replace("-", "_")
            if key in ("cov", "covariance", "cov_estimator"):
                if val not in ("ledoit_wolf", "rmt", "sample"):
                    sys.exit("--cov must be ledoit_wolf, rmt or sample")
                COV_ESTIMATOR = val
            elif key in ("bs", "bayes_stein"):
                if val not in ("jorion", "classic"):
                    sys.exit("--bs must be jorion or classic")
                BS_METHOD = val
            elif key in ("mode", "returns"):
                if val not in ("forward", "historical", "pure"):
                    sys.exit("--mode must be forward or historical")
                ALLOCATION_MODE = "forward" if val == "forward" else "historical"
            elif key in ("sectors", "sector"):
                if val in ("off", "none", "no", "false"):
                    SECTOR_ALLOCATION = None
                elif val in ("optimize", "solve", "on", "yes", "true"):
                    SECTOR_ALLOCATION = "optimize"
                elif SECTOR_ALLOCATION is None:
                    # Never replace your own budgets: bare --sectors only opts into stage 1.
                    SECTOR_ALLOCATION = "optimize"
            elif key in ("no_sectors", "nosectors"):
                SECTOR_ALLOCATION = None
            elif key in ("sim", "engine"):
                if val not in ("bates", "garch"):
                    sys.exit("--sim must be bates or garch")
                SIM_ENGINE = val
            elif key in ("help", "h"):
                print("usage: bayes_stein.py [max_sharpe|utility|min_variance] [pure] [sectors]\n"
                      "       [garch|bates] [--sim bates|garch]\n"
                      "       [--cov ledoit_wolf|rmt|sample] [--bs jorion|classic]\n"
                      "       [--mode forward|historical] [--no-sectors] [--sectors=off]\n"
                      "       [--sectors=optimize]  # solve budgets, replacing the dict")
                return
            else:
                sys.exit(f"Unknown option --{key}")
        else:
            token = arg.lower().replace("-", "_")
            if token in objectives:
                OBJECTIVE = objectives[token]
            elif token in ("pure", "historical"):
                ALLOCATION_MODE = "historical"
            elif token in ("forward", "equilibrium"):
                ALLOCATION_MODE = "forward"
            elif token in ("sectors", "sector"):
                # Keeps a configured dict; only opens stage 1 when nothing is set.
                SECTOR_ALLOCATION = SECTOR_ALLOCATION or "optimize"
            elif token in ("nosectors", "no_sectors"):
                SECTOR_ALLOCATION = None
            elif token in ("garch", "bates"):
                SIM_ENGINE = token
            else:
                sys.exit(f"Unknown argument '{arg}'. Use max_sharpe, utility, min_variance, "
                         "pure, sectors, garch, --cov, --bs, --sim or --mode.")
        i += 1
    main()


if __name__ == "__main__":
    cli(sys.argv)
