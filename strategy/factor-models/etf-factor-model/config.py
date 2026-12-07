"""Settings for the FF5 and momentum ETF model."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Universe
DEFAULT_UNIVERSE: List[str] = [
    "IVV",   # iShares Core S&P 500
    "QUAL",  # iShares MSCI USA Quality Factor
    "MTUM",  # iShares MSCI USA Momentum Factor
    "IWD",   # iShares Russell 1000 Value
    "IUSG",  # iShares Core S&P US Growth
    "USMV",  # iShares MSCI USA Min Vol
    "JEPI",  # JPMorgan Equity Premium Income (actively managed -> excluded)
    "ARKK",  # ARK Innovation (actively managed -> excluded)
    "VTI",   # Vanguard Total Stock Market
    "VOO",   # Vanguard S&P 500
    "SCHB",  # Schwab US Broad Market
    "SPY",   # SPDR S&P 500
    "VTV",   # Vanguard Value
    "VUG",   # Vanguard Growth
    "DGRO",  # iShares Core Dividend Growth
    "SCHD",  # Schwab US Dividend Equity
]

# Weights use measured walk-forward information coefficients.
# Keep low weights on factors with weak or negative forward IC.
DEFAULT_WEIGHTS: Dict[str, float] = {
    "alpha": 0.1455,           # rolling-blended gross alpha, significance-shrunk
    "tracking_quality": 0.1123,  # cash drag + tracking error vs a total-return ref
    "low_volatility": 0.1123,    # idiosyncratic (residual) volatility, inverted
    "index_quality": 0.1021,     # factor-model fit of the tracked index
    "cost": 0.1021,              # expense ratio AND all-in cost, inverted
    "sharpe": 0.1021,            # excess return / vol (observed, monthly RF used)
    "sortino": 0.0919,           # split out of the sharpe dimension
    "return": 0.0817,            # geometric CAGR on the common window
    "expected_return": 0.03,     # Black-Litterman posterior
    "momentum": 0.03,            # beta_mom + 12-1 + 6m
    "quality": 0.03,             # beta_rmw only
    "value": 0.03,               # beta_hml only
    "yield": 0.03,               # ttm_yield only
}
assert abs(sum(DEFAULT_WEIGHTS.values()) - 1.0) < 1e-9, "DEFAULT_WEIGHTS must sum to 1.0"

# Max -log10(p) the alpha dimension uses; ~3 means a 1-in-1000-or-better alpha
# carries full weight, anything weaker is linearly downweighted.
ALPHA_SIGNIFICANCE_CAP: float = 3.0

# Expense ratio
# yfinance 1.0 exposes exactly ONE populated expense field: `netExpenseRatio`,
# and it is quoted in PERCENT units (SPY 0.0945 == 0.0945%). `annualReport-
# ExpenseRatio` / `expenseRatio` / `grossExpenseRatio` were all None across
# an 82-ticker probe, so `netExpenseRatio` is the primary source.
EXPENSE_RATIO_INFO_KEYS: Tuple[str, ...] = (
    "netExpenseRatio",           # percent units (verified in yfinance 1.0)
    "annualReportExpenseRatio",  # percent units in some yfinance builds
    "expenseRatio",
)
# Expense fields carry explicit percent or decimal units; the sanity band alone cannot catch
# a 100x error.
EXPENSE_RATIO_KEY_UNITS: Dict[str, str] = {
    "netExpenseRatio": "percent",           # verified in yfinance 1.0
    "annualReportExpenseRatio": "percent",  # percent where populated
    "expenseRatio": "decimal",              # Yahoo's schema: a fraction
}
# Sanity band for a plausible equity-ETF expense ratio. Anything outside is
# treated as MISSING rather than trusted (protects against unit surprises).
EXPENSE_RATIO_MIN: float = 0.0      # decimal (0.00%)
EXPENSE_RATIO_MAX: float = 0.05     # decimal (5.00%)

# Apply a common lending-revenue offset because fund-level revenue is unavailable.
# A common offset preserves the expense-ratio ranking.
SECURITIES_LENDING_OFFSET: float = 0.0

# Annual factor-return assumptions map betas to expected returns.
# None uses the loaded factor sample means.
EXPECTED_RETURN_ASSUMPTIONS: Optional[Dict[str, float]] = None
# Shrink the beta-derived expected return toward the universe mean by this
# factor to reflect beta estimation error. 1.0 = no shrinkage.
EXPECTED_RETURN_BETA_SHRINK: float = 0.75

# Filter near-identical funds before constructing the portfolio.
REDUNDANCY_CORR_THRESHOLD: float = 0.99
# Require enough shared factor/price months for comparable fundamental scores.
REDUNDANCY_MIN_OBS: int = 24

# all-in cost, liquidity, closure risk, NAV premium
# "All-in cost" = expense ratio + half the bid-ask spread + an estimate of
# market impact for a given trade size. Relying on the expense ratio alone
# systematically overrates a cheap, illiquid fund.
# The trade size the impact estimate is calibrated to.
COST_NOTIONAL_USD: float = 10_000.0
# Square-root-law impact coefficient: impact ~= k * sigma_daily * sqrt(Q/ADV).
# 1.0 is the conservative end of the usual 0.5-1.0 range.
COST_IMPACT_K: float = 1.0
# Cap on the estimated market impact, in basis points. An almost-untraded
# fund would otherwise produce an impact estimate large enough to dominate
# the whole cost dimension on its own.
MAX_IMPACT_BPS: float = 100.0
# yfinance's `info` bid/ask are frequently STALE or broken. Measured on the
# default universe: SPY reported a $5.27 spread on a $769 price (69bps —
# the real spread is under 1bp), IWD 526bps, MTUM 237bps, while IVV and VOO
# reported 0.5-0.6bps correctly. A quote wider than this is treated as
# unusable rather than as a real cost.
MAX_PLAUSIBLE_SPREAD_BPS: float = 25.0
# A quote whose midpoint is this far from the last trade price is stale.
MAX_STALE_QUOTE_PCT: float = 0.005

CLOSURE_MIN_AUM_USD: float = 100_000_000.0
CLOSURE_MIN_AUM_NICHE_USD: float = 100_000_000.0
MIN_AVERAGE_DAILY_VOLUME: float = 100_000.0
# Morningstar categories considered "niche" (thematic / concentrated).
NICHE_CATEGORY_TOKENS: Tuple[str, ...] = (
    "trading--", "technology", "health", "real estate", "utilities",
    "natural resources", "miscellaneous", "shorted", "tactical",
)

# Screen out funds trading at a persistent premium/discount to NAV.
MAX_ABS_PREMIUM_TO_NAV: float = 0.01

# rolling alpha
# A single 59-month regression gives a noisy intercept. Averaging the
# alpha across several OVERLAPPING shorter windows uses more of the sample
# and is markedly more stable. Each window is 36 months long.
ALPHA_ROLLING_MONTHS: int = 36
ALPHA_ROLLING_WINDOWS: int = 4
# Derive rolling-window spacing from the total span; the span must fit the available price
# history.
ALPHA_ROLLING_SPAN_MONTHS: int = 60
# Weight on the rolling alpha vs the single full-window regression when both
# are available.
ALPHA_ROLLING_BLEND: float = 0.60

# Black-Litterman posterior for the expected return
# Prior strength. Larger tau = trust the factor-implied prior more and the
# fund's own (noisy) alpha view less.
BL_TAU: float = 2.0
# Floor on the view's error variance, as a fraction of the prior's total
# factor-return variance. Stops a fund with a suspiciously small HAC
# standard error from dominating its own posterior.
BL_OMEGA_FLOOR_FRACTION: float = 0.05

# portfolio construction layer
PORTFOLIO_MAX_WEIGHT: float = 0.25          # max weight per fund
PORTFOLIO_MIN_MEDIAN_DOLLAR_VOLUME_USD: float = 5_000_000.0
PORTFOLIO_MAX_PAIRWISE_CORR: float = 0.90    # max corr with an existing pick
PORTFOLIO_MAX_PER_CATEGORY: float = 0.40     # max weight per Morningstar category

# rank stability / multiple-testing deflation
# Bootstrap resamples of the peer cross-section, used to estimate how often
# a fund stays in the top N.
RANK_STABILITY_BOOTSTRAPS: int = 500
RANK_STABILITY_TOP_N: int = 5

# Time windows / regression settings
PRICE_HISTORY_YEARS: int = 5
PRICE_INTERVAL: str = "1mo"          # monthly bars for the FF regression
RISK_FREE_TICKER: str = "^TNX"       # 10Y yield; fallback only (see data_loader)
MIN_REGRESSION_OBS: int = 48         # 60-month window typically;
                                     # shorter histories give unreliable FF betas
                                     # (FMET/GAMR/BNGE had ~30 months)
HAC_MAXLAGS: int = 3                 # Newey-West lags for alpha/beta p-values

# Disk cache for price series. The walk-forward harness needs ~11 years
# of monthly bars per fund and re-reads them once per rebalance date; without
# a disk cache every validation run re-downloads the whole universe.
PRICE_CACHE_DIR: Path = Path(".cache") / "prices"
PRICE_CACHE_TTL_DAYS: int = 1

# Walk-forward validation
# Universe used by `--validate`. Wider than DEFAULT_UNIVERSE on purpose: a
# cross-sectional information coefficient needs enough names to rank.
VALIDATION_UNIVERSE: List[str] = [
    # Broad market
    "SPY", "IVV", "VOO", "VTI", "SCHB", "SCHX", "ITOT", "IWV", "SPLR",
    # Growth / value
    "VUG", "VTV", "IWF", "IWD", "IUSG", "SPYG", "SPYV", "SCHG", "SCHV",
    # Size
    "IWM", "IJT", "IJH", "IJR", "VO", "VB", "MDY", "SCHM", "SPMD",
    # Factor
    "MTUM", "QUAL", "USMV", "SPLV", "AVUV", "VFMF", "NOBL",
    # Dividend / income
    "SCHD", "DGRO", "VYM", "VIG", "DVY", "SDY",
    # Sectors
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLU", "XLY", "XLC", "XLB",
    "XLRE", "VNQ", "VPU", "ITA", "IYR",
    # Broad thematic
    "VXF", "VONE",
]
VALIDATION_LOOKBACK_MONTHS: int = 60   # trailing window per rebalance
VALIDATION_HORIZON_MONTHS: int = 12    # forward return measured over 12m
VALIDATION_REBALANCE_MONTHS: int = 1   # rebalance cadence (monthly)
VALIDATION_TOP_N: int = 3              # top-N basket for the active-return stats
VALIDATION_PRICE_YEARS: int = 16       # lookback + horizon + buffer
# Sixteen years supplies about 130 monthly validation dates with a 60-month lookback and
# 12-month forward window.

# Scoring
ZSCORE_CLIP: float = 3.0             # winsorize z-scores so one outlier can't dominate
MIN_ZSCORE_OBS: int = 3              # a z-score over <3 funds is meaningless
MIN_WEIGHT_COVERAGE: float = 0.60    # need >=60% of total weight present to rank

# n below which we flip to percentile-based scoring (z-scores are clipped to
# ~2.85 with n=10 and the clip is a no-op — rank-percentiles are more stable).
PERCENTILE_FALLBACK_THRESHOLD: int = 15

# Require enough shared factor/price months for comparable fundamental scores.
MIN_FUNDAMENTAL_OBS: int = 36

# Screening heuristics (regexes, case-insensitive)
# Morningstar-style category strings returned by yfinance.
# "volatility" is deliberately absent: low-volatility equity ETFs carry it.
NON_EQUITY_CATEGORY_RE: str = (
    r"bond|treasur|government|credit|municipal|commodit|precious metal|"
    r"trading--|digital asset|crypto|currency|allocation|"
    r"money market|inflation[- ]protected|multisector|preferred"
)
# Match explicit leverage, inverse and non-equity terms.
# Generic words such as volatility and ultra would also exclude valid equity funds.
NON_EQUITY_NAME_RE: str = (
    r"\b(2x|3x|-1x|-2x|-3x|leveraged|inverse|bear|"
    r"vix|bitcoin|ethereum|gold|silver|bond|treasury|aggregate|"
    r"municipal|currency)\b"
)
# Domestic-only filter by category, not name: EFA / VEA / IEFA / EEM / IEMG /
# VWO have no international token in their names.
NON_DOMESTIC_CATEGORY_RE: str = (
    r"foreign\s+(large|small|mid|blend|growth|value)|"
    r"emerging\s+markets?\s+(\w+\s+)?(bond|equity|stock)?|"
    r"diversified\s+emerging|"
    r"world\s+(stock|equity|large|small|mid|ex[- ]us|allocation|fund)|"
    r"world\s+large\s+stock|"
    r"global\s+stock\s+large|"
    r"europe|asia|pacific|latin\s+america|pacific\s+asia|"
    r"japan\s+(stock|equity|fund)|"
    r"china\s+region|india\s+equity"
)
ACTIVE_NAME_RE: str = r"\bactive(ly)?\b"

# Fama-French data
FF5_DATASET: str = "F-F_Research_Data_5_Factors_2x3"
FF_MOMENTUM_DATASET: str = "F-F_Momentum_Factor"
FF5_URL: str = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_5_Factors_2x3_CSV.zip"
)
FF_MOMENTUM_URL: str = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Momentum_Factor_CSV.zip"
)
FF_CACHE_DIR: Path = Path(".cache")
FF_CACHE_TTL_DAYS: int = 7

# Plotting
TOP_N_FOR_PLOTS: int = 5
RADAR_DIMENSIONS: List[str] = [
    "alpha", "expected_return", "cost", "tracking_quality", "index_quality",
    "return", "sharpe", "sortino", "quality", "value", "momentum",
    "low_volatility", "yield",
]

# International / foreign-holding detection
# yfinance's `funds_data.top_holdings` carries a country column for many ETFs.
# If a fund's top-10 holdings have >=FOREIGN_HOLDING_THRESHOLD non-US entries,
# we mark the FF regression result as unreliable for cross-sectional comparison
# (US factors + non-US fundamentals don't mix well — see GAMR/ESPO/FMET/BNGE).
FOREIGN_HOLDING_THRESHOLD: float = 0.30   # >=30% non-US in top holdings
