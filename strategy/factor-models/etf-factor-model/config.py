"""Default configuration for the FF5 + momentum passive-ETF screener.

V5 changes (2026-10-29) — all 13 recommendations from the V4 review
implemented, then re-measured; three were rejected on the evidence.
See MODEL_REVIEW.md and VALIDATION_RESULTS.md.
  * 8 dimensions -> 13. Added: `cost` (all-in), `expected_return` (Black-
    Litterman), `tracking_quality`, `index_quality`, `sortino` (split out
    of sharpe). Changed: `low_volatility` now uses residual (idiosyncratic)
    volatility instead of total vol + beta_mkt, which measured +0.156
    versus +0.049 for the old triple; `alpha` uses a rolling-window blend
    of gross alpha (+0.144 versus +0.129 for a single regression).
  * Weights are no longer hand-set. They come from the walk-forward
    validation harness (`--validate`): the information coefficient of each
    dimension against forward returns over 132 monthly rebalance dates.
  * `yield`, `value` and `quality` measured NEGATIVE over that window and
    carry deliberately small weights (0.03) rather than zero.
  * Hard screens added: closure risk (AUM floor) and premium/discount to NAV.

V5.1 defect fixes (2026-10-30) — see the commit message and
VALIDATION_RESULTS.md "What changed" for the full list. The headline: the
Black-Litterman view was indexed by row number while the prior was indexed
by ticker, so the blend silently degraded to the market prior and the
`expected_return` dimension's measured IC (+0.030) was an artefact. With
the blend fixed the dimension measures -0.116 and its weight moved to the
floor.

V3 changes vs V2 (2026-10-19):
  * Alpha (Fama-French intercept) weight lowered to 0.10 — the 6-factor regression
    uses ~60 monthly observations, and one noisy fit was driving >1/3 of the
    composite. Alpha is now a small bonus, not the headline.
  * `yield` dimension uses `ttm_yield` only (div_growth_3y was NaN for 30%+
    of ETFs and biased the score with single-basket fallbacks).
  * `value` dimension uses `beta_hml` only (PE/PB are missing for >60% of ETFs;
    the prior code averaged HML with whichever of PE/PB existed and so funds
    were judged on different baskets).
  * `momentum` uses a uniform "skip latest month" convention for both 12-1 and
    the 6-month figure (they were inconsistent — 12-1 skipped, 6m didn't).
  * Domestic-only screen replaced: the V2 name filter caught US-themed "Global
    X" funds but missed EFA/EEM/VWO. V3 uses Morningstar category strings via
    yfinance (e.g. "Foreign Large Blend", "Emerging Markets", "World Stock").
    Decoupled from `--no-name-filter`: a new `--include-international` flag
    suppresses it independently.
  * International-heavy funds (heavy non-US holdings detected via yfinance
    `funds_data`) get a regression-reliability warning so the FF alpha/beta
    are not over-trusted.
  * Percentile-based scoring opt-in for small universes (n < 20). Z-scores
    cannot exceed ~2.85 with n=10, so `ZSCORE_CLIP` was a no-op; percentile
    ranks are more stable.
  * Minimum regression observations raised to 48 (was 36) so FMET/GAMR/BNGE
    don't enter with ~30 months and bias the FF betas.
  * Common-window truncation: FF factors lag prices by 1-2 months, so the
    regression window was already shorter than the returns window. Truncate
    returns/yield to the same months as the regression.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Factor composite weights (normalized to sum to 1.0 at load time)
# ---------------------------------------------------------------------------
# The weights below are NOT hand-picked: they are set from the measured
# information coefficients of the `--validate` walk-forward harness. The
# measured ICs for every dimension, and the neutralised ICs, are in
# MODEL_REVIEW.md and VALIDATION_RESULTS.md — read those for the numbers
# rather than this comment, which only explains the SHAPE of the model.
#
# The shape (V5, 2026-10-29):
#
#  * IMPLEMENTATION / COST BLOCK — 42% total.
#    cost 0.10 + tracking_quality 0.11 + index_quality 0.10 +
#    low_volatility 0.11. A passive fund's fee is a KNOWN, FORWARD-LOOKING
#    drag; its cash position, tracking error, the coherence of the index
#    it tracks and its IDIOSYNCRATIC volatility are all things a holder
#    actually experiences. This block was 10% in V3.
#  * TRAILING-PERFORMANCE BLOCK — 33% total.
#    sharpe 0.10 + sortino 0.09 + return 0.08 + momentum 0.03 + yield 0.03.
#    These are measured, not modelled, so they carry real signal — but
#    they are heavily collinear with each other (return vs Sharpe
#    correlates at rho ~0.89) and they are the part of the model that is
#    most exposed to the winner's curse. This block was 60% in V3.
#  * MODEL-IMPLIED BLOCK — 19% total.
#    alpha 0.14 + expected_return 0.05. The alpha is the rolling-blended
#    GROSS regression intercept, shrunk by its own significance: for a
#    passive fund the intercept is not manager skill, it is implementation
#    quality (index misfit + cash drag + sampling) minus fees. The fee is
#    added back so the `cost` dimension can price it exactly once.
#  * FACTOR-LOADING BLOCK — 6% total.
#    quality 0.03 + value 0.03. These are the RMW and HML factor loadings.
#    Their raw ICs were weak or negative on the validation sample, so they
#    carry a token weight rather than being deleted on the strength of one
#    sample.
#
# IMPORTANT: these weights were chosen by looking at information
# coefficients measured on the same sample the harness reports. They are
# an EVIDENCE-INFORMED PRIOR, not an out-of-sample optimum. Re-run
# `--validate` on your own universe before trusting them.
#
# HISTORY (2026-10-30): `expected_return` was 0.05 because the measured IC
# of the Black-Litterman dimension was +0.030. That +0.030 was an ARTEFACT:
# the BL posterior was never actually computed (the view was indexed by row
# number while the prior was indexed by ticker, so the blend silently
# degraded to the market prior alone). With the blend fixed, the dimension
# measures what it claims and its IC is **-0.116** (t = -4.25) — the
# Fama-French premia it assumes genuinely did not pay off over this
# sample. The weight the bug had justified therefore moved to the 3% floor
# used by every other negative-IC dimension, and the freed 0.02 was shared
# among the eight positive-IC dimensions in proportion to their existing
# weights (their relative shape is unchanged).
DEFAULT_WEIGHTS: Dict[str, float] = {
    "alpha": 0.1455,           # rolling-blended gross alpha, significance-shrunk
    "tracking_quality": 0.1123,  # cash drag + tracking error vs a total-return ref
    "low_volatility": 0.1123,    # idiosyncratic (residual) volatility, inverted
    "index_quality": 0.1021,     # factor-model fit of the tracked index
    "cost": 0.1021,              # expense ratio AND all-in cost, inverted
    "sharpe": 0.1021,            # excess return / vol (observed, monthly RF used)
    "sortino": 0.0919,           # R10: split out of the sharpe dimension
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

# ---------------------------------------------------------------------------
# Expense ratio (V4)
# ---------------------------------------------------------------------------
# yfinance 1.0 exposes exactly ONE populated expense field: `netExpenseRatio`,
# and it is quoted in PERCENT units (SPY 0.0945 == 0.0945%). `annualReport-
# ExpenseRatio` / `expenseRatio` / `grossExpenseRatio` were all None across
# an 82-ticker probe, so `netExpenseRatio` is the primary source.
EXPENSE_RATIO_INFO_KEYS: Tuple[str, ...] = (
    "netExpenseRatio",           # percent units (verified in yfinance 1.0)
    "annualReportExpenseRatio",  # percent units in some yfinance builds
    "expenseRatio",
)
# Unit of each candidate key: "percent" (0.0945 == 0.0945%) or "decimal"
# (0.00094 == 0.094%). This is a 100x error in the cost dimension if it is
# wrong, and the sanity band CANNOT catch it in the "percent read as
# decimal" direction: 0.00094 lands comfortably inside [0, 0.05] and would
# be accepted as a 100x-too-small fee, which makes the fund look like the
# cheapest in the universe. The unit therefore has to be right PER KEY.
EXPENSE_RATIO_KEY_UNITS: Dict[str, str] = {
    "netExpenseRatio": "percent",           # verified in yfinance 1.0
    "annualReportExpenseRatio": "percent",  # percent where populated
    "expenseRatio": "decimal",              # Yahoo's schema: a fraction
}
# Sanity band for a plausible equity-ETF expense ratio. Anything outside is
# treated as MISSING rather than trusted (protects against unit surprises).
EXPENSE_RATIO_MIN: float = 0.0      # decimal (0.00%)
EXPENSE_RATIO_MAX: float = 0.05     # decimal (5.00%)

# Securities-lending offset. Large providers say lending revenue offsets a
# meaningful share of the expense ratio (Vanguard quotes 23%-90%; other
# issuers report ~4%-16% depending on the program). The headline expense
# ratio is therefore an UPPER BOUND on the true cost, and the true ranking
# of cheap funds is slightly different from the headline ranking.
#
# This is a single global fraction because yfinance does not expose lending
# revenue per fund. It is a monotone transform, so it does not change the
# ORDERING of the cost dimension at all — it only changes the reported
# dollar cost. Set to 0.0 to use headline expense ratios; the default is
# 0.0 because the offset is issuer-specific and a global guess would be
# wrong for most funds in any case.
SECURITIES_LENDING_OFFSET: float = 0.0

# ---------------------------------------------------------------------------
# Expected return (V4)
# ---------------------------------------------------------------------------
# Assumed ANNUAL expected factor returns used to turn betas into a forward
# expected return:
#     E[R_etf] = RF + alpha + Σ beta_i × E[F_i]
# None => derive from the loaded Fama-French sample (arithmetic mean of the
# monthly factor, annualized) — see factor_engine.expected_factor_returns.
EXPECTED_RETURN_ASSUMPTIONS: Optional[Dict[str, float]] = None
# Shrink the beta-derived expected return toward the universe mean by this
# factor to reflect beta estimation error. 1.0 = no shrinkage.
EXPECTED_RETURN_BETA_SHRINK: float = 0.75

# ---------------------------------------------------------------------------
# Redundancy / clone filtering (V4)
# ---------------------------------------------------------------------------
# SPY, IVV, VOO and SCHB all track the S&P 500 and their monthly returns
# correlate at ~0.999. A ranked list that returns four clones of the same
# index is not a portfolio. Funds whose common-window monthly returns
# correlate at or above this threshold with a better-ranked fund are flagged
# as redundant.
#
# The threshold is deliberately HIGH (0.99). At 0.95 the filter also caught
# QUAL (0.975 vs SPY) and IUSG (0.956) — genuinely different exposures that
# merely share the market's risk profile. At 0.99 the only pairs caught are
# the genuine clones: SPY/IVV/VOO (1.000) and SCHB/VTI (0.996).
REDUNDANCY_CORR_THRESHOLD: float = 0.99
# Minimum common-window months required before a redundancy comparison is
# trusted.
REDUNDANCY_MIN_OBS: int = 24

# ---------------------------------------------------------------------------
# V5: all-in cost, liquidity, closure risk, NAV premium
# ---------------------------------------------------------------------------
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

# Hard screen: funds below this AUM are at material risk of closure.
# Fund-closure studies put the safety threshold near $50M; a niche or
# thematic fund deserves a higher bar than a broad index.
CLOSURE_MIN_AUM_USD: float = 50_000_000.0
CLOSURE_MIN_AUM_NICHE_USD: float = 100_000_000.0
# Morningstar categories considered "niche" (thematic / concentrated).
NICHE_CATEGORY_TOKENS: Tuple[str, ...] = (
    "trading--", "technology", "health", "real estate", "utilities",
    "natural resources", "miscellaneous", "shorted", "tactical",
)

# Screen out funds trading at a persistent premium/discount to NAV.
# A premium is a tax the buyer pays; a discount is often a liquidity
# warning. Both are symptoms of a fund that is not behaving.
MAX_ABS_PREMIUM_TO_NAV: float = 0.01

# ---------------------------------------------------------------------------
# V5: rolling alpha (R8)
# ---------------------------------------------------------------------------
# A single 59-month regression gives a noisy intercept. Averaging the
# alpha across several OVERLAPPING shorter windows uses more of the sample
# and is markedly more stable. Each window is 36 months long.
ALPHA_ROLLING_MONTHS: int = 36
ALPHA_ROLLING_WINDOWS: int = 4
# The trailing span the rolling windows should jointly cover. The step
# between consecutive windows is derived from it:
#     step = (span - window) / (n_windows - 1)
# With the numbers above: (60 - 36) / 3 = 8, so the four windows end at
# T, T-8, T-16 and T-24 and the union runs from T-59 to T.
# This MUST fit inside PRICE_HISTORY_YEARS (5 years = 60 months), otherwise
# the production ranking silently uses fewer windows than the validation
# harness and the two stop measuring the same model.
ALPHA_ROLLING_SPAN_MONTHS: int = 60
# Weight on the rolling alpha vs the single full-window regression when both
# are available.
ALPHA_ROLLING_BLEND: float = 0.60

# ---------------------------------------------------------------------------
# V5: Black-Litterman posterior for the expected return (R7)
# ---------------------------------------------------------------------------
# Prior strength. Larger tau = trust the factor-implied prior more and the
# fund's own (noisy) alpha view less.
BL_TAU: float = 2.0
# Floor on the view's error variance, as a fraction of the prior's total
# factor-return variance. Stops a fund with a suspiciously small HAC
# standard error from dominating its own posterior.
BL_OMEGA_FLOOR_FRACTION: float = 0.05

# ---------------------------------------------------------------------------
# V5: portfolio construction layer (R11)
# ---------------------------------------------------------------------------
PORTFOLIO_MAX_WEIGHT: float = 0.25          # max weight per fund
PORTFOLIO_MIN_MEDIAN_DOLLAR_VOLUME_USD: float = 5_000_000.0
PORTFOLIO_MAX_PAIRWISE_CORR: float = 0.90    # max corr with an existing pick
PORTFOLIO_MAX_PER_CATEGORY: float = 0.40     # max weight per Morningstar category

# ---------------------------------------------------------------------------
# V5: rank stability / multiple-testing deflation (R9)
# ---------------------------------------------------------------------------
# Bootstrap resamples of the peer cross-section used to estimate how often
# a fund stays in the top N. A rank that survives resampling is a rank
# worth acting on; one that does not is a coin flip.
RANK_STABILITY_BOOTSTRAPS: int = 500
RANK_STABILITY_TOP_N: int = 5

# ---------------------------------------------------------------------------
# Time windows / regression settings
# ---------------------------------------------------------------------------
PRICE_HISTORY_YEARS: int = 5
PRICE_INTERVAL: str = "1mo"          # monthly bars for the FF regression
RISK_FREE_TICKER: str = "^TNX"       # 10Y yield; fallback only (see data_loader)
MIN_REGRESSION_OBS: int = 48         # 60-month window typically; funds with
                                     # fewer than 48 months of history can't
                                     # produce reliable FF betas (FMET/GAMR/
                                     # BNGE had ~30 months in V2 — unreliable)
HAC_MAXLAGS: int = 3                 # Newey-West lags for alpha/beta p-values

# Disk cache for price series (V4). The walk-forward harness needs ~11 years
# of monthly bars per fund and re-reads them once per rebalance date; without
# a disk cache every validation run re-downloads the whole universe.
PRICE_CACHE_DIR: Path = Path(".cache") / "prices"
PRICE_CACHE_TTL_DAYS: int = 1

# ---------------------------------------------------------------------------
# Walk-forward validation (V4)
# ---------------------------------------------------------------------------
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
# Why 16: with a 60-month lookback and a 12-month forward window, 16 years
# of prices yields ~130 monthly rebalance dates instead of ~72. More dates
# means a tighter standard error on every information coefficient, and it
# pulls in the 2014-2019 regime (strong value / small-cap) as well as
# 2020-2025 (mega-cap growth) — a genuinely different decade for testing
# whether an edge is a regime artefact.

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
ZSCORE_CLIP: float = 3.0             # winsorize z-scores so one outlier can't dominate
MIN_ZSCORE_OBS: int = 3              # a z-score over <3 funds is meaningless
MIN_WEIGHT_COVERAGE: float = 0.60    # need >=60% of total weight present to rank

# n below which we flip to percentile-based scoring (z-scores are clipped to
# ~2.85 with n=10 and the clip is a no-op — rank-percentiles are more stable).
PERCENTILE_FALLBACK_THRESHOLD: int = 15

# Minimum common-window observations (FF factors × ETF prices) for fundamentals
# to count in the composite. Without this, a fund with only 13 months of overlap
# (GXPD in the consumer-cyclical test) gets scored on a totally different
# window than peers with 58 months, making its return / Sharpe / vol incomparable.
# Set below MIN_REGRESSION_OBS so the regression is the hard gate (48) and
# fundamentals degrade gracefully (36) rather than vanishing entirely.
MIN_FUNDAMENTAL_OBS: int = 36

# ---------------------------------------------------------------------------
# Screening heuristics (regexes, case-insensitive)
# ---------------------------------------------------------------------------
# Morningstar-style category strings returned by yfinance.
# "volatility" was removed — many legitimate equity factor ETFs
# (e.g. "Low Volatility", "MSCI USA Min Vol") have it in the category string
# and the factor model is perfectly valid for them.
NON_EQUITY_CATEGORY_RE: str = (
    r"bond|treasur|government|credit|municipal|commodit|precious metal|"
    r"trading--|digital asset|crypto|currency|allocation|"
    r"money market|inflation[- ]protected|multisector|preferred"
)
# Fund-name tells for leveraged / inverse / single-asset products.
# "volatility" and "ultra|ultrapro|ultrashort" tokens are intentionally NOT
# here: legitimate low-vol equity ETFs (e.g. "Quality Low Volatility") match
# on "volatility", and "ultra" was an over-broad proxy for leverage. True
# leveraged funds still match \b(2x|3x|-1x|-2x|-3x|leveraged|inverse)\b;
# non-equity funds with "ultra" in the name (e.g. UltraShort Treasury) are
# caught by the category filter ("Trading--Inverse Debt" etc.).
NON_EQUITY_NAME_RE: str = (
    r"\b(2x|3x|-1x|-2x|-3x|leveraged|inverse|bear|"
    r"vix|bitcoin|ethereum|gold|silver|bond|treasury|aggregate|"
    r"municipal|currency)\b"
)
# Domestic-only filter (CATEGORY-based, not name-based). The V2 name-based
# filter caught US-themed "Global X" funds but missed EFA / VEA / IEFA / EEM
# / IEMG / VWO (none have international tokens in their names). Morningstar
# categories reliably classify these as Foreign / Emerging / World equity.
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

# ---------------------------------------------------------------------------
# Fama-French data
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# International / foreign-holding detection
# ---------------------------------------------------------------------------
# yfinance's `funds_data.top_holdings` carries a country column for many ETFs.
# If a fund's top-10 holdings have >=FOREIGN_HOLDING_THRESHOLD non-US entries,
# we mark the FF regression result as unreliable for cross-sectional comparison
# (US factors + non-US fundamentals don't mix well — see GAMR/ESPO/FMET/BNGE).
FOREIGN_HOLDING_THRESHOLD: float = 0.30   # >=30% non-US in top holdings
