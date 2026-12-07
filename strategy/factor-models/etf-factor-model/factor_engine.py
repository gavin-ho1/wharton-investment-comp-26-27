"""FF5 and momentum regressions with Newey-West standard errors."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, asdict
from typing import List, Optional

import numpy as np
import pandas as pd

from config import (ALPHA_SIGNIFICANCE_CAP, ALPHA_ROLLING_BLEND,
                    ALPHA_ROLLING_MONTHS, ALPHA_ROLLING_SPAN_MONTHS,
                    ALPHA_ROLLING_WINDOWS,
                    BL_OMEGA_FLOOR_FRACTION, BL_TAU,
                    EXPECTED_RETURN_BETA_SHRINK, FOREIGN_HOLDING_THRESHOLD,
                    HAC_MAXLAGS, MIN_REGRESSION_OBS)
from data_loader import compute_monthly_returns, fetch_etf_prices

logger = logging.getLogger(__name__)

FACTOR_COLS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
BETA_COLS = ["beta_mkt", "beta_smb", "beta_hml", "beta_rmw", "beta_cma", "beta_mom"]


@dataclass
class FactorResult:
    ticker: str
    alpha_annualized: float          # monthly intercept x 12 (arithmetic)
    alpha_pvalue: float              # HAC (Newey-West) p-value
    alpha_se_annualized: float       # HAC standard error of the intercept,
                                     # annualized; the Black-Litterman view
                                     # uncertainty.
    alpha_tstat: float               # HAC (Newey-West) t-statistic.
                                     # main._alpha_score uses it to put alpha on
                                     # a z-score-comparable scale.
    beta_mkt: float
    beta_smb: float
    beta_hml: float
    beta_rmw: float
    beta_cma: float
    beta_mom: float
    r_squared: float
    r_squared_adj: float
    residual_volatility_ann: float
    n_obs: int
    period: str
    factors_unreliable: bool = False # True if heavy non-US holdings detected;
                                     # the US FF regression does not apply.

    def as_dict(self) -> dict:
        return asdict(self)


def _foreign_share_in_top_holdings(ticker: str) -> Optional[float]:
    try:
        import yfinance as yf
        th = yf.Ticker(ticker).funds_data.top_holdings
        if th is None or len(th) == 0:
            return None
        if "country" not in th.columns:
            return None
        c = th["country"].astype(str).str.upper()
        # "United States" is the canonical entry; some entries include state.
        us_mask = c.str.contains("UNITED STATES", na=False)
        return float((~us_mask).sum() / len(th))
    except Exception as exc:
        logger.debug("top_holdings unavailable for %s: %s", ticker, exc)
        return None


def regress_etf(ticker: str, prices: pd.Series, factors: pd.DataFrame,
                *, min_obs: int = MIN_REGRESSION_OBS,
                check_foreign: bool = True) -> Optional[FactorResult]:
    """R_i - R_f = a + b1(Mkt-RF) + b2 SMB + b3 HML + b4 RMW + b5 CMA + b6 Mom + e."""
    import statsmodels.api as sm

    rets_full = compute_monthly_returns(prices).rename("R_i")
    if rets_full.empty:
        logger.warning("%s: no returns", ticker)
        return None

    merged = factors.join(rets_full, how="inner").dropna(subset=["R_i", "RF", *FACTOR_COLS])
    if len(merged) < min_obs:
        logger.warning("%s: only %d overlapping obs (need >=%d)", ticker, len(merged), min_obs)
        return None

    y = merged["R_i"] - merged["RF"]
    X = sm.add_constant(merged[FACTOR_COLS])
    try:
        # Newey-West SEs: monthly ETF residuals are mildly autocorrelated /
        # heteroskedastic, so classical OLS p-values are overconfident.
        model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_MAXLAGS}, use_t=True)
    except Exception as exc:
        logger.warning("%s: OLS failed: %s", ticker, exc)
        return None

    b = model.params
    foreign_share = _foreign_share_in_top_holdings(ticker) if check_foreign else None
    factors_unreliable = (foreign_share is not None
                          and foreign_share >= FOREIGN_HOLDING_THRESHOLD)
    if factors_unreliable:
        logger.warning("%s: %.0f%% non-US in top holdings → regression unreliable for "
                       "US factors", ticker, foreign_share * 100)

    return FactorResult(
        ticker=ticker,
        alpha_annualized=float(b["const"]) * 12.0,
        alpha_pvalue=float(model.pvalues["const"]),
        # The intercept standard error scales by 12; sqrt(12) applies to volatility.
        alpha_se_annualized=float(model.bse["const"]) * 12.0,
        alpha_tstat=float(model.tvalues["const"]),
        beta_mkt=float(b["Mkt-RF"]), beta_smb=float(b["SMB"]), beta_hml=float(b["HML"]),
        beta_rmw=float(b["RMW"]), beta_cma=float(b["CMA"]), beta_mom=float(b["Mom"]),
        r_squared=float(model.rsquared),
        r_squared_adj=float(model.rsquared_adj),
        residual_volatility_ann=float(np.sqrt(model.mse_resid) * np.sqrt(12.0)),
        n_obs=int(model.nobs),
        period=f"{merged.index[0]} -> {merged.index[-1]}",
        factors_unreliable=factors_unreliable,
    )


def regress_universe(tickers: List[str], factors: pd.DataFrame,
                     *, check_foreign: bool = True) -> pd.DataFrame:
    """Run the regression for every ticker; tidy DataFrame (n_obs=0 on failure)."""
    rows = []
    total = len(tickers)
    t0 = time.time()
    for i, sym in enumerate(tickers, start=1):
        try:
            res = regress_etf(sym, fetch_etf_prices(sym), factors,
                              check_foreign=check_foreign)
            rows.append(res.as_dict() if res is not None else {"ticker": sym, "n_obs": 0})
        except Exception as exc:
            logger.warning("Regression skipped for %s: %s", sym, exc)
            rows.append({"ticker": sym, "n_obs": 0})
        if total >= 20 and (i % max(1, total // 20) == 0 or i == total):
            logger.info("regression %d/%d (%.0fs elapsed)", i, total,
                        time.time() - t0)
    return pd.DataFrame(rows)


def expected_factor_returns(factors: pd.DataFrame,
                             assumptions: Optional[dict] = None) -> dict:
    """Annualized expected returns for the risk-free rate and each factor."""
    if assumptions:
        return {k: float(v) for k, v in assumptions.items()}
    out: dict = {}
    for col in ["RF", *FACTOR_COLS]:
        if col in factors.columns and len(factors):
            out[col] = float(factors[col].mean() * 12.0)
    return out


def compute_expected_returns(factor_results: pd.DataFrame, factors: pd.DataFrame, *,
                              assumptions: Optional[dict] = None,
                              shrink: float = EXPECTED_RETURN_BETA_SHRINK
                              ) -> pd.Series:
    """Factor-implied forward expected return per fund."""
    if factor_results is None or len(factor_results) == 0:
        return pd.Series(dtype=float)
    exp_f = expected_factor_returns(factors, assumptions)
    if "RF" not in exp_f:
        return pd.Series(np.nan, index=factor_results.index)

    betas = factor_results.reindex(columns=BETA_COLS).astype(float)
    # Partial pooling toward the cross-sectional median beta.
    med = betas.median(skipna=True)
    shrunk = med + shrink * (betas - med)

    contrib = pd.Series(0.0, index=factor_results.index)
    for col, bcol in zip(FACTOR_COLS, BETA_COLS):
        if col not in exp_f:
            continue
        contrib += shrunk[bcol].fillna(0.0) * exp_f[col]

    alpha = factor_results.get("alpha_annualized", pd.Series(np.nan, index=factor_results.index))
    pval = factor_results.get("alpha_pvalue", pd.Series(np.nan, index=factor_results.index))
    sig = pval.apply(lambda p: significance_shrink(p, ALPHA_SIGNIFICANCE_CAP))
    alpha_eff = alpha.astype(float) * sig

    return exp_f["RF"] + alpha_eff.fillna(0.0) + contrib


def _fast_ols_t(y: np.ndarray, X: np.ndarray):
    """OLS with classical t-statistics, via numpy."""
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(n - k, 1)
    sigma2 = float(resid @ resid) / dof
    xtx_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(xtx_inv) * sigma2, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, beta / se, 0.0)
    return beta, se, t, dof


def _t_pvalue(t: float, dof: int) -> float:
    """Two-sided p-value for a t-statistic."""
    from scipy import stats
    return float(2.0 * stats.t.sf(abs(t), max(dof, 1)))


def rolling_alpha(ticker: str, prices: pd.Series, factors: pd.DataFrame, *,
                  window_months: int = ALPHA_ROLLING_MONTHS,
                  n_windows: int = ALPHA_ROLLING_WINDOWS,
                  span_months: int = ALPHA_ROLLING_SPAN_MONTHS,
                  min_obs: int = 24) -> Optional[dict]:
    """Alpha estimated over several OVERLAPPING shorter windows."""
    rets = compute_monthly_returns(prices)
    if rets.empty:
        return None

    months = list(factors.index.intersection(rets.index))
    if len(months) < max(min_obs, window_months // 2):
        return None

    alphas, tstats, pvalues = [], [], []
    if n_windows > 1:
        step = max(1, (span_months - window_months) // (n_windows - 1))
    else:
        step = max(1, span_months - window_months)
    for i in range(n_windows):
        end_idx = len(months) - 1 - i * step
        if end_idx < min_obs - 1:
            break
        end = months[end_idx]
        start = months[max(0, end_idx - window_months + 1)]
        fac_win = factors.loc[start:end]
        if len(fac_win) < min_obs:
            continue
        merged = fac_win.join(rets.rename("R_i"), how="inner").dropna(
            subset=["R_i", "RF", *FACTOR_COLS])
        if len(merged) < min_obs:
            continue
        y = (merged["R_i"] - merged["RF"]).values.astype(float)
        X = np.column_stack([np.ones(len(merged))] +
                            [merged[c].values.astype(float) for c in FACTOR_COLS])
        beta, _se, t, dof = _fast_ols_t(y, X)
        alphas.append(float(beta[0]) * 12.0)
        tstats.append(float(t[0]))
        pvalues.append(_t_pvalue(float(t[0]), dof))

    if not alphas:
        return None
    arr_a = np.asarray(alphas, dtype=float)
    return {
        "rolling_alpha_annualized": float(arr_a.mean()),
        "rolling_alpha_t": float(np.mean(tstats)),
        "rolling_alpha_p": float(np.median(pvalues)),
        "rolling_alpha_consistency": float((arr_a > 0).mean()),
        "rolling_alpha_windows": len(alphas),
    }


def blend_alpha(single: pd.Series, rolling: Optional[pd.Series],
                expense_ratio: Optional[pd.Series] = None,
                *, weight: float = ALPHA_ROLLING_BLEND) -> pd.Series:
    """Blend the full-window alpha with the rolling-window average."""
    s = pd.to_numeric(single, errors="coerce")
    fee = (pd.to_numeric(expense_ratio, errors="coerce").fillna(0.0)
           if expense_ratio is not None else pd.Series(0.0, index=s.index))
    fee = fee.reindex(s.index).fillna(0.0)
    s_gross = s + fee
    if rolling is None:
        return s_gross
    r = pd.to_numeric(rolling, errors="coerce")
    if r is None or len(r) == 0 or r.isna().all():
        return s_gross
    r_gross = r + fee.reindex(r.index).fillna(0.0)
    blended = weight * r_gross + (1.0 - weight) * s_gross
    return blended.where(r.notna(), s_gross)


def black_litterman_prior(returns: pd.DataFrame, weights: pd.Series, *,
                          risk_aversion: float = 2.5) -> pd.Series:
    """Market-implied equilibrium expected EXCESS returns (reverse optimisation)."""
    if returns is None or returns.empty or len(returns) < 3:
        return pd.Series(dtype=float)
    cols = [c for c in returns.columns if c in weights.index]
    if len(cols) < 3:
        return pd.Series(dtype=float)
    r = returns[cols].dropna()
    if len(r) < 3:
        return pd.Series(dtype=float)
    sigma = r.cov() * 12.0
    w = weights.reindex(cols).astype(float).fillna(0.0)
    if float(w.sum()) <= 0:
        w = pd.Series(1.0, index=cols)
    w = w / w.sum()
    return risk_aversion * sigma.dot(w)


def black_litterman_expected_returns(prior_market: pd.Series,
                                     view: pd.Series,
                                     cov: pd.DataFrame,
                                     omega: pd.Series, *,
                                     tau: float = BL_TAU) -> pd.Series:
    """Blend a market-implied prior with factor-model views."""
    if prior_market is None or len(prior_market) < 2:
        return prior_market
    idx = prior_market.index
    try:
        prior = prior_market.astype(float)
        q = view.reindex(idx).astype(float)
        sigma = cov.reindex(index=idx, columns=idx).astype(float)
        om = omega.reindex(idx).astype(float)
    except Exception as exc:
        logger.warning("Black-Litterman setup failed (%s); using factor prior", exc)
        return prior_market

    ok = prior.notna() & q.notna()
    if int(ok.sum()) < 2:
        logger.warning(
            "Black-Litterman: only %d of %d views could be aligned to the "
            "prior; falling back to the unblended market prior",
            int(ok.sum()), len(idx))
        return prior_market
    prior = prior.fillna(float(prior.median()))
    q = q.fillna(float(q.median()))
    med_om = float(np.nanmedian(om.values)) if len(om) else 0.0
    if not np.isfinite(med_om) or med_om <= 0:
        med_om = 1e-4
    om = om.where(np.isfinite(om) & (om > 0), np.nan).fillna(med_om)

    sigma = sigma.fillna(0.0)
    ridge = max(float(np.trace(sigma.values)) / max(len(idx), 1), 1e-8) * 1e-6
    sigma = sigma + ridge * np.eye(len(idx))

    try:
        ts = tau * sigma
        ts_inv_pi = np.linalg.solve(ts, prior.values)
        ts_inv = np.linalg.inv(ts)
        om_inv_q = q.values / om.values
        om_inv = 1.0 / om.values
        A = ts_inv + np.diag(om_inv)
        b = ts_inv_pi + om_inv_q
        post = np.linalg.solve(A, b)
    except np.linalg.LinAlgError as exc:
        logger.warning("Black-Litterman solve failed (%s); using factor prior", exc)
        return prior_market

    out = prior.copy()
    out.loc[idx] = post
    return out


def bl_expected_returns(frame: pd.DataFrame, factors: pd.DataFrame,
                        ret_window: pd.DataFrame,
                        aum: pd.Series,
                        rf_annual: float, *,
                        assumptions: Optional[dict] = None,
                        tau: float = BL_TAU,
                        omega_floor: float = BL_OMEGA_FLOOR_FRACTION
                        ) -> pd.Series:
    """Black-Litterman posterior expected return per fund (R7)."""
    if frame is None or len(frame) < 1:
        return pd.Series(np.nan, index=frame.index if frame is not None else None,
                         dtype=float)
    idx = frame.index
    exp_f = expected_factor_returns(factors, assumptions)
    if "RF" not in exp_f:
        return pd.Series(np.nan, index=idx, dtype=float)

    betas = frame.reindex(columns=BETA_COLS).astype(float)
    alphas = frame.get("alpha_annualized", pd.Series(np.nan, index=idx)).astype(float)
    pvals = frame.get("alpha_pvalue", pd.Series(np.nan, index=idx)).astype(float)

    med = betas.median(skipna=True)
    shrunk = med + EXPECTED_RETURN_BETA_SHRINK * (betas - med)
    contrib = pd.Series(0.0, index=idx)
    for col, bcol in zip(FACTOR_COLS, BETA_COLS):
        if col in exp_f:
            contrib = contrib + shrunk[bcol].fillna(0.0) * exp_f[col]
    sig = pvals.apply(lambda p: significance_shrink(p, ALPHA_SIGNIFICANCE_CAP))
    view = contrib + alphas.fillna(0.0) * sig

    tickers = frame["ticker"].astype(str)
    if not tickers.is_unique:
        logger.warning("BL: duplicate tickers in frame; keeping the first row each")
    ticker_index = pd.Index(tickers)
    view_by_ticker = pd.Series(view.to_numpy(), index=ticker_index)
    view_by_ticker = view_by_ticker.groupby(level=0).first()

    # A cross-section of one cannot support the BL solve, but the factor
    # view is still meaningful — return it rather than NaN.
    if len(frame) < 2:
        return pd.Series(rf_annual + view.to_numpy(), index=idx, dtype=float)

    if ret_window is None or ret_window.empty or len(ret_window.columns) < 3:
        return pd.Series(rf_annual + view.to_numpy(), index=idx, dtype=float)

    cols = [c for c in ret_window.columns if c in set(tickers)]
    if len(cols) < 2:
        return pd.Series(rf_annual + view.to_numpy(), index=idx, dtype=float)
    r = ret_window[cols].dropna()
    if len(r) < 2:
        return pd.Series(rf_annual + view.to_numpy(), index=idx, dtype=float)
    w = aum.reindex(cols).astype(float).fillna(0.0)
    if float(w.sum()) <= 0:
        w = pd.Series(1.0, index=cols)
    try:
        prior = black_litterman_prior(r, w)
    except Exception as exc:
        logger.warning("BL prior failed (%s); using factor view", exc)
        return pd.Series(rf_annual + view.to_numpy(), index=idx, dtype=float)

    # view uncertainty: the alpha's own standard error plus a common
    # term for "the factor premia could be wrong"
    common_var = float(np.var(view.values)) if len(view) > 1 else 0.0
    if not np.isfinite(common_var) or common_var <= 0:
        common_var = 1e-4
    se = frame.get("alpha_se_annualized")
    se = se.reindex(idx).astype(float) if se is not None else pd.Series(np.nan, index=idx)
    omega = se.fillna(0.0).pow(2) + common_var
    omega = omega.clip(lower=omega_floor * common_var)
    omega_by_ticker = pd.Series(omega.to_numpy(), index=ticker_index)
    omega_by_ticker = omega_by_ticker.groupby(level=0).first()

    try:
        cov = r.cov() * 12.0
        post = black_litterman_expected_returns(prior, view_by_ticker, cov,
                                                 omega_by_ticker, tau=tau)
    except Exception as exc:
        logger.warning("BL posterior failed (%s); using factor view", exc)
        post = view_by_ticker

    out = (rf_annual + post).reindex(pd.Index(pd.unique(tickers)))
    # Map back onto the frame's ROW order. `post` is indexed by ticker and
    # has a unique index; the frame's ticker list may repeat, which is
    # allowed as a reindex TARGET (it is not allowed as a source).
    out = out.reindex(pd.Index(tickers))
    return pd.Series(out.to_numpy(), index=idx, dtype=float)


def gross_alpha(alpha_annualized: pd.Series, expense_ratio: pd.Series) -> pd.Series:
    """Pre-fee tracking skill: net FF alpha + the fund's annual expense ratio."""
    a = pd.to_numeric(alpha_annualized, errors="coerce")
    e = pd.to_numeric(expense_ratio, errors="coerce")
    return a + e.fillna(0.0)


def significance_shrink(pvalue: float, cap: float = ALPHA_SIGNIFICANCE_CAP) -> float:
    """min(cap, -log10(p)) / cap, clipped to [0, 1]. p outside (0, 1] -> 0."""
    try:
        p = float(pvalue)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(p) or p <= 0.0 or p > 1.0:
        return 0.0
    return float(min(cap, -np.log10(p)) / cap)
