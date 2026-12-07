"""Estimation error for daily return statistics.

All functions take per-period excess returns. Sharpe ratios, alphas and their standard errors
are annualized by the periods-per-year argument. References:
    Newey and West (1987, 1994)   HAC covariance and the plug-in lag rule
    Blume (1971), Vasicek (1973)  beta shrinkage
    Lo (2002), Mertens (2002)     Sharpe-ratio standard errors
    Bailey and Lopez de Prado (2012, 2014)  probabilistic and deflated Sharpe ratios
    Ledoit and Wolf (2008)        test of equal Sharpe ratios
    Politis and Romano (1994)     stationary bootstrap
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def resolve_lags(rule, n):
    """An integer lag count, or 'newey_west_rule': floor(4 (n / 100)^(2/9))."""
    if rule == 'newey_west_rule':
        return int(np.floor(4 * (n / 100) ** (2 / 9)))
    if isinstance(rule, bool) or not isinstance(rule, int) or rule < 0:
        raise ValueError(f'hac_lags must be a non-negative integer or "newey_west_rule", got {rule!r}')
    return rule


def long_run_cov(x, lags):
    """Newey-West (Bartlett) long-run covariance of the columns of x."""
    x = np.asarray(x, float)
    x = (x - x.mean(axis=0)).reshape(len(x), -1)
    n = len(x)
    cov = x.T @ x / n
    for k in range(1, lags + 1):
        gamma = x[k:].T @ x[:-k] / n
        cov += (1 - k / (lags + 1)) * (gamma + gamma.T)
    return cov


def hac_regression(y, factors, lags, periods):
    """OLS of excess returns on factor returns with Newey-West standard errors."""
    X = sm.add_constant(pd.DataFrame(factors).astype(float), has_constant='add')
    fit = sm.OLS(np.asarray(y, float), X.to_numpy()).fit(cov_type='HAC', cov_kwds={'maxlags': lags})
    names = list(X.columns[1:])
    return {'observations': int(len(X)), 'hac_lags': lags,
            'alpha_annual': float(fit.params[0] * periods), 'alpha_t': float(fit.tvalues[0]),
            'alpha_p': float(fit.pvalues[0]), 'r_squared': float(fit.rsquared),
            'residual_vol_annual': float(np.sqrt(fit.scale * periods)),
            'loadings': {n: {'coef': float(fit.params[i + 1]), 'se': float(fit.bse[i + 1]),
                             't': float(fit.tvalues[i + 1])} for i, n in enumerate(names)}}


def adjusted_betas(beta, se, blume_raw_weight, prior_mean, prior_sd):
    """Blume: w * raw + (1 - w) * prior mean. Vasicek: precision-weighted mean of raw and prior."""
    shrink = prior_sd ** 2 / (prior_sd ** 2 + se ** 2)
    return {'blume': blume_raw_weight * beta + (1 - blume_raw_weight) * prior_mean,
            'vasicek': shrink * beta + (1 - shrink) * prior_mean, 'vasicek_weight_on_raw': shrink}


def sharpe_stats(excess, lags, periods, benchmark_sharpe):
    """Sharpe ratio with three standard errors and the probabilistic Sharpe ratio.

    iid_normal: Lo (2002), sqrt((1 + SR^2 / 2) / T).
    non_normal: Mertens (2002), adds skewness and kurtosis.
    hac: delta method on the mean and variance with a Newey-West covariance (Lo's GMM form).
    psr: P(true Sharpe > benchmark_sharpe), Bailey and Lopez de Prado (2012).
    """
    r = np.asarray(excess, float)
    n, mu, sd = len(r), r.mean(), r.std(ddof=1)
    sr = mu / sd
    skew, kurt = float(stats.skew(r)), float(stats.kurtosis(r, fisher=False))
    moments = np.column_stack([r - mu, (r - mu) ** 2 - sd ** 2])
    grad = np.array([1 / sd, -mu / (2 * sd ** 3)])
    se_hac = np.sqrt(grad @ long_run_cov(moments, lags) @ grad / n)
    root = np.sqrt(periods)
    return {'observations': n, 'sharpe': sr * root, 'skewness': skew, 'kurtosis': kurt,
            'se_iid_normal': np.sqrt((1 + sr ** 2 / 2) / n) * root,
            'se_non_normal': np.sqrt((1 - skew * sr + (kurt - 1) / 4 * sr ** 2) / n) * root,
            'se_hac': float(se_hac * root), 'hac_lags': lags,
            'psr_benchmark_sharpe': benchmark_sharpe,
            'psr': probabilistic_sharpe(sr, benchmark_sharpe / root, n, skew, kurt)}


def probabilistic_sharpe(sr, benchmark, n, skew, kurt):
    """Per-period Sharpe ratios in; probability that the true Sharpe exceeds the benchmark."""
    return float(stats.norm.cdf((sr - benchmark) * np.sqrt(n - 1)
                                / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)))


def deflated_sharpe(excess, trial_sharpes, periods):
    """Bailey and Lopez de Prado (2014): the PSR against the Sharpe ratio expected from the best of
    N unskilled trials, given the variance of the trials' (annualized) Sharpe ratios."""
    r = np.asarray(excess, float)
    trials = np.asarray(trial_sharpes, float) / np.sqrt(periods)
    n_trials = len(trials)
    if n_trials < 2:
        raise ValueError('deflated Sharpe needs at least two trials')
    expected_max = np.sqrt(trials.var(ddof=1)) * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n_trials)
                                                 + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
    sr = r.mean() / r.std(ddof=1)
    return {'trials': n_trials, 'trial_sharpe_sd': float(trials.std(ddof=1) * np.sqrt(periods)),
            'expected_max_sharpe': float(expected_max * np.sqrt(periods)), 'sharpe': float(sr * np.sqrt(periods)),
            'deflated_sharpe': probabilistic_sharpe(sr, expected_max, len(r), float(stats.skew(r)),
                                                    float(stats.kurtosis(r, fisher=False)))}


def _sharpe_difference(m):
    a, b, c, d = m
    s1, s2 = c - a * a, d - b * b
    return a / np.sqrt(s1) - b / np.sqrt(s2), np.array([c / s1 ** 1.5, -d / s2 ** 1.5,
                                                         -a / (2 * s1 ** 1.5), b / (2 * s2 ** 1.5)])


def sharpe_difference_test(excess_a, excess_b, lags, periods, block, draws, seed):
    """Ledoit and Wolf (2008): Sharpe(a) - Sharpe(b) with a HAC standard error, and a p-value from a
    studentized circular block bootstrap."""
    y = np.column_stack([excess_a, excess_b, np.square(excess_a), np.square(excess_b)]).astype(float)
    n = len(y)
    diff, grad = _sharpe_difference(y.mean(axis=0))
    se = np.sqrt(grad @ long_run_cov(y, lags) @ grad / n)
    blocks = n // block
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(draws):
        starts = rng.integers(0, n, blocks)
        sample = y[(starts[:, None] + np.arange(block)) % n]
        flat = sample.reshape(-1, 4)
        d, g = _sharpe_difference(flat.mean(axis=0))
        zeta = (sample - flat.mean(axis=0)).sum(axis=1) / np.sqrt(block)
        se_star = np.sqrt(g @ (zeta.T @ zeta / blocks) @ g / len(flat))
        exceed += abs(d - diff) / se_star >= abs(diff) / se
    root = np.sqrt(periods)
    return {'observations': n, 'sharpe_difference': float(diff * root), 'se_hac': float(se * root),
            'hac_lags': lags, 'p_hac': float(2 * stats.norm.sf(abs(diff) / se)),
            'p_bootstrap': (exceed + 1) / (draws + 1), 'block': block, 'draws': draws}


def stationary_bootstrap_indices(n, mean_block, draws, rng):
    """Politis and Romano (1994): blocks of geometric length with the given mean, wrapping around."""
    idx = np.empty((draws, n), dtype=int)
    idx[:, 0] = rng.integers(0, n, draws)
    restart = rng.random((draws, n)) < 1 / mean_block
    fresh = rng.integers(0, n, (draws, n))
    for t in range(1, n):
        idx[:, t] = np.where(restart[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def bootstrap_intervals(excess, market_excess, periods, mean_block, draws, confidence, seed):
    """Stationary-bootstrap percentile intervals for the Sharpe ratio, CAPM alpha and beta."""
    r, m = np.asarray(excess, float), np.asarray(market_excess, float)
    idx = stationary_bootstrap_indices(len(r), mean_block, draws, np.random.default_rng(seed))
    rs, ms = r[idx], m[idx]
    sharpe = rs.mean(axis=1) / rs.std(axis=1, ddof=1) * np.sqrt(periods)
    mc = ms - ms.mean(axis=1, keepdims=True)
    beta = (mc * (rs - rs.mean(axis=1, keepdims=True))).sum(axis=1) / (mc ** 2).sum(axis=1)
    alpha = (rs.mean(axis=1) - beta * ms.mean(axis=1)) * periods
    q = [(1 - confidence) / 2, (1 + confidence) / 2]
    out = {'draws': draws, 'mean_block': mean_block, 'confidence': confidence}
    for name, values in [('sharpe', sharpe), ('alpha_annual', alpha), ('beta', beta)]:
        lo, hi = np.quantile(values, q)
        out[name] = [float(lo), float(hi)]
    return out


def overlay_episodes(values, overlay, base, periods_off):
    """Return of the overlay and base portfolios over each risk-off spell, from the close where the
    switch was made to the close where it was reversed (or the last date if still open)."""
    rows = []
    for start, end in periods_off:
        span = values.loc[start:end] if end is not None else values.loc[start:]
        a = span[overlay].iloc[-1] / span[overlay].iloc[0] - 1
        b = span[base].iloc[-1] / span[base].iloc[0] - 1
        rows.append({'risk_off_from': str(pd.Timestamp(start).date()),
                     'risk_on_again': None if end is None else str(pd.Timestamp(end).date()),
                     'trading_days': len(span) - 1, 'overlay_return': float(a), 'base_return': float(b),
                     'gap': float(a - b)})
    return rows


def paired_difference(excess_a, excess_b, lags, periods):
    """Mean daily return gap a - b, annualized, with a Newey-West t-statistic."""
    d = np.asarray(excess_a, float) - np.asarray(excess_b, float)
    fit = sm.OLS(d, np.ones((len(d), 1))).fit(cov_type='HAC', cov_kwds={'maxlags': lags})
    return {'observations': len(d), 'mean_gap_annual': float(fit.params[0] * periods),
            't': float(fit.tvalues[0]), 'p': float(fit.pvalues[0]), 'hac_lags': lags}
