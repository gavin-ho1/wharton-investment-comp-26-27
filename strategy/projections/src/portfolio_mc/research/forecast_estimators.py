"""Data-estimated factor means and empirical-Bayes stock-intercept shrinkage."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def hac_crossproduct(scores, lags):
    scores = np.asarray(scores, float)
    if scores.ndim != 2 or lags < 0 or lags >= len(scores):
        raise ValueError('invalid HAC scores/lags')
    cov = scores.T @ scores
    for lag in range(1, lags + 1):
        cross = scores[lag:].T @ scores[:-lag]
        cov += (1 - lag / (lags + 1)) * (cross + cross.T)
    return (cov + cov.T) / 2


def alpha_shrinkage(alpha, covariance, tolerance, eigen_floor):
    """Correlated-noise EB: alpha_hat ~ N(alpha,V), alpha ~ N(0,tau²I)."""
    eig, vec = np.linalg.eigh(covariance)
    if eig.min() < -eigen_floor:
        raise ValueError('alpha covariance materially non-PSD')
    eig = np.maximum(eig, eigen_floor)
    projected = vec.T @ alpha
    upper = float(np.max(projected ** 2))
    def objective(tau2):
        return float(np.log(eig + tau2).sum() + (projected ** 2 / (eig + tau2)).sum())
    if upper == 0:
        tau2 = 0.
    else:
        fit = minimize_scalar(objective, bounds=(0., upper), method='bounded', options={'xatol': tolerance})
        if not fit.success:
            raise RuntimeError('empirical-Bayes marginal likelihood did not converge')
        tau2 = float(fit.x) if objective(fit.x) < objective(0.) else 0.
    inverse = (vec / (eig + tau2)) @ vec.T
    return tau2, inverse, int((np.linalg.eigvalsh(covariance) < eigen_floor).sum())


@dataclass
class MeanFit:
    assets: list
    gross: np.ndarray
    zero_alpha_gross: np.ndarray
    raw_alpha_gross: np.ndarray
    table: pd.DataFrame
    factor_table: pd.DataFrame
    details: dict


def estimate_means(data, rf_history, rf_forecast_monthly, cfg):
    F = data.factor_monthly.copy()
    rf = rf_history.reindex(F.index)
    if rf.isna().any():
        raise ValueError('risk-free history missing on factor dates')
    F[data.market_factor] -= rf
    if cfg['factor_lookback_months'] is not None:
        Fmean = F.loc[F.index >= F.index.max() - cfg['factor_lookback_months'] + 1]
        if len(Fmean) != cfg['factor_lookback_months']:
            raise ValueError('factor lookback not fully available')
    else:
        Fmean = F
    mean_factor = Fmean.mean().values
    K = F.shape[1]
    N = len(data.assets)
    scores = np.zeros((len(F), N * (K + 1)))
    theta = np.empty((N, K + 1))
    counts = []
    for i, asset in enumerate(data.assets):
        pair = pd.concat([data.asset_monthly[asset], rf, F], axis=1).dropna()
        if len(pair) < cfg['minimum_asset_months']:
            raise ValueError(f'{asset}: only {len(pair)} usable observations')
        y = pair.iloc[:, 0].values - pair.iloc[:, 1].values
        X = np.column_stack([np.ones(len(pair)), pair.iloc[:, 2:].values])
        if np.linalg.matrix_rank(X) != X.shape[1]:
            raise ValueError(f'{asset}: singular factor design')
        inv = np.linalg.inv(X.T @ X)
        theta[i] = inv @ X.T @ y
        residual = y - X @ theta[i]
        influence = (X * residual[:, None]) @ inv
        # Unobserved months have zero influence, not fabricated zero asset returns.
        positions = F.index.get_indexer(pair.index)
        if (positions < 0).any():
            raise ValueError('regression dates outside factor history')
        scores[positions, i * (K + 1):(i + 1) * (K + 1)] = influence
        counts.append(len(pair))
    V = hac_crossproduct(scores, cfg['hac_lags'])
    alpha_positions = np.arange(N) * (K + 1)
    Va = V[np.ix_(alpha_positions, alpha_positions)]
    tau2, inverse, regularized = alpha_shrinkage(theta[:, 0], Va,
        cfg['eb_optimizer_tolerance'], cfg['covariance_eigenvalue_floor'])
    correction = V[:, alpha_positions] @ inverse @ theta[:, 0]
    posterior = (theta.ravel() - correction).reshape(N, K + 1)
    expected = rf_forecast_monthly + posterior[:, 0] + posterior[:, 1:] @ mean_factor
    raw = rf_forecast_monthly + theta[:, 0] + theta[:, 1:] @ mean_factor
    zero = rf_forecast_monthly + theta[:, 1:] @ mean_factor
    for label, values in [('empirical_bayes', expected), ('raw_alpha', raw), ('zero_alpha', zero)]:
        if not np.isfinite(values).all() or (values <= -1).any():
            raise ValueError(f'{label}: invalid gross forecast; no truncation or fallback')
    table = pd.DataFrame({'asset': data.assets, 'observations': counts,
        'raw_alpha_monthly': theta[:, 0], 'shrunk_alpha_monthly': posterior[:, 0],
        'alpha_hac_se': np.sqrt(np.diag(Va)), 'mean_monthly_simple': expected,
        'annual_equivalent_of_monthly_mean': (1 + expected) ** 12 - 1,
        'zero_alpha_mean_monthly': zero, 'raw_alpha_mean_monthly': raw})
    for j, name in enumerate(F):
        table['beta_' + name] = posterior[:, j + 1]
    factor_se = np.sqrt(np.diag(hac_crossproduct((Fmean.values - mean_factor) / len(Fmean), cfg['hac_lags'])))
    factor_table = pd.DataFrame({'factor': F.columns, 'monthly_excess_mean': mean_factor,
        'mean_hac_se': factor_se, 'n_months': len(Fmean)})
    return MeanFit(data.assets, 1 + expected, 1 + zero, 1 + raw, table, factor_table,
        {'alpha_prior_center': 0., 'alpha_prior_variance_estimated': tau2,
         'rf_forecast_monthly_from_data': rf_forecast_monthly,
         'factor_window': [str(Fmean.index.min()), str(Fmean.index.max())],
         'numerically_regularized_alpha_eigenvalues': regularized,
         'method': 'OLS factor excess returns; joint HAC uncertainty; zero-centered empirical-Bayes alpha prior'})
