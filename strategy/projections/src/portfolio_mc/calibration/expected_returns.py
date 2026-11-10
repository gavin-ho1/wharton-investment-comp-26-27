"""Expected monthly simple gross returns for drift reconciliation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from portfolio_mc.data.market import DataError


def annual_to_monthly_gross(mu_annual: np.ndarray, convention: str) -> np.ndarray:
    mu_annual = np.asarray(mu_annual, float)
    if convention == "compound_simple":
        if (mu_annual <= -1).any():
            raise ValueError("annual expected return <= -100%")
        return (1.0 + mu_annual) ** (1.0 / 12.0)
    if convention == "linear_simple":
        return 1.0 + mu_annual / 12.0
    raise ValueError(f"unknown annual convention {convention}")


def monthly_gross_to_annual(g: np.ndarray, convention: str) -> np.ndarray:
    g = np.asarray(g, float)
    if convention == "compound_simple":
        return g ** 12 - 1.0
    return 12.0 * (g - 1.0)


def ledoit_wolf_cov(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage toward a scaled identity (scikit-learn implementation).
    Note: this is the identity target, not the constant-correlation target of LW (2003)."""
    lw = LedoitWolf().fit(x)
    return lw.covariance_, float(lw.shrinkage_)


@dataclass
class BayesSteinResult:
    mu_bs: np.ndarray        # shrunk monthly simple mean
    mu_sample: np.ndarray
    mu0: float
    phi: float
    T: int
    S_hat: np.ndarray
    mean_cov: np.ndarray     # predictive covariance of the mean (epistemic layer)


def jorion_bayes_stein(r: np.ndarray, covariance: str) -> BayesSteinResult:
    """r: (T, N) monthly simple returns (complete panel)."""
    T, N = r.shape
    if T <= N + 2:
        raise DataError(f"Jorion Bayes-Stein needs T > N + 2 synchronized months (T={T}, N={N}). "
                        "Supply expected returns from a file (expected_returns.source: file) instead.")
    mu = r.mean(axis=0)
    if covariance == "sample":
        S = np.atleast_2d(np.cov(r, rowvar=False, ddof=1))
    else:
        S, _ = ledoit_wolf_cov(r)
    S_hat = S * (T - 1.0) / (T - N - 2.0)
    Si = np.linalg.inv(S_hat)
    one = np.ones(N)
    mu0 = float(one @ Si @ mu / (one @ Si @ one))
    d = mu - mu0
    q = float(d @ Si @ d)
    lam = (N + 2.0) / q if q > 0 else np.inf
    phi = float(np.clip((N + 2.0) / ((N + 2.0) + T * q), 0.0, 1.0)) if q > 0 else 1.0
    mu_bs = (1 - phi) * mu + phi * mu0
    if np.isfinite(lam):
        V = S_hat / (T + lam) + lam / (T * (T + 1 + lam)) * np.outer(one, one) / (one @ Si @ one)
    else:
        V = np.outer(one, one) / (T * (one @ Si @ one))
    return BayesSteinResult(mu_bs, mu, mu0, phi, T, S_hat, V)


@dataclass
class ExpectedReturns:
    """Long-run expected monthly gross returns per asset + their epistemic covariance."""
    assets: list[str]
    monthly_gross: np.ndarray
    annual: np.ndarray
    convention: str
    source: str
    mean_cov: np.ndarray | None   # covariance of the monthly simple mean (parameter uncertainty)
    details: dict

    def table(self) -> pd.DataFrame:
        return pd.DataFrame({"annual_expected_return": self.annual,
                             "monthly_expected_gross": self.monthly_gross}, index=self.assets)


def build_expected_returns(lc, data, assets: list[str]) -> ExpectedReturns:
    e = lc.cfg.expected_returns
    conv = e.annual_convention
    if e.source == "bayes_stein":
        panel = data.common_asset_window(lc.cfg.estimation.min_common_months)[assets]
        bs = jorion_bayes_stein(panel.values, e.bayes_stein_covariance)
        g = 1.0 + bs.mu_bs
        details = {"phi": bs.phi, "mu0_monthly": bs.mu0, "T_months": bs.T,
                   "window": f"{panel.index.min()}..{panel.index.max()}",
                   "sample_mean_monthly": dict(zip(assets, bs.mu_sample.round(6)))}
        return ExpectedReturns(assets, g, monthly_gross_to_annual(g, conv), conv,
                               "bayes_stein (Jorion 1986, estimated here)", bs.mean_cov, details)
    df = pd.read_csv(lc.resolve(e.file))
    for col in (e.file_ticker_column, e.file_return_column):
        if col not in df.columns:
            raise DataError(f"{e.file}: column '{col}' not found; columns: {list(df.columns)}")
    s = df.set_index(e.file_ticker_column)[e.file_return_column].astype(float)
    if s.index.has_duplicates:
        raise DataError(f"{e.file}: duplicated tickers")
    missing = [a for a in assets if a not in s.index]
    if missing:
        raise DataError(f"{e.file} has no expected return for held assets {missing}")
    mu_a = s.reindex(assets).values
    g = annual_to_monthly_gross(mu_a, conv)
    mean_cov = None
    if e.uncertainty_effective_months is not None:
        # Sampling covariance of a mean estimated from T_eff months: Sigma / T_eff, with Sigma the
        # Ledoit-Wolf covariance of the synchronized monthly panel.
        panel = data.common_asset_window(lc.cfg.estimation.min_common_months)[assets]
        S, _ = ledoit_wolf_cov(panel.values)
        mean_cov = S / float(e.uncertainty_effective_months)
    return ExpectedReturns(assets, g, mu_a, conv, f"file: {e.file}", mean_cov,
                           {"file": e.file, "column": e.file_return_column,
                            "uncertainty_effective_months": e.uncertainty_effective_months})
