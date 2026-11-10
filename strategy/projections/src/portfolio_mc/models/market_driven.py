"""Market-factor dynamics with conditionally fitted non-market factors."""
from __future__ import annotations

from abc import abstractmethod

import numpy as np

from portfolio_mc.factors.asset_layer import AssetFactorLayer
from portfolio_mc.models.base import ReturnModel, SimOutput
from portfolio_mc.stats.tdist import fit_mvt_nu_mahalanobis, standardized_t


class SecondaryFactorLayer:
    def __init__(self, common):
        self.common = common

    def fit(self, F, market: str):
        self.cols = list(F.columns)
        self.mi = self.cols.index(market)
        self.others = [c for c in self.cols if c != market]
        if not self.others:
            return self
        X = np.column_stack([np.ones(len(F)), F[market].values])
        Y = F[self.others].values
        th, *_ = np.linalg.lstsq(X, Y, rcond=None)
        self.c, self.g = th[0], th[1]
        U = Y - X @ th
        self.cov = np.cov(U, rowvar=False).reshape(len(self.others), len(self.others))
        self.L = np.linalg.cholesky(self.cov)
        Linv = np.linalg.inv(self.L)
        d2 = np.einsum("ij,ij->i", U @ Linv.T, U @ Linv.T)
        self.nu = (np.inf if self.common.residual_dist == "gaussian"
                   else fit_mvt_nu_mahalanobis(d2, len(self.others), self.common.nu_bounds))
        return self

    def simulate(self, m, rng):
        P, M = m.shape
        F = np.empty((P, M, len(self.cols)))
        F[:, :, self.mi] = m
        if self.others:
            u = standardized_t(rng, self.nu, (P, M), len(self.others), self.common.max_shock_sd)
            oth = self.c + m[:, :, None] * self.g + u @ self.L.T
            for j, c in enumerate(self.others):
                F[:, :, self.cols.index(c)] = oth[:, :, j]
        return F


class MarketDrivenFactorModel(ReturnModel):
    """Subclasses implement _fit_market, _condition_market, _simulate_market."""

    def _market_series(self, data):
        freq = self.params["frequency"]
        if freq == "daily":
            return data.factor_daily_log()[data.market_factor].values
        return data.factor_monthly_log()[data.market_factor].values

    @property
    def steps_per_month(self):
        return self.common.days_per_month if self.params["frequency"] == "daily" else 1

    def fit(self, data):
        self.assets, self.factors = data.assets, data.factors
        self.market = data.market_factor
        F = data.factor_monthly_log()
        self._fit_market(self._market_series(data), data)
        self.secondary = SecondaryFactorLayer(self.common).fit(F, self.market)
        self.layer = AssetFactorLayer(self.common).fit(data.asset_monthly_log(), F)
        self.fitted = True
        self.condition(data)
        return self

    def condition(self, data):
        self._condition_market(self._market_series(data), data)

    def simulate(self, n_paths, n_months, rng, start="current"):
        self._require_fit()
        m, reg = self._simulate_market(n_paths, n_months, rng, start)
        F = self.secondary.simulate(m, rng)
        return SimOutput(asset_log=self.layer.simulate(F, None, rng), factor_log=F, regimes=reg)

    @abstractmethod
    def _fit_market(self, r, data): ...

    @abstractmethod
    def _condition_market(self, r, data): ...

    @abstractmethod
    def _simulate_market(self, n_paths, n_months, rng, start): ...
