"""Return-model interface. Simulations have shape (paths, months, assets) in log returns."""
from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from portfolio_mc.data.market import MarketData


@dataclass(frozen=True)
class CommonSettings:
    max_shock_sd: float
    residual_dist: str
    residual_nu: float | None
    residual_covariance: str
    nu_bounds: tuple
    days_per_month: int
    burn_in_months: int
    drift_reconciliation: str
    drift_calibration_paths: int
    drift_calibration_months: int
    min_asset_months: int
    min_common_months: int

    @classmethod
    def from_config(cls, cfg) -> "CommonSettings":
        fm = cfg.factor_model
        if fm.residual_dist == "gaussian" and fm.residual_nu is not None:
            raise ValueError("factor_model.residual_nu must be null when residual_dist is gaussian")
        return cls(max_shock_sd=cfg.tails.max_shock_sd, residual_dist=fm.residual_dist,
                   residual_nu=fm.residual_nu, residual_covariance=fm.residual_covariance,
                   nu_bounds=tuple(fm.nu_bounds), days_per_month=cfg.simulation.days_per_month,
                   burn_in_months=cfg.simulation.burn_in_months,
                   drift_reconciliation=cfg.simulation.drift_reconciliation,
                   drift_calibration_paths=cfg.simulation.drift_calibration_paths,
                   drift_calibration_months=cfg.simulation.drift_calibration_months,
                   min_asset_months=cfg.estimation.min_asset_months,
                   min_common_months=cfg.estimation.min_common_months)


@dataclass
class SimOutput:
    asset_log: np.ndarray                 # (P, M, N) monthly log returns
    factor_log: np.ndarray | None = None  # (P, M, K) monthly factor log returns
    regimes: np.ndarray | None = None     # (P, M) regime index (monthly; last day for daily models)


class ReturnModel(ABC):
    PARAM_SCHEMA: dict = {}
    DESCRIPTION: str = ""
    uses_factors: bool = True

    def __init__(self, name: str, params: dict, common: CommonSettings):
        self.name = name
        self.params = dict(params)
        self.common = common
        self.assets: list[str] = []
        self.factors: list[str] = []
        self.fitted = False
        self._stationary_mean = None

    @abstractmethod
    def fit(self, data: MarketData) -> "ReturnModel": ...

    @abstractmethod
    def condition(self, data: MarketData) -> None: ...

    @abstractmethod
    def simulate(self, n_paths: int, n_months: int, rng: np.random.Generator,
                 start: str = "current") -> SimOutput: ...

    @abstractmethod
    def diagnostics(self) -> dict: ...

    @abstractmethod
    def get_parameters(self) -> dict: ...

    def stationary_moments(self, rng: np.random.Generator) -> dict:
        """Stationary moments of monthly asset log returns r under the model's own drift:
        mean E[r], variance Var[r], arithmetic mean E[exp(r)], each with a Monte Carlo
        standard error (per-path averages over months, so serial dependence is
        respected).
        """
        if self._stationary_mean is None:
            exact = self._exact_moments()
            if exact is not None:
                self._stationary_mean = exact
            else:
                n, m = self.common.drift_calibration_paths, self.common.drift_calibration_months
                r = self.simulate(n, m, rng, start="stationary").asset_log
                g = np.exp(r)
                pm, pg = r.mean(axis=1), g.mean(axis=1)
                mean = pm.mean(axis=0)
                var = ((r - mean) ** 2).mean(axis=(0, 1))
                self._stationary_mean = {
                    "mean_log": mean, "var_log": var, "mean_gross": pg.mean(axis=0),
                    "se_mean_log": pm.std(axis=0, ddof=1) / np.sqrt(n),
                    "se_mean_gross": pg.std(axis=0, ddof=1) / np.sqrt(n),
                    "method": f"Monte Carlo, {n} paths x {m} months from the stationary state"}
        return self._stationary_mean

    def _exact_moments(self):
        return None

    def stationary_mean_gross(self, rng):
        mo = self.stationary_moments(rng)
        return mo["mean_gross"], mo["se_mean_gross"]

    def reconciliation_delta(self, target_gross: np.ndarray, rng) -> tuple[np.ndarray, dict]:
        """Additive monthly log-drift shift that reconciles the model with the target monthly
        gross returns (Mode A). See METHODOLOGY.md section 'Drift reconciliation'."""
        mo = self.stationary_moments(rng)
        if self.common.drift_reconciliation == "arithmetic":
            delta = np.log(target_gross) - np.log(mo["mean_gross"])
        else:
            delta = np.log(target_gross) - (mo["mean_log"] + 0.5 * mo["var_log"])
        return delta, mo

    def invalidate_cache(self):
        self._stationary_mean = None

    def copy(self) -> "ReturnModel":
        c = copy.deepcopy(self)
        c.invalidate_cache()
        return c

    def _require_fit(self):
        if not self.fitted:
            raise RuntimeError(f"model {self.name} used before fit()")
