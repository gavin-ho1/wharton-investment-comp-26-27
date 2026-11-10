"""Gaussian (log-normal) Monte Carlo benchmark."""
from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_mc.calibration.expected_returns import ledoit_wolf_cov
from portfolio_mc.config import Choice, Nullable
from portfolio_mc.data.market import DataError
from portfolio_mc.models.base import ReturnModel, SimOutput


class GaussianModel(ReturnModel):
    PARAM_SCHEMA = {"covariance": Choice(("ledoit_wolf", "sample", "file")),
                    "covariance_file": Nullable(str),
                    "covariance_file_annualized": Nullable(bool)}
    DESCRIPTION = "i.i.d. multivariate log-normal (Ledoit-Wolf covariance)"
    uses_factors = False

    def fit(self, data):
        self.assets = data.assets
        panel = np.log1p(data.common_asset_window(self.common.min_common_months))
        self.window = f"{panel.index.min()}..{panel.index.max()} ({len(panel)} months)"
        self.m = panel.mean().values
        cov_src = self.params["covariance"]
        if cov_src == "ledoit_wolf":
            self.cov, self.shrinkage = ledoit_wolf_cov(panel.values)
        elif cov_src == "sample":
            self.cov, self.shrinkage = np.cov(panel.values, rowvar=False), 0.0
        else:
            path = self.params["covariance_file"]
            if path is None or self.params["covariance_file_annualized"] is None:
                raise DataError("covariance: file needs covariance_file and covariance_file_annualized")
            c = pd.read_csv(self._resolve(path), index_col=0).loc[self.assets, self.assets].values
            self.cov = c / 12.0 if self.params["covariance_file_annualized"] else c
            self.shrinkage = float("nan")
        w, V = np.linalg.eigh(self.cov)
        if w.min() <= 0:
            raise DataError(f"{self.name}: covariance is not positive definite (min eig {w.min():.2e})")
        self.L = np.linalg.cholesky(self.cov)
        self.fitted = True
        return self

    _resolve = staticmethod(lambda p: p)

    def condition(self, data):
        pass  # i.i.d.: no state

    def simulate(self, n_paths, n_months, rng, start="current"):
        self._require_fit()
        z = rng.standard_normal((n_paths, n_months, len(self.assets)))
        return SimOutput(asset_log=self.m + z @ self.L.T)

    def _exact_moments(self):
        v = np.diag(self.cov)
        z = np.zeros(len(self.m))
        return {"mean_log": self.m.copy(), "var_log": v, "mean_gross": np.exp(self.m + 0.5 * v),
                "se_mean_log": z, "se_mean_gross": z, "method": "closed form (log-normal)"}

    def diagnostics(self):
        return {"estimation_window": self.window, "covariance": self.params["covariance"],
                "ledoit_wolf_shrinkage": self.shrinkage,
                "annual_vol_median": float(np.median(np.sqrt(12 * np.diag(self.cov)))),
                "own_drift_annual_mean_log": dict(zip(self.assets, (12 * self.m).round(4)))}

    def get_parameters(self):
        vol = np.sqrt(np.diag(self.cov))
        corr = self.cov / np.outer(vol, vol)
        iu = np.triu_indices(len(vol), 1)
        return {"mean_log_monthly_avg": float(self.m.mean()), "vol_monthly_avg": float(vol.mean()),
                "avg_pairwise_corr": float(corr[iu].mean()) if len(vol) > 1 else 0.0}
