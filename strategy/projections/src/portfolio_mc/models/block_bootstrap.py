"""Historical block bootstrap."""
from __future__ import annotations

import numpy as np

from portfolio_mc.config import Choice, Num
from portfolio_mc.models.base import ReturnModel, SimOutput


class BlockBootstrapModel(ReturnModel):
    PARAM_SCHEMA = {"method": Choice(("stationary", "moving")), "mean_block_months": Num(1.0)}
    DESCRIPTION = "historical block bootstrap of synchronized monthly asset returns"
    uses_factors = False

    def fit(self, data):
        self.assets = data.assets
        panel = data.common_asset_window(self.common.min_common_months)
        self.window = f"{panel.index.min()}..{panel.index.max()} ({len(panel)} months)"
        self.hist = np.log1p(panel.values)
        self.fitted = True
        return self

    def condition(self, data):
        pass  # the bootstrap starts at a random historical month (no conditioning)

    def _indices(self, n_paths, n_months, rng):
        T = self.hist.shape[0]
        L = float(self.params["mean_block_months"])
        if self.params["method"] == "stationary":
            idx = np.empty((n_paths, n_months), dtype=np.int64)
            idx[:, 0] = rng.integers(0, T, n_paths)
            p = 1.0 / L
            for t in range(1, n_months):
                new = rng.random(n_paths) < p
                idx[:, t] = np.where(new, rng.integers(0, T, n_paths), (idx[:, t - 1] + 1) % T)
            return idx
        Li = int(round(L))
        n_blocks = -(-n_months // Li)
        starts = rng.integers(0, T, (n_paths, n_blocks))
        idx = (starts[:, :, None] + np.arange(Li)[None, None, :]) % T
        return idx.reshape(n_paths, -1)[:, :n_months]

    def simulate(self, n_paths, n_months, rng, start="current"):
        self._require_fit()
        return SimOutput(asset_log=self.hist[self._indices(n_paths, n_months, rng)])

    def _exact_moments(self):
        # every historical month is equally likely at every simulated month (circular scheme)
        z = np.zeros(self.hist.shape[1])
        return {"mean_log": self.hist.mean(axis=0), "var_log": self.hist.var(axis=0),
                "mean_gross": np.exp(self.hist).mean(axis=0), "se_mean_log": z, "se_mean_gross": z,
                "method": "exact (empirical distribution of the resampled window)"}

    def diagnostics(self):
        return {"estimation_window": self.window, "method": self.params["method"],
                "mean_block_months": self.params["mean_block_months"],
                "worst_month_portfolio_equal_weight": float(np.expm1(np.log(np.exp(self.hist).mean(axis=1)).min())),
                "note": "cannot generate outcomes outside the historical window"}

    def get_parameters(self):
        return {"n_months": float(self.hist.shape[0]),
                "mean_log_monthly_avg": float(self.hist.mean())}
