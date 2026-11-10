"""Map monthly factor log returns to asset returns using regime-specific exposures."""
from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_mc.calibration.expected_returns import ledoit_wolf_cov
from portfolio_mc.data.market import DataError
from portfolio_mc.stats.tdist import fit_std_t_nu, standardized_t_univariate


class AssetFactorLayer:
    def __init__(self, common):
        self.common = common

    def fit(self, asset_log: pd.DataFrame, factor_log: pd.DataFrame,
            gamma: pd.DataFrame | None = None, shrink_months: float = 0.0) -> "AssetFactorLayer":
        """asset_log (T_a, N), factor_log (T_f, K) on PeriodIndex; gamma (T_f, S) smoothed
        regime probabilities on the factor index (None = single regime)."""
        assets = list(asset_log.columns)
        K = factor_log.shape[1]
        S = 1 if gamma is None else gamma.shape[1]
        N = len(assets)
        a = np.zeros((S, N))
        B = np.zeros((S, N, K))
        sig2 = np.zeros((S, N))
        a_pool = np.zeros(N)
        B_pool = np.zeros((N, K))
        sig2_pool = np.zeros(N)
        resid = pd.DataFrame(np.nan, index=asset_log.index, columns=assets)
        std_resid = resid.copy()
        n_eff = np.zeros((S, N))
        r2 = np.zeros(N)
        for i, col in enumerate(assets):
            y = asset_log[col].dropna()
            idx = y.index.intersection(factor_log.index)
            if len(idx) < self.common.min_asset_months:
                raise DataError(f"{col}: only {len(idx)} months overlap with the factor data "
                                f"(need {self.common.min_asset_months})")
            yv = y.loc[idx].values
            X = np.column_stack([np.ones(len(idx)), factor_log.loc[idx].values])
            th, *_ = np.linalg.lstsq(X, yv, rcond=None)
            e = yv - X @ th
            dof = max(len(idx) - X.shape[1], 1)
            a_pool[i], B_pool[i] = th[0], th[1:]
            # floor: an asset that IS a factor (market-factor backtest target) has zero residual
            sig2_pool[i] = max(e @ e / dof, 1e-14)
            r2[i] = 1.0 - (e @ e) / (((yv - yv.mean()) ** 2).sum())
            if gamma is None:
                a[0, i], B[0, i], sig2[0, i] = th[0], th[1:], sig2_pool[i]
                n_eff[0, i] = len(idx)
                resid.loc[idx, col] = e
                if sig2_pool[i] > 1e-12:
                    std_resid.loc[idx, col] = e / np.sqrt(sig2_pool[i])
                continue
            G = gamma.loc[idx].values
            mix_var = np.zeros(len(idx))
            fitted = np.zeros(len(idx))
            for s in range(S):
                w = G[:, s]
                ns = w.sum()
                n_eff[s, i] = ns
                lam = ns / (ns + shrink_months) if ns > X.shape[1] + 1 else 0.0
                if lam > 0:
                    Wx = X * w[:, None]
                    th_s = np.linalg.solve(X.T @ Wx + 1e-12 * np.eye(X.shape[1]), Wx.T @ yv)
                else:
                    th_s = th
                th_s = lam * th_s + (1 - lam) * th
                e_s = yv - X @ th_s
                v_s = (w * e_s ** 2).sum() / max(ns, 1e-12) if ns > 0 else sig2_pool[i]
                v_s = lam * v_s + (1 - lam) * sig2_pool[i]
                a[s, i], B[s, i], sig2[s, i] = th_s[0], th_s[1:], v_s
                mix_var += w * v_s
                fitted += w * (X @ th_s)
            e_mix = yv - fitted
            resid.loc[idx, col] = e_mix
            sig2[:, i] = np.maximum(sig2[:, i], 1e-14)
            if sig2_pool[i] > 1e-12:
                std_resid.loc[idx, col] = e_mix / np.sqrt(np.maximum(mix_var, 1e-14))
        self.assets, self.K, self.S = assets, K, S
        self.a, self.B, self.sig2 = a, B, sig2
        self.a_pool, self.B_pool, self.sig2_pool, self.r2 = a_pool, B_pool, sig2_pool, r2
        self.n_eff = n_eff
        self.resid, self.std_resid = resid, std_resid
        z = std_resid.values.ravel()
        z = z[np.isfinite(z)]
        if self.common.residual_dist == "gaussian" or len(z) < 30:
            self.resid_nu = np.inf
        elif self.common.residual_nu is None:
            self.resid_nu = fit_std_t_nu(z, self.common.nu_bounds)
        else:
            self.resid_nu = float(self.common.residual_nu)
        self.chol = None
        if self.common.residual_covariance == "ledoit_wolf" and N > 1:
            comp = std_resid.dropna()
            if len(comp) < self.common.min_common_months:
                raise DataError(f"residual_covariance=ledoit_wolf needs {self.common.min_common_months} "
                                f"months where every asset has a residual; have {len(comp)}")
            C, self.resid_lw_shrinkage = ledoit_wolf_cov(comp.values)
            d = np.sqrt(np.diag(C))
            C = C / np.outer(d, d)
            self.resid_corr = C
            self.chol = np.linalg.cholesky(C)
        return self

    def simulate(self, factor_log: np.ndarray, regimes: np.ndarray | None,
                 rng: np.random.Generator) -> np.ndarray:
        """factor_log (P, M, K) -> asset log returns (P, M, N)."""
        P, M, _ = factor_log.shape
        N = len(self.assets)
        e = standardized_t_univariate(rng, self.resid_nu, (P, M, N), self.common.max_shock_sd)
        if self.chol is not None:
            e = e @ self.chol.T
        if self.S == 1 or regimes is None:
            return self.a[0] + factor_log @ self.B[0].T + e * np.sqrt(self.sig2[0])
        out = np.empty((P, M, N))
        for s in range(self.S):
            m = regimes == s
            if m.any():
                out[m] = self.a[s] + factor_log[m] @ self.B[s].T + e[m] * np.sqrt(self.sig2[s])
        return out

    def summary(self) -> pd.DataFrame:
        rows = {"alpha_monthly": self.a_pool, "resid_vol_annual": np.sqrt(12 * self.sig2_pool),
                "r2": self.r2}
        for k in range(self.K):
            rows[f"beta_{k}"] = self.B_pool[:, k]
        return pd.DataFrame(rows, index=self.assets)
