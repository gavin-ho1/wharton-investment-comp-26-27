"""Factor GARCH-t models with dynamic or constant conditional correlation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import expit, logit

from portfolio_mc.calibration.expected_returns import ledoit_wolf_cov
from portfolio_mc.config import Choice, Int, Num
from portfolio_mc.factors.asset_layer import AssetFactorLayer
from portfolio_mc.models.base import ReturnModel, SimOutput
from portfolio_mc.stats.kernels import dcc_t_loglik, garch_filter
from portfolio_mc.stats.tdist import standardized_t

SCALE = 100.0


def _capped_garch(max_persistence: float):
    """arch's GARCH(1,1) with the stationarity constraint alpha + beta <= 1 tightened to
    alpha + beta <= max_persistence.
    """
    from arch.univariate import GARCH

    class CappedGARCH(GARCH):
        def constraints(self):
            A, b = super().constraints()
            b = b.copy()
            b[-1] = -max_persistence          # row: -alpha - beta >= -max_persistence
            return A, b
    return CappedGARCH(p=1, q=1)


def fit_univariate_garch_t(x: np.ndarray, max_persistence: float = 0.999) -> dict:
    """x in percent. Returns stage-1 parameters + the arch backcast used for h_0."""
    from arch.univariate import GARCH, StudentsT, ZeroMean
    mu = float(x.mean())
    am = ZeroMean(x - mu, volatility=_capped_garch(max_persistence), distribution=StudentsT())
    res = am.fit(disp="off")
    p = res.params
    back = float(GARCH().backcast(x - mu))
    return {"mu": mu, "omega": float(p["omega"]), "alpha": float(p["alpha[1]"]),
            "beta": float(p["beta[1]"]), "nu": float(p["nu"]), "h0": back,
            "loglik": float(res.loglikelihood), "converged": res.convergence_flag == 0,
            "arch_cond_vol": np.asarray(res.conditional_volatility)}


def corr_from_cov(C):
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


class FactorGarchModel(ReturnModel):
    PARAM_SCHEMA = {"frequency": Choice(("daily", "monthly")),
                    "correlation_target": Choice(("sample", "ledoit_wolf")),
                    "max_iter": Int(10), "max_persistence": Num(0.5, 0.99999)}
    DYNAMIC = True
    DESCRIPTION = "factor GARCH(1,1)-t with DCC or constant correlation"

    @property
    def steps_per_month(self):
        return self.common.days_per_month if self.params["frequency"] == "daily" else 1

    def _series(self, data):
        if self.params["frequency"] == "daily":
            return data.factor_daily_log()[self.factors].values * SCALE
        return data.factor_monthly_log()[self.factors].values * SCALE

    def fit(self, data):
        self.assets, self.factors = data.assets, data.factors
        K = len(self.factors)
        if self.DYNAMIC and K < 2:
            raise ValueError(f"{self.name}: DCC needs at least two factors (have {self.factors})")
        X = self._series(data)
        self.n_obs = X.shape[0]
        self.uni = [fit_univariate_garch_t(X[:, k], self.params["max_persistence"]) for k in range(K)]
        self.mu = np.array([u["mu"] for u in self.uni])
        self.omega = np.array([u["omega"] for u in self.uni])
        self.alpha = np.array([u["alpha"] for u in self.uni])
        self.beta = np.array([u["beta"] for u in self.uni])
        self.h0 = np.array([u["h0"] for u in self.uni])
        Z = self._std_resid(X)
        if self.params["correlation_target"] == "ledoit_wolf" and K > 1:
            C, self.target_shrinkage = ledoit_wolf_cov(Z)
            self.Qbar = corr_from_cov(C)
        else:
            self.Qbar = np.corrcoef(Z, rowvar=False).reshape(K, K)
            self.target_shrinkage = 0.0
        lo, hi = self.common.nu_bounds
        if self.DYNAMIC:
            def nll(th):
                s = 0.999 * expit(th[0])
                w = expit(th[1])
                nu = lo + (hi - lo) * expit(th[2])
                ll, _ = dcc_t_loglik(Z, self.Qbar, s * w, s * (1 - w), nu)
                return -ll if np.isfinite(ll) else 1e12
            th0 = np.array([logit(0.97 / 0.999), logit(0.03 / 0.97), logit((8 - lo) / (hi - lo))])
            res = optimize.minimize(nll, th0, method="L-BFGS-B", options={"maxiter": self.params["max_iter"]})
            s, w = 0.999 * expit(res.x[0]), expit(res.x[1])
            self.a, self.b = s * w, s * (1 - w)
            self.nu = lo + (hi - lo) * expit(res.x[2])
            self.dcc_loglik, self.dcc_converged = -res.fun, bool(res.success)
        else:
            self.a = self.b = 0.0
            res = optimize.minimize_scalar(lambda v: -dcc_t_loglik(Z, self.Qbar, 0.0, 0.0, v)[0],
                                           bounds=(lo, hi), method="bounded")
            self.nu = float(res.x)
            self.dcc_loglik, self.dcc_converged = -float(res.fun), True
        self.layer = AssetFactorLayer(self.common).fit(data.asset_monthly_log(), data.factor_monthly_log())
        self.fitted = True
        self.condition(data)
        return self

    def _std_resid(self, X):
        Z = np.empty_like(X)
        self._h_next = np.empty(X.shape[1])
        self._h_path = np.empty_like(X)
        for k in range(X.shape[1]):
            h, hn = garch_filter(X[:, k] - self.mu[k], self.omega[k], self.alpha[k], self.beta[k], self.h0[k])
            Z[:, k] = (X[:, k] - self.mu[k]) / np.sqrt(h)
            self._h_next[k] = hn
            self._h_path[:, k] = h
        return Z

    def condition(self, data):
        X = self._series(data)
        Z = self._std_resid(X)
        self.h_next = self._h_next.copy()
        self.cond_vol_path = np.sqrt(self._h_path) / SCALE
        _, Qn = dcc_t_loglik(Z, self.Qbar, self.a, self.b, self.nu)
        self.Q_next = Qn
        self.R_next = corr_from_cov(Qn)

    def simulate(self, n_paths, n_months, rng, start="current"):
        self._require_fit()
        K = len(self.factors)
        dpm = self.steps_per_month
        pers = self.alpha + self.beta
        if start == "current":
            h = np.tile(self.h_next, (n_paths, 1))
            Q = np.tile(self.Q_next, (n_paths, 1, 1))
            burn = 0
        else:
            h = np.tile(self.omega / (1 - pers), (n_paths, 1))
            Q = np.tile(self.Qbar, (n_paths, 1, 1))
            burn = self.common.burn_in_months * dpm
        n_steps = burn + n_months * dpm
        out = np.zeros((n_paths, n_months, K))
        dynamic = self.DYNAMIC
        Lc = np.linalg.cholesky(self.Qbar)
        for t in range(n_steps):
            u = standardized_t(rng, self.nu, (n_paths,), K, self.common.max_shock_sd)
            if dynamic:
                d = np.sqrt(np.einsum("pii->pi", Q))
                R = Q / (d[:, :, None] * d[:, None, :])
                z = np.einsum("pij,pj->pi", np.linalg.cholesky(R), u)
            else:
                z = u @ Lc.T
            eps = np.sqrt(h) * z
            if t >= burn:
                out[:, (t - burn) // dpm, :] += self.mu + eps
            h = self.omega + self.alpha * eps ** 2 + self.beta * h
            if dynamic:
                Q = (1 - self.a - self.b) * self.Qbar + self.a * z[:, :, None] * z[:, None, :] + self.b * Q
        F = out / SCALE
        return SimOutput(asset_log=self.layer.simulate(F, None, rng), factor_log=F)

    def diagnostics(self):
        pers = self.alpha + self.beta
        dpm = self.steps_per_month
        uncond_ann = np.sqrt(self.omega / (1 - pers) * 12 * dpm) / SCALE
        return {"frequency": self.params["frequency"], "n_obs": self.n_obs,
                "correlation": "DCC(1,1)" if self.DYNAMIC else "constant (CCC)",
                "factors": self.factors,
                "omega": (self.omega / SCALE ** 2).tolist(), "alpha": self.alpha.round(4).tolist(),
                "beta": self.beta.round(4).tolist(), "persistence": pers.round(4).tolist(),
                "half_life_months": (np.log(0.5) / np.log(pers) / dpm).round(2).tolist(),
                "max_persistence_assumption": self.params["max_persistence"],
                "persistence_cap_binding": [bool(v > self.params["max_persistence"] - 1e-4) for v in pers],
                "long_run_vol_annual": uncond_ann.round(4).tolist(),
                "current_vol_annual": (np.sqrt(self.h_next * 12 * dpm) / SCALE).round(4).tolist(),
                "univariate_nu": [round(u["nu"], 2) for u in self.uni],
                "univariate_converged": [bool(u["converged"]) for u in self.uni],
                "dcc_a": float(self.a), "dcc_b": float(self.b), "joint_nu": float(self.nu),
                "correlation_target": np.round(self.Qbar, 3).tolist(),
                "correlation_target_shrinkage": self.target_shrinkage,
                "current_correlation": np.round(self.R_next, 3).tolist(),
                "stage2_loglik": float(self.dcc_loglik), "stage2_converged": self.dcc_converged,
                "residual_nu": float(self.layer.resid_nu)}

    def get_parameters(self):
        out = {"joint_nu": float(self.nu), "dcc_a": float(self.a), "dcc_b": float(self.b)}
        for k, f in enumerate(self.factors):
            out[f"persistence_{f}"] = float(self.alpha[k] + self.beta[k])
            out[f"alpha_{f}"] = float(self.alpha[k])
        return out


class DCCGarchTModel(FactorGarchModel):
    DESCRIPTION = "DCC(1,1)-GARCH(1,1)-t on factors"


class GarchTModel(FactorGarchModel):
    DYNAMIC = False
    DESCRIPTION = "GARCH(1,1)-t on factors with constant (Ledoit-Wolf-shrunk) correlation"
