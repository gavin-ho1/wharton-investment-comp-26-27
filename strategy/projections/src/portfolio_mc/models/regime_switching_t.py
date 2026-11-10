"""Markov-switching Student-t factors with a shared regime-dependent asset layer."""
from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_mc.config import Choice, Int, Num
from portfolio_mc.factors.asset_layer import AssetFactorLayer
from portfolio_mc.models.base import ReturnModel, SimOutput
from portfolio_mc.models.hmm import (filter_probabilities, fit_hmm, simulate_chain,
                                     stationary_distribution)
from portfolio_mc.stats.tdist import standardized_t, truncation_report


class RegimeSwitchingTFactorModel(ReturnModel):
    PARAM_SCHEMA = {
        "moment_quadrature_points": Int(32, 512),
        "n_states": Int(1, 4),
        "emission": Choice(("student_t", "gaussian_two_stage")),
        "shared_nu": bool,
        "n_starts": Int(1),
        "max_iter": Int(1),
        "tol": Num(0.0),
        "regime_specific_betas": bool,
        "regime_shrinkage_months": Num(0.0),
        "min_eigenvalue_ratio": Num(0.0, 0.1),
        "init_mean_segment_months": Num(1.0),
        "seed_offset": Int(0),
    }
    DESCRIPTION = "Markov-switching multivariate Student-t factor model"

    def fit(self, data):
        p = self.params
        self.assets, self.factors = data.assets, data.factors
        F = data.factor_monthly_log()
        self.factor_index = F.index
        rng = np.random.default_rng(p["seed_offset"] + 7919)
        best, fits = fit_hmm(F.values, p["n_states"], p["emission"], p["shared_nu"],
                             self.common.nu_bounds, p["n_starts"], p["max_iter"], p["tol"],
                             p["min_eigenvalue_ratio"], rng, p["init_mean_segment_months"])
        self.hmm, self.all_fits = best, fits
        self.cov = best.cov()
        self.L = np.linalg.cholesky(self.cov)
        self.nu = best.nu.copy()
        self.P = best.P.copy()
        gamma = pd.DataFrame(best.gamma, index=F.index)
        self.gamma = gamma
        self.layer = AssetFactorLayer(self.common).fit(
            data.asset_monthly_log(), F, gamma if p["regime_specific_betas"] else None,
            p["regime_shrinkage_months"])
        self.fitted = True
        self.condition(data)
        return self

    def condition(self, data):
        F = data.factor_monthly_log()
        alpha = filter_probabilities(F.values, self.hmm)
        self.filtered = pd.DataFrame(alpha, index=F.index)
        self.current_probs = alpha[-1]
        self.invalidate_cache_state_only()

    def invalidate_cache_state_only(self):
        pass  # the stationary mean does not depend on the current state

    def with_transition(self, P: np.ndarray) -> "RegimeSwitchingTFactorModel":
        m = self.copy()
        P = np.asarray(P, float)
        if not np.allclose(P.sum(axis=1), 1.0) or (P < 0).any():
            raise ValueError("transition matrix rows must be probabilities summing to one")
        m.P = P
        return m

    def with_nu(self, nu: float) -> "RegimeSwitchingTFactorModel":
        """Same regime COVARIANCES, different tail thickness (isolates the tail effect)."""
        m = self.copy()
        m.nu = np.full_like(self.nu, float(nu))
        return m

    def with_max_shock_sd(self, c: float):
        from dataclasses import replace
        m = self.copy()
        m.common = replace(self.common, max_shock_sd=float(c))
        m.layer.common = m.common
        return m

    def simulate_regimes(self, n_paths, n_months, rng, start):
        S = self.P.shape[0]
        probs = self.current_probs if start == "current" else stationary_distribution(self.P)
        s0 = rng.choice(S, size=n_paths, p=probs / probs.sum())
        return simulate_chain(self.P, s0, n_months, rng)

    def simulate(self, n_paths, n_months, rng, start="current"):
        self._require_fit()
        reg = self.simulate_regimes(n_paths, n_months, rng, start)
        K = len(self.factors)
        f = np.empty((n_paths, n_months, K))
        for s in range(self.P.shape[0]):
            m = reg == s
            n = int(m.sum())
            if n:
                z = standardized_t(rng, self.nu[s], (n,), K, self.common.max_shock_sd)
                f[m] = self.hmm.mu[s] + z @ self.L[s].T
        r = self.layer.simulate(f, reg, rng)
        return SimOutput(asset_log=r, factor_log=f, regimes=reg)

    def _exact_moments(self):
        from portfolio_mc.stats.tdist import truncated_projection_log_mgf
        pi = stationary_distribution(self.P)
        means=[];variances=[];gross=[]
        points=self.params["moment_quadrature_points"]
        corr_chol=self.layer.chol
        if corr_chol is None:corr_chol=np.eye(len(self.assets))
        for state in range(len(pi)):
            layer_state=state if self.layer.S>1 else 0
            B=self.layer.B[layer_state]
            mean=self.layer.a[layer_state]+B@self.hmm.mu[state]
            sigma=np.sqrt(self.layer.sig2[layer_state])
            factor_variance=np.einsum('ik,kl,il->i',B,self.cov[state],B)
            log_g=mean.copy()
            for i in range(len(self.assets)):
                log_g[i]+=truncated_projection_log_mgf(float(self.nu[state]),len(self.factors),self.common.max_shock_sd,float(np.sqrt(factor_variance[i])),points)
                for value in sigma[i]*corr_chol[i]:
                    if value!=0:
                        log_g[i]+=truncated_projection_log_mgf(float(self.layer.resid_nu),1,self.common.max_shock_sd,float(abs(value)),points)
            means.append(mean);variances.append(factor_variance+sigma**2);gross.append(np.exp(log_g))
        means=np.array(means);variances=np.array(variances);gross=np.array(gross)
        mean=pi@means
        return {"mean_log":mean,"var_log":pi@(variances+means**2)-mean**2,
                "mean_gross":pi@gross,"se_mean_log":np.zeros(len(mean)),"se_mean_gross":np.zeros(len(mean)),
                "method":f"stationary regime mixture; deterministic {points}-point radial/angular quadrature"}

    def durations(self):
        return 1.0 / (1.0 - np.diag(self.P))

    def diagnostics(self):
        h = self.hmm
        S = self.P.shape[0]
        pi = stationary_distribution(self.P)
        near = [f for f in self.all_fits if f.loglik >= h.loglik - 2.0]
        spread_p = max((np.abs(np.diag(f.P) - np.diag(h.P)).max() for f in near), default=0.0)
        spread_vol = max((np.abs(np.sqrt(f.cov()[:, 0, 0]) - np.sqrt(h.cov()[:, 0, 0])).max()
                          for f in near), default=0.0)
        T = len(self.factor_index)
        k = h.n_params(self.params["shared_nu"])
        mkt = 0
        return {
            "emission": h.emission + (" (TWO-STAGE APPROXIMATION: Gaussian HMM regimes, t tails fitted afterwards)"
                                      if h.emission == "gaussian_two_stage" else " (Student-t HMM fitted by ECM)"),
            "n_states": S,
            "estimation_months": f"{self.factor_index.min()}..{self.factor_index.max()} ({T})",
            "transition_matrix": self.P.round(4).tolist(),
            "stationary_distribution": pi.round(4).tolist(),
            "expected_durations_months": self.durations().round(2).tolist(),
            "current_filtered_probs": np.round(self.current_probs, 4).tolist(),
            "nu": np.round(self.nu, 2).tolist(),
            "market_mean_annual_log": (12 * h.mu[:, mkt]).round(4).tolist(),
            "market_vol_annual": np.sqrt(12 * self.cov[:, mkt, mkt]).round(4).tolist(),
            "factor_corr_by_regime": [np.round(self.cov[s] / np.sqrt(np.outer(np.diag(self.cov[s]), np.diag(self.cov[s]))), 3).tolist()
                                      for s in range(S)],
            "loglik": h.loglik, "n_params": k, "aic": -2 * h.loglik + 2 * k,
            "bic": -2 * h.loglik + k * np.log(T),
            "converged": bool(h.converged), "n_iter": h.n_iter,
            "starts_total": self.params["n_starts"], "starts_succeeded": len(self.all_fits),
            "starts_within_2_loglik_of_best": len(near),
            "identification_spread_p_diag": float(spread_p),
            "identification_spread_market_vol_monthly": float(spread_vol),
            "all_start_logliks": sorted([round(f.loglik, 2) for f in self.all_fits], reverse=True),
            "residual_nu": float(self.layer.resid_nu),
            "truncation": [truncation_report(float(n), len(self.factors), self.common.max_shock_sd)
                           for n in self.nu],
        }

    def get_parameters(self):
        out = {}
        for s in range(self.P.shape[0]):
            out[f"p_{s}{s}"] = float(self.P[s, s])
            out[f"mkt_vol_ann_s{s}"] = float(np.sqrt(12 * self.cov[s, 0, 0]))
            out[f"mkt_mean_ann_s{s}"] = float(12 * self.hmm.mu[s, 0])
            out[f"nu_s{s}"] = float(self.nu[s])
        out["stationary_prob_last_state"] = float(stationary_distribution(self.P)[-1])
        return out
