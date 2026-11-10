"""Haas-style Markov-switching GARCH-t dynamics for the market factor."""
from __future__ import annotations

import numpy as np
from scipy import optimize
from scipy.special import expit, logit

from portfolio_mc.config import Choice, Int, Num
from portfolio_mc.models.hmm import simulate_chain, stationary_distribution
from portfolio_mc.models.market_driven import MarketDrivenFactorModel
from portfolio_mc.stats.kernels import msgarch_filter
from portfolio_mc.stats.tdist import standardized_t_univariate

SCALE = 100.0  # estimate in percent returns for numerical conditioning


def _decode(theta, S, nu_bounds, max_pers=0.9995):
    mu = theta[0]
    omega = np.exp(theta[1:1 + S])
    pers = max_pers * expit(theta[1 + S:1 + 2 * S])
    share = expit(theta[1 + 2 * S:1 + 3 * S])
    alpha, beta = pers * share, pers * (1 - share)
    k = 1 + 3 * S
    P = np.empty((S, S))
    for i in range(S):
        pii = expit(theta[k])
        k += 1
        if S == 2:
            P[i, i], P[i, 1 - i] = pii, 1 - pii
        else:
            logits = np.append(theta[k:k + S - 2], 0.0)
            k += S - 2
            w = np.exp(logits - logits.max())
            w /= w.sum()
            others = [j for j in range(S) if j != i]
            P[i, i] = pii
            P[i, others] = (1 - pii) * w
    lo, hi = nu_bounds
    nu = lo + (hi - lo) * expit(theta[k])
    return mu, omega, alpha, beta, P, nu


def _encode(mu, omega, alpha, beta, P, nu, nu_bounds, max_pers=0.9995):
    S = len(omega)
    pers = np.clip((alpha + beta) / max_pers, 1e-4, 1 - 1e-6)
    share = np.clip(alpha / np.maximum(alpha + beta, 1e-12), 1e-4, 1 - 1e-4)
    th = [mu, *np.log(omega), *logit(pers), *logit(share)]
    for i in range(S):
        th.append(logit(np.clip(P[i, i], 1e-4, 1 - 1e-6)))
        if S > 2:
            others = [j for j in range(S) if j != i]
            w = np.clip(P[i, others], 1e-8, None)
            th.extend(np.log(w[:-1] / w[-1]))
    lo, hi = nu_bounds
    th.append(logit(np.clip((nu - lo) / (hi - lo), 1e-4, 1 - 1e-4)))
    return np.array(th, float)


def spectral_radius(alpha, beta, P):
    S = len(alpha)
    M = np.zeros((S * S, S * S))
    for i in range(S):
        for j in range(S):
            C = np.diag(beta).astype(float)
            C[:, j] += alpha
            M[i * S:(i + 1) * S, j * S:(j + 1) * S] = P[j, i] * C
    return float(np.max(np.abs(np.linalg.eigvals(M))))


class MSGarchTModel(MarketDrivenFactorModel):
    PARAM_SCHEMA = {"frequency": Choice(("daily", "monthly")), "n_states": Int(2, 3),
                    "n_starts": Int(1), "max_iter": Int(10), "max_persistence": Num(0.5, 0.99999),
                    "seed_offset": Int(0)}
    DESCRIPTION = "Haas-Mittnik-Paolella Markov-switching GARCH(1,1)-t on the market factor"

    def _negll(self, theta, r):
        mu, om, al, be, P, nu = _decode(theta, self.S, self.common.nu_bounds, self.params['max_persistence'])
        pi = stationary_distribution(P)
        ll, *_ = msgarch_filter(r, mu, om, al, be, P, nu, np.full(self.S, self.h0), pi)
        return -ll if np.isfinite(ll) else 1e12

    def _fit_market(self, r, data):
        from arch import arch_model
        self.S = S = self.params["n_states"]
        x = r * SCALE
        self.h0 = float(x.var())
        self.n_obs = len(x)
        # mean fixed at the sample mean (t location != mean under skewness; see dcc_garch_t.py)
        mu0 = float(x.mean())
        g = arch_model(x - mu0, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
        w0, a0, b0, nu0 = (float(g.params[k]) for k in ("omega", "alpha[1]", "beta[1]", "nu"))
        nu0 = float(np.clip(nu0, self.common.nu_bounds[0] + 0.1, self.common.nu_bounds[1] - 0.1))
        rng = np.random.default_rng(self.params["seed_offset"] + 104729)
        dpm = self.steps_per_month
        stay = 1 - 1.0 / (6 * dpm) if dpm > 1 else 0.85     # ~6-month initial regime duration
        starts = []
        for k in range(self.params["n_starts"]):
            scales = np.linspace(0.4, 2.5, S) * (np.exp(rng.normal(0, 0.3, S)) if k else 1.0)
            om = w0 * scales
            al = np.full(S, a0) * (np.exp(rng.normal(0, 0.3, S)) if k else 1.0)
            be = np.minimum(np.full(S, b0), 0.98 * self.params["max_persistence"] - al)
            pii = np.clip(stay + (rng.normal(0, 0.02, S) if k else np.zeros(S)), 0.5, 0.9995)
            P = np.full((S, S), 0.0)
            for i in range(S):
                P[i] = (1 - pii[i]) / (S - 1)
                P[i, i] = pii[i]
            starts.append(_encode(mu0, om, al, be, P, nu0, self.common.nu_bounds, self.params['max_persistence']))
        results = []
        bounds = [(mu0, mu0)] + [(None, None)] * (len(starts[0]) - 1)   # mean held at sample mean
        for th0 in starts:
            res = optimize.minimize(self._negll, th0, args=(x,), method="L-BFGS-B", bounds=bounds,
                                    options={"maxiter": self.params["max_iter"]})
            results.append(res)
        best = min(results, key=lambda z: z.fun)
        self.all_ll = sorted([-z.fun for z in results], reverse=True)
        self.converged = bool(best.success)
        self.opt_message = str(best.message)
        mu, om, al, be, P, nu = _decode(best.x, S, self.common.nu_bounds, self.params['max_persistence'])
        uncond = om / np.maximum(1 - al - be, 1e-8)
        o = np.argsort(uncond)          # label ordering: regime 0 = low long-run variance
        self.mu, self.omega, self.alpha, self.beta = mu, om[o], al[o], be[o]
        self.P = P[np.ix_(o, o)]
        self.nu = nu
        self.loglik = -best.fun - self.n_obs * np.log(SCALE)   # likelihood of unscaled returns
        self.garch1 = {"mu": mu0, "omega": w0, "alpha": a0, "beta": b0, "nu": nu0,
                       "loglik": float(g.loglikelihood) - self.n_obs * np.log(SCALE)}
        self.rho_M = spectral_radius(self.alpha, self.beta, self.P)

    def _condition_market(self, r, data):
        x = r * SCALE
        pi = stationary_distribution(self.P)
        ll, filt, hs, h_next, xi = msgarch_filter(x, self.mu, self.omega, self.alpha, self.beta,
                                                  self.P, self.nu, np.full(self.S, self.h0), pi)
        self.filtered = filt
        self.h_next, self.xi_last = h_next, xi
        self.cond_var_path = (filt * hs).sum(axis=1)   # filtered mixture variance (percent^2)

    def _simulate_market(self, n_paths, n_months, rng, start):
        dpm = self.steps_per_month
        S = self.S
        if start == "current":
            s = rng.choice(S, n_paths, p=self.xi_last / self.xi_last.sum())
            h = np.tile(self.h_next, (n_paths, 1))
            burn = 0
        else:
            s = rng.choice(S, n_paths, p=stationary_distribution(self.P))
            unc = np.where(self.alpha + self.beta < 1, self.omega / (1 - self.alpha - self.beta), self.h0)
            h = np.tile(unc, (n_paths, 1))
            burn = self.common.burn_in_months * dpm
        n_steps = burn + n_months * dpm
        regs = simulate_chain(self.P, s, n_steps, rng)
        z = standardized_t_univariate(rng, self.nu, (n_paths, n_steps), self.common.max_shock_sd)
        out = np.zeros((n_paths, n_months))
        reg_m = np.empty((n_paths, n_months), dtype=np.int64)
        idx = np.arange(n_paths)
        for t in range(n_steps):
            st = regs[:, t]
            eps = np.sqrt(h[idx, st]) * z[:, t]
            if t >= burn:
                mth = (t - burn) // dpm
                out[:, mth] += self.mu + eps
                reg_m[:, mth] = st
            h = self.omega + self.alpha * (eps ** 2)[:, None] + self.beta * h
        return out / SCALE, reg_m

    def diagnostics(self):
        pers = self.alpha + self.beta
        dpm = self.steps_per_month
        k = 1 + 3 * self.S + self.S * (self.S - 1) + 1
        return {"variant": "Haas-Mittnik-Paolella (2004) MS-GARCH(1,1), exact Hamilton-filter MLE",
                "frequency": self.params["frequency"], "n_obs": self.n_obs,
                "mu_per_step": self.mu / SCALE, "omega": (self.omega / SCALE ** 2).tolist(),
                "alpha": self.alpha.round(4).tolist(), "beta": self.beta.round(4).tolist(),
                "persistence": pers.round(4).tolist(),
                "regime_uncond_vol_annual":
                    (np.sqrt(self.omega / np.maximum(1 - pers, 1e-8) * 12 * dpm) / SCALE).round(4).tolist(),
                "transition_matrix": self.P.round(5).tolist(),
                "expected_durations_steps": (1 / (1 - np.diag(self.P))).round(1).tolist(),
                "expected_durations_months": (1 / (1 - np.diag(self.P)) / dpm).round(2).tolist(),
                "nu": round(float(self.nu), 2), "loglik": float(self.loglik), "n_params": k,
                "bic": float(-2 * self.loglik + k * np.log(self.n_obs)),
                "single_regime_garch_t": self.garch1,
                "single_regime_bic": float(-2 * self.garch1["loglik"] + 5 * np.log(self.n_obs)),
                "stationarity_spectral_radius": self.rho_M,
                "max_persistence_assumption": self.params["max_persistence"],
                "persistence_cap_binding": bool(np.any(pers > self.params["max_persistence"] - 1e-4)),
                "covariance_stationary": bool(self.rho_M < 1),
                "optimizer_converged": self.converged, "optimizer_message": self.opt_message,
                "start_logliks_scaled": [round(v, 2) for v in self.all_ll],
                "current_filtered_probs": np.round(self.xi_last, 4).tolist(),
                "residual_nu": float(self.layer.resid_nu)}

    def get_parameters(self):
        out = {"nu": float(self.nu), "spectral_radius": self.rho_M}
        for k in range(self.S):
            out[f"persistence_s{k}"] = float(self.alpha[k] + self.beta[k])
            out[f"alpha_s{k}"] = float(self.alpha[k])
            out[f"p_{k}{k}"] = float(self.P[k, k])
        return out
