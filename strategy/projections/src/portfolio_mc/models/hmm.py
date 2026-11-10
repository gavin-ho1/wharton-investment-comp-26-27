"""Fit Student-t or Gaussian hidden Markov models by ECM."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, special

from portfolio_mc.stats.kernels import forward_backward
from portfolio_mc.stats.tdist import fit_mvt_nu_mahalanobis, mvt_logpdf_shape


@dataclass
class HMMFit:
    P: np.ndarray
    pi0: np.ndarray
    mu: np.ndarray            # (S, K)
    shape: np.ndarray         # (S, K, K) shape (= covariance for Gaussian emissions)
    nu: np.ndarray            # (S,)  inf for Gaussian
    loglik: float
    n_iter: int
    converged: bool
    gamma: np.ndarray         # smoothed (T, S)
    alpha: np.ndarray         # filtered (T, S)
    loglik_path: list = field(default_factory=list)
    emission: str = "student_t"

    @property
    def S(self):
        return self.P.shape[0]

    def cov(self) -> np.ndarray:
        out = np.empty_like(self.shape)
        for s in range(self.S):
            nu = self.nu[s]
            out[s] = self.shape[s] if (self.emission != "student_t" or not np.isfinite(nu)) \
                else self.shape[s] * nu / (nu - 2.0)
        return out

    def n_params(self, shared_nu: bool) -> int:
        S, K = self.mu.shape
        k = S * (S - 1) + (S - 1) + S * K + S * K * (K + 1) // 2
        if self.emission == "student_t":
            k += 1 if shared_nu else S
        return k


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eig(P.T)
    i = np.argmin(np.abs(w - 1.0))
    pi = np.real(v[:, i])
    pi = pi / pi.sum()
    return np.clip(pi, 0.0, 1.0) / np.clip(pi, 0.0, 1.0).sum()


def _log_emissions(X, mu, shape, nu, emission):
    T = X.shape[0]
    S = mu.shape[0]
    out = np.empty((T, S))
    for s in range(S):
        out[:, s] = mvt_logpdf_shape(X, mu[s], shape[s], nu[s] if emission == "student_t" else np.inf)
    return out


def _floor_cov(C, ratio):
    K = C.shape[0]
    C = 0.5 * (C + C.T)
    floor = ratio * np.trace(C) / K
    w, V = np.linalg.eigh(C)
    if w.min() < floor:
        w = np.maximum(w, floor)
        C = (V * w) @ V.T
    return C


def _nu_update(gamma_s, u_s, nu_old, K, bounds):
    g = gamma_s.sum()
    const = 1.0 + (gamma_s * (np.log(u_s) - u_s)).sum() / g \
        + special.digamma((nu_old + K) / 2) - np.log((nu_old + K) / 2)

    def f(nu):
        return -special.digamma(nu / 2) + np.log(nu / 2) + const
    lo, hi = bounds
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        # no interior root: the objective is monotone on [lo, hi]; f>0 means increasing in nu
        return hi if fhi > 0 else lo
    return optimize.brentq(f, lo, hi, xtol=1e-6)


def _init_from_gamma(X, gamma, nu0, ratio):
    T, K = X.shape
    S = gamma.shape[1]
    mu = np.empty((S, K))
    shape = np.empty((S, K, K))
    for s in range(S):
        w = gamma[:, s] + 1e-8
        mu[s] = w @ X / w.sum()
        d = X - mu[s]
        shape[s] = _floor_cov((d * w[:, None]).T @ d / w.sum(), ratio)
    xi = gamma[:-1].T @ gamma[1:] + 1e-3
    P = xi / xi.sum(axis=1, keepdims=True)
    return P, gamma[0] * 0 + 1.0 / S, mu, shape, np.full(S, nu0)


def _segment_gamma(T, S, rng, mean_len):
    lab = np.empty(T, dtype=int)
    t = 0
    while t < T:
        L = rng.geometric(1.0 / mean_len)
        lab[t:t + L] = rng.integers(0, S)
        t += L
    g = np.full((T, S), 0.2 / S)
    g[np.arange(T), lab] += 0.8
    return g


def _vol_split_gamma(X, S):
    T = X.shape[0]
    m = X[:, 0]
    win = min(6, max(2, T // 20))
    vol = np.array([m[max(0, t - win + 1):t + 1].std() if t >= 1 else abs(m[0]) for t in range(T)])
    qs = np.quantile(vol, np.linspace(0, 1, S + 1)[1:-1])
    lab = np.searchsorted(qs, vol)
    g = np.full((T, S), 0.1 / S)
    g[np.arange(T), lab] += 0.9
    return g


def _em(X, gamma0, emission, shared_nu, nu_bounds, max_iter, tol, ratio):
    T, K = X.shape
    t_em = emission == "student_t"
    P, pi0, mu, shape, nu = _init_from_gamma(X, gamma0, 8.0 if t_em else np.inf, ratio)
    path = []
    converged = False
    prev = -np.inf
    for it in range(max_iter):
        logB = _log_emissions(X, mu, shape, nu, "student_t" if t_em else "gaussian")
        ll, gamma, xi, alpha = forward_backward(logB, P, pi0)
        path.append(ll)
        if not np.isfinite(ll):
            break
        if it > 0 and abs(ll - prev) <= tol * (1.0 + abs(ll)):
            converged = True
            break
        prev = ll
        # CM-step 1: chain, locations, shapes
        pi0 = np.clip(gamma[0], 1e-6, None)
        pi0 /= pi0.sum()
        P = np.clip(xi, 1e-10, None)
        P /= P.sum(axis=1, keepdims=True)
        S = gamma.shape[1]
        u_all = np.ones((T, S))
        for s in range(S):
            if t_em:
                Lc = np.linalg.cholesky(shape[s])
                dev = np.linalg.solve(Lc, (X - mu[s]).T)
                d2 = np.einsum("ij,ij->j", dev, dev)
                u_all[:, s] = (nu[s] + K) / (nu[s] + d2)
            w = gamma[:, s] * u_all[:, s]
            mu[s] = w @ X / w.sum()
            d = X - mu[s]
            shape[s] = _floor_cov((d * w[:, None]).T @ d / gamma[:, s].sum(), ratio)
        # CM-step 2: degrees of freedom
        if t_em:
            if shared_nu:
                g_all = gamma.ravel()
                v = _nu_update(g_all, u_all.ravel(), nu[0], K, nu_bounds)
                nu[:] = v
            else:
                for s in range(S):
                    nu[s] = _nu_update(gamma[:, s], u_all[:, s], nu[s], K, nu_bounds)
    logB = _log_emissions(X, mu, shape, nu, "student_t" if t_em else "gaussian")
    ll, gamma, xi, alpha = forward_backward(logB, P, pi0)
    return HMMFit(P, pi0, mu, shape, nu.copy(), float(ll), len(path), converged, gamma, alpha, path,
                  "student_t" if t_em else "gaussian")


def _order_states(fit: HMMFit) -> HMMFit:
    var_mkt = fit.cov()[:, 0, 0]
    o = np.argsort(var_mkt)
    fit.P = fit.P[np.ix_(o, o)]
    fit.pi0, fit.mu, fit.shape, fit.nu = fit.pi0[o], fit.mu[o], fit.shape[o], fit.nu[o]
    fit.gamma, fit.alpha = fit.gamma[:, o], fit.alpha[:, o]
    return fit


def fit_hmm(X, n_states, emission, shared_nu, nu_bounds, n_starts, max_iter, tol, ratio,
            rng, mean_block_init=12.0):
    """Multi-start ECM. Returns (best_fit, list_of_all_fits)."""
    X = np.asarray(X, float)
    T = X.shape[0]
    fits = []
    for k in range(n_starts):
        g0 = _vol_split_gamma(X, n_states) if k == 0 else _segment_gamma(T, n_states, rng, mean_block_init)
        try:
            f = _em(X, g0, "student_t" if emission == "student_t" else "gaussian", shared_nu,
                    nu_bounds, max_iter, tol, ratio)
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(f.loglik):
            fits.append(_order_states(f))
    if not fits:
        raise RuntimeError("every HMM start failed")
    best = max(fits, key=lambda f: f.loglik)
    if emission == "gaussian_two_stage":
        # Stage 2: per-regime nu from Mahalanobis distances under the Gaussian covariance.
        K = X.shape[1]
        nus = np.empty(n_states)
        for s in range(n_states):
            Lc = np.linalg.cholesky(best.shape[s])
            dev = np.linalg.solve(Lc, (X - best.mu[s]).T)
            d2 = np.einsum("ij,ij->j", dev, dev)
            nus[s] = fit_mvt_nu_mahalanobis(d2, K, nu_bounds, weights=best.gamma[:, s])
        best.nu = nus
        best.emission = "gaussian_two_stage"
    return best, fits


def filter_probabilities(X, fit: HMMFit) -> np.ndarray:
    """Forward-filtered regime probabilities with fixed parameters (no look-ahead)."""
    emission = "student_t" if fit.emission == "student_t" else "gaussian"
    logB = _log_emissions(np.asarray(X, float), fit.mu, fit.shape, fit.nu, emission)
    pi = stationary_distribution(fit.P)
    _, _, _, alpha = forward_backward(logB, fit.P, pi)
    return alpha


def simulate_chain(P, s0, n_months, rng) -> np.ndarray:
    """Sequential Markov sampling: S_t ~ P[S_{t-1}, :]. Regimes are not drawn independently."""
    cum = np.cumsum(P, axis=1)
    cum[:, -1] = 1.0
    out = np.empty((len(s0), n_months), dtype=np.int64)
    prev = np.asarray(s0)
    for t in range(n_months):
        u = rng.random(len(prev))
        prev = (u[:, None] > cum[prev]).sum(axis=1)
        out[:, t] = prev
    return out
