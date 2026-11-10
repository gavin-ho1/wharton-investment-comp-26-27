"""Numba-compiled recursions (likelihoods and filters that are inherently sequential)."""
from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True)
def forward_backward(logB, P, pi0):
    """Scaled forward-backward for an S-state HMM."""
    T, S = logB.shape
    m = np.empty(T)
    B = np.empty((T, S))
    for t in range(T):
        mx = logB[t, 0]
        for s in range(1, S):
            if logB[t, s] > mx:
                mx = logB[t, s]
        m[t] = mx
        for s in range(S):
            B[t, s] = math.exp(logB[t, s] - mx)
    alpha = np.empty((T, S))
    c = np.empty(T)
    tot = 0.0
    for s in range(S):
        alpha[0, s] = pi0[s] * B[0, s]
        tot += alpha[0, s]
    c[0] = tot
    for s in range(S):
        alpha[0, s] /= tot
    for t in range(1, T):
        tot = 0.0
        for j in range(S):
            acc = 0.0
            for i in range(S):
                acc += alpha[t - 1, i] * P[i, j]
            alpha[t, j] = acc * B[t, j]
            tot += alpha[t, j]
        c[t] = tot
        for j in range(S):
            alpha[t, j] /= tot
    loglik = 0.0
    for t in range(T):
        loglik += math.log(c[t]) + m[t]
    beta = np.empty((T, S))
    for s in range(S):
        beta[T - 1, s] = 1.0
    for t in range(T - 2, -1, -1):
        for i in range(S):
            acc = 0.0
            for j in range(S):
                acc += P[i, j] * B[t + 1, j] * beta[t + 1, j]
            beta[t, i] = acc / c[t + 1]
    gamma = np.empty((T, S))
    for t in range(T):
        tot = 0.0
        for s in range(S):
            gamma[t, s] = alpha[t, s] * beta[t, s]
            tot += gamma[t, s]
        for s in range(S):
            gamma[t, s] /= tot
    xi = np.zeros((S, S))
    for t in range(T - 1):
        for i in range(S):
            for j in range(S):
                xi[i, j] += alpha[t, i] * P[i, j] * B[t + 1, j] * beta[t + 1, j] / c[t + 1]
    return loglik, gamma, xi, alpha


@njit(cache=True)
def _std_t_logpdf_scalar(z, nu, const):
    if nu > 1e6:
        return -0.5 * math.log(2 * math.pi) - 0.5 * z * z
    return const - (nu + 1.0) / 2.0 * math.log1p(z * z / (nu - 2.0))


@njit(cache=True)
def msgarch_filter(r, mu, omega, alpha, beta, P, nu, h0, xi0):
    """Hamilton filter for the Haas-Mittnik-Paolella (2004) Markov-switching GARCH."""
    T = r.shape[0]
    S = omega.shape[0]
    if nu > 1e6:
        const = 0.0
    else:
        const = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
    h = h0.copy()
    xi = xi0.copy()
    filt = np.empty((T, S))
    hs = np.empty((T, S))
    pred = np.empty(S)
    dens = np.empty(S)
    ll = 0.0
    for t in range(T):
        for j in range(S):
            acc = 0.0
            for i in range(S):
                acc += xi[i] * P[i, j]
            pred[j] = acc
        eps = r[t] - mu
        lik = 0.0
        for k in range(S):
            sd = math.sqrt(h[k])
            dens[k] = math.exp(_std_t_logpdf_scalar(eps / sd, nu, const)) / sd
            lik += pred[k] * dens[k]
        if lik <= 0.0 or not np.isfinite(lik):
            return -1e300, filt, hs, h, xi
        ll += math.log(lik)
        for k in range(S):
            xi[k] = pred[k] * dens[k] / lik
            filt[t, k] = xi[k]
            hs[t, k] = h[k]
        for k in range(S):
            h[k] = omega[k] + alpha[k] * eps * eps + beta[k] * h[k]
    return ll, filt, hs, h, xi


@njit(cache=True)
def dcc_t_loglik(z, Qbar, a, b, nu):
    """Second-stage DCC(1,1) log-likelihood with a standardized (unit-covariance)
    multivariate Student-t
    """
    T, K = z.shape
    Q = Qbar.copy()
    R = np.empty((K, K))
    ll = 0.0
    c = math.lgamma((nu + K) / 2) - math.lgamma(nu / 2) - 0.5 * K * math.log(math.pi * (nu - 2))
    for t in range(T):
        for i in range(K):
            for j in range(K):
                R[i, j] = Q[i, j] / math.sqrt(Q[i, i] * Q[j, j])
        L = np.linalg.cholesky(R)
        logdet = 0.0
        for i in range(K):
            logdet += 2.0 * math.log(L[i, i])
        # forward substitution for L y = z_t
        y = np.empty(K)
        for i in range(K):
            acc = z[t, i]
            for j in range(i):
                acc -= L[i, j] * y[j]
            y[i] = acc / L[i, i]
        quad = 0.0
        for i in range(K):
            quad += y[i] * y[i]
        ll += c - 0.5 * logdet - (nu + K) / 2.0 * math.log1p(quad / (nu - 2.0))
        for i in range(K):
            for j in range(K):
                Q[i, j] = (1 - a - b) * Qbar[i, j] + a * z[t, i] * z[t, j] + b * Q[i, j]
    return ll, Q


@njit(cache=True)
def garch_filter(eps, omega, alpha, beta, h0):
    """h_{t+1} = omega + alpha eps_t^2 + beta h_t, h_0 given. Returns h (T,) used for each
    observation and the next-period h_{T}."""
    T = eps.shape[0]
    h = np.empty(T)
    cur = h0
    for t in range(T):
        h[t] = cur
        cur = omega + alpha * eps[t] * eps[t] + beta * cur
    return h, cur
