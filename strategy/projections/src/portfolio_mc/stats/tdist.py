"""Student-t distributions use a shape matrix; covariance is shape * nu / (nu - 2)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import integrate, special, stats


def shape_to_cov(shape: np.ndarray, nu: float) -> np.ndarray:
    if not np.isfinite(nu):
        return np.asarray(shape, float)
    if nu <= 2:
        raise ValueError(f"Student-t covariance does not exist for nu={nu} <= 2")
    return np.asarray(shape, float) * nu / (nu - 2.0)


def cov_to_shape(cov: np.ndarray, nu: float) -> np.ndarray:
    if not np.isfinite(nu):
        return np.asarray(cov, float)
    return np.asarray(cov, float) * (nu - 2.0) / nu


@lru_cache(maxsize=4096)
def _radius_stats(nu: float, k: int, max_sd: float) -> tuple[float, float]:
    """For the standardized (unit-covariance) k-dim t, return (P(radius <= max_sd),
    E[radius^2 | radius <= max_sd] / k). radius^2 = (nu-2) k/nu * F(k, nu)."""
    if not np.isfinite(nu):
        p = stats.chi2.cdf(max_sd ** 2, k)
        m = (k * stats.chi2.cdf(max_sd ** 2, k + 2)) / p  # E[X; X<=c]/P for chi2_k = k*F_{k+2}(c)
        return float(p), float(m / k)
    scale = (nu - 2.0) * k / nu
    fmax = max_sd ** 2 / scale
    p = stats.f.cdf(fmax, k, nu)
    num, _ = integrate.quad(lambda x: x * stats.f.pdf(x, k, nu), 0.0, fmax, limit=200)
    return float(p), float(scale * num / p / k)


def truncation_report(nu: float, k: int, max_sd: float) -> dict:
    p, var_factor = _radius_stats(float(nu), int(k), float(max_sd))
    return {"nu": nu, "dim": k, "max_sd": max_sd, "prob_mass_removed": 1.0 - p,
            "variance_rescale_factor": 1.0 / var_factor}


def standardized_t(rng: np.random.Generator, nu: float, size: tuple, k: int,
                   max_sd: float) -> np.ndarray:
    """Draw ``size`` standardized (zero-mean, identity-covariance) k-dim Student-t vectors,
    truncated at Mahalanobis radius ``max_sd`` and rescaled to exact unit variance.
    Returns shape size + (k,). nu = inf gives the (truncated) Gaussian."""
    size = tuple(size)
    n = int(np.prod(size)) if size else 1
    out = np.empty((n, k))
    todo = np.arange(n)
    gauss = not np.isfinite(nu)
    while todo.size:
        z = rng.standard_normal((todo.size, k))
        if not gauss:
            w = rng.chisquare(nu, todo.size)
            z *= np.sqrt((nu - 2.0) / w)[:, None]
        r2 = np.einsum("ij,ij->i", z, z)
        ok = r2 <= max_sd ** 2
        out[todo[ok]] = z[ok]
        todo = todo[~ok]
    _, var_factor = _radius_stats(float(nu), int(k), float(max_sd))
    out /= np.sqrt(var_factor)
    return out.reshape(size + (k,))


def standardized_t_univariate(rng, nu, size, max_sd) -> np.ndarray:
    return standardized_t(rng, nu, size, 1, max_sd)[..., 0]


def std_t_logpdf(z: np.ndarray, nu: float) -> np.ndarray:
    """Log density of the *unit-variance* univariate Student-t at z."""
    if not np.isfinite(nu):
        return -0.5 * np.log(2 * np.pi) - 0.5 * z ** 2
    c = special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    return c - (nu + 1) / 2 * np.log1p(z ** 2 / (nu - 2))


def mvt_logpdf_shape(x: np.ndarray, mu: np.ndarray, shape: np.ndarray, nu: float) -> np.ndarray:
    """Log density of a multivariate t with location mu and SHAPE matrix ``shape``. x: (T, k)."""
    k = x.shape[1]
    L = np.linalg.cholesky(shape)
    dev = np.linalg.solve(L, (x - mu).T)
    d2 = np.einsum("ij,ij->j", dev, dev)
    logdet = 2.0 * np.log(np.diag(L)).sum()
    if not np.isfinite(nu):
        return -0.5 * (k * np.log(2 * np.pi) + logdet + d2)
    return (special.gammaln((nu + k) / 2) - special.gammaln(nu / 2) - 0.5 * k * np.log(nu * np.pi)
            - 0.5 * logdet - (nu + k) / 2 * np.log1p(d2 / nu))


def fit_std_t_nu(z: np.ndarray, bounds: tuple[float, float], weights: np.ndarray | None = None) -> float:
    """MLE of nu for (approximately) unit-variance standardized residuals ``z`` (1-D),
    optionally weighted. Used for residual tails and two-stage approximations."""
    from scipy.optimize import minimize_scalar
    z = np.asarray(z, float)
    w = np.ones_like(z) if weights is None else np.asarray(weights, float)
    m = np.isfinite(z)
    z, w = z[m], w[m]
    res = minimize_scalar(lambda v: -(w * std_t_logpdf(z, v)).sum(), bounds=bounds, method="bounded",
                          options={"xatol": 1e-3})
    return float(res.x)


def fit_mvt_nu_mahalanobis(d2: np.ndarray, k: int, bounds: tuple[float, float],
                           weights: np.ndarray | None = None) -> float:
    """MLE of nu given squared Mahalanobis distances computed with the COVARIANCE matrix,
    for a unit-covariance (standardized) multivariate t: d2 ~ (nu-2) k/nu F(k, nu)."""
    from scipy.optimize import minimize_scalar
    w = np.ones_like(d2) if weights is None else weights

    def nll(nu):
        c = (special.gammaln((nu + k) / 2) - special.gammaln(nu / 2) - 0.5 * k * np.log((nu - 2) * np.pi))
        return -(w * (c - (nu + k) / 2 * np.log1p(d2 / (nu - 2)))).sum()
    return float(minimize_scalar(nll, bounds=bounds, method="bounded", options={"xatol": 1e-3}).x)


@lru_cache(maxsize=8192)
def truncated_projection_log_mgf(nu: float, dimension: int, max_sd: float, coefficient: float, points: int) -> float:
    """Deterministic radial/angular quadrature for E exp(c'Z), ||c||=coefficient."""
    radius, mass = _mgf_radial_weights(nu,dimension,max_sd,points)
    angle = special.hyp0f1(dimension / 2.0, (coefficient * radius) ** 2 / 4)
    value = float(np.dot(mass, angle))
    if not np.isfinite(value) or value <= 0:
        raise FloatingPointError('truncated innovation exponential moment not numerically finite; no clipping applied')
    return float(np.log(value))


@lru_cache(maxsize=64)
def _mgf_radial_weights(nu, dimension, max_sd, points):
    nodes, weights=np.polynomial.legendre.leggauss(points)
    radius=(nodes+1)*max_sd/2;weights=weights*max_sd/2
    if np.isfinite(nu):
        scale=(nu-2)*dimension/nu
        density=stats.f.pdf(radius**2/scale,dimension,nu)*2*radius/scale
    else:density=stats.chi2.pdf(radius**2,dimension)*2*radius
    _,variance_factor=_radius_stats(float(nu),int(dimension),float(max_sd))
    mass=weights*density
    return radius/np.sqrt(variance_factor),mass/mass.sum()
