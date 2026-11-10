"""Analytic continuous-time Bates power moments and mapped asset mean checks."""
import numpy as np
from scipy.integrate import solve_ivp
from portfolio_mc.models.bates import BatesModel
from portfolio_mc.stats.tdist import truncated_projection_log_mgf


def power_log_moment(model, powers, years, start, rtol, atol):
    powers = np.asarray(powers, float)
    n = len(powers)
    def rhs(t, y):
        d = y[:n]
        return np.r_[.5 * model.sigma_v ** 2 * d ** 2 +
            (model.rho * model.sigma_v * powers - model.kappa) * d + .5 * (powers ** 2 - powers), d]
    sol = solve_ivp(rhs, (0., years), np.zeros(2 * n), rtol=rtol, atol=atol)
    if not sol.success or not np.isfinite(sol.y[:, -1]).all():
        raise ValueError('Bates power-moment Riccati equation exploded/failed')
    d, integral = sol.y[:n, -1], sol.y[n:, -1]
    jump = np.expm1(powers * model.mu_j + .5 * powers ** 2 * model.sd_j ** 2)
    constant = years * (powers * (model.mu - model.lam_eff * model.kbar) + model.lam_eff * jump)
    constant += model.kappa * model.theta * integral
    if start == 'stationary':
        rate = 2 * model.kappa / model.sigma_v ** 2
        shape = rate * model.theta
        if (d >= rate).any():
            raise ValueError('Bates power moment outside stationary initial-variance gamma domain')
        return constant - shape * np.log1p(-d / rate)
    if start == 'current':
        return constant + d * model.v0
    raise ValueError('unknown Bates initial state')


def asset_powers(model):
    other = [model.factors.index(name) for name in model.secondary.others]
    beta = model.layer.B[0]
    powers = beta[:, model.secondary.mi].copy()
    intercept = model.layer.a[0].copy()
    if other:
        powers += beta[:, other] @ model.secondary.g
        intercept += beta[:, other] @ model.secondary.c
    return powers, intercept, other


class AuditedBates(BatesModel):
    def set_moment_numerics(self, cfg):
        self.moment_numerics = dict(cfg)
        self.invalidate_cache()

    def _exact_moments(self):
        cfg = self.moment_numerics
        powers, intercept, other = asset_powers(self)
        logmgf = power_log_moment(self, powers, 1 / 12, 'stationary', cfg['ode_rtol'], cfg['ode_atol'])
        h = cfg['derivative_step']
        phi = power_log_moment(self, np.array([-h, h]), 1 / 12, 'stationary', cfg['ode_rtol'], cfg['ode_atol'])
        market_mean = (self.mu - self.lam_eff * self.kbar - .5 * self.theta + self.lam_eff * self.mu_j) / 12
        market_var = float(phi.sum() / h ** 2)
        if market_var <= 0:
            raise ValueError('invalid Bates market log variance')
        means = intercept + powers * market_mean
        variances = powers ** 2 * market_var + self.layer.sig2[0]
        loggross = intercept + logmgf
        for i in range(len(self.assets)):
            if other:
                v = self.layer.B[0, i, other]
                variance = float(v @ self.secondary.cov @ v)
                variances[i] += variance
                loggross[i] += truncated_projection_log_mgf(float(self.secondary.nu), len(other),
                    self.common.max_shock_sd, float(np.sqrt(variance)), cfg['quadrature_points'])
            chol = np.eye(len(self.assets)) if self.layer.chol is None else self.layer.chol
            for coef in np.sqrt(self.layer.sig2[0, i]) * chol[i]:
                if coef:
                    loggross[i] += truncated_projection_log_mgf(float(self.layer.resid_nu), 1,
                        self.common.max_shock_sd, float(abs(coef)), cfg['quadrature_points'])
        return {'mean_log': means, 'var_log': variances, 'mean_gross': np.exp(loggross),
                'se_mean_log': np.zeros(len(means)), 'se_mean_gross': np.zeros(len(means)),
                'method': 'continuous-time Bates affine power moments + deterministic bounded-noise quadrature; Euler grid audited separately'}
