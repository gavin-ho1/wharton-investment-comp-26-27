"""Bates stochastic volatility and jumps under the physical measure."""
from __future__ import annotations

import numpy as np

from portfolio_mc.config import Choice, Int, Nullable, Num
from portfolio_mc.models.market_driven import MarketDrivenFactorModel

ASSUMED_SCHEMA = {"mu_annual": float, "kappa": Num(0.01), "theta": Num(1e-6), "sigma_v": Num(1e-6),
                  "rho": Num(-0.999, 0.999), "lambda_per_year": Num(0.0), "jump_mean": float,
                  "jump_sd": Num(0.0), "v0": Num(1e-6)}


class BatesModel(MarketDrivenFactorModel):
    PARAM_SCHEMA = {"frequency": Choice(("daily",)), "substeps_per_day": Int(1, 50),
                    "calibration": Choice(("moments", "assumed")),
                    "jump_threshold_sd": Num(2.0), "local_vol_window_days": Int(5),
                    "min_jumps": Int(1), "jump_intensity_multiplier": Num(0.0),
                    "assumed": Nullable(ASSUMED_SCHEMA)}
    DESCRIPTION = "Bates stochastic volatility + jumps on the market factor (physical measure)"

    @property
    def Y(self):
        return 12 * self.common.days_per_month

    def _fit_market(self, r, data):
        p = self.params
        if p["calibration"] == "assumed":
            if p["assumed"] is None:
                raise ValueError(f"{self.name}: calibration 'assumed' needs the 'assumed' block")
            a = p["assumed"]
            self.mu, self.kappa, self.theta, self.sigma_v = a["mu_annual"], a["kappa"], a["theta"], a["sigma_v"]
            self.rho, self.lam, self.mu_j, self.sd_j = a["rho"], a["lambda_per_year"], a["jump_mean"], a["jump_sd"]
            self.v0_assumed = a["v0"]
            self.calib = {"method": "ASSUMED parameters (scenario, not estimated)"}
        else:
            if p["assumed"] is not None:
                raise ValueError(f"{self.name}: 'assumed' must be null when calibration is 'moments'")
            self._calibrate_moments(r, data)
        self.lam_eff = self.lam * p["jump_intensity_multiplier"]
        self.kbar = np.exp(self.mu_j + 0.5 * self.sd_j ** 2) - 1.0

    def _calibrate_moments(self, r, data):
        p = self.params
        Y = self.Y
        dates = data.factor_daily.index
        m = r.mean()
        x = r - m
        W = p["local_vol_window_days"]
        absx = np.abs(x)
        bp = np.full(len(x), np.nan)
        prod = absx[1:] * absx[:-1]                      # |x_t||x_{t-1}|, aligned at t
        c = np.concatenate([[0.0], np.cumsum(prod)])
        for t in range(W + 2, len(x)):
            # mean over |x_{s}||x_{s-1}| for s in [t-W, t-1]  (excludes day t)
            bp[t] = (c[t - 1] - c[t - 1 - W]) / W
        sig2 = np.pi / 2 * bp
        sig2[: W + 2] = np.pi / 2 * prod.mean()
        jump = np.abs(x) > p["jump_threshold_sd"] * np.sqrt(sig2)
        n_j = int(jump.sum())
        years = len(x) / Y
        if n_j < p["min_jumps"]:
            raise ValueError(f"{self.name}: only {n_j} jump days detected (min_jumps={p['min_jumps']}); "
                             "jump parameters cannot be estimated reliably - use calibration: assumed "
                             "with explicitly labelled scenario values")
        J = x[jump]
        self.lam = n_j / years
        self.mu_j = float(J.mean())
        self.sd_j = float(np.sqrt(max(J.var(ddof=1) - sig2[jump].mean(), 0.25 * J.var(ddof=1))))
        months = dates.to_period("M")
        xd = np.where(jump, np.nan, x)
        import pandas as pd
        dfm = pd.DataFrame({"x2": xd ** 2, "x": xd, "n": ~jump, "d": 1}, index=months)
        g = dfm.groupby(level=0).sum(min_count=1)
        # scale up for removed jump days so a month's RV covers all its trading days
        rv = g["x2"] * g["d"] / g["n"].clip(lower=1)
        V = (12.0 * rv).values                      # annualized diffusive variance per month
        ret_m = g["x"].values
        self.theta = float(V.mean())
        y0, y1 = V[:-1], V[1:]
        phi = float(np.cov(y0, y1)[0, 1] / y0.var(ddof=1))
        phi = float(np.clip(phi, 0.05, 0.995))
        self.kappa = -12.0 * np.log(phi)
        eta = y1 - (V.mean() * (1 - phi) + phi * y0)
        self.sigma_v = float(np.sqrt(2 * self.kappa * eta.var(ddof=1) / (self.theta * (1 - phi ** 2))))
        self.rho = float(np.clip(np.corrcoef(ret_m[1:], np.diff(V))[0, 1], -0.95, 0.95))
        kbar = np.exp(self.mu_j + 0.5 * self.sd_j ** 2) - 1.0
        mean_log_ann = r.mean() * Y
        self.mu = float(mean_log_ann + self.lam * kbar + 0.5 * self.theta - self.lam * self.mu_j)
        self.monthly_V = pd.Series(V, index=g.index)
        self.v0_assumed = None
        self.calib = {"method": "approximate physical-measure moments (see module docstring)",
                      "n_jump_days": n_j, "years": round(years, 2), "phi_monthly_V": phi,
                      "jump_threshold_sd": p["jump_threshold_sd"],
                      "feller_2kappa_theta_minus_sigma2": float(2 * self.kappa * self.theta - self.sigma_v ** 2)}

    def _condition_market(self, r, data):
        if self.v0_assumed is not None:
            self.v0 = self.v0_assumed
            return
        # current spot variance proxy: last complete month's annualized diffusive realized variance
        Y = self.Y
        dates = data.factor_daily.index
        last = dates.to_period("M")[-1]
        x = r[dates.to_period("M") == last] - r.mean()
        sd = np.sqrt(self.theta / Y)
        x = x[np.abs(x) <= self.params["jump_threshold_sd"] * 2 * sd]
        self.v0 = float(12.0 * (x ** 2).sum() * (self.common.days_per_month / max(len(x), 1)))

    def _simulate_market(self, n_paths, n_months, rng, start, substeps=None):
        sub = substeps or self.params["substeps_per_day"]
        n_steps = n_months * self.common.days_per_month * sub
        per_month = self.common.days_per_month * sub
        dt = 1.0 / (self.Y * sub)
        if start == "current":
            v = np.full(n_paths, self.v0)
        else:  # CIR stationary law: Gamma(2 kappa theta / sigma^2, sigma^2 / (2 kappa))
            v = rng.gamma(2 * self.kappa * self.theta / self.sigma_v ** 2,
                          self.sigma_v ** 2 / (2 * self.kappa), n_paths)
        out = np.zeros((n_paths, n_months))
        rho_c = np.sqrt(1 - self.rho ** 2)
        drift0 = self.mu - self.lam_eff * self.kbar
        for t in range(n_steps):
            z1 = rng.standard_normal(n_paths)
            z2 = self.rho * z1 + rho_c * rng.standard_normal(n_paths)
            vp = np.maximum(v, 0.0)
            dx = (drift0 - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
            if self.lam_eff > 0:
                nj = rng.poisson(self.lam_eff * dt, n_paths)
                hit = nj > 0
                if hit.any():
                    k = nj[hit]
                    dx[hit] += k * self.mu_j + np.sqrt(k) * self.sd_j * rng.standard_normal(k.size)
            out[:, t // per_month] += dx
            v = v + self.kappa * (self.theta - vp) * dt + self.sigma_v * np.sqrt(vp * dt) * z2
        return out, None

    def discretization_check(self, rng, n_paths=4000, n_months=12) -> dict:
        a, _ = self._simulate_market(n_paths, n_months, rng, "stationary")
        b, _ = self._simulate_market(n_paths, n_months, rng, "stationary",
                                     substeps=4 * self.params["substeps_per_day"])
        return {"monthly_sd_base": float(a.std()), "monthly_sd_4x_substeps": float(b.std()),
                "mean_gross_base": float(np.exp(a).mean()), "mean_gross_4x": float(np.exp(b).mean())}

    def diagnostics(self):
        d = {"measure": "PHYSICAL (estimated from historical returns, not option-implied)",
             "calibration": self.calib,
             "mu_annual": self.mu, "kappa": self.kappa, "theta": self.theta,
             "long_run_vol_annual": float(np.sqrt(self.theta)), "sigma_v": self.sigma_v,
             "rho": self.rho, "jump_lambda_per_year_estimated": self.lam,
             "jump_intensity_multiplier": self.params["jump_intensity_multiplier"],
             "jump_lambda_per_year_used": self.lam_eff, "jump_mean": self.mu_j, "jump_sd": self.sd_j,
             "current_v0": self.v0, "current_vol_annual": float(np.sqrt(self.v0)),
             "variance_half_life_months": float(12 * np.log(2) / self.kappa),
             "feller_condition_met": bool(2 * self.kappa * self.theta >= self.sigma_v ** 2),
             "scope": "market-factor Bates only; other factors and stocks follow through static "
                      "factor exposures - NOT a multivariate Bates model for every stock",
             "residual_nu": float(self.layer.resid_nu)}
        return d

    def get_parameters(self):
        return {"kappa": self.kappa, "theta": self.theta, "sigma_v": self.sigma_v, "rho": self.rho,
                "lambda": self.lam, "jump_mean": self.mu_j, "jump_sd": self.sd_j}
