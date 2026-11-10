"""Student-t scaling and truncation, recursions, Bayes-Stein, scoring rules."""
import numpy as np
import pytest
from scipy import stats

from portfolio_mc.backtesting.scoring import christoffersen_independence, crps_ensemble, kupiec_pof
from portfolio_mc.calibration.expected_returns import (annual_to_monthly_gross, jorion_bayes_stein,
                                                       monthly_gross_to_annual)
from portfolio_mc.stats.kernels import dcc_t_loglik, garch_filter
from portfolio_mc.stats.tdist import cov_to_shape, shape_to_cov, standardized_t, truncation_report


def test_standardized_t_unit_covariance_fat_tails_and_truncation(rng):
    z = standardized_t(rng, 5.0, (400_000,), 3, 12.0)
    assert np.allclose(np.cov(z, rowvar=False), np.eye(3), atol=0.01)
    assert stats.kurtosis(z[:, 0]) > 3.0
    rescale = truncation_report(5.0, 3, 12.0)["variance_rescale_factor"]
    assert np.sqrt((z ** 2).sum(axis=1)).max() <= 12.0 * np.sqrt(rescale) + 1e-9


def test_t_covariance_is_nu_over_nu_minus_2_times_shape():
    S = np.array([[1.0, 0.3], [0.3, 2.0]])
    nu = 5.0
    r = np.random.default_rng(1)
    w = r.chisquare(nu, 500_000)
    x = r.standard_normal((500_000, 2)) @ np.linalg.cholesky(S).T / np.sqrt(w / nu)[:, None]
    assert np.allclose(np.cov(x, rowvar=False), shape_to_cov(S, nu), rtol=0.05)
    assert np.allclose(cov_to_shape(shape_to_cov(S, nu), nu), S)
    with pytest.raises(ValueError):
        shape_to_cov(S, 2.0)


def test_truncation_removes_little_mass():
    r = truncation_report(4.0, 1, 12.0)
    assert r["prob_mass_removed"] < 1e-3 and 0.95 < r["variance_rescale_factor"] < 1.1


def test_garch_recursion_matches_arch_and_recovers_parameters():
    from portfolio_mc.models.dcc_garch_t import fit_univariate_garch_t
    r = np.random.default_rng(3)
    om, a, b = 0.05, 0.08, 0.9
    h, x = om / (1 - a - b), np.empty(5000)
    for t in range(5000):
        x[t] = np.sqrt(h) * r.standard_t(6) * np.sqrt(4 / 6)
        h = om + a * x[t] ** 2 + b * h
    p = fit_univariate_garch_t(x)
    hh, _ = garch_filter(x - p["mu"], p["omega"], p["alpha"], p["beta"], p["h0"])
    # identical recursion; arch's backcast for h_0 differs by ~1e-5 and the gap decays as beta^t
    assert np.allclose(np.sqrt(hh), p["arch_cond_vol"], rtol=1e-4)
    assert np.allclose(np.sqrt(hh)[200:], p["arch_cond_vol"][200:], rtol=1e-9)
    assert abs(p["alpha"] - a) < 0.03 and abs(p["alpha"] + p["beta"] - (a + b)) < 0.02
    assert p["nu"] == pytest.approx(6.0, rel=0.35)


def test_dcc_recursion_matches_reference_and_stays_valid():
    r = np.random.default_rng(4)
    z = r.standard_normal((300, 3))
    Qbar = np.corrcoef(z, rowvar=False)
    a, b = 0.05, 0.9
    Q = Qbar.copy()
    for t in range(300):
        Q = (1 - a - b) * Qbar + a * np.outer(z[t], z[t]) + b * Q
    _, Qn = dcc_t_loglik(z, Qbar, a, b, 8.0)
    assert np.allclose(Q, Qn)
    d = np.sqrt(np.diag(Qn))
    R = Qn / np.outer(d, d)
    assert np.linalg.eigvalsh(R).min() > 0 and np.allclose(np.diag(R), 1)


def test_bayes_stein_matches_jorion_formula():
    r = np.random.default_rng(5)
    T, N = 120, 10
    x = r.multivariate_normal(np.full(N, 0.008), 0.002 * (0.3 + 0.7 * np.eye(N)), T)
    bs = jorion_bayes_stein(x, "sample")
    S = np.cov(x, rowvar=False) * (T - 1) / (T - N - 2)
    Si, one, mu = np.linalg.inv(S), np.ones(N), x.mean(0)
    mu0 = one @ Si @ mu / (one @ Si @ one)
    phi = (N + 2) / (N + 2 + T * (mu - mu0) @ Si @ (mu - mu0))
    assert bs.phi == pytest.approx(phi)
    assert np.allclose(bs.mu_bs, (1 - phi) * mu + phi * mu0)
    assert bs.mu_bs.std() < mu.std()
    assert np.linalg.eigvalsh(bs.mean_cov).min() > 0


def test_annual_monthly_conventions():
    mu = np.array([0.05, 0.15])
    for conv in ("compound_simple", "linear_simple"):
        assert np.allclose(monthly_gross_to_annual(annual_to_monthly_gross(mu, conv), conv), mu)
    assert annual_to_monthly_gross(np.array([0.12]), "compound_simple")[0] == pytest.approx(1.12 ** (1 / 12))


def test_crps_and_coverage_tests():
    x = np.random.default_rng(6).standard_normal(20000)
    assert crps_ensemble(x, 0.0) == pytest.approx((np.sqrt(2) - 1) / np.sqrt(np.pi), abs=0.01)
    hits = np.zeros(500, bool)
    hits[::20] = True
    assert kupiec_pof(hits, 0.05) > 0.9
    assert kupiec_pof(np.ones(100, bool), 0.05) < 1e-6
    clustered = np.zeros(400, bool)
    clustered[100:120] = True
    assert christoffersen_independence(clustered) < 0.01
