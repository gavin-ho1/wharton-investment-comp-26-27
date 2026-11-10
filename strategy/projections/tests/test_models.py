"""Model tests: recovery of KNOWN parameters, valid simulations, regime persistence, drift
reconciliation, reproducibility, Monte Carlo convergence, no look-ahead."""
from dataclasses import replace

import numpy as np
import pytest

from portfolio_mc.models.base import CommonSettings
from portfolio_mc.models.hmm import _em, _vol_split_gamma, fit_hmm, simulate_chain, stationary_distribution
from portfolio_mc.models.registry import build_model
from portfolio_mc.simulation.engine import model_rng, simulate_portfolio

K_A = ("common_expected_returns", "annual")


def _hmm_data(T=1500, seed=0):
    r = np.random.default_rng(seed)
    P = np.array([[0.97, 0.03], [0.10, 0.90]])
    mu = np.array([[0.01, 0.0], [-0.02, 0.01]])
    vol = [np.array([0.03, 0.02]), np.array([0.08, 0.04])]
    rho, nu = [0.2, 0.6], [8.0, 4.0]
    s = simulate_chain(P, np.array([0]), T, r)[0]
    X = np.empty((T, 2))
    for t in range(T):
        k = s[t]
        C = np.diag(vol[k]) @ np.array([[1, rho[k]], [rho[k], 1]]) @ np.diag(vol[k])
        X[t] = mu[k] + np.linalg.cholesky(C * (nu[k] - 2) / nu[k]) @ r.standard_normal(2) / np.sqrt(r.chisquare(nu[k]) / nu[k])
    return X, P, vol


def test_t_hmm_recovers_known_parameters():
    X, P, vol = _hmm_data()
    best, _ = fit_hmm(X, 2, "student_t", False, (2.5, 200.0), 5, 500, 1e-9, 1e-6, np.random.default_rng(1))
    assert np.allclose(best.P.sum(axis=1), 1) and np.all((best.P >= 0) & (best.P <= 1))
    assert np.abs(np.diag(best.P) - np.diag(P)).max() < 0.04
    cov = best.cov()
    assert np.sqrt(cov[0, 0, 0]) == pytest.approx(vol[0][0], rel=0.15)
    assert np.sqrt(cov[1, 0, 0]) == pytest.approx(vol[1][0], rel=0.2)
    assert best.mu[1, 0] < best.mu[0, 0] and best.nu[1] < best.nu[0]
    for c in cov:
        assert np.linalg.eigvalsh(c).min() > 0


def test_ecm_loglik_never_decreases():
    X, *_ = _hmm_data(T=600, seed=2)
    path = np.array(_em(X, _vol_split_gamma(X, 2), "student_t", False, (2.5, 200.0), 200, 0.0, 1e-6).loglik_path)
    assert np.all(np.diff(path) > -1e-6 * np.abs(path[1:]))


def test_markov_regimes_sampled_sequentially_with_correct_persistence(rng):
    P = np.array([[0.95, 0.05], [0.2, 0.8]])
    s = simulate_chain(P, np.zeros(2000, int), 300, rng)
    prev, nxt = s[:, :-1].ravel(), s[:, 1:].ravel()
    emp = np.array([[np.mean(nxt[prev == i] == j) for j in range(2)] for i in range(2)])
    assert np.allclose(emp, P, atol=0.01)
    assert np.mean(s[:, -1]) == pytest.approx(stationary_distribution(P)[1], abs=0.02)
    runs, cur = [], 0
    for v in s[:200].ravel():
        if v == 1:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    assert np.mean(runs) == pytest.approx(1 / (1 - 0.8), rel=0.1)


def test_all_models_simulate_valid_gross_returns(fitted):
    for n, m in fitted.items():
        sim = m.simulate(300, 24, np.random.default_rng(0), start="current")
        g = np.exp(sim.asset_log)
        assert sim.asset_log.shape == (300, 24, len(m.assets)), n
        assert np.all(np.isfinite(g)) and np.all(g > 0), n      # never a loss beyond -100%


def test_fitted_covariances_positive_definite(fitted):
    for n, m in fitted.items():
        for attr in ("cov", "Qbar", "R_next"):
            C = getattr(m, attr, None)
            if C is not None:
                for c in np.asarray(C).reshape(-1, C.shape[-1], C.shape[-1]):
                    assert np.linalg.eigvalsh(c).min() > 0, f"{n}.{attr}"


def test_mode_a_reconciles_stationary_expected_returns(fitted, er):
    """After the drift shift the stationary lognormal-equivalent mean equals the target
    exactly; for the regime model (finite exponential moments) the simulated stationary
    ARITHMETIC mean matches the target within Monte Carlo error."""
    m = fitted["ms_t_factor"]
    delta, mo = m.reconciliation_delta(er.monthly_gross, model_rng(1, "x", 1))
    assert np.allclose(np.exp(mo["mean_log"] + delta + 0.5 * mo["var_log"]), er.monthly_gross)
    g = np.exp(m.simulate(20000, 12, np.random.default_rng(9), start="stationary").asset_log + delta)
    se = g.mean(axis=1).std(axis=0) / np.sqrt(20000)
    assert np.all(np.abs(g.mean(axis=(0, 1)) - er.monthly_gross) < 5 * se + 2e-4)
    d, mo = fitted["gaussian"].reconciliation_delta(er.monthly_gross, None)
    assert np.allclose(mo["mean_gross"] * np.exp(d), er.monthly_gross)


def test_regime_differences_kept_but_not_double_counted(fitted, er):
    """One constant shift per asset: regime differences survive (stress worse than calm), and
    Bayes-Stein returns are not added on top of regime means."""
    m = fitted["ms_t_factor"]
    delta, _ = m.reconciliation_delta(er.monthly_gross, model_rng(1, "y", 1))
    assert delta.shape == (len(m.assets),)
    sim = m.simulate(20000, 6, np.random.default_rng(2), start="stationary")
    r = sim.asset_log + delta
    assert r[sim.regimes == 1].mean() < r[sim.regimes == 0].mean()


def test_reproducible_from_seed(lc, market, fitted, er):
    port, _ = market
    m = fitted["ms_t_factor"]
    a = simulate_portfolio(m, lc, port.weights, er, n_paths=1000, policies=["annual"])[K_A].terminal
    b = simulate_portfolio(m, lc, port.weights, er, n_paths=1000, policies=["annual"])[K_A].terminal
    c = simulate_portfolio(m, lc, port.weights, er, n_paths=1000, policies=["annual"], seed=999)[K_A].terminal
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_monte_carlo_error_shrinks_like_root_n(lc, market, fitted, er):
    port, _ = market
    m = fitted["gaussian"]
    est = {n: np.std([simulate_portfolio(m, lc, port.weights, er, n_paths=n, policies=["annual"], seed=s,
                                         keep_examples=False)[K_A].summary["p_target_at_horizon"] for s in range(12)])
           for n in (500, 4000)}
    assert 1.5 < est[500] / max(est[4000], 1e-9) < 6.0      # sqrt(8) = 2.83 expected


def test_no_lookahead(lc, market):
    """A fit on data up to month t is unchanged when everything after t is corrupted."""
    _, data = market
    t = data.factor_monthly.index[200]
    a = build_model(lc, "ms_t_factor").fit(data.upto(t))
    fm = data.factor_monthly.copy()
    fm.loc[fm.index > t] *= 5.0
    am = data.asset_monthly.copy()
    am.loc[am.index > t] = -0.5
    b = build_model(lc, "ms_t_factor").fit(replace(data, factor_monthly=fm, asset_monthly=am).upto(t))
    assert np.allclose(a.P, b.P) and np.allclose(a.cov, b.cov) and np.allclose(a.current_probs, b.current_probs)
    assert data.upto(t).asset_daily.index.max().to_period("M") == t
    assert data.upto(t).factor_daily.index.max().to_period("M") == t


def test_ms_garch_constraints(fitted):
    m = fitted["ms_garch_t"]
    assert np.all(m.alpha >= 0) and np.all(m.beta >= 0)
    assert np.all(m.alpha + m.beta <= m.params["max_persistence"] + 1e-12)
    assert np.allclose(m.P.sum(axis=1), 1)
    assert m.diagnostics()["stationarity_spectral_radius"] < 1.0


def test_ms_garch_recovers_haas_process():
    from portfolio_mc.models.ms_garch_t import MSGarchTModel
    r = np.random.default_rng(11)
    T = 8000
    P = np.array([[0.995, 0.005], [0.02, 0.98]])
    om, al, be, nu = np.array([0.01, 0.08]), np.array([0.05, 0.08]), np.array([0.90, 0.88]), 6.0
    s = simulate_chain(P, np.array([0]), T, r)[0]
    h, x = om / (1 - al - be), np.empty(T)
    for t in range(T):
        e = np.sqrt(h[s[t]]) * r.standard_t(nu) * np.sqrt((nu - 2) / nu)
        x[t] = 0.03 + e
        h = om + al * e ** 2 + be * h
    common = CommonSettings(12.0, "gaussian", None, "diagonal", (2.5, 200.0), 1, 0, "lognormal_moment",
                            1000, 1, 12, 12)
    m = MSGarchTModel("t", {"frequency": "monthly", "n_states": 2, "n_starts": 3, "max_iter": 400,
                            "max_persistence": 0.999, "seed_offset": 0}, common)
    m._fit_market(x / 100.0, None)
    unc, true_unc = m.omega / (1 - m.alpha - m.beta), om / (1 - al - be)
    assert unc[1] / unc[0] == pytest.approx(true_unc[1] / true_unc[0], rel=0.5)
    assert np.diag(m.P) == pytest.approx(np.diag(P), abs=0.02)
    assert m.nu == pytest.approx(nu, rel=0.35)


def test_bootstrap_resamples_whole_cross_sections(fitted):
    m = fitted["block_bootstrap"]
    rows = m.simulate(50, 30, np.random.default_rng(0)).asset_log.reshape(-1, len(m.assets))
    hist = {tuple(np.round(x, 12)) for x in m.hist}
    assert all(tuple(np.round(x, 12)) in hist for x in rows[:300])


def test_dcc_parameters_valid(fitted):
    m = fitted["dcc_garch_t"]
    assert 0 <= m.a and 0 <= m.b and m.a + m.b < 1


def test_tail_nu_override_keeps_covariance(fitted):
    m = fitted["ms_t_factor"]
    m2 = m.with_nu(3.0)
    assert np.allclose(m2.cov, m.cov)
    f1 = m.simulate(40000, 1, np.random.default_rng(0), "stationary").factor_log[:, 0, 0]
    f2 = m2.simulate(40000, 1, np.random.default_rng(0), "stationary").factor_log[:, 0, 0]
    assert f2.std() == pytest.approx(f1.std(), rel=0.05)
    from scipy import stats
    assert stats.kurtosis(f2) > stats.kurtosis(f1)
