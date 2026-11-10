from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from portfolio_mc.data.market import MarketData
from portfolio_mc.research.forecast_estimators import estimate_means, hac_crossproduct, alpha_shrinkage
from portfolio_mc.research.audited_bates import power_log_moment
from portfolio_mc.research.forecast_rebalance import bates_domain


def test_hac_psd_and_empirical_bayes_shrinks_noisy_signal():
    rng = np.random.default_rng(6)
    C = hac_crossproduct(rng.normal(size=(200, 8)), 12)
    assert np.linalg.eigvalsh(C).min() > 0
    alpha = np.array([.001, -.001, .002])
    tau, inverse, _ = alpha_shrinkage(alpha, np.eye(3) * .01, 1e-12, 1e-12)
    assert tau == 0
    np.testing.assert_allclose(alpha - .01 * inverse @ alpha, 0, atol=1e-12)


def test_mean_fit_uses_own_histories_and_origin_data_only():
    rng = np.random.default_rng(8)
    index = pd.period_range('2000-01', periods=180, freq='M')
    factors = pd.DataFrame(rng.normal(.004, .03, (180, 2)), index=index, columns=['market', 'size'])
    rf = pd.Series(.002, index=index)
    Fex = factors.copy(); Fex.market -= rf
    assets = pd.DataFrame({'old': rf + Fex.market + rng.normal(0, .02, 180),
                           'young': rf + 1.2 * Fex.market + rng.normal(0, .03, 180)}, index=index)
    assets.loc[index[:100], 'young'] = np.nan
    data = MarketData(assets, factors, None, None, 'market')
    cfg = {'minimum_asset_months': 36, 'factor_lookback_months': None, 'hac_lags': 6,
           'eb_optimizer_tolerance': 1e-12, 'covariance_eigenvalue_floor': 1e-12}
    first = estimate_means(data.upto(index[150]), rf, .002, cfg)
    assets.iloc[151:] = 50
    second = estimate_means(data.upto(index[150]), rf, .002, cfg)
    np.testing.assert_array_equal(first.gross, second.gross)
    assert first.table.observations.tolist() == [151, 51]
    with pytest.raises(ValueError, match='only'):
        estimate_means(data.upto(index[120]), rf, .002, cfg)


def test_bates_affine_market_martingale_and_zero_power():
    m = SimpleNamespace(sigma_v=.4, rho=-.6, kappa=2., theta=.04, mu=.09,
                        lam_eff=.3, mu_j=-.1, sd_j=.15, v0=.06)
    m.kbar = np.expm1(m.mu_j + .5 * m.sd_j ** 2)
    for state in ['current', 'stationary']:
        for years in [1 / 12, 1., 7.]:
            result = power_log_moment(m, np.array([0., 1.]), years, state, 1e-10, 1e-12)
            np.testing.assert_allclose(result, [0., m.mu * years], atol=1e-10)


def test_bates_separates_required_monthly_moments_from_terminal_variance():
    m = SimpleNamespace(sigma_v=2., rho=-.3, kappa=2., theta=.04, mu=.09,
        lam_eff=.3, mu_j=-.1, sd_j=.15, v0=.06, factors=['market'], assets=['stock'],
        secondary=SimpleNamespace(others=[], mi=0),
        layer=SimpleNamespace(B=np.array([[[2.]]]), a=np.array([[0.]])))
    m.kbar = np.expm1(m.mu_j + .5 * m.sd_j ** 2)
    ctx = SimpleNamespace(cfg={'bates': {'ode_rtol': 1e-10, 'ode_atol': 1e-12}},
                          lc=SimpleNamespace(cfg=SimpleNamespace(simulation=SimpleNamespace(horizon_months=72))))
    audit = bates_domain(ctx, m)
    assert audit['first_horizon_and_second_monthly_asset_power_domains_pass']
    assert not audit['terminal_wealth_second_moments_verified']
    m.layer.B = np.array([[[5.]]])
    with pytest.raises(ValueError, match='moment'):
        bates_domain(ctx, m)
