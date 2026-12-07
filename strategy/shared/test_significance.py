import numpy as np
import pandas as pd
import pytest

from shared import significance as sig


def test_newey_west_rule_lags():
    assert sig.resolve_lags('newey_west_rule', 19) == 2
    assert sig.resolve_lags('newey_west_rule', 2475) == 8
    assert sig.resolve_lags(21, 10) == 21
    with pytest.raises(ValueError):
        sig.resolve_lags('auto', 100)


def test_regression_recovers_alpha_and_beta():
    rng = np.random.default_rng(0)
    m = rng.normal(0, .01, 5000)
    y = .0002 + .6 * m + rng.normal(0, .001, 5000)
    fit = sig.hac_regression(y, pd.DataFrame({'mkt': m}), 5, 252)
    assert fit['alpha_annual'] == pytest.approx(.0504, abs=.005)
    assert fit['loadings']['mkt']['coef'] == pytest.approx(.6, abs=.005)


def test_sharpe_standard_errors_agree_for_iid_normal_returns():
    r = np.random.default_rng(1).normal(.0005, .01, 20000)
    s = sig.sharpe_stats(r, 10, 252, 0.)
    assert s['se_hac'] == pytest.approx(s['se_iid_normal'], rel=.05)
    assert s['se_non_normal'] == pytest.approx(s['se_iid_normal'], rel=.05)
    assert s['se_iid_normal'] == pytest.approx(np.sqrt(252 / 20000), rel=.01)


def test_psr_is_one_half_at_the_benchmark():
    assert sig.probabilistic_sharpe(.05, .05, 500, 0., 3.) == pytest.approx(.5)


def test_expected_maximum_sharpe_rises_with_trials():
    r = np.random.default_rng(2).normal(.0004, .01, 2000)
    few = sig.deflated_sharpe(r, [.5, .7], 252)
    many = sig.deflated_sharpe(r, [.5, .7] * 50, 252)
    assert many['expected_max_sharpe'] > few['expected_max_sharpe']
    assert many['deflated_sharpe'] < few['deflated_sharpe']


def test_sharpe_difference_gradient_and_null():
    m = np.array([.001, .0005, .0002, .0003])
    _, grad = sig._sharpe_difference(m)
    h = 1e-9
    numeric = [(sig._sharpe_difference(m + h * e)[0] - sig._sharpe_difference(m - h * e)[0]) / (2 * h)
               for e in np.eye(4)]
    np.testing.assert_allclose(grad, numeric, rtol=1e-5)
    rng = np.random.default_rng(3)
    a = rng.normal(.0005, .01, 1000)
    b = a + rng.normal(0, .002, 1000)
    t = sig.sharpe_difference_test(a, b, 5, 252, 10, 200, 0)
    assert 0 < t['p_bootstrap'] <= 1 and 0 < t['p_hac'] <= 1


def test_adjusted_betas_shrink_toward_the_prior():
    out = sig.adjusted_betas(.4, .2, .67, 1., .5)
    assert out['blume'] == pytest.approx(.67 * .4 + .33)
    assert .4 < out['vasicek'] < 1 and out['vasicek_weight_on_raw'] == pytest.approx(.25 / .29)


def test_stationary_bootstrap_blocks_have_the_requested_mean_length():
    idx = sig.stationary_bootstrap_indices(1000, 20, 50, np.random.default_rng(4))
    assert idx.min() >= 0 and idx.max() < 1000
    breaks = (np.diff(idx, axis=1) % 1000 != 1).mean()
    assert breaks == pytest.approx(1 / 20, rel=.15)


def test_overlay_episodes():
    values = pd.DataFrame({'a': [100, 100, 110, 121], 'b': [100, 90, 90, 99]},
                          index=pd.bdate_range('2026-01-05', periods=4))
    days = values.index
    rows = sig.overlay_episodes(values, 'a', 'b', [(days[0], days[2]), (days[2], None)])
    assert rows[0]['gap'] == pytest.approx(.1 - -.1)
    assert rows[1]['risk_on_again'] is None and rows[1]['gap'] == pytest.approx(.1 - .1)
