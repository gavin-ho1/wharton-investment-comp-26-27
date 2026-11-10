"""Wealth accounting: exact arithmetic on deterministic, hand-computable cases."""
import numpy as np
import pytest

from portfolio_mc.simulation.accounting import (AccountingSpec, max_drawdown, required_annual_return,
                                                run_accounting)


def spec(w, T=24, contrib=None, tc=0.0, fee=0.0, cash=1.0, alloc="target_weights", V0=300_000.0):
    c = np.zeros(T + 1)
    for m, a in (contrib or {}).items():
        c[m] = a
    return AccountingSpec(np.asarray(w, float), V0, c, cash, tc, fee, alloc, True)


def test_zero_volatility_deterministic_and_contribution_timing():
    """1%/month on every asset, no volatility: wealth is analytic. The month-12 contribution
    arrives after month 12's return and earns returns from month 13 on."""
    T = 72
    G = np.full((3, T, 2), 1.01)
    s = spec([0.6, 0.4, 0.0], T=T, contrib={12: 150_000})
    for pol in ("buy_and_hold", "monthly", "quarterly", "annual"):
        r = run_accounting(G, s, pol)
        assert np.allclose(r.wealth[:, -1], 300_000 * 1.01 ** 72 + 150_000 * 1.01 ** 60, rtol=1e-12)
        assert np.allclose(r.wealth[:, 12], 300_000 * 1.01 ** 12 + 150_000)
        assert np.allclose(r.wealth[:, 11], 300_000 * 1.01 ** 11)
        assert np.allclose(r.twr, 0.01)              # contribution excluded from the TWR
        assert np.allclose(max_drawdown(r.twr), 0.0)


def test_buy_and_hold_lets_weights_drift():
    G = np.ones((1, 2, 2))
    G[0, 0, 0] = 2.0                                  # A doubles in month 1
    G[0, 1, 0] = 0.5                                  # then halves
    r = run_accounting(G, spec([0.5, 0.5, 0.0], T=2), "buy_and_hold")
    assert r.wealth[0, 1] == pytest.approx(450_000.0)
    assert r.wealth[0, 2] == pytest.approx(300_000.0)  # 300k in A halves to 150k, B 150k


def test_monthly_rebalancing_trades_back_to_targets():
    G = np.ones((1, 2, 2))
    G[0, 0, 0], G[0, 1, 0] = 2.0, 0.5
    r = run_accounting(G, spec([0.5, 0.5, 0.0], T=2), "monthly")
    assert r.wealth[0, 2] == pytest.approx(337_500.0)  # rebalanced 225k/225k, then 112.5k + 225k


def test_equivalent_representations_give_identical_results():
    """Annual rebalancing with T < 12 never trades, so it must equal buy-and-hold exactly."""
    G = np.random.default_rng(0).lognormal(0.0, 0.05, (200, 11, 3))
    s = spec([0.3, 0.3, 0.3, 0.1], T=11)
    assert np.allclose(run_accounting(G, s, "annual").wealth, run_accounting(G, s, "buy_and_hold").wealth)


def test_rebalancing_costs_self_financing():
    G = np.ones((1, 2, 2))
    G[0, 0, 0] = 2.0
    tc = 0.001
    r = run_accounting(G, spec([0.5, 0.5, 0.0], T=2, tc=tc), "monthly")
    inv = 300_000 / (1 + tc)
    V, H, w = inv * 1.5, np.array([inv, inv * 0.5, 0.0]), np.array([0.5, 0.5, 0.0])
    Vp = V
    for _ in range(100):
        Vp = V - tc * np.abs(w * Vp - H).sum()
    assert r.wealth[0, 1] == pytest.approx(Vp, rel=1e-10)
    assert r.costs[0] == pytest.approx(300_000 - inv + V - Vp, rel=1e-8)


def test_cash_and_fee():
    r = run_accounting(np.ones((1, 12, 1)), spec([0.0, 1.0], T=12, cash=1.003, fee=0.001), "annual")
    assert r.wealth[0, -1] == pytest.approx(300_000 * (1.003 * 0.999) ** 12)


def test_invalid_weights_rejected():
    with pytest.raises(ValueError):
        run_accounting(np.ones((1, 2, 2)), spec([0.7, 0.4, 0.0], T=2), "annual")


def test_required_return_reference():
    c = np.zeros(73)
    c[12] = 150_000
    r = required_annual_return(300_000, c, 900_000)
    g = (1 + r) ** (1 / 12)
    assert 300_000 * g ** 72 + 150_000 * g ** 60 == pytest.approx(900_000)
    assert 0.12 < r < 0.14


def test_drawdown_uses_time_weighted_index():
    assert max_drawdown(np.array([[-0.3, 0.0, 0.1]]))[0] == pytest.approx(0.3)
