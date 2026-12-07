import pytest
from scipy import stats
from config import CLOSURE_MIN_AUM_USD, MIN_AVERAGE_DAILY_VOLUME
from screener import liquidity_exclusion
from factor_engine import _t_pvalue


@pytest.mark.parametrize("aum,volume,excluded", [
    (100_000_000, 100_001, False),
    (99_999_999, 200_000, True),
    (100_000_000, 100_000, True),
    (float("nan"), 200_000, True),
    (100_000_000, float("nan"), True),
])
def test_report_liquidity_requirements(aum, volume, excluded):
    assert CLOSURE_MIN_AUM_USD == 100_000_000
    assert MIN_AVERAGE_DAILY_VOLUME == 100_000
    reason = liquidity_exclusion(aum, volume, CLOSURE_MIN_AUM_USD, MIN_AVERAGE_DAILY_VOLUME)
    assert (reason is not None) == excluded


def test_pvalue_errors_do_not_switch_statistical_method(monkeypatch):
    def broken(*args):
        raise RuntimeError("scipy evaluation failed")
    monkeypatch.setattr(stats.t, "sf", broken)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        _t_pvalue(2, 30)
