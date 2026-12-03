from types import SimpleNamespace
from copy import deepcopy

import pytest

from backtesting.quantconnect.probe import coverage, field_status, validate_config
from backtesting.quantconnect.probe_config import CONFIG


class Field:
    def __init__(self, present, value):
        self.present, self.value = present, value

    def HasPeriodValue(self, period):
        return self.present

    def GetPeriodValue(self, period):
        if not self.present:
            raise AssertionError('Missing period must never be converted to zero')
        return self.value


def test_missing_period_is_not_zero():
    spec = {'path': 'income', 'period': 'TwelveMonths'}
    assert field_status(SimpleNamespace(income=Field(False, 0)), spec) == 'missing_period'
    assert field_status(SimpleNamespace(income=Field(True, 0)), spec) == 'available'


def test_missing_property_has_no_fallback():
    assert field_status(SimpleNamespace(reported=100), {'path': 'normalized', 'period': None}) == 'missing_property'


def test_no_raw_values_in_coverage_output():
    cfg = deepcopy(CONFIG)
    cfg['fields'] = {'market_cap': {'path': 'market', 'period': None}}
    cfg['required_fields'] = ['market_cap']
    total, counts = coverage([SimpleNamespace(market=123456789.0)], cfg)
    assert total == 1 and counts == {'market_cap': {'available': 1}}
    assert '123456789' not in str(counts)


@pytest.mark.parametrize('change', ['missing', 'unknown', 'period'])
def test_strict_config(change):
    cfg = deepcopy(CONFIG)
    if change == 'missing':
        del cfg['initial_cash']
    elif change == 'unknown':
        cfg['start_dat'] = cfg['start_date']
    else:
        cfg['fields']['market_cap']['period'] = 'guess'
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_committed_probe_config_loads():
    assert validate_config(CONFIG) is CONFIG
