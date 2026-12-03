"""Leakage/accounting regression tests. All data here are artificial, not strategy evidence."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from backtesting.config import load
from backtesting.data import Data
from backtesting.selection import features, select, screen_failures
from backtesting.accounting import Account
from backtesting.run import run


ROOT = Path(__file__).resolve().parents[1]


def bind(path):
    manifest = {'schema_version': 1, 'source': 'ARTIFICIAL TEST FIXTURE; NOT HISTORICAL MARKET DATA',
                'retrieved_at': '2020-01-01T00:00:00Z',
                'coverage': {'includes_delisted': True, 'fundamentals_as_reported': True,
                             'normalized_earnings_definition': 'Synthetic normalized earnings equal synthetic income',
                             'total_return_indices_include_delistings': True, 'historical_security_classifications': True},
                'files': {key: hashlib.sha256((path / (key + '.csv')).read_bytes()).hexdigest()
                          for key in ['security_history', 'fundamentals', 'prices', 'benchmark', 'risk_free']}}
    (path / 'manifest.json').write_text(json.dumps(manifest))


@pytest.fixture
def inputs(tmp_path):
    days = pd.bdate_range('2009-01-01', '2019-11-08')
    rng = np.random.default_rng(11)
    market = rng.normal(.0002, .009, len(days))
    benchmark = 100 * np.exp(np.cumsum(market))
    pd.DataFrame({'date': days, 'open_tri': benchmark, 'close_tri': benchmark}).to_csv(tmp_path / 'benchmark.csv', index=False)
    pd.DataFrame({'date': days, 'available_at': [x.isoformat() + 'T12:00:00Z' if 'T' not in x.isoformat() else x.strftime('%Y-%m-%dT12:00:00Z') for x in days],
                  'annual_rate': .02}).to_csv(tmp_path / 'risk_free.csv', index=False)
    meta, prices, financials = [], [], []
    for i in range(6):
        sid = 'S' + str(i)
        meta.append(dict(security_id=sid, company_id='C' + str(i), ticker=sid, effective_date='2009-01-01',
                         available_at='2008-12-31T00:00:00Z', listed=True,
                         sector='Information Technology' if i % 2 else 'Health Care', exchange='NYSE', security_type='common_stock'))
        daily = .9 * market + rng.normal(.0001 + .00001 * i, .008 + i * .001, len(days))
        tri = 100 * np.exp(np.cumsum(daily))
        prices.append(pd.DataFrame({'date': days, 'security_id': sid, 'open': tri, 'close': tri,
                     'open_tri': tri, 'close_tri': tri, 'market_cap_usd': 1e10,
                     'split_factor': 1.0, 'tradable': True, 'terminal': False}))
        periods = [(pd.Timestamp(f'{year}-12-31'), 'annual') for year in range(2008, 2020)]
        periods += [(p.end_time.normalize(), 'quarterly') for p in pd.period_range('2008Q1', '2019Q4', freq='Q')]
        for end, kind in periods:
            factor = 1.1 ** (end.year - 2010)
            flow = (1 if kind == 'quarterly' else 4) * factor
            row = dict(security_id=sid, period_end=end, period_type=kind,
                       available_at=(end + pd.Timedelta(days=45)).strftime('%Y-%m-%dT12:00:00Z'),
                       source_id=f'{sid}-{kind}-{end.date()}', eps_basis_date=end,
                       revenue=1e9 * flow, net_income=1e8 * flow * (1 + i * .03),
                       normalized_net_income=1e8 * flow * (1 + i * .03), diluted_eps=flow * (1 + i * .02),
                       gross_profit=4e8 * flow, operating_cash_flow=1.6e8 * flow,
                       capital_expenditures=-5e7 * flow, assets=3e9, equity=1.2e9,
                       total_debt=1e9, cash=3e8, short_term_investments=1e8,
                       current_assets=1e9, inventory=1e8, current_liabilities=8e8,
                       tangible_book=1e9, ebitda=2e8 * flow)
            financials.append(row)
    pd.DataFrame(meta).to_csv(tmp_path / 'security_history.csv', index=False)
    pd.concat(prices).to_csv(tmp_path / 'prices.csv', index=False)
    pd.DataFrame(financials).to_csv(tmp_path / 'fundamentals.csv', index=False)
    bind(tmp_path)
    c = yaml.safe_load((ROOT / 'backtesting/config.yaml').read_text())
    c['inputs'] = {name: str(tmp_path / (name + '.csv')) for name in ['security_history', 'fundamentals', 'prices', 'benchmark', 'risk_free']}
    c['inputs']['manifest'] = str(tmp_path / 'manifest.json')
    c['output_dir'] = str(tmp_path / 'output')
    c['decision_dates'], c['end_date'] = ['2018-10-31', '2019-10-31'], '2019-11-08'
    c['ranking']['top_n'] = 4
    c['allocation'].update(sector_script=str(ROOT / 'sector-allocation/sector_allocation.py'),
        holding_script=str(ROOT / 'asset-allocation/bayes_stein.py'),
        sector_lookback_years=2, holding_lookback_years=1, min_observations=100,
        sector_cap=.60, holding_cap=.40, sector_paths=100, sector_chunk=100,
        correlation_iterations=2, correlation_paths=100, bates_paths=30, bates_years=1)
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(c))
    return tmp_path, path


def test_full_native_pipeline(inputs):
    path, config = inputs
    result = run(load(config))
    assert set(result) == {'ep_joint', 'selected_equal_weight', 'SPY'}
    manifest = json.loads((path / 'output/manifest.json').read_text())
    assert manifest['status'] == 'complete'
    formations = pd.read_csv(path / 'output/formations.csv')
    assert list(formations.execution_date) == ['2018-11-01', '2019-11-01']
    assert len(formations) == 2 and (formations.selected == 4).all()
    assert (formations.max_weight <= .4 + 1e-9).all()
    with pytest.raises(ValueError, match='not empty'):
        run(load(config))


def test_future_releases_and_prices_do_not_change_selection(inputs):
    path, config = inputs
    cfg = load(config)
    date = pd.Timestamp('2018-10-31')
    from backtesting.allocation import allocate
    data = Data(cfg)
    before = select(data, date)[0]
    before_dir = path / 'before'
    before_dir.mkdir()
    before_weights, _ = allocate(data, before, date, before_dir)
    f = pd.read_csv(path / 'fundamentals.csv')
    revised = f.iloc[[0]].copy()
    revised['available_at'] = '2020-01-01T00:00:00Z'
    revised['normalized_net_income'] = 1e30
    pd.concat([f, revised]).to_csv(path / 'fundamentals.csv', index=False)
    p = pd.read_csv(path / 'prices.csv')
    p.loc[p.date > '2018-10-31', ['open_tri', 'close_tri']] *= 1e6
    p.to_csv(path / 'prices.csv', index=False)
    bind(path)
    after_data = Data(cfg)
    after = select(after_data, date)[0]
    pd.testing.assert_frame_equal(before, after)
    after_dir = path / 'after'
    after_dir.mkdir()
    after_weights, _ = allocate(after_data, after, date, after_dir)
    pd.testing.assert_series_equal(before_weights, after_weights)


def test_filing_lag_and_same_day_after_cutoff(inputs):
    path, config = inputs
    cfg = load(config)
    data = Data(cfg)
    date = pd.Timestamp('2018-10-31')
    old = features(data, 'S0', date)
    f = pd.read_csv(path / 'fundamentals.csv')
    row = f[(f.security_id == 'S0') & (f.period_type == 'quarterly') & (f.period_end <= '2018-06-30')].tail(1).copy()
    row['available_at'] = '2018-10-31T23:00:00Z'
    row['normalized_net_income'] = 1e20
    pd.concat([f, row]).to_csv(path / 'fundamentals.csv', index=False)
    bind(path)
    assert features(Data(cfg), 'S0', date)['normalized_pe'] == old['normalized_pe']


def test_historical_membership_uses_event_dates(inputs):
    path, config = inputs
    m = pd.read_csv(path / 'security_history.csv')
    end = m.iloc[[0]].copy()
    end['effective_date'], end['available_at'], end['listed'] = '2019-01-01', '2019-01-01T00:00:00Z', False
    pd.concat([m, end]).to_csv(path / 'security_history.csv', index=False)
    bind(path)
    data = Data(load(config))
    assert 'S0' in data.universe(pd.Timestamp('2018-10-31')).index
    assert 'S0' not in data.universe(pd.Timestamp('2019-10-31')).index


def test_delisting_loss_is_preserved():
    a = Account(1000, 0)
    rows = pd.DataFrame({'open_tri': [1.0], 'close_tri': [1.0], 'tradable': [True], 'terminal': [False]}, index=['dead'])
    a.rebalance(pd.Series({'dead': 1.0}), rows, 'day1')
    rows.loc['dead', ['close_tri', 'terminal', 'tradable']] = [0.0, True, False]
    a.settle(rows)
    assert a.cash == 0 and a.units == {} and a.value(rows, 'close_tri') == 0


def test_open_execution_costs_and_drift():
    a = Account(1000, 100)
    rows = pd.DataFrame({'open_tri': [2.0, 1.0], 'close_tri': [2.0, 1.0], 'tradable': [True, True], 'terminal': [False, False]}, index=['a', 'b'])
    a.rebalance(pd.Series({'a': .5, 'b': .5}), rows, 'next_open')
    assert a.value(rows, 'close_tri') == pytest.approx(1000 / 1.01)
    rows.loc['a', 'close_tri'] = 4.0
    assert a.units['a'] * rows.loc['a', 'close_tri'] / a.value(rows, 'close_tri') == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match='Missing held-security'):
        a.value(rows.drop('a'), 'close_tri')


@pytest.mark.parametrize('field,value', [('quick_ratio', .5), ('quick_ratio', 2.0), ('market_cap_usd', 5e9), ('normalized_pe', 100.0)])
def test_screen_boundaries_are_strict(inputs, field, value):
    _, config = inputs
    data = Data(load(config))
    v = features(data, 'S0', pd.Timestamp('2018-10-31'))
    assert not screen_failures(v, data.cfg['screen'])
    v[field] = value
    assert screen_failures(v, data.cfg['screen'])


@pytest.mark.parametrize('kind', ['missing', 'unknown', 'duplicate'])
def test_config_fails_loudly(inputs, kind):
    _, config = inputs
    text = config.read_text()
    if kind == 'duplicate':
        config.write_text(text + '\nscope: systematic_stocks_only\n')
    else:
        c = yaml.safe_load(text)
        if kind == 'missing':
            del c['screen']['quick_ratio_max']
        else:
            c['screen']['quick_rato_max'] = 2
        config.write_text(yaml.safe_dump(c))
    with pytest.raises(ValueError, match='keys|Duplicate'):
        load(config)


def test_input_hash_tampering_fails(inputs):
    path, config = inputs
    with (path / 'prices.csv').open('a') as f:
        f.write('\n')
    with pytest.raises(ValueError, match='hash mismatch'):
        Data(load(config))


def test_missing_normalized_earnings_never_falls_back(inputs):
    path, config = inputs
    f = pd.read_csv(path / 'fundamentals.csv')
    f.loc[(f.security_id == 'S0') & (f.period_type == 'quarterly'), 'normalized_net_income'] = np.nan
    f.to_csv(path / 'fundamentals.csv', index=False)
    bind(path)
    with pytest.raises(ValueError, match='normalized earnings'):
        features(Data(load(config)), 'S0', pd.Timestamp('2018-10-31'))


def test_actual_split_adjusts_eps_without_momentum_jump(inputs):
    path, config = inputs
    cfg = load(config)
    date = pd.Timestamp('2018-10-31')
    original = features(Data(cfg), 'S0', date)
    # Two-for-one split in 2017. Post-split statements halve EPS; TRI is unaffected.
    f = pd.read_csv(path / 'fundamentals.csv')
    f.loc[(f.security_id == 'S0') & (f.eps_basis_date >= '2017-01-03'), 'diluted_eps'] /= 2
    f.to_csv(path / 'fundamentals.csv', index=False)
    p = pd.read_csv(path / 'prices.csv')
    p.loc[(p.security_id == 'S0') & (p.date == '2017-01-03'), 'split_factor'] = 2
    p.to_csv(path / 'prices.csv', index=False)
    bind(path)
    result = features(Data(cfg), 'S0', date)
    assert result['eps_cagr'] == pytest.approx(original['eps_cagr'])
    assert result['momentum'] == original['momentum']


def test_suspended_trade_does_not_get_a_fictitious_fill():
    rows = pd.DataFrame({'open_tri': [1.0], 'close_tri': [1.0], 'tradable': [False], 'terminal': [False]}, index=['halt'])
    with pytest.raises(ValueError, match='cannot execute'):
        Account(1000, 0).rebalance(pd.Series({'halt': 1.0}), rows, 'next_open')
