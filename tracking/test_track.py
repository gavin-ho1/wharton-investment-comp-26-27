import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from tracking.track import ROOT, fill_latest, initial_state, is_month_change, load_config, run, sleeve_returns, step

CONFIG = 'tracking/config.yaml'


def test_month_change_marks_the_first_day_of_a_new_month():
    assert is_month_change(pd.Timestamp('2026-11-30'), pd.Timestamp('2026-12-01'))
    assert not is_month_change(pd.Timestamp('2026-12-01'), pd.Timestamp('2026-12-02'))


def test_sleeves_reweight_over_holdings_with_a_return():
    w = pd.DataFrame({'weight': [.2, .6, .2], 'sector': ['x', 'x', 'y']}, index=list('ABC'))
    r = pd.DataFrame({'A': [.01, .01], 'B': [.03, np.nan], 'C': [.02, .02]})
    out = sleeve_returns(r, w)
    np.testing.assert_allclose(out.x, [.025, .01])
    np.testing.assert_allclose(out.y, [.02, .02])


def test_config_rejects_missing_and_unknown_keys(tmp_path):
    cfg = yaml.safe_load(open(CONFIG))
    for bad in [{k: v for k, v in cfg.items() if k != 'retention'}, {**cfg, 'typo': 1}]:
        path = tmp_path / 'c.yaml'
        path.write_text(yaml.safe_dump(bad))
        with pytest.raises(ValueError):
            load_config(path)


def test_appending_days_matches_one_full_run(tmp_path):
    cfg = load_config(CONFIG)
    ledger = pd.read_csv(ROOT / cfg['returns_file'], index_col='date', parse_dates=['date'])

    def config(name, through):
        d = tmp_path / name
        d.mkdir()
        ledger.loc[:through].to_csv(d / 'returns.csv')
        return {**cfg, 'returns_file': str(d / 'returns.csv'), 'state_file': str(d / 'state.json'),
                'output_dir': str(d)}

    full = config('full', ledger.index[-1])
    run(full)
    part = config('part', pd.Timestamp('2026-11-25'))
    run(part)
    ledger.loc[ledger.index > pd.Timestamp('2026-11-25')].to_csv(part['returns_file'], mode='a', header=False)
    run(part)
    a = pd.read_csv(tmp_path / 'full' / 'daily_value.csv')
    b = pd.read_csv(tmp_path / 'part' / 'daily_value.csv')
    pd.testing.assert_frame_equal(a, b)


def test_holding_without_prices_becomes_cash_after_max_stale_days(tmp_path):
    cfg = load_config(CONFIG)
    weights = tmp_path / 'w.csv'
    pd.DataFrame({'ticker': ['A', 'B'], 'weight': [.5, .5], 'sector': ['x', 'y']}).to_csv(weights, index=False)
    days = pd.bdate_range('2026-12-01', periods=8)
    ledger = pd.DataFrame({'A': .01, 'B': np.nan, 'SPY': .0, 'BIL': .0, 'GLD': .0}, index=days)
    ledger.loc[days[0], 'B'] = .02
    cfg = {**cfg, 'weights_file': str(weights), 'purchase_date': str(days[0].date()), 'max_stale_days': 5}
    state = initial_state(cfg, ledger)
    start = copy.deepcopy(state['strategy'])
    for previous, day in zip(days[:-1], days[1:]):
        step(day, previous, ledger, state, cfg)
    assert 'B' not in state['strategy']['positions'] and state['delisted'] == ['B']
    assert state['events'][0]['date'] == str(days[6].date())
    assert state['strategy']['cash'] == pytest.approx(start['cash'] + start['positions']['B'])
    assert state['strategy']['positions']['A'] == pytest.approx(start['positions']['A'] * 1.01 ** 7)


def test_quotes_fill_the_latest_close_and_a_failed_quote_stays_missing():
    days = pd.to_datetime(['2026-12-08', '2026-12-09', '2026-12-10'])
    closes = pd.DataFrame({'SPY': [100., 101., np.nan], 'AAA': [10., 11., np.nan], 'BBB': [5., 5., np.nan]}, index=days)
    asked = []

    def quotes(tickers, day):
        asked.append((sorted(tickers), day))
        return pd.Series({'SPY': 99., 'AAA': 12.})  # BBB's quote failed

    filled = fill_latest(closes, '2026-12-10', quotes)
    assert asked == [(['AAA', 'BBB', 'SPY'], days[-1].date())]
    assert filled.loc[days[-1], 'SPY'] == 99. and filled.loc[days[-1], 'AAA'] == 12.
    assert np.isnan(filled.loc[days[-1], 'BBB'])
    pd.testing.assert_frame_equal(filled.iloc[:2], closes.iloc[:2], check_freq=False)
    missing_row = fill_latest(closes.iloc[:2], '2026-12-10', quotes)
    assert list(missing_row.index) == list(days) and missing_row.loc[days[-1], 'SPY'] == 99.
