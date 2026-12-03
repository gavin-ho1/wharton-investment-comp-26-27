"""Offline gold-parking estimate: replay saved raw-geometry decisions with GLD as the
parked asset.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_sizing import read_diagnostics

KEYS = {'results_file', 'insights_file', 'gold_file', 'gold_date_column', 'gold_price_column', 'control_series',
        'bil_series', 'cash_series', 'benchmark_series', 'benchmark_file', 'benchmark_date_column',
        'benchmark_price_column', 'retention', 'cash_buffer', 'annual_decision_dates', 'output_results_file'}


def nav(results, name):
    points = results['charts']['Ablation NAV']['series'][name]['values']
    dates = pd.to_datetime([p[0] for p in points], unit='s', utc=True).normalize().tz_localize(None)
    s = pd.Series([float(p[1]) for p in points], index=dates)
    if s.index.duplicated().any() or not s.index.is_monotonic_increasing:raise ValueError('Bad NAV dates: ' + name)
    return s


def rebuild(control, parked, scale_on, buffer, executions):
    """Segment-wise replay; at each execution date every book resets to its target weights."""
    out = pd.Series(index=control.index, dtype=float)
    out.iloc[0] = control.iloc[0]
    bounds = [control.index[0]] + [d for d in executions if d > control.index[0]] + [control.index[-1]]
    for start, end, scale in zip(bounds[:-1], bounds[1:], [scale_on[d] for d in bounds[:-1]]):
        c = control.loc[start:end]
        basket = (c - buffer * c.iloc[0]) / ((1 - buffer) * c.iloc[0])  # control basket growth incl. dividends
        p = parked.loc[start:end] / parked.loc[start]
        invest = 1 - buffer
        out.loc[start:end] = out.loc[start] * (invest * scale * basket + invest * (1 - scale) * p + buffer)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__);ap.add_argument('--config', type=Path, required=True)
    path = ap.parse_args().config;cfg = json.loads(path.read_text())
    if set(cfg) != KEYS:raise ValueError('CONFIG missing=' + str(sorted(KEYS - set(cfg))) + ' unknown=' + str(sorted(set(cfg) - KEYS)))
    print('CONFIG SOURCE: ' + str(path.resolve()));print(json.dumps(cfg, indent=2, sort_keys=True))
    results = json.loads(Path(cfg['results_file']).read_text())
    control, bil, cash = [nav(results, cfg[k]) for k in ['control_series', 'bil_series', 'cash_series']]
    if not (control.index.equals(bil.index) and control.index.equals(cash.index)):raise ValueError('NAV calendars differ')
    days = control.index
    gold = pd.read_csv(cfg['gold_file'], parse_dates=[cfg['gold_date_column']]).set_index(cfg['gold_date_column'])[cfg['gold_price_column']]
    gold = gold.reindex(days)
    if gold.isna().any():raise ValueError('GLD price missing on NAV dates: ' + str(list(gold.index[gold.isna()][:5])))
    spy = pd.read_csv(cfg['benchmark_file'], parse_dates=[cfg['benchmark_date_column']]).set_index(cfg['benchmark_date_column'])[cfg['benchmark_price_column']]
    spy = spy.reindex(days)
    if spy.isna().any():raise ValueError('Benchmark price missing on NAV dates: ' + str(list(spy.index[spy.isna()][:5])))

    diag = read_diagnostics(json.loads(Path(cfg['insights_file']).read_text()), 'raw_geometry_reviews_v1')
    next_session = lambda d: days[days.searchsorted(pd.Timestamp(d), side='right')]
    events = {}  # execution date -> scale in force after it
    scale = 1.
    for r in sorted(diag['reviews'], key=lambda r: r['decision_date']):
        if r['scale'] not in (1., cfg['retention']):raise ValueError('Unexpected scale ' + str(r['scale']))
        if r['scale'] != scale or r['decision_date'] in cfg['annual_decision_dates']:
            if pd.Timestamp(r['decision_date']) < days[-1]:events[next_session(r['decision_date'])] = r['scale']
        scale = r['scale']
    for d in cfg['annual_decision_dates']:
        if pd.Timestamp(d) < days[-1] and next_session(d) not in events:raise ValueError('Annual date without review: ' + d)
    executions = sorted(events)
    scale_on = {days[0]: 1.};running = 1.
    for d in days:
        if d in events:running = events[d]
        scale_on[d] = running
    print('EXECUTIONS:', [(str(d.date()), events[d]) for d in executions])

    zero = pd.Series(1., index=days)
    check = rebuild(control, zero, scale_on, cfg['cash_buffer'], executions)
    err = (check / cash - 1)
    print('VALIDATION rebuilt raw_cash_35 vs QC: final %.3f%%, max abs %.3f%%' % (100 * err.iloc[-1], 100 * err.abs().max()))
    gld = cash * rebuild(control, gold, scale_on, cfg['cash_buffer'], executions) / check
    # 50/50: in each segment, growth is the average of the actual BIL book's and the gold book's growth.
    mix = pd.Series(index=days, dtype=float);mix.iloc[0] = bil.iloc[0]
    bounds = [days[0]] + [d for d in executions if d > days[0]] + [days[-1]]
    for s, e in zip(bounds[:-1], bounds[1:]):
        mix.loc[s:e] = mix.loc[s] * 0.5 * (bil.loc[s:e] / bil.loc[s] + gld.loc[s:e] / gld.loc[s])
    series = {'raw_gld_35_est': gld, 'raw_bilgld_35_est': mix, 'raw_cash_35_rebuilt_check': check}
    for k in ['bil_series', 'cash_series', 'control_series']:
        series[cfg[k]] = nav(results, cfg[k])
    series[cfg['benchmark_series']] = control.iloc[0] * spy / spy.iloc[0]  # adjusted closes, dividends reinvested
    to_points = lambda s: [[int(pd.Timestamp(d).tz_localize('UTC').timestamp()), float(v)] for d, v in s.items()]
    out = {'state': {'Status': 'OFFLINE ESTIMATE from ' + Path(cfg['results_file']).name + ' + Yahoo GLD/SPY closes; not a QC run'},
           'validation': {'raw_cash_35_final_error': float(err.iloc[-1]), 'raw_cash_35_max_abs_error': float(err.abs().max())},
           'executions': [[str(d.date()), events[d]] for d in executions],
           'charts': {'Ablation NAV': {'series': {k: {'values': to_points(v)} for k, v in series.items()}}}}
    Path(cfg['output_results_file']).write_text(json.dumps(out) + '\n')
    print('WROTE', cfg['output_results_file'])


if __name__ == '__main__':main()
