"""Estimation error for the backtest: Sharpe standard errors, PSR and deflated Sharpe, Newey-West
CAPM and Fama-French alphas, adjusted betas, Ledoit-Wolf Sharpe tests, bootstrap intervals and the
overlay's return in each risk-off spell.

Run from the repository root:
    python strategy/backtesting/significance.py --config strategy/backtesting/significance.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "strategy"))

from shared import significance as sig

SCHEMA = {
    'nav_file': None, 'strategy': None, 'no_overlay': None, 'benchmark': None, 'risk_off_file': None,
    'factors_file': None, 'factors': None, 'periods_per_year': None, 'hac_lags': None,
    'psr_benchmark_sharpe': None, 'blume_raw_weight': None, 'vasicek_prior_mean': None, 'vasicek_prior_sd': None,
    'windows': None,
    'bootstrap': {'draws': None, 'mean_block': None, 'sharpe_test_block': None, 'confidence': None, 'seed': None},
    'deflated_sharpe': {'window': None, 'nav_sources': None,
                        'table_trials': {'file': None, 'case_column': None, 'sharpe_column': None, 'cases': None}},
    'output_dir': None,
}
SOURCE_KEYS = {'file', 'format', 'exclude'}
WINDOW_KEYS = {'start', 'end'}


def check(have, want, label):
    if not isinstance(have, dict):
        raise ValueError(f'{label} must be a mapping')
    missing, unknown = set(want) - set(have), set(have) - set(want)
    if missing or unknown:
        raise ValueError(f'{label}: missing keys={sorted(missing)}, unknown keys={sorted(unknown)}')
    for key, sub in want.items():
        if isinstance(sub, dict):
            check(have[key], sub, f'{label}.{key}')


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    check(cfg, SCHEMA, 'config')
    for name, window in cfg['windows'].items():
        check(window, dict.fromkeys(WINDOW_KEYS), f'windows.{name}')
    for i, source in enumerate(cfg['deflated_sharpe']['nav_sources']):
        check(source, dict.fromkeys(SOURCE_KEYS), f'deflated_sharpe.nav_sources[{i}]')
        if source['format'] not in ('qc_json', 'csv'):
            raise ValueError(f'nav_sources[{i}].format must be qc_json or csv')
    if cfg['deflated_sharpe']['window'] not in cfg['windows']:
        raise ValueError('deflated_sharpe.window must name one of windows')
    print(f'CONFIG SOURCE: {Path(path).resolve()}\n{yaml.safe_dump(cfg, sort_keys=False)}', flush=True)
    return cfg


def read_nav(path, fmt):
    if fmt == 'csv':
        return pd.read_csv(ROOT / path, index_col=0, parse_dates=True)
    series = json.loads((ROOT / path).read_text())['charts']['Ablation NAV']['series']
    return pd.DataFrame({name: pd.Series([p[1] for p in s['values']],
                                         index=pd.to_datetime([p[0] for p in s['values']], unit='s').normalize())
                         for name, s in series.items()})


def excess_returns(nav, rf):
    r = nav.pct_change(fill_method=None).iloc[1:]
    daily_rf = rf.reindex(r.index)
    if daily_rf.isna().any():
        raise ValueError(f'risk-free rate missing on {daily_rf[daily_rf.isna()].index[0].date()}')
    if r.isna().any().any():
        raise ValueError('NAV has missing values inside the window')
    return r.sub(daily_rf, axis=0)


def trial_sharpes(cfg, rf):
    d = cfg['deflated_sharpe']
    window = cfg['windows'][d['window']]
    kept, rows = [], []
    for source in d['nav_sources']:
        nav = read_nav(source['file'], source['format']).loc[window['start']:window['end']]
        for name in nav.columns.drop(source['exclude']):
            r = excess_returns(nav[name], rf)
            twin = next((k for k, v in kept if len(v) == len(r) and np.allclose(v.values, r.values, atol=1e-12)), None)
            if twin is None:
                kept.append((name, r))
            rows.append({'trial': name, 'source': source['file'], 'duplicate_of': twin,
                         'sharpe': float(r.mean() / r.std() * np.sqrt(cfg['periods_per_year']))})
    table = pd.read_csv(ROOT / d['table_trials']['file']).drop_duplicates(d['table_trials']['case_column'])
    table = table.set_index(d['table_trials']['case_column'])
    missing = set(d['table_trials']['cases']) - set(table.index)
    if missing:
        raise ValueError(f'table_trials cases not in {d["table_trials"]["file"]}: {sorted(missing)}')
    for case in d['table_trials']['cases']:
        rows.append({'trial': case, 'source': d['table_trials']['file'], 'duplicate_of': None,
                     'sharpe': float(table.loc[case, d['table_trials']['sharpe_column']])})
    return pd.DataFrame(rows)


def analyze(cfg):
    p, lags, boot = cfg['periods_per_year'], cfg['hac_lags'], cfg['bootstrap']
    factors = pd.read_csv(ROOT / cfg['factors_file'], index_col='date', parse_dates=True) / 100
    nav = read_nav(cfg['nav_file'], 'qc_json')[[cfg['strategy'], cfg['no_overlay'], cfg['benchmark']]]
    names = {cfg['strategy']: 'strategy', cfg['no_overlay']: 'no_overlay', cfg['benchmark']: 'spy'}
    rows, tests, out = [], [], {'windows': {}}
    for label, window in cfg['windows'].items():
        ex = excess_returns(nav.loc[window['start']:window['end']], factors['RF']).rename(columns=names)
        f = factors.loc[ex.index, cfg['factors']]
        result = {'start': window['start'], 'end': window['end']}
        for col in ['strategy', 'no_overlay', 'spy']:
            one = {'sharpe': sig.sharpe_stats(ex[col], lags, p, cfg['psr_benchmark_sharpe'])}
            if col != 'spy':
                capm = sig.hac_regression(ex[col], ex[['spy']], lags, p)
                b = capm['loadings']['spy']
                one.update(capm=capm, fama_french=sig.hac_regression(ex[col], f, lags, p),
                           adjusted_beta=sig.adjusted_betas(b['coef'], b['se'], cfg['blume_raw_weight'],
                                                            cfg['vasicek_prior_mean'], cfg['vasicek_prior_sd']),
                           bootstrap=sig.bootstrap_intervals(ex[col], ex.spy, p, boot['mean_block'], boot['draws'],
                                                             boot['confidence'], boot['seed']))
            result[col] = one
            s = one['sharpe']
            flat = {'window': label, 'series': col, 'days': s['observations'], 'sharpe': s['sharpe'],
                    'sharpe_se_iid': s['se_iid_normal'], 'sharpe_se_non_normal': s['se_non_normal'],
                    'sharpe_se_hac': s['se_hac'], 'psr_vs_0': s['psr']}
            if col != 'spy':
                c, ff, ab, bs = one['capm'], one['fama_french'], one['adjusted_beta'], one['bootstrap']
                flat.update(capm_alpha=c['alpha_annual'], capm_alpha_t=c['alpha_t'],
                            beta=c['loadings']['spy']['coef'], beta_t=c['loadings']['spy']['t'],
                            beta_blume=ab['blume'], beta_vasicek=ab['vasicek'],
                            ff6_alpha=ff['alpha_annual'], ff6_alpha_t=ff['alpha_t'], ff6_r_squared=ff['r_squared'],
                            sharpe_ci_low=bs['sharpe'][0], sharpe_ci_high=bs['sharpe'][1],
                            alpha_ci_low=bs['alpha_annual'][0], alpha_ci_high=bs['alpha_annual'][1])
            rows.append(flat)
        for a, b in [('strategy', 'spy'), ('strategy', 'no_overlay'), ('no_overlay', 'spy')]:
            t = sig.sharpe_difference_test(ex[a], ex[b], lags, p, boot['sharpe_test_block'], boot['draws'], boot['seed'])
            tests.append({'window': label, 'comparison': f'{a} - {b}', **t})
        result['overlay_gap'] = sig.paired_difference(ex.strategy, ex.no_overlay, lags, p)
        out['windows'][label] = result

    spells = pd.read_csv(ROOT / cfg['risk_off_file'])
    episodes = sig.overlay_episodes(nav.rename(columns=names), 'strategy', 'no_overlay',
                                    list(zip(spells.risk_off_from, spells.risk_on_again)))
    six = cfg['windows']['six_year']
    for e in episodes:
        e['in_six_year_window'] = six['start'] <= e['risk_off_from'] <= six['end']

    trials = trial_sharpes(cfg, factors['RF'])
    distinct = trials[trials.duplicate_of.isna()]
    window = cfg['windows'][cfg['deflated_sharpe']['window']]
    strategy = excess_returns(nav[cfg['strategy']].loc[window['start']:window['end']], factors['RF'])
    out['deflated_sharpe'] = {'window': cfg['deflated_sharpe']['window'],
                              **sig.deflated_sharpe(strategy, distinct.sharpe, p)}
    out.update(sharpe_tests=tests, overlay_episodes=episodes, config=cfg)
    return out, pd.DataFrame(rows), pd.DataFrame(tests), pd.DataFrame(episodes), trials


def main(config):
    cfg = load_config(config)
    out, table, tests, episodes, trials = analyze(cfg)
    folder = ROOT / cfg['output_dir']
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'significance.json').write_text(json.dumps(out, indent=2) + '\n')
    table.to_csv(folder / 'statistics.csv', index=False, float_format='%.6g')
    tests.to_csv(folder / 'sharpe_tests.csv', index=False, float_format='%.6g')
    episodes.to_csv(folder / 'overlay_episodes.csv', index=False, float_format='%.6g')
    trials.to_csv(folder / 'trials.csv', index=False, float_format='%.6g')
    pd.set_option('display.width', 200)
    print(table.round(3).to_string(index=False))
    print(tests[['window', 'comparison', 'sharpe_difference', 'se_hac', 'p_hac', 'p_bootstrap']].round(3).to_string(index=False))
    print(episodes.round(4).to_string(index=False))
    print(json.dumps(out['deflated_sharpe'], indent=2))
    for label, w in out['windows'].items():
        print(label, 'overlay gap', json.dumps({k: round(v, 4) for k, v in w['overlay_gap'].items()}))
    print('WROTE', cfg['output_dir'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--config', required=True)
    main(ap.parse_args().config)
