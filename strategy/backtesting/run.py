"""Offline annual stock selection -> EP -> joint Bayes–Stein -> realized-return replay."""
import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from .config import load
from .data import Data
from .selection import select
from .allocation import allocate
from .accounting import Account, statistics


def run(cfg):
    data = Data(cfg)
    out = Path(cfg['output_dir'])
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Output directory is not empty: {out}; use a fresh namespace, never overwrite evidence')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'resolved_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    dates = pd.DatetimeIndex(cfg['decision_dates'])
    end = pd.Timestamp(cfg['end_date'])
    if not set(dates) <= set(data.calendar) or end not in data.calendar:
        raise ValueError('Decision/end dates must be present in the supplied market calendar')
    calendar = data.calendar[(data.calendar >= dates[0]) & (data.calendar <= end)]
    accounts = {name: Account(cfg['accounting']['initial_capital'], cfg['accounting']['transaction_cost_bps'])
                for name in ['ep_joint', 'selected_equal_weight', 'SPY']}
    curves = {name: [] for name in accounts}
    pending, formations = {}, []
    previous = None
    try:
        for date in calendar:
            day = data.day_groups[date] if date in data.day_groups else pd.DataFrame(columns=data.prices.columns).set_index('security_id')
            bench = data.benchmark.loc[date]
            spy = pd.DataFrame([{'open_tri': bench.open_tri, 'close_tri': bench.close_tri,
                                 'tradable': True, 'terminal': False}], index=['__benchmark__'])
            cash_return = 0.0 if previous is None else (1 + data.rf(previous)) ** ((date - previous).days / 365.25) - 1
            for name, account in accounts.items():
                rows = spy if name == 'SPY' else day
                prior_wealth = cfg['accounting']['initial_capital'] if previous is None else curves[name][-1]['wealth']
                account.cash *= 1 + cash_return
                if name in pending:
                    account.rebalance(pending[name], rows, date)
                account.settle(rows)
                if date == end and cfg['accounting']['terminal_liquidation']:
                    account.liquidate(rows, date)
                wealth = account.value(rows, 'close_tri')
                day_return = wealth / prior_wealth - 1 if prior_wealth > 0 else 0.0
                if prior_wealth == 0 and wealth != 0:
                    raise RuntimeError('Unexpected recapitalization after total loss')
                curves[name].append({'date': date, 'wealth': wealth, 'return': day_return,
                                      'risk_free_return': cash_return, 'cash': account.cash,
                                      'positions': len(account.units)})
            pending = {}
            if date in dates:
                folder = out / date.date().isoformat()
                folder.mkdir()
                selected, scores, exclusions = select(data, date)
                selected.to_csv(folder / 'selected.csv')
                scores.to_csv(folder / 'rankings.csv')
                exclusions.to_csv(folder / 'exclusions.csv', index=False)
                weights, diagnostics = allocate(data, selected, date, folder)
                weights.to_csv(folder / 'target_weights.csv', header=['weight'])
                (folder / 'allocation_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
                pending = {'ep_joint': weights, 'selected_equal_weight': pd.Series(1 / len(selected), index=selected.index),
                           'SPY': pd.Series({'__benchmark__': 1.0})}
                next_day = calendar[calendar > date][0]
                formations.append({'decision_date': str(date.date()), 'execution_date': str(next_day.date()),
                                   'selected': len(selected), 'screen_passed_rankable': len(scores),
                                   'excluded': len(exclusions), 'max_weight': float(weights.max()),
                                   'effective_holdings': float(1 / (weights @ weights))})
                print(f'[formation] {date.date()} -> {next_day.date()}, {len(selected)} stocks', flush=True)
            previous = date
        stats = {}
        all_curves = []
        for name, observations in curves.items():
            curve = pd.DataFrame(observations).set_index('date')
            stats[name] = {**statistics(curve, cfg['accounting']['trading_days_per_year']),
                           'turnover_notional_over_opening_wealth': accounts[name].turnover,
                           'total_trading_costs': sum(x['cost'] for x in accounts[name].trades)}
            curve['candidate'] = name
            all_curves.append(curve)
            pd.DataFrame(accounts[name].trades).to_csv(out / f'trades_{name}.csv', index=False)
        daily = pd.concat(all_curves).reset_index()
        daily.to_csv(out / 'daily.csv', index=False)
        yearly = daily.assign(year=daily.date.dt.year).groupby(['candidate', 'year'])['return'].agg(lambda x: (1 + x).prod() - 1)
        yearly.to_csv(out / 'annual_returns.csv', header=['return'])
        pd.DataFrame(stats).T.to_csv(out / 'summary.csv', index_label='candidate')
        pd.DataFrame(formations).to_csv(out / 'formations.csv', index=False)
        sources = {str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in Path(__file__).parent.glob('*.py')}
        record = {'status': 'complete', 'scope': cfg['scope'], 'config': cfg, 'inputs_sha256': data.hashes,
                  'input_manifest': data.manifest, 'engine_sha256': sources,
                  'environment': {'python': platform.python_version(), 'packages': {name: version(name) for name in
                     ['numpy', 'pandas', 'scipy', 'arch', 'matplotlib', 'seaborn', 'PyYAML', 'threadpoolctl']}},
                  'limitations': ['Retrospective walk-forward evaluation; strategy design already saw this historical era.',
                                  'Systematic stocks only, fully invested; no ETF sleeve or discretionary historical stock choices.',
                                  'Fractional total-return units reinvest distributions; taxes, market impact, dividend payment-date lags and whole-share rounding are not modeled.',
                                  'Universe completeness/as-reported semantics are provider attestations that require a separate vendor audit.',
                                  'Allocation-history eligibility is applied before ranking, explicitly differing from a screen without an implementability filter.']}
        (out / 'manifest.json').write_text(json.dumps(record, indent=2) + '\n')
        print(pd.DataFrame(stats).T.to_string(), flush=True)
        return stats
    except Exception as exc:
        (out / 'failure.json').write_text(json.dumps({'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}, indent=2))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = load(args.config)
    with threadpool_limits(limits=1):
        run(cfg)


if __name__ == '__main__':
    main()
