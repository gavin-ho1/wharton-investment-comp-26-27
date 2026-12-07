"""Annual rebalance: rerun sector and asset allocation on fresh prices and save the new weights
that tracking/track.py rebalances to.

Run from the repository root:
    python tracking/rebalance.py --config tracking/config.yaml --if-due   # only on a rebalance day
    python tracking/rebalance.py --config tracking/config.yaml --date 2027-11-08

Stock selection is not rerun: the holdings stay those in the allocation scripts.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracking.track import ROOT, fetch_closes, latest_close, load_config, read_weights


def trading_days(cfg, start, end):
    closes = fetch_closes([cfg['benchmark']], start, end)
    return closes.index[closes[cfg['benchmark']].notna()]


def build(cfg, due, day, last):
    rc = cfg['rebalance']
    folder = Path(rc['dir']) / due
    sector = yaml.safe_load((ROOT / rc['sector_config']).read_text())
    asset = yaml.safe_load((ROOT / rc['asset_config']).read_text())
    prices = {**sector['prices'], 'mode': 'download', 'download_dir': str(folder / 'prices')}
    start = (pd.Timestamp(last) - pd.DateOffset(years=rc['sector_lookback_years'])).date().isoformat()
    sector.update(prices=prices, output_dir=str(folder / 'sector'))
    sector['sector_budgets'].update(start_date=start, last_price_date=last)
    asset.update(prices=prices, output_dir=str(folder / 'asset'),
                 sector_budgets_file=str(folder / 'sector' / 'sector_budgets' / 'sector_budgets.csv'))
    asset['holding_weights']['last_price_date'] = last
    (ROOT / folder).mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, body in [('sector', sector), ('asset', asset)]:
        paths[name] = folder / f'{name}.yaml'
        (ROOT / paths[name]).write_text(yaml.safe_dump(body, sort_keys=False))
        print(f'WROTE {paths[name]}\n{yaml.safe_dump(body, sort_keys=False)}', flush=True)
    (ROOT / folder / 'rebalance.json').write_text(json.dumps(
        {'due': due, 'trading_day': day, 'prices_through': last, 'sector_start': start}, indent=2) + '\n')
    return folder, paths


def rebalance(cfg, due, day, last):
    folder, paths = build(cfg, due, day, last)
    for script, args in [('strategy/shared/fetch_prices.py', ['--sector-config', paths['sector'], '--asset-config', paths['asset']]),
                         ('strategy/sector-allocation/run.py', ['--config', paths['sector']]),
                         ('strategy/asset-allocation/run.py', ['--config', paths['asset']])]:
        print('RUN', script, flush=True)
        subprocess.run([sys.executable, script, *map(str, args)], cwd=ROOT, check=True)
    shutil.copyfile(ROOT / folder / 'asset' / 'holding_weights' / 'weights.csv', ROOT / folder / 'weights.csv')
    weights = read_weights(folder / 'weights.csv')
    print(f'NEW WEIGHTS {folder / "weights.csv"}: {len(weights)} holdings', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--config', required=True)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--if-due', action='store_true')
    group.add_argument('--date', help='rebalance due date (YYYY-MM-DD)')
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.if_due:
        state_path = ROOT / cfg['state_file']
        if not state_path.exists():
            raise FileNotFoundError(f'{cfg["state_file"]} not found: run tracking/track.py first')
        due = json.loads(state_path.read_text())['next_rebalance']
        latest = latest_close(cfg['benchmark'])
        if pd.Timestamp(latest) < pd.Timestamp(due):
            print(f'Next rebalance due {due}; latest close {latest}. Nothing to do.')
            return
    else:
        due, latest = args.date, latest_close(cfg['benchmark'])
    if (ROOT / cfg['rebalance']['dir'] / due / 'weights.csv').exists():
        print(f'Weights for {due} already exist.')
        return
    days = trading_days(cfg, (pd.Timestamp(due) - pd.Timedelta(days=10)).date(), latest)
    day = days[days >= pd.Timestamp(due)][0]
    last = days[days < day][-1]
    print(f'REBALANCE due {due}: trades at the {day.date()} close using prices through {last.date()}', flush=True)
    rebalance(cfg, due, str(day.date()), str(last.date()))


if __name__ == '__main__':
    main()
