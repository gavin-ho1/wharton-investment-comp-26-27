"""Collect the saved forecast and regime comparisons."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AF = ROOT / 'strategy/projections/research'
QC = ROOT / 'strategy/backtesting/quantconnect'
OUT = ROOT / 'results'
SOURCES = {
    'spy': AF / 'corrected_joint_forecast/risk_validation_summary.csv',
    'joint': AF / 'corrected_joint_validation/summary.csv',
    'paired': AF / 'corrected_joint_validation/gaussian_bates_paired.csv',
    'first': QC / 'experiments/research/2026-12-03-terminal-results/metrics.json',
    'second': QC / 'geometry_kelly/research/2026-12-03-results/evidence.json',
    'sizing': QC / 'raw_geometry_sizing/research/2026-12-03-results/evidence.json',
    'bates': AF / 'corrected_joint_forecast/bates_audit.json',
}


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    spy = pd.read_csv(SOURCES['spy'])
    joint = pd.read_csv(SOURCES['joint'])
    rows = []
    for split in ['selection', 'evaluation']:
        for model in ['bates', 'gaussian', 'ms_t_factor']:
            one = spy[(spy.split == split) & (spy.model == model) & (spy.horizon == 1)].iloc[0]
            year = spy[(spy.split == split) & (spy.model == model) & (spy.horizon == 12)].iloc[0]
            energy = joint[(joint.split == split) & (joint.model == model) & (joint.horizon == 12)].iloc[0]
            rows.append({'split': split, 'model': model, 'forecast_dates': int(one.n_forecasts),
                         'spy_crps_1m': one.mean_crps, 'spy_crps_12m': year.mean_crps,
                         'joint_energy_12m': energy.mean_energy,
                         'joint_portfolio_coverage90_12m': energy.coverage90})
    pd.DataFrame(rows).to_csv(out / 'forecast_comparison.csv', index=False)
    shutil.copyfile(SOURCES['paired'], out / 'forecast_paired_scores.csv')

    fit = json.loads(SOURCES['bates'].read_text())['calibration']
    pd.DataFrame([{'parameter': key, 'value': value} for key, value in fit.items()
                  if isinstance(value, (str, int, float, bool))]).to_csv(out / 'bates_fit.csv', index=False)

    first = json.loads(SOURCES['first'].read_text())
    second = json.loads(SOURCES['second'].read_text())
    rows = []
    for name, values in first['results'].items():
        rows.append({'study': 'geometry_hmm_volatility', 'case': name,
                     'start': '2016-10-31', 'end': first['actual_last_close'],
                     'annual_return': values['CAGR'], 'sharpe': values['Sharpe'],
                     'max_drawdown': values['max_drawdown'],
                     'mean_risky_weight': values['mean_risky_weight']})
    for key, text in second['runtime_statistics'].items():
        if not key.endswith(' metrics'):
            continue
        values = json.loads(text)
        rows.append({'study': 'geometry_kelly', 'case': key.removesuffix(' metrics'),
                     'start': second['nav_diagnostics']['first_close'],
                     'end': second['nav_diagnostics']['last_close'],
                     'annual_return': values['cagr'], 'sharpe': values['sharpe'],
                     'max_drawdown': values['max_dd'], 'mean_risky_weight': values['mean_risk']})
    pd.DataFrame(rows).to_csv(out / 'regime_comparison.csv', index=False)
    sizing = json.loads(SOURCES['sizing'].read_text())
    pd.DataFrame(sizing['comparison']['metrics']).to_csv(out / 'retention_comparison.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    print('Source files:')
    for name, path in SOURCES.items():
        print(name, path)
    if not args.check:
        build(OUT)
        return
    with tempfile.TemporaryDirectory() as tmp:
        candidate = Path(tmp)
        build(candidate)
        changed = [p.name for p in candidate.iterdir()
                   if not (OUT / p.name).is_file() or p.read_bytes() != (OUT / p.name).read_bytes()]
        if changed:
            raise SystemExit('Saved comparisons differ: ' + ', '.join(sorted(changed)))
    print('Saved comparisons match their sources.')


if __name__ == '__main__':
    main()
