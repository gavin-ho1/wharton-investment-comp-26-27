"""Collect the report's portfolio, backtest and Monte Carlo data into results/report/."""
import argparse
import hashlib
import json
import tempfile
import shutil
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/report'
AF = ROOT / 'strategy/projections'
BT = ROOT / 'strategy/backtesting'
GOLD = BT / 'quantconnect/raw_geometry_sizing/research/gold_reconstruction'
MC = AF / 'research/geometry_droptech_gold_6y'

COPIES = {
    '01_portfolio/holding_weights_current.csv': AF / 'research/joint_allocation_comparison/weights.csv',
    '01_portfolio/holding_weights_submitted.csv': AF / 'data/wharton/weights.csv',
    '01_portfolio/holding_weights_submitted_vs_current.csv': AF / 'research/joint_allocation_comparison/weight_comparison.csv',
    '01_portfolio/sector_weights.csv': AF / 'research/joint_allocation_comparison/sector_check.csv',
    '02_backtest/six_year_all_qc_strategies.csv': BT / 'quantconnect/raw_geometry_sizing/research/latest_six_years/comparison.csv',
    '02_backtest/six_year_daily_value_qc_strategies.csv': BT / 'quantconnect/raw_geometry_sizing/research/latest_six_years/rebased_nav.csv',
    '02_backtest/six_year_with_gold.csv': GOLD / 'latest_six_years/comparison.csv',
    '02_backtest/six_year_daily_value_with_gold.csv': GOLD / 'latest_six_years/rebased_nav.csv',
    '02_backtest/alternatives_yahoo_replay_stats.csv': BT / 'local_yahoo/results/six_year_stats.csv',
    '02_backtest/alternatives_yahoo_replay_daily_value.csv': BT / 'local_yahoo/results/nav.csv',
    '03_monte_carlo/all_metrics.csv': MC / 'geometry_forecast_metrics.csv',
    '03_monte_carlo/run_config.yaml': MC / 'resolved_config.yaml',
}
for model in ['bates', 'gaussian', 'ms_t_factor']:
    COPIES[f'03_monte_carlo/ending_wealth_per_path_{model}.csv'] = MC / f'terminal_wealth/terminal_wealth_{model}.csv'

STRATEGY = 'cut35_bil_gold10y_50_50'
NAMES = {STRATEGY: 'Our strategy (35% retention, 50/50 BIL/gold)', 'annual_control': 'Same portfolio, no risk overlay',
         'SPY_buy_and_hold': 'S&P 500'}


def build(output):
    missing = [str(p) for p in COPIES.values() if not p.exists()]
    if missing:raise FileNotFoundError('Missing source files: ' + ', '.join(missing))
    for sub in ['01_portfolio', '02_backtest', '03_monte_carlo']:
        (output / sub).mkdir(parents=True, exist_ok=True)
    for dest, src in COPIES.items():
        shutil.copy2(src, output / dest)
        print('copied', src.relative_to(ROOT), '->', dest)

    # Headline backtest table (six years, QC results + gold replay).
    g = pd.read_csv(GOLD / 'latest_six_years/comparison.csv').set_index('name')
    rows = {'Our strategy (35% retention, 50/50 BIL/gold)': 'raw_bilgld_35_est', '35% retention, BIL only': 'raw_bil_35',
            '35% retention, all gold': 'raw_gld_35_est', 'Same portfolio, no risk overlay': 'annual_control', 'S&P 500': 'SPY'}
    bt = pd.DataFrame({label: g.loc[key] for label, key in rows.items()}).T
    bt = bt[['total_return', 'cagr', 'annualized_volatility', 'sharpe', 'sortino', 'max_drawdown',
             'funded_approx_final_value', 'beta', 'capm_alpha_annual', 'capm_alpha_hac_t']]
    bt.columns = ['total_return', 'annual_return', 'volatility', 'sharpe', 'sortino', 'max_drawdown',
                  'ending_value_300k_plus_150k', 'beta_to_spy', 'alpha_per_year', 'alpha_t_stat']
    bt.index.name = 'strategy'
    bt.to_csv(output / '02_backtest/HEADLINE_six_year_backtest.csv', float_format='%.4f')

    # Risk-off periods used by every backtest.
    ex = json.loads((GOLD / 'reconstructed_nav.json').read_text())['executions']
    periods, start = [], None
    for day, scale in ex:
        if scale < 1 and start is None:start = day
        elif scale == 1 and start is not None:periods.append({'risk_off_from': start, 'risk_on_again': day});start = None
    pd.DataFrame(periods).to_csv(output / '02_backtest/risk_off_periods.csv', index=False)

    # Headline Monte Carlo table (Bates).
    m = pd.read_csv(MC / 'geometry_forecast_metrics.csv')
    b = m[(m.model == 'bates') & m.case.isin(NAMES)].set_index('case').loc[list(NAMES)]
    mc = pd.DataFrame({'p_reach_900k': b.p_ge_900000, 'p_make_400k_profit_(>=850k)': b.p_ge_850000,
                       'p_lose_money_(<450k)': b.p_below_contributed, 'median_ending_value': b.median_terminal,
                       'p10_ending_value': b.p10_terminal, 'p90_ending_value': b.p90_terminal,
                       'median_max_drawdown': b.p50_max_drawdown, 'projected_sharpe': b.projected_sharpe})
    mc.index = [NAMES[c] for c in mc.index];mc.index.name = 'strategy'
    mc.to_csv(output / '03_monte_carlo/HEADLINE_bates.csv', float_format='%.4f')
    sources = {}
    for dest, src in COPIES.items():
        sources[dest] = {
            'source': src.relative_to(ROOT).as_posix(),
            'source_sha256': hashlib.sha256(src.read_bytes()).hexdigest(),
            'export_sha256': hashlib.sha256((output / dest).read_bytes()).hexdigest(),
        }
    generated = {}
    for dest, src in {
        '02_backtest/HEADLINE_six_year_backtest.csv': GOLD / 'latest_six_years/comparison.csv',
        '02_backtest/risk_off_periods.csv': GOLD / 'reconstructed_nav.json',
        '03_monte_carlo/HEADLINE_bates.csv': MC / 'geometry_forecast_metrics.csv',
    }.items():
        generated[dest] = {
            'source': src.relative_to(ROOT).as_posix(),
            'source_sha256': hashlib.sha256(src.read_bytes()).hexdigest(),
            'export_sha256': hashlib.sha256((output / dest).read_bytes()).hexdigest(),
        }
    manifest = {'schema_version': 1, 'copied': sources, 'generated': generated}
    (output / 'SOURCE_MANIFEST.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print(bt.round(3).to_string())
    print(mc.round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Compare exports without changing saved report data')
    args = parser.parse_args()
    print('REPORT SOURCE ROOT:', ROOT, flush=True)
    print('REPORT EXPORT DIRECTORY:', OUT, flush=True)
    if not args.check:
        build(OUT)
        return
    with tempfile.TemporaryDirectory(prefix='glance-report-check-') as tmp:
        candidate = Path(tmp)
        build(candidate)
        changed = [p.relative_to(candidate).as_posix() for p in sorted(candidate.rglob('*'))
                   if p.is_file() and (not (OUT / p.relative_to(candidate)).is_file()
                                      or p.read_bytes() != (OUT / p.relative_to(candidate)).read_bytes())]
        if changed:
            raise SystemExit('Report exports differ: ' + ', '.join(changed)
                             + '. Review sources, then run without --check to refresh.')
    print('VERIFIED report exports and source hashes; saved files unchanged.')


if __name__ == '__main__':main()
