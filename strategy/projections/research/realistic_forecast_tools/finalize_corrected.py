"""Finalize corrected-weight results without reusing the old portfolio's narrative."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from portfolio_mc.research.forecast_rebalance import load, eligible_models, archive
from portfolio_mc.research.repro_evidence import read_test_evidence
from portfolio_mc.research.forecast_estimators import hac_crossproduct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    ctx = load(args.config)
    r = ctx.out
    tests = read_test_evidence(ctx.root, r, ctx.fingerprint)
    if tests['status'] != 'passed':
        raise ValueError('Current source-bound tests must pass before finalization')
    central = pd.read_csv(r / 'central_metrics.csv')
    draws = pd.read_csv(r / 'uncertainty_draws.csv')
    failures = json.loads((r / 'uncertainty_failures.json').read_text())
    status = json.loads((r / 'uncertainty_status.json').read_text())
    if failures or not status['complete']:
        raise ValueError('Uncertainty refits did not all pass')
    models = eligible_models(ctx)
    for name in models:
        expected = ctx.cfg['bates']['risk_parameter_draws'] if name == 'bates' else ctx.cfg['uncertainty']['outer_draws']
        group = draws[draws.model == name]
        if len(group) != expected * 2 * len(ctx.cfg['policies']) * len(ctx.cfg['transaction_cost_bps']):
            raise ValueError(f'Incomplete uncertainty results for {name}')
        if group.draw.nunique() != expected:
            raise ValueError(f'Missing uncertainty draws for {name}')
        with np.load(r / f'terminal_central_{name}.npz') as bank:
            for label in ['original_72', 'SPY_benchmark']:
                for policy in ctx.cfg['policies']:
                    if not np.all(bank[f'{label}__{policy}__10bps'] <= bank[f'{label}__{policy}__0bps'] + 1e-6):
                        raise ValueError('Positive transaction costs increased path wealth')
            np.testing.assert_allclose(bank['SPY_benchmark__annual__0bps'],
                                       bank['SPY_benchmark__buy_and_hold__0bps'], rtol=1e-12)
    checks = pd.read_csv(r / 'headline_mean_checks.csv')
    if len(checks) != len(ctx.data.assets) * len(models) or not checks.passed.all():
        raise ValueError('Headline mean reconciliation gates failed')
    validation = pd.read_csv(r / 'risk_validation_records.csv')
    if (validation.status != 'ok').any():
        raise ValueError('Historical marginal validation has failed rows')

    paired, mixture = [], []
    rf = (1 + ctx.cfg['sharpe_risk_free_annual']) ** (1 / 12) - 1
    for name, g in draws[(draws.candidate == 'original_72') & (draws.transaction_cost_bps == 0)].groupby('model'):
        annual = g[g.policy == 'annual'].set_index('draw')
        hold = g[g.policy == 'buy_and_hold'].set_index('draw')
        for metric in ['mean_annualized_return', 'projected_sharpe', 'p_ge_900000', 'p95_terminal_largest_weight']:
            d = hold[metric] - annual[metric]
            paired.append({'model': name, 'metric': metric, 'n_paired_draws': len(d),
                           'mean_buyhold_minus_annual': d.mean(), 'q05': d.quantile(.05),
                           'q50': d.quantile(.5), 'q95': d.quantile(.95),
                           'fraction_buyhold_higher': float((d > 0).mean())})
    for (name, label, policy, cost), g in draws.groupby(['model', 'candidate', 'policy', 'transaction_cost_bps']):
        mu = rf + g.projected_sharpe * g.vol_annual / 12
        second = g.vol_annual ** 2 / 12 + mu ** 2
        row = {'model': name, 'candidate': label, 'policy': policy, 'transaction_cost_bps': cost,
               'n_calibration_draws': len(g), 'mean_simulated_cagr': g.mean_annualized_return.mean(),
               'pooled_monthly_sharpe': np.sqrt(12) * (mu.mean() - rf) / np.sqrt(second.mean() - mu.mean() ** 2)}
        for target in ctx.cfg['targets']:
            row[f'p_ge_{target:g}'] = g[f'p_ge_{target:g}'].mean()
        mixture.append(row)
    pd.DataFrame(paired).to_csv(r / 'paired_policy_uncertainty.csv', index=False)
    pd.DataFrame(mixture).to_csv(r / 'calibration_resampling_mixture.csv', index=False)
    comparisons = []
    for split in ['selection', 'evaluation']:
        q = validation[(validation.split == split) & (validation.horizon == 1)].pivot(index='origin', columns='model', values='crps')
        for challenger in ['bates', 'gaussian']:
            d = (q[challenger] - q.ms_t_factor).dropna().values
            lag = min(ctx.cfg['mean']['hac_lags'] // ctx.cfg['validation']['origin_step_months'], len(d) - 1)
            se = np.sqrt(hac_crossproduct(((d - d.mean()) / len(d))[:, None], lag)[0, 0])
            comparisons.append({'split': split, 'comparison': challenger + ' minus regime', 'n': len(d),
                                'mean_CRPS_difference': d.mean(), 'HAC_SE': se,
                                'approx95_low': d.mean() - 1.96 * se, 'approx95_high': d.mean() + 1.96 * se})
    pd.DataFrame(comparisons).to_csv(r / 'paired_model_score_comparison.csv', index=False)
    costs = central.copy()
    rate = costs.transaction_cost_bps / 10000
    costs['mean_costs_including_terminal_liquidation'] = costs.mean_transaction_costs_dollars + costs.mean_terminal * rate / (1 - rate)
    costs.to_csv(r / 'central_metrics_with_total_costs.csv', index=False)
    means = pd.read_csv(r / 'mean_estimates.csv')
    means[means.asset != 'SPY'][['asset', 'annual_equivalent_of_monthly_mean']].rename(
        columns={'asset': 'ticker', 'annual_equivalent_of_monthly_mean': 'annual_expected_return'}).to_csv(r / 'expected_returns.csv', index=False)
    weights = ctx.lc.resolve(ctx.cfg['weights_file'])
    receipt = {'status': 'complete', 'forecast_fingerprint': ctx.fingerprint,
               'weights_file': ctx.cfg['weights_file'], 'weights_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(),
               'candidate_label_note': 'original_72 is the legacy engine label for the corrected configured weights',
               'tests': tests, 'mean_checks_passed': len(checks), 'uncertainty_refits': int(draws[['model', 'draw']].drop_duplicates().shape[0]),
               'historical_validation_failed_rows': 0,
               'interpretation': 'Conditional forecasts of corrected weights; no point-in-time stock-selection backtest.',
               'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__}}
    (r / 'corrected_verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
    archive(ctx)
    print('CORRECTED_FORECAST_VERIFIED_AND_ARCHIVED', flush=True)


if __name__ == '__main__':
    main()
