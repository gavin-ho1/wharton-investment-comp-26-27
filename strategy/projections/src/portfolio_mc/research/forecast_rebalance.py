"""Frozen-allocation forecasts, prospective risk checks and paired policy evaluation."""
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from portfolio_mc import pipeline as pl
from portfolio_mc.config import Int, Num, Nullable, ListOf, Choice, _check, load_config, print_config
from portfolio_mc.integration.portfolio_adapter import load_portfolio
from portfolio_mc.data.market import load_market_data, read_table, daily_returns_to_monthly, prices_to_monthly_returns
from portfolio_mc.models.registry import build_model
from portfolio_mc.calibration.long_covariance import shrunk_correlation_covariance
from portfolio_mc.provenance import CheckpointStore, atomic_json, math_source_hash
from portfolio_mc.simulation.engine import model_rng
from portfolio_mc.simulation.accounting import AccountingSpec, run_accounting, max_drawdown
from portfolio_mc.simulation.metrics import summarize
from portfolio_mc.backtesting.scoring import forecast_record, summarize_records
from portfolio_mc.uncertainty.epistemic import stratified_indices
from portfolio_mc.research.forecast_estimators import estimate_means
from portfolio_mc.research.audited_bates import AuditedBates, asset_powers, power_log_moment

MEAN_SCHEMA = {'minimum_asset_months': Int(12), 'factor_lookback_months': Nullable(Int(24)),
    'hac_lags': Int(0), 'eb_optimizer_tolerance': Num(0), 'covariance_eigenvalue_floor': Num(0)}
SCHEMA = {'base_config': str, 'output_dir': str, 'archive_dir': str, 'weights_file': str,
    'benchmark_file': str, 'benchmark_date_column': str, 'benchmark_price_column': str, 'benchmark_ticker': str,
    'risk_free_column': str, 'rf_forecast_recent_months': Int(1), 'sharpe_risk_free_annual': Num(-.5, .5),
    'seed': Int(0), 'mean': MEAN_SCHEMA, 'models': ListOf(str),
    'policies': ListOf(Choice(('annual', 'buy_and_hold'))), 'transaction_cost_bps': ListOf(Num(0, 100)),
    'terminal_liquidation_cost': bool, 'central_paths': Int(100), 'batch_size': Int(1), 'targets': ListOf(Num(1)),
    'validation': {'start': str, 'selection_end': str, 'evaluation_start': str,
        'origin_step_months': Int(1), 'mean_origin_step_months': Int(1), 'refit_every_months': Int(1),
        'paths': Int(100), 'horizons_months': ListOf(Int(1)), 'coverage90_min': Num(0, 1),
        'coverage90_max': Num(0, 1), 'var_levels': ListOf(Num(.5, 1)), 'interval_levels': ListOf(Num(0, 1))},
    'uncertainty': {'outer_draws': Int(2), 'inner_paths': Int(100), 'calibration_bootstrap_block_months': Num(1),
        'workers': Int(1, 4), 'maximum_failure_fraction': Num(0, .5), 'probability_quantiles': ListOf(Num(0, 1))},
    'bates': {'ode_rtol': Num(0), 'ode_atol': Num(0), 'derivative_step': Num(0), 'quadrature_points': Int(32, 512),
        'headline_substeps_per_day': Int(1, 50), 'audit_substeps_per_day': ListOf(Int(1, 50)),
        'audit_paths': Int(100), 'audit_months': Int(1), 'sigma_tolerance': Num(0),
        'absolute_monthly_mean_tolerance': Num(0), 'relative_vol_grid_tolerance': Num(0), 'risk_parameter_draws': Int(2)}}


def load(path):
    path = Path(path).resolve(); root = path.parent.parent
    cfg = _check(yaml.safe_load(path.read_text()), SCHEMA, '')
    print(f'forecast config: {path}\nfully resolved config:\n' + yaml.safe_dump(cfg, sort_keys=False), flush=True)
    lc = load_config(root / cfg['base_config'], {'portfolio.weights_file': cfg['weights_file'],
        'run.name': 'realistic_forecast_inputs', 'models.bates.enabled': True,
        'models.bates.params.substeps_per_day': cfg['bates']['headline_substeps_per_day']})
    print_config(lc, 'realistic-frozen-forecast')
    print('Legacy expected_returns block is NOT used: all headline targets are estimated below from data.', flush=True)
    port = load_portfolio(lc); data = load_market_data(lc, port.assets)
    raw = pd.read_csv(root / cfg['benchmark_file'])
    px = raw.set_index(pd.to_datetime(raw[cfg['benchmark_date_column']]))[[cfg['benchmark_price_column']]]
    A = data.asset_monthly.copy()
    if cfg['benchmark_ticker'] in A:
        raise ValueError('benchmark duplicates a holding')
    A[cfg['benchmark_ticker']] = prices_to_monthly_returns(px).iloc[:, 0].reindex(A.index)
    analysis = replace(data, asset_monthly=A, asset_daily=None)
    f = lc.cfg.data.factors
    if f.kind != 'simple_returns' or f.frequency != 'daily':
        raise ValueError('RF estimator currently requires configured daily simple factor data')
    rf_raw = read_table(lc.resolve(f.file), f.date_column)[[cfg['risk_free_column']]]
    if f.units == 'percent': rf_raw = rf_raw / 100
    elif f.units != 'decimal': raise ValueError('unsupported factor units')
    rf = daily_returns_to_monthly(rf_raw, lc.cfg.data.min_trading_days_per_month).iloc[:, 0].reindex(data.factor_monthly.index)
    if rf.isna().any(): raise ValueError('missing historical RF')
    rf_current = float(rf.iloc[-cfg['rf_forecast_recent_months']:].mean())
    out = root / cfg['output_dir']; out.mkdir(parents=True, exist_ok=True)
    dependencies = [Path(__file__), Path(__file__).with_name('forecast_estimators.py'), Path(__file__).with_name('audited_bates.py')]
    fingerprint = hashlib.sha256((yaml.safe_dump(cfg, sort_keys=True) + lc.fingerprint() + math_source_hash() +
        pl._data_hash(analysis) + str(pd.util.hash_pandas_object(rf).sum()) + port.weights.tobytes().hex() +
        ''.join(p.read_text() for p in dependencies)).encode()).hexdigest()
    store = CheckpointStore(out / 'checkpoints', fingerprint)
    ctx = SimpleNamespace(root=root, cfg=cfg, lc=lc, port=port, data=analysis, rf=rf, rf_current=rf_current,
                          out=out, store=store, fingerprint=fingerprint)
    (out / 'resolved_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    return ctx


def mean_fit(ctx, data, rf, current):
    return estimate_means(data, rf, current, ctx.cfg['mean'])


def risk_fit(ctx, name, data, label):
    base = build_model(ctx.lc, name)
    if name == 'bates':
        model = AuditedBates(name, base.params, base.common)
        model._resolve = base._resolve
        model.set_moment_numerics(ctx.cfg['bates'])
    else: model = base
    if name == 'gaussian':
        panel = np.log1p(data.common_asset_window(model.common.min_common_months))
        cov = shrunk_correlation_covariance(panel.values)
        folder = ctx.out / 'covariances'; folder.mkdir(exist_ok=True)
        file = folder / (label + '.csv')
        pd.DataFrame(cov, index=panel.columns, columns=panel.columns).to_csv(file)
        model.params.update(covariance='file', covariance_file=str(file), covariance_file_annualized=False)
    model.fit(data)
    return model


def bates_domain(ctx, model):
    p, _, _ = asset_powers(model)
    for years in [1 / 12, ctx.lc.cfg.simulation.horizon_months / 12]:
        for start in ['stationary', 'current']:
            values = power_log_moment(model, np.r_[p, 0., 1.], years, start,
                ctx.cfg['bates']['ode_rtol'], ctx.cfg['bates']['ode_atol'])
            if not np.isfinite(values).all(): raise ValueError('nonfinite Bates power moments')
    for start in ['stationary', 'current']:
        power_log_moment(model, 2 * p, 1 / 12, start,
            ctx.cfg['bates']['ode_rtol'], ctx.cfg['bates']['ode_atol'])
    long_second = True
    for start in ['stationary', 'current']:
        try:
            power_log_moment(model, 2 * p, ctx.lc.cfg.simulation.horizon_months / 12, start,
                ctx.cfg['bates']['ode_rtol'], ctx.cfg['bates']['ode_atol'])
        except ValueError:
            long_second = False
    return {'min_asset_power': float(p.min()), 'max_asset_power': float(p.max()),
            'first_horizon_and_second_monthly_asset_power_domains_pass': True,
            'terminal_wealth_second_moments_verified': long_second}


def audit(ctx):
    name = 'bates'; cfg = ctx.cfg['bates']; model = risk_fit(ctx, name, ctx.data, 'audit_bates')
    status = {'model': name, 'status': 'failed', 'headline_eligible': False}
    records = []
    try:
        status.update(bates_domain(ctx, model))
        theoretical = model.stationary_moments(model_rng(ctx.cfg['seed'], name, 1))['mean_gross']
        vol = []
        for sub in cfg['audit_substeps_per_day']:
            model.params['substeps_per_day'] = sub
            parts, market = [], []
            for batch, begin in enumerate(range(0, cfg['audit_paths'], ctx.cfg['batch_size'])):
                n = min(ctx.cfg['batch_size'], cfg['audit_paths'] - begin)
                sim = model.simulate(n, cfg['audit_months'], model_rng(ctx.cfg['seed'], name, 100, sub, batch), start='stationary')
                parts.append(np.exp(sim.asset_log).mean(axis=1)); market.append(sim.factor_log[:, :, model.secondary.mi].ravel())
            x = np.concatenate(parts); observed = x.mean(axis=0); se = x.std(axis=0, ddof=1) / np.sqrt(len(x))
            tolerance = cfg['sigma_tolerance'] * se + cfg['absolute_monthly_mean_tolerance']
            passed = np.abs(observed - theoretical) <= tolerance
            for i, asset in enumerate(model.assets):
                records.append({'substeps': sub, 'asset': asset, 'theory': theoretical[i], 'observed': observed[i],
                                'mc_se': se[i], 'tolerance': tolerance[i], 'passed': bool(passed[i])})
            vol.append({'substeps': sub, 'market_log_sd': float(np.concatenate(market).std())})
            print('[Bates audit grid]', sub, 'all means pass', passed.all(), flush=True)
        finest = vol[-1]['market_log_sd']
        headline = next(row['market_log_sd'] for row in vol if row['substeps'] == cfg['headline_substeps_per_day'])
        grid_pass = abs(headline / finest - 1) <= cfg['relative_vol_grid_tolerance']
        status.update(status='passed' if all(r['passed'] for r in records) and grid_pass else 'failed',
            headline_eligible=bool(all(r['passed'] for r in records) and grid_pass), grid_volatility=vol,
            headline_vs_finest_vol_relative_difference=float(headline / finest - 1),
            calibration=pl._jsonable(model.diagnostics()))
    except Exception as exc:
        status['error'] = f'{type(exc).__name__}: {exc}'
    pd.DataFrame(records).to_csv(ctx.out / 'bates_moment_audit.csv', index=False)
    atomic_json(ctx.out / 'bates_audit.json', status)
    print('BATES_AUDIT_DONE', status['status'], flush=True)


def eligible_models(ctx):
    result = []
    for name in ctx.cfg['models']:
        if name == 'bates':
            path = ctx.out / 'bates_audit.json'
            if not path.exists(): raise ValueError('run Bates audit before forecast/validation')
            if not json.loads(path.read_text())['headline_eligible']:
                print('[excluded from headline] Bates audit did not pass', flush=True)
                continue
        result.append(name)
    return result


def validation(ctx):
    cfg = ctx.cfg['validation']; data = ctx.data
    means = {}; mean_records = []
    origins = data.factor_monthly.index
    origins = origins[(origins >= pd.Period(cfg['start'], 'M')) & (origins <= data.last_month - max(cfg['horizons_months']))]
    origins = origins[::cfg['origin_step_months']]
    benchmark = ctx.cfg['benchmark_ticker']
    for k, origin in enumerate(origins):
        key = 'validation_means:' + str(origin); saved = ctx.store.load(key)
        if saved is None:
            train = data.upto(origin)
            counts = train.asset_monthly.notna().sum()
            keep = counts[counts >= ctx.cfg['mean']['minimum_asset_months']].index.tolist()
            train = train.subset_assets(keep)
            if benchmark not in keep: raise ValueError('SPY missing at validation origin')
            rf = ctx.rf.loc[:origin]; current = float(rf.iloc[-ctx.cfg['rf_forecast_recent_months']:].mean())
            mf = mean_fit(ctx, train, rf, current)
            saved = {'spy_gross': float(mf.gross[keep.index(benchmark)]), 'rows': []}
            if k % max(1, cfg['mean_origin_step_months'] // cfg['origin_step_months']) == 0:
                future = data.asset_monthly.reindex(pd.period_range(origin + 1, origin + 12, freq='M'))[keep]
                for label, forecast in [('empirical_bayes', mf.gross), ('zero_alpha', mf.zero_alpha_gross), ('raw_alpha', mf.raw_alpha_gross)]:
                    for i, asset in enumerate(keep):
                        y = future[asset]
                        if y.notna().all():
                            saved['rows'].append({'origin': str(origin), 'method': label, 'asset': asset,
                                'forecast_monthly_mean': float(forecast[i] - 1), 'observed_next12_mean': float(y.mean()),
                                'squared_error': float((forecast[i] - 1 - y.mean()) ** 2)})
            ctx.store.save(key, saved)
        means[str(origin)] = saved['spy_gross']; mean_records.extend(saved['rows'])
    dfm = pd.DataFrame(mean_records); dfm['split'] = np.where(dfm.origin <= cfg['selection_end'], 'selection', 'evaluation')
    dfm.to_csv(ctx.out / 'mean_validation_records.csv', index=False)
    dfm.groupby(['split', 'method']).agg(n_asset_forecasts=('asset', 'count'), mean_squared_error=('squared_error', 'mean')).to_csv(ctx.out / 'mean_validation_summary.csv')
    dt = data.subset_assets([benchmark]); rows = []
    for name in eligible_models(ctx):
        model = None; last_fit = None
        for k, origin in enumerate(origins):
            key = f'risk_validation:{name}:{origin}'; saved = ctx.store.load(key)
            train = dt.upto(origin)
            # Refit on a deterministic calendar schedule even when resuming cached origins.
            fit_due = k % max(1, cfg['refit_every_months'] // cfg['origin_step_months']) == 0
            if saved is not None:
                rows.extend(saved)
                if fit_due: model = None
                continue
            try:
                if model is None or fit_due:
                    anchor = origins[(k // max(1, cfg['refit_every_months'] // cfg['origin_step_months'])) * max(1, cfg['refit_every_months'] // cfg['origin_step_months'])]
                    model = risk_fit(ctx, name, dt.upto(anchor), f'validation_{name}_{anchor}')
                model.condition(train)
                target = np.array([means[str(origin)]])
                delta, _ = model.reconciliation_delta(target, model_rng(ctx.cfg['seed'], name, 200, k))
                sim = model.simulate(cfg['paths'], max(cfg['horizons_months']), model_rng(ctx.cfg['seed'], name, 201, k), start='current')
                logr = sim.asset_log[:, :, 0] + delta[0]
                block = []
                for horizon in cfg['horizons_months']:
                    future = dt.asset_monthly.loc[origin + 1:origin + horizon, benchmark]
                    if len(future) != horizon or future.isna().any(): raise ValueError('missing validation outcome')
                    y = float(np.log1p(future).sum()); draws = logr[:, :horizon].sum(axis=1)
                    row = forecast_record(draws, y, cfg['var_levels'], cfg['interval_levels'])
                    row.update(origin=str(origin), model=name, horizon=horizon, status='ok')
                    block.append(row)
            except Exception as exc:
                block = [{'origin': str(origin), 'model': name, 'horizon': h, 'status': 'failed',
                          'error': f'{type(exc).__name__}: {exc}'} for h in cfg['horizons_months']]
            ctx.store.save(key, block); rows.extend(block)
            print('[risk validation]', name, k + 1, '/', len(origins), origin, block[0]['status'], flush=True)
    df = pd.DataFrame(rows); df['split'] = np.where(df.origin <= cfg['selection_end'], 'selection', 'evaluation')
    df.to_csv(ctx.out / 'risk_validation_records.csv', index=False)
    summary = []
    for (split, name, h), group in df[df.status == 'ok'].groupby(['split', 'model', 'horizon']):
        summary.append({'split': split, 'model': name, 'horizon': h,
                        **summarize_records(group, cfg['var_levels'], cfg['interval_levels'], h)})
    s = pd.DataFrame(summary); s.to_csv(ctx.out / 'risk_validation_summary.csv', index=False)
    candidates = s[(s.split == 'selection') & (s.horizon == 1)].copy()
    failures = set(df[(df.split == 'selection') & (df.status != 'ok')].model)
    candidates = candidates[~candidates.model.isin(failures) & candidates['coverage0.9'].between(cfg['coverage90_min'], cfg['coverage90_max'])]
    selected = None if candidates.empty else str(candidates.sort_values('mean_crps').iloc[0].model)
    atomic_json(ctx.out / 'model_selection.json', {'selected': selected, 'criterion': 'selection-through-2018 one-month CRPS among moment/coverage-qualified models',
        'not_terminal_probability_validation': True, 'post2019_is_diagnostic_not_newly_unseen': True})
    print('VALIDATION_DONE', selected, flush=True)


def simulate_rules(ctx, model, gross, paths, seed_tags, directory_label):
    c = ctx.lc.cfg; cfg = ctx.cfg; N = len(ctx.port.assets)
    weights = {'original_72': np.r_[ctx.port.weights[:-1], 0., 0.],
               'SPY_benchmark': np.r_[np.zeros(N), 1., 0.]}
    delta, _ = model.reconciliation_delta(gross, model_rng(cfg['seed'], model.name, *seed_tags, 1))
    keys = [(label, policy, cost) for label in weights for policy in cfg['policies'] for cost in cfg['transaction_cost_bps']]
    records = {key: [] for key in keys}
    for b, begin in enumerate(range(0, paths, cfg['batch_size'])):
        n = min(cfg['batch_size'], paths - begin)
        sim = model.simulate(n, c.simulation.horizon_months, model_rng(cfg['seed'], model.name, *seed_tags, 2, b), start=c.simulation.start_state)
        G = np.exp(sim.asset_log + delta)
        if not np.isfinite(G).all(): raise ValueError('nonfinite forecast returns; no clipping')
        for label, policy, cost in keys:
            spec = AccountingSpec.from_config(c, weights[label]); spec.tc = cost / 10000
            acc = run_accounting(G, spec, policy)
            terminal = acc.wealth[:, -1] * (1 - spec.tc if cfg['terminal_liquidation_cost'] else 1)
            if cfg['terminal_liquidation_cost'] and spec.tc:
                adjusted_twr = acc.twr.copy(); adjusted_twr[:, -1] = (1 + adjusted_twr[:, -1]) * (1 - spec.tc) - 1
            else: adjusted_twr = acc.twr
            if policy == 'annual':
                start = (c.simulation.horizon_months - 1) // 12 * 12
                value = G[:, start:, :].prod(axis=1) * weights[label][:-1]
            elif policy == 'buy_and_hold':
                value = G.prod(axis=1) * weights[label][:-1] * c.simulation.initial_wealth
                for cf in c.simulation.contributions:
                    value += G[:, cf['month']:, :].prod(axis=1) * weights[label][:-1] * cf['amount']
            else: raise ValueError('unrecognized policy')
            terminal_w = value / value.sum(axis=1, keepdims=True)
            records[(label, policy, cost)].append((terminal, max_drawdown(adjusted_twr),
                (acc.wealth[:, 1:] >= c.simulation.target_wealth).any(axis=1),
                np.prod(1 + adjusted_twr, axis=1) ** (12 / c.simulation.horizon_months) - 1,
                adjusted_twr.mean(axis=1), (adjusted_twr ** 2).mean(axis=1), acc.costs, acc.turnover,
                terminal_w.max(axis=1), (terminal_w ** 2).sum(axis=1)))
    rows = []; banks = {}
    for (label, policy, cost), parts in records.items():
        terminal, dd, cross, cagr, means, second, costs, turnover, largest, hhi = [np.concatenate([p[j] for p in parts]) for j in range(10)]
        mu = means.mean(); variance = second.mean() - mu ** 2
        rf = (1 + cfg['sharpe_risk_free_annual']) ** (1 / 12) - 1
        stats = summarize(terminal, dd, cross, cagr, target=c.simulation.target_wealth,
            contributed=c.simulation.initial_wealth + sum(x['amount'] for x in c.simulation.contributions),
            percentiles=list(c.simulation.percentiles), dd_thresholds=list(c.simulation.drawdown_thresholds), es_alpha=c.simulation.expected_shortfall_alpha)
        row = {'model': model.name, 'candidate': label, 'policy': policy, 'transaction_cost_bps': cost,
            'projected_sharpe': float(np.sqrt(12) * (mu - rf) / np.sqrt(variance)), 'vol_annual': float(np.sqrt(12 * variance)),
            'mean_transaction_costs_dollars': float(costs.mean()), 'mean_turnover_measure': float(turnover.mean()),
            'median_terminal_largest_weight': float(np.median(largest)), 'p95_terminal_largest_weight': float(np.quantile(largest, .95)),
            'median_terminal_effective_positions': float(np.median(1 / hhi)),
            'stationary_input_annual_equivalent': float((weights[label][:-1] @ gross) ** 12 - 1), **stats}
        for target in cfg['targets']:
            row[f'p_ge_{target:g}'] = float((terminal >= target).mean())
            row[f'mean_shortfall_{target:g}'] = float(np.maximum(target - terminal, 0).mean())
        rows.append(row); banks[f'{label}__{policy}__{cost:g}bps'] = terminal
    np.savez_compressed(ctx.out / f'terminal_{directory_label}.npz', **banks)
    return rows


def forecast(ctx):
    mf = mean_fit(ctx, ctx.data, ctx.rf, ctx.rf_current)
    mf.table.to_csv(ctx.out / 'mean_estimates.csv', index=False)
    mf.factor_table.to_csv(ctx.out / 'factor_premia.csv', index=False)
    atomic_json(ctx.out / 'mean_details.json', mf.details)
    print('DATA-ESTIMATED MEAN DETAILS', mf.details, flush=True)
    rows = []
    for name in eligible_models(ctx):
        key = 'central:' + name; saved = ctx.store.load(key)
        if saved is None:
            model = risk_fit(ctx, name, ctx.data, 'central_' + name)
            if name == 'bates': bates_domain(ctx, model)
            saved = simulate_rules(ctx, model, mf.gross, ctx.cfg['central_paths'], [300], 'central_' + name)
            ctx.store.save(key, saved)
        rows.extend(saved); pd.DataFrame(rows).to_csv(ctx.out / 'central_metrics.csv', index=False)
        print('[central complete]', name, flush=True)
    print('FORECAST_DONE', flush=True)


def uncertainty(ctx):
    cfg = ctx.cfg['uncertainty']; rows = []; failures = []
    monthly_data = replace(ctx.data, factor_daily=None)
    def work(name, draw):
        key = f'uncertainty:{name}:{draw}'; saved = ctx.store.load(key)
        if saved is not None: return saved
        rng = model_rng(ctx.cfg['seed'], name, 400, draw)
        try:
            index = stratified_indices(monthly_data, cfg['calibration_bootstrap_block_months'], rng)
            # Bates also requires the resampled daily factor observations.
            source = ctx.data if name == 'bates' else monthly_data
            pseudo = source.resample_months(index)
            rf = pd.Series(ctx.rf.reindex(source.factor_monthly.index).values[index], index=pseudo.factor_monthly.index)
            mf = mean_fit(ctx, pseudo, rf, ctx.rf_current)
            model = risk_fit(ctx, name, pseudo, f'outer_{name}_{draw}')
            model.condition(ctx.data)
            domain = bates_domain(ctx, model) if name == 'bates' else None
            values = simulate_rules(ctx, model, mf.gross, cfg['inner_paths'], [401, draw], f'outer_{name}_{draw}')
            for row in values:
                row['draw'] = draw; row['alpha_prior_variance_estimated'] = mf.details['alpha_prior_variance_estimated']
                if domain is not None:
                    row['terminal_wealth_second_moments_verified'] = domain['terminal_wealth_second_moments_verified']
                    if not domain['terminal_wealth_second_moments_verified']:
                        row['mean_terminal_mc_se'] = np.nan
            saved = {'rows': values, 'failure': None, 'model': name, 'draw': draw}
        except Exception as exc:
            saved = {'rows': [], 'failure': f'{type(exc).__name__}: {exc}', 'model': name, 'draw': draw}
        ctx.store.save(key, saved)
        return saved
    jobs = [(name, draw) for name in eligible_models(ctx) for draw in range(
        ctx.cfg['bates']['risk_parameter_draws'] if name == 'bates' else cfg['outer_draws'])]
    with ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
        futures = [pool.submit(work, *job) for job in jobs]
        for i, fut in enumerate(as_completed(futures)):
            result = fut.result(); rows.extend(result['rows'])
            if result['failure'] is not None: failures.append({key: result[key] for key in ['model', 'draw', 'failure']})
            pd.DataFrame(rows).to_csv(ctx.out / 'uncertainty_draws.csv', index=False)
            print('[uncertainty]', i + 1, '/', len(jobs), result['model'], result['draw'], result['failure'], flush=True)
    atomic_json(ctx.out / 'uncertainty_failures.json', failures)
    summaries = []
    df = pd.DataFrame(rows)
    for (name, label, policy, cost), group in df.groupby(['model', 'candidate', 'policy', 'transaction_cost_bps']):
        row = {'model': name, 'candidate': label, 'policy': policy, 'transaction_cost_bps': cost,
               'draws_ok': len(group), 'failed_draws': sum(f['model'] == name for f in failures)}
        for metric in ['mean_annualized_return', 'projected_sharpe'] + [f'p_ge_{target:g}' for target in ctx.cfg['targets']]:
            row[metric + '_mean'] = float(group[metric].mean())
            for q in cfg['probability_quantiles']: row[metric + f'_q{q:g}'] = float(group[metric].quantile(q))
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(ctx.out / 'uncertainty_summary.csv', index=False)
    excessive = []
    for name in eligible_models(ctx):
        total = sum(job[0] == name for job in jobs); count = sum(f['model'] == name for f in failures)
        if count / total > cfg['maximum_failure_fraction']: excessive.append(name)
    atomic_json(ctx.out / 'uncertainty_status.json', {'complete': not excessive, 'models_exceeding_failure_limit': excessive,
        'interpretation': 'joint calibration-resample sensitivity; finite draw quantiles are not true-probability confidence intervals'})
    print('UNCERTAINTY_DONE', 'failed gate' if excessive else 'complete', flush=True)


def archive(ctx):
    destination = ctx.root / ctx.cfg['archive_dir']; destination.mkdir(parents=True, exist_ok=True)
    for p in ctx.out.iterdir():
        if p.is_file(): shutil.copy2(p, destination / p.name)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['audit', 'validation', 'forecast', 'uncertainty', 'archive'])
    parser.add_argument('--config', required=True); args = parser.parse_args()
    with threadpool_limits(limits=1):
        ctx = load(args.config)
        {'audit': audit, 'validation': validation, 'forecast': forecast, 'uncertainty': uncertainty, 'archive': archive}[args.stage](ctx)


if __name__ == '__main__': main()
