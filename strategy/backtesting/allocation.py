"""Reuse the allocation mathematics on date-sliced, historically selected stocks."""
import hashlib
import importlib.util
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd


def module(path, name):
    sys.path.insert(0, str(Path(path).resolve().parent))
    # The legacy modules import yfinance. Any accidental live-data call must fail.
    fake = types.ModuleType('yfinance')
    def refuse(*args, **kwargs):
        raise RuntimeError('Network data are prohibited in a point-in-time replay')
    fake.download, fake.Ticker = refuse, refuse
    old = sys.modules.get('yfinance')
    sys.modules['yfinance'] = fake
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        value = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(value)
        return value
    finally:
        if old is None:
            sys.modules.pop('yfinance', None)
        else:
            sys.modules['yfinance'] = old


def allocate(data, selected, date, out):
    cfg, ac = data.cfg, data.cfg['allocation']
    td = cfg['accounting']['trading_days_per_year']
    earliest = date - pd.DateOffset(years=max(ac['sector_lookback_years'], ac['holding_lookback_years']))
    if data.calendar.min() > earliest + pd.Timedelta(days=7):
        raise ValueError(f'{date.date()}: missing allocation warm-up history before {earliest.date()}')
    dates = data.calendar[(data.calendar >= earliest) & (data.calendar <= date)]
    px = pd.DataFrame({sid: data.history(sid, date).close_tri.reindex(dates) for sid in selected.index}, index=dates)
    ret = px.pct_change(fill_method=None)
    market = data.benchmark.close_tri.reindex(dates).pct_change(fill_method=None)
    sector_r = pd.DataFrame({sector: ret[list(group.index)].mean(axis=1, skipna=True)
                            for sector, group in selected.groupby('sector')}).dropna()
    sector_r = sector_r.loc[sector_r.index >= date - pd.DateOffset(years=ac['sector_lookback_years'])]
    if len(sector_r) < ac['min_observations'] or market.reindex(sector_r.index).isna().any():
        raise ValueError('Insufficient aligned sector/benchmark history')
    counts = selected.groupby('sector').size().reindex(sector_r.columns)
    bounds = [(ac['sector_member_floor'] * n, min(ac['sector_cap'], n * ac['holding_cap'])) for n in counts]
    if any(lo > hi for lo, hi in bounds) or sum(lo for lo, _ in bounds) > 1 or sum(hi for _, hi in bounds) < 1:
        raise ValueError('Historical sector/holding caps are infeasible for the selected universe')
    ep = module(ac['sector_script'], '_pit_ep')
    for name, value in {'TRADING_DAYS': td, 'N_PATHS': ac['sector_paths'], 'CHUNK': ac['sector_chunk'],
                        'SEED': ac['sector_seed'], 'DRIFT': 'capm', 'EQUITY_RISK_PREMIUM': ac['equity_risk_premium'],
                        'MAX_PERSISTENCE': ac['garch_max_persistence']}.items():
        setattr(ep, name, value)
    calibrate = ep.calibrate_correlation
    ep.calibrate_correlation = lambda model, target: calibrate(model, target, ac['correlation_iterations'], ac['correlation_paths'], ac['correlation_step'])
    rf = data.rf(date)
    model, garch = ep.fit_sector_garch(sector_r, market, rf)
    scenarios = ep.year1_scenarios(model, list(sector_r.columns))
    prior = np.full(len(scenarios), 1 / len(scenarios))
    for view in ac['views']:
        if any(name not in scenarios.columns for name in view[1:-1]):
            raise ValueError(f'View refers to absent historical sector: {view}')
    posterior = ep.pool_views(scenarios, prior, ac['views'], [], None, 'historical stock sectors')
    sector_mu, sector_cov = ep.weighted_moments(scenarios, posterior)
    budgets = ep.max_sharpe(sector_mu.values, sector_cov.values, rf, bounds)
    if budgets is None or abs(sum(budgets) - 1) > 1e-8 or any(w < lo - 1e-8 or w > hi + 1e-8 for w, (lo, hi) in zip(budgets, bounds)):
        raise RuntimeError('Sector optimizer failed or violated its bounds')
    budgets = pd.Series(budgets, index=sector_r.columns)

    sample = ret.loc[ret.index >= date - pd.DateOffset(years=ac['holding_lookback_years'])].dropna()
    if len(sample) < ac['min_observations']:
        raise ValueError('Insufficient complete multivariate holding history; no zero-filling allowed')
    if (sample <= -1).any().any() or not np.isfinite(sample.to_numpy()).all():
        raise ValueError('Invalid risk-estimation returns (terminal securities cannot be selected)')
    bs = module(ac['holding_script'], '_pit_bs')
    corr, cov_info = bs.estimate_correlation(sample, 'ledoit_wolf')
    hist_cov = bs.covariance_from_correlation(corr, sample.std(ddof=1) * np.sqrt(td))
    equal = np.full(len(selected), 1 / len(selected))
    drift = pd.Series(rf + ac['risk_aversion'] * (hist_cov.to_numpy() @ equal), index=sample.columns)
    unclipped = drift.copy()
    drift = drift.clip(ac['equilibrium_return_min'], ac['equilibrium_return_max'])
    params = bs.calibrate_bates(sample, td, ac['bates_jump_z'], ac['bates_ewma_lambda'])
    sim = bs.simulate_bates(params, corr.to_numpy(), drift.to_numpy(), td, ac['bates_years'],
                            ac['bates_paths'], ac['bates_seed'], None, True, False)
    mu = pd.Series(sim['mean_annual'], index=sample.columns)
    cov = pd.DataFrame(sim['cov'], index=sample.columns, columns=sample.columns)
    mu_bs, target, phi = bs.bayes_stein(mu, cov, len(sample), 'jorion')
    sys.path.insert(0, str(Path(ac['holding_script']).resolve().parent))
    from joint_optimizer import optimize_with_sector_budgets
    weights, _ = optimize_with_sector_budgets(mu_bs, cov, selected.sector, budgets,
        ac['holding_cap'], ac['holding_floor'], 'max_sharpe', ac['risk_aversion'], rf)
    budgets.to_csv(out / 'sector_budgets.csv', header=['weight'])
    garch.to_csv(out / 'sector_garch.csv')
    params.to_csv(out / 'bates_parameters.csv')
    cov.to_csv(out / 'allocation_covariance.csv')
    pd.DataFrame({'equilibrium_unclipped': unclipped, 'equilibrium': drift, 'simulated_mean': mu,
                  'bayes_stein_mean': mu_bs}).to_csv(out / 'estimated_returns.csv')
    sources = {name: Path(ac[name]) for name in ['sector_script', 'holding_script']}
    sources['joint_optimizer'] = Path(ac['holding_script']).parent / 'joint_optimizer.py'
    return weights, {'risk_free_rate': rf, 'holding_observations': len(sample),
                      'sector_observations': len(sector_r), 'bayes_stein_phi': phi,
                      'bayes_stein_target': target, 'effective_scenarios': float(np.exp(-(posterior * np.log(posterior + 1e-300)).sum())),
                      'source_sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()}}
