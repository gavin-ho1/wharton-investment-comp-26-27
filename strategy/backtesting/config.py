"""Strict run specification: no missing-key fallbacks or unknown parameters."""
from pathlib import Path
import datetime as dt

import numpy as np
import yaml


class UniqueLoader(yaml.SafeLoader):
    pass


def unique_mapping(loader, node):
    pairs = loader.construct_pairs(node, deep=True)
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate config key: {key}')
        result[key] = value
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)


def fields(names, kind):
    return dict.fromkeys(names.split(), kind)


SCHEMA = {
    **fields('scope output_dir end_date decision_timezone decision_time', str),
    'max_risk_free_age_days': int, 'decision_dates': list,
    'inputs': fields('security_history fundamentals prices benchmark risk_free manifest', str),
    'screen': {**fields('exchanges security_types', list),
               **fields('annual_years max_fundamental_age_days beta_months', int),
               **fields('normalized_roe_5y_min fcf_margin_1y_min fcf_margin_5y_min equity_multiplier_max debt_equity_max quick_ratio_min quick_ratio_max beta_min beta_max normalized_pe_min normalized_pe_max revenue_growth_1y_min market_cap_min_usd', float)},
    'ranking': {**fields('top_n min_fundamental_metrics min_metrics_per_category cagr_target_years cagr_min_years momentum_lookback_days momentum_skip_days idiosyncratic_days sharpe_days drawdown_days beta_months', int),
                **fields('winsor_lower winsor_upper fundamental_clip fundamental_weight quant_weight', float),
                'category_weights': fields('Value Growth Quality Risk', float),
                'categories': fields('Value Growth Quality Risk', list),
                'quant_weights': fields('momentum idiosyncratic_volatility sharpe max_drawdown beta', float),
                'directions': fields('earnings_yield fcf_yield price_tangible_book revenue_cagr eps_cagr roa gross_profitability gross_margin sloan_accruals net_debt_ebitda equity_multiplier momentum idiosyncratic_volatility sharpe max_drawdown beta', int)},
    'allocation': {**fields('sector_script holding_script history_policy', str),
                   **fields('sector_lookback_years holding_lookback_years min_observations sector_paths sector_chunk sector_seed bates_paths bates_years bates_seed correlation_iterations correlation_paths', int),
                   **fields('min_history_fraction sector_cap sector_member_floor holding_cap holding_floor equity_risk_premium garch_max_persistence correlation_step bates_jump_z bates_ewma_lambda risk_aversion equilibrium_return_min equilibrium_return_max', float), 'views': list},
    'accounting': {**fields('initial_capital transaction_cost_bps', float), 'trading_days_per_year': int,
                   'terminal_liquidation': bool, 'fractional_positions': bool, 'distribution_policy': str},
}


def same_keys(value, expected, where):
    if not isinstance(value, dict):
        raise ValueError(f'{where}: expected a mapping')
    missing, unknown = set(expected) - set(value), set(value) - set(expected)
    if missing or unknown:
        raise ValueError(f'{where}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}')


def load(path):
    path = Path(path).resolve()
    cfg = yaml.load(path.read_text(), Loader=UniqueLoader)
    def check(value, spec, where):
        if isinstance(spec, dict):
            same_keys(value, spec, where)
            for k in spec:
                check(value[k], spec[k], where + '.' + k)
        elif spec is list:
            if not isinstance(value, list):
                raise ValueError(f'{where}: expected a list')
        elif spec is bool:
            if not isinstance(value, bool):
                raise ValueError(f'{where}: expected a boolean')
        elif spec in (int, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError(f'{where}: expected a finite number')
            if spec is int and int(value) != value:
                raise ValueError(f'{where}: expected an integer')
        elif not isinstance(value, (str, dt.date)):
            raise ValueError(f'{where}: expected a string')
    check(cfg, SCHEMA, 'config')
    if cfg['scope'] != 'systematic_stocks_only':
        raise ValueError('Only systematic_stocks_only is implemented; ETFs/manual picks are excluded')
    if cfg['accounting']['fractional_positions'] is not True or cfg['accounting']['distribution_policy'] != 'total_return_reinvestment':
        raise ValueError('This engine requires fractional positions and total_return_reinvestment')
    for key in cfg['inputs']:
        cfg['inputs'][key] = str((path.parent / cfg['inputs'][key]).resolve())
    cfg['output_dir'] = str((path.parent / cfg['output_dir']).resolve())
    for key in ['sector_script', 'holding_script']:
        cfg['allocation'][key] = str((path.parent / cfg['allocation'][key]).resolve())
    cfg['decision_dates'] = [dt.date.fromisoformat(str(x)).isoformat() for x in cfg['decision_dates']]
    cfg['end_date'] = dt.date.fromisoformat(str(cfg['end_date'])).isoformat()
    if cfg['decision_dates'] != sorted(set(cfg['decision_dates'])) or not cfg['decision_dates']:
        raise ValueError('decision_dates must be nonempty, unique and increasing')
    if cfg['decision_dates'][-1] >= cfg['end_date']:
        raise ValueError('Every decision must precede end_date')
    if cfg['max_risk_free_age_days'] < 0:
        raise ValueError('max_risk_free_age_days cannot be negative')
    r, a = cfg['ranking'], cfg['allocation']
    if a['history_policy'] != 'exclude_before_ranking':
        raise ValueError('allocation.history_policy must be exclude_before_ranking')
    if cfg['screen']['annual_years'] != 5:
        raise ValueError('Five-year screen averages require screen.annual_years=5')
    for section in ['screen', 'ranking', 'allocation', 'accounting']:
        for key, kind in SCHEMA[section].items():
            if kind is int and cfg[section][key] <= 0 and key not in ['sector_seed', 'bates_seed']:
                raise ValueError(f'{section}.{key} must be positive')
    if not 0 < a['min_history_fraction'] <= 1 or not 0 < a['garch_max_persistence'] < 1 or not 0 < a['bates_ewma_lambda'] < 1:
        raise ValueError('Invalid coverage/persistence/EWMA fractions')
    if min(a['sector_seed'], a['bates_seed']) < 0 or not 0 < a['correlation_step'] <= 1 or a['equilibrium_return_min'] > a['equilibrium_return_max']:
        raise ValueError('Invalid seed, correlation step or equilibrium-return interval')
    if r['momentum_skip_days'] >= r['momentum_lookback_days'] or r['cagr_min_years'] > r['cagr_target_years']:
        raise ValueError('Invalid ranking lookback/skip windows')
    if any(not isinstance(v, str) for v in cfg['screen']['exchanges'] + cfg['screen']['security_types']):
        raise ValueError('Exchange and security type lists must contain strings')
    expected_members = {'Value': ['earnings_yield', 'fcf_yield', 'price_tangible_book'],
                        'Growth': ['revenue_cagr', 'eps_cagr'],
                        'Quality': ['roa', 'gross_profitability', 'gross_margin', 'sloan_accruals'],
                        'Risk': ['net_debt_ebitda', 'equity_multiplier']}
    for name, expected in expected_members.items():
        if sorted(r['categories'][name]) != sorted(expected):
            raise ValueError(f'Unsupported or duplicate metric in ranking.categories.{name}')
    for view in a['views']:
        if not isinstance(view, list) or len(view) not in (3, 4) or view[0] not in ['mean', 'mean>=', 'mean<=', 'rel>=']:
            raise ValueError(f'Unsupported sector view: {view}')
    if not 0 <= r['winsor_lower'] < r['winsor_upper'] <= 1:
        raise ValueError('Invalid winsorization quantiles')
    for key in ['category_weights', 'quant_weights']:
        if min(r[key].values()) < 0 or abs(sum(r[key].values()) - 1) > 1e-12:
            raise ValueError(f'ranking.{key} must be nonnegative and sum to one')
    if min(r['fundamental_weight'], r['quant_weight']) < 0 or abs(r['fundamental_weight'] + r['quant_weight'] - 1) > 1e-12:
        raise ValueError('Fundamental and quant weights must sum to one')
    if any(v not in (-1, 1) for v in r['directions'].values()):
        raise ValueError('Metric directions must be +1 or -1')
    if not 0 <= a['holding_floor'] <= a['holding_cap'] <= 1 or not 0 < a['sector_cap'] <= 1:
        raise ValueError('Invalid allocation bounds')
    if r['top_n'] * a['holding_cap'] < 1:
        raise ValueError('top_n and holding_cap cannot fund a fully invested stock portfolio')
    if not 0 <= cfg['accounting']['transaction_cost_bps'] < 10000 or cfg['accounting']['initial_capital'] <= 0:
        raise ValueError('Invalid accounting capital/costs')
    print(f'CONFIG SOURCE: {path}\nFULLY RESOLVED CONFIG:\n' + yaml.safe_dump(cfg, sort_keys=False), flush=True)
    return cfg
