"""Fixed, independent strict schema; settings live only in strategy_config.py."""
from datetime import date
import math

SCHEMA = {'universe_policy': None, 'financial_basis': None, 'start_date': None,
 'end_date': None,
 'decision_dates': None,
 'time_zone': None,
 'initial_cash': None,
 'benchmark': None,
 'clock_ticker': None,
 'proxies': {'SPY': None, 'XLK': None, 'ITA': None},
 'pit_watch_symbols': None,
 'run_mode': None,
 'client_policy': None,
 'etf_policy': None,
 'classification_policy': None,
 'eps_policy': None,
 'fundamental_history_years': None,
 'fundamental_period': None,
 'balance_period': None,
 'quick_ratio_period': None,
 'short_term_investment_components': None,
 'filing_period': None,
 'annual_filing_period': None,
 'reference_exchange_codes': None,
 'sector_codes': {'101': None,
                  '102': None,
                  '103': None,
                  '104': None,
                  '205': None,
                  '206': None,
                  '207': None,
                  '308': None,
                  '309': None,
                  '310': None,
                  '311': None},
 'screen': {'annual_years': None,
            'max_fundamental_age_days': None,
            'normalized_roe_5y_min': None,
            'fcf_margin_1y_min': None,
            'fcf_margin_5y_min': None,
            'equity_multiplier_max': None,
            'debt_equity_max': None,
            'quick_ratio_min': None,
            'quick_ratio_max': None,
            'beta_months': None,
            'beta_min': None,
            'beta_max': None,
            'normalized_pe_min': None,
            'normalized_pe_max': None,
            'revenue_growth_1y_min': None,
            'market_cap_min_usd': None},
 'ranking': {'top_n': None, 'selection_policy': None,
             'winsor_lower': None,
             'winsor_upper': None,
             'fundamental_clip': None,
             'min_fundamental_metrics': None,
             'min_metrics_per_category': None,
             'fundamental_weight': None,
             'quant_weight': None,
             'category_weights': {'Value': None, 'Growth': None, 'Quality': None, 'Risk': None},
             'categories': {'Value': None, 'Growth': None, 'Quality': None, 'Risk': None},
             'quant_weights': {'momentum': None,
                               'idiosyncratic_volatility': None,
                               'sharpe': None,
                               'max_drawdown': None,
                               'beta': None},
             'directions': {'earnings_yield': None,
                            'fcf_yield': None,
                            'price_tangible_book': None,
                            'revenue_cagr': None,
                            'eps_cagr': None,
                            'roa': None,
                            'gross_profitability': None,
                            'gross_margin': None,
                            'sloan_accruals': None,
                            'net_debt_ebitda': None,
                            'equity_multiplier': None,
                            'momentum': None,
                            'idiosyncratic_volatility': None,
                            'sharpe': None,
                            'max_drawdown': None,
                            'beta': None},
             'cagr_target_years': None,
             'cagr_min_years': None,
             'momentum_lookback_days': None,
             'momentum_skip_days': None,
             'idiosyncratic_days': None,
             'sharpe_days': None,
             'drawdown_days': None,
             'beta_months': None},
 'allocation': {'periods_per_year': None, 'sector_drift': None, 'garch_max_iterations': None, 'correlation_eigenvalue_floor': None,
                'sector_lookback_years': None,
                'holding_lookback_years': None,
                'min_history_fraction': None,
                'min_observations': None,
                'sector_cap': None,
                'sector_member_floor': None,
                'holding_cap': None,
                'holding_floor': None,
                'equity_risk_premium': None,
                'garch_max_persistence': None,
                'correlation_iterations': None,
                'correlation_paths': None,
                'correlation_step': None,
                'sector_paths': None,
                'sector_chunk': None,
                'sector_seed': None,
                'views': None,
                'bates_paths': None,
                'bates_years': None,
                'bates_seed': None,
                'bates_jump_z': None,
                'bates_ewma_lambda': None,
                'risk_aversion': None,
                'equilibrium_return_min': None,
                'equilibrium_return_max': None,
                'proxy_cap': None,
                'proxy_floor': None,
                'forward_views': {},
                'bayes_stein_method': None},
 'execution': {'policy': None, 'daily_precise_end_time': None, 'cash_buffer': None,
               'fee_bps': None,
               'slippage_bps': None,
               'formation_deadline_minutes_before_close': None,
               'max_negative_cash': None},
 'runtime': {'candidates_per_step': None, 'progress_every_candidates': None},
 'trading_days_per_year': None}


def validate_config(cfg):
    def check(value, schema, path):
        if isinstance(schema, dict):
            if not isinstance(value, dict):
                raise ValueError(path + ": expected mapping")
            missing, unknown = set(schema)-set(value), set(value)-set(schema)
            if missing or unknown:
                raise ValueError(f"{path}: missing keys={sorted(missing)}, unknown keys={sorted(unknown)}")
            for key in schema:
                check(value[key], schema[key], path + "." + key)
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError(path + ": nonfinite value")
    check(cfg, SCHEMA, "CONFIG")
    if date.fromisoformat(cfg['start_date']) >= date.fromisoformat(cfg['end_date']):
        raise ValueError("start_date must precede end_date")
    ds = [date.fromisoformat(x) for x in cfg['decision_dates']]
    if ds != sorted(set(ds)) or not ds or ds[0] < date.fromisoformat(cfg['start_date']) or ds[-1] >= date.fromisoformat(cfg['end_date']):
        raise ValueError("decision_dates must be ordered, unique and within the run")
    if cfg['run_mode'] not in {'preflight','backtest'}:
        raise ValueError('run_mode must be preflight or backtest')
    if cfg['universe_policy']!='historical_fundamental_universe_no_reference_filters':
        raise ValueError('Unsupported universe_policy; current reference fields cannot gate historical membership')
    if cfg['financial_basis']!='reported_twelve_month_feed_with_matching_balance':
        raise ValueError('Unsupported financial_basis')
    if not isinstance(cfg['pit_watch_symbols'],list) or not cfg['pit_watch_symbols'] or any(not isinstance(x,str) or not x for x in cfg['pit_watch_symbols']):
        raise ValueError('pit_watch_symbols must be an explicit nonempty ticker list')
    if cfg['client_policy'] != 'neutral_market_within_SPY' or cfg['etf_policy'] != 'SPY_proxy_no_ETF_factor_ranking':
        raise ValueError("Unsupported client/ETF policy; no historical personalized picks or ETF ranking implemented")
    if cfg['classification_policy'] != 'vendor_snapshot_not_independently_certified':
        raise ValueError("Historical classifications have not been independently certified")
    if cfg['eps_policy'] != 'omit_EPS_factor_for_split_affected_windows':
        raise ValueError("EPS split convention unverified; split-affected EPS growth must be omitted")
    if cfg['quick_ratio_period']!='OneYear':
        raise ValueError('quick_ratio_period must be the explicit vendor OneYear field')
    expected_components={'OtherShortTermInvestments','ShortTermInvestmentsAvailableForSale','ShortTermInvestmentsHeldToMaturity','ShortTermInvestmentsTrading'}
    if set(cfg['short_term_investment_components'])!=expected_components or len(cfg['short_term_investment_components'])!=4:
        raise ValueError('Expected all four non-overlapping short-term investment components')
    for key in ['filing_period','annual_filing_period','fundamental_period','balance_period']:
        if cfg[key]!='TwelveMonths':
            raise ValueError(key+': expected consistently dated TwelveMonths feed')
    if cfg['execution']['daily_precise_end_time'] is not True:
        raise ValueError('Daily bars must end on their actual session date')
    if type(cfg['allocation']['periods_per_year']) is not int or cfg['allocation']['periods_per_year']!=1:
        raise ValueError('allocation.periods_per_year must be 1 for annual scenarios')
    if cfg['allocation']['sector_drift']!='capm':
        raise ValueError('allocation.sector_drift must be capm')
    if cfg['allocation']['forward_views']:
        raise ValueError("Ticker-specific forward views are not supported in this historical variant")
    if cfg['allocation']['bayes_stein_method'] != 'jorion':
        raise ValueError("Expected the original Jorion estimator")
    if cfg['clock_ticker'] in cfg['proxies']:
        raise ValueError('clock_ticker must be a separate untraded clock symbol')
    if cfg['execution']['policy'] != 'next_session_common_hourly_close':
        raise ValueError('Unsupported execution policy')
    if cfg['benchmark'] not in cfg['proxies'] or len(cfg['proxies']) != 3:
        raise ValueError("Expected three proxy holdings including benchmark")
    if cfg['ranking']['selection_policy'] not in {'up_to_top_n','require_top_n'}:
        raise ValueError('ranking.selection_policy must be up_to_top_n or require_top_n')
    integer_groups={'ranking':['top_n','min_fundamental_metrics','min_metrics_per_category','cagr_target_years','cagr_min_years','momentum_lookback_days','momentum_skip_days','idiosyncratic_days','sharpe_days','drawdown_days','beta_months'],
        'screen':['annual_years','max_fundamental_age_days','beta_months'],
        'allocation':['sector_lookback_years','holding_lookback_years','min_observations','sector_paths','sector_chunk','correlation_iterations','correlation_paths','bates_paths','bates_years','garch_max_iterations']}
    for group,keys in integer_groups.items():
        for key in keys:
            value=cfg[group][key]
            if type(value) is not int or value<=0:
                raise ValueError(group+'.'+key+' must be a positive integer')
    if type(cfg['trading_days_per_year']) is not int or cfg['trading_days_per_year']<=0:
        raise ValueError('trading_days_per_year must be a positive integer')
    for key in ['sector_seed','bates_seed']:
        if type(cfg['allocation'][key]) is not int or cfg['allocation'][key]<0:
            raise ValueError('allocation.'+key+' must be a nonnegative integer')
    if not 0<cfg['allocation']['correlation_eigenvalue_floor']<1:
        raise ValueError('Invalid correlation eigenvalue floor')
    if not 0<cfg['allocation']['garch_max_persistence']<1 or not 0<cfg['allocation']['bates_ewma_lambda']<1:
        raise ValueError('GARCH persistence and EWMA lambda must lie strictly between zero and one')
    for key in ['candidates_per_step','progress_every_candidates']:
        value=cfg['runtime'][key]
        if isinstance(value,bool) or not isinstance(value,int) or value<=0:
            raise ValueError('runtime.'+key+' must be a positive integer')
    a, e, r = cfg['allocation'], cfg['execution'], cfg['ranking']
    if not 0 <= e['cash_buffer'] < .1 or e['fee_bps'] < 0 or e['slippage_bps'] < 0:
        raise ValueError("Invalid execution costs/buffer")
    if not 0 < a['holding_floor'] <= a['holding_cap'] <= a['sector_cap'] <= 1 or not 0 < a['proxy_floor'] <= a['proxy_cap'] <= 1:
        raise ValueError("Invalid position/sector bounds")
    if not 0 < a['min_history_fraction'] <= 1:
        raise ValueError("Invalid history coverage threshold")
    for key in ['category_weights', 'quant_weights']:
        if abs(sum(r[key].values())-1) > 1e-10:
            raise ValueError("ranking."+key+" must sum to one")
    if abs(r['fundamental_weight']+r['quant_weight']-1) > 1e-10:
        raise ValueError("Fundamental/quant weights must sum to one")
    if r['top_n'] <= 0 or a['sector_paths'] <= 0 or a['sector_chunk'] <= 0 or a['bates_paths'] <= 0:
        raise ValueError("Counts must be positive")
    for view in a['views']:
        if len(view) != 4 or view[0] != 'rel>=' or not math.isfinite(view[3]):
            raise ValueError("Only explicit relative-return EP views are supported")
    return cfg
