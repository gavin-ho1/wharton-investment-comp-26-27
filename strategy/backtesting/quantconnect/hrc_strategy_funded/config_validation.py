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
 'proxies': {'SPY': None},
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
                'min_observations': None, 'joint_history_policy': None,
                'optimizer': {'joint_attempts': None, 'seed': None, 'joint_max_iterations': None,
                              'joint_ftol': None, 'constraint_tolerance': None,
                              'entropy_max_iterations': None, 'entropy_ftol': None,
                              'entropy_gtol': None, 'entropy_max_line_search': None},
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
 'execution': {'policy': None, 'daily_precise_end_time': None, 'valuation_policy': None,
               'max_mark_age_hours': None, 'final_max_mark_age_hours': None, 'cash_buffer': None, 'quantity_mode': None, 'quantity_step': None,
               'fee_bps': None,
               'slippage_bps': None,
               'formation_deadline_minutes_before_close': None,
               'max_negative_cash': None},
 'runtime': {'candidates_per_step': None, 'max_candidates_per_step': None,
             'step_budget_seconds': None, 'progress_every_candidates': None},
 'trading_days_per_year': None}

SCHEMA.update({'client': {'identity_policy': None,
            'market_cap_min_usd': None,
            'max_report_age_days': None,
            'min_history_fraction': None,
            'minimum_holdings': None,
            'minimum_observations': None,
            'price_window_observations': None,
            'score_required': None,
            'selection_policy': None,
            'top_n': None},
 'defense': {'beta_days': None,
             'etfs': None,
             'large_company_pool': None,
             'market_cap_min_usd': None,
             'min_history_fraction': None,
             'minimum_holdings': None,
             'minimum_observations': None,
             'price_window_observations': None,
             'selection_policy': None,
             'top_n': None},
 'theme': {'industry_group_filters': {'hardware': None},
           'exclude_largest_cap_fraction': None,
           'growth_weight': None,
           'history_years': None,
           'market_cap_max_usd': None,
           'market_cap_min_usd': None,
           'maximum_snapshot_age_days': None,
           'membership_lookback_days': None,
           'min_history_fraction': None,
           'minimum_observations': None,
           'minimum_per_theme': None,
           'missing_growth_percentile': None,
           'missing_growth_policy': None,
           'momentum_lookback_days': None,
           'momentum_skip_days': None,
           'momentum_weight': None,
           'policy': None,
           'price_window_observations': None,
           'publication_buffer_days': None,
           'themes': {'chips': {'etfs': None, 'top_n': None},
                      'cloud': {'etfs': None, 'top_n': None},
                      'hardware': {'etfs': None, 'top_n': None},
                      'infrastructure': {'etfs': None, 'top_n': None},
                      'power': {'etfs': None, 'top_n': None}}}})

SCHEMA['funding']={'timing':None,'investment_policy':None,'nav_credit_tolerance_usd':None,'schedule':None}

SCHEMA['identity_bridges']=None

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
    if cfg['decision_dates'][0]!=cfg['start_date']:
        raise ValueError('decision_dates[0] must equal start_date; earlier cash-only start is unsupported')
    if cfg['run_mode'] not in {'preflight','backtest'}:
        raise ValueError('run_mode must be preflight or backtest')
    if cfg['universe_policy']!='historical_fundamental_universe_no_reference_filters':
        raise ValueError('Unsupported universe_policy; current reference fields cannot gate historical membership')
    if cfg['financial_basis']!='reported_twelve_month_feed_with_matching_balance':
        raise ValueError('Unsupported financial_basis')
    if not isinstance(cfg['pit_watch_symbols'],list) or not cfg['pit_watch_symbols'] or any(not isinstance(x,str) or not x for x in cfg['pit_watch_symbols']):
        raise ValueError('pit_watch_symbols must be an explicit nonempty ticker list')
    if cfg['client_policy'] != 'historical_HRC_top_score_client_selection' or cfg['etf_policy'] != 'SPY_proxy_no_ETF_factor_ranking':
        raise ValueError("Expected historical HRC client selection and SPY broad ETF proxy")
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
    if cfg['execution']['quantity_mode']!='whole_shares':
        raise ValueError('Wrong execution.quantity_mode for this variant')
    step=cfg['execution']['quantity_step']
    if isinstance(step,bool) or not isinstance(step,(int,float)) or not math.isfinite(step) or not 0<step<=1:
        raise ValueError('Invalid execution.quantity_step')
    if cfg['execution']['quantity_mode']=='whole_shares' and step!=1:
        raise ValueError('Whole-share variant requires quantity_step=1')
    if cfg['execution']['quantity_mode']=='fractional_research' and step>=1:
        raise ValueError('Fractional research requires quantity_step<1')
    if cfg['execution']['valuation_policy']!='observed_mark_with_staleness_audit':
        raise ValueError('Unsupported execution.valuation_policy')
    for key in ['max_mark_age_hours','final_max_mark_age_hours']:
        v=cfg['execution'][key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0:
            raise ValueError('execution.'+key+' must be finite and positive')
    if cfg['execution']['final_max_mark_age_hours']>cfg['execution']['max_mark_age_hours']:
        raise ValueError('Final mark age must not exceed regular mark age')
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
    if cfg['benchmark'] not in cfg['proxies'] or len(cfg['proxies']) != 1:
        raise ValueError("Expected SPY as the sole traded proxy holding including benchmark")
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
    for key in ['candidates_per_step','max_candidates_per_step','progress_every_candidates']:
        value=cfg['runtime'][key]
        if isinstance(value,bool) or not isinstance(value,int) or value<=0:
            raise ValueError('runtime.'+key+' must be a positive integer')
    if cfg['runtime']['max_candidates_per_step'] < cfg['runtime']['candidates_per_step'] or (isinstance(cfg['runtime']['step_budget_seconds'],bool) or not isinstance(cfg['runtime']['step_budget_seconds'],(int,float)) or not 0 < cfg['runtime']['step_budget_seconds'] < 60):
        raise ValueError('Invalid runtime batch capacity/time budget')
    if cfg['allocation']['joint_history_policy'] != 'complete_recent_window':
        raise ValueError('Unsupported allocation.joint_history_policy')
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
    known_sleeves=set(cfg['sector_codes'].values())|set(cfg['proxies'].values())
    if not isinstance(a['views'],list):
        raise ValueError('allocation.views must be a list')
    for view in a['views']:
        if not isinstance(view,(list,tuple)) or len(view) != 4 or view[0] != 'rel>=' or not math.isfinite(view[3]):
            raise ValueError("Only explicit relative-return EP views are supported")
        if view[1] not in known_sleeves or view[2] not in known_sleeves or view[1]==view[2]:
            raise ValueError('EP view must reference two different known sleeve names')
    def numeric(value,path):
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError(path+': expected finite number')
        return value
    if numeric(cfg['initial_cash'],'initial_cash')<=0:
        raise ValueError('initial_cash must be positive')
    if cfg['time_zone']!='America/New_York':
        raise ValueError('time_zone must match US equity/execution clock: America/New_York')
    if numeric(e['max_negative_cash'],'execution.max_negative_cash')<0:
        raise ValueError('execution.max_negative_cash must be nonnegative')
    if type(e['formation_deadline_minutes_before_close']) is not int or not 1<=e['formation_deadline_minutes_before_close']<210:
        raise ValueError('Invalid formation_deadline_minutes_before_close')
    if not numeric(a['equilibrium_return_min'],'allocation.equilibrium_return_min')<numeric(a['equilibrium_return_max'],'allocation.equilibrium_return_max'):
        raise ValueError('equilibrium_return_min must be below equilibrium_return_max')
    if not 0<numeric(a['correlation_step'],'allocation.correlation_step')<=1:
        raise ValueError('Invalid correlation_step')
    if not 0<=numeric(r['winsor_lower'],'ranking.winsor_lower')<numeric(r['winsor_upper'],'ranking.winsor_upper')<=1:
        raise ValueError('Invalid winsorization quantiles')
    for key in ['risk_aversion','bates_jump_z','sector_member_floor']:
        if numeric(a[key],'allocation.'+key)<=0:
            raise ValueError('allocation.'+key+' must be positive')
    numeric(a['equity_risk_premium'],'allocation.equity_risk_premium')
    if numeric(r['fundamental_clip'],'ranking.fundamental_clip')<=0:
        raise ValueError('ranking.fundamental_clip must be positive')
    optimizer=cfg['allocation']['optimizer']
    for key in ['joint_attempts','joint_max_iterations','entropy_max_iterations','entropy_max_line_search']:
        if type(optimizer[key]) is not int or optimizer[key]<=0:
            raise ValueError('allocation.optimizer.'+key+' must be a positive integer')
    if type(optimizer['seed']) is not int or optimizer['seed']<0:
        raise ValueError('Invalid allocation.optimizer.seed')
    for key in ['joint_ftol','constraint_tolerance','entropy_ftol','entropy_gtol']:
        if not 0<optimizer[key]<1:
            raise ValueError('Invalid allocation.optimizer.'+key)
    client,theme,defense=cfg['client'],cfg['theme'],cfg['defense']
    if client['score_required']!=100 or client['identity_policy']!='exact_normalized_issuer_name_no_parent_promotion':
        raise ValueError('Unsupported HRC score/identity policy')
    if client['selection_policy']!='largest_historical_market_cap':raise ValueError('Unsupported client selection policy')
    if theme['industry_group_filters'] != {'hardware': [31120]}:
        raise ValueError('Expected explicit hardware industry-group filter 31120')
    if theme['policy']!='historical_constituents_growth_candidates':raise ValueError('Unsupported theme policy')
    if theme['missing_growth_policy']!='neutral_percentile' or not 0<=theme['missing_growth_percentile']<=1:
        raise ValueError('Explicit neutral missing-growth percentile required')
    if defense['selection_policy']!='lowest_beta_among_largest_candidates':raise ValueError('Unsupported defense policy')
    groups=[(client,['top_n','minimum_holdings','max_report_age_days','price_window_observations','minimum_observations']),
            (theme,['membership_lookback_days','publication_buffer_days','maximum_snapshot_age_days','minimum_per_theme','price_window_observations','history_years','momentum_lookback_days','momentum_skip_days','minimum_observations']),
            (defense,['top_n','minimum_holdings','large_company_pool','beta_days','price_window_observations','minimum_observations'])]
    for obj,keys in groups:
        for key in keys:
            if type(obj[key]) is not int or obj[key]<=0:raise ValueError('Invalid discretionary integer: '+key)
    for name,obj in [('client',client),('theme',theme),('defense',defense)]:
        if not 0<obj['min_history_fraction']<=1 or obj['minimum_observations']<cfg['allocation']['min_observations'] or obj['price_window_observations']<=obj['minimum_observations']:
            raise ValueError('Invalid discretionary price coverage: '+name)
        if not obj['market_cap_min_usd']>0:raise ValueError('Invalid discretionary size floor: '+name)
    if client['minimum_holdings']>client['top_n'] or not defense['minimum_holdings']<=defense['top_n']<=defense['large_company_pool']:
        raise ValueError('Discretionary minimum/target/pool mismatch')
    if not defense['etfs'] or any(not isinstance(t,str) or not t for t in defense['etfs']):raise ValueError('Explicit defense ETF membership sources required')
    if theme['membership_lookback_days']<=theme['publication_buffer_days']:raise ValueError('No historical membership window')
    if not theme['market_cap_min_usd']<theme['market_cap_max_usd'] or not 0<=theme['exclude_largest_cap_fraction']<1:
        raise ValueError('Invalid thematic size bounds')
    if abs(theme['growth_weight']+theme['momentum_weight']-1)>1e-10 or min(theme['growth_weight'],theme['momentum_weight'])<0:
        raise ValueError('Thematic score weights must be nonnegative and sum to one')
    for name,spec in theme['themes'].items():
        if type(spec['top_n']) is not int or spec['top_n']<theme['minimum_per_theme'] or not spec['etfs'] or any(not isinstance(t,str) or not t for t in spec['etfs']):
            raise ValueError('Invalid theme specification: '+name)
    from funding import validate_funding
    validate_funding(cfg)
    validate_identity_bridges(cfg)
    return cfg


RELEASE_ID = '2026-11-30-identity-bridge2'

def validate_identity_bridges(cfg):
    rules=cfg['identity_bridges']
    if not isinstance(rules,list):raise ValueError('identity_bridges must be a list')
    required={'from_sid','from_label','to_sid','to_label','announced_date','effective_date',
              'share_ratio','issuer_cik','evidence_url','cash_tolerance_usd','nav_tolerance_usd','quantity_tolerance'}
    seen=set()
    for rule in rules:
        if not isinstance(rule,dict):raise ValueError('identity_bridges rule must be a dictionary')
        if set(rule)!=required:
            raise ValueError('identity_bridges: missing='+str(sorted(required-set(rule)))+' unknown='+str(sorted(set(rule)-required)))
        for key in ['announced_date','effective_date']:
            if date.fromisoformat(rule[key]).isoformat()!=rule[key]:raise ValueError('Noncanonical bridge date: '+key)
        if not rule['announced_date']<=rule['effective_date']:
            raise ValueError('Bridge cannot use a name before its public announcement')
        if not cfg['decision_dates'][-1]<rule['effective_date']<=cfg['end_date']:
            raise ValueError('This bridge only supports renames after the final annual formation')
        if rule['share_ratio']!=1.0:raise ValueError('Only one-for-one same-issuer renames are supported')
        for key in ['from_sid','from_label','to_sid','to_label','issuer_cik','evidence_url']:
            if not isinstance(rule[key],str) or not rule[key].strip():raise ValueError('Missing identity bridge '+key)
        if rule['from_sid']==rule['to_sid'] or rule['from_sid'] in seen:
            raise ValueError('Bridge identities must be distinct and source unique')
        seen.add(rule['from_sid'])
        if not rule['evidence_url'].startswith('https://www.sec.gov/Archives/'):
            raise ValueError('Bridge requires explicit SEC issuer evidence')
        for key in ['cash_tolerance_usd','nav_tolerance_usd','quantity_tolerance']:
            value=rule[key]
            if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value) or value<=0:
                raise ValueError('Invalid identity bridge tolerance: '+key)
