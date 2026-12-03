"""Historical ETF membership defines candidates, not traded ETF exposures.
Growth and momentum selection uses only pre-formation observations. No winner list.
"""
import math
import numpy as np
import pandas as pd
from fundamentals import metadata,check_statement_dates,number,MissingData,stamp


def historical_members(series,cutoff,theme_cfg):
    if isinstance(series,(pd.Series,pd.DataFrame)) and series.empty:
        raise RuntimeError('No historical ETF constituent data in requested window; empty '+type(series).__name__)
    if not isinstance(series,pd.Series):
        raise RuntimeError('Expected ETF universe history Series; check account access/API binding')
    latest=None;members={};seen={}
    safe_end=cutoff-pd.Timedelta(days=theme_cfg['publication_buffer_days'])
    for key,rows in series.items():
        observed=pd.Timestamp(key[-1] if isinstance(key,tuple) else key).tz_localize(None)
        if observed>=safe_end:continue
        parsed={}
        for row in rows:
            end=pd.Timestamp(row.end_time).tz_localize(None)
            if end>=safe_end:raise RuntimeError('ETF constituent observation violates historical publication buffer')
            weight=row.weight
            if weight is None or not math.isfinite(float(weight)) or float(weight)<=0:continue
            symbol=row.symbol
            parsed[str(symbol.id)]=symbol
        # Empty/all-invalid responses are not usable membership snapshots.
        # Match the coverage probe: preserve the latest NONEMPTY dated snapshot,
        # and still apply the existing strict maximum-age/publication rules.
        if parsed:
            identifiers=set(parsed)
            if observed in seen and seen[observed]!=identifiers:
                raise RuntimeError('Conflicting same-date ETF membership snapshot: '+str(observed))
            seen[observed]=identifiers
        if parsed and (latest is None or observed>latest):
            latest=observed;members=parsed
    if latest is None or not members:raise RuntimeError('No dated ETF constituents before '+str(safe_end.date()))
    if (cutoff-latest).days>theme_cfg['maximum_snapshot_age_days']:
        raise RuntimeError('Stale thematic ETF membership snapshot')
    return members,latest


def investable_prices(prices,market,cutoff,settings):
    if prices.empty or market.empty or prices.index.max()>=cutoff or market.index.max()>=cutoff:
        raise ValueError('Discretionary selection received future/empty prices')
    window=market.tail(settings['price_window_observations'])
    if len(window)!=settings['price_window_observations']:raise MissingData('insufficient_benchmark_window')
    aligned=prices.reindex(window.index)
    if aligned.notna().mean()<settings['min_history_fraction'] or len(aligned.pct_change(fill_method=None).dropna())<settings['minimum_observations']:
        raise MissingData('insufficient_discretionary_price_history')
    return aligned


def theme_snapshot(row,cfg,cutoff):
    cap=number(row,'MarketCap',None);t=cfg['theme']
    if not t['market_cap_min_usd']<cap<t['market_cap_max_usd']:raise MissingData('theme_size_failed')
    out={'period_end':None,'available_at':None,'revenue':np.nan,'market_cap':cap}
    try:
        end,released,_=metadata(row,cfg,cutoff)
        p=cfg['fundamental_period']
        if stamp(row,'FinancialStatements.IncomeStatement.PeriodEndingDate',p)!=end:
            raise MissingData('theme_income_period_mismatch')
        income_release=stamp(row,'FinancialStatements.IncomeStatement.ISFileDate',p)
        if income_release>=cutoff or income_release<end:raise MissingData('theme_income_not_available')
        revenue=number(row,'FinancialStatements.IncomeStatement.TotalRevenue',p)
        if revenue>0:out.update(period_end=end,available_at=released,revenue=revenue)
    except MissingData:pass
    return out


def theme_features(current,history,prices,market,cutoff,cfg):
    t=cfg['theme'];investable_prices(prices,market,cutoff,t);observations={};growth=np.nan
    for row in history:
        observed=pd.Timestamp(row.EndTime).normalize()
        if observed>=cutoff:continue
        try:
            end,released,_=metadata(row,cfg,observed)
            if stamp(row,'FinancialStatements.IncomeStatement.PeriodEndingDate',cfg['fundamental_period'])!=end:continue
            income_release=stamp(row,'FinancialStatements.IncomeStatement.ISFileDate',cfg['fundamental_period'])
            if income_release>=observed or income_release<end:continue
            if end not in observations:observations[end]=number(row,'FinancialStatements.IncomeStatement.TotalRevenue',cfg['fundamental_period'])
        except MissingData:continue
    if current['period_end'] is not None and np.isfinite(current['revenue']):
        target=current['period_end']-pd.DateOffset(years=1)
        candidates=[(end,rev) for end,rev in observations.items() if abs((end-target).days)<=45 and rev>0]
        if candidates:
            end,previous=min(candidates,key=lambda x:(abs((x[0]-target).days),x[0]))
            growth=current['revenue']/previous-1
    recent=prices.reindex(market.index).tail(t['momentum_lookback_days']+1)
    if len(recent)!=t['momentum_lookback_days']+1 or recent.isna().any():raise MissingData('theme_insufficient_momentum')
    momentum=recent.iloc[-1-t['momentum_skip_days']]/recent.iloc[0]-1
    return {'revenue_growth':float(growth),'momentum':float(momentum),'market_cap':current['market_cap']}


def defense_features(prices,market,cutoff,cfg):
    settings=cfg['defense'];investable_prices(prices,market,cutoff,settings)
    pair=pd.concat([prices.pct_change(fill_method=None),market.pct_change(fill_method=None)],axis=1).tail(settings['beta_days'])
    if len(pair)!=settings['beta_days'] or pair.isna().any().any() or pair.iloc[:,1].var()<=0:
        raise MissingData('insufficient_defense_beta_history')
    beta=pair.iloc[:,0].cov(pair.iloc[:,1])/pair.iloc[:,1].var()
    return {'market_beta':float(beta)}


def select_defense(rows,cfg):
    frame=pd.DataFrame(rows);d=cfg['defense']
    if frame.empty:raise RuntimeError('No historical defense candidates passing investability checks')
    pool=frame.sort_values(['market_cap','security_id'],ascending=[False,True]).drop_duplicates('company_id').head(d['large_company_pool'])
    selected=pool.sort_values(['market_beta','market_cap','security_id'],ascending=[True,False,True]).head(d['top_n'])
    if len(selected)<d['minimum_holdings']:raise RuntimeError('Insufficient defense holdings')
    return selected.set_index('security_id')


def select_themes(rows,cfg):
    frame=pd.DataFrame(rows)
    if frame.empty:raise RuntimeError('No thematic stock candidates after historical data checks')
    selected=[];used=set();diagnostics={};t=cfg['theme']
    for theme,spec in t['themes'].items():
        group=frame[frame.themes.map(lambda v:theme in v)].copy()
        # Size bound is relative to the historical candidate pool, never today's cap.
        if len(group)>spec['top_n']:
            ceiling=group.market_cap.quantile(1-t['exclude_largest_cap_fraction'])
            group=group[group.market_cap<=ceiling]
        if not group.empty:
            group['theme_score']=(group.revenue_growth.rank(pct=True).fillna(t['missing_growth_percentile'])*t['growth_weight']+
                                  group.momentum.rank(pct=True)*t['momentum_weight'])
            group=group.sort_values(['theme_score','security_id'],ascending=[False,True])
            group=group.drop_duplicates('company_id')
        chosen=group[~group.company_id.isin(used)].head(spec['top_n']) if not group.empty else group
        if len(chosen)<t['minimum_per_theme']:
            raise RuntimeError('Insufficient dated thematic companies for '+theme+'; no ETF/winner-list fallback')
        for rec in chosen.to_dict('records'):
            rec['selected_theme']=theme;selected.append(rec);used.add(rec['company_id'])
        diagnostics[theme]={'eligible':len(group),'selected':len(chosen),'requested':spec['top_n']}
    return pd.DataFrame(selected).set_index('security_id'),diagnostics


RELEASE_ID = '2026-11-30-identity-bridge2'
