"""Strict dated Morningstar adapter. Missing fields are exclusions, never zeroes."""
from datetime import datetime
import math
import numpy as np
import pandas as pd
from factor_math import ratio, beta, cagr


class MissingData(ValueError):
    pass


def value(row,path,period):
    try:
        obj=row
        for part in path.split('.'):
            obj=getattr(obj,part)
        if period is not None:
            if not obj.HasPeriodValue(period):
                raise MissingData('missing_period:'+path)
            obj=obj.GetPeriodValue(period)
        return obj
    except MissingData:
        raise
    except AttributeError as exc:
        raise RuntimeError('API property missing:'+path) from exc
    except Exception as exc:
        raise RuntimeError('API access error:'+path) from exc


def number(row,path,period):
    obj=value(row,path,period)
    if obj is None:
        raise MissingData('missing_value:'+path)
    try:
        result=float(obj)
    except (TypeError,ValueError,OverflowError) as exc:
        raise MissingData('invalid_number:'+path) from exc
    if not math.isfinite(result):
        raise MissingData('nonfinite:'+path)
    return result


def optional_number(row,path,period):
    """Absent optional rank input stays NaN, never an invented zero."""
    try:
        return number(row,path,period)
    except MissingData:
        return np.nan


def capex_cash_outflow(reported_capex):
    """Canonical signed outflow for this gross-spending field, not asset-sale proceeds."""
    if not math.isfinite(reported_capex):
        raise MissingData('nonfinite_capital_expenditure')
    return -abs(reported_capex)


def stamp(row,path,period):
    raw=value(row,path,period)
    try:
        t=pd.Timestamp(raw)
    except (TypeError,ValueError):
        # Python.net DateTime conversion, explicitly the same date property.
        try:
            t=pd.Timestamp(datetime(raw.Year,raw.Month,raw.Day))
        except Exception as exc:
            raise MissingData('invalid_date:'+path) from exc
    if pd.isna(t) or t.year<1990:
        raise MissingData('missing_date:'+path)
    return t.normalize()


def metadata(row,cfg,cutoff):
    return dated_metadata(row,cfg['filing_period'],cutoff,cfg['screen']['max_fundamental_age_days'])


def dated_metadata(row,p,cutoff,max_age):
    fs='FinancialStatements.'
    end=stamp(row,fs+'PeriodEndingDate',p)
    released=stamp(row,fs+'FileDate',p)

    if released>=cutoff or end>=cutoff or released<end:
        raise MissingData('unavailable_or_invalid_filing_date')
    if (cutoff-end).days>max_age:
        raise MissingData('stale_statement')
    form=str(value(row,fs+'FormType',p))
    return end,released,form


def check_statement_dates(row,cfg,cutoff,end):
    """Validate EACH numeric statement feed, not the global date against itself."""
    for family,file_field,period in [('IncomeStatement','ISFileDate',cfg['fundamental_period']),
        ('CashFlowStatement','CFFileDate',cfg['fundamental_period']),
        ('BalanceSheet','BSFileDate',cfg['balance_period'])]:
        base='FinancialStatements.'+family+'.'
        if stamp(row,base+'PeriodEndingDate',period)!=end:
            raise MissingData('unmatched_component_period:'+family)
        released=stamp(row,base+file_field,period)
        if released>=cutoff or released<end:
            raise MissingData('unavailable_component_filing:'+family)


def snapshot(row,cfg,cutoff):
    end,released,form=metadata(row,cfg,cutoff)
    check_statement_dates(row,cfg,cutoff,end)
    income='FinancialStatements.IncomeStatement.'
    cash='FinancialStatements.CashFlowStatement.'
    balance='FinancialStatements.BalanceSheet.'
    p,b=cfg['fundamental_period'],cfg['balance_period']
    # Require balance-sheet metadata to refer to the same fiscal end as flows.
    bend=stamp(row,'FinancialStatements.PeriodEndingDate',b)
    brelease=stamp(row,'FinancialStatements.FileDate',b)
    if bend!=end or brelease>=cutoff:
        raise MissingData('unmatched_balance_and_flow_period')


    required={'normalized_net_income':(income+'NormalizedIncome',p),
        'revenue':(income+'TotalRevenue',p),'operating_cash_flow':(cash+'OperatingCashFlow',p),
        'capital_expenditures':(cash+'CapitalExpenditure',p),
        'assets':(balance+'TotalAssets',b),'equity':(balance+'TotalEquity',b),
        'total_debt':(balance+'TotalDebt',b)}
    optional={'net_income':(income+'NetIncome',p),'gross_profit':(income+'GrossProfit',p),
        'ebitda':(income+'EBITDA',p),'cash':(balance+'CashAndCashEquivalents',b),
        'tangible_book':(balance+'TangibleBookValue',b)}
    out={name:number(row,path,period) for name,(path,period) in required.items()}
    out.update({name:optional_number(row,path,period) for name,(path,period) in optional.items()})
    out['quick_ratio']=number(row,'OperationRatios.QuickRatio',cfg['quick_ratio_period'])
    components=[optional_number(row,balance+name,b) for name in cfg['short_term_investment_components']]
    out['short_term_investments']=sum(components) if np.isfinite(components).all() else np.nan

    out['capital_expenditures']=capex_cash_outflow(out['capital_expenditures'])
    out.update(period_end=end,available_at=released,form=form)
    return out


def cheap_screen(row,cfg,cutoff):
    """Only conjunctive current hard filters. Never cap candidates by today's rank."""
    s=cfg['screen']; p,b=cfg['fundamental_period'],cfg['balance_period']


    cap=number(row,'MarketCap',None)
    if cap<=s['market_cap_min_usd']:
        return False
    end,_,_=metadata(row,cfg,cutoff)
    check_statement_dates(row,cfg,cutoff,end)
    inc=number(row,'FinancialStatements.IncomeStatement.NormalizedIncome',p)
    rev=number(row,'FinancialStatements.IncomeStatement.TotalRevenue',p)
    ocf=number(row,'FinancialStatements.CashFlowStatement.OperatingCashFlow',p)
    capex=number(row,'FinancialStatements.CashFlowStatement.CapitalExpenditure',p)
    capex=capex_cash_outflow(capex)
    bs='FinancialStatements.BalanceSheet.'
    assets=number(row,bs+'TotalAssets',b); equity=number(row,bs+'TotalEquity',b)
    debt=number(row,bs+'TotalDebt',b)
    quick=number(row,'OperationRatios.QuickRatio',cfg['quick_ratio_period'])
    return (cap>s['market_cap_min_usd'] and s['normalized_pe_min']<ratio(cap,inc)<s['normalized_pe_max']
        and ratio(ocf+capex,rev)>s['fcf_margin_1y_min'] and ratio(assets,equity)<s['equity_multiplier_max']
        and ratio(debt,equity)<s['debt_equity_max'] and s['quick_ratio_min']<quick<s['quick_ratio_max'])


def check_balance_date(row,cfg,cutoff,end):
    b=cfg['balance_period']
    check_statement_dates(row,cfg,cutoff,end)
    if (stamp(row,'FinancialStatements.PeriodEndingDate',b)!=end or
            stamp(row,'FinancialStatements.FileDate',b)>=cutoff):
        raise MissingData('unmatched_balance_and_flow_period')


def reference_snapshot(row,cfg,cutoff):
    """Only inputs needed for year-ago same-basis revenue growth and average total assets."""
    end,released,form=metadata(row,cfg,cutoff)
    check_balance_date(row,cfg,cutoff,end)
    return {'period_end':end,'available_at':released,'form':form,
        'revenue':number(row,'FinancialStatements.IncomeStatement.TotalRevenue',cfg['fundamental_period']),
        'assets':number(row,'FinancialStatements.BalanceSheet.TotalAssets',cfg['balance_period'])}


def annual_snapshot(row,cfg,cutoff):
    """Annual financials only when all twelve-month component endpoints coincide."""
    end,released,form=dated_metadata(row,cfg['annual_filing_period'],cutoff,
                                   cfg['screen']['max_fundamental_age_days'])
    if form not in {'10-K','10-K/A'}:
        raise MissingData('not_an_annual_filing')
    check_balance_date(row,cfg,cutoff,end)
    p=cfg['fundamental_period']
    fields={'normalized_net_income':('FinancialStatements.IncomeStatement.NormalizedIncome',p),
        'revenue':('FinancialStatements.IncomeStatement.TotalRevenue',p),
        'operating_cash_flow':('FinancialStatements.CashFlowStatement.OperatingCashFlow',p),
        'capital_expenditures':('FinancialStatements.CashFlowStatement.CapitalExpenditure',p),
        'equity':('FinancialStatements.BalanceSheet.TotalEquity',cfg['balance_period'])}
    out={name:(number(row,path,period) if name=='equity' else optional_number(row,path,period))
         for name,(path,period) in fields.items()}
    if np.isfinite(out['capital_expenditures']):
        out['capital_expenditures']=capex_cash_outflow(out['capital_expenditures'])



    out['diluted_eps']=np.nan
    try:
        if (stamp(row,'EarningReports.PeriodEndingDate',p)==end and
                stamp(row,'EarningReports.FileDate',p)<cutoff):
            out['diluted_eps']=number(row,'EarningReports.DilutedEPS',p)
    except MissingData:
        pass
    out.update(period_end=end,available_at=released,form=form)
    return out


def collect_statements(history,cfg,cutoff):
    """Capture primitives for distinct dated filings, never future observations."""
    annual,periods={},{}
    seen_annual,seen_reference=set(),set()
    counts={}
    for row in history:
        observation=pd.Timestamp(row.EndTime).normalize()
        if observation>=cutoff:
            continue
        for annual_mode,seen,target,reader in [
            (False,seen_reference,periods,reference_snapshot),
            (True,seen_annual,annual,annual_snapshot)]:
            try:
                if annual_mode:
                    end,released,form=dated_metadata(row,cfg['annual_filing_period'],observation,
                                                     cfg['screen']['max_fundamental_age_days'])
                else:
                    end,released,form=metadata(row,cfg,observation)
                key=(end,released)
                if key in seen:
                    continue
                if annual_mode and form not in {'10-K','10-K/A'}:
                    continue
                rec=reader(row,cfg,observation)
            except MissingData as exc:
                reason=('annual:' if annual_mode else 'reference:')+str(exc)
                counts[reason]=counts.get(reason,0)+1
                continue
            seen.add(key)
            if end not in target or released>=target[end]['available_at']:
                target[end]=rec
    if not annual or not periods:
        exc=MissingData('no_verified_annual_or_reference_snapshots')
        exc.coverage=counts
        raise exc
    return pd.DataFrame(annual.values()).sort_values('period_end'), pd.DataFrame(periods.values()).sort_values('period_end')


def features(current,annual,references,prices,market,rf,cutoff,cfg):
    s,r=cfg['screen'],cfg['ranking']
    required=max(s['annual_years'],r['cagr_target_years'])+1
    a=annual.tail(required).copy()
    if len(a)!=required or not a.period_end.diff().dropna().dt.days.between(300,430).all():
        raise MissingData('need_six_consecutive_annual_reports')
    if (cutoff-a.period_end.iloc[-1]).days>s['max_fundamental_age_days']:
        raise MissingData('stale_annual_report')
    latest=current
    target=latest['period_end']-pd.DateOffset(years=1)
    prior=references[(references.period_end-target).abs()<=pd.Timedelta(days=45)]
    if prior.empty:
        raise MissingData('no_comparable_prior_year_report')
    previous=prior.iloc[-1]
    roe=a.normalized_net_income/((a.equity+a.equity.shift(1))/2)
    margins=(a.operating_cash_flow+a.capital_expenditures)/a.revenue
    if (a.equity<=0).any() or (a.revenue.tail(s['annual_years'])<=0).any() or not np.isfinite(roe.tail(s['annual_years'])).all() or not np.isfinite(margins.tail(s['annual_years'])).all():
        raise MissingData('invalid_annual_ROE_or_margins')
    cap=latest['market_cap']; fcf=latest['operating_cash_flow']+latest['capital_expenditures']
    ni=latest['normalized_net_income'];rev=latest['revenue'];assets=latest['assets'];equity=latest['equity']
    growth=a.tail(r['cagr_target_years']+1)
    v={'normalized_roe_5y':float(roe.tail(s['annual_years']).mean()),'fcf_margin_5y':float(margins.tail(s['annual_years']).mean()),
       'fcf_margin_1y':ratio(fcf,rev),'equity_multiplier':ratio(assets,equity),'debt_equity':ratio(latest['total_debt'],equity),
       'quick_ratio':latest['quick_ratio'],
       'normalized_pe':ratio(cap,ni),'revenue_growth_1y':ratio(rev,previous.revenue)-1,'market_cap_usd':cap,
       'earnings_yield':ratio(latest['net_income'],cap),'fcf_yield':ratio(fcf,cap),'price_tangible_book':ratio(cap,latest['tangible_book']),
       'revenue_cagr':cagr(growth.revenue,growth.period_end,r['cagr_min_years']),
       'eps_cagr':cagr(growth.diluted_eps,growth.period_end,r['cagr_min_years']),
       'roa':ratio(latest['net_income'],(assets+previous.assets)/2),'gross_profitability':ratio(latest['gross_profit'],assets),
       'gross_margin':ratio(latest['gross_profit'],rev),
       'sloan_accruals':ratio(latest['net_income']-latest['operating_cash_flow'],(assets+previous.assets)/2),
       'net_debt_ebitda':ratio(latest['total_debt']-latest['cash']-latest['short_term_investments'],latest['ebitda'])}
    if prices.index.max()>=cutoff or market.index.max()>=cutoff:
        raise ValueError('Selection received future prices')
    price=prices.reindex(market.index)
    logs=np.log(price/price.shift(1)); mlogs=np.log(market/market.shift(1))
    month_ends=market.groupby(market.index.to_period('M')).tail(1).index
    monthly=price.reindex(month_ends); mm=market.reindex(month_ends)
    v['screen_beta']=beta(monthly.pct_change(fill_method=None),mm.pct_change(fill_method=None),s['beta_months'])
    v['beta']=beta(np.log(monthly/monthly.shift(1)),np.log(mm/mm.shift(1)),r['beta_months'])
    mom=price.tail(r['momentum_lookback_days']+1)
    if len(mom)!=r['momentum_lookback_days']+1 or mom.isna().any():
        raise MissingData('insufficient_momentum_history')
    v['momentum']=float(mom.iloc[-1-r['momentum_skip_days']]/mom.iloc[0]-1)
    pair=pd.concat([logs,mlogs],axis=1).tail(r['idiosyncratic_days'])
    if len(pair)!=r['idiosyncratic_days'] or pair.isna().any().any():
        raise MissingData('insufficient_residual_history')
    b=beta(pair.iloc[:,0],pair.iloc[:,1],len(pair))
    td=cfg['trading_days_per_year']
    v['idiosyncratic_volatility']=float((pair.iloc[:,0]-b*pair.iloc[:,1]).std(ddof=1)*np.sqrt(td))
    window=logs.tail(r['sharpe_days'])
    if len(window)!=r['sharpe_days'] or window.isna().any():
        raise MissingData('insufficient_Sharpe_history')
    v['sharpe']=ratio(window.mean()*td-rf,window.std(ddof=1)*np.sqrt(td))
    window=price.tail(r['drawdown_days'])
    if len(window)!=r['drawdown_days'] or window.isna().any():
        raise MissingData('insufficient_drawdown_history')
    v['max_drawdown']=float((window/window.cummax()-1).min())
    return v
