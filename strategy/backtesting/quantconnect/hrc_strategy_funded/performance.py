"""End-of-session flows removed from returns; dollar wealth reported separately."""
import numpy as np
import pandas as pd


def summarize(observations,risk_free,cfg,external_flows):
    dates=pd.to_datetime([d for d,v in observations])
    capital=float(cfg['initial_cash'])
    values=np.array([capital]+[v for d,v in observations],float)
    flows=np.asarray(external_flows,float)
    if len(dates)<2 or len(risk_free)!=len(dates) or len(flows)!=len(dates):
        raise ValueError('Performance observations, rates and external flows must align')
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError('Performance dates must be unique and increasing')
    if not np.isfinite(values).all() or not np.isfinite(flows).all() or np.any(values<=0) or np.any(flows<0):
        raise ValueError('Invalid performance values/flows')
    # Flow occurs after that session's trading/price return, immediately before NAV.
    returns=(values[1:]-flows)/values[:-1]-1
    if np.any(returns<=-1):raise ValueError('Nonpositive value before external flow')
    td=cfg['trading_days_per_year']
    rates=np.asarray(risk_free,float)
    if not np.isfinite(rates).all() or np.any(rates<=-1):raise ValueError('Invalid risk-free rates')
    excess=returns-((1+rates)**(1/td)-1)
    unit_values=np.r_[1.,np.cumprod(1+returns)]
    elapsed=(dates[-1]-pd.Timestamp(cfg['start_date'])).days/365.25
    if elapsed<=0:raise ValueError('Nonpositive elapsed performance window')
    sd=excess.std(ddof=1)
    contributed=capital+flows.sum()
    return {'final_value':float(values[-1]),'contributed_capital':float(contributed),
            'investment_gain':float(values[-1]-contributed),
            'total_return':float(unit_values[-1]-1),
            'CAGR':float(unit_values[-1]**(1/elapsed)-1),
            'annualized_volatility':float(returns.std(ddof=1)*np.sqrt(td)),
            'Sharpe':float(excess.mean()/sd*np.sqrt(td)) if sd>0 else None,
            'max_drawdown':float((unit_values/np.maximum.accumulate(unit_values)-1).min()),
            'return_basis':'time_weighted_end_of_session_flows',
            'observations':len(returns),'first_date':str(dates[0].date()),'last_date':str(dates[-1].date())}


RELEASE_ID = '2026-11-30-identity-bridge2'
