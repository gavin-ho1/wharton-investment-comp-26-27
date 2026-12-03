"""Like-for-like realized results; Monte Carlo projections are not backtest returns."""
import numpy as np
import pandas as pd


def summarize(observations,risk_free,cfg):
    dates=pd.to_datetime([d for d,v in observations])
    capital=float(cfg['initial_cash'])
    values=np.array([capital]+[v for d,v in observations],float)
    if len(risk_free)!=len(values)-1 or np.any(values<=0):
        raise ValueError('Invalid performance series')
    returns=values[1:]/values[:-1]-1
    td=cfg['trading_days_per_year']
    excess=returns-(1+np.asarray(risk_free))**(1/td)+1
    sd=excess.std(ddof=1)
    elapsed=(dates[-1]-pd.Timestamp(cfg['start_date'])).days/365.25
    return {'final_value':float(values[-1]),'total_return':float(values[-1]/capital-1),
            'CAGR':float((values[-1]/capital)**(1/elapsed)-1),
            'annualized_volatility':float(returns.std(ddof=1)*np.sqrt(td)),
            'Sharpe':float(excess.mean()/sd*np.sqrt(td)) if sd>0 else None,
            'max_drawdown':float((values/np.maximum.accumulate(values)-1).min()),
            'observations':len(returns),'first_date':str(dates[0].date()),'last_date':str(dates[-1].date())}


RELEASE_ID = '2026-12-03-raw-sizing3-gold'
