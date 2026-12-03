"""Matched historical NAV-window statistics; reconstructed deposits are estimates."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm


def require_keys(value,keys,label):
    if not isinstance(value,dict):raise ValueError(label+' must be an object')
    if set(value)!=set(keys):
        raise ValueError(label+' missing='+str(sorted(set(keys)-set(value)))+' unknown='+str(sorted(set(value)-set(keys))))


def analyze(cfg):
    require_keys(cfg,{'start_date','end_date','initial_cash','contribution','rf_file','rf_date_column',
        'rf_value_column','rf_units','trading_days_per_year','hac_lags','benchmark','series','output_dir'},'CONFIG')
    require_keys(cfg['contribution'],{'date','amount'},'contribution')
    start,end,deposit=[pd.Timestamp(x) for x in [cfg['start_date'],cfg['end_date'],cfg['contribution']['date']]]
    if not start<deposit<end:raise ValueError('Contribution date must lie inside the requested window')
    for key in ['initial_cash','trading_days_per_year','hac_lags']:
        value=cfg[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or value<=0:
            raise ValueError('Invalid '+key)
    if type(cfg['hac_lags']) is not int:raise ValueError('hac_lags must be integer')
    if not np.isfinite(cfg['contribution']['amount']) or cfg['contribution']['amount']<0:raise ValueError('Invalid contribution amount')
    rf=pd.read_csv(cfg['rf_file'],parse_dates=[cfg['rf_date_column']]).set_index(cfg['rf_date_column'])[cfg['rf_value_column']]
    if cfg['rf_units']=='percent':rf=rf/100
    elif cfg['rf_units']!='decimal':raise ValueError('Unknown RF units')
    if rf.index.duplicated().any():raise ValueError('Duplicate RF dates')
    paths={};sources={};unavailable=[]
    for spec in cfg['series']:
        require_keys(spec,{'name','file','chart_series'},'series')
        if spec['name'] in sources:raise ValueError('Duplicate series name')
        source=Path(spec['file']);data=json.loads(source.read_text())
        points=data['charts']['Ablation NAV']['series'][spec['chart_series']]['values']
        dates=pd.to_datetime([p[0] for p in points],unit='s',utc=True).normalize().tz_localize(None)
        if dates.duplicated().any() or not dates.is_monotonic_increasing:raise ValueError('Duplicate/unordered NAV dates')
        value=pd.Series([float(p[1]) for p in points],index=dates)
        if not np.isfinite(value).all() or (value<=0).any():raise ValueError('Invalid NAV')
        sources[spec['name']]={'file':str(source),'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'chart_series':spec['chart_series'],'platform_status':data['state']['Status'],
            'available_first':str(value.index[0].date()),'available_last':str(value.index[-1].date())}
        if start not in value.index or end not in value.index:
            unavailable.append({'name':spec['name'],'reason':'requested endpoints not both present',**sources[spec['name']]})
            continue
        paths[spec['name']]=value.loc[start:end]
    if cfg['benchmark'] not in paths:raise ValueError('Benchmark does not cover requested window')
    calendar=paths[cfg['benchmark']].index
    for name,path in paths.items():
        if not path.index.equals(calendar):raise ValueError('Different NAV calendar: '+name)
    daily_rf=rf.reindex(calendar[1:])
    if not np.isfinite(daily_rf).all():raise ValueError('Risk-free data missing on a NAV return date')
    benchmark=paths[cfg['benchmark']].pct_change(fill_method=None).iloc[1:]
    td=cfg['trading_days_per_year'];years=(end-start).days/365.25;rows=[]
    for name,path in paths.items():
        r=path.pct_change(fill_method=None).iloc[1:];excess=r-daily_rf
        rebased=cfg['initial_cash']*path/path.iloc[0]
        active=r-benchmark
        active_fit=sm.OLS(active.values,np.ones((len(active),1))).fit(cov_type='HAC',cov_kwds={'maxlags':cfg['hac_lags']})
        factor=sm.add_constant((benchmark-daily_rf).values)
        capm=sm.OLS(excess.values,factor).fit(cov_type='HAC',cov_kwds={'maxlags':cfg['hac_lags']})
        deviation=np.sqrt(np.mean(np.minimum(excess.values,0)**2))
        row={'name':name,'observations':len(r),'total_return':float(path.iloc[-1]/path.iloc[0]-1),
            'cagr':float((path.iloc[-1]/path.iloc[0])**(1/years)-1),
            'annualized_volatility':float(r.std(ddof=1)*np.sqrt(td)),
            'sharpe':float(excess.mean()/excess.std(ddof=1)*np.sqrt(td)),
            'sortino':float(excess.mean()/deviation*np.sqrt(td)),
            'max_drawdown':float((path/path.cummax()-1).min()),
            'unfunded_rebased_final_value':float(rebased.iloc[-1]),
            'funded_approx_final_value':float(rebased.iloc[-1]+cfg['contribution']['amount']*path.iloc[-1]/path.loc[deposit])}
        if name==cfg['benchmark']:
            row.update(active_mean_hac_t=None,active_mean_hac_p=None,capm_alpha_annual=None,capm_alpha_hac_t=None,capm_alpha_hac_p=None,beta=1.)
        else:
            row.update(active_mean_hac_t=float(active_fit.tvalues[0]),active_mean_hac_p=float(active_fit.pvalues[0]),
                capm_alpha_annual=float(capm.params[0]*td),capm_alpha_hac_t=float(capm.tvalues[0]),
                capm_alpha_hac_p=float(capm.pvalues[0]),beta=float(capm.params[1]))
        rows.append(row)
    report={'config':cfg,'first_close':str(start.date()),'last_close':str(end.date()),'rows':rows,
        'unavailable':unavailable,'sources':sources,'rf_sha256':hashlib.sha256(Path(cfg['rf_file']).read_bytes()).hexdigest(),
        'methodology':[
            'Ongoing strategy NAV slice rebased to the requested capital; not a fresh screen/launch replay.',
            'All series use exactly the same close dates; daily returns start after the first close.',
            'Sharpe uses the repo FF daily RF series, not the unexported QC InterestRateProvider series.',
            'Funded value is a pro-rata deposit reconstruction; extra contribution costs/target-weight effects are omitted.',
            'CAPM intercept and active-mean t statistics use daily OLS with HAC covariance and the configured lag count.',
            'T statistics are descriptive in an already viewed/multiply tested sample; they are not independent strategy validation.',
            'Historical missing-review retention and stale-mark policies remain embedded in exported NAVs.']}
    out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=True)
    (out/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False)
    pd.DataFrame({name:cfg['initial_cash']*p/p.iloc[0] for name,p in paths.items()}).to_csv(out/'rebased_nav.csv',index_label='date')
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);a=p.parse_args()
    cfg=json.loads(a.config.read_text());print('CONFIG SOURCE: '+str(a.config.resolve()))
    print(json.dumps(cfg,sort_keys=True));analyze(cfg)
