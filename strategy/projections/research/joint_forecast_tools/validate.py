"""Empirical joint-distribution checks on origin-available current holdings."""
from pathlib import Path
import argparse,hashlib,json,shutil
import numpy as np,pandas as pd,yaml
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits
from portfolio_mc.config import _check,Int,ListOf,Num
from portfolio_mc.research.forecast_rebalance import load,mean_fit,risk_fit
from portfolio_mc.research.forecast_estimators import hac_crossproduct
from portfolio_mc.backtesting.scoring import crps_ensemble
from portfolio_mc.simulation.engine import model_rng
from portfolio_mc.provenance import CheckpointStore,atomic_json

SCHEMA={'forecast_config':str,'output_dir':str,'archive_dir':str,'models':ListOf(str),'paths':Int(100),
 'horizons_months':ListOf(Int(1)),'primary_horizon_months':Int(1),'variogram_power':Num(0,2),
 'covariance_floor':Num(0),'score_difference_confidence_z':Num(0)}
def deterministic_fit_anchors(asset_names, interval):
    """Calendar refits plus eligibility changes; independent of checkpoint hits."""
    if interval < 1:
        raise ValueError('positive refit interval required')
    anchors=[];anchor=0;previous=None
    for k,names in enumerate(asset_names):
        current=tuple(names)
        if k==0 or k % interval == 0 or current != previous:
            anchor=k
        anchors.append(anchor);previous=current
    return anchors


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args()
    path=Path(a.config).resolve();cfg=_check(yaml.safe_load(path.read_text()),SCHEMA,'');root=path.parent.parent
    print(f'joint validation config: {path}\n'+yaml.safe_dump(cfg,sort_keys=False),flush=True)
    with threadpool_limits(limits=1):
     ctx=load(root/cfg['forecast_config']);out=root/cfg['output_dir'];out.mkdir(parents=True,exist_ok=True)
     fingerprint=hashlib.sha256((ctx.fingerprint+yaml.safe_dump(cfg,sort_keys=True)+Path(__file__).read_text()).encode()).hexdigest()
     store=CheckpointStore(out/'checkpoints',fingerprint);vcfg=ctx.cfg['validation'];data=ctx.data
     origins=data.factor_monthly.index;origins=origins[(origins>=pd.Period(vcfg['start'],'M'))&(origins<=data.last_month-max(cfg['horizons_months']))][::vcfg['origin_step_months']]
     frames={};mean_cache={};rows=[];weight_series=pd.Series(ctx.port.weights[:-1],index=ctx.port.assets)
     for k,origin in enumerate(origins):
      d=data.upto(origin);counts=d.asset_monthly.notna().sum();keep=counts[counts>=ctx.cfg['mean']['minimum_asset_months']].index.tolist()
      train=d.subset_assets(keep);rf=ctx.rf.loc[:origin];current=float(rf.iloc[-ctx.cfg['rf_forecast_recent_months']:].mean())
      mf=mean_fit(ctx,train,rf,current);frames[k]=train;mean_cache[k]=mf
     if vcfg['refit_every_months'] % vcfg['origin_step_months']:
      raise ValueError('refit interval must be an integer multiple of origin step')
     fit_plan=deterministic_fit_anchors([frames[k].assets for k in range(len(origins))],vcfg['refit_every_months']//vcfg['origin_step_months'])
     for name in cfg['models']:
      model=None;fitted_anchor=None
      for k,origin in enumerate(origins):
       key=f'{name}:{origin}';saved=store.load(key)
       if saved is not None:rows.extend(saved);continue
       train=frames[k];names=train.assets
       try:
        anchor=fit_plan[k]
        if model is None or fitted_anchor!=anchor:
         model=risk_fit(ctx,name,frames[anchor],f'joint_{name}_{origins[anchor]}');fitted_anchor=anchor
        model.condition(train)
        delta,_=model.reconciliation_delta(mean_cache[k].gross,model_rng(ctx.cfg['seed'],name,800,k))
        sim=model.simulate(cfg['paths'],max(cfg['horizons_months']),model_rng(ctx.cfg['seed'],name,801,k),start='current')
        logits=sim.asset_log+delta
        sd=np.log1p(train.asset_monthly).std().reindex(names).values
        if (sd<=cfg['covariance_floor']).any():raise ValueError('nonpositive training marginal vol')
        block=[]
        for h in cfg['horizons_months']:
         future=data.asset_monthly.reindex(pd.period_range(origin+1,origin+h,freq='M'))[names]
         mask=future.notna().all().values;selected=list(np.array(names)[mask])
         y=np.log1p(future.loc[:,selected]).sum().values
         draws=logits[:,:h,:].sum(axis=1)[:,mask];scale=sd[mask]*np.sqrt(h)
         X=draws/scale;Y=y/scale;n,N=X.shape
         if not np.isfinite(X).all():raise ValueError('nonfinite joint forecast')
         energy=(np.linalg.norm(X-Y,axis=1).mean()-pdist(X).sum()/n**2)/np.sqrt(N)
         marginal=np.mean([crps_ensemble(X[:,j],Y[j]) for j in range(N)])
         ix,jx=np.triu_indices(N,1)
         predicted=np.abs(X[:,ix]-X[:,jx])**cfg['variogram_power']
         observed=np.abs(Y[ix]-Y[jx])**cfg['variogram_power']
         variogram=np.mean((predicted.mean(axis=0)-observed)**2)
         w=weight_series.reindex(selected,fill_value=0).values;coverage=w.sum()
         w=w/coverage
         pr=np.log(np.exp(draws)@w);real=float(np.log(np.exp(y)@w))
         lo,hi=np.quantile(pr,[.05,.95])
         block.append({'model':name,'origin':str(origin),'horizon':h,'status':'ok','n_assets':N,
          'original_weight_coverage':coverage,'energy_score':energy,'variogram_score':variogram,
          'mean_standardized_marginal_CRPS':marginal,'portfolio_CRPS':crps_ensemble(pr,real),
          'portfolio_coverage90':bool(lo<=real<=hi)})
       except Exception as exc:
        block=[{'model':name,'origin':str(origin),'horizon':h,'status':'failed','error':f'{type(exc).__name__}: {exc}'} for h in cfg['horizons_months']]
       store.save(key,block);rows.extend(block)
       print('[joint forecast]',name,k+1,'/',len(origins),origin,block[0]['status'],flush=True)
      pd.DataFrame(rows).to_csv(out/'records.csv',index=False)
     df=pd.DataFrame(rows);df['split']=np.where(df.origin<=vcfg['selection_end'],'selection','evaluation');df.to_csv(out/'records.csv',index=False)
     summary=df[df.status=='ok'].groupby(['split','model','horizon']).agg(n_origins=('origin','count'),
      mean_energy=('energy_score','mean'),mean_variogram=('variogram_score','mean'),
      mean_marginal_CRPS=('mean_standardized_marginal_CRPS','mean'),mean_portfolio_CRPS=('portfolio_CRPS','mean'),
      coverage90=('portfolio_coverage90','mean'),minimum_original_weight_coverage=('original_weight_coverage','min'))
     summary.to_csv(out/'summary.csv');comparisons=[]
     for (split,h),g in df[df.status=='ok'].groupby(['split','horizon']):
      for score in ['energy_score','variogram_score','mean_standardized_marginal_CRPS','portfolio_CRPS']:
       pivot=g.pivot(index='origin',columns='model',values=score)
       for challenger,reference in [('bates','ms_t_factor'),('gaussian','ms_t_factor'),('gaussian','bates')]:
        d=(pivot[challenger]-pivot[reference]).dropna().values
        if len(d)<2:continue
        lag=min(ctx.cfg['mean']['hac_lags']//vcfg['origin_step_months'],len(d)-1)
        se=np.sqrt(hac_crossproduct(((d-d.mean())/len(d))[:,None],lag)[0,0]);z=cfg['score_difference_confidence_z']
        comparisons.append({'split':split,'horizon':h,'score':score,'comparison':challenger+' minus '+reference,
         'n_matched':len(d),'mean_difference':d.mean(),'HAC_SE':se,'low':d.mean()-z*se,'high':d.mean()+z*se})
     comparisons=pd.DataFrame(comparisons)
     comparisons.to_csv(out/'paired_comparisons.csv',index=False)
     comparisons[comparisons.comparison=='gaussian minus bates'].to_csv(out/'gaussian_bates_paired.csv',index=False)
     atomic_json(out/'manifest.json',{'fingerprint':fingerprint,'status':'complete','new_allocation':False,
      'future_goal_probability_used_in_selection':False,'failed_forecast_rows':int((df.status!='ok').sum()),
      'note':'Conditional forecasts of current chosen universe; not an unbiased stock-selection backtest. Failed models/origins disclosed; paired scores use matched origins only.'})
     (out/'resolved_config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
     archive=root/cfg['archive_dir'];archive.mkdir(parents=True,exist_ok=True)
     for pth in out.iterdir():
      if pth.is_file():shutil.copy2(pth,archive/pth.name)
     print(summary.to_string(),flush=True);print('JOINT_VALIDATION_DONE',flush=True)

if __name__=='__main__':main()
