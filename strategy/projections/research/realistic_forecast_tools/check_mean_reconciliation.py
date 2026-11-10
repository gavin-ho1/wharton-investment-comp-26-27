"""Independent stationary arithmetic-mean check of the new estimated return targets."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from portfolio_mc.research.forecast_rebalance import load,mean_fit,risk_fit,eligible_models
from portfolio_mc.simulation.engine import model_rng
p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args()
with threadpool_limits(limits=1):
 c=load(a.config);mf=mean_fit(c,c.data,c.rf,c.rf_current);rows=[]
 for name in eligible_models(c):
  m=risk_fit(c,name,c.data,'mean_check_'+name)
  delta,_=m.reconciliation_delta(mf.gross,model_rng(c.cfg['seed'],name,700))
  parts=[]
  for batch,start in enumerate(range(0,c.cfg['bates']['audit_paths'],c.cfg['batch_size'])):
   size=min(c.cfg['batch_size'],c.cfg['bates']['audit_paths']-start)
   s=m.simulate(size,c.cfg['bates']['audit_months'],model_rng(c.cfg['seed'],name,701,batch),start='stationary')
   parts.append(np.exp(s.asset_log+delta).mean(axis=1))
  x=np.concatenate(parts);mean=x.mean(axis=0);se=x.std(axis=0,ddof=1)/np.sqrt(len(x))
  tol=c.cfg['bates']['sigma_tolerance']*se+c.cfg['bates']['absolute_monthly_mean_tolerance']
  for j,asset in enumerate(c.data.assets):rows.append({'model':name,'asset':asset,'target_monthly_gross':mf.gross[j],
    'observed_monthly_gross':mean[j],'mc_se':se[j],'tolerance':tol[j],'passed':bool(abs(mean[j]-mf.gross[j])<=tol[j])})
  print('MEAN_CHECK',name,all(r['passed'] for r in rows if r['model']==name),flush=True)
 f=pd.DataFrame(rows);f.to_csv(c.out/'headline_mean_checks.csv',index=False)
 (c.out/'mean_check_provenance.json').write_text(json.dumps({'source_fingerprint':c.fingerprint,'helper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
 if not f.passed.all():raise ValueError('new expected-return target mean check failed')
 print('ALL_HEADLINE_MEAN_CHECKS_PASS',flush=True)
