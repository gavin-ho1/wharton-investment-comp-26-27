"""Predeclared zero-stock-alpha sensitivity; fixed data-estimated factor premia.

No return-premium grid, allocation optimization or success-based parameter selection.
"""
from pathlib import Path
import argparse,hashlib,json
import pandas as pd
from threadpoolctl import threadpool_limits
from portfolio_mc.research.forecast_rebalance import load,mean_fit,risk_fit,simulate_rules

p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--model',required=True)
a=p.parse_args()
with threadpool_limits(limits=1):
 ctx=load(a.config)
 if a.model not in ctx.cfg['models']:raise ValueError('model not in explicit configuration')
 mf=mean_fit(ctx,ctx.data,ctx.rf,ctx.rf_current)
 model=risk_fit(ctx,a.model,ctx.data,'zero_alpha_'+a.model)
 print('DIAGNOSTIC: zero stock-specific alpha; retain data-estimated factor expectations; no optimizer',flush=True)
 rows=simulate_rules(ctx,model,mf.zero_alpha_gross,ctx.cfg['central_paths'],[300],'zero_alpha_'+a.model)
 for row in rows:row['mean_method']='zero_alpha'
 pd.DataFrame(rows).to_csv(ctx.out/('zero_alpha_metrics_'+a.model+'.csv'),index=False)
 details={'source_fingerprint':ctx.fingerprint,'helper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'model':a.model,'hypothesis':'zero alpha, raw estimated factor betas and same historical factor means',
          'accepted_default':False}
 (ctx.out/('zero_alpha_provenance_'+a.model+'.json')).write_text(json.dumps(details,indent=2))
 print('ZERO_ALPHA_DIAGNOSTIC_DONE',flush=True)
