"""Production-sized SYNTHETIC allocator smoke test, not historical performance.
Run from repo root: .venv/bin/python strategy/backtesting/quantconnect/preflight_hrc_local.py
"""
import sys,time,json
from pathlib import Path
from copy import deepcopy
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
root=Path(__file__).resolve().parents[2]
cloud=root/'backtesting/quantconnect/hrc_strategy'
sys.path.insert(0,str(cloud))
from strategy_config import CONFIG
from config_validation import validate_config
from portfolio import allocate
cfg=validate_config(deepcopy(CONFIG))
print('CONFIG SOURCE: '+str(cloud/'strategy_config.py'),flush=True)
print(json.dumps(cfg,sort_keys=True,indent=2),flush=True)
print('SYNTHETIC PREFLIGHT ONLY — no real prices, filings or performance results',flush=True)
with threadpool_limits(limits=1):
    for n in [39,59]:
        rng=np.random.default_rng(37+n)
        idx=pd.bdate_range('2006-10-30','2016-10-28')
        names=[f'S{i:02d}' for i in range(n)]+list(cfg['proxies'])
        sectors=list(cfg['sector_codes'].values())
        common=rng.normal(.0002,.007,(len(idx),1))
        ret=common+rng.normal(.0001,.01,(len(idx),len(names)))
        prices=pd.DataFrame(100*np.exp(np.cumsum(ret,axis=0)),index=idx,columns=names)
        labels=pd.Series({name:sectors[i%len(sectors)] for i,name in enumerate(names[:n])})
        for ticker,sector in cfg['proxies'].items():labels.loc[ticker]=sector
        if n==59:
            prices.loc[prices.index<pd.Timestamp('2014-07-01'),names[n-1]]=np.nan
        start=time.perf_counter()
        weights,diag=allocate(prices,labels,set(cfg['proxies']),prices[cfg['benchmark']],.02,pd.Timestamp('2016-10-31'),cfg)
        assert abs(weights.sum()-1)<1e-8
        assert weights[names[:n]].max()<=cfg['allocation']['holding_cap']+1e-8
        assert weights.groupby(labels).sum().max()<=cfg['allocation']['sector_cap']+1e-8
        print(json.dumps({'synthetic_stocks':n,'elapsed_seconds':time.perf_counter()-start,
            'status':'PASSED','diagnostics':diag},sort_keys=True),flush=True)
