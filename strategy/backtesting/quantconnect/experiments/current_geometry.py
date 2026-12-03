"""Run the production geometry controller on saved current targets and prior prices."""
import argparse,csv,hashlib,json,sys
from copy import deepcopy
from datetime import date
from pathlib import Path
from types import SimpleNamespace
import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
sys.path.insert(1,str(ROOT/'ablation'))
from experiment_config import EXPERIMENT
from management import ManagementController,MODES,validate_experiment
from strategy_config import CONFIG as STRATEGY
from config_validation import validate_config


class Ticker(str):
    @property
    def id(self):return str(self)


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run(config_path):
    config_path=config_path.resolve();cfg=json.loads(config_path.read_text())
    expected={'as_of_date','scheduled_review_date','weights_sources','prices_directory','market_ticker','mode','output_directory'}
    if not isinstance(cfg,dict) or set(cfg)!=expected:
        raise ValueError('Local config missing='+str(expected-set(cfg))+' unknown='+str(set(cfg)-expected))
    if set(cfg['weights_sources'])!={'corrected_joint','submitted'}:raise ValueError('weights_sources requires corrected_joint and submitted')
    if cfg['mode']!='portfolio_geometry':raise ValueError('This diagnostic requires portfolio_geometry')
    cutoff=date.fromisoformat(cfg['as_of_date']);review=date.fromisoformat(cfg['scheduled_review_date'])
    if review>=cutoff:raise ValueError('Scheduled review must precede the requested diagnostic date')
    model=deepcopy(EXPERIMENT);quarterly,method=MODES[cfg['mode']]
    model.update(name=cfg['mode'],quarterly_rebalance=quarterly,risk_method=method)
    validate_experiment(model);validate_config(STRATEGY)
    print('CONFIG SOURCE: '+str(config_path)+'\n'+json.dumps(cfg,sort_keys=True))
    print('MODEL CONFIG SOURCE: '+str(ROOT/'source/experiment_config.py')+'\n'+json.dumps(model,sort_keys=True))
    print('STRATEGY CONFIG SOURCE: '+str(ROOT/'source/strategy_config.py')+'\n'+json.dumps(STRATEGY,sort_keys=True))
    cache=(config_path.parent/cfg['prices_directory']).resolve();results={};source_hashes={}
    for label,relative in cfg['weights_sources'].items():
        path=(config_path.parent/relative).resolve();source_hashes[str(path)]=digest(path)
        with path.open() as f:rows=list(csv.DictReader(f))
        if not rows or set(rows[0])!={'ticker','weight','sector','type'}:raise ValueError('Unexpected holdings columns: '+str(path))
        if len({row['ticker'] for row in rows})!=len(rows):raise ValueError('Duplicate holding tickers')
        if any(row['type'] not in {'Stock','ETF'} for row in rows):raise ValueError('Unexpected saved asset type')
        weights={Ticker(row['ticker']):float(row['weight']) for row in rows}
        sectors={Ticker(row['ticker']):row['sector'] for row in rows}
        prices={}
        for ticker in dict.fromkeys([*weights,Ticker(cfg['market_ticker'])]):
            filename=cache/(str(ticker)+'.csv');source_hashes[str(filename)]=digest(filename)
            frame=pd.read_csv(filename,parse_dates=['Date'])
            if set(frame.columns)!={'Date','Close'}:raise ValueError('Unexpected cached price columns: '+str(filename))
            series=frame.set_index('Date')['Close'].sort_index()
            if series.index.duplicated().any():raise ValueError('Duplicate price dates: '+str(ticker))
            prices[ticker]=series
        def history(symbols,n,as_of):
            return {s:prices[s].loc[lambda x:x.index<pd.Timestamp(as_of)].tail(n).copy() for s in symbols}
        cases=[]
        for initially_off in [False,True]:
            runtime={};a=SimpleNamespace(market=Ticker(cfg['market_ticker']),pending=None,_formation_work=None,
                cfg={**STRATEGY,'end_date':cfg['as_of_date']},
                set_runtime_statistic=lambda key,value:runtime.update({key:value}))
            manager=ManagementController(a,model,history,Ticker(model['parking_ticker']),{})
            manager.sectors=sectors;manager.risk_off=initially_off
            manager.scale=model['regime_risk_scale'] if initially_off else 1.
            manager.annual_targets(weights,review)
            scheduled=deepcopy(manager.decisions[-1]);scheduled_scale=manager.scale
            manager.attempt_review(cutoff,'off_schedule_diagnostic_only')
            diagnostic=deepcopy(manager.decisions[-1])
            if manager.missed_reviews:raise RuntimeError('Missing data prevented current-portfolio diagnostic')
            cash=STRATEGY['execution']['cash_buffer'];budget=1-cash
            stock_sum=sum(float(r['weight']) for r in rows if r['type']=='Stock')
            etf_sum=sum(float(r['weight']) for r in rows if r['type']=='ETF')
            target={'individual_stocks':budget*scheduled_scale*stock_sum,
                'selected_equity_etfs':budget*scheduled_scale*etf_sum,
                'BIL_parking':budget*(1-scheduled_scale),'cash_buffer':cash}
            if abs(sum(target.values())-1)>1e-8:raise RuntimeError('Target capital does not reconcile')
            cases.append({'initially_risk_off':initially_off,'scheduled_review':scheduled,
                'fresh_cutoff_diagnostic_not_a_scheduled_trade':diagnostic,
                'risky_scale_carried_into_cutoff':scheduled_scale,'target_capital_fractions':target,
                'per_holding_target_fractions':{str(s):budget*scheduled_scale*w for s,w in weights.items()},
                'last_price_before_scheduled_review':str(prices[a.market].loc[lambda x:x.index<pd.Timestamp(review)].index[-1].date()),
                'last_price_before_cutoff':str(prices[a.market].loc[lambda x:x.index<pd.Timestamp(cutoff)].index[-1].date())})
        if cases[0]['target_capital_fractions']!=cases[1]['target_capital_fractions']:
            raise RuntimeError('Prior regime is needed; initial-state sensitivity disagrees')
        results[label]={'weights_source':str(path),'holding_rows':len(rows),'cases':cases}
    result={'config':cfg,'model_config':model,'results':results,'input_sha256':source_hashes,
        'definition':'Geometry target for the saved current basket; October 30 review carried into November 6, with an additional off-schedule November 6 signal diagnostic.',
        'limits':['Not the historical proxy backtest ending September 3, 2026, nor verified WInS held positions.',
            'Saved current targets are fixed inputs; this does not establish when those weights were actually known/traded.',
            'Uses cached adjusted closes strictly before each decision. No missing-price fill or hindsight signal labeling.',
            'Target fractions precede execution costs, rounding and price drift; exact November 6 closing cash is not reconstructed.']}
    out=(config_path.parent/cfg['output_directory']).resolve();out.mkdir(parents=True,exist_ok=True)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('RESULT '+json.dumps({name:entry['cases'][0]['target_capital_fractions'] for name,entry in results.items()},sort_keys=True))
    print('Saved '+str(out/'result.json'))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True,type=Path)
    run(parser.parse_args().config)
