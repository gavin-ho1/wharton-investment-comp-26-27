"""Paired raw-geometry forecasts using existing fitted monthly return models."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from portfolio_mc.config import _check,Int,Num,ListOf,Choice,load_config,print_config
from portfolio_mc.data.market import load_market_data,read_table,prices_to_monthly_returns,daily_returns_to_monthly
from portfolio_mc.integration.portfolio_adapter import load_portfolio
from portfolio_mc.provenance import atomic_json,math_source_hash
from portfolio_mc.research import forecast_rebalance as old
from portfolio_mc.simulation.engine import model_rng
from portfolio_regime import geometry as geometry_module
from portfolio_regime.geometry import RollingGeometry,simulate_overlay,contribution_schedule
from portfolio_mc.simulation.metrics import summarize
from portfolio_mc.simulation.raw_results import save_raw_results

SCHEMA={
    'base_forecast_config':str,'output_dir':str,'asof_date':str,'estimation_month':str,
    'initial_review_date':str,'initial_risk_off':bool,'horizon_months':Int(1),
    'initial_wealth':Num(1),'contributions':ListOf({'month':Int(1),'amount':Num(0)}),'models':ListOf(Choice(('gaussian','ms_t_factor','bates'))),
    'paths':Int(100),'batch_size':Int(1),'seed':Int(0),'days_per_month':Int(2),'save_raw_paths':bool,
    'cash_buffer':Num(0,1),'cash_annual_return':Num(-.99,1),'parking_annual_return':Num(-.99,1),
    'parking_assumption':Choice(('constant_net_Treasury_bill_yield_proxy_not_actual_BIL_paths',)),
    'bridge_method':Choice(('joint_empirical_centered_daily_blocks_preserve_model_month_totals',)),
    'fee_bps':Num(0,100),'slippage_bps':Num(0,100),'terminal_liquidation_cost':bool,
    'cost_solver_tolerance':Num(0),'cost_solver_iterations':Int(1),'bates_audit_file':str,
    'geometry':{'window':Int(3),'reference_windows':Int(2),'enter_quantile':Num(0,1),
        'exit_quantile':Num(0,1),'eigenvalue_floor':Num(0,1)},
    'bridge_history_end':str,
    'extra_parking_assets':ListOf({'name':str,'price_file':str,'date_column':str,'price_column':str,
        'annual_log_alpha':Num(-5,5),'alpha_source':str}),
    'cases':ListOf({'name':str,'kind':Choice(('control','geometry','fixed','benchmark')),'retention':Num(0,1),
        'parking':ListOf({'asset':str,'weight':Num(0,1)}),'drop_sectors':ListOf(str)})}


def load(path):
    path=Path(path).resolve();root=path.parent.parent
    cfg=_check(yaml.safe_load(path.read_text()),SCHEMA,'')
    print('GEOMETRY FORECAST CONFIG SOURCE:',path,flush=True)
    print(yaml.safe_dump(cfg,sort_keys=False),flush=True)
    contribution_schedule(cfg['contributions'],cfg['horizon_months'])
    if not 0<cfg['geometry']['enter_quantile']<cfg['geometry']['exit_quantile']<1:
        raise ValueError('Geometry quantiles must be strictly ordered inside (0,1)')
    if not 0<cfg['geometry']['eigenvalue_floor']<1 or not 0<cfg['cost_solver_tolerance']:
        raise ValueError('Positive geometry floor and solver tolerance required')
    names=[c['name'] for c in cfg['cases']]
    if len(names)!=len(set(names)):raise ValueError('Duplicate forecast case names')
    if len(cfg['models'])!=len(set(cfg['models'])):raise ValueError('Duplicate return models')
    if not 0<=cfg['cash_buffer']<1:raise ValueError('cash_buffer must be below one')
    if not any(c['name']=='annual_control' and c['kind']=='control' and c['retention']==1 for c in cfg['cases']):
        raise ValueError('An unscaled paired control is required')
    if any(c['retention']!=1 for c in cfg['cases'] if c['kind'] in {'benchmark','control'}):
        raise ValueError('Benchmark/control retention must be one')
    source=root/cfg['base_forecast_config'];fc=_check(yaml.safe_load(source.read_text()),old.SCHEMA,'')
    print('UNDERLYING FORECAST CONFIG SOURCE:',source,flush=True)
    print(yaml.safe_dump(fc,sort_keys=False),flush=True)
    if pd.Period(cfg['estimation_month'],'M').end_time>=pd.Timestamp(cfg['asof_date']):
        raise ValueError('Estimation month must finish before forecast date')
    if pd.Timestamp(cfg['initial_review_date'])>=pd.Timestamp(cfg['asof_date']):
        raise ValueError('Initial review must precede forecast date')
    lc=load_config(root/fc['base_config'],{
        'portfolio.weights_file':fc['weights_file'],'estimation.asof_month':cfg['estimation_month'],
        'simulation.horizon_months':cfg['horizon_months'],'simulation.initial_wealth':cfg['initial_wealth'],
        'simulation.contributions':cfg['contributions'],'models.bates.enabled':True,
        'models.bates.params.substeps_per_day':fc['bates']['headline_substeps_per_day']})
    print_config(lc,'raw-geometry-forecast')
    print('HORIZON AND FUNDING:',cfg['horizon_months'],'months;',cfg['initial_wealth'],'initial;',cfg['contributions'],'end-of-month contributions.',flush=True)
    if lc.cfg.accounting.contribution_allocation!='target_weights':
        raise ValueError('Geometry forecast currently requires explicit target_weights contribution allocation')
    print('Original forecast configs remain unchanged. The legacy expected_returns file is not used; forecast means are estimated from data.',flush=True)
    port=load_portfolio(lc);data=load_market_data(lc,port.assets)
    benchmark=fc['benchmark_ticker']
    spy=read_table(root/fc['benchmark_file'],fc['benchmark_date_column'])[[fc['benchmark_price_column']]]
    spy.columns=[benchmark]
    if benchmark in port.assets:raise ValueError('Benchmark duplicates held ticker')
    am=data.asset_monthly.copy();am[benchmark]=prices_to_monthly_returns(spy).iloc[:,0].reindex(am.index)
    analysis=replace(data,asset_monthly=am,asset_daily=None)
    f=lc.cfg.data.factors
    if f.kind!='simple_returns' or f.frequency!='daily':raise ValueError('Expected explicit daily RF source')
    rf=read_table(lc.resolve(f.file),f.date_column)[[fc['risk_free_column']]]
    if f.units=='percent':rf=rf/100
    elif f.units!='decimal':raise ValueError('Unexpected RF units')
    rf=daily_returns_to_monthly(rf,lc.cfg.data.min_trading_days_per_month).iloc[:,0].reindex(data.factor_monthly.index)
    if rf.isna().any():raise ValueError('Missing RF calibration history')
    out=root/cfg['output_dir'];out.mkdir(parents=True,exist_ok=True)
    ctx=SimpleNamespace(root=root,cfg=fc,lc=lc,port=port,data=analysis,rf=rf,
        rf_current=float(rf.iloc[-fc['rf_forecast_recent_months']:].mean()),out=out)
    assets=list(analysis.assets)
    px=read_table(lc.resolve(lc.cfg.data.assets.file),lc.cfg.data.assets.date_column)[port.assets].copy()
    for ticker,start in lc.raw['data']['asset_history_start_overrides'].items():
        px.loc[px.index.to_period('M')<pd.Period(str(start),'M'),ticker]=np.nan
    px=px.join(spy,how='inner');daily=px.pct_change(fill_method=None)
    daily=daily.loc[daily.index<pd.Timestamp(cfg['asof_date']),assets]
    valid=daily.notna().all(axis=1)
    if not valid.any():raise ValueError('No complete joint daily history')
    daily=daily.loc[valid.idxmax():]
    if not np.isfinite(daily.to_numpy()).all() or (daily<=-1).any().any():
        raise ValueError('Interior missing/invalid daily bridge data; no filling or row deletion')
    if len(daily)<cfg['geometry']['window']+cfg['geometry']['reference_windows']+cfg['days_per_month']:
        raise ValueError('Insufficient complete daily history for bridge and geometry seed')
    if port.sectors is None or port.sectors.isna().any():raise ValueError('Current basket requires frozen sector labels')
    weights=np.r_[port.weights[:-1],0.]
    if port.cash_weight!=0 or abs(weights.sum()-1)>1e-9:raise ValueError('Expected fully allocated input basket before cash buffer')
    labels=sorted(port.sectors.unique());matrix=np.zeros((len(assets),len(labels)))
    for j,label in enumerate(labels):
        keep=np.array([port.sectors[t]==label for t in port.assets]+[False])
        matrix[keep,j]=weights[keep]/weights[keep].sum()
    if not cfg['geometry']['window']>len(labels)>=2:raise ValueError('Invalid sector dimension')
    initial=daily.loc[daily.index<pd.Timestamp(cfg['initial_review_date'])].to_numpy()@matrix
    g=RollingGeometry(initial,1,cfg['geometry'])
    initial_off=bool(g.review(np.array([cfg['initial_risk_off']]))[0])
    seed=daily.to_numpy()@matrix
    # The bridge may end earlier than the geometry seed so that every extra parking asset
    # has a price on every bridge day; the cut is explicit config, never row deletion.
    bridge=daily.loc[daily.index<=pd.Timestamp(cfg['bridge_history_end'])]
    if bridge.index[-1]!=pd.Timestamp(cfg['bridge_history_end']):raise ValueError('bridge_history_end is not a daily history date')
    spy_log=np.log1p(bridge[benchmark].to_numpy());names=[];betas=[];resids=[];alphas=[];extra_info=[]
    for a in cfg['extra_parking_assets']:
        if a['name']=='BIL' or a['name'] in names:raise ValueError('Duplicate/reserved extra parking asset '+a['name'])
        price=read_table((root/a['price_file']).resolve(),a['date_column'])[a['price_column']]
        price=price.reindex(daily.index.union(price.index)).sort_index()
        r=np.log(price/price.shift(1)).reindex(bridge.index)
        if r.isna().any() or not np.isfinite(r.to_numpy()).all():
            raise ValueError('Extra parking asset '+a['name']+' lacks prices on bridge dates: '+str(list(r.index[r.isna()][:5])))
        x=r.to_numpy();b=float(np.cov(x,spy_log,ddof=1)[0,1]/np.var(spy_log,ddof=1));e=x-b*spy_log
        names.append(a['name']);betas.append(b);resids.append(e-e.mean());alphas.append(a['annual_log_alpha']/(12*cfg['days_per_month']))
        extra_info.append({'name':a['name'],'beta_to_benchmark':b,'historical_annual_log_alpha':float(e.mean()*252),
            'configured_annual_log_alpha':a['annual_log_alpha'],'alpha_source':a['alpha_source'],'bridge_rows':len(x)})
        print('EXTRA PARKING ASSET',json.dumps(extra_info[-1]),flush=True)
    extra={'names':names,'beta':np.array(betas),'alpha':np.array(alphas),
           'asset_sectors':[port.sectors[a] if a in port.sectors.index else None for a in assets],
           'resid':np.column_stack(resids) if names else np.zeros((len(bridge),0))}
    audit=root/cfg['bates_audit_file']
    if 'bates' in cfg['models'] and not json.loads(audit.read_text())['headline_eligible']:
        raise ValueError('Existing Bates moment audit did not pass')
    provenance={'asof':cfg['asof_date'],'monthly_fit_ends':str(data.last_month),
        'daily_joint_history_start':str(daily.index[0].date()),'daily_joint_history_end':str(daily.index[-1].date()),
        'joint_daily_rows':len(daily),'bridge_rows':len(bridge),'extra_parking_assets':extra_info,'sectors':labels,'assets':assets,'initial_risk_off':initial_off,
        'initial_review_excludes_date':cfg['initial_review_date'],'geometry_source':'unscaled current target-weight sector sleeves',
        'funding':{'initial_wealth':cfg['initial_wealth'],'contributions':cfg['contributions'],
            'total_contributed':cfg['initial_wealth']+sum(row['amount'] for row in cfg['contributions']),
            'contribution_timing':'after month returns, invested at current active target weights before next month returns',
            'performance_measure':'time-weighted returns exclude deposits and include investment costs'},
        'model_config':fc,'geometry_forecast_config':cfg,
        'daily_data_hash':hashlib.sha256(daily.to_numpy().tobytes()).hexdigest(),
        'weights_hash':hashlib.sha256(port.weights.tobytes()).hexdigest(),
        'math_source_hash':math_source_hash(),
        'source_hashes':{str(p.resolve().relative_to(root.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [path,source,Path(__file__),Path(geometry_module.__file__)]},
        'bates_audit_sha256':hashlib.sha256(audit.read_bytes()).hexdigest() if 'bates' in cfg['models'] else None,
        'limitations':['Retrospective overlay selected after viewing historical results; not independent validation.',
            'Monthly return-model state uses the last available cached factor month; daily geometry has a later price-history cutoff.',
            'Daily bridges add empirical joint within-month variation, not native daily HMM/Bates dynamics.',
            'Daily adjusted-return geometry differs from price-only QC signals.',
            '21-session model months and next-month first daily close approximate calendar-month/hourly execution.',
            'Constant Treasury-bill yield is a parking proxy, not a forecast of actual BIL price/yield paths.',
            'Current constituents/sector labels/annual target weights remain fixed; future stock selection is not simulated.',
            'Conditional Monte Carlo intervals exclude parameter, model and daily-bridge uncertainty.']}
    atomic_json(out/'provenance.json',provenance)
    (out/'resolved_config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    print('DAILY BRIDGE/SEED',len(daily),daily.index[0],daily.index[-1],'initial off',initial_off,flush=True)
    return ctx,cfg,np.log1p(bridge.to_numpy()),seed,matrix,weights,assets.index(benchmark),extra


def run(path):
    ctx,cfg,hist,seed,matrix,weights,benchmark,extra=load(path)
    means=old.mean_fit(ctx,ctx.data,ctx.rf,ctx.rf_current)
    means.table.to_csv(ctx.out/'mean_estimates.csv',index=False)
    atomic_json(ctx.out/'mean_details.json',means.details)
    all_rows=[]
    for model_name in cfg['models']:
        start=time.perf_counter();print('FITTING',model_name,flush=True)
        model=old.risk_fit(ctx,model_name,ctx.data,'geometry_'+model_name)
        if model_name=='bates':old.bates_domain(ctx,model)
        delta,_=model.reconciliation_delta(means.gross,model_rng(cfg['seed'],model_name,700))
        banks={c['name']:[] for c in cfg['cases']}
        for batch,begin in enumerate(range(0,cfg['paths'],cfg['batch_size'])):
            n=min(cfg['batch_size'],cfg['paths']-begin)
            simulated=model.simulate(n,cfg['horizon_months'],model_rng(cfg['seed'],model_name,701,batch),start=ctx.lc.cfg.simulation.start_state)
            provenance=json.loads((ctx.out/'provenance.json').read_text())
            result=simulate_overlay(simulated.asset_log+delta,hist,seed,provenance['initial_risk_off'],
                matrix,weights,benchmark,model_rng(cfg['seed'],model_name,702,batch),cfg,extra)
            for k,case in enumerate(cfg['cases']):
                wealth=result['wealth'][k];twr=result['monthly_twr'][k]
                banks[case['name']].append({'terminal':wealth[:,-1],'dd':result['drawdown'][k],
                    'cross':(wealth[:,1:]>=ctx.lc.cfg.simulation.target_wealth).any(axis=1),
                    'cagr':np.prod(1+twr,axis=1)**(12/cfg['horizon_months'])-1,
                    'mean':twr.mean(axis=1),'second':(twr*twr).mean(axis=1),
                    'cost':result['costs'][k],'exposure':result['mean_equity_weight'][k],
                    'off':result['risk_off_fraction'],'executions':result['executions'][k]})
                if cfg['save_raw_paths']:banks[case['name']][-1].update(wealth=wealth,twr=twr)
            print('PROGRESS',model_name,begin+n,'/',cfg['paths'],'seconds',round(time.perf_counter()-start,1),flush=True)
        arrays={};raw={}
        for case in cfg['cases']:
            name=case['name'];parts=banks[name];values={key:np.concatenate([p[key] for p in parts]) for key in parts[0]}
            arrays[name]=values['terminal']
            if cfg['save_raw_paths']:
                raw[name]={'wealth':values['wealth'],'monthly_twr':values['twr'],'terminal_wealth':values['terminal'],
                    'max_drawdown':values['dd'],'cagr':values['cagr'],'crossed_target':values['cross'],'costs':values['cost'],
                    'mean_equity_weight':values['exposure'],'risk_off_fraction':values['off'],'rebalances':values['executions']}
            s=ctx.lc.cfg.simulation
            row={'model':model_name,'case':name,**summarize(values['terminal'],values['dd'],values['cross'],values['cagr'],
                target=s.target_wealth,contributed=cfg['initial_wealth']+sum(c['amount'] for c in cfg['contributions']),percentiles=list(s.percentiles),
                dd_thresholds=list(s.drawdown_thresholds),es_alpha=s.expected_shortfall_alpha)}
            mean=values['mean'].mean();var=values['second'].mean()-mean*mean
            rf=(1+ctx.cfg['sharpe_risk_free_annual'])**(1/12)-1
            row.update(projected_sharpe=float(np.sqrt(12)*(mean-rf)/np.sqrt(var)),
                mean_cost=float(values['cost'].mean()),mean_equity_weight=float(values['exposure'].mean()),
                mean_geometry_signal_off_fraction=float(values['off'].mean()),mean_rebalances_after_initial=float(values['executions'].mean()))
            for target in ctx.cfg['targets']:
                hit=values['terminal']>=target
                row[f'p_ge_{target:g}']=float(hit.mean())
                row[f'mean_shortfall_{target:g}']=float(np.maximum(target-values['terminal'],0).mean())
            all_rows.append(row)
        reference=arrays['annual_control']
        paired=[]
        for name,terminal in arrays.items():
            diff=terminal-reference
            p=(terminal>=s.target_wealth).astype(float)-(reference>=s.target_wealth).astype(float)
            paired.append({'case':name,'target_wealth':float(s.target_wealth),'mean_terminal_difference':float(diff.mean()),
                'paired_mean_difference_mc_se':float(diff.std(ddof=1)/np.sqrt(len(diff))),
                'target_probability_difference':float(p.mean()),
                'paired_probability_difference_mc_se':float(p.std(ddof=1)/np.sqrt(len(p)))})
        np.savez_compressed(ctx.out/('terminal_'+model_name+'.npz'),**arrays)
        if cfg['save_raw_paths']:
            save_raw_results(ctx.out,'raw_paths_'+model_name,raw,{'model':model_name,'runner':'geometry_forecast',
                'config':str(Path(path).resolve().relative_to(Path(path).resolve().parents[2])),'horizon_months':cfg['horizon_months'],'initial_wealth':cfg['initial_wealth'],
                'contributions':cfg['contributions'],'target_wealth':float(s.target_wealth),'seed':cfg['seed'],
                'cases':cfg['cases'],'paired':'path i is the same simulated market scenario in every case'})
        atomic_json(ctx.out/('paired_'+model_name+'.json'),paired)
        atomic_json(ctx.out/('model_'+model_name+'.json'),old.pl._jsonable(model.diagnostics()))
        pd.DataFrame(all_rows).to_csv(ctx.out/'geometry_forecast_metrics.csv',index=False)
        atomic_json(ctx.out/'status.json',{'completed_models':list(dict.fromkeys(r['model'] for r in all_rows)),
            'requested_models':cfg['models'],'complete':model_name==cfg['models'][-1],
            'paths_per_model':cfg['paths'],'horizon_months':cfg['horizon_months']})
        print('MODEL COMPLETE',model_name,'seconds',round(time.perf_counter()-start,1),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);args=p.parse_args()
    with threadpool_limits(limits=1):run(args.config)


if __name__=='__main__':main()
