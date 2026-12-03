"""Local functional checks of generated study; not a native LEAN cloud preflight."""
import ast
import copy
import importlib.util
import json
import math
import hashlib
import sys
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'upload'))
import management as mg
from experiment_config import EXPERIMENT, ABLATION
from sizing_config import CONFIG
from sizing_rules import TargetWeights, portfolio_targets, quantities, validate_config
from shadow_ledger import ShadowBook
from review_capture import ReviewCapture
from ablation import validate_ablation, AblationController
import numpy as np
from overlay_models import geometry_signal
from overlay_config import CONFIG as OVERLAY
from strategy_config import CONFIG as STRATEGY
from analyze_sizing import read_diagnostics


def main():
    print('CONFIG SOURCE: ' + str(ROOT / 'upload/sizing_config.py'))
    print(json.dumps(CONFIG, sort_keys=True))
    validate_config(CONFIG)
    validate_ablation(ABLATION, EXPERIMENT)
    for key in CONFIG:
        broken = copy.deepcopy(CONFIG); broken.pop(key)
        try:validate_config(broken)
        except ValueError:pass
        else:raise AssertionError('Missing config key accepted: '+key)
    broken = {**CONFIG, 'typo': 1}
    try:validate_config(broken)
    except ValueError:pass
    else:raise AssertionError('Unknown config key accepted')

    class Symbol:
        def __init__(self, name): self.id=name;self.value=name
        def __str__(self): return self.id
    a,b,bil,gld,market = [Symbol(n) for n in ['A','B','BIL','GLD','SPY']]
    base={a:.7,b:.3};prices={a:100.,b:120.,bil:90.,gld:180.,market:200.}
    share=CONFIG['gold_parking']['gold_share']
    for bad in [{'ticker':'GLD'},{**CONFIG['gold_parking'],'typo':1},{'ticker':'GLD','gold_share':1.},{'ticker':'BIL','gold_share':.5}]:
        try:validate_config({**CONFIG,'gold_parking':bad})
        except ValueError:pass
        else:raise AssertionError('Invalid gold_parking accepted: '+str(bad))
    execution=copy.deepcopy(STRATEGY['execution'])
    cache={}; calls=[]; managers={}
    def fake_review(manager,cutoff):
        calls.append(cutoff)
        return .35,True,{'score':-10.,'entry_threshold':-2.,'exit_threshold':-1.,
                         'dimensions':2,'high_is_risk':False,'main_geometry':True}
    original=mg.advanced_review;mg.advanced_review=fake_review
    for row in ABLATION['books']:
        ctx=SimpleNamespace(cfg={'end_date':'2026-10-30'},market=market,pending=None,
            _formation_work=None,raw_signal_cache=cache,gold=gld,set_runtime_statistic=lambda *args:None)
        m=mg.ManagementController(ctx,{**EXPERIMENT,**row},None,bil,{})
        m.sectors={a:'Technology',b:'Industrials'}
        targets=m.annual_targets(base,date(2020,2,28));targets.validate()
        managers[row['name']]=m
        policy=mg.RULES[row['name']]
        expected=policy['retention']
        assert math.isclose(sum(w for s,w in targets.items() if s not in (bil,gld)),expected)
        assert (gld in targets)==(policy['parking'] in ('BIL_GLD','GLD') and expected<1)
        assert m.risk_off == (policy['kind']=='raw')
    assert len(calls)==1, 'Raw geometry must be computed once per shared review'

    for retention in [0.,.15,.35,.50,.65,.85,1.]:
        for parking in ['cash','BIL','BIL_GLD','GLD']:
            targets=portfolio_targets(base,retention,bil,parking,gld,share)
            q=quantities(300000.,targets,prices,.02,1e-6)
            equity=sum(q[s]*prices[s] for s in q if s not in (bil,gld))
            assert abs(equity-300000*.98*retention)<.001
            parking_value=q[bil]*prices[bil] if bil in q else 0.
            gold_value=q[gld]*prices[gld] if gld in q else 0.
            expected={'BIL':1.,'BIL_GLD':1-share,'GLD':0.,'cash':0.}[parking]*300000*.98*(1-retention)
            assert abs(parking_value-expected)<.001
            expected={'BIL_GLD':share,'GLD':1.,'BIL':0.,'cash':0.}[parking]*300000*.98*(1-retention)
            assert abs(gold_value-expected)<.001
    assert portfolio_targets(base,0,bil,'cash',gld,share)=={}
    assert portfolio_targets(base,0,bil,'cash',gld,share).cash_fraction==1
    assert portfolio_targets(base,0,bil,'BIL',gld,share)=={bil:1.}
    assert portfolio_targets(base,0,bil,'BIL_GLD',gld,share)=={bil:1-share,gld:share}
    assert portfolio_targets(base,0,bil,'GLD',gld,share)=={gld:1.}
    try:portfolio_targets({gld:1.},.35,bil,'BIL_GLD',gld,share)
    except ValueError:pass
    else:raise AssertionError('Gold parking overlapping the basket accepted')

    spec=importlib.util.spec_from_file_location('previous_shadow',ROOT.parent/'geometry_kelly/upload/shadow_ledger.py')
    previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
    old=previous.ShadowBook('old',300000.,execution,1000)
    new=ShadowBook('new',300000.,execution,1000)
    old.rebalance(base,prices,'initial','annual')
    new.rebalance(TargetWeights(base,0.),prices,'initial','annual')
    assert old.cash==new.cash and old.positions==new.positions and old.fees==new.fees
    assert old.fills==new.fills
    new.rebalance(portfolio_targets(base,0,bil,'cash',gld,share),prices,'riskoff','risk')
    assert not new.positions and new.cash>0 and new.fees>old.fees
    cash=ShadowBook('cash',300000.,execution,1000)
    bonds=ShadowBook('bil',300000.,execution,1000)
    cash.rebalance(portfolio_targets(base,.35,bil,'cash',gld,share),prices,'initial','annual')
    bonds.rebalance(portfolio_targets(base,.35,bil,'BIL',gld,share),prices,'initial','annual')
    cash_before=cash.cash;bil_before=bonds.cash
    cash.dividend(bil,.1,'dividend');bonds.dividend(bil,.1,'dividend')
    assert cash.cash==cash_before and bonds.cash>bil_before

    def unavailable(manager,cutoff):raise mg.SignalDataUnavailable('test missing historical close')
    mg.advanced_review=unavailable
    for name,m in managers.items():
        if mg.RULES[name]['kind']!='raw':continue
        prior=(m.scale,m.risk_off)
        assert m.attempt_review(date(2020,3,31),'monthly') is False
        assert (m.scale,m.risk_off)==prior and len(m.missed_reviews)==1
    first=mg.ManagementController(SimpleNamespace(market=market,raw_signal_cache={},gold=gld,
        set_runtime_statistic=lambda *args:None),{**EXPERIMENT,'name':'raw_bil_35','risk_method':'geometry_raw'},None,bil,{})
    first.base_weights=base;first.sectors={a:'Technology',b:'Industrials'}
    try:first.attempt_review(date(2020,3,31),'annual')
    except mg.SignalDataUnavailable:pass
    else:raise AssertionError('Missing initial signal must stop')
    mg.advanced_review=original

    # Score and thresholds still match sample-correlation geometry exactly.
    x=np.random.default_rng(17).normal(size=(312,4))
    scores=[.5*np.log(np.maximum(np.linalg.eigvalsh(np.corrcoef(x[i:i+60].T)),1e-8)).mean() for i in range(253)]
    actual=geometry_signal(x,'geometry_raw',OVERLAY)
    np.testing.assert_allclose(actual[:3],[scores[-1],np.quantile(scores[:-1],.15),np.quantile(scores[:-1],.35)],atol=1e-14)

    accepted=[]
    class Insight:
        @staticmethod
        def price(symbol,period,direction,source_model,weight,tag):
            return SimpleNamespace(id=str(len(accepted)),tag=tag,weight=weight)
    algorithm=SimpleNamespace(algorithm_id='local-check',market=market,cfg=STRATEGY,_gold_parking=gld,
        emit_insights=lambda *items:accepted.extend(items),
        insights=SimpleNamespace(get_insights=lambda:accepted),set_runtime_statistic=lambda *args:None)
    detector={k:OVERLAY[k] for k in ['window','reference_windows','lower_enter_quantile','lower_exit_quantile','eigenvalue_floor']}
    capture=ReviewCapture(algorithm,CONFIG,detector,Insight,'flat')
    capture.save(managers);n=len(accepted);capture.save(managers)
    assert len(accepted)==n
    tags=[json.loads(i.tag) for i in accepted]
    assert sum(t['kind']=='review' for t in tags)==1
    assert sum(t['kind']=='missed_review' for t in tags)==1
    assert sum(t['kind']=='policy' for t in tags)==len(CONFIG['policies'])
    assert all(len(i.tag)<=CONFIG['capture']['max_tag_characters'] for i in accepted)
    decoded=read_diagnostics([{'tag':i.tag} for i in reversed(accepted)],CONFIG['capture']['source_model'])
    assert len(decoded['reviews'])==1 and len(decoded['missed_reviews'])==1
    assert decoded['missed_reviews'][0]['review_kind']=='monthly'
    accepted.clear()
    manager=managers[CONFIG['default_book']]
    reason=manager.missed_reviews[0]['reason']
    manager.missed_reviews[0]['reason']='long diagnostic '+('x'*2500)
    capture=ReviewCapture(algorithm,CONFIG,detector,Insight,'flat');capture.save(managers)
    decoded=read_diagnostics([{'tag':i.tag} for i in reversed(accepted)],CONFIG['capture']['source_model'])
    assert decoded['missed_reviews'][0]['reason']==manager.missed_reviews[0]['reason']
    incomplete=[{'tag':i.tag} for i in accepted if not ('"part_index":1' in i.tag)]
    try:read_diagnostics(incomplete,CONFIG['capture']['source_model'])
    except ValueError:pass
    else:raise AssertionError('Missing diagnostic text chunk accepted')
    manager.missed_reviews[0]['reason']=reason

    accepted.clear();mg.advanced_review=fake_review
    sys.modules['AlgorithmImports']=SimpleNamespace(Insight=Insight,InsightDirection=SimpleNamespace(FLAT='flat'))
    algorithm.cfg=STRATEGY
    algorithm.time=datetime(2020,2,28,13)
    algorithm._capture_allocation=lambda record:None
    algorithm._management_session_closes=lambda *args:{}
    algorithm._close_for_day=lambda:datetime(2020,3,2,16)
    algorithm._next_session_date=lambda day:date(2020,3,2)
    algorithm.securities={s:SimpleNamespace(is_tradable=True,has_data=True) for s in prices}
    algorithm.transactions=SimpleNamespace(get_order_by_id=lambda identifier:SimpleNamespace(tag='annual'))
    controller=AblationController(algorithm,ABLATION,EXPERIMENT,None,bil,{})
    controller.annual_targets(base,date(2020,2,28),{a:'Technology',b:'Industrials'})
    assert controller.contexts['raw_cash_00'].pending=={}
    assert controller.contexts['raw_cash_00'].pending is not None
    algorithm.time=datetime(2020,3,2,10)
    bars={s:SimpleNamespace(end_time=algorithm.time,close=p) for s,p in prices.items()}
    controller.execute_pending(SimpleNamespace(bars={s:v for s,v in bars.items() if s!=bil}))
    assert not controller.books['annual_control'].positions, 'Paired execution must wait for BIL'
    controller.execute_pending(SimpleNamespace(bars={s:v for s,v in bars.items() if s!=gld}))
    assert not controller.books['annual_control'].positions, 'Paired execution must wait for GLD'
    controller.execute_pending(SimpleNamespace(bars=bars))
    assert controller.books['raw_cash_00'].positions=={}
    assert controller.books['raw_cash_00'].cash==300000.
    assert set(controller.books['raw_bil_00'].positions)=={bil}
    gold_book=controller.books['raw_bilgld_35']
    assert gld in gold_book.positions and bil in gold_book.positions
    assert abs(gold_book.positions[gld]*prices[gld]-gold_book.positions[bil]*prices[bil])<1., 'BIL/GLD split must be 50/50'
    assert gld in controller.books['raw_gld_35'].positions and bil not in controller.books['raw_gld_35'].positions
    control=controller.books['annual_control']
    by_sid={str(s.id):s for s in prices}
    for fill in control.fills:
        event=SimpleNamespace(order_id=1,symbol=by_sid[fill['sid']],fill_quantity=fill['quantity'],fill_price=fill['price'],
            order_fee=SimpleNamespace(value=SimpleNamespace(amount=fill['fee'],currency='USD')))
        controller.native_fill(event)
    assert not controller.pending_native
    assert all(ctx.pending is None for ctx in controller.contexts.values())
    mg.advanced_review=original
    for path in (ROOT/'upload').glob('*.py'):
        ast.parse(path.read_text());assert path.stat().st_size<32000
    manifest=json.loads((ROOT/'upload/upload_manifest.json').read_text())
    for name,digest in manifest['files'].items():
        assert hashlib.sha256((ROOT/'upload'/name).read_bytes()).hexdigest()==digest
    (ROOT/'verification.json').write_text(json.dumps({
        'release':manifest['release'],'checks_passed':True,'native_cloud_run_performed':False,
        'files':len(manifest['files']),'books':len(CONFIG['policies']),
        'checks':['strict config','shared raw signal','all cash/BIL/BIL_GLD/GLD retention endpoints',
            'native-control ledger parity','full liquidation','fees and dividends',
            'missing-review retention and initial failure','readable diagnostic persistence',
            'multipart diagnostic roundtrip and corruption rejection',
            'paired ablation execution and native fill reconciliation','QC file limits and manifest hashes'],
        'package_sha256':hashlib.sha256((ROOT/'raw_geometry_sizing_upload.zip').read_bytes()).hexdigest(),
    },indent=2)+'\n')
    print('PASS: strict config; '+str(len(CONFIG['policies']))+' books; BIL/GLD split and all-gold; shared raw signal; all sizing/cash endpoints; native-control parity; full exit; fees/dividends; missing-review retention; readable diagnostic persistence; paired ablation scheduler and native fills; QC file limits.')


if __name__=='__main__':main()
