"""Actual capture/decoder contract: durable packets survive later failures."""
import copy,importlib.util,json,sys
from datetime import date,datetime
from pathlib import Path
from types import SimpleNamespace as NS
import pytest

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('allocation_capture_test',ROOT/'source/allocation_capture.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
CFG={'transport':'downloadable_insights','source_model':'allocation_archive_v1','period_seconds':60,'max_tag_characters':2000,'max_holdings':500}

class Symbol(str):
    @property
    def value(self):return str(self)
    @property
    def id(self):return self+' SID'


def record(day='2016-10-31'):
    a,b,z=map(Symbol,['A','B','ZERO'])
    return m.allocation_record({a:.6999991234567891,b:.3000008765432109,z:0.},
        {a:'Technology',b:'Broad Equity (ETF)',z:'Zero weight'},date.fromisoformat(day),datetime.fromisoformat(day+' 13:19:00'))


def export(records,schedule):
    return [{'tag':p['tag'],'weight':p['weight'],'sourceModel':CFG['source_model']}
        for r in records for p in m.packets(r,'test-run',schedule,CFG)]


def test_ten_year_exact_weight_sector_sid_roundtrip_and_out_of_order_export():
    dates=[str(y)+'-10-31' for y in range(2016,2026)]
    records=[record(day) for day in dates]
    # Round-trip real JSON wire format, reverse packet order, preserve exact float values.
    payload=json.loads(json.dumps(export(records,dates)))[::-1]
    archive=m.read_insights(payload)
    assert archive['allocations']==[{**r,'scheduled_decision_date':r['decision_date']} for r in records] and archive['decision_dates']==dates
    assert archive['source_run_id']=='test-run' and archive['source_status']=='verified_dated_targets'
    assert len(payload)==40  # three holdings (including zero), plus manifest, per date


@pytest.mark.parametrize('fault',['missing_holding','missing_manifest','duplicate','checksum','weight','sector','mixed_run','missing_year','future_timestamp','bad_count','missing_tag'])
def test_corrupted_incomplete_or_mixed_capture_cannot_become_valid_replay(fault):
    dates=['2016-10-31','2017-10-31'];data=export([record(day) for day in dates],dates)
    if fault=='missing_holding':data.pop(0)
    elif fault=='missing_manifest':data.pop(3)
    elif fault=='duplicate':data.append(copy.deepcopy(data[0]))
    elif fault=='missing_year':data=data[:4]
    elif fault=='missing_tag':del data[0]['tag']
    elif fault=='weight':data[0]['weight']=.4
    else:
        i=3 if fault in {'checksum','bad_count'} else 0
        p=json.loads(data[i]['tag'])
        if fault=='checksum':p['sha256']='0'*64
        elif fault=='sector':p['holding']['sector']='Changed sector'
        elif fault=='mixed_run':p['source_run_id']='other-run'
        elif fault=='future_timestamp':p['known_at']='2018-10-31 13:19:00'
        elif fault=='bad_count':p['count']=999
        data[i]['tag']=json.dumps(p)
    with pytest.raises(ValueError):m.read_insights(data)


def test_non_archive_insights_do_not_change_reconstructed_targets():
    data=export([record()],['2016-10-31'])
    expected=m.read_insights(data)
    data.extend([{'tag':'unrelated alpha'},{'tag':'{"something":"else"}'}])
    assert m.read_insights({'insights':data})==expected
    assert m.read_insights({'Insights':data})==expected
    with pytest.raises(ValueError,match='Download Insights'):m.read_insights({'runtimeStatistics':{}})


def test_capture_strict_config_no_hidden_defaults():
    for key in CFG:
        bad=dict(CFG);bad.pop(key)
        with pytest.raises(ValueError,match='missing'):m.validate_capture(bad)
    with pytest.raises(ValueError,match='unknown'):m.validate_capture({**CFG,'typo':1})
    for key in ['period_seconds','max_tag_characters','max_holdings']:
        with pytest.raises(ValueError):m.validate_capture({**CFG,key:True})


class Insight:
    sequence=0
    @classmethod
    def price(cls,symbol,period,direction,source_model,weight,tag):
        cls.sequence+=1
        return NS(id=cls.sequence,symbol=symbol,weight=weight,tag=tag,source_model=source_model)


def algorithm(accept=lambda x:x):
    stored=[];runtime={}
    a=NS(algorithm_id='test-run',market='SPY',cfg={'decision_dates':['2016-10-31']},
        insights=NS(get_insights=lambda:stored),set_runtime_statistic=lambda k,v:runtime.update({k:v}))
    a.emit_insights=lambda *xs:stored.extend(accept(x) for x in xs)
    return a,stored,runtime


def test_immediate_capture_is_idempotent_and_independent_of_end_of_run():
    a,stored,runtime=algorithm();capture=m.AllocationCapture(a,CFG,Insight,'flat');r=record()
    capture.save(r);capture.save(r)
    assert len(stored)==4 and capture.emitted==4 and len(capture.saved)==1
    try:raise RuntimeError('Unrelated future model failure')
    except RuntimeError:pass
    archive=m.read_insights([{'tag':i.tag,'weight':i.weight} for i in stored])
    assert archive['allocations']==[{**r,'scheduled_decision_date':r['decision_date']}] and 'Download Insights' in runtime['Allocation archive']
    changed=copy.deepcopy(r);changed['holdings'][0]['sector']='Changed'
    with pytest.raises(RuntimeError,match='Changed allocation'):capture.save(changed)


def test_capture_detects_silent_platform_drop_or_tag_mutation():
    a,stored,_=algorithm();a.emit_insights=lambda *xs:None
    with pytest.raises(RuntimeError,match='rejected'):m.AllocationCapture(a,CFG,Insight,'flat').save(record())
    def change(insight):return NS(**{**vars(insight),'tag':insight.tag[:40]})
    a,stored,_=algorithm(change)
    with pytest.raises(RuntimeError,match='changed'):m.AllocationCapture(a,CFG,Insight,'flat').save(record())


def test_limits_and_zero_weights_are_preserved():
    with pytest.raises(ValueError,match='holding limit'):m.packets(record(),'run',['2016-10-31'],{**CFG,'max_holdings':2})
    with pytest.raises(ValueError,match='tag exceeds'):m.packets(record(),'run',['2016-10-31'],{**CFG,'max_tag_characters':20})
    r=record();assert r['holdings'][-1]['weight']==0.
    assert m.read_insights(export([r],['2016-10-31']))['allocations']==[{**r,'scheduled_decision_date':r['decision_date']}]


def test_real_ablation_captures_before_a_management_failure():
    from test_management import combined_replay,Symbol as RealSymbol
    replay=combined_replay();a=replay.a
    def fail(*args):raise RuntimeError('Injected later management failure')
    a._ablation.managers['annual_control'].annual_targets=fail
    weights={RealSymbol('SPY'):.3,RealSymbol('A'):.7};sectors={RealSymbol('SPY'):'ETF',RealSymbol('A'):'Tech'}
    with pytest.raises(RuntimeError,match='later management'):
        a._ablation.annual_targets(weights,a.time.date(),sectors)
    assert len(a.captured_allocations)==1
    assert a.captured_allocations==a._ablation.annual_target_records
    assert a.captured_allocations[0]['holdings'][0]['sector']=='Tech'


def test_generated_main_guards_old_helpers_and_probe_uses_single_managed_base():
    import ast
    main=(ROOT/'ablation/main.py').read_text()
    assert "allocation_capture_contract!='durable_insights_v1'" in main
    assert 'NullPortfolioConstructionModel()' in main and 'NullExecutionModel()' in main
    probe=ROOT/'allocation_capture_probe.py';tree=ast.parse(probe.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
    assert len(cls.bases)==1 and cls.bases[0].id=='QCAlgorithm'
    assert 'market_order(' not in probe.read_text()


def test_native_symbol_display_string_is_not_used_as_ticker():
    class NativeSymbol:
        id='AAPL R735QTJ8XC9X'
        value='AAPL'
        def __str__(self):return self.id
    symbol=NativeSymbol()
    r=m.allocation_record({symbol:1.},{symbol:'Technology'},date(2016,10,31),datetime(2016,10,31,13,19))
    assert r['holdings'][0]['sid']=='AAPL R735QTJ8XC9X'
    assert r['holdings'][0]['ticker']=='AAPL'


def test_actual_2022_november_callback_maps_to_october_slot_without_backdating():
    schedule=['2016-10-31','2017-10-31','2018-10-31','2019-10-31','2020-10-30','2021-10-29','2022-10-31','2023-10-31','2024-10-31','2025-10-31']
    a,stored,runtime=algorithm();a.cfg['decision_dates']=schedule
    capture=m.AllocationCapture(a,CFG,Insight,'flat')
    for scheduled in schedule:
        actual='2022-11-01' if scheduled=='2022-10-31' else scheduled
        r=record(actual)
        if actual=='2022-11-01':r['known_at']='2022-11-01 14:28:00'
        capture.save(r)
    archive=m.read_insights([{'tag':i.tag,'weight':i.weight} for i in stored])
    assert archive['schema_version']==2 and archive['scheduled_decision_dates']==schedule
    assert archive['decision_dates'][6]=='2022-11-01'
    delayed=archive['allocations'][6]
    assert delayed['scheduled_decision_date']=='2022-10-31'
    assert delayed['decision_date']=='2022-11-01' and delayed['known_at']=='2022-11-01 14:28:00'
    assert len(capture.saved)==10 and '2022-11-01 actual' in runtime['Allocation timing']


def test_legacy_downloads_remain_readable_and_can_salvage_complete_prefix_only():
    schedule=['2016-10-31','2017-10-31'];rows=export([record()],schedule)
    for row in rows:
        p=json.loads(row['tag']);p['archive']=m.LEGACY_FORMAT;p.pop('scheduled_decision_date')
        row['tag']=json.dumps(p)
    with pytest.raises(ValueError,match='Incomplete'):m.read_insights(rows)
    partial=m.read_insights(rows,allow_partial=True)
    assert partial['schema_version']==1 and partial['source_status']=='partial_dated_targets'
    assert partial['allocations']==[record()] and partial['decision_dates']==schedule
    # Explicit partial extraction never blesses missing/corrupt rows within a date.
    with pytest.raises(ValueError,match='Missing allocation holding'):m.read_insights(rows[1:],allow_partial=True)


@pytest.mark.parametrize('actual',['2022-10-28','2023-10-31'])
def test_delays_cannot_steal_an_earlier_or_next_annual_slot(actual):
    with pytest.raises(ValueError,match='outside scheduled slot'):
        m.packets(record(actual),'run',['2022-10-31','2023-10-31'],CFG,'2022-10-31')


def test_duplicate_configured_schedule_fails_at_startup_not_year_seven():
    a,_,_=algorithm();a.cfg['decision_dates']=['2022-10-31','2022-10-31']
    with pytest.raises(ValueError,match='unique sorted'):m.AllocationCapture(a,CFG,Insight,'flat')


def test_delayed_date_requires_explicit_slot_for_standalone_packet_construction():
    with pytest.raises(ValueError,match='Unknown scheduled'):
        m.packets(record('2022-11-01'),'run',['2022-10-31'],CFG)
