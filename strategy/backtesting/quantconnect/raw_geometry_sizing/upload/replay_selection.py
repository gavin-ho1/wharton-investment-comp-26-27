"""Consume archived point-in-time targets. Never screen, rank, or re-optimize."""
import json,math
from datetime import date,datetime
import pandas as pd
from frozen_allocations import ARCHIVE

RELEASE_ID = '2026-12-03-raw-sizing3-gold'

class MissingData(RuntimeError):pass


def validate_archive(archive,decision_dates):
    keys={'schema_version','source_run_id','source_status','decision_dates','allocations'}
    if not isinstance(archive,dict) or 'schema_version' not in archive:raise ValueError('Allocation archive missing/unknown keys')
    version=archive['schema_version']
    if version==2:keys.add('scheduled_decision_dates')
    if version not in {1,2}:raise ValueError('Unsupported allocation archive schema_version')
    if set(archive)!=keys:raise ValueError('Allocation archive missing/unknown keys')
    if archive['source_status']!='verified_dated_targets':
        raise ValueError('Missing verified allocation archive: NAV curves and last 100 orders cannot reconstruct all annual targets. Supply dated SID/weight/sector records from the original run; screening will NOT run.')
    if not isinstance(archive['source_run_id'],str) or not archive['source_run_id']:raise ValueError('Missing allocation source_run_id')
    schedule=archive['scheduled_decision_dates'] if version==2 else archive['decision_dates']
    if schedule!=decision_dates:raise ValueError('Archived scheduled decision_dates must match strategy_config.py exactly')
    actual_dates=archive['decision_dates']
    if not isinstance(actual_dates,list) or len(actual_dates)!=len(schedule) or sorted(set(actual_dates))!=actual_dates:
        raise ValueError('Actual allocation decision_dates must be complete, sorted and unique')
    if not isinstance(archive['allocations'],list) or len(archive['allocations'])!=len(decision_dates):raise ValueError('Missing annual allocation records')
    for i,(row,expected,actual) in enumerate(zip(archive['allocations'],decision_dates,actual_dates)):
        row_keys={'decision_date','known_at','holdings'}
        if version==2:row_keys.add('scheduled_decision_date')
        if set(row)!=row_keys or row['decision_date']!=actual:raise ValueError('Missing/unknown or unordered allocation fields')
        scheduled=row['scheduled_decision_date'] if version==2 else actual
        if scheduled!=expected or actual<expected or (i+1<len(schedule) and actual>=schedule[i+1]):
            raise ValueError('Actual allocation is outside its recorded scheduled slot')
        stamp=datetime.fromisoformat(row['known_at'])
        if stamp.tzinfo is not None or stamp.date()!=date.fromisoformat(actual):raise ValueError('known_at must be original formation-day local timestamp')
        if not isinstance(row['holdings'],list) or not row['holdings']:raise ValueError('Empty archived holdings')
        seen=set();total=0.
        for h in row['holdings']:
            if set(h)!={'sid','ticker','weight','sector'}:raise ValueError('Missing/unknown archived holding fields')
            for k in ['sid','ticker','sector']:
                if not isinstance(h[k],str) or not h[k]:raise ValueError('Missing archived '+k)
            if h['sid'] in seen:raise ValueError('Duplicate archived SID')
            seen.add(h['sid']);w=h['weight']
            if isinstance(w,bool) or not isinstance(w,(int,float)) or not math.isfinite(w) or w<0:raise ValueError('Invalid archived weight')
            total+=w
        if abs(total-1)>1e-8:raise ValueError('Archived weights do not sum to one')
    return archive


class FrozenAllocationEngine:
    def __init__(self,algorithm):self.algorithm=algorithm

    def initialize_historical_selection(self):
        a=self.algorithm

        validate_archive(ARCHIVE,a.cfg['decision_dates'])


        a.decisions=[date.fromisoformat(day) for day in ARCHIVE['decision_dates']]
        from AlgorithmImports import Symbol,SecurityIdentifier


        for row in ARCHIVE['allocations']:
            for holding in row['holdings']:
                symbol=Symbol(SecurityIdentifier.parse(holding['sid']),holding['ticker'])
                if str(symbol.id)!=holding['sid']:raise ValueError('Archived SID changed on parse: '+holding['sid'])
        a.log('ALLOCATION ARCHIVE SOURCE: frozen_allocations.py '+json.dumps(ARCHIVE,sort_keys=True))

    def _advance_formation(self):
        from AlgorithmImports import Symbol,SecurityIdentifier
        a=self.algorithm
        if a.next_formation>=len(a.decisions):return
        cutoff=a.decisions[a.next_formation]
        if a.time.date()<cutoff:return
        if a.time.date()!=cutoff:raise RuntimeError('Missed archived allocation decision session')
        if a.pending is not None:raise RuntimeError('Previous annual target still pending')
        record=ARCHIVE['allocations'][a.next_formation]
        if a.time<datetime.fromisoformat(record['known_at']):return
        weights={};sectors={}
        for h in record['holdings']:
            symbol=Symbol(SecurityIdentifier.parse(h['sid']),h['ticker'])
            if str(symbol.id)!=h['sid']:raise RuntimeError('Archived SID parse changed identity')
            if symbol not in a.securities:a._subscribe_continuation(symbol)
            weights[symbol]=h['weight'];sectors[symbol]=h['sector']
        if a.previous_benchmark is None:
            from AlgorithmImports import DataNormalizationMode
            end=pd.Timestamp(cutoff)
            history=a._price_histories({'market':a.market},end-pd.Timedelta(days=20),end,DataNormalizationMode.RAW)
            if 'market' not in history:raise RuntimeError('No pre-formation benchmark history')
            a.previous_benchmark=float(history['market'].iloc[-1])
        a.formation_date=cutoff
        a.pending=a._ablation.annual_targets(weights,cutoff,sectors)
        a.next_formation+=1;a.replay_phase='waiting_for_order_submission'
        a.debug('FROZEN_ALLOCATION_LOADED date='+str(cutoff)+' holdings='+str(len(weights)))

RELEASE_ID = '2026-12-03-raw-sizing3-gold'
