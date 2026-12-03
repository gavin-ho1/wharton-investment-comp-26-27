"""Reuse a verified allocation prefix, then resume original annual screening.

No pre-date publication, screening, ranking, or EP optimization for cached years.
"""
import hashlib,json
from datetime import date,datetime
import pandas as pd
from allocation_capture import canonical,validate_record,validate_schedule,scheduled_slot

RELEASE_ID='2026-12-01-management1'


def validate_prefix(prefix,schedule):
    if not isinstance(prefix,dict) or set(prefix)!={'archive','payload_sha256'}:raise ValueError('PREFIX missing/unknown keys')
    archive=prefix['archive'];validate_schedule(schedule)
    if hashlib.sha256(canonical(archive).encode()).hexdigest()!=prefix['payload_sha256']:
        raise ValueError('Recovered allocation prefix checksum mismatch')
    base={'schema_version','source_run_id','source_status','decision_dates','allocations'}
    version=archive['schema_version']
    if version==2:base.add('scheduled_decision_dates')
    if version not in {1,2} or set(archive)!=base:raise ValueError('Unsupported recovered allocation schema')
    expected=archive['scheduled_decision_dates'] if version==2 else archive['decision_dates']
    if expected!=schedule:raise ValueError('Recovered prefix schedule differs from strategy config')
    if archive['source_status'] not in {'partial_dated_targets','verified_dated_targets'}:
        raise ValueError('Recovered prefix is not verified capture data')
    rows=archive['allocations']
    if not rows or len(rows)>len(schedule):raise ValueError('Invalid recovered prefix length')
    seen=[]
    for i,row in enumerate(rows):
        if version==2:
            if set(row)!={'decision_date','known_at','holdings','scheduled_decision_date'}:raise ValueError('Unknown prefix row fields')
            if row['scheduled_decision_date']!=schedule[i]:raise ValueError('Missing/reordered recovered annual slot')
            record={k:v for k,v in row.items() if k!='scheduled_decision_date'}
        else:record=row
        validate_record(record)
        if version==1 and record['decision_date']!=schedule[i]:raise ValueError('Legacy prefix dates must equal scheduled dates')
        scheduled_slot(record['decision_date'],schedule,schedule[i]);seen.append(record['decision_date'])
    if sorted(set(seen))!=seen:raise ValueError('Recovered prefix actual dates must be unique and ordered')
    if version==2 and archive['decision_dates']!=seen:raise ValueError('Recovered prefix actual-date list differs from records')
    return archive


def restored_symbol(holding,Symbol,SecurityIdentifier):
    sid=SecurityIdentifier.parse(holding['sid'])
    # Legacy captures used Symbol.ToString(), which can be the entire SID.
    # Use the SID's own birth label for construction; LEAN's SID/map-file data
    # path resolves historical renames. Never search today's ticker/company.
    label=sid.symbol if holding['ticker']==holding['sid'] else holding['ticker']
    result=Symbol(sid,label)
    if str(result.id)!=holding['sid']:raise ValueError('Recovered SID parse changed identity')
    return result


class PrefixReplay:
    def __init__(self,algorithm,prefix):
        from AlgorithmImports import Symbol,SecurityIdentifier
        self.a=algorithm;self.archive=validate_prefix(prefix,algorithm.cfg['decision_dates'])
        self.rows=self.archive['allocations'];self.waiting=None;self.symbols={};self.reused=0

        for row in self.rows:
            for h in row['holdings']:
                s=restored_symbol(h,Symbol,SecurityIdentifier)
                if str(s.id)!=h['sid']:raise ValueError('Recovered SID parse changed identity')
        algorithm.log('PREFIX SOURCE: recovered_allocations.py '+json.dumps({
            'source_run_id':self.archive['source_run_id'],'payload_sha256':prefix['payload_sha256'],
            'cached_dates':[r['decision_date'] for r in self.rows],
            'uncached_dates':algorithm.cfg['decision_dates'][len(self.rows):]},sort_keys=True))
        algorithm.set_runtime_statistic('Recovered allocations',str(len(self.rows))+' cached; original screening for remaining dates')

    def owns_next_slot(self):return self.a.next_formation<len(self.rows)

    def _start(self,subscribe):
        from AlgorithmImports import Symbol,SecurityIdentifier
        a=self.a;row=self.rows[a.next_formation];day=date.fromisoformat(row['decision_date'])
        if a.time.date()<day:return False
        if a.time.date()!=day:raise RuntimeError('Missed actual recovered formation date '+str(day))
        if a.pending is not None:raise RuntimeError('Prior native annual plan still pending before recovered formation')
        self.symbols={}
        for h in row['holdings']:
            s=restored_symbol(h,Symbol,SecurityIdentifier)
            if subscribe and s not in a.securities:a._subscribe_continuation(s)
            self.symbols[h['sid']]=s
        self.waiting=row;a.formation_date=day;a._formation_work={'phase':'recovered_prefix','cutoff':pd.Timestamp(day)}
        a.replay_phase='waiting_for_recovered_known_at'
        return True

    def select(self):
        from AlgorithmImports import Universe
        a=self.a
        if a._universe_refresh is not None:
            out=a._universe_refresh;a._universe_refresh=None;return out
        if self.waiting is not None:return Universe.UNCHANGED
        if not self._start(False):return Universe.UNCHANGED
        return list(self.symbols.values())

    def advance(self):
        """Return True when this annual slot belongs to the cached path."""
        if not self.owns_next_slot():return False
        a=self.a
        if self.waiting is None and not self._start(True):return True
        row=self.waiting
        if a.time.date()!=date.fromisoformat(row['decision_date']):raise RuntimeError('Recovered formation spilled into another session')
        if a.time<datetime.fromisoformat(row['known_at']):return True
        # Universe callbacks return symbols for LEAN to subscribe. If the clock
        # started this work directly, add any remaining feeds here in OnData.
        for symbol in self.symbols.values():
            if symbol not in a.securities:a._subscribe_continuation(symbol)
        cutoff=pd.Timestamp(row['decision_date'])
        if a.previous_benchmark is None:
            from AlgorithmImports import DataNormalizationMode
            data=a._price_histories({'market':a.market},cutoff-pd.Timedelta(days=20),cutoff,DataNormalizationMode.RAW)
            if 'market' not in data or data['market'].empty:raise RuntimeError('Missing recovered-formation benchmark history')
            a.previous_benchmark=float(data['market'].iloc[-1])
        weights={self.symbols[h['sid']]:h['weight'] for h in row['holdings']}
        sectors={self.symbols[h['sid']]:h['sector'] for h in row['holdings']}


        a.pending=a._ablation.annual_targets(weights,cutoff.date(),sectors)
        a.next_formation+=1;self.reused+=1
        proxies=set(a.proxy_symbols.values())
        a._universe_refresh=[s for s in weights if s not in proxies]
        a._formation_work=None;self.waiting=None;a.replay_phase='waiting_for_order_submission'
        a.set_runtime_statistic('Recovered allocations',str(self.reused)+'/'+str(len(self.rows))+' reused; no screening/optimization for cached dates')
        a.debug('RECOVERED_ALLOCATION_READY date='+str(cutoff.date())+' known_at='+row['known_at'])
        return True
