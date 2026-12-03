"""Durable allocation metadata via QC's downloadable Insights, not log/Object Store."""
import hashlib,json,math
from datetime import date,datetime,timedelta

RELEASE_ID = '2026-12-03-raw-sizing3-gold'
FORMAT='allocation_archive_v2'
LEGACY_FORMAT='allocation_archive_v1'


def validate_capture(c):
    keys={'transport','source_model','period_seconds','max_tag_characters','max_holdings'}
    if not isinstance(c,dict) or set(c)!=keys:raise ValueError('ALLOCATION_CAPTURE missing/unknown keys')
    if c['transport']!='downloadable_insights':raise ValueError('Unknown allocation capture transport')
    if not isinstance(c['source_model'],str) or not c['source_model']:raise ValueError('Missing allocation source_model')
    for key in ['period_seconds','max_tag_characters','max_holdings']:
        if type(c[key]) is not int or c[key]<1:raise ValueError('Invalid ALLOCATION_CAPTURE.'+key)
    return c


def canonical(record):return json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False)


def validate_record(record):
    if set(record)!={'decision_date','known_at','holdings'}:raise ValueError('Missing/unknown allocation record fields')
    cutoff=date.fromisoformat(record['decision_date']);stamp=datetime.fromisoformat(record['known_at'])
    if stamp.tzinfo is not None or stamp.date()!=cutoff:raise ValueError('Allocation known_at must be formation-day local time')
    if not isinstance(record['holdings'],list) or not record['holdings']:raise ValueError('Empty allocation holdings')
    seen=set();total=0.
    for h in record['holdings']:
        if set(h)!={'sid','ticker','weight','sector'}:raise ValueError('Missing/unknown allocation holding fields')
        for key in ['sid','ticker','sector']:
            if not isinstance(h[key],str) or not h[key]:raise ValueError('Missing allocation '+key)
        if h['sid'] in seen:raise ValueError('Duplicate allocation SID')
        seen.add(h['sid']);w=h['weight']
        if isinstance(w,bool) or not isinstance(w,(float,int)) or not math.isfinite(w) or not 0<=w<=1:
            raise ValueError('Invalid allocation weight')
        total+=w
    if abs(total-1)>1e-8:raise ValueError('Allocation weights must sum to one')
    if [h['sid'] for h in record['holdings']]!=sorted(seen):raise ValueError('Archive holdings must be sorted by SID')
    return record


def allocation_record(weights,sectors,cutoff,known_at):
    if set(weights)!=set(sectors):raise ValueError('Allocation sectors do not match weights')
    return validate_record({'decision_date':str(cutoff),'known_at':str(known_at),
        'holdings':sorted([{'sid':str(s.id),'ticker':str(s.value),'weight':float(w),'sector':sectors[s]} for s,w in weights.items()],key=lambda h:h['sid'])})


def validate_schedule(decision_dates):
    if (not isinstance(decision_dates,list) or not decision_dates
            or any(not isinstance(day,str) for day in decision_dates)
            or sorted(set(decision_dates))!=decision_dates):
        raise ValueError('Configured archive decision_dates must be unique sorted ISO dates')
    for day in decision_dates:date.fromisoformat(day)
    return decision_dates


def scheduled_slot(actual,decision_dates,scheduled):
    validate_schedule(decision_dates)
    if scheduled not in decision_dates:raise ValueError('Unknown scheduled allocation slot: '+str(scheduled))
    date.fromisoformat(actual)
    i=decision_dates.index(scheduled)
    if actual<scheduled or (i+1<len(decision_dates) and actual>=decision_dates[i+1]):
        raise ValueError('Actual allocation date '+actual+' outside scheduled slot '+scheduled)
    return i


def packets(record,source_run_id,decision_dates,cfg,scheduled_decision_date=None):
    validate_capture(cfg);validate_record(record);validate_schedule(decision_dates)
    if not isinstance(source_run_id,str) or not source_run_id:raise ValueError('Missing source run ID')


    scheduled=record['decision_date'] if scheduled_decision_date is None else scheduled_decision_date
    scheduled_slot(record['decision_date'],decision_dates,scheduled)
    if len(record['holdings'])>cfg['max_holdings']:raise ValueError('Allocation capture holding limit exceeded')
    header={'archive':FORMAT,'source_run_id':source_run_id,'decision_date':record['decision_date'],
        'known_at':record['known_at'],'scheduled_decision_date':scheduled}
    result=[]
    for i,h in enumerate(record['holdings']):
        result.append({'weight':h['weight'],'tag':canonical({**header,'kind':'holding','index':i,'holding':h})})
    manifest={**header,'kind':'manifest','count':len(record['holdings']),
        'decision_dates':decision_dates,'sha256':hashlib.sha256(canonical(record).encode()).hexdigest()}
    result.append({'weight':0.,'tag':canonical(manifest)})
    if any(len(p['tag'])>cfg['max_tag_characters'] for p in result):raise ValueError('Allocation insight tag exceeds configured limit')
    return result


class AllocationCapture:
    def __init__(self,algorithm,cfg,insight_type,direction):
        self.a=algorithm;self.cfg=validate_capture(cfg);self.insight_type=insight_type;self.direction=direction
        self.saved={};self.emitted=0
        validate_schedule(algorithm.cfg['decision_dates'])
        if not callable(algorithm.emit_insights) or not callable(algorithm.insights.get_insights):
            raise RuntimeError('Allocation insight archive binding unavailable; run the short capture probe first')
        algorithm.set_runtime_statistic('Allocation archive','v2 ready; preserves scheduled and actual dates')

    def save(self,record):
        a=self.a;key=record['decision_date']
        digest=hashlib.sha256(canonical(record).encode()).hexdigest()
        if key in self.saved:
            if self.saved[key]!=digest:raise RuntimeError('Changed allocation for an already archived date')
            return
        schedule=a.cfg['decision_dates']
        if len(self.saved)>=len(schedule):raise RuntimeError('More annual allocations than configured schedule')
        scheduled=schedule[len(self.saved)]
        batch=packets(record,str(a.algorithm_id),schedule,self.cfg,scheduled)
        insights=[self.insight_type.price(a.market,timedelta(seconds=self.cfg['period_seconds']),self.direction,
            source_model=self.cfg['source_model'],weight=p['weight'],tag=p['tag']) for p in batch]

        a.emit_insights(*insights)
        accepted={str(i.id):i for i in a.insights.get_insights()}
        for insight,p in zip(insights,batch):
            identifier=str(insight.id)
            if identifier not in accepted or accepted[identifier].tag!=p['tag'] or float(accepted[identifier].weight)!=p['weight']:
                raise RuntimeError('Allocation insight archive rejected/changed a packet; stop before long work')
        self.saved[key]=digest;self.emitted+=len(insights)
        if key!=scheduled:a.set_runtime_statistic('Allocation timing',scheduled+' scheduled; '+key+' actual (preserved)')
        a.set_runtime_statistic('Allocation archive',str(len(self.saved))+' dates; '+str(self.emitted)+' packets; v2; Download Insights')


def read_insights(payload,allow_partial=False):
    """Reassemble and checksum all records; refuse mixed runs, gaps, corruption."""
    if isinstance(payload,dict):
        if 'insights' in payload:payload=payload['insights']
        elif 'Insights' in payload:payload=payload['Insights']
        else:raise ValueError('Expected Download Insights JSON, not Download Results')
    if not isinstance(payload,list):raise ValueError('Expected an insights array')
    groups={};runs=set();schedule=None;versions=set()
    for raw in payload:
        if not isinstance(raw,dict):raise ValueError('Malformed insight row')
        tag=raw['tag'] if 'tag' in raw else raw['Tag'] if 'Tag' in raw else None
        if not isinstance(tag,str):continue
        try:p=json.loads(tag)
        except json.JSONDecodeError:continue
        if not isinstance(p,dict) or 'archive' not in p or p['archive'] not in {FORMAT,LEGACY_FORMAT}:continue
        version=p['archive'];versions.add(version)
        common={'archive','source_run_id','decision_date','known_at','kind'}
        if version==FORMAT:common.add('scheduled_decision_date')
        kind=p['kind'];expected=common|({'index','holding'} if kind=='holding' else {'count','decision_dates','sha256'} if kind=='manifest' else set())
        if kind not in {'holding','manifest'} or set(p)!=expected:raise ValueError('Malformed allocation archive packet')
        native_weight=raw['weight'] if 'weight' in raw else raw['Weight'] if 'Weight' in raw else None
        expected_weight=p['holding']['weight'] if kind=='holding' else 0.
        if native_weight is None or native_weight!=expected_weight:raise ValueError('Insight weight disagrees with archived weight')
        runs.add(p['source_run_id']);key=p['decision_date']
        scheduled=p['scheduled_decision_date'] if version==FORMAT else key
        if key not in groups:groups[key]={'known_at':p['known_at'],'scheduled':scheduled,'holdings':{},'manifest':None}
        group=groups[key]
        if group['scheduled']!=scheduled:raise ValueError('Mixed scheduled slots for allocation date')
        if group['known_at']!=p['known_at']:raise ValueError('Mixed timestamps for allocation date')
        if kind=='holding':
            index=p['index']
            if type(index) is not int or index<0 or index in group['holdings']:raise ValueError('Duplicate/invalid allocation packet index')
            group['holdings'][index]=p['holding']
        else:
            if group['manifest'] is not None:raise ValueError('Duplicate allocation manifest')
            group['manifest']=p
            if schedule is not None and schedule!=p['decision_dates']:raise ValueError('Mixed allocation decision schedules')
            schedule=p['decision_dates']
    if len(runs)!=1 or not groups:raise ValueError('Expected exactly one allocation source run')
    if not isinstance(schedule,list) or not schedule or sorted(set(schedule))!=schedule:raise ValueError('Missing/invalid allocation manifest schedule')
    allocations=[];slots=[]
    for day,g in sorted(groups.items()):
        manifest=g['manifest']
        if manifest is None:raise ValueError('Missing allocation manifest for '+day)
        count=manifest['count']
        if type(count) is not int or count<1 or sorted(g['holdings'])!=list(range(count)):raise ValueError('Missing allocation holding packets for '+day)
        record=validate_record({'decision_date':day,'known_at':g['known_at'],'holdings':[g['holdings'][i] for i in range(count)]})
        if hashlib.sha256(canonical(record).encode()).hexdigest()!=manifest['sha256']:raise ValueError('Allocation checksum mismatch for '+day)
        scheduled_slot(day,schedule,g['scheduled'])
        slots.append(g['scheduled'])
        allocations.append({**record,'scheduled_decision_date':g['scheduled']} if FORMAT in versions else record)
    if len(set(slots))!=len(slots):raise ValueError('Multiple actual allocations for one scheduled slot')
    complete=slots==schedule
    if not complete and not allow_partial:
        raise ValueError('Incomplete allocation archive: expected '+str(len(schedule))+' scheduled slots, received '+str(len(slots)))
    if slots!=schedule[:len(slots)]:raise ValueError('Allocation archive must be an ordered prefix of the scheduled slots')
    result={'schema_version':2 if FORMAT in versions else 1,'source_run_id':next(iter(runs)),
        'source_status':'verified_dated_targets' if complete else 'partial_dated_targets',
        'decision_dates':sorted(groups) if FORMAT in versions else schedule,'allocations':allocations}
    if FORMAT in versions:result['scheduled_decision_dates']=schedule
    return result
