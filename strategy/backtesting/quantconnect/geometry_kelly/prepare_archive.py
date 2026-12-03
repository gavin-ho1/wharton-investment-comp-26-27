"""Validate a complete target archive and build readable QuantConnect data modules.

An abbreviated backtest download or its NAV curves cannot supply the missing targets.
"""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def prepare(input_path,source_run_id):
    input_path=input_path.resolve()
    print('ARCHIVE INPUT SOURCE: '+str(input_path))
    print('ARCHIVE INPUT SHA256: '+hashlib.sha256(input_path.read_bytes()).hexdigest())
    payload=json.loads(input_path.read_text())
    if isinstance(payload,list) or (isinstance(payload,dict) and ('insights' in payload or 'Insights' in payload)):
        sys.path.insert(0,str(ROOT/'upload'))
        from allocation_capture import read_insights
        payload=read_insights(payload)
    if 'annual_targets' in payload:
        if not source_run_id:raise ValueError('Full artifact conversion requires explicit --source-run-id')
        if not payload['status'].startswith(('COMPLETE','PARTIAL WINDOW')):raise ValueError('Full artifact is not a validated replay')
        schedule=payload['config']['decision_dates'];rows=payload['annual_targets']
        if len(rows)!=len(schedule):raise ValueError('Incomplete annual target artifact')
        payload={'schema_version':2,'source_run_id':source_run_id,
            'source_status':'verified_dated_targets','scheduled_decision_dates':schedule,
            'decision_dates':[row['decision_date'] for row in rows],
            'allocations':[{**row,'scheduled_decision_date':day} for row,day in zip(rows,schedule)]}
    # Direct full archive only. Do not infer original optimizer weights/sector
    # classifications from a truncated order log or current reference fields.
    keys={'schema_version','source_run_id','source_status','decision_dates','allocations'}
    if isinstance(payload,dict) and 'schema_version' in payload and payload['schema_version']==2:keys.add('scheduled_decision_dates')
    if not isinstance(payload,dict) or set(payload)!=keys:
        raise ValueError('Not a complete dated allocation archive. Required: schema_version, source_run_id, source_status, decision_dates, allocations. Each allocation requires decision_date, known_at, holdings[{sid,ticker,weight,sector}]. NAV-only or final-100-order exports are insufficient.')
    sys.path.insert(0,str(ROOT/'upload'))
    from replay_selection import validate_archive
    from strategy_config import CONFIG
    validate_archive(payload,CONFIG['decision_dates'])
    print('RESOLVED ALLOCATION ARCHIVE: '+json.dumps(payload,sort_keys=True))
    (ROOT/'allocation_archive.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    subprocess.run([sys.executable,str(ROOT/'build.py')],check=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--source-run-id',help='Required only when converting a full second-study artifact')
    args=parser.parse_args();prepare(args.input,args.source_run_id)
