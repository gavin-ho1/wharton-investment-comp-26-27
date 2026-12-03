"""Extract all sizing metrics and durable raw-detector records from QC downloads."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_diagnostics(payload, source_model):
    if isinstance(payload, dict):
        if 'insights' in payload:payload = payload['insights']
        elif 'Insights' in payload:payload = payload['Insights']
        else:raise ValueError('Expected Download Insights JSON')
    if not isinstance(payload, list):raise ValueError('Expected Insights array')
    records = []; runs = set()
    for row in payload:
        tag = row['tag'] if 'tag' in row else row['Tag'] if 'Tag' in row else None
        if not isinstance(tag, str):continue
        try:record = json.loads(tag)
        except json.JSONDecodeError:continue
        if not isinstance(record, dict) or 'diagnostic' not in record:continue
        if record['diagnostic'] != source_model:raise ValueError('Unexpected diagnostic version')
        runs.add(record['run_id']);records.append(record)
    if len(runs) != 1 or not records:raise ValueError('Missing or mixed-run raw diagnostics')
    reviews = sorted([r for r in records if r['kind'] == 'review'],key=lambda r:r['decision_date'])
    if len({r['decision_date'] for r in reviews}) != len(reviews):raise ValueError('Duplicate review dates')
    groups = {}
    for row in records:
        if row['kind'] != 'missed_review':continue
        key = row['date']
        if key not in groups:groups[key] = []
        groups[key].append(row)
    missed = []
    for day, parts in sorted(groups.items()):
        parts.sort(key=lambda r:r['part_index'])
        count = parts[0]['part_count']
        if [p['part_index'] for p in parts] != list(range(count)) or any(p['part_count'] != count for p in parts):
            raise ValueError('Incomplete or duplicated missed-review reason: '+day)
        item = {k:v for k,v in parts[0].items() if k not in {'reason_part','part_index','part_count'}}
        item['reason'] = ''.join(p['reason_part'] for p in parts)
        missed.append(item)
    return {'source_run_id':next(iter(runs)), 'records':records, 'reviews':reviews, 'missed_reviews':missed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--insights', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    print('INPUT SOURCES: '+str(args.results.resolve())+'; '+str(args.insights.resolve()))
    config = load(ROOT/'source/sizing_config.py', 'sizing_analysis_config').CONFIG
    print('CONFIG SOURCE: '+str(ROOT/'source/sizing_config.py'))
    print(json.dumps(config, sort_keys=True))
    reader = load(ROOT.parent/'geometry_kelly/analyze_geometry_kelly.py', 'sizing_metric_reader')
    names = [p['name'] for p in config['policies']]
    reader.NAMES = names
    reader.BOOK_CODES = {name:'B'+str(i) for i,name in enumerate(names)}
    result = json.loads(args.results.read_text())
    if result['runtimeStatistics']['Preferred research book'] != config['default_book']:
        raise ValueError('Results/config preferred book mismatch')
    rows, nav, meta = reader.analyze(result)
    capture = load(ROOT.parent/'experiments/source/allocation_capture.py', 'sizing_allocation_reader')
    insights = json.loads(args.insights.read_text())
    archive = capture.read_insights(insights)
    diagnostics = read_diagnostics(insights, config['capture']['source_model'])
    if diagnostics['source_run_id'] != archive['source_run_id']:
        raise ValueError('Allocation and review diagnostics belong to different runs')
    if len(diagnostics['missed_reviews']) != rows[names.index(config['default_book'])]['missed_reviews']:
        raise ValueError('Downloaded missed reviews do not match terminal count')
    policies = [r['policy'] for r in diagnostics['records'] if r['kind'] == 'policy']
    if (len(policies)!=len(config['policies'])
            or {p['name']:p for p in policies}!={p['name']:p for p in config['policies']}):
        raise ValueError('Downloaded policy definitions differ from local config')
    study = [r for r in diagnostics['records'] if r['kind'] == 'study']
    if len(study) != 1:raise ValueError('Missing/duplicated study definition')
    meta.update(source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.results,args.insights]},
        signal_reviews_exported=len(diagnostics['reviews']),
        missed_review_reasons_exported=len(diagnostics['missed_reviews']))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'comparison.json').write_text(json.dumps({'metadata':meta,'metrics':rows},indent=2)+'\n')
    (args.output_dir/'raw_signal_diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    for name,values in nav.items():
        with (args.output_dir/(name.replace(' ','_')+'_nav.csv')).open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['utc_timestamp','portfolio_value']);writer.writerows(values)
    print(json.dumps({'metadata':meta,'metrics':rows},indent=2))


if __name__=='__main__':main()
