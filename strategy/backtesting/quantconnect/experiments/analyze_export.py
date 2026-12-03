"""Read QC's Download Results JSON; print the twelve-book table and export plotted NAVs.
Usage: python analyze_export.py /path/to/result.json --output-dir /path/to/folder
Native orders/trades belong only to the annual control, never the virtual books.
"""
import argparse,csv,json,math
from datetime import datetime,timezone
from pathlib import Path

NAMES=['annual_control','quarterly','volatility','quarterly_volatility','hmm','quarterly_hmm',
       'geometry','quarterly_geometry','portfolio_hmm','quarterly_portfolio_hmm','portfolio_geometry','quarterly_portfolio_geometry']
METRICS=['CAGR','Sharpe','max_drawdown','final_value','fees','extra_rebalances','mean_risky_weight','risk_off_session_fraction']
SHORT_KEYS={'cagr':'CAGR','sharpe':'Sharpe','max_dd':'max_drawdown','value':'final_value',
    'fees':'fees','extra':'extra_rebalances','mean_risk':'mean_risky_weight','off_frac':'risk_off_session_fraction'}
BOOK_CODES={'annual_control':'A','quarterly':'Q','volatility':'V','quarterly_volatility':'QV',
    'hmm':'H','quarterly_hmm':'QH','geometry':'G','quarterly_geometry':'QG',
    'portfolio_hmm':'PH','quarterly_portfolio_hmm':'QPH','portfolio_geometry':'PG','quarterly_portfolio_geometry':'QPG'}


def analyze(data):
    runtime=data['runtimeStatistics'];status=runtime['Ablation status']
    if not (status.startswith('COMPLETE') or status.startswith('PARTIAL WINDOW')):
        raise ValueError('No validated ablation comparison: '+status)
    counts=None
    if 'Ablation missed reviews' in runtime:
        counts=json.loads(runtime['Ablation missed reviews'])
        if not isinstance(counts,dict) or set(counts)!=set(BOOK_CODES.values()) or any(type(v) is not int or v<0 for v in counts.values()):
            raise ValueError('Invalid or incomplete missing-review counts')
    rows=[]
    for name in NAMES:
        row={'name':name}
        key=name+' metrics'
        if key not in runtime:raise ValueError('Missing ablation metrics '+key+'; wrong project or incomplete export')
        metrics=json.loads(runtime[key])
        if isinstance(metrics,dict) and set(metrics)==set(SHORT_KEYS):
            metrics={SHORT_KEYS[k]:value for k,value in metrics.items()}
        if not isinstance(metrics,dict) or set(metrics)!=set(METRICS):
            raise ValueError('Missing/unknown ablation metric in '+key)
        for metric in METRICS:
            value=metrics[metric];row[metric]=None if value is None else float(value)
            if row[metric] is not None and not math.isfinite(row[metric]):raise ValueError('Nonfinite metric '+key)
        row['missed_reviews']=None if counts is None else counts[BOOK_CODES[name]]
        rows.append(row)
    chart=data['charts']['Ablation NAV']['series'];nav={}
    for name,series in chart.items():
        values=series['values'];seen={}
        for point in values:
            if len(point)!=2:raise ValueError('Unexpected ablation chart point format')
            seen[int(point[0])]=float(point[1])
        nav[name]=sorted(seen.items())
    observations=int(runtime['Ablation observations'])
    metadata={'status':status,'requested_end':runtime['Research requested end'],
        'actual_last_close':runtime['Research last close'],'observations':observations,
        'native_control':'annual_control','native_orders_are_virtual_book_orders':False,
        'nav_series_exported':list(nav),'plotted_series_have_full_observation_count':all(len(v)==observations for v in nav.values()),
        'unplotted_book_nav_paths_available':False,'note':'Full metrics cover all twelve books. Free chart quota exports only configured NAV curves. Full ledgers require optional paid Object Store export.',
        'max_native_shadow_nav_difference':float(runtime['Ablation max NAV difference']),
        'max_native_shadow_cash_difference':float(runtime['Ablation max cash difference'])}
    metadata['missing_review_counts_available']=counts is not None
    metadata['missing_reviews_flagged']=None if counts is None else any(counts.values())
    return rows,nav,metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('results',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True);args=parser.parse_args()
    rows,nav,meta=analyze(json.loads(args.results.read_text()))
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with (args.output_dir/'ablation_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['name']+METRICS+['missed_reviews']);writer.writeheader();writer.writerows(rows)
    (args.output_dir/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    for name,values in nav.items():
        safe=name.replace(' ','_')
        with (args.output_dir/(safe+'_nav.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['utc_timestamp','portfolio_value'])
            for stamp,value in values:w.writerow([datetime.fromtimestamp(stamp,timezone.utc).isoformat(),value])
    print(json.dumps({'metadata':meta,'comparison':rows},indent=2))

if __name__=='__main__':main()
