"""Build separate price-only QC project; preserve the original selection backtest."""
import ast,hashlib,json,pprint,re,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'experiments/ablation'
SOURCE=ROOT/'source'
DEST=ROOT/'upload'
RELEASE='2026-12-02-geometry-kelly1'

def replace(text,old,new):
    if text.count(old)!=1:raise RuntimeError('Build anchor changed: '+old[:100])
    return text.replace(old,new)


def literal(path,name):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):return ast.literal_eval(node.value)
    raise ValueError('Missing '+name+' in '+str(path))


def build():
    DEST.mkdir(exist_ok=True)
    files={name:(BASE/name).read_text() for name in ['main.py','execution.py','config_validation.py','performance.py','strategy_config.py','shadow_ledger.py','risk_math.py','management.py','ablation.py','allocation_capture.py']}
    config=(BASE/'experiment_config.py').read_text()
    common=literal(BASE/'experiment_config.py','EXPERIMENT');ablation=literal(BASE/'experiment_config.py','ABLATION')
    methods=['none','geometry_raw','geometry_lw','absorption','adcc_geometry','riemannian','kelly_full','kelly_half']
    modes={}
    for quarterly in [False,True]:
        for method in methods:
            name=('quarterly' if quarterly else 'annual_control') if method=='none' else ('quarterly_' if quarterly else '')+method
            modes[name]=(quarterly,method)
    ablation['books']=[{'name':n,'quarterly_rebalance':q,'risk_method':m} for n,(q,m) in modes.items()]
    ablation['artifact_prefix']='geometry_kelly_price_replay'
    ablation['plot_books']=['annual_control','geometry_raw','geometry_lw','absorption','adcc_geometry','riemannian','kelly_full','kelly_half','quarterly_geometry_lw']
    capture=literal(BASE/'experiment_config.py','ALLOCATION_CAPTURE')
    files['experiment_config.py']='"""Second study: shared frozen selections, geometry and Kelly only."""\nEXPERIMENT = '+pprint.pformat(common,sort_dicts=False)+'\nABLATION = '+pprint.pformat(ablation,sort_dicts=False)+'\nALLOCATION_CAPTURE = '+pprint.pformat(capture,sort_dicts=False)+'\nRELEASE_ID = '+repr(RELEASE)+'\n'
    for name in ['overlay_models.py','overlay_config.py','replay_selection.py']:
        sources = {'overlay_models.py': ROOT.parents[2]/'regime-detection/src/portfolio_regime/estimators.py',
                   'overlay_config.py': ROOT.parents[2]/'regime-detection/src/portfolio_regime/config.py',
                   'replay_selection.py': SOURCE/'replay_selection.py'}
        text = sources[name].read_text().replace('from .config import CONFIG', 'from overlay_config import CONFIG')
        files[name]=text+'\nRELEASE_ID = '+repr(RELEASE)+'\n'
    archive=ROOT/'allocation_archive.json'
    if archive.exists():payload=json.loads(archive.read_text())
    else:payload={'schema_version':1,'source_run_id':'REQUIRED: original selection run','source_status':'missing_archive','decision_dates':literal(BASE/'strategy_config.py','CONFIG')['decision_dates'],'allocations':[]}
    # Plain readable data; split large archives into modules under QC's text limit.
    header={k:v for k,v in payload.items() if k!='allocations'}
    names=[]
    for i,row in enumerate(payload['allocations']):
        name='allocation_'+str(i+1);names.append(name)
        files[name+'.py']='ALLOCATION = '+pprint.pformat(row,sort_dicts=False,width=110)+'\n'
    files['frozen_allocations.py']='\n'.join('from '+n+' import ALLOCATION as A'+str(i) for i,n in enumerate(names))+'\nARCHIVE = '+pprint.pformat(header,sort_dicts=False)+'\nARCHIVE[\'allocations\'] = ['+','.join('A'+str(i) for i in range(len(names)))+']\n'
    m=files['management.py']
    start=m.index('MODES=');end=m.index('\n\n\ndef validate_experiment',start)
    m=m[:start]+'MODES='+repr(modes)+m[end:]
    m=replace(m,"from risk_math import portfolio_volatility,volatility_scale,fit_hmm_last_probability,geometry_measure,regime_scale", "from risk_math import portfolio_volatility,volatility_scale,fit_hmm_last_probability,geometry_measure,regime_scale\nfrom overlay_models import METHODS,advanced_review")
    m=replace(m,"        elif method=='volatility':", "        elif method in METHODS:\n            new,self.risk_off,extra=advanced_review(self,cutoff)\n        elif method=='volatility':")
    files['management.py']=m
    a=files['ablation.py']
    start=a.index('BOOK_CODES=');end=a.index('\n\n\ndef metric_export',start)
    a=a[:start]+'BOOK_CODES='+repr({name:'B'+str(i) for i,name in enumerate(modes)})+a[end:]
    a=replace(a,'from shadow_ledger import ShadowBook','from shadow_ledger import ShadowBook\nfrom overlay_models import required_observations\nfrom overlay_config import CONFIG as OVERLAY_CONFIG')
    a=replace(a,"common['geometry_window']+common['geometry_reference_windows'])+2", "common['geometry_window']+common['geometry_reference_windows'],required_observations(OVERLAY_CONFIG))+2")
    a=a.replace('Expected complete twelve-book factorial','Expected complete sixteen-book factorial')
    a=re.sub(r'        self.maximum_history=max\([^\n]+', '        self.maximum_history=required_observations(OVERLAY_CONFIG)+2',a)
    files['ablation.py']=a
    main=files['main.py']
    header_end=main.index('"""',3)+3
    main='"""Frozen dated allocation archive: price-only geometry/Kelly research replay."""'+main[header_end:]
    main=replace(main,'from fundamentals import value, number, snapshot, cheap_screen, collect_statements, features, MissingData\n','')
    main=replace(main,'from factor_math import screen_failures, rank\n','')
    main=replace(main,'from portfolio import allocate, validate_allocator_runtime\n','')
    main=replace(main,'from selection_engine import HistoricalSelectionEngine','from replay_selection import FrozenAllocationEngine,MissingData,validate_archive\nfrom frozen_allocations import ARCHIVE\nfrom overlay_config import CONFIG as OVERLAY_CONFIG\nfrom overlay_models import validate as validate_overlay')
    main=replace(main,'        validate_experiment(EXPERIMENT)','        validate_archive(ARCHIVE,CONFIG["decision_dates"])\n        validate_overlay(OVERLAY_CONFIG)\n        self.log("OVERLAY CONFIG SOURCE: overlay_config.py "+json.dumps(OVERLAY_CONFIG,sort_keys=True))\n        self.set_runtime_statistic("Study provenance",OVERLAY_CONFIG["study_label"])\n        self.set_runtime_statistic("Frozen allocation source",ARCHIVE["source_run_id"])\n        validate_experiment(EXPERIMENT)')
    start=main.index('        validate_release_modules(');end=main.index('\n',start)
    release_modules=['execution','replay_selection','config_validation','performance','strategy_config','experiment_config','management','risk_math','shadow_ledger','ablation','overlay_config','overlay_models','allocation_capture']
    main=main[:start]+'        validate_release_modules(RELEASE_ID,[importlib.import_module(name) for name in '+repr(release_modules)+'])'+main[end:]
    main=replace(main,'        validate_allocator_runtime(self.cfg)\n','')
    start=main.index("        self.log('ALLOCATOR_RUNTIME_CHECK_COMPLETE");end=main.index("        start=date.fromisoformat",start)
    main=main[:start]+"        self.log('REPLAY_SCOPE: frozen dated SID/weight/sector archive; price-only overlay ablation; NO stock filtering, ETF membership requests, fundamentals, EP or allocation re-optimization')\n"+main[end:]
    main=replace(main,'self._selection=HistoricalSelectionEngine(self)','self._selection=FrozenAllocationEngine(self)')
    main=replace(main,'        self.add_universe(self._selection._select)\n','')
    start=main.index('        signals={}')
    end=main.index('        self._ablation=',start)
    main=main[:start]+'        signals={}  # Portfolio sleeves only; no unrelated sector ETF feeds.\n'+main[end:]
    main=main.replace("waiting_for_first_universe","waiting_for_frozen_allocation")
    files['main.py']=main
    preflight=replace(main,'from strategy_config import CONFIG',
        "from strategy_config import CONFIG\nCONFIG={**CONFIG,'run_mode':'preflight'}  # Explicit first-formation check; resolved settings are printed.")
    ast.parse(preflight)
    if len(preflight.encode())>=32000:raise RuntimeError('Geometry/Kelly preflight source exceeds QC limit')
    (ROOT/'preflight.py').write_text(preflight)
    for name,text in files.items():
        text=re.sub(r"RELEASE_ID\s*=\s*['\"]2026-12-01-management1['\"]",'RELEASE_ID = '+repr(RELEASE),text)
        ast.parse(text)
        if len(text.encode())>=32000:raise RuntimeError('Split readable source exceeding QC limit: '+name)
        (DEST/name).write_text(text)
    for path in DEST.glob('*.py'):
        if path.name not in files:path.unlink()
    manifest={'release_id':RELEASE,'archive_present':archive.exists(),'screening':False,'books':list(modes),'files':{n:hashlib.sha256((DEST/n).read_bytes()).hexdigest() for n in sorted(files)}}
    (DEST/'upload_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(ROOT/'geometry_kelly_upload.zip','w',zipfile.ZIP_DEFLATED) as bundle:
        for name in sorted(files):  # fixed timestamps, so rebuilding gives an identical zip
            info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o644<<16;bundle.writestr(info,(DEST/name).read_bytes())
    print(json.dumps({'release':RELEASE,'files':len(files),'books':len(modes),'archive_present':archive.exists(),'directory':str(DEST)},sort_keys=True))
    return manifest

if __name__=='__main__':build()
