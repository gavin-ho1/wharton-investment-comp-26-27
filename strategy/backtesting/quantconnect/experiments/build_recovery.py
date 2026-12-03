"""Build a separate QC upload patch from a checksum-verified recovered prefix."""
import argparse,ast,hashlib,json,pprint,shutil,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def replace(text,old,new):
    if text.count(old)!=1:raise RuntimeError('Recovery build anchor changed: '+old[:90])
    return text.replace(old,new)


def build(input_path):
    import sys
    sys.path.insert(0,str(ROOT/'source'))
    from allocation_capture import canonical
    from prefix_replay import validate_prefix
    cfg=next(n.value for n in ast.parse((ROOT/'source/strategy_config.py').read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CONFIG' for t in n.targets))
    schedule=ast.literal_eval(cfg)['decision_dates']
    input_path=input_path.resolve();archive=json.loads(input_path.read_text())
    digest=hashlib.sha256(canonical(archive).encode()).hexdigest()
    validate_prefix({'archive':archive,'payload_sha256':digest},schedule)
    print('RECOVERY BUILD CONFIG SOURCE: command line '+json.dumps({'input':str(input_path),'payload_sha256':digest,'cached_dates':[r['decision_date'] for r in archive['allocations']],'screen_remaining':schedule[len(archive['allocations']):]},sort_keys=True))
    full=ROOT/'recovery_upload';patch=ROOT/'recovery_patch'
    full.mkdir(exist_ok=True);patch.mkdir(exist_ok=True)
    for path in patch.glob('*.py'):path.unlink()
    for path in full.glob('*.py'):path.unlink()
    for path in (ROOT/'ablation').glob('*.py'):shutil.copyfile(path,full/path.name)
    files={'prefix_replay.py':(ROOT/'prefix_replay.py').read_text(),
           'allocation_capture.py':(ROOT/'source/allocation_capture.py').read_text()}
    rows=archive['allocations'];chunks=[]
    for i in range(0,len(rows),2):
        name='recovered_'+str(i//2+1);chunks.append(name)
        files[name+'.py']='ROWS = '+pprint.pformat(rows[i:i+2],sort_dicts=False,width=130)+'\n'
    header={k:v for k,v in archive.items() if k!='allocations'}
    files['recovered_allocations.py']='\n'.join('from '+n+' import ROWS as R'+str(i) for i,n in enumerate(chunks))+'\nARCHIVE = '+pprint.pformat(header,sort_dicts=False)+'\nARCHIVE[\'allocations\'] = '+ ' + '.join('R'+str(i) for i in range(len(chunks)))+'\nPREFIX = {\'archive\': ARCHIVE, \'payload_sha256\': '+repr(digest)+'}\n'
    main=(full/'main.py').read_text()
    main=replace(main,'from allocation_capture import AllocationCapture,validate_capture',
        'from allocation_capture import AllocationCapture,validate_capture\nfrom prefix_replay import PrefixReplay\nfrom recovered_allocations import PREFIX')
    main=replace(main,'        self._selection=HistoricalSelectionEngine(self)',
        '        self._cached_prefix=PrefixReplay(self,PREFIX)\n        self._selection=HistoricalSelectionEngine(self)')
    main=replace(main,'            self._selection._advance_formation()',
        '            if not self._cached_prefix.advance():\n                self._selection._advance_formation()')
    files['main.py']=main
    probe=replace(main,'from strategy_config import CONFIG',
        "from strategy_config import CONFIG\nCONFIG={**CONFIG,'run_mode':'preflight'}  # Explicit short recovered-allocation test; resolved config is printed.")
    ast.parse(probe)
    if len(probe.encode())>=32000:raise RuntimeError('Recovery preflight source exceeds QC limit')
    (ROOT/'recovery_probe.py').write_text(probe)
    selector=(full/'selection_engine.py').read_text()
    selector=replace(selector,'    def _select_at_date(self, fundamentals):',
        '    def _select_at_date(self, fundamentals):\n        if self.algorithm._cached_prefix.owns_next_slot():\n            return self.algorithm._cached_prefix.select()')
    files['selection_engine.py']=selector
    for name,text in files.items():
        ast.parse(text)
        if len(text.encode())>=32000:raise RuntimeError('Readable recovery source exceeds QC limit: '+name)
        (full/name).write_text(text);(patch/name).write_text(text)
    manifest={'input':str(input_path),'input_sha256':hashlib.sha256(input_path.read_bytes()).hexdigest(),
        'payload_sha256':digest,'source_run_id':archive['source_run_id'],
        'cached_dates':[r['decision_date'] for r in rows],'screen_remaining':schedule[len(rows):],
        'replace_existing':['main.py','selection_engine.py','allocation_capture.py'],
        'add_new':sorted(set(files)-{'main.py','selection_engine.py','allocation_capture.py'}),
        'patch_sha256':{name:hashlib.sha256((patch/name).read_bytes()).hexdigest() for name in files}}
    (patch/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (full/'recovery_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(ROOT/'recovery_upload.zip','w',zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(full.glob('*.py')):bundle.write(path,path.name)
    print(json.dumps({'patch':str(patch),'patch_files':len(files),'full_project':str(full),'full_files':len(list(full.glob('*.py')))},sort_keys=True))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',required=True,type=Path)
    build(parser.parse_args().input)
