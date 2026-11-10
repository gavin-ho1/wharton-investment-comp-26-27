"""Atomic, hash-checked research checkpoints and artifact provenance."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile
import time


class ProvenanceError(RuntimeError):pass


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def math_source_hash():
    root=Path(__file__).parent
    paths=[]
    for name in ['models','stats','factors','calibration','simulation','data','validation','integration']:
        paths.extend((root/name).glob('*.py'))
    paths.extend([root/'config.py',root/'integration/portfolio_adapter.py'])
    h=hashlib.sha256()
    for path in sorted(paths):h.update(str(path.relative_to(root)).encode());h.update(path.read_bytes())
    import portfolio_regime
    for path in sorted(Path(portfolio_regime.__file__).parent.glob('*.py')):
        h.update(('portfolio_regime/' + path.name).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def atomic_bytes(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix=path.name+'.partial.',dir=path.parent)
    tmp=Path(name)
    try:
        with os.fdopen(fd,'wb') as f:f.write(value);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if tmp.exists():tmp.unlink()


def atomic_json(path,value):
    atomic_bytes(path,json.dumps(value,sort_keys=True,indent=2,allow_nan=False).encode())


class CheckpointStore:
    def __init__(self,directory,fingerprint):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.fingerprint=fingerprint;manifest=self.directory/'manifest.json'
        if not manifest.exists():
            lock=self.directory/'.initializing'
            try:lock.mkdir()
            except FileExistsError:
                for attempt in range(100):
                    if manifest.exists():break
                    time.sleep(.02)
                else:raise ProvenanceError(f'{lock}: initialization incomplete; inspect/archive before explicit reset')
            else:
                try:
                    if not manifest.exists():atomic_json(manifest,{'fingerprint':fingerprint,'format':1})
                finally:lock.rmdir()
        saved=json.loads(manifest.read_text())
        if set(saved)!={'fingerprint','format'} or saved['format']!=1:
            raise ProvenanceError(f'{manifest}: unsupported checkpoint manifest')
        if saved['fingerprint']!=fingerprint:
            raise ProvenanceError(f'{manifest}: config/data/source fingerprint changed; use a new output directory or explicitly archive/reset this cache')

    def paths(self,key):
        safe=hashlib.sha256(key.encode()).hexdigest()
        return self.directory/(safe+'.pkl'),self.directory/(safe+'.json')

    def load(self,key):
        data,marker=self.paths(key)
        if not marker.exists():return None
        meta=json.loads(marker.read_text())
        if set(meta)!={'key','fingerprint','sha256','status'} or meta['status']!='complete':
            raise ProvenanceError(f'{marker}: incomplete or invalid checkpoint marker')
        if meta['key']!=key or meta['fingerprint']!=self.fingerprint or not data.exists() or sha256(data)!=meta['sha256']:
            raise ProvenanceError(f'{data}: corrupt or mismatched checkpoint')
        with data.open('rb') as f:return pickle.load(f)

    def save(self,key,value):
        data,marker=self.paths(key)
        atomic_bytes(data,pickle.dumps(value,protocol=pickle.HIGHEST_PROTOCOL))
        atomic_json(marker,{'key':key,'fingerprint':self.fingerprint,'sha256':sha256(data),'status':'complete'})


def stage_identity(ctx,stage):
    from portfolio_mc.pipeline import _data_hash
    names=['run','data','estimation','portfolio','expected_returns','accounting','tails','factor_model','models','primary_model']
    raw={name:ctx.lc.raw[name] for name in names}
    if stage=='backtest':
        raw['backtest']=ctx.lc.raw['backtest']
        raw['simulation']={key:ctx.lc.raw['simulation'][key] for key in ['days_per_month','burn_in_months','drift_reconciliation','drift_calibration_paths','drift_calibration_months']}
    else:
        raw['simulation']=ctx.lc.raw['simulation']
        if stage in ('uncertainty','sensitivity'):raw[stage]=ctx.lc.raw[stage]
    payload={'stage':stage,'config':raw,'data_hash':_data_hash(ctx.data),'math_source_hash':ctx.code_hash,
             'assets':ctx.port.assets,'weights':ctx.port.weights.tolist(),
             'expected_monthly_gross':ctx.er.monthly_gross.tolist()}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,default=str).encode()).hexdigest()


def stamp_stage(ctx,stage,files):
    if math_source_hash()!=ctx.code_hash:raise ProvenanceError('mathematical source changed during run; outputs cannot be marked verified')
    atomic_json(ctx.out/f'{stage}_provenance.json',{'stage':stage,'identity':stage_identity(ctx,stage),
        'target_wealth':ctx.cfg.simulation.target_wealth,'math_source_hash':ctx.code_hash,
        'artifacts':{name:sha256(ctx.out/name) for name in files}})


def verify_stage(ctx,stage):
    path=ctx.out/f'{stage}_provenance.json'
    if not path.exists():raise ProvenanceError(f'{stage}: missing provenance marker (legacy/incomplete outputs); rerun this stage before reporting')
    saved=json.loads(path.read_text())
    if saved['identity']!=stage_identity(ctx,stage):raise ProvenanceError(f'{stage}: config/data/source mismatch; refusing a report with mixed targets or assumptions')
    for name,h in saved['artifacts'].items():
        if not (ctx.out/name).exists() or sha256(ctx.out/name)!=h:raise ProvenanceError(f'{stage}: artifact {name} changed or is incomplete')
