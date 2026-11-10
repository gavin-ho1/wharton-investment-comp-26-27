"""Crash-safe checkpoints and rejection of mixed-target reports."""
import pytest
from portfolio_mc.provenance import CheckpointStore,ProvenanceError,stamp_stage,verify_stage
from portfolio_mc.config import load_config
from portfolio_mc import pipeline as pl


def test_resume_reuses_only_complete_verified_entries(tmp_path):
    s=CheckpointStore(tmp_path,'identity');s.save('origin-1',{'score':2})
    data,marker=s.paths('origin-2');data.with_name(data.name+'.partial').write_bytes(b'interrupted')
    resumed=CheckpointStore(tmp_path,'identity')
    assert resumed.load('origin-1')=={'score':2}
    assert resumed.load('origin-2') is None
    with pytest.raises(ProvenanceError,match='fingerprint changed'):CheckpointStore(tmp_path,'other')
    data,_=s.paths('origin-1');data.write_bytes(b'corrupt')
    with pytest.raises(ProvenanceError,match='corrupt'):s.load('origin-1')


def test_changed_target_and_corrupt_report_artifacts_are_rejected(lc):
    ctx=pl.setup(lc,'provenance-test')
    (ctx.out/'test.csv').write_text('x\n1\n');stamp_stage(ctx,'compare',['test.csv'])
    verify_stage(ctx,'compare')
    overrides={**lc.overrides,'simulation.target_wealth':925000.}
    other=pl.setup(load_config(lc.path,overrides),'changed-target')
    with pytest.raises(ProvenanceError,match='mixed targets'):verify_stage(other,'compare')
    (ctx.out/'test.csv').write_text('x\n2\n')
    with pytest.raises(ProvenanceError,match='artifact'):verify_stage(ctx,'compare')


def test_parallel_checkpoint_initialization_and_distinct_writes(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    def work(i):
        store=CheckpointStore(tmp_path,'same-identity')
        store.save(str(i),{'value':i})
        return store.load(str(i))
    with ThreadPoolExecutor(max_workers=8) as pool:
        result=list(pool.map(work,range(32)))
    assert result==[{'value':i} for i in range(32)]
