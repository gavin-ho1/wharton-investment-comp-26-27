"""Current source-bound pytest evidence; never infer test success from old logs."""
from pathlib import Path
import hashlib,json


def test_source_hash(root):
    root=Path(root);paths=[]
    for folder in ['src','tests','research/realistic_forecast_tools','research/joint_forecast_tools']:
        paths.extend((root/folder).rglob('*.py'))
    paths.extend((root/'configs').glob('*.yaml'))
    for folder in ['data/wharton','data/reference']:
        paths.extend((root/folder).glob('*.csv'))
    paths.append(root/'pyproject.toml')
    h=hashlib.sha256()
    for p in sorted(paths):
        h.update(str(p.relative_to(root)).encode());h.update(p.read_bytes())
    return h.hexdigest()


def read_test_evidence(root,output_dir,fingerprint):
    path=Path(output_dir)/'pytest_receipt.json'
    if not path.exists():
        return {'status':'not_run_by_this_finalization','tests_passed':None}
    receipt=json.loads(path.read_text())
    if receipt['forecast_fingerprint']!=fingerprint or receipt['test_source_hash']!=test_source_hash(root):
        raise ValueError('pytest receipt does not match current source/config/data; rerun run_tests.py')
    if receipt['exit_code']!=0 or receipt['failures'] or receipt['errors']:
        raise ValueError('current pytest receipt records failed tests; cannot finalize verified report')
    xml=Path(output_dir)/'pytest_results.xml'
    if not xml.exists() or hashlib.sha256(xml.read_bytes()).hexdigest()!=receipt['xml_sha256']:
        raise ValueError('pytest XML missing or altered; rerun run_tests.py')
    return {'status':'passed',**receipt}
