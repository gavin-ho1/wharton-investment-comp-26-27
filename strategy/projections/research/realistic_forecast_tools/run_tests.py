"""Run packaged-source tests and write a source/data-bound verification receipt."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys
import xml.etree.ElementTree as ET
from portfolio_mc.research.forecast_rebalance import load
from portfolio_mc.research.repro_evidence import test_source_hash

p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();ctx=load(a.config)
before=test_source_hash(ctx.root);xml=ctx.out/'pytest_results.xml'
env=dict(os.environ);env['PYTHONPATH']=str(ctx.root/'src')
run=subprocess.run([sys.executable,'-m','pytest','-q','--junitxml='+str(xml)],cwd=ctx.root,env=env)
if test_source_hash(ctx.root)!=before:raise RuntimeError('test sources/configs changed during test run')
if not xml.exists():raise RuntimeError('pytest did not produce XML evidence')
tree=ET.parse(xml).getroot();suites=[tree] if tree.tag=='testsuite' else list(tree.iter('testsuite'))
counts={key:sum(int(s.attrib[key]) for s in suites) for key in ['tests','failures','errors','skipped']}
receipt={'forecast_fingerprint':ctx.fingerprint,'test_source_hash':before,'exit_code':run.returncode,**counts,
 'tests_passed':counts['tests']-counts['failures']-counts['errors']-counts['skipped'],
 'xml_sha256':hashlib.sha256(xml.read_bytes()).hexdigest()}
(ctx.out/'pytest_receipt.json').write_text(json.dumps(receipt,indent=2))
raise SystemExit(run.returncode)
