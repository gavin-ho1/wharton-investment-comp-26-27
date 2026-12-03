"""Build a separate sizing replay from the committed, cloud-tested second study."""
import ast
import hashlib
import json
import pprint
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / 'geometry_kelly' / 'upload'
DEST = ROOT / 'upload'
RELEASE = '2026-12-03-raw-sizing3-gold'


def replace(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError('Build anchor changed: ' + old[:120])
    return text.replace(old, new)


def literal(path, name):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('Missing ' + name + ' in ' + str(path))


def build():
    cfg = literal(ROOT / 'source/sizing_config.py', 'CONFIG')
    namespace = {}
    rules = (ROOT / 'source/sizing_rules.py').read_text()
    exec(rules.replace('from execution import target_quantities', ''), namespace)
    namespace['validate_config'](cfg)
    print('CONFIG SOURCE: ' + str(ROOT / 'source/sizing_config.py'))
    print(json.dumps(cfg, sort_keys=True))
    files = {p.name: p.read_text() for p in BASE.glob('*.py')}
    common = literal(BASE / 'experiment_config.py', 'EXPERIMENT')
    ablation = literal(BASE / 'experiment_config.py', 'ABLATION')
    capture = literal(BASE / 'experiment_config.py', 'ALLOCATION_CAPTURE')
    modes = {p['name']: (False, 'geometry_raw' if p['kind'] == 'raw' else 'none') for p in cfg['policies']}
    ablation['books'] = [{'name': n, 'quarterly_rebalance': q, 'risk_method': m} for n, (q, m) in modes.items()]
    ablation['artifact_prefix'] = 'raw_geometry_sizing'
    # raw_bil_00 and fixed_bil_65 curves are already saved from sizing1; their plot slots go to the gold side checks.
    ablation['plot_books'] = ['annual_control', 'raw_bilgld_35', 'raw_bil_15', 'raw_bil_35',
                             'raw_bil_65', 'raw_bil_85', 'raw_cash_35', 'raw_gld_35', 'fixed_bil_84']
    if not set(ablation['plot_books']) <= set(modes):
        raise ValueError('Explicit plot_books no longer matches configured sizing policies')
    files['experiment_config.py'] = '\n'.join([
        '"""Shared annual targets; raw-geometry sizing/parking study."""',
        'EXPERIMENT = ' + pprint.pformat(common, sort_dicts=False),
        'ABLATION = ' + pprint.pformat(ablation, sort_dicts=False),
        'ALLOCATION_CAPTURE = ' + pprint.pformat(capture, sort_dicts=False),
        'RELEASE_ID = ' + repr(RELEASE), ''])
    for name in ['sizing_rules.py', 'sizing_config.py', 'review_capture.py']:
        files[name] = (ROOT / 'source' / name).read_text() + '\nRELEASE_ID = ' + repr(RELEASE) + '\n'
    # Keep estimator parameters exactly as in the completed comparison.
    files['overlay_config.py'] = replace(files['overlay_config.py'], "'main_geometry': 'geometry_lw'", "'main_geometry': 'geometry_raw'")
    files['overlay_models.py'] = replace(files['overlay_models.py'], "c['main_geometry']!='geometry_lw'", "c['main_geometry']!='geometry_raw'")
    m = files['management.py']
    start = m.index('MODES='); end = m.index('\n\n\ndef validate_experiment', start)
    m = m[:start] + 'MODES=' + repr(modes) + m[end:]
    m = replace(m, 'from overlay_models import METHODS,advanced_review',
        'from overlay_models import METHODS,advanced_review\nfrom sizing_config import CONFIG as SIZING_CONFIG\nfrom sizing_rules import validate_config,portfolio_targets\nvalidate_config(SIZING_CONFIG)\nRULES={p["name"]:p for p in SIZING_CONFIG["policies"]}')
    start = m.index('    def _review(self,cutoff):'); end = m.index('    def annual_targets(', start)
    m = m[:start] + '''    def _review(self,cutoff):
        rule=RULES[self.cfg['name']];old=self.scale;extra={}
        if rule['kind']=='raw':
            key=(str(cutoff),tuple(sorted((str(s.id),float(w),self.sectors[s])
                for s,w in self.base_weights.items() if s!=self.parking)))
            cache=self.a.raw_signal_cache
            if key not in cache:
                _,_,stats=advanced_review(self,cutoff)
                cache[key]=stats
            extra=dict(cache[key]);score=extra['score']
            self.risk_off=(score<extra['exit_threshold'] if self.risk_off else score<=extra['entry_threshold'])
            new=rule['retention'] if self.risk_off else 1.
        else:
            self.risk_off=False;new=rule['retention']
        self.reviewed_date=cutoff
        if abs(new-old)>=self.cfg['minimum_scale_change'] or rule['kind']!='raw':self.scale=new
        self.decisions.append({'decision_date':str(cutoff),'history_before':str(cutoff),
            'method':self.cfg['risk_method'],'scale':self.scale,'proposed_scale':new,
            'risk_off':self.risk_off,'parking':rule['parking'],**extra})
        self.a.set_runtime_statistic('Research reviews',str(len(self.decisions)))
        return abs(self.scale-old)>=self.cfg['minimum_scale_change']

    def weights(self):
        if not self.base_weights:raise RuntimeError('No annual allocation to manage')
        return portfolio_targets(self.base_weights,self.scale,self.parking,RULES[self.cfg['name']]['parking'],
            self.a.gold,SIZING_CONFIG['gold_parking']['gold_share'])

''' + m[end:]
    files['management.py'] = m
    book = files['shadow_ledger.py']
    book = replace(book, 'from execution import fee_amount,target_quantities,trade_deltas',
        'from execution import fee_amount,trade_deltas\nfrom sizing_rules import quantities')
    book = replace(book, 'targets=target_quantities(self.nav(prices),weights,prices,',
        'targets=quantities(self.nav(prices),weights,prices,')
    files['shadow_ledger.py'] = book
    a = files['ablation.py']
    start = a.index('BOOK_CODES='); end = a.index('\n\n\ndef metric_export', start)
    a = a[:start] + 'BOOK_CODES=' + repr({n: 'B'+str(i) for i, n in enumerate(modes)}) + a[end:]
    a = replace(a, 'from allocation_capture import allocation_record',
        'from allocation_capture import allocation_record\nfrom sizing_config import CONFIG as SIZING_CONFIG\nfrom review_capture import ReviewCapture\nRULE_PARKING={p["name"]:p["parking"] for p in SIZING_CONFIG["policies"]}')
    a = replace(a, '        self.books={};self.managers={};self.contexts={};self.pending_native=deque()',
        '        from AlgorithmImports import Insight,InsightDirection\n        self.raw_signal_cache={}\n        detector={k:OVERLAY_CONFIG[k] for k in ["window","reference_windows","lower_enter_quantile","lower_exit_quantile","eigenvalue_floor"]}\n        self.review_capture=ReviewCapture(algorithm,SIZING_CONFIG,detector,Insight,InsightDirection.FLAT)\n        self.books={};self.managers={};self.contexts={};self.pending_native=deque()')
    a = replace(a, "        self.maximum_history=required_observations(OVERLAY_CONFIG)+2",
        "        self.maximum_history=OVERLAY_CONFIG['window']+OVERLAY_CONFIG['reference_windows']+2")
    a = replace(a, "                pending_kind='annual',formation_date=None,",
        "                pending_kind='annual',formation_date=None,raw_signal_cache=self.raw_signal_cache,gold=algorithm._gold_parking,")
    a = replace(a, '            symbols.add(self.managers[name].parking)',
        '            symbols.add(self.managers[name].parking)\n            if RULE_PARKING[name] in ("BIL_GLD","GLD"):symbols.add(self.a._gold_parking)')
    a = replace(a, 'book.exposures.append(sum(q*prices[s] for s,q in book.positions.items() if s!=manager.parking)/nav)',
        'book.exposures.append(sum(q*prices[s] for s,q in book.positions.items() if s not in (manager.parking,a._gold_parking))/nav)')
    a = replace(a, '        self.report_review_coverage()\n        return dict(weights)',
        '        self.report_review_coverage()\n        self.review_capture.save(self.managers)\n        return dict(weights)')
    a = replace(a, '        self.report_review_coverage()\n\n    def finish(',
        '        self.report_review_coverage()\n        self.review_capture.save(self.managers)\n\n    def finish(')
    files['ablation.py'] = a
    main = files['main.py']
    main = replace(main, '"""Frozen dated allocation archive: price-only geometry/Kelly research replay."""',
        '"""Frozen dated allocations: raw geometry sizing, cash and BIL research replay."""')
    main = replace(main, 'from overlay_config import CONFIG as OVERLAY_CONFIG',
        'from sizing_config import CONFIG as SIZING_CONFIG\nfrom sizing_rules import validate_config as validate_sizing\nfrom overlay_config import CONFIG as OVERLAY_CONFIG')
    main = replace(main, '        signals={}  # Portfolio sleeves only; no unrelated sector ETF feeds.',
        '        self._gold_parking=self.add_equity(SIZING_CONFIG["gold_parking"]["ticker"],Resolution.HOUR,fill_forward=False,\n'
        '            data_normalization_mode=DataNormalizationMode.RAW).symbol\n'
        '        signals={}  # Portfolio sleeves only; no unrelated sector ETF feeds.')
    main = replace(main, '        validate_overlay(OVERLAY_CONFIG)',
        '        validate_sizing(SIZING_CONFIG)\n        self.log("SIZING CONFIG SOURCE: sizing_config.py "+json.dumps(SIZING_CONFIG,sort_keys=True))\n        self.set_runtime_statistic("Preferred research book",SIZING_CONFIG["default_book"])\n        validate_overlay(OVERLAY_CONFIG)')
    main = replace(main, 'self.set_runtime_statistic("Study provenance",OVERLAY_CONFIG["study_label"])',
        'self.set_runtime_statistic("Study provenance",SIZING_CONFIG["study_label"])')
    main = replace(main, 'self.set_runtime_statistic("Frozen allocation source",ARCHIVE["source_run_id"])',
        'self.set_runtime_statistic("Frozen allocation source","10 verified annual target dates")')
    main = replace(main, "'overlay_models', 'allocation_capture']", "'overlay_models', 'allocation_capture', 'sizing_rules', 'sizing_config', 'review_capture']")
    files['main.py'] = main
    DEST.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        text = re.sub(r"RELEASE_ID\s*=\s*['\"]2026-12-02-geometry-kelly1['\"]", 'RELEASE_ID = '+repr(RELEASE), text)
        ast.parse(text)
        if len(text.encode()) >= 32000:
            raise RuntimeError('Split readable file over QC limit: ' + name)
        (DEST / name).write_text(text)
    preflight = replace((DEST / 'main.py').read_text(), 'from strategy_config import CONFIG',
        "from strategy_config import CONFIG\nCONFIG={**CONFIG,'run_mode':'preflight'}")
    if len(preflight.encode()) >= 32000:
        raise RuntimeError('Preflight over QC file limit')
    (ROOT / 'preflight.py').write_text(preflight)
    manifest = {'release': RELEASE, 'checkpoint': 'e888a91', 'default_book': cfg['default_book'],
        'screening': False, 'files': {n: hashlib.sha256((DEST/n).read_bytes()).hexdigest() for n in sorted(files)},
        'books': list(modes)}
    (DEST / 'upload_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    with zipfile.ZipFile(ROOT / 'raw_geometry_sizing_upload.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):z.write(DEST/name, name)
    print(json.dumps({'files': len(files), 'books': len(modes), 'release': RELEASE}))
    return manifest


if __name__ == '__main__':
    build()
