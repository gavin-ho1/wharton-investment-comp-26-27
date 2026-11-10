"""Compare every numeric column in explicitly configured original/corrected tables."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

from portfolio_mc.config import _check, ListOf


SCHEMA = {'output_dir': str,
          'csv_tables': ListOf({'name': str, 'original': str, 'corrected': str, 'keys': ListOf(str)}),
          'json_tables': ListOf({'name': str, 'original': str, 'corrected': str})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    path = Path(args.config).resolve()
    cfg = _check(yaml.safe_load(path.read_text()), SCHEMA, '')
    root = path.parent.parent
    print(f'comparison config: {path}\nfully resolved config:\n' + yaml.safe_dump(cfg, sort_keys=False), flush=True)
    out = root / cfg['output_dir']
    out.mkdir(parents=True, exist_ok=True)
    hashes, coverage = {}, []
    for spec in cfg['csv_tables']:
        oldpath, newpath = (root / spec[k] for k in ['original', 'corrected'])
        old, new = pd.read_csv(oldpath), pd.read_csv(newpath)
        keys = spec['keys']
        if old.duplicated(keys).any() or new.duplicated(keys).any():
            raise ValueError(f'Duplicate comparison keys: {spec["name"]}')
        merged = old.merge(new, on=keys, how='outer', suffixes=('_original', '_corrected'), indicator=True)
        numeric = [c for c in old.columns.intersection(new.columns) if c not in keys and
                   pd.api.types.is_numeric_dtype(old[c]) and pd.api.types.is_numeric_dtype(new[c]) and
                   not pd.api.types.is_bool_dtype(old[c]) and not pd.api.types.is_bool_dtype(new[c])]
        for col in numeric:
            merged[col + '_change'] = merged[col + '_corrected'] - merged[col + '_original']
        merged.to_csv(out / (spec['name'] + '.csv'), index=False)
        coverage.append({'table': spec['name'], 'original_rows': len(old), 'corrected_rows': len(new),
                         'matched_rows': int((merged._merge == 'both').sum()), 'numeric_columns_compared': len(numeric)})
        for source in [oldpath, newpath]:
            hashes[str(source.relative_to(root) if source.is_relative_to(root) else source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    for spec in cfg['json_tables']:
        oldpath, newpath = (root / spec[k] for k in ['original', 'corrected'])
        old, new = (json.loads(p.read_text()) for p in [oldpath, newpath])
        rows = [{'metric': k, 'original': old[k], 'corrected': new[k], 'change': new[k] - old[k]}
                for k in old.keys() & new.keys() if type(old[k]) in (int, float) and type(new[k]) in (int, float)]
        pd.DataFrame(rows).sort_values('metric').to_csv(out / (spec['name'] + '.csv'), index=False)
        for source in [oldpath, newpath]:
            hashes[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    pd.DataFrame(coverage).to_csv(out / 'coverage.csv', index=False)
    (out / 'resolved_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / 'provenance.json').write_text(json.dumps({'source_sha256': hashes,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'interpretation': 'Changes are corrected minus original. Forecasts are conditional on selected holdings and historically estimated return inputs; this is not a stock-selection backtest.'}, indent=2) + '\n')
    print(pd.DataFrame(coverage).to_string(index=False))


if __name__ == '__main__':
    main()
