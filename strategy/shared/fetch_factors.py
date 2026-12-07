"""Download the Fama-French five factors, momentum and the T-bill rate (daily, percent).

Run from the repository root:
    python strategy/shared/fetch_factors.py --config strategy/shared/factors.yaml

Kenneth French updates the files monthly, about a month after the last date they cover.
"""
import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
KEYS = {'base_url', 'files', 'columns', 'output_file'}


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    missing, unknown = KEYS - set(cfg), set(cfg) - KEYS
    if missing or unknown:
        raise ValueError(f'{path}: missing keys={sorted(missing)}, unknown keys={sorted(unknown)}')
    print(f'CONFIG SOURCE: {Path(path).resolve()}\n{yaml.safe_dump(cfg, sort_keys=False)}', flush=True)
    return cfg


def parse(text):
    """The daily table: a header line starting with a comma, then YYYYMMDD rows until a blank line."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(','))
    end = next((i for i in range(start + 1, len(lines)) if not lines[i].strip()), len(lines))
    table = pd.read_csv(io.StringIO('\n'.join(lines[start:end])), index_col=0, skipinitialspace=True)
    table.index = pd.to_datetime(table.index.astype(str), format='%Y%m%d')
    table.columns = [c.strip() for c in table.columns]
    return table


def fetch(cfg):
    tables = []
    for name in cfg['files']:
        with urllib.request.urlopen(cfg['base_url'] + name, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        if len(archive.namelist()) != 1:
            raise ValueError(f'{name}: expected one file, found {archive.namelist()}')
        tables.append(parse(archive.read(archive.namelist()[0]).decode('latin-1')))
    data = pd.concat(tables, axis=1, join='inner').rename(columns={'MOM': 'Mom'})
    missing = set(cfg['columns']) - set(data.columns)
    if missing:
        raise ValueError(f'downloaded files lack columns {sorted(missing)}; have {list(data.columns)}')
    data = data[cfg['columns']].rename_axis('date')
    if data.isna().any().any():
        raise ValueError('factor data contain missing values')
    return data


def main(config):
    cfg = load_config(config)
    data = fetch(cfg)
    path = ROOT / cfg['output_file']
    text = data.to_csv(date_format='%Y-%m-%d')
    if path.exists() and path.read_text() == text:
        print(f'{cfg["output_file"]} unchanged (through {data.index[-1].date()})')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f'WROTE {cfg["output_file"]}: {data.index[0].date()} to {data.index[-1].date()}, {len(data)} days')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--config', required=True)
    main(ap.parse_args().config)
