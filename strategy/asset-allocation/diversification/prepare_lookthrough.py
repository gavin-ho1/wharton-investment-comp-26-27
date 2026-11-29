"""Prepare frozen, attributed ETF disclosures for offline look-through calculations."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from calculate import exact_keys


def symbol(value):
    return str(value).strip().replace('/', '.').replace(' ', '.')


def flatten(fund, books, chain):
    if fund in chain:
        raise ValueError(f'Circular ETF holdings: {chain + [fund]}')
    result = []
    for ticker, weight in books[fund]:
        if ticker in books:
            result.extend((t, weight * w, kind) for t, w, kind in
                          flatten(ticker, books, chain + [fund]))
        else:
            kind = 'residual' if ticker.startswith('RESIDUAL:') else 'equity'
            result.append((ticker, weight, kind))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    source = Path(args.config).resolve()
    cfg = yaml.safe_load(source.read_text())
    exact_keys(cfg, {'source_manifest_file', 'weights_file', 'security_aliases_file',
                     'company_aliases_file', 'non_equity_positions_file', 'output_dir', 'unclassified_sector',
                     'residual_sector', 'weight_sum_tolerance'}, 'Preparation config')
    for key in ['source_manifest_file', 'weights_file', 'security_aliases_file',
                'company_aliases_file', 'non_equity_positions_file', 'output_dir']:
        cfg[key] = str((source.parent / cfg[key]).resolve())
    if not 0 < cfg['weight_sum_tolerance'] < 1e-4:
        raise ValueError('weight_sum_tolerance must be positive and less than 1e-4')
    print(f'CONFIG SOURCE: {source}\n{yaml.safe_dump(cfg, sort_keys=False)}', flush=True)
    manifest_path = Path(cfg['source_manifest_file'])
    manifest = json.loads(manifest_path.read_text())
    exact_keys(manifest, {'retrieved_on', 'funds', 'sector_references'}, 'Source manifest')
    print(f'SOURCE MANIFEST: {manifest_path}\n{json.dumps(manifest, indent=2)}', flush=True)
    hashes = {}

    def checked(entry):
        path = (source.parent / entry['file']).resolve()
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError(f'Source hash mismatch: {path}')
        hashes[entry['file']] = entry['sha256']
        return data

    sectors, sector_sources = {}, {}
    # Only equity rows are used; foreign exchange identifiers are explicitly aliased.
    # US references precede EFA; conflicting classifications fail rather than overwrite.
    for entry in manifest['sector_references']:
        exact_keys(entry, {'file', 'sha256', 'url'}, 'Sector reference source')
        text = checked(entry).decode('utf-8-sig')
        frame = pd.read_csv(io.StringIO(text[text.index('Ticker,'):])).dropna(subset=['Name'])
        for row in frame[frame['Asset Class'] == 'Equity'].to_dict('records'):
            ticker = symbol(row['Ticker'])
            if ticker in {'-', '', 'nan'}:
                continue  # No identifiable security; never use this as a ticker mapping.
            sector = 'Communication Services' if row['Sector'] == 'Communication' else row['Sector']
            # EFA's local tickers can collide with US tickers. Only explicitly aliased
            # foreign tickers are imported from EFA below.
            if Path(entry['file']).stem == 'EFA':
                continue
            if ticker in sectors and sectors[ticker] != sector:
                raise ValueError(f'Conflicting issuer classifications for {ticker}')
            sectors[ticker], sector_sources[ticker] = sector, entry['file']
    foreign = pd.read_csv(cfg['security_aliases_file'])
    exact_keys(foreign.columns, {'source_ticker', 'reference_ticker'}, 'Security aliases')
    if foreign.isna().any().any() or foreign.source_ticker.duplicated().any():
        raise ValueError('Missing or duplicate foreign security alias')
    efa_entry = [e for e in manifest['sector_references'] if Path(e['file']).stem == 'EFA']
    if len(efa_entry) != 1:
        raise ValueError('Exactly one EFA reference required for foreign aliases')
    text = checked(efa_entry[0]).decode('utf-8-sig')
    efa = pd.read_csv(io.StringIO(text[text.index('Ticker,'):])).dropna(subset=['Name'])
    efa_map = {symbol(r['Ticker']): r['Sector'] for r in efa[efa['Asset Class'] == 'Equity'].to_dict('records')}
    for row in foreign.itertuples(index=False):
        sectors[row.source_ticker] = efa_map[row.reference_ticker]
        sector_sources[row.source_ticker] = 'inputs/raw/EFA.csv via inputs/security_aliases.csv'
    holdings = pd.read_csv(cfg['weights_file'])
    # Retain submitted classifications only when no issuer reference is available.
    for row in holdings[holdings.type == 'Stock'].itertuples(index=False):
        if row.ticker not in sectors:
            sectors[row.ticker], sector_sources[row.ticker] = row.sector, 'Submitted weights.csv sector label'
    exclusions = pd.read_csv(cfg['non_equity_positions_file'])
    exact_keys(exclusions.columns, {'etf', 'ticker', 'reason'}, 'Non-equity exclusions')
    excluded = set(zip(exclusions.etf, exclusions.ticker))
    seen_exclusions = set()
    books, dates = {}, []
    for entry in manifest['funds']:
        exact_keys(entry, {'ticker', 'file', 'url', 'holdings_as_of', 'sha256',
                          'source_layer', 'citation'}, 'Fund source')
        data = json.loads(checked(entry))
        if data['ticker'] != entry['ticker'] or data['holdings_as_of'] != entry['holdings_as_of']:
            raise ValueError(f'Snapshot identity/date mismatch for {entry["ticker"]}')
        for ticker in data['holdings']:
            if (entry['ticker'], ticker) in excluded:
                seen_exclusions.add((entry['ticker'], ticker))
        book = [(symbol(t), float(w) / 100) for t, w in data['holdings'].items()
                if (entry['ticker'], t) not in excluded and w != 0]
        if not book or any(not np.isfinite(w) or w <= 0 for _, w in book):
            raise ValueError(f'Nonpositive or invalid disclosed holding in {entry["ticker"]}')
        total = sum(w for _, w in book)
        if total > 1 or total <= 0:
            raise ValueError(f'Disclosed holdings must be in (0, 1], got {total}')
        # Do not normalize equities or pretend the undisclosed balance is cash.
        book.append((f'RESIDUAL:{entry["ticker"]}', 1 - total))
        books[entry['ticker']] = book
        dates.append({'etf': entry['ticker'], 'holdings_as_of': entry['holdings_as_of'],
                      'source_layer': entry['source_layer'], 'disclosed_weight': total,
                      'zero_weight_rows': sum(w == 0 for w in data['holdings'].values()),
                      'residual_weight': 1 - total, 'url': entry['url']})
    if seen_exclusions != excluded:
        raise ValueError('Configured non-equity exclusion absent from the frozen source')
    if pd.DataFrame(dates).etf.duplicated().any():
        raise ValueError('Duplicate ETF source')
    rows = []
    for fund in holdings.loc[holdings.type == 'ETF', 'ticker']:
        for ticker, weight, kind in flatten(fund, books, []):
            if weight == 0:
                continue
            if kind == 'residual':
                sectors[ticker], sector_sources[ticker] = cfg['residual_sector'], '1 minus disclosed weights; not assigned to cash'
            elif ticker not in sectors:
                sectors[ticker], sector_sources[ticker] = cfg['unclassified_sector'], 'No matching issuer reference'
            rows.append((fund, ticker, weight, sectors[ticker]))
    out = Path(cfg['output_dir']); out.mkdir(parents=True, exist_ok=True)
    look = pd.DataFrame(rows, columns=['etf', 'ticker', 'weight', 'sector'])
    look = look.groupby(['etf', 'ticker', 'sector'], as_index=False).weight.sum()
    if ((look.groupby('etf').weight.sum() - 1).abs() > cfg['weight_sum_tolerance']).any():
        raise ValueError('Flattened books do not reconcile to full ETF weights')
    look.to_csv(out / 'etf_lookthrough.csv', index=False)
    required = sorted(set(look.ticker) | set(holdings.loc[holdings.type == 'Stock', 'ticker']))
    pd.DataFrame([(t, sectors[t], sector_sources[t], 'residual' if t.startswith('RESIDUAL:') else 'equity')
                  for t in required], columns=['ticker', 'sector', 'source', 'kind']).to_csv(out / 'classifications.csv', index=False)
    aliases = pd.read_csv(cfg['company_aliases_file'])
    exact_keys(aliases.columns, {'ticker', 'company'}, 'Company aliases')
    if aliases.ticker.duplicated().any():
        raise ValueError('Duplicate company alias')
    company_map = dict(zip(aliases.ticker, aliases.company))
    pd.DataFrame([(t, company_map[t] if t in company_map else t) for t in required],
                 columns=['ticker', 'company']).to_csv(out / 'company_mapping.csv', index=False)
    pd.DataFrame(dates).to_csv(out / 'snapshot_dates.csv', index=False)
    metadata = {'retrieved_on': manifest['retrieved_on'], 'source_hashes': hashes,
                'company_aliases_sha256': hashlib.sha256(Path(cfg['company_aliases_file']).read_bytes()).hexdigest(),
                'security_aliases_sha256': hashlib.sha256(Path(cfg['security_aliases_file']).read_bytes()).hexdigest(),
                'non_equity_positions_sha256': hashlib.sha256(Path(cfg['non_equity_positions_file']).read_bytes()).hexdigest(),
                'excluded_non_equity_positions': exclusions.to_dict('records'),
                'preparation_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'preparation_config_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'weights_sha256': hashlib.sha256(Path(cfg['weights_file']).read_bytes()).hexdigest(),
                'nested_etfs': sorted(set(books) - set(holdings.loc[holdings.type == 'ETF', 'ticker'])),
                'unclassified_sector': cfg['unclassified_sector'], 'residual_sector': cfg['residual_sector']}
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Prepared {len(look)} rows across ten portfolio ETFs; nested funds expanded.')


if __name__ == '__main__':
    main()
