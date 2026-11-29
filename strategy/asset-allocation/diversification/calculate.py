"""Deterministic diversification metrics from frozen submitted weights/covariance."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]


def exact_keys(actual, expected, label):
    missing, unknown = set(expected) - set(actual), set(actual) - set(expected)
    if missing or unknown:
        raise ValueError(f'{label}: missing keys={sorted(missing)}, unknown keys={sorted(unknown)}')


def metrics(weights, covariance, weight_tolerance, matrix_tolerance):
    w, cov = np.asarray(weights, dtype=float), np.asarray(covariance, dtype=float)
    if w.ndim != 1 or not len(w) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('Weights must be a finite, nonnegative vector')
    if abs(w.sum() - 1) > weight_tolerance:
        raise ValueError(f'Weights must sum to 1; got {w.sum()} (no normalization performed)')
    if cov.shape != (len(w), len(w)) or not np.isfinite(cov).all():
        raise ValueError('Covariance must be a finite square matrix matching weights')
    if not np.allclose(cov, cov.T, atol=matrix_tolerance, rtol=0):
        raise ValueError('Covariance is not symmetric')
    if np.linalg.eigvalsh(cov).min() < -matrix_tolerance:
        raise ValueError('Covariance is not positive semidefinite')
    if (np.diag(cov) < 0).any():
        raise ValueError('Covariance has a negative variance')
    variance = float(w @ cov @ w)
    if variance <= 0:
        raise ValueError('Portfolio variance must be positive for a finite diversification ratio')
    hhi = float(w @ w)
    numerator = float(w @ np.sqrt(np.diag(cov)))
    return {'actual_holdings': int((w > 0).sum()), 'weight_sum': float(w.sum()),
            'hhi': hhi, 'effective_number_of_holdings': 1 / hhi,
            'weighted_average_annual_asset_volatility': numerator,
            'annual_portfolio_volatility': float(np.sqrt(variance)),
            'diversification_ratio': numerator / np.sqrt(variance)}


def exposures(holdings, lookthrough, tolerance):
    """Expand complete ETF snapshots, aggregating overlapping underlying tickers."""
    etfs = set(holdings.loc[holdings.type == 'ETF', 'ticker'])
    if lookthrough is not None:
        exact_keys(lookthrough.columns, {'etf', 'ticker', 'weight', 'sector'}, 'ETF look-through columns')
        if lookthrough.isna().any().any() or lookthrough.duplicated(['etf', 'ticker']).any():
            raise ValueError('ETF look-through contains missing values or duplicate constituents')
        if set(lookthrough.etf) != etfs:
            raise ValueError(f'ETF snapshots must cover exactly {sorted(etfs)}')
        if not np.isfinite(lookthrough.weight).all() or (lookthrough.weight <= 0).any():
            raise ValueError('ETF constituent weights must be finite and positive')
        sums = lookthrough.groupby('etf').weight.sum()
        if ((sums - 1).abs() > tolerance).any():
            raise ValueError('Every ETF snapshot must sum to 1; include all constituents/cash')
    rows = []
    for row in holdings.itertuples(index=False):
        if row.type == 'ETF' and lookthrough is not None:
            for constituent in lookthrough[lookthrough.etf == row.ticker].itertuples(index=False):
                rows.append((constituent.ticker, row.weight * constituent.weight, constituent.sector))
        else:
            sector = 'Unresolved ETF exposure' if row.type == 'ETF' else row.sector
            rows.append((row.ticker, row.weight, sector))
    frame = pd.DataFrame(rows, columns=['ticker', 'weight', 'sector'])
    if (frame.groupby('ticker').sector.nunique() > 1).any():
        raise ValueError('Conflicting sectors for the same underlying ticker')
    return frame.groupby(['ticker', 'sector'], as_index=False).weight.sum()


def company_exposures(holdings, look, classifications, companies):
    """Attribute each equity exposure to its direct position or top-level ETF."""
    rows = []
    for row in holdings.itertuples(index=False):
        if row.type == 'ETF':
            parts = look[look.etf == row.ticker]
            for part in parts.itertuples(index=False):
                rows.append((part.ticker, row.weight * part.weight, row.ticker, 'ETF'))
        else:
            rows.append((row.ticker, row.weight, row.ticker, 'Direct'))
    detail = pd.DataFrame(rows, columns=['ticker', 'weight', 'source_position', 'source_type'])
    for ticker in detail.ticker.unique():
        if ticker not in classifications.index or ticker not in companies.index:
            raise ValueError(f'Missing classification/company mapping for {ticker}')
    detail['company'] = detail.ticker.map(companies.company)
    detail['sector'] = detail.ticker.map(classifications.sector)
    detail['kind'] = detail.ticker.map(classifications.kind)
    equity = detail[detail.kind == 'equity'].copy()
    if (equity.groupby('company').sector.nunique() > 1).any():
        raise ValueError('Conflicting sectors within a company')
    equity['direct_weight'] = equity.weight.where(equity.source_type == 'Direct', 0)
    equity['etf_weight'] = equity.weight.where(equity.source_type == 'ETF', 0)
    grouped = equity.groupby('company').agg(sector=('sector', 'first'),
        direct_weight=('direct_weight', 'sum'), etf_weight=('etf_weight', 'sum'),
        total_weight=('weight', 'sum'), source_positions=('source_position', 'nunique'))
    return detail, grouped.reset_index().sort_values('total_weight', ascending=False)


def overlap_metrics(company, detail, unclassified_sector):
    covered = float(company.total_weight.sum())
    squared = float((company.total_weight ** 2).sum())
    indirect_in_direct = float(company.loc[company.direct_weight > 0, 'etf_weight'].sum())
    return {'disclosed_equity_weight': covered,
            'residual_non_equity_or_undisclosed_weight': float(detail.loc[detail.kind == 'residual', 'weight'].sum()),
            'unclassified_equity_weight': float(detail.loc[detail.sector == unclassified_sector, 'weight'].sum()),
            'disclosed_equity_companies': len(company),
            'disclosed_equity_effective_number_of_companies': covered ** 2 / squared,
            'disclosed_equity_company_hhi_on_total_portfolio': squared,
            'top10_company_weight': float(company.head(10).total_weight.sum()),
            'etf_weight_in_directly_held_companies': indirect_in_direct,
            'weight_in_companies_held_through_multiple_positions':
                float(company.loc[company.source_positions > 1, 'total_weight'].sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    source = Path(args.config).resolve()
    cfg = yaml.safe_load(source.read_text())
    if not isinstance(cfg, dict):
        raise ValueError('Config must be a mapping')
    exact_keys(cfg, {'weights_file', 'annual_covariance_file', 'etf_lookthrough_file',
                     'sector_classification_file', 'company_mapping_file', 'lookthrough_metadata_file',
                     'output_dir', 'weight_sum_tolerance', 'matrix_tolerance'}, 'Config')
    optional = ['etf_lookthrough_file', 'sector_classification_file', 'company_mapping_file', 'lookthrough_metadata_file']
    if any(cfg[key] is None for key in optional) and not all(cfg[key] is None for key in optional):
        raise ValueError('All four look-through inputs must be provided together or all set to null')
    for key in ['weights_file', 'annual_covariance_file', *optional, 'output_dir']:
        if key in optional and cfg[key] is None:
            continue
        if not isinstance(cfg[key], str) or not cfg[key]:
            raise ValueError(f'{key} must be a nonempty path string')
        cfg[key] = str((source.parent / cfg[key]).resolve())
    for key in ['weight_sum_tolerance', 'matrix_tolerance']:
        if type(cfg[key]) not in (int, float) or not np.isfinite(cfg[key]) or not 0 < cfg[key] < 1e-4:
            raise ValueError(f'{key} must be finite, positive and less than 1e-4')
    print(f'CONFIG SOURCE: {source}\n{yaml.safe_dump(cfg, sort_keys=False)}', flush=True)
    holdings = pd.read_csv(cfg['weights_file'])
    exact_keys(holdings.columns, {'ticker', 'weight', 'sector', 'type'}, 'Holdings columns')
    if holdings.isna().any().any() or holdings.ticker.duplicated().any():
        raise ValueError('Holdings contain missing values or duplicate tickers')
    if not set(holdings.type).issubset({'Stock', 'ETF'}):
        raise ValueError('Holding type must be Stock or ETF')
    submitted = holdings.copy()
    cov = pd.read_csv(cfg['annual_covariance_file'], index_col=0)
    if cov.index.has_duplicates or cov.columns.has_duplicates:
        raise ValueError('Duplicate covariance labels')
    if set(cov.index) != set(holdings.ticker) or set(cov.columns) != set(holdings.ticker):
        raise ValueError('Covariance rows/columns must match holdings exactly')
    result = metrics(holdings.weight, cov.loc[holdings.ticker, holdings.ticker],
                     cfg['weight_sum_tolerance'], cfg['matrix_tolerance'])
    look = None if cfg['etf_lookthrough_file'] is None else pd.read_csv(cfg['etf_lookthrough_file'])
    if look is not None:
        classes = pd.read_csv(cfg['sector_classification_file'])
        exact_keys(classes.columns, {'ticker', 'sector', 'source', 'kind'}, 'Classifications')
        companies = pd.read_csv(cfg['company_mapping_file'])
        exact_keys(companies.columns, {'ticker', 'company'}, 'Company mapping')
        if classes.isna().any().any() or companies.isna().any().any() or classes.ticker.duplicated().any() or companies.ticker.duplicated().any():
            raise ValueError('Missing or duplicate classification/company data')
        if not set(classes.kind).issubset({'equity', 'residual'}):
            raise ValueError('Unknown exposure kind')
        classes, companies = classes.set_index('ticker'), companies.set_index('ticker')
        for index in holdings.index[holdings.type == 'Stock']:
            holdings.loc[index, 'sector'] = classes.loc[holdings.loc[index, 'ticker'], 'sector']
        metadata = json.loads(Path(cfg['lookthrough_metadata_file']).read_text())
        print(f'LOOK-THROUGH METADATA SOURCE: {cfg["lookthrough_metadata_file"]}\n{json.dumps(metadata, indent=2)}', flush=True)
    expanded = exposures(holdings, look, cfg['weight_sum_tolerance'])
    etfs = holdings[holdings.type == 'ETF']
    result.update({'etf_count': len(etfs), 'etf_weight': float(etfs.weight.sum()),
                   'etf_lookthrough_applied': look is not None,
                   'unresolved_etf_weight': float(etfs.weight.sum()) if look is None else 0.0,
                   'lookthrough_effective_number_of_holdings': None,
                   'covariance_basis': 'Frozen submitted annual covariance; no new estimation',
                   'config': {k: str(Path(v).relative_to(ROOT)) if isinstance(v, str) else v for k, v in cfg.items()},
                   'sha256': {}})
    inputs = [source, Path(cfg['weights_file']), Path(cfg['annual_covariance_file'])]
    if look is not None:
        inputs.extend(Path(cfg[key]) for key in optional)
        detail, company = company_exposures(holdings, look, classes, companies)
        result.update(overlap_metrics(company, detail, metadata['unclassified_sector']))
        result['unresolved_etf_weight'] = result['residual_non_equity_or_undisclosed_weight']
        result['lookthrough_snapshot_retrieved_on'] = metadata['retrieved_on']
        if result['residual_non_equity_or_undisclosed_weight'] <= cfg['weight_sum_tolerance']:
            result['lookthrough_effective_number_of_holdings'] = result['disclosed_equity_effective_number_of_companies']
    inputs.append(Path(__file__).resolve())
    for path in inputs:
        result['sha256'][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    out = Path(cfg['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    submitted.groupby('sector', as_index=False).weight.sum().sort_values('weight', ascending=False).to_csv(
        out / 'holding_sleeve_exposures.csv', index=False)
    expanded.to_csv(out / 'underlying_exposures.csv', index=False)
    expanded.groupby('sector', as_index=False).weight.sum().sort_values('weight', ascending=False).to_csv(
        out / 'sector_exposures.csv', index=False)
    if look is not None:
        company.to_csv(out / 'company_exposures.csv', index=False)
        company.head(10).to_csv(out / 'top10_companies.csv', index=False)
        detail.to_csv(out / 'exposure_attribution.csv', index=False)
        sector_detail = detail.assign(direct_weight=detail.weight.where(detail.source_type == 'Direct', 0),
                                      etf_weight=detail.weight.where(detail.source_type == 'ETF', 0))
        sector_detail.groupby('sector', as_index=False).agg(direct_weight=('direct_weight', 'sum'),
            etf_weight=('etf_weight', 'sum'), weight=('weight', 'sum')).sort_values(
                'weight', ascending=False).to_csv(out / 'sector_exposures.csv', index=False)
        changes = submitted[submitted.type == 'Stock'][['ticker', 'sector']].rename(columns={'sector': 'submitted_sector'})
        changes['lookthrough_sector'] = changes.ticker.map(classes.sector)
        changes[changes.submitted_sector != changes.lookthrough_sector].to_csv(out / 'sector_classification_changes.csv', index=False)
        equity = detail[(detail.kind == 'equity') & (detail.source_type == 'ETF')]
        fund_weights = holdings.set_index('ticker').weight
        unit = equity.groupby(['source_position', 'company']).weight.sum().unstack(fill_value=0)
        unit = unit.div(fund_weights.loc[unit.index], axis=0)
        pairs = [(a, b, float(np.minimum(unit.loc[a], unit.loc[b]).sum()))
                 for i, a in enumerate(unit.index) for b in unit.index[i+1:]]
        pd.DataFrame(pairs, columns=['etf_a', 'etf_b', 'overlap_fraction_of_fund_nav']).sort_values(
            'overlap_fraction_of_fund_nav', ascending=False).to_csv(out / 'etf_pairwise_overlap.csv', index=False)
    print(json.dumps({k: v for k, v in result.items() if k not in {'config', 'sha256'}}, indent=2))


if __name__ == '__main__':
    main()
