"""Versioned offline inputs. Availability timestamps govern every fundamental join."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import same_keys


FINANCIAL_FIELDS = ['revenue', 'net_income', 'normalized_net_income', 'diluted_eps',
                    'gross_profit', 'operating_cash_flow', 'capital_expenditures',
                    'assets', 'equity', 'total_debt', 'cash', 'short_term_investments',
                    'current_assets', 'inventory', 'current_liabilities', 'tangible_book', 'ebitda']
COLUMNS = {
    'security_history': ['security_id', 'company_id', 'ticker', 'effective_date', 'available_at',
                         'listed', 'sector', 'exchange', 'security_type'],
    'fundamentals': ['security_id', 'period_end', 'period_type', 'available_at', 'source_id', 'eps_basis_date'] + FINANCIAL_FIELDS,
    'prices': ['date', 'security_id', 'open', 'close', 'open_tri', 'close_tri',
               'market_cap_usd', 'split_factor', 'tradable', 'terminal'],
    'benchmark': ['date', 'open_tri', 'close_tri'],
    'risk_free': ['date', 'available_at', 'annual_rate'],
}


def utc(series):
    # Require actual timezone offsets rather than silently interpreting local filings as UTC.
    if not series.astype(str).str.contains(r'(?:Z|[+-]\d\d:\d\d)$', regex=True).all():
        raise ValueError('available_at timestamps require explicit UTC offsets or Z')
    return pd.to_datetime(series, utc=True, format='mixed', errors='raise')


def boolean(series, name):
    values = series.astype(str).str.lower()
    if not values.isin(['true', 'false']).all():
        raise ValueError(f'{name}: booleans must be true/false, with no missing entries')
    return values.eq('true')


class Data:
    def __init__(self, cfg):
        self.cfg = cfg
        files = cfg['inputs']
        for name, path in files.items():
            if not Path(path).is_file():
                raise FileNotFoundError(f'Missing point-in-time input {name}: {path}. See backtesting/config.yaml; live Yahoo data is not a substitute.')
        manifest = json.loads(Path(files['manifest']).read_text())
        same_keys(manifest, ['schema_version', 'source', 'retrieved_at', 'coverage', 'files'], 'manifest')
        same_keys(manifest['coverage'], ['includes_delisted', 'fundamentals_as_reported',
                   'normalized_earnings_definition', 'total_return_indices_include_delistings',
                   'historical_security_classifications'], 'manifest.coverage')
        if manifest['schema_version'] != 1 or not isinstance(manifest['source'], str) or not manifest['source']:
            raise ValueError('Invalid input manifest version/source/retrieval date')
        utc(pd.Series([manifest['retrieved_at']]))
        for key in ['includes_delisted', 'fundamentals_as_reported', 'total_return_indices_include_delistings', 'historical_security_classifications']:
            if manifest['coverage'][key] is not True:
                raise ValueError(f'Input manifest must explicitly attest {key}=true')
        if not isinstance(manifest['coverage']['normalized_earnings_definition'], str) or not manifest['coverage']['normalized_earnings_definition']:
            raise ValueError('A provider-specific normalized earnings definition is required')
        same_keys(manifest['files'], COLUMNS, 'manifest.files')
        self.hashes = {}
        for name in COLUMNS:
            raw = Path(files[name]).read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if manifest['files'][name] != digest:
                raise ValueError(f'Input hash mismatch: {name}')
            self.hashes[name] = digest
            table = pd.read_csv(files[name], dtype={'security_id': str, 'company_id': str})
            same_keys(dict.fromkeys(table.columns), COLUMNS[name], name + ' columns')
            if table.empty:
                raise ValueError(f'Empty input table: {name}')
            if 'available_at' in table:
                table['available_at'] = utc(table.available_at)
            for date in ['date', 'effective_date', 'period_end', 'eps_basis_date']:
                if date in table:
                    table[date] = pd.to_datetime(table[date], format='%Y-%m-%d', errors='raise')
            for flag in ['listed', 'tradable', 'terminal']:
                if flag in table:
                    table[flag] = boolean(table[flag], flag)
            setattr(self, name, table)
        print('INPUT MANIFEST:\n' + json.dumps(manifest, indent=2), flush=True)
        self.manifest = manifest
        self._validate()
        self.calendar = pd.DatetimeIndex(self.benchmark.date.sort_values())
        self.price_panel = self.prices.set_index(['date', 'security_id']).sort_index()
        self.benchmark = self.benchmark.set_index('date').sort_index()
        self.financial_groups = dict(tuple(self.fundamentals.groupby('security_id')))
        self.price_groups = {sid: p.set_index('date').sort_index() for sid, p in self.prices.groupby('security_id')}
        self.day_groups = {date: p.set_index('security_id') for date, p in self.prices.groupby('date')}

    def _validate(self):
        for name, keys in [('prices', ['date', 'security_id']), ('benchmark', ['date']),
                           ('risk_free', ['date', 'available_at']),
                           ('fundamentals', ['security_id', 'period_type', 'period_end', 'available_at']),
                           ('security_history', ['security_id', 'effective_date', 'available_at'])]:
            if getattr(self, name).duplicated(keys).any():
                raise ValueError(f'Duplicate rows in {name}: {keys}')
        if not self.fundamentals.period_type.isin(['annual', 'quarterly']).all():
            raise ValueError('period_type must be annual/quarterly; no partial TTM rows')
        if self.fundamentals.source_id.isna().any():
            raise ValueError('Every financial release needs a source_id')
        for name in FINANCIAL_FIELDS:
            self.fundamentals[name] = pd.to_numeric(self.fundamentals[name], errors='raise')
        if np.isinf(self.fundamentals[FINANCIAL_FIELDS].to_numpy(dtype=float)).any():
            raise ValueError('Financial inputs cannot contain infinities')
        if (self.fundamentals.eps_basis_date > self.fundamentals.available_at.dt.tz_localize(None)).any():
            raise ValueError('EPS share basis cannot postdate the release')
        if (self.fundamentals.available_at.dt.tz_localize(None) < self.fundamentals.period_end).any():
            raise ValueError('Financial release precedes its reporting period end')
        for table in [self.prices, self.benchmark]:
            fields = ['open_tri', 'close_tri']
            if not np.isfinite(table[fields].to_numpy(dtype=float)).all():
                raise ValueError('Nonfinite total-return indices')
            if 'terminal' in table:
                if (table.open_tri <= 0).any() or (table.close_tri < 0).any() or ((table.close_tri == 0) & ~table.terminal).any():
                    raise ValueError('Only terminal events may have a zero closing TRI')
                if table.loc[~table.terminal, ['open', 'close', 'market_cap_usd', 'split_factor']].isna().any().any():
                    raise ValueError('Nonterminal price/capitalization fields cannot be missing')
                if (table.loc[~table.terminal, ['open', 'close', 'market_cap_usd', 'split_factor']] <= 0).any().any():
                    raise ValueError('Nonterminal raw prices, market capitalization and split factors must be positive')
                if not np.isfinite(table.loc[~table.terminal, ['open', 'close', 'market_cap_usd', 'split_factor']].to_numpy(dtype=float)).all():
                    raise ValueError('Nonterminal raw price/capitalization fields must be finite')
            elif (table[fields] <= 0).any().any():
                raise ValueError('Benchmark TRI must stay positive')
        if not np.isfinite(self.risk_free.annual_rate).all() or (self.risk_free.annual_rate <= -1).any():
            raise ValueError('Invalid historical risk-free rates')
        if not set(self.prices.date) <= set(self.benchmark.date):
            raise ValueError('Security price dates must belong to the supplied benchmark calendar')
        # No price rows after terminal settlement and no splicing a bankrupt security into its successor.
        terminals = self.prices[self.prices.terminal].groupby('security_id').date.min()
        for sid, end in terminals.items():
            if (self.prices.loc[self.prices.security_id == sid, 'date'] > end).any():
                raise ValueError(f'{sid}: prices continue after terminal event; use a new security_id')

    def cutoff(self, date):
        return pd.Timestamp(str(pd.Timestamp(date).date()) + ' ' + self.cfg['decision_time'],
                            tz=self.cfg['decision_timezone']).tz_convert('UTC')

    def universe(self, date):
        cutoff = self.cutoff(date)
        h = self.security_history
        h = h[(h.available_at <= cutoff) & (h.effective_date <= date)]
        h = h.sort_values(['effective_date', 'available_at']).drop_duplicates('security_id', keep='last')
        s = self.cfg['screen']
        h = h[h.listed & h.exchange.isin(s['exchanges']) & h.security_type.isin(s['security_types'])]
        if h[['ticker', 'sector', 'exchange', 'company_id']].isna().any().any():
            raise ValueError('Eligible security metadata is incomplete')
        return h.set_index('security_id').sort_index()

    def statements(self, sid, date):
        if sid not in self.financial_groups:
            raise ValueError('no historical financial releases')
        f = self.financial_groups[sid]
        f = f[(f.available_at <= self.cutoff(date)) & (f.period_end <= date)]
        return f.sort_values('available_at').drop_duplicates(['period_type', 'period_end'], keep='last').sort_values('period_end')

    def history(self, sid, date):
        if sid not in self.price_groups:
            raise ValueError('no historical prices')
        return self.price_groups[sid].loc[:date]

    def rf(self, date):
        r = self.risk_free
        r = r[(r.date <= date) & (r.available_at <= self.cutoff(date))]
        if r.empty:
            raise ValueError(f'No known historical risk-free rate at {date}')
        row = r.sort_values(['date', 'available_at']).iloc[-1]
        if (pd.Timestamp(date) - row.date).days > self.cfg['max_risk_free_age_days']:
            raise ValueError(f'Stale historical risk-free rate at {date}')
        return float(row.annual_rate)
