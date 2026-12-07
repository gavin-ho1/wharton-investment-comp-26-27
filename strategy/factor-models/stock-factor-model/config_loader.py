"""Required settings for the stock factor model."""
import math
from pathlib import Path

import yaml

from metrics import METRIC_DEFINITIONS

CATEGORIES = ('Value', 'Growth', 'Quality', 'Risk')
FACTORS = ('Momentum', 'IdiosyncraticVolatility', 'Sharpe', 'MaxDrawdown', 'Beta')
SCHEMA = {
    'data_collection': {'output_dir': str, 'prices_filename': str, 'min_stock_price': float},
    'fundamental_screening': {
        'score_weights': {name: float for name in CATEGORIES},
        'categories': {name: list for name in CATEGORIES},
        'min_cagr_years': float, 'min_metric_coverage': int, 'min_category_coverage': int,
        'winsorize_lower': float, 'winsorize_upper': float,
        'output_scores_filename': str, 'output_tickers_filename': str,
        'output_provenance_filename': str, 'output_quality_filename': str,
        'output_reconciliation_filename': str,
    },
    'quant_factor_analysis': {
        'benchmark_ticker': str, 'risk_free_rate': float, 'factors': list,
        'score_weights': {name: float for name in FACTORS},
        'combined_score_weights': {'Fundamental': float, 'Quant': float},
        'min_factor_coverage': int, 'winsorize_lower': float, 'winsorize_upper': float,
        'output_filename': str, 'final_scores_filename': str, 'final_ranked_filename': str,
    },
}


def _check(value, schema, path):
    if isinstance(schema, dict):
        if not isinstance(value, dict):
            raise ValueError(f'{path or "config"}: expected a mapping')
        missing = sorted(set(schema) - set(value))
        unknown = sorted(set(value) - set(schema))
        if missing or unknown:
            raise ValueError(f'{path or "config"}: missing keys {missing}, unknown keys {unknown}')
        for key, kind in schema.items():
            _check(value[key], kind, f'{path}.{key}' if path else key)
    elif schema is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{path}: expected a finite number')
    elif type(value) is not schema:
        raise ValueError(f'{path}: expected {schema.__name__}')


def load_config(path, data_dir=None):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    _check(cfg, SCHEMA, '')
    if data_dir is not None:
        if not isinstance(data_dir, str) or not data_dir:
            raise ValueError('data_collection.output_dir: expected a nonempty directory')
        cfg['data_collection']['output_dir'] = data_dir
    for name in ('fundamental_screening', 'quant_factor_analysis'):
        section = cfg[name]
        if not 0 <= section['winsorize_lower'] < section['winsorize_upper'] <= 1:
            raise ValueError(f'{name}: expected 0 <= winsorize_lower < winsorize_upper <= 1')
        weights = section['score_weights']
        if min(weights.values()) < 0 or not math.isclose(sum(weights.values()), 1, abs_tol=1e-9):
            raise ValueError(f'{name}.score_weights: expected nonnegative weights summing to one')
    fundamental = cfg['fundamental_screening']
    for name, metrics in fundamental['categories'].items():
        if not metrics or any(not isinstance(metric, str) for metric in metrics) or len(metrics) != len(set(metrics)):
            raise ValueError(f'fundamental_screening.categories.{name}: expected unique metric names')
        unknown = sorted(set(metrics) - set(METRIC_DEFINITIONS))
        if unknown:
            raise ValueError(f'fundamental_screening.categories.{name}: unknown metrics {unknown}')
    quant = cfg['quant_factor_analysis']
    if any(not isinstance(factor, str) for factor in quant['factors']) or len(quant['factors']) != len(FACTORS) or set(quant['factors']) != set(FACTORS):
        raise ValueError('quant_factor_analysis.factors: expected the five configured score factors')
    mix = quant['combined_score_weights']
    if min(mix.values()) < 0 or not math.isclose(sum(mix.values()), 1, abs_tol=1e-9):
        raise ValueError('quant_factor_analysis.combined_score_weights: expected weights summing to one')
    if not 1 <= quant['min_factor_coverage'] <= len(FACTORS):
        raise ValueError('quant_factor_analysis.min_factor_coverage: outside the factor count')
    print('STOCK CONFIG SOURCE:', path, flush=True)
    print(yaml.safe_dump(cfg, sort_keys=False), flush=True)
    return cfg
