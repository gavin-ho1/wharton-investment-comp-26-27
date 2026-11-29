"""Analytic examples and overlapping ETF exposures, independent of market data."""
import numpy as np
import pandas as pd
import pytest

from calculate import company_exposures, exact_keys, exposures, metrics, overlap_metrics
from prepare_lookthrough import flatten


def test_effective_holdings_examples():
    for w, expected in [(np.ones(10) / 10, 10),
                        (np.array([.5] + [.5 / 9] * 9), 3.6),
                        (np.array([.7] + [.3 / 9] * 9), 2)]:
        assert metrics(w, np.eye(10), 1e-10, 1e-10)['effective_number_of_holdings'] == pytest.approx(expected)


def test_correlation_changes_dr_but_not_enh():
    w = np.ones(10) / 10
    independent = metrics(w, np.eye(10) * .04, 1e-10, 1e-10)
    correlated = metrics(w, np.ones((10, 10)) * .04, 1e-10, 1e-10)
    assert independent['diversification_ratio'] == pytest.approx(np.sqrt(10))
    assert correlated['diversification_ratio'] == pytest.approx(1)
    assert independent['effective_number_of_holdings'] == correlated['effective_number_of_holdings']
    assert metrics(w, np.eye(10) * .04 * 12, 1e-10, 1e-10)['diversification_ratio'] == pytest.approx(np.sqrt(10))


def test_invalid_inputs_fail_without_normalizing_or_repairing():
    with pytest.raises(ValueError, match='sum to 1'):
        metrics([.3, .3], np.eye(2), 1e-10, 1e-10)
    with pytest.raises(ValueError, match='positive semidefinite'):
        metrics([.5, .5], [[1, 2], [2, 1]], 1e-10, 1e-10)
    with pytest.raises(ValueError, match='missing keys'):
        exact_keys({'old_key': 1}, {'required_key'}, 'Config')


def test_etf_overlap_and_missing_coverage():
    holdings = pd.DataFrame([('FUND', .5, 'Broad ETF', 'ETF'), ('A', .5, 'Tech', 'Stock')],
                            columns=['ticker', 'weight', 'sector', 'type'])
    look = pd.DataFrame([('FUND', 'A', .6, 'Tech'), ('FUND', 'B', .4, 'Energy')],
                        columns=['etf', 'ticker', 'weight', 'sector'])
    expanded = exposures(holdings, look, 1e-10).set_index('ticker')
    assert expanded.loc['A', 'weight'] == pytest.approx(.8)
    assert expanded.loc['B', 'weight'] == pytest.approx(.2)
    unresolved = exposures(holdings, None, 1e-10)
    assert unresolved.loc[unresolved.sector == 'Unresolved ETF exposure', 'weight'].sum() == .5
    with pytest.raises(ValueError, match='sum to 1'):
        exposures(holdings, look.iloc[:1], 1e-10)


def test_recursive_lookthrough_preserves_nav_and_rejects_cycles():
    books = {'OUTER': [('INNER', .5), ('A', .5)],
             'INNER': [('A', .6), ('RESIDUAL:INNER', .4)]}
    rows = flatten('OUTER', books, [])
    assert sum(w for _, w, _ in rows) == pytest.approx(1)
    assert sum(w for t, w, _ in rows if t == 'A') == pytest.approx(.8)
    assert sum(w for _, w, k in rows if k == 'residual') == pytest.approx(.2)
    with pytest.raises(ValueError, match='Circular'):
        flatten('OUTER', {'OUTER': [('INNER', 1)], 'INNER': [('OUTER', 1)]}, [])


def test_company_share_classes_and_residual_are_accounted_separately():
    holdings = pd.DataFrame([('FUND', .5, 'ETF', 'ETF'), ('GOOG', .5, 'Communication Services', 'Stock')],
                            columns=['ticker', 'weight', 'sector', 'type'])
    look = pd.DataFrame([('FUND', 'GOOGL', .8, 'Communication Services'),
                         ('FUND', 'RESIDUAL:FUND', .2, 'Residual')],
                        columns=['etf', 'ticker', 'weight', 'sector'])
    classes = pd.DataFrame([('GOOG', 'Communication Services', 'equity'),
                            ('GOOGL', 'Communication Services', 'equity'),
                            ('RESIDUAL:FUND', 'Residual', 'residual')],
                           columns=['ticker', 'sector', 'kind']).set_index('ticker')
    companies = pd.DataFrame([('GOOG', 'GOOGL'), ('GOOGL', 'GOOGL'), ('RESIDUAL:FUND', 'RESIDUAL:FUND')],
                             columns=['ticker', 'company']).set_index('ticker')
    detail, company = company_exposures(holdings, look, classes, companies)
    assert len(company) == 1
    assert company.iloc[0].total_weight == pytest.approx(.9)
    assert company.iloc[0].source_positions == 2
    result = overlap_metrics(company, detail, 'Unclassified equity')
    assert result['disclosed_equity_effective_number_of_companies'] == pytest.approx(1)
    assert result['etf_weight_in_directly_held_companies'] == pytest.approx(.4)
    assert result['residual_non_equity_or_undisclosed_weight'] == pytest.approx(.1)
