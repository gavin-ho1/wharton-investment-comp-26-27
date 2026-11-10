"""Uncertainty bootstrap, EP -> Bayes-Stein budget mapping, Yahoo cache."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def test_stratified_bootstrap_keeps_complete_months(market):
    from portfolio_mc.uncertainty.epistemic import stratified_indices
    _, data = market
    months = data.factor_monthly.index
    complete = data.asset_monthly.reindex(months).notna().all(axis=1).values
    idx = stratified_indices(data, 12.0, np.random.default_rng(0))
    assert len(idx) == len(months)
    assert complete[idx].sum() == complete.sum()


def test_yahoo_cache_offline_slicing(tmp_path):
    from portfolio_mc.integration.yahoo_cache import YahooCache
    idx = pd.bdate_range("2015-01-01", "2020-12-31")
    pd.DataFrame({"X": np.linspace(1, 2, len(idx))}, index=idx).rename_axis("date").to_csv(tmp_path / "w.csv")
    c = YahooCache(tmp_path / "cache", offline=True)
    c.seed_from_wide_csv(tmp_path / "w.csv", "2026-01-01", "test")
    df = c.close(["X"])
    assert df.index.min() == idx[0] and df.index.max() == idx[-1]
    import pytest
    with pytest.raises(RuntimeError):
        c.close(["NOT_CACHED"])
