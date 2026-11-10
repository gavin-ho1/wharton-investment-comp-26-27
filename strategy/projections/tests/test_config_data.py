"""Strict config, data handling, portfolio interface, end-to-end smoke."""
import numpy as np
import pandas as pd
import pytest
import yaml

from portfolio_mc.config import ConfigError, load_config
from portfolio_mc.data.market import DataError, daily_returns_to_monthly, prices_to_monthly_returns

from .conftest import DEFAULT, small_overrides


def _write(tmp_path, mutate):
    raw = yaml.safe_load(DEFAULT.read_text())
    mutate(raw)
    p = tmp_path / "configs" / "c.yaml"
    p.parent.mkdir(exist_ok=True)
    p.write_text(yaml.safe_dump(raw))
    return p


def test_missing_key_fails_loudly(tmp_path):
    p = _write(tmp_path, lambda r: r["simulation"].pop("target_wealth"))
    with pytest.raises(ConfigError, match="simulation.target_wealth"):
        load_config(p)


def test_unknown_key_rejected(tmp_path):
    p = _write(tmp_path, lambda r: r["simulation"].__setitem__("n_path", 10))
    with pytest.raises(ConfigError, match="unknown"):
        load_config(p)


def test_unknown_model_param_rejected(tmp_path):
    p = _write(tmp_path, lambda r: r["models"][0]["params"].__setitem__("nstates", 2))
    with pytest.raises(ConfigError, match="nstates"):
        load_config(p)


def test_override_cannot_add_keys():
    with pytest.raises(ConfigError):
        load_config(DEFAULT, {"simulation.not_a_key": 1})


def test_missing_months_are_never_zero_filled():
    idx = pd.bdate_range("2020-01-01", "2020-04-30")
    px = pd.DataFrame({"A": np.linspace(100, 120, len(idx))}, index=idx)
    px.loc["2020-02"] = np.nan
    m = prices_to_monthly_returns(px)
    assert np.isnan(m.loc["2020-02", "A"]) and np.isnan(m.loc["2020-03", "A"])
    r = px / px.shift(1) - 1
    dm = daily_returns_to_monthly(r, 15)
    assert np.isnan(dm.loc["2020-02", "A"]) and not (dm.fillna(1) == 0).any().any()


def test_weights_must_sum_to_one(synth_dir, tmp_path):
    w = pd.read_csv(synth_dir / "synthetic_portfolio_weights.csv")
    w.loc[0, "weight"] += 0.05
    f = tmp_path / "w.csv"
    w.to_csv(f, index=False)
    from portfolio_mc.integration.portfolio_adapter import load_portfolio
    lc = load_config(DEFAULT, small_overrides(synth_dir, **{"portfolio.weights_file": str(f)}))
    with pytest.raises(DataError, match="sum"):
        load_portfolio(lc)


def test_holdings_equivalent_to_weights(synth_dir, tmp_path, lc, market):
    """Shares x last prices -> the same weights as the weights file."""
    from portfolio_mc.integration.portfolio_adapter import last_prices, load_portfolio
    port, _ = market
    px = last_prices(lc)
    val = 1_000_000 * port.weights[:-1]
    h = pd.DataFrame({"ticker": port.assets + ["CASH"],
                      "shares": list(val / px.reindex(port.assets).values) + [1_000_000 * port.cash_weight]})
    f = tmp_path / "h.csv"
    h.to_csv(f, index=False)
    lc2 = load_config(DEFAULT, small_overrides(synth_dir, **{"portfolio.weights_file": None,
                                                             "portfolio.holdings_file": str(f)}))
    p2 = load_portfolio(lc2, last_prices(lc2))
    assert p2.assets == port.assets and np.allclose(p2.weights, port.weights, atol=1e-10)


def test_bad_prints_stop_the_run(synth_dir, tmp_path):
    px = pd.read_csv(synth_dir / "synthetic_asset_prices_daily.csv", index_col=0)
    px.iloc[3000:, 0] *= 50.0
    f = tmp_path / "px.csv"
    px.to_csv(f)
    from portfolio_mc.data.market import load_market_data
    from portfolio_mc.integration.portfolio_adapter import load_portfolio
    lc = load_config(DEFAULT, small_overrides(synth_dir, **{"data.assets.file": str(f)}))
    port = load_portfolio(lc)
    with pytest.raises(DataError, match="bad prints"):
        load_market_data(lc, port.assets)


def test_short_history_asset_is_an_error_not_a_silent_drop(synth_dir, tmp_path):
    w = pd.read_csv(synth_dir / "synthetic_portfolio_weights.csv")
    w.loc[0, "ticker"] = "SYN30"                      # listed 2016 in the synthetic data
    f = tmp_path / "w.csv"
    w.to_csv(f, index=False)
    from portfolio_mc.data.market import load_market_data
    from portfolio_mc.integration.portfolio_adapter import load_portfolio
    lc = load_config(DEFAULT, small_overrides(synth_dir, **{"portfolio.weights_file": str(f),
                                                            "estimation.min_asset_months": 200}))
    with pytest.raises(DataError, match="SYN30"):
        load_market_data(lc, load_portfolio(lc).assets)


def test_end_to_end_pipeline_smoke(lc):
    """setup -> fit -> compare on synthetic data produces sane, labelled outputs."""
    from portfolio_mc import pipeline as pl
    ctx = pl.setup(lc, "test")
    fitted = pl.fit_models(ctx, ["ms_t_factor", "gaussian"])
    res = pl.compare(ctx, fitted)
    s = res[("common_expected_returns", "annual", "ms_t_factor")].summary
    assert 0 <= s["p_target_at_horizon"] <= 1 and s["mc_ci95_low"] <= s["p_target_at_horizon"] <= s["mc_ci95_high"]
    assert s["p5_terminal"] < s["median_terminal"] < s["p95_terminal"]
    assert (ctx.out / "SYNTHETIC_DATA__NOT_REAL_RESULTS.txt").exists()


def test_nonfinite_configuration_is_rejected(tmp_path):
    p = _write(tmp_path, lambda r: r['simulation'].__setitem__('initial_wealth',float('nan')))
    with pytest.raises(ConfigError, match='initial_wealth.*finite'):
        load_config(p)


def test_zero_weight_calibration_names_can_be_retained_explicitly(lc, synth_dir, tmp_path):
    from portfolio_mc.integration.portfolio_adapter import load_portfolio
    frame=pd.read_csv(synth_dir/'synthetic_portfolio_weights.csv')
    frame.loc[1,'weight']+=frame.loc[0,'weight'];frame.loc[0,'weight']=0
    file=tmp_path/'weights.csv';frame.to_csv(file,index=False)
    overrides=dict(lc.overrides);overrides['portfolio.weights_file']=str(file)
    overrides['portfolio.retain_zero_weight_assets']=False
    dropped=load_portfolio(load_config(lc.path,overrides))
    overrides['portfolio.retain_zero_weight_assets']=True
    retained=load_portfolio(load_config(lc.path,overrides))
    assert frame.loc[0,'ticker'] not in dropped.assets
    assert frame.loc[0,'ticker'] in retained.assets
    assert retained.weights[0]==0 and retained.weights.sum()==pytest.approx(1)
