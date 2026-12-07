from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config_loader import load_config
import data_collection as dc
from quant_factor_analysis import get_risk_free_rate


def write_config(tmp_path, edit):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    edit(cfg)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.parametrize("section,key", [
    ("quant_factor_analysis", "combined_score_weights"),
    ("data_collection", "prices_filename"),
    ("fundamental_screening", "score_weights"),
])
def test_missing_settings_fail(tmp_path, section, key):
    path = write_config(tmp_path, lambda cfg: cfg[section].pop(key))
    with pytest.raises(ValueError, match=key):
        load_config(path)


def test_unknown_nested_setting_fails(tmp_path):
    path = write_config(tmp_path, lambda cfg: cfg["quant_factor_analysis"]["combined_score_weights"].update(Quantt=0.3))
    with pytest.raises(ValueError, match="Quantt"):
        load_config(path)


def test_resolved_config_prints_source_and_override(capsys):
    cfg = load_config(ROOT / "config.yaml", "test-data")
    printed = capsys.readouterr().out
    assert str(ROOT / "config.yaml") in printed
    assert "output_dir: test-data" in printed
    assert cfg["quant_factor_analysis"]["combined_score_weights"] == {"Fundamental": 0.7, "Quant": 0.3}


def test_quote_currency_wins_over_statement_currency(monkeypatch):
    monkeypatch.setattr(dc, "get_fx_rates", lambda currencies: {"USD": 1, "JPY": 0.01})
    prices = pd.DataFrame({"ADR": [100.0], "LOCAL": [100.0]})
    info = {"ADR": {"info": {"currency": "USD", "financialCurrency": "JPY"}},
            "LOCAL": {"info": {"currency": "JPY", "financialCurrency": "USD"}}}
    converted = dc.convert_prices_to_usd(prices, info)
    assert converted.iloc[0].to_dict() == {"ADR": 100.0, "LOCAL": 1.0}


def test_yahoo_fx_quote_is_inverted(monkeypatch):
    monkeypatch.setattr(dc.yf, "Ticker", lambda symbol: SimpleNamespace(history=lambda **kwargs: pd.DataFrame({"Close": [150.0]})))
    monkeypatch.setattr(dc.time, "sleep", lambda seconds: None)
    assert dc.get_fx_rates({"JPY"})["JPY"] == pytest.approx(1 / 150)


def test_missing_fx_stops_conversion(monkeypatch):
    monkeypatch.setattr(dc, "get_fx_rates", lambda currencies: {"JPY": np.nan})
    with pytest.raises(ValueError, match="JPY"):
        dc.convert_prices_to_usd(pd.DataFrame({"LOCAL": [100]}), {"LOCAL": {"info": {"currency": "JPY"}}})


def test_collection_uses_configured_price_filename(tmp_path):
    dc.save_data(pd.DataFrame({"A": [1.0]}), {}, str(tmp_path), "custom.csv")
    assert (tmp_path / "custom.csv").is_file()
    assert not (tmp_path / "prices_adj_close_usd.csv").exists()


def test_risk_free_rate_uses_configured_value():
    assert get_risk_free_rate(0.035) == (0.035, "config")
