from pathlib import Path

import yaml

from shared.allocation import ROOT, load_config


def test_stage_output_paths_match_the_next_stage_inputs():
    sector = load_config(ROOT / 'strategy/sector-allocation/config.yaml', 'sector')
    asset = load_config(ROOT / 'strategy/asset-allocation/config.yaml', 'asset')
    package = ROOT / 'strategy/projections'
    forecast = yaml.safe_load((package / 'configs/current_asset_forecast.yaml').read_text())
    geometry = yaml.safe_load((package / 'configs/current_geometry_forecast.yaml').read_text())
    sector_output = ROOT / sector['output_dir'] / 'sector_budgets/sector_budgets.csv'
    assert (ROOT / asset['sector_budgets_file']).resolve() == sector_output.resolve()
    asset_output = ROOT / asset['output_dir'] / 'holding_weights/weights.csv'
    assert (package / forecast['weights_file']).resolve() == asset_output.resolve()
    assert (package / geometry['base_forecast_config']).resolve() == (package / 'configs/current_asset_forecast.yaml').resolve()
    assert (package / geometry['bates_audit_file']).resolve() == (package / forecast['output_dir'] / 'bates_audit.json').resolve()
