from pathlib import Path

import pytest
import yaml

from shared.allocation import ROOT, load_config, resolve_date


@pytest.fixture(params=['sector', 'asset'])
def stage(request):
    return request.param


def configuration(stage):
    folder = {'sector': 'strategy/sector-allocation', 'asset': 'strategy/asset-allocation'}[stage]
    return ROOT / folder / 'config.yaml'


def write(tmp_path, cfg):
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_stage_config_loads(stage):
    cfg = load_config(configuration(stage), stage)
    assert cfg['prices']['mode'] == 'cache'
    assert ('holding_weights' in cfg) == (stage == 'asset')
    assert ('sector_budgets' in cfg) == (stage == 'sector')


def test_missing_key_fails(stage, tmp_path):
    cfg = yaml.safe_load(configuration(stage).read_text())
    group = {'sector': 'sector_budgets', 'asset': 'holding_weights'}[stage]
    del cfg[group]['last_price_date']
    with pytest.raises(ValueError, match="missing keys \\['last_price_date'\\]"):
        load_config(write(tmp_path, cfg), stage)


def test_unknown_key_fails(stage, tmp_path):
    cfg = yaml.safe_load(configuration(stage).read_text())
    cfg['prices']['end_date'] = '2026-11-05'
    with pytest.raises(ValueError, match="unknown keys \\['end_date'\\]"):
        load_config(write(tmp_path, cfg), stage)


def test_now_requires_download(stage, tmp_path):
    cfg = yaml.safe_load(configuration(stage).read_text())
    group = {'sector': 'sector_budgets', 'asset': 'holding_weights'}[stage]
    cfg[group]['last_price_date'] = 'now'
    with pytest.raises(ValueError, match='requires prices.mode: download'):
        load_config(write(tmp_path, cfg), stage)
    cfg['prices']['mode'] = 'download'
    load_config(write(tmp_path, cfg), stage)


def test_asset_budget_path_required(tmp_path):
    cfg = yaml.safe_load(configuration('asset').read_text())
    del cfg['sector_budgets_file']
    with pytest.raises(ValueError, match='sector_budgets_file'):
        load_config(write(tmp_path, cfg), 'asset')


def test_bad_date_fails():
    with pytest.raises(ValueError, match="expected YYYY-MM-DD or 'now'"):
        resolve_date('11/05/2026')
