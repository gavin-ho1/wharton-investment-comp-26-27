"""Model type registry: config ``type`` string -> class."""
from __future__ import annotations

from portfolio_mc.models.bates import BatesModel
from portfolio_mc.models.block_bootstrap import BlockBootstrapModel
from portfolio_mc.models.dcc_garch_t import DCCGarchTModel, GarchTModel
from portfolio_mc.models.gaussian import GaussianModel
from portfolio_mc.models.ms_garch_t import MSGarchTModel
from portfolio_mc.models.regime_switching_t import RegimeSwitchingTFactorModel

MODEL_TYPES = {
    "regime_switching_t": RegimeSwitchingTFactorModel,
    "ms_garch_t": MSGarchTModel,
    "dcc_garch_t": DCCGarchTModel,
    "garch_t": GarchTModel,
    "bates": BatesModel,
    "block_bootstrap": BlockBootstrapModel,
    "gaussian": GaussianModel,
}


def build_model(lc, name: str):
    from portfolio_mc.models.base import CommonSettings
    spec = lc.model_spec(name)
    if not spec["enabled"]:
        raise ValueError(f"model '{name}' is disabled in the config")
    m = MODEL_TYPES[spec["type"]](name, spec["params"], CommonSettings.from_config(lc.cfg))
    m._resolve = lambda p: str(lc.resolve(p))
    m.model_type = spec["type"]
    return m


def enabled_models(lc) -> list[str]:
    return [m["name"] for m in lc.raw["models"] if m["enabled"]]
