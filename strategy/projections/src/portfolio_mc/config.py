"""Validate required YAML settings, reject unknown keys and print resolved values."""
from __future__ import annotations

import hashlib
import math
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


# schema types
@dataclass(frozen=True)
class Nullable:
    inner: Any


@dataclass(frozen=True)
class Choice:
    options: tuple


@dataclass(frozen=True)
class ListOf:
    inner: Any


@dataclass(frozen=True)
class AnyDict:
    """A free-form mapping whose contents are validated elsewhere (model params)."""


@dataclass(frozen=True)
class Num:
    lo: float | None = None
    hi: float | None = None


@dataclass(frozen=True)
class Int:
    lo: int | None = None
    hi: int | None = None


def _check(value, spec, path: str):
    if isinstance(spec, Nullable):
        return None if value is None else _check(value, spec.inner, path)
    if value is None:
        raise ConfigError(f"config key '{path}' is null but a value is required")
    if isinstance(spec, dict):
        if not isinstance(value, dict):
            raise ConfigError(f"config key '{path}' must be a mapping, got {type(value).__name__}")
        missing = [k for k in spec if k not in value]
        unknown = [k for k in value if k not in spec]
        if missing:
            raise ConfigError(f"missing config key(s) under '{path or '<root>'}': "
                              + ", ".join(f"'{path + '.' if path else ''}{k}'" for k in missing))
        if unknown:
            raise ConfigError(f"unknown config key(s) under '{path or '<root>'}': "
                              + ", ".join(f"'{path + '.' if path else ''}{k}'" for k in unknown)
                              + " (typo or leftover? unknown keys are rejected)")
        return {k: _check(value[k], spec[k], f"{path}.{k}" if path else k) for k in spec}
    if isinstance(spec, ListOf):
        if not isinstance(value, list):
            raise ConfigError(f"config key '{path}' must be a list")
        return [_check(v, spec.inner, f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(spec, Choice):
        if value not in spec.options:
            raise ConfigError(f"config key '{path}' = {value!r}; allowed: {list(spec.options)}")
        return value
    if isinstance(spec, AnyDict):
        if not isinstance(value, dict):
            raise ConfigError(f"config key '{path}' must be a mapping")
        return value
    if isinstance(spec, Num) or spec is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"config key '{path}' must be a number, got {value!r}")
        value = float(value)
        if not math.isfinite(value):
            raise ConfigError(f"config key '{path}' must be finite, got {value!r}")
        if isinstance(spec, Num):
            if spec.lo is not None and value < spec.lo:
                raise ConfigError(f"config key '{path}' = {value} is below the minimum {spec.lo}")
            if spec.hi is not None and value > spec.hi:
                raise ConfigError(f"config key '{path}' = {value} is above the maximum {spec.hi}")
        return value
    if isinstance(spec, Int) or spec is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"config key '{path}' must be an integer, got {value!r}")
        if isinstance(spec, Int):
            if spec.lo is not None and value < spec.lo:
                raise ConfigError(f"config key '{path}' = {value} is below the minimum {spec.lo}")
            if spec.hi is not None and value > spec.hi:
                raise ConfigError(f"config key '{path}' = {value} is above the maximum {spec.hi}")
        return value
    if spec is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"config key '{path}' must be true/false, got {value!r}")
        return value
    if spec is str:
        if not isinstance(value, str):
            raise ConfigError(f"config key '{path}' must be a string, got {value!r}")
        return value
    raise TypeError(f"bad schema spec at {path}: {spec!r}")


def validate_params(params: dict, schema: dict, where: str) -> dict:
    """Validate a model's parameter block against the model class's PARAM_SCHEMA."""
    return _check(params, schema, where)


# the schema
POLICIES = ("buy_and_hold", "monthly", "quarterly", "annual")
MODES = ("common_expected_returns", "model_own_drift")

SCHEMA = {
    "run": {
        "name": str,
        "output_dir": str,
        "random_seed": Int(0),
        "synthetic_data": bool,
    },
    "data": {
        "assets": {
            "file": str,
            "kind": Choice(("prices", "simple_returns")),
            "frequency": Choice(("daily", "monthly")),
            "date_column": str,
        },
        "factors": {
            "file": str,
            "kind": Choice(("prices", "simple_returns")),
            "frequency": Choice(("daily", "monthly")),
            "units": Choice(("decimal", "percent")),
            "date_column": str,
            "columns": ListOf(str),
            "market_factor": str,
            "add_to_market": Nullable(str),
            "monthly_file": Nullable(str),
        },
        "min_trading_days_per_month": Int(1),
        "bad_print_threshold": Num(0.05),
        "bad_print_policy": Choice(("error", "mask")),
        "asset_history_start_overrides": AnyDict(),
    },
    "estimation": {
        "asof_month": Nullable(str),
        "factor_history_start": Nullable(str),
        "asset_history_start": Nullable(str),
        "min_asset_months": Int(12),
        "min_common_months": Int(12),
    },
    "portfolio": {
        "retain_zero_weight_assets": bool,
        "allowed_universe_file": Nullable(str),
        "minimum_material_holdings": Int(0),
        "material_weight": Num(0,1),
        "max_deletions": Int(0),
        "max_position_weight": Num(0,1),
        "weights_file": Nullable(str),
        "holdings_file": Nullable(str),
        "sector_file": Nullable(str),
        "cash_ticker": str,
        "cash_annual_return": Num(-0.5, 0.5),
        "weight_sum_tolerance": Num(0.0, 0.01),
        "sector_targets_file": Nullable(str),
        "sector_target_tolerance": Num(0.0, 1.0),
    },
    "expected_returns": {
        "source": Choice(("bayes_stein", "file")),
        "file": Nullable(str),
        "file_ticker_column": Nullable(str),
        "file_return_column": Nullable(str),
        "annual_convention": Choice(("compound_simple", "linear_simple")),
        "bayes_stein_covariance": Choice(("sample", "ledoit_wolf")),
        "uncertainty_effective_months": Nullable(Int(2)),
    },
    "simulation": {
        "n_paths": Int(100),
        "batch_size": Int(100),
        "horizon_months": Int(1),
        "initial_wealth": Num(0.0),
        "contributions": ListOf({"month": Int(0), "amount": float}),
        "target_wealth": Num(0.0),
        "days_per_month": Int(1),
        "start_state": Choice(("current", "stationary")),
        "drift_reconciliation": Choice(("lognormal_moment", "arithmetic")),
        "drift_calibration_paths": Int(1000),
        "drift_calibration_months": Int(1),
        "burn_in_months": Int(0),
        "comparison_modes": ListOf(Choice(MODES)),
        "percentiles": ListOf(Num(0.0, 100.0)),
        "drawdown_thresholds": ListOf(Num(0.0, 1.0)),
        "expected_shortfall_alpha": Num(0.0, 0.5),
        "n_example_paths": Int(0),
    },
    "accounting": {
        "rebalancing_policies": ListOf(Choice(POLICIES)),
        "primary_policy": Choice(POLICIES),
        "transaction_cost_bps": Num(0.0, 1000.0),
        "annual_fee": Num(0.0, 0.2),
        "contribution_allocation": Choice(("target_weights", "current_weights")),
        "charge_initial_purchase_cost": bool,
    },
    "tails": {
        "max_shock_sd": Num(3.0, 1000.0),
    },
    "factor_model": {
        "residual_dist": Choice(("student_t", "gaussian")),
        "residual_nu": Nullable(Num(2.05, 1000.0)),
        "residual_covariance": Choice(("diagonal", "ledoit_wolf")),
        "nu_bounds": ListOf(Num(2.01, 1000.0)),
    },
    "primary_model": str,
    "models": ListOf({"name": str, "type": str, "enabled": bool, "params": AnyDict()}),
    "backtest": {
        "targets": ListOf(Choice(("portfolio", "market_factor"))),
        "portfolio_start_month": Nullable(str),
        "min_portfolio_weight_coverage": Num(0.0, 1.0),
        "models": ListOf(str),
        "min_train_months": Int(12),
        "window": Choice(("expanding", "rolling")),
        "rolling_months": Nullable(Int(12)),
        "refit_every_months": Int(1),
        "step_months": Int(1),
        "horizons_months": ListOf(Int(1)),
        "n_draws": Int(100),
        "var_levels": ListOf(Num(0.5, 0.9999)),
        "interval_levels": ListOf(Num(0.01, 0.999)),
        "drift_mode": Choice(MODES),
    },
    "uncertainty": {
        "workers": Int(1),
        "models": ListOf(str),
        "n_outer": Int(2),
        "n_inner_paths": Int(100),
        "layers": ListOf(Choice(("expected_returns", "model_parameters"))),
        "bootstrap_mean_block_months": Num(1.0),
    },
    "sensitivity": {
        "n_paths": Int(100),
        "expected_return_shifts_annual": ListOf(Num(-0.5, 0.5)),
        "return_shift_models": ListOf(str),
        "nu_grid": ListOf(Num(2.05, 1000.0)),
        "estimation_windows_years": ListOf(Int(1)),
        "stress_entry_prob_grid": ListOf(Num(0.0, 1.0)),
        "stress_persistence_grid": ListOf(Num(0.0, 0.9999)),
        "truncation_grid": ListOf(Num(3.0, 1000.0)),
        "bootstrap_block_grid": ListOf(Num(1.0)),
        "bootstrap_model": Nullable(str),
        "rebalancing_models": ListOf(str),
    },
    "report": {
        "figure_dpi": Int(50, 400),
    },
    "optimizer": {
        "enabled": bool,
        "objective": Choice(("max_sharpe", "min_variance", "mean_variance")),
        "risk_aversion": Num(0.0),
        "max_weight": Num(0.0, 1.0),
        "sector_bounds_file": Nullable(str),
        "output_weights_file": str,
    },
}


class Cfg:
    """Read-only attribute view of a validated config mapping. Missing attributes raise."""

    def __init__(self, data: dict, path: str = ""):
        object.__setattr__(self, "_d", data)
        object.__setattr__(self, "_p", path)

    def __getattr__(self, k):
        d = object.__getattribute__(self, "_d")
        if k not in d:
            raise AttributeError(f"config has no key '{object.__getattribute__(self, '_p')}{k}'")
        v = d[k]
        return Cfg(v, f"{object.__getattribute__(self, '_p')}{k}.") if isinstance(v, dict) else v

    def __setattr__(self, k, v):
        raise AttributeError("config is read-only")

    def __getitem__(self, k):
        return self.__getattr__(k)

    def to_dict(self) -> dict:
        return json.loads(json.dumps(object.__getattribute__(self, "_d")))


@dataclass
class LoadedConfig:
    cfg: Cfg
    path: Path
    raw: dict
    base_dir: Path

    def resolve(self, p: str | None) -> Path | None:
        """Paths in the config are relative to the project root (the config's parent's parent
        when the config lives in configs/, otherwise the config's own directory)."""
        if p is None:
            return None
        q = Path(p)
        return q if q.is_absolute() else (self.base_dir / q)

    def fingerprint(self, sections: list[str] | None = None) -> str:
        d = self.raw if sections is None else {s: self.raw[s] for s in sections}
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def model_spec(self, name: str) -> dict:
        for m in self.raw["models"]:
            if m["name"] == name:
                return m
        raise ConfigError(f"model '{name}' is referenced but not defined under 'models'")


def _semantic_checks(c: dict) -> None:
    names = [m["name"] for m in c["models"]]
    if len(set(names)) != len(names):
        raise ConfigError(f"duplicate model names: {names}")
    if c["primary_model"] not in names:
        raise ConfigError(f"primary_model '{c['primary_model']}' is not defined under models")
    enabled = {m["name"] for m in c["models"] if m["enabled"]}
    if c["primary_model"] not in enabled:
        raise ConfigError("primary_model must be enabled")
    for section in ("backtest", "uncertainty"):
        for n in c[section]["models"]:
            if n not in enabled:
                raise ConfigError(f"{section}.models lists '{n}', which is not an enabled model")
    for n in c["sensitivity"]["return_shift_models"] + c["sensitivity"]["rebalancing_models"]:
        if n not in enabled:
            raise ConfigError(f"sensitivity lists '{n}', which is not an enabled model")
    bm = c["sensitivity"]["bootstrap_model"]
    if bm is not None and bm not in enabled:
        raise ConfigError(f"sensitivity.bootstrap_model '{bm}' is not an enabled model")
    a = c["accounting"]
    if a["primary_policy"] not in a["rebalancing_policies"]:
        raise ConfigError("accounting.primary_policy must be one of accounting.rebalancing_policies")
    s = c["simulation"]
    if s["batch_size"] > s["n_paths"]:
        raise ConfigError("simulation.batch_size cannot exceed simulation.n_paths")
    for cf in s["contributions"]:
        if cf["month"] > s["horizon_months"]:
            raise ConfigError(f"contribution at month {cf['month']} is beyond the horizon")
    if not s["comparison_modes"]:
        raise ConfigError("simulation.comparison_modes must list at least one mode")
    p = c["portfolio"]
    if (p["weights_file"] is None) == (p["holdings_file"] is None):
        raise ConfigError("set exactly one of portfolio.weights_file / portfolio.holdings_file")
    if p["minimum_material_holdings"] * p["material_weight"] > 1 + p["weight_sum_tolerance"]:
        raise ConfigError("portfolio.minimum_material_holdings * material_weight exceeds 100%; infeasible")
    e = c["expected_returns"]
    if e["source"] == "file":
        for k in ("file", "file_ticker_column", "file_return_column"):
            if e[k] is None:
                raise ConfigError(f"expected_returns.source is 'file' so expected_returns.{k} is required")
    fm = c["factor_model"]
    if len(fm["nu_bounds"]) != 2 or fm["nu_bounds"][0] >= fm["nu_bounds"][1]:
        raise ConfigError("factor_model.nu_bounds must be [low, high] with low < high")
    if c["backtest"]["window"] == "rolling" and c["backtest"]["rolling_months"] is None:
        raise ConfigError("backtest.window is 'rolling' so backtest.rolling_months is required")
    if c["data"]["factors"]["market_factor"] not in c["data"]["factors"]["columns"]:
        raise ConfigError("data.factors.market_factor must be one of data.factors.columns")


def _apply_override(raw: dict, dotted: str, value) -> None:
    """Set an EXISTING key (overrides cannot add keys - that would bypass validation)."""
    parts = dotted.split(".")
    node = raw
    for p in parts[:-1]:
        if isinstance(node, list):
            node = next(m for m in node if m.get("name") == p)
        elif p not in node:
            raise ConfigError(f"override '{dotted}': '{p}' is not a config key")
        else:
            node = node[p]
    if parts[-1] not in node:
        raise ConfigError(f"override '{dotted}': '{parts[-1]}' is not a config key")
    node[parts[-1]] = value


def load_config(path: str | Path, overrides: dict | None = None) -> LoadedConfig:
    """Load and validate. ``overrides`` ({'simulation.n_paths': 1000, 'models.gaussian.enabled':
    false}) replace existing keys only; they are applied before validation and are printed as
    part of the resolved config, so they are as visible as the file itself."""
    path = Path(path).resolve()
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    with open(path) as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} does not contain a YAML mapping")
    for k, v in (overrides or {}).items():
        _apply_override(raw, k, v)
    checked = _check(raw, SCHEMA, "")
    _semantic_checks(checked)
    # Model parameter blocks: validated against each model class's own schema.
    from portfolio_mc.models.registry import MODEL_TYPES
    for m in checked["models"]:
        if m["type"] not in MODEL_TYPES:
            raise ConfigError(f"model '{m['name']}' has unknown type '{m['type']}'; "
                              f"known: {sorted(MODEL_TYPES)}")
        m["params"] = validate_params(m["params"], MODEL_TYPES[m["type"]].PARAM_SCHEMA,
                                      f"models[{m['name']}].params")
    base = path.parent.parent if path.parent.name == "configs" else path.parent
    lc = LoadedConfig(Cfg(checked), path, checked, base)
    lc.overrides = dict(overrides or {})
    return lc


def print_config(lc: LoadedConfig, command: str) -> None:
    bar = "=" * 88
    print(bar)
    print(f"portfolio_mc {command}")
    print(f"config file : {lc.path}")
    print(f"project root: {lc.base_dir}")
    print(f"fingerprint : {lc.fingerprint()}")
    if getattr(lc, "overrides", None):
        print(f"overrides   : {lc.overrides}  (applied on top of the file, shown below)")
    if lc.raw["run"]["synthetic_data"]:
        print("*** SYNTHETIC DATA RUN: results describe a simulated market, NOT real performance ***")
    print("-" * 88)
    print("fully resolved configuration:")
    print(yaml.safe_dump(lc.raw, sort_keys=False, default_flow_style=None, width=100).rstrip())
    print(bar, flush=True)
