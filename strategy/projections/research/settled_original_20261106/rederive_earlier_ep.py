"""Reconstruct the early EP hypothesis and compare every rounded sector budget."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from portfolio_mc.integration.yahoo_cache import install

config_path = Path(__file__).with_name("early_ep_reconstruction.json")
cfg = json.loads(config_path.read_text())
expected = {"source", "assets", "price_cache", "output", "sector_targets", "overrides"}
if set(cfg) != expected:
    raise ValueError(f"Config keys: missing={expected-set(cfg)}, unknown={set(cfg)-expected}")
required_overrides = {"SUB_SLEEVES", "AI_VIEWS", "AI_CORR_VIEWS", "TAIL_VIEWS", "AI_CONFIDENCE", "USE_IMPLIED_VOL"}
if set(cfg["overrides"]) != required_overrides:
    raise ValueError(f"Override keys: missing={required_overrides-set(cfg['overrides'])}, unknown={set(cfg['overrides'])-required_overrides}")
print("CONFIG SOURCE", config_path, flush=True)
print(json.dumps(cfg, indent=2), flush=True)
install(ROOT / cfg["price_cache"], offline=True)
source = ROOT / cfg["source"]
spec = importlib.util.spec_from_file_location("early_ep", source)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
for key, value in cfg["overrides"].items():
    if not hasattr(m, key):
        raise ValueError(f"Unknown original-script setting: {key}")
    setattr(m, key, value)
m.VIEWS = m.AI_VIEWS + m.AI_CORR_VIEWS + m.TAIL_VIEWS
print("ORIGINAL SOURCE", source, "SHA256", hashlib.sha256(source.read_bytes()).hexdigest(), flush=True)
print("FULL EFFECTIVE ORIGINAL SETTINGS", json.dumps({k: repr(v) for k, v in vars(m).items() if k.isupper()}, sort_keys=True), flush=True)
assets = pd.read_csv(ROOT / cfg["assets"])
assets["sleeve"] = assets.ticker.map(m.SUB_SLEEVES).fillna(assets.sleeve)
raw = m.load_prices(assets)
rf = raw["^IRX"].dropna().iloc[-1] / 100
market = raw[m.MARKET_PROXY].pct_change(fill_method=None)
daily = m.build_sleeves(m.clean_breaks(raw.drop(columns=["^IRX", m.MARKET_PROXY])), assets)
model, info = m.fit_sector_garch(daily, market, rf)
X = m.year1_scenarios(model, list(daily.columns))
p = np.full(len(X), 1 / len(X))
# This reconstruction is explicitly the no-IV hypothesis; never silently ignore IV.
if m.USE_IMPLIED_VOL or m.AI_CONFIDENCE != 1.0:
    raise ValueError("This reconstruction requires USE_IMPLIED_VOL=false and AI_CONFIDENCE=1.0")
q = m.pool_views(X, p, m.AI_VIEWS + m.TAIL_VIEWS, m.AI_CORR_VIEWS, None, "earlier EP")
mu, cov = m.weighted_moments(X, q)
prior_mu, _ = m.weighted_moments(X, p)
w = pd.Series(m.max_sharpe(mu.values, cov.values, rf, m.sleeve_bounds(assets, list(X.columns))), index=X.columns)
target = pd.read_csv(ROOT / cfg["sector_targets"], index_col=0)["target"]
w = w.rename(index={"Multi-Sector ETF": "Broad Equity (ETF)"}).reindex(target.index)
comparison = pd.DataFrame({"target": target, "reconstructed": w, "difference": w-target})
comparison["matches_four_decimal_weight"] = np.isclose(w.round(4), target, atol=1e-12, rtol=0)
if w.isna().any() or not comparison.matches_four_decimal_weight.all():
    raise AssertionError(comparison.to_string())
out = ROOT / cfg["output"]
out.mkdir(parents=True, exist_ok=True)
comparison.to_csv(out / "sector_comparison.csv")
pd.DataFrame({"prior_mean": prior_mu, "posterior_mean": mu, "historical_daily_mean_x252": daily.mean()*m.TRADING_DAYS}).to_csv(out / "mean_comparison.csv")
m.view_report(X, p, q, m.VIEWS).to_csv(out / "view_check.csv")
info.to_csv(out / "garch_fits.csv")
print(comparison.to_string(), flush=True)
print("VERIFIED: all 11 sector weights match at four decimal places (0.01 percentage point).", flush=True)
