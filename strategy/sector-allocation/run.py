"""Stage 1: sector budgets by Entropy Pooling."""
from __future__ import annotations

from pathlib import Path
import sys
import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.allocation import (ROOT, describe_prices, install_offline_yfinance, load_config, load_script,
                    price_dir, resolve_date, sha256)


def main(config_path):
    cfg = load_config(config_path, "sector")
    sc = cfg["sector_budgets"]
    directory = price_dir(cfg)
    describe_prices(directory)
    last = resolve_date(sc["last_price_date"])
    install_offline_yfinance(directory, last)

    m = load_script(ROOT / sc["script"], "sector_allocation")
    m.START = sc["start_date"]
    m.END = (last + dt.timedelta(days=1)).isoformat()      # the script's END is exclusive
    for key, value in sc["overrides"].items():
        if not hasattr(m, key):
            raise ValueError(f"unknown original-script setting: {key}")
        setattr(m, key, value)
    m.VIEWS = m.AI_VIEWS + m.AI_CORR_VIEWS + m.TAIL_VIEWS
    if m.USE_IMPLIED_VOL:
        raise ValueError("USE_IMPLIED_VOL needs live option quotes; it cannot run from stored prices")
    print(f"script settings: START={m.START} END={m.END} (exclusive) VIEWS={m.VIEWS} "
          f"AI_CONFIDENCE={m.AI_CONFIDENCE}", flush=True)

    assets = pd.read_csv(ROOT / sc["assets_file"])
    assets["sleeve"] = assets.ticker.map(m.SUB_SLEEVES).fillna(assets.sleeve)
    raw = m.load_prices(assets)
    rf = raw["^IRX"].dropna().iloc[-1] / 100
    market = raw[m.MARKET_PROXY].pct_change(fill_method=None)
    daily = m.build_sleeves(m.clean_breaks(raw.drop(columns=["^IRX", m.MARKET_PROXY])), assets)
    model, info = m.fit_sector_garch(daily, market, rf)
    X = m.year1_scenarios(model, list(daily.columns))
    p = np.full(len(X), 1 / len(X))
    views = m.AI_VIEWS + m.TAIL_VIEWS
    if m.AI_CONFIDENCE == 1.0:
        q = m.pool_views(X, p, views, m.AI_CORR_VIEWS, None, "sector budgets")
    else:
        raise ValueError("this runner implements AI_CONFIDENCE = 1.0 only (the submitted setting)")
    mu, cov = m.weighted_moments(X, q)
    prior_mu, _ = m.weighted_moments(X, p)
    w = pd.Series(m.max_sharpe(mu.values, cov.values, rf, m.sleeve_bounds(assets, list(X.columns))),
                  index=X.columns).rename(index={m.MARKET: "Broad Equity (ETF)"})

    submitted = pd.read_csv(ROOT / sc["submitted_targets_file"], index_col=0)["target"]
    if set(w.index) != set(submitted.index):
        raise ValueError(f"sleeves differ from the submitted budgets: {sorted(set(w.index) ^ set(submitted.index))}")
    w = w.reindex(submitted.index)
    comparison = pd.DataFrame({"submitted": submitted, "reproduced": w, "difference": w - submitted})
    comparison["matches_at_4_decimals"] = np.isclose(w.round(4), submitted, atol=1e-12, rtol=0)

    out = ROOT / cfg["output_dir"] / "sector_budgets"
    out.mkdir(parents=True, exist_ok=True)
    w.rename("weight").rename_axis("sector").to_csv(out / "sector_budgets.csv")
    comparison.rename_axis("sector").to_csv(out / "comparison_to_submitted.csv")
    pd.DataFrame({"prior_mean": prior_mu, "posterior_mean": mu,
                  "historical_daily_mean_x252": daily.mean() * m.TRADING_DAYS}).to_csv(out / "mean_comparison.csv")
    m.view_report(X, p, q, m.VIEWS).to_csv(out / "view_check.csv")
    info.to_csv(out / "garch_fits.csv")
    (out / "run_info.json").write_text(json.dumps({
        "config": str(config_path), "price_mode": cfg["prices"]["mode"],
        "price_dir": str(directory.relative_to(ROOT)), "start_date": m.START,
        "last_price_date": last.isoformat(), "script_sha256": sha256(ROOT / sc["script"]),
        "all_match_submitted_at_4_decimals": bool(comparison.matches_at_4_decimals.all()),
        "max_abs_difference": float(comparison.difference.abs().max())}, indent=2))

    print(comparison.to_string(), flush=True)
    if comparison.matches_at_4_decimals.all():
        print("MATCH: all sector budgets equal the submitted budgets at 4 decimals (0.01 pp).")
    else:
        print("DIFFERENT: some sector budgets differ from the submitted budgets at 4 decimals.")
    print(f"outputs: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
