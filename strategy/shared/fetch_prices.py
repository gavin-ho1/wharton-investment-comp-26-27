"""Download fresh Yahoo Finance prices for the allocation stage (prices.mode: download)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.allocation import ROOT, load_config, resolve_date

sys.path.insert(0, str(Path(__file__).parent))


def required_tickers(cfg) -> list[str]:
    import types
    real = sys.modules.get("yfinance")
    sys.modules["yfinance"] = types.ModuleType("yfinance")
    try:
        from shared.allocation import load_script
        ep = load_script(ROOT / cfg["sector_budgets"]["script"], "sector_allocation_tickers")
        bs = load_script(ROOT / cfg["holding_weights"]["script"], "bayes_stein_tickers")
    finally:
        if real is not None:
            sys.modules["yfinance"] = real
        else:
            del sys.modules["yfinance"]
    assets = pd.read_csv(ROOT / cfg["sector_budgets"]["assets_file"])
    names = list(assets.yf_ticker) + ["^IRX", ep.MARKET_PROXY] + bs.ETF_TICKERS + bs.STOCK_TICKERS + [bs.BENCHMARK]
    return list(dict.fromkeys(names))


def main(sector_config, asset_config):
    sector = load_config(sector_config, "sector")
    asset = load_config(asset_config, "asset")
    if sector["prices"] != asset["prices"]:
        raise ValueError("Both allocation stages must specify the same price download settings")
    cfg = {"prices": sector["prices"], "sector_budgets": sector["sector_budgets"],
           "holding_weights": asset["holding_weights"]}
    if cfg["prices"]["mode"] != "download":
        raise ValueError("prices.mode is 'cache'; set it to 'download' to fetch fresh prices")
    import yfinance as yf
    start = resolve_date(cfg["prices"]["download_start_date"])
    last = max(resolve_date(cfg[s]["last_price_date"]) for s in ("sector_budgets", "holding_weights"))
    end = last + dt.timedelta(days=1)                      # Yahoo's end date is exclusive
    out = ROOT / cfg["prices"]["download_dir"]
    out.mkdir(parents=True, exist_ok=True)
    tickers = required_tickers(cfg)
    print(f"downloading {len(tickers)} tickers, {start} to {last} (inclusive) into {out.relative_to(ROOT)}", flush=True)

    manifest, failed = {}, []
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    for t in tickers:
        raw = yf.download(t, start=start.isoformat(), end=end.isoformat(), auto_adjust=True,
                          progress=False, threads=False)
        close = raw["Close"] if "Close" in raw else raw
        if isinstance(close, pd.DataFrame):
            close = close[t] if t in close.columns else close.iloc[:, 0]
        close = close.dropna()
        if close.empty:
            failed.append(t)
            continue
        close.rename("Close").rename_axis("Date").to_frame().to_csv(out / f"{t.replace('/', '_')}.csv")
        manifest[t] = {"downloaded_at": now, "source": "yfinance auto_adjust=True",
                       "requested_start": start.isoformat(), "requested_last_date": last.isoformat(),
                       "first_date": close.index[0].date().isoformat(),
                       "last_date": close.index[-1].date().isoformat()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    if failed:
        raise RuntimeError(f"Yahoo returned no data for: {', '.join(failed)}")
    short = [t for t, v in manifest.items() if v["last_date"] != last.isoformat()]
    if short:
        print(f"note: last available date differs from {last} for: {', '.join(short)} "
              "(holiday, weekend or delisting)", flush=True)
    print(f"done: {len(manifest)} tickers written", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sector-config", required=True)
    ap.add_argument("--asset-config", required=True)
    args = ap.parse_args()
    main(args.sector_config, args.asset_config)
