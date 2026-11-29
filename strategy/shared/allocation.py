"""Shared helpers for the allocation stage: strict config loading, date resolution and
a price source that never reaches the network unless prices.mode is 'download'."""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]

FIELDS = {
    "prices": {"mode": str, "cache_dir": str, "download_dir": str, "download_start_date": str},
    "output_dir": str,
    "sector_budgets": {"script": str, "assets_file": str, "start_date": str, "last_price_date": str,
                       "submitted_targets_file": str,
                       "overrides": {"SUB_SLEEVES": dict, "AI_VIEWS": list, "AI_CORR_VIEWS": list,
                                     "TAIL_VIEWS": list, "AI_CONFIDENCE": float,
                                     "USE_IMPLIED_VOL": bool}},
    "holding_weights": {"script": str, "last_price_date": str, "budget_rounding_decimals": int,
                        "submitted_outputs_dir": str},
}


SCHEMAS = {
    "sector": {"prices": FIELDS["prices"], "output_dir": str,
               "sector_budgets": FIELDS["sector_budgets"]},
    "asset": {"prices": FIELDS["prices"], "output_dir": str,
              "sector_budgets_file": str, "holding_weights": FIELDS["holding_weights"]},
}
STAGES = {"sector": ("sector_budgets",), "asset": ("holding_weights",)}


def _check(node, schema, where):
    if not isinstance(node, dict):
        raise ValueError(f"config {where or 'root'}: expected a mapping")
    missing, unknown = set(schema) - set(node), set(node) - set(schema)
    if missing or unknown:
        raise ValueError(f"config {where or 'root'}: missing keys {sorted(missing)}, "
                         f"unknown keys {sorted(unknown)}")
    for key, kind in schema.items():
        val, path = node[key], f"{where}.{key}" if where else key
        if isinstance(kind, dict):
            _check(val, kind, path)
        elif kind is str and isinstance(val, dt.date):
            node[key] = val.isoformat()             # YAML parses bare dates; keep them as text
        elif kind is float and isinstance(val, int) and not isinstance(val, bool):
            node[key] = float(val)
        elif not isinstance(val, kind) or (kind is int and isinstance(val, bool)):
            raise ValueError(f"config {path}: expected {kind.__name__}, got {val!r}")


def load_config(path, stage) -> dict:
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    if stage not in SCHEMAS:
        raise ValueError(f"Unknown allocation stage: {stage}")
    _check(cfg, SCHEMAS[stage], "")
    if cfg["prices"]["mode"] not in ("cache", "download"):
        raise ValueError("config prices.mode: must be 'cache' or 'download'")
    for group in STAGES[stage]:
        raw = cfg[group]["last_price_date"]
        if raw == "now" and cfg["prices"]["mode"] != "download":
            raise ValueError(f"config {group}.last_price_date: 'now' requires prices.mode: download "
                             "(the committed cache is a fixed snapshot)")
        resolve_date(raw)
    if stage == "sector":
        resolve_date(cfg["sector_budgets"]["start_date"])
    resolve_date(cfg["prices"]["download_start_date"])
    print(f"allocation config: {path}", flush=True)
    print("fully resolved config:\n" + yaml.safe_dump(cfg, sort_keys=False), flush=True)
    for group in STAGES[stage]:
        print(f"{group}: last price date resolves to {resolve_date(cfg[group]['last_price_date'])}",
              flush=True)
    return cfg


def resolve_date(value: str) -> dt.date:
    if value == "now":
        return dt.date.today()
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"date {value!r}: expected YYYY-MM-DD or 'now'") from None


def price_dir(cfg) -> Path:
    p = cfg["prices"]
    d = ROOT / (p["cache_dir"] if p["mode"] == "cache" else p["download_dir"])
    if not (d / "manifest.json").exists():
        hint = " (run shared/fetch_prices.py first)" if p["mode"] == "download" else ""
        raise FileNotFoundError(f"price directory {d} has no manifest.json{hint}")
    return d


def describe_prices(directory: Path):
    manifest = json.loads((directory / "manifest.json").read_text())
    vintages = sorted({v.get("downloaded_at", "?") for v in manifest.values()})
    print(f"prices: {directory.relative_to(ROOT)} | {len(manifest)} tickers | "
          f"downloaded at {', '.join(vintages)}", flush=True)


def read_close(directory: Path, tickers, last_date: dt.date) -> pd.DataFrame:
    """Adjusted closes up to and including last_date. A missing ticker is an error."""
    cols = {}
    for t in tickers:
        f = directory / f"{t.replace('/', '_')}.csv"
        if not f.exists():
            raise FileNotFoundError(f"no price file for {t} in {directory}")
        s = pd.read_csv(f, index_col=0, parse_dates=True)["Close"]
        cols[t] = s.loc[:pd.Timestamp(last_date)]
    return pd.DataFrame(cols).sort_index().dropna(how="all")


def install_offline_yfinance(directory: Path, last_date: dt.date):
    """Replace yfinance with a stand-in that serves adjusted closes from `directory`,
    capped at last_date. start/end follow Yahoo's convention (end exclusive); period is
    measured back from last_date, as Yahoo measures it back from the download day.
    """
    fake = types.ModuleType("yfinance")

    def download(tickers, start=None, end=None, period=None, auto_adjust=True, **_):
        if not auto_adjust:
            raise RuntimeError("only auto_adjust=True adjusted closes are available offline")
        tickers = [tickers] if isinstance(tickers, str) else list(tickers)
        df = read_close(directory, tickers, last_date)
        if period is not None and start is None:
            n, unit = int(period[:-1]), period[-1]
            if unit != "y":
                raise RuntimeError(f"unsupported period {period}")
            start = pd.Timestamp(last_date) - pd.DateOffset(years=n)
        if start is not None:
            df = df.loc[df.index >= pd.Timestamp(start)]
        if end is not None:
            df = df.loc[df.index < pd.Timestamp(end)]
        return pd.concat({"Close": df}, axis=1)

    def refuse(*args, **kwargs):
        raise RuntimeError(f"network access attempted during an offline run: {args} {kwargs}")
    fake.download = download
    fake.Ticker = refuse
    sys.modules["yfinance"] = fake


def load_script(path: Path, name: str):
    sys.path.insert(0, str(Path(path).resolve().parent))
    print(f"original script: {path.relative_to(ROOT)} sha256 {sha256(path)}", flush=True)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
