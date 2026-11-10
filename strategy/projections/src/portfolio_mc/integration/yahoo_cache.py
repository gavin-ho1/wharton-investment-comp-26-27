"""Local cache for Yahoo Finance adjusted closes, usable as a drop-in replacement for
`yfinance.download` so existing scripts (bayes_stein.py, sector_allocation.py) run
unmodified on cached data.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

_REAL = {}


def _safe(t: str) -> str:
    return t.replace("/", "_")


class YahooCache:
    def __init__(self, cache_dir: Path, offline: bool = False):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.dir / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text()) if self.manifest_path.exists() else {}
        self.offline = offline

    def _save_manifest(self):
        self.manifest_path.write_text(json.dumps(self.manifest, indent=1, sort_keys=True))

    def seed_from_wide_csv(self, path: Path, downloaded_at: str, source: str):
        px = pd.read_csv(path, index_col=0, parse_dates=True)
        for t in px.columns:
            f = self.dir / f"{_safe(t)}.csv"
            if not f.exists():
                px[[t]].dropna().rename(columns={t: "Close"}).rename_axis("Date").to_csv(f)
                self.manifest[t] = {"downloaded_at": downloaded_at, "source": source}
        self._save_manifest()

    def _fetch(self, tickers: list[str]):
        if self.offline:
            raise RuntimeError(f"offline cache: no data for {tickers}")
        import yfinance as yf
        real = _REAL.get("download", yf.download)
        raw = real(tickers, start="1990-01-01", auto_adjust=True, progress=False, threads=True)
        close = raw["Close"] if "Close" in raw else raw
        if isinstance(close, pd.Series):
            close = close.to_frame(tickers[0])
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for t in tickers:
            if t in close.columns and close[t].notna().any():
                close[[t]].dropna().rename(columns={t: "Close"}).rename_axis("Date").to_csv(self.dir / f"{_safe(t)}.csv")
                self.manifest[t] = {"downloaded_at": now, "source": "yfinance auto_adjust=True"}
            else:
                self.manifest[t] = {"downloaded_at": now, "source": "yfinance", "failed": True}
        self._save_manifest()

    def close(self, tickers) -> pd.DataFrame:
        tickers = [tickers] if isinstance(tickers, str) else list(tickers)
        missing = [t for t in tickers if not (self.dir / f"{_safe(t)}.csv").exists()
                   and not self.manifest.get(t, {}).get("failed")]
        if missing:
            self._fetch(missing)
        cols = {}
        for t in tickers:
            f = self.dir / f"{_safe(t)}.csv"
            if f.exists():
                cols[t] = pd.read_csv(f, index_col=0, parse_dates=True)["Close"]
        return pd.DataFrame(cols).sort_index()


def install(cache_dir: Path, offline: bool = False) -> YahooCache:
    import yfinance as yf
    cache = YahooCache(cache_dir, offline)
    _REAL.setdefault("download", yf.download)

    def download(tickers, start=None, end=None, period=None, auto_adjust=True, **kw):
        if not auto_adjust:
            raise RuntimeError("yahoo cache serves auto_adjust=True Close prices only")
        df = cache.close(tickers)
        if df.empty:
            return pd.DataFrame()
        if period is not None and start is None:
            n, unit = int(period[:-1]), period[-1]
            off = pd.DateOffset(years=n) if unit == "y" else pd.DateOffset(days=n) if unit == "d" else None
            if off is None:
                raise RuntimeError(f"unsupported period {period}")
            start = df.index.max() - off
        if start is not None:
            df = df.loc[df.index >= pd.Timestamp(start)]
        if end is not None:
            df = df.loc[df.index < pd.Timestamp(end)]
        return pd.concat({"Close": df}, axis=1)

    yf.download = download
    return cache
