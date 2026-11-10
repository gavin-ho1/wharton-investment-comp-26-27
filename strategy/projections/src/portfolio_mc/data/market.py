"""Historical market data: loading, frequency conversion and the MarketData container."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd


class DataError(ValueError):
    pass


def read_table(path: Path, date_column: str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise DataError(f"data file not found: {path}")
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        if date_column in df.columns:
            df = df.set_index(date_column)
    else:
        df = pd.read_csv(path)
        if date_column not in df.columns:
            raise DataError(f"{path}: date column '{date_column}' not found; columns: {list(df.columns)[:8]}...")
        df = df.set_index(date_column)
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    if df.index.has_duplicates:
        d = df.index[df.index.duplicated()].unique()[:5]
        raise DataError(f"{path}: duplicated dates, e.g. {list(d)}")
    df = df.sort_index()
    bad = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        raise DataError(f"{path}: non-numeric columns {bad}")
    return df.astype(float)


def prices_to_daily_returns(px: pd.DataFrame) -> pd.DataFrame:
    if (px <= 0).any().any():
        bad = px.columns[(px <= 0).any()].tolist()
        raise DataError(f"non-positive prices in {bad}; total-return prices must be > 0")
    return px / px.shift(1) - 1.0


def prices_to_monthly_returns(px: pd.DataFrame) -> pd.DataFrame:
    """Month-end-to-month-end simple returns from the last *available* price in each month."""
    me = px.groupby(px.index.to_period("M")).last()
    # A month with no observation at all must stay missing: groupby.last skips NaN, so check.
    has_obs = px.notna().groupby(px.index.to_period("M")).any()
    me = me.where(has_obs)
    return me / me.shift(1) - 1.0


def daily_returns_to_monthly(r: pd.DataFrame, min_days: int) -> pd.DataFrame:
    """Compound daily simple returns within each month; a month with any missing day (after the
    series has started) or fewer than ``min_days`` observations is missing."""
    g = r.groupby(r.index.to_period("M"))
    n_obs = g.count()
    n_days = g.size()
    out = np.exp(np.log1p(r).groupby(r.index.to_period("M")).sum(min_count=1)) - 1.0
    complete = n_obs.eq(n_days, axis=0) & (n_obs >= min_days)
    return out.where(complete)


@dataclass
class MarketData:
    """Synchronized historical data used by every model."""
    asset_monthly: pd.DataFrame
    factor_monthly: pd.DataFrame
    asset_daily: pd.DataFrame | None
    factor_daily: pd.DataFrame | None
    market_factor: str
    notes: list = field(default_factory=list)

    @property
    def assets(self) -> list[str]:
        return list(self.asset_monthly.columns)

    @property
    def factors(self) -> list[str]:
        return list(self.factor_monthly.columns)

    @property
    def last_month(self) -> pd.Period:
        return max(self.asset_monthly.index.max(), self.factor_monthly.index.max())

    def asset_monthly_log(self) -> pd.DataFrame:
        return np.log1p(self.asset_monthly)

    def factor_monthly_log(self) -> pd.DataFrame:
        return np.log1p(self.factor_monthly)

    def factor_daily_log(self) -> pd.DataFrame:
        if self.factor_daily is None:
            raise DataError("a daily-frequency model needs daily factor returns "
                            "(data.factors.frequency: daily)")
        return np.log1p(self.factor_daily)

    def common_asset_window(self, min_months: int) -> pd.DataFrame:
        """Rows where every asset has a return (listwise deletion), for estimators that need a
        synchronized panel (Gaussian benchmark, bootstrap, Bayes-Stein, Ledoit-Wolf)."""
        a = self.asset_monthly
        first = a.apply(lambda s: s.first_valid_index())
        start = first.max()
        block = a.loc[start:]
        complete = block.dropna()
        dropped = len(block) - len(complete)
        if len(complete) < min_months:
            latest = first.sort_values().tail(3)
            raise DataError(
                f"only {len(complete)} synchronized months for all {a.shape[1]} assets "
                f"(need {min_months}); the shortest histories start {dict(latest.astype(str))}")
        if dropped:
            self.notes.append(f"common window: dropped {dropped} month(s) with a missing asset return")
        return complete

    def upto(self, month: pd.Period) -> "MarketData":
        """Data available at the end of ``month`` (no look-ahead)."""
        def dcut(d):
            if d is None:
                return None
            return d.loc[d.index.to_period("M") <= month]
        return replace(self, asset_monthly=self.asset_monthly.loc[:month],
                       factor_monthly=self.factor_monthly.loc[:month],
                       asset_daily=dcut(self.asset_daily), factor_daily=dcut(self.factor_daily),
                       notes=list(self.notes))

    def window(self, start: pd.Period) -> "MarketData":
        def dcut(d):
            if d is None:
                return None
            return d.loc[d.index.to_period("M") >= start]
        return replace(self, asset_monthly=self.asset_monthly.loc[start:],
                       factor_monthly=self.factor_monthly.loc[start:],
                       asset_daily=dcut(self.asset_daily), factor_daily=dcut(self.factor_daily),
                       notes=list(self.notes))

    def subset_assets(self, assets: list[str]) -> "MarketData":
        missing = [a for a in assets if a not in self.asset_monthly.columns]
        if missing:
            raise DataError(f"assets not in the data: {missing}")
        return replace(self, asset_monthly=self.asset_monthly[assets],
                       asset_daily=None if self.asset_daily is None else self.asset_daily[assets],
                       notes=list(self.notes))

    def resample_months(self, month_order: np.ndarray) -> "MarketData":
        """A pseudo-history made of whole historical months in the given order (used by the
        parameter-uncertainty bootstrap).
        """
        months = self.factor_monthly.index
        chosen = months[month_order]
        new_months = pd.period_range("1900-01", periods=len(chosen), freq="M")
        fm = self.factor_monthly.loc[chosen].copy()
        fm.index = new_months
        am = self.asset_monthly.reindex(chosen).copy()
        am.index = new_months

        def redate(d):
            if d is None:
                return None
            per = d.index.to_period("M")
            parts = []
            for new, old in zip(new_months, chosen):
                blk = d.loc[per == old]
                if len(blk) == 0:
                    continue
                days = pd.bdate_range(new.start_time, periods=len(blk))
                blk = blk.copy()
                blk.index = days
                parts.append(blk)
            return pd.concat(parts) if parts else None
        return MarketData(asset_monthly=am, factor_monthly=fm, asset_daily=redate(self.asset_daily),
                          factor_daily=redate(self.factor_daily), market_factor=self.market_factor,
                          notes=["resampled pseudo-history (parameter-uncertainty bootstrap)"])


def _load_series(cfg_block, path: Path, min_days: int, what: str):
    raw = read_table(path, cfg_block.date_column)
    if cfg_block.kind == "simple_returns" and getattr(cfg_block, "units", "decimal") == "percent":
        raw = raw / 100.0
    if cfg_block.frequency == "daily":
        if cfg_block.kind == "prices":
            daily = prices_to_daily_returns(raw)
            monthly = prices_to_monthly_returns(raw)
        else:
            daily = raw
            monthly = daily_returns_to_monthly(raw, min_days)
    else:
        daily = None
        monthly = prices_to_monthly_returns(raw) if cfg_block.kind == "prices" else raw.copy()
        monthly.index = monthly.index.to_period("M")
        if monthly.index.has_duplicates:
            raise DataError(f"{what}: several rows fall in the same month")
    if (monthly <= -1).any().any():
        raise DataError(f"{what}: a monthly return <= -100% is in the data")
    return daily, monthly


def load_market_data(lc, assets: list[str]) -> MarketData:
    """Load assets + factors as configured, keep only the portfolio's assets, apply the
    estimation window, and synchronize calendars."""
    c = lc.cfg
    notes: list[str] = []
    min_days = c.data.min_trading_days_per_month

    a_daily, a_monthly = _load_series(c.data.assets, lc.resolve(c.data.assets.file), min_days, "assets")
    missing = [a for a in assets if a not in a_monthly.columns]
    if missing:
        raise DataError(f"portfolio assets missing from {c.data.assets.file}: {missing}")
    a_monthly = a_monthly[assets].copy()
    a_daily = None if a_daily is None else a_daily[assets].copy()

    # Explicit per-asset history cut-offs (e.g. a ticker re-used after a bankruptcy).
    ov = dict(lc.raw["data"]["asset_history_start_overrides"])
    bad_keys = [k for k in ov if k not in assets]
    if bad_keys:
        raise DataError(f"data.asset_history_start_overrides names non-held assets {bad_keys}")
    for tkr, start in ov.items():
        m0 = pd.Period(str(start), "M")
        a_monthly.loc[a_monthly.index < m0, tkr] = np.nan
        if a_daily is not None:
            a_daily.loc[a_daily.index.to_period("M") < m0, tkr] = np.nan
        notes.append(f"{tkr}: history before {m0} ignored (data.asset_history_start_overrides)")

    # Bad prints / splices: never clipped. error -> stop; mask -> day and month set missing.
    thr = c.data.bad_print_threshold
    if a_daily is not None:
        bad = a_daily.abs() > thr
        if bad.any().any():
            listing = {col: [str(d.date()) for d in a_daily.index[bad[col]]][:5] for col in bad.columns if bad[col].any()}
            if c.data.bad_print_policy == "error":
                raise DataError(f"daily asset returns beyond +/-{thr:.0%} (suspected bad prints or ticker "
                                f"splices): {listing}. Inspect them; then set data.bad_print_policy: mask or "
                                "data.asset_history_start_overrides")
            months = a_daily.index.to_period("M")
            for col in bad.columns:
                if bad[col].any():
                    bm = months[bad[col].values].unique()
                    a_daily.loc[months.isin(bm), col] = np.nan
                    a_monthly.loc[a_monthly.index.isin(bm), col] = np.nan
            notes.append(f"MASKED suspected bad prints (|daily| > {thr:.0%}); their months set missing: {listing}")
    else:
        bad = a_monthly.abs() > 3 * thr
        if bad.any().any():
            raise DataError(f"monthly asset returns beyond +/-{3 * thr:.0%}: "
                            f"{ {c_: a_monthly.index[bad[c_]].astype(str).tolist()[:5] for c_ in bad.columns if bad[c_].any()} }")

    f = c.data.factors
    f_daily, f_monthly = _load_series(f, lc.resolve(f.file), min_days, "factors")
    cols = list(f.columns)
    miss = [x for x in cols if x not in f_monthly.columns and x != f.add_to_market]
    if miss:
        raise DataError(f"factor columns {miss} not in {f.file}")
    if f.add_to_market is not None:
        # e.g. Fama-French: market total return = (Mkt-RF) + RF, per period, before compounding
        if f.add_to_market not in f_monthly.columns:
            raise DataError(f"data.factors.add_to_market column '{f.add_to_market}' not found")
        notes.append(f"market factor '{f.market_factor}' := '{f.market_factor}' + '{f.add_to_market}' per period")
        if f_daily is not None:
            f_daily = f_daily.copy()
            f_daily[f.market_factor] = f_daily[f.market_factor] + f_daily[f.add_to_market]
            f_monthly = daily_returns_to_monthly(f_daily[cols], min_days)
        else:
            f_monthly = f_monthly.copy()
            f_monthly[f.market_factor] = f_monthly[f.market_factor] + f_monthly[f.add_to_market]
    if f.monthly_file is not None:
        # Official monthly factor file (e.g. Fama-French monthly) instead of compounded daily.
        mraw = read_table(lc.resolve(f.monthly_file), f.date_column)
        if f.units == "percent":
            mraw = mraw / 100.0
        mraw.index = mraw.index.to_period("M")
        if f.add_to_market is not None:
            mraw[f.market_factor] = mraw[f.market_factor] + mraw[f.add_to_market]
        f_monthly = mraw[cols]
        notes.append(f"monthly factors read from {f.monthly_file}")
    f_monthly = f_monthly[cols]
    f_daily = None if f_daily is None else f_daily[cols]

    # Factor rows must be complete: a gap would break the time ordering of regime/GARCH models.
    fm_na = f_monthly.isna().any(axis=1)
    first_full = f_monthly.index[~fm_na][0]
    f_monthly = f_monthly.loc[first_full:]
    if f_monthly.isna().any().any():
        gaps = f_monthly.index[f_monthly.isna().any(axis=1)][:5]
        raise DataError(f"factor data has interior missing months, e.g. {list(gaps.astype(str))}")
    if f_daily is not None:
        f_daily = f_daily.loc[f_daily.notna().all(axis=1).idxmax():]
        if f_daily.isna().any().any():
            raise DataError("daily factor data has interior missing days")

    e = c.estimation
    asof = pd.Period(e.asof_month, "M") if e.asof_month else min(a_monthly.index.max(), f_monthly.index.max())
    if e.asof_month is None:
        notes.append(f"as-of month = last month present in both asset and factor data ({asof})")
    a_start = pd.Period(e.asset_history_start, "M") if e.asset_history_start else a_monthly.index.min()
    f_start = pd.Period(e.factor_history_start, "M") if e.factor_history_start else f_monthly.index.min()
    a_monthly = a_monthly.loc[a_start:asof]
    f_monthly = f_monthly.loc[f_start:asof]

    def dwin(d, start):
        if d is None:
            return None
        p = d.index.to_period("M")
        return d.loc[(p >= start) & (p <= asof)]
    a_daily = dwin(a_daily, a_start)
    f_daily = dwin(f_daily, f_start)

    if f_monthly.index.max() < asof:
        raise DataError(f"factor data ends {f_monthly.index.max()} before the as-of month {asof}; "
                        "models would condition on a stale state")
    # The current month's daily data must be complete through month end when used for monthly
    # aggregation; daily_returns_to_monthly already marks incomplete months missing.
    if a_monthly.iloc[-1].isna().any():
        miss_last = a_monthly.columns[a_monthly.iloc[-1].isna()].tolist()
        raise DataError(f"as-of month {asof} has no return for {miss_last}")

    hist = a_monthly.notna().sum()
    short = hist[hist < e.min_asset_months]
    if len(short):
        raise DataError(f"assets with fewer than estimation.min_asset_months={e.min_asset_months} "
                        f"monthly returns: {short.to_dict()}. They are held in the portfolio, so they "
                        "cannot be dropped silently; extend the data or lower the threshold knowingly.")
    interior_gaps = {}
    for col in a_monthly:
        s = a_monthly[col]
        s = s.loc[s.first_valid_index():]
        if s.isna().any():
            interior_gaps[col] = int(s.isna().sum())
    if interior_gaps:
        notes.append(f"interior missing months (left missing, rows dropped per-estimator): {interior_gaps}")
    notes.append(f"asset months: {a_monthly.index.min()}..{asof}; factor months: {f_monthly.index.min()}..{asof}")
    notes.append("universe = today's holdings only: histories are survivorship-conditioned "
                 "(assets that failed are absent), which biases historical means and the "
                 "bootstrap upward.")
    return MarketData(asset_monthly=a_monthly, factor_monthly=f_monthly, asset_daily=a_daily,
                      factor_daily=f_daily, market_factor=c.data.factors.market_factor, notes=notes)
