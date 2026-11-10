"""Load portfolio weights for evaluation without re-optimizing them."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_mc.data.market import DataError, read_table


@dataclass
class PortfolioSpec:
    assets: list[str]          # risky assets, in model order
    weights: np.ndarray        # (N + 1,) risky weights then cash
    sectors: pd.Series | None
    source: str

    @property
    def cash_weight(self) -> float:
        return float(self.weights[-1])

    def table(self) -> pd.DataFrame:
        t = pd.DataFrame({"weight": self.weights[:-1]}, index=self.assets)
        if self.sectors is not None:
            t["sector"] = self.sectors.reindex(self.assets)
        return pd.concat([t, pd.DataFrame({"weight": [self.cash_weight]}, index=["CASH"])])

    def sector_weights(self) -> pd.Series | None:
        if self.sectors is None:
            return None
        return pd.Series(self.weights[:-1], index=self.assets).groupby(self.sectors.reindex(self.assets)).sum()


def _from_weights(df: pd.DataFrame, cash: str):
    for col in ("ticker", "weight"):
        if col not in df.columns:
            raise DataError(f"weights file needs columns 'ticker' and 'weight' (has {list(df.columns)})")
    if df["ticker"].duplicated().any():
        raise DataError(f"duplicated tickers in weights file: {df.loc[df.ticker.duplicated(), 'ticker'].tolist()}")
    w = df.set_index("ticker")["weight"].astype(float)
    sectors = df.set_index("ticker")["sector"] if "sector" in df.columns else None
    return w, sectors


def load_portfolio(lc, asset_price_file_last: pd.Series | None = None) -> PortfolioSpec:
    p = lc.cfg.portfolio
    cash = p.cash_ticker
    if p.weights_file is not None:
        df = pd.read_csv(lc.resolve(p.weights_file))
        w, sectors = _from_weights(df, cash)
        src = f"weights: {p.weights_file}"
    else:
        df = pd.read_csv(lc.resolve(p.holdings_file))
        for col in ("ticker", "shares"):
            if col not in df.columns:
                raise DataError("holdings file needs columns 'ticker' and 'shares'")
        if asset_price_file_last is None:
            raise DataError("holdings need prices: data.assets.kind must be 'prices'")
        sh = df.set_index("ticker")["shares"].astype(float)
        risky = sh.drop(cash, errors="ignore")
        missing = [t for t in risky.index if t not in asset_price_file_last.index]
        if missing:
            raise DataError(f"no last price for holdings {missing}")
        val = risky * asset_price_file_last.reindex(risky.index)
        if cash in sh.index:
            val[cash] = sh[cash]          # cash 'shares' are dollars
        w = val / val.sum()
        sectors = df.set_index("ticker")["sector"] if "sector" in df.columns else None
        src = f"holdings: {p.holdings_file} valued at last available prices"
    if not np.isfinite(w).all():
        raise DataError("nonfinite portfolio weights are not allowed")
    if (w < 0).any():
        raise DataError(f"negative weights (long-only required): {w[w < 0].to_dict()}")
    tot = float(w.sum())
    if abs(tot - 1.0) > p.weight_sum_tolerance:
        raise DataError(f"weights sum to {tot:.8f}, not 1 (tolerance {p.weight_sum_tolerance}); "
                        "fix the input - weights are never renormalized silently")
    if p.allowed_universe_file is not None:
        from portfolio_mc.integration.eligibility import validate_allocation
        allowed = pd.read_csv(lc.resolve(p.allowed_universe_file))["ticker"].tolist()
        risky_check = w.drop(cash, errors="ignore")
        if cash in w.index and w[cash] != 0:
            raise DataError("cash is not an allowed added investment in this restricted-universe run")
        try:
            validate_allocation(risky_check.index,risky_check.values,allowed,p.minimum_material_holdings,
                                p.material_weight,p.max_deletions,p.max_position_weight,p.weight_sum_tolerance)
        except ValueError as error: raise DataError(str(error)) from error
    cash_w = float(w.get(cash, 0.0))
    risky = w.drop(cash, errors="ignore")
    if not p.retain_zero_weight_assets:
        risky = risky[risky > 0]
    if p.sector_file is not None:
        sf = pd.read_csv(lc.resolve(p.sector_file))
        if not {"ticker", "sector"} <= set(sf.columns):
            raise DataError("sector file needs columns 'ticker' and 'sector'")
        sectors = sf.set_index("ticker")["sector"]
    if sectors is not None:
        sectors = sectors.drop(cash, errors="ignore")
        missing = [t for t in risky.index if pd.isna(sectors.get(t, np.nan))]
        if missing:
            raise DataError(f"held assets without a sector: {missing}")
        sectors = sectors.reindex(risky.index)
    weights = np.append(risky.values, cash_w)
    if weights.sum() != 1.0:
        # within tolerance (checked above): remove floating-point rounding only, and say so
        src += f" | rounding residual {weights.sum() - 1.0:+.2e} removed by rescaling"
        weights = weights / weights.sum()
    return PortfolioSpec(list(risky.index), weights, sectors, src)


def check_sector_targets(lc, port: PortfolioSpec) -> pd.DataFrame | None:
    """Compare realized sector weights with stage-A/B sector targets. Reports, never changes."""
    p = lc.cfg.portfolio
    if p.sector_targets_file is None:
        return None
    if port.sectors is None:
        raise DataError("sector_targets_file is set but the portfolio has no sectors")
    t = pd.read_csv(lc.resolve(p.sector_targets_file))
    if not {"sector", "target"} <= set(t.columns):
        raise DataError("sector targets file needs columns 'sector' and 'target'")
    tgt = t.set_index("sector")["target"].astype(float)
    act = port.sector_weights()
    allx = sorted(set(tgt.index) | set(act.index))
    df = pd.DataFrame({"target": tgt.reindex(allx), "actual": act.reindex(allx)})
    df["difference"] = df["actual"].fillna(0) - df["target"].fillna(0)
    df["within_tolerance"] = df["difference"].abs() <= p.sector_target_tolerance
    df["note"] = np.where(df["target"].isna(), "sector not in targets",
                          np.where(df["actual"].isna(), "target sector not held", ""))
    return df


def last_prices(lc) -> pd.Series | None:
    a = lc.cfg.data.assets
    if a.kind != "prices":
        return None
    px = read_table(lc.resolve(a.file), a.date_column)
    return px.ffill().iloc[-1]
