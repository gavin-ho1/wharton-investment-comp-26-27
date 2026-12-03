"""Next-open execution, self-financing costs, drift and explicit terminal settlements."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq


class Account:
    def __init__(self, capital, cost_bps):
        self.cash = float(capital)
        self.units = {}
        self.rate = cost_bps / 10000
        self.trades = []
        self.turnover = 0.0

    def value(self, rows, column):
        missing = set(self.units) - set(rows.index)
        if missing:
            raise ValueError(f'Missing held-security prices {sorted(missing)}; supply halt marks or terminal events, never drop holdings')
        return self.cash + sum(qty * float(rows.loc[sid, column]) for sid, qty in self.units.items())

    def rebalance(self, targets, rows, date):
        if not np.isfinite(targets).all() or (targets < 0).any() or abs(targets.sum() - 1) > 1e-9:
            raise ValueError('Rebalance targets must be finite, long-only and sum to one')
        names = sorted(set(self.units) | set(targets.index))
        for sid in names:
            if sid not in rows.index or not rows.loc[sid, 'tradable'] or rows.loc[sid, 'terminal']:
                raise ValueError(f'{date}: cannot execute {sid} at the next open; no retrospective substitute is allowed')
        opening = self.value(rows, 'open_tri')
        if opening == 0 and not self.units:
            return  # Bankruptcy is absorbing; do not invent recapitalization.
        if opening <= 0:
            raise ValueError('Portfolio has no capital available for rebalancing')
        current = np.array([self.units[sid] * rows.loc[sid, 'open_tri'] if sid in self.units else 0 for sid in names])
        desired = targets.reindex(names, fill_value=0).to_numpy()
        # Costs apply to both purchases and sales, including initial deployment.
        net = brentq(lambda x: x + self.rate * np.abs(desired * x - current).sum() - opening, 0, opening)
        notionals = desired * net - current
        cost = self.rate * np.abs(notionals).sum()
        self.turnover += float(np.abs(notionals).sum() / opening)
        for sid, notional in zip(names, notionals):
            self.trades.append({'date': date, 'security_id': sid, 'notional': float(notional),
                                'cost': float(abs(notional) * self.rate)})
        self.units = {sid: float(w * net / rows.loc[sid, 'open_tri']) for sid, w in zip(names, desired) if w > 0}
        self.cash = max(0.0, float(opening - net - cost))

    def settle(self, rows):
        self.value(rows, 'close_tri')
        for sid in list(self.units):
            if rows.loc[sid, 'terminal']:
                self.cash += self.units.pop(sid) * float(rows.loc[sid, 'close_tri'])

    def liquidate(self, rows, date):
        before = self.value(rows, 'close_tri')
        sold = 0.0
        for sid, units in self.units.items():
            if not rows.loc[sid, 'tradable']:
                raise ValueError(f'{date}: cannot liquidate suspended holding {sid}')
            notional = units * float(rows.loc[sid, 'close_tri'])
            sold += notional
            self.cash += notional * (1 - self.rate)
            self.trades.append({'date': date, 'security_id': sid, 'notional': -notional, 'cost': notional * self.rate})
        self.units = {}
        if before > 0:
            self.turnover += sold / before


def statistics(curve, trading_days):
    if len(curve) < 3:
        raise ValueError('At least three marked observations are required for performance statistics')
    r = curve['return'].iloc[1:]
    excess = r - curve.risk_free_return.iloc[1:]
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    growth = (1 + r).prod()
    path = pd.concat([pd.Series([1.0]), (1 + r).cumprod().reset_index(drop=True)])
    drawdown = path / path.cummax() - 1
    vol = float(r.std(ddof=1) * np.sqrt(trading_days))
    downside = np.sqrt(np.mean(np.minimum(excess, 0) ** 2)) * np.sqrt(trading_days)
    return {'cagr': float(growth ** (1 / years) - 1), 'annualized_volatility': vol,
            'sharpe': float(excess.mean() * trading_days / (excess.std(ddof=1) * np.sqrt(trading_days))) if excess.std(ddof=1) > 0 else None,
            'sortino': float(excess.mean() * trading_days / downside) if downside > 0 else None,
            'max_drawdown': float(drawdown.min()), 'total_time_weighted_return': float(growth - 1),
            'terminal_wealth': float(curve.wealth.iloc[-1]), 'observations': len(r), 'years': years}
