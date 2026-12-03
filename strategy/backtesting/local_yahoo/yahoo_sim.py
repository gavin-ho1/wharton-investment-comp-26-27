"""Daily replay of the frozen annual allocations on Yahoo Finance prices only."""
import argparse
import ast
import glob
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'quantconnect' / 'raw_geometry_sizing'))
from analyze_sizing import read_diagnostics

KEYS = {'yahoo_cache_dir', 'allocation_glob', 'qc_results_file', 'qc_insights_file', 'ticker_renames', 'assets',
        'retention', 'cash_buffer', 'cost_bps', 'max_gap_days', 'tech_sector', 'rules', 'parkings', 'window_start',
        'window_end', 'deposit_date', 'initial_cash', 'deposit', 'rf_file', 'output_dir'}
RULES = {'proportional', 'drop_tech', 'drop_tech_then_35'}


def literal(path, name):
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('Missing ' + name + ' in ' + str(path))


def qc_nav(results, name):
    pts = results['charts']['Ablation NAV']['series'][name]['values']
    idx = pd.to_datetime([p[0] for p in pts], unit='s', utc=True).normalize().tz_localize(None)
    return pd.Series([float(p[1]) for p in pts], index=idx)


def yahoo(cache_dir, ticker):
    f = Path(cache_dir) / (ticker.replace('/', '_') + '.csv')
    return pd.read_csv(f, index_col=0, parse_dates=True)['Close'] if f.exists() else None


def kept_weights(rule, stock_base, sectors, cfg):
    if rule == 'proportional':
        return {s: w * cfg['retention'] for s, w in stock_base.items()}
    other = {s: w for s, w in stock_base.items() if sectors[s] != cfg['tech_sector']}
    if rule == 'drop_tech':
        return other
    total = sum(other.values())
    factor = min(1., cfg['retention'] / total) if total > 0 else 0.
    return {s: w * factor for s, w in other.items()}


def simulate(rule, parking, ctx, cfg, risk_dates):
    prices, events, days = ctx['prices'], ctx['events'], ctx['days']
    units, cash, nav, last_px = {}, float(ctx['initial']), [], {}
    base, sectors = {}, {}
    cost = cfg['cost_bps'] / 1e4
    for d in days:
        px = prices.loc[d]
        for s in [s for s in units if not np.isfinite(px[s])]:  # delisted while held
            cash += units.pop(s) * last_px[s]
            if s in base:base['BIL'] = base.get('BIL', 0.) + base.pop(s)
        last_px.update({s: px[s] for s in units})
        value = cash + sum(q * px[s] for s, q in units.items())
        if d in events:
            ev = events[d]
            if ev['annual'] is not None:
                base = {s: w for s, w in ev['annual']['weights'].items()};sectors = ev['annual']['sectors']
            for s in [s for s in base if s != 'BIL' and not np.isfinite(px[s])]:
                base['BIL'] = base.get('BIL', 0.) + base.pop(s)
            scale = ev['scale'] if risk_dates else 1.
            stock_base = {s: w for s, w in base.items() if s != 'BIL'}
            if scale < 1:
                kept = kept_weights(rule, stock_base, sectors, cfg)
                target = dict(kept)
                for a, w in parking.items():target[a] = target.get(a, 0.) + (1. - sum(kept.values())) * w
            else:
                target = dict(stock_base);target['BIL'] = target.get('BIL', 0.) + base.get('BIL', 0.)
            invest = value * (1 - cfg['cash_buffer'])
            bad = [s for s, w in target.items() if w > 0 and not np.isfinite(px[s])]
            if bad:raise RuntimeError('Missing execution price ' + str(d.date()) + ' ' + str(bad))
            new = {s: invest * w / px[s] for s, w in target.items() if w > 0}
            traded = sum(abs(new.get(s, 0.) - units.get(s, 0.)) * px[s] for s in set(new) | set(units))
            units = new;value -= traded * cost;cash = value - invest
        nav.append(value)
    return pd.Series(nav, index=days)


def stats(path, rf, spy, cfg):
    w = path.loc[cfg['window_start']:cfg['window_end']]
    if w.index[0] != pd.Timestamp(cfg['window_start']) or w.index[-1] != pd.Timestamp(cfg['window_end']):
        raise ValueError('Window endpoints missing from NAV calendar')
    r = w.pct_change().iloc[1:];ex = r - rf.reindex(r.index)
    if ex.isna().any():raise ValueError('Risk-free rate missing on a NAV date')
    m = spy.loc[w.index].pct_change().iloc[1:];years = (w.index[-1] - w.index[0]).days / 365.25
    rebased = cfg['initial_cash'] * w / w.iloc[0]
    funded = rebased.iloc[-1] + cfg['deposit'] * w.iloc[-1] / w.loc[cfg['deposit_date']]
    return {'cagr': (w.iloc[-1] / w.iloc[0]) ** (1 / years) - 1, 'volatility': r.std() * np.sqrt(252),
            'sharpe': ex.mean() / ex.std() * np.sqrt(252), 'sortino': ex.mean() / np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(252),
            'max_drawdown': (w / w.cummax() - 1).min(), 'beta': np.cov(r, m)[0, 1] / m.var(), 'funded_final_value': funded}


def main():
    ap = argparse.ArgumentParser(description=__doc__);ap.add_argument('--config', type=Path, required=True)
    path = ap.parse_args().config;cfg = json.loads(path.read_text())
    if set(cfg) != KEYS:raise ValueError('CONFIG missing=' + str(sorted(KEYS - set(cfg))) + ' unknown=' + str(sorted(set(cfg) - KEYS)))
    print('CONFIG SOURCE: ' + str(path.resolve()));print(json.dumps(cfg, indent=2, sort_keys=True))
    if not set(cfg['rules']) <= RULES:raise ValueError('Unknown rule')
    for name, p in cfg['parkings'].items():
        if abs(sum(p.values()) - 1) > 1e-12 or not set(p) <= set(cfg['assets']):raise ValueError('Bad parking ' + name)
    results = json.loads(Path(cfg['qc_results_file']).read_text())
    control = qc_nav(results, 'annual_control')
    assets = {a: yahoo(cfg['yahoo_cache_dir'], a) for a in cfg['assets']}
    if any(v is None for v in assets.values()):raise ValueError('Missing ETF price')
    days = assets['SPY'].loc[control.index[0]:control.index[-1]].index
    allocs = [literal(f, 'ALLOCATION') for f in sorted(glob.glob(cfg['allocation_glob']))]
    if len(allocs) != 10:raise ValueError('Expected ten allocations')
    cols, annual, dropped = {}, {}, {}
    for a in allocs:
        weights, sectors, miss = {}, {}, 0.
        for h in a['holdings']:
            t = cfg['ticker_renames'].get(h['ticker'], h['ticker'])
            s = yahoo(cfg['yahoo_cache_dir'], t)
            if s is None or s.loc[:a['decision_date']].dropna().empty:
                miss += h['weight'];continue
            cols[h['sid']] = s
            weights[h['sid']] = h['weight'];sectors[h['sid']] = h['sector']
        total = sum(weights.values())
        annual[a['decision_date']] = {'weights': {s: w / total for s, w in weights.items()}, 'sectors': sectors}
        dropped[a['decision_date']] = miss
        print('ALLOCATION', a['decision_date'], 'no Yahoo data for %.1f%% of weight (renormalized)' % (100 * miss))
    stocks = pd.DataFrame({s: v.reindex(days) for s, v in cols.items()}, index=days).ffill(limit=cfg['max_gap_days'])
    prices = pd.concat([stocks, pd.DataFrame({k: v.reindex(days) for k, v in assets.items()})], axis=1)
    diag = read_diagnostics(json.loads(Path(cfg['qc_insights_file']).read_text()), 'raw_geometry_reviews_v1')
    nxt = lambda d: days[days.searchsorted(pd.Timestamp(d), side='right')]
    events, scale = {}, 1.
    for r in sorted(diag['reviews'], key=lambda r: r['decision_date']):
        dd = r['decision_date']
        if (r['scale'] != scale or dd in annual) and pd.Timestamp(dd) < days[-1]:
            events[nxt(dd)] = {'scale': r['scale'], 'annual': annual.get(dd)}
        scale = r['scale']
    if [d for d in annual if nxt(d) not in events or events[nxt(d)]['annual'] is None]:raise ValueError('Annual date without review')
    ctx = {'prices': prices, 'events': events, 'days': days, 'initial': control.iloc[0]}
    rf = pd.read_csv(cfg['rf_file'], index_col=0, parse_dates=True)['RF'] / 100
    series = {'annual_control': simulate('proportional', {'BIL': 1.}, ctx, cfg, False)}
    for rule in cfg['rules']:
        for pname, park in cfg['parkings'].items():
            series[rule + '__' + pname] = simulate(rule, park, ctx, cfg, True)
    for local, qc in [('annual_control', 'annual_control'), ('proportional__bil', 'raw_bil_35')]:
        q = qc_nav(results, qc).reindex(days);l = series[local]
        lw, qw = l.loc[cfg['window_start']:cfg['window_end']], q.loc[cfg['window_start']:cfg['window_end']]
        print('FIDELITY %s vs QC %s in window: CAGR %.2f%% vs %.2f%%; final-ratio error %.2f%%' % (local, qc,
              100 * stats(l, rf, assets['SPY'], cfg)['cagr'], 100 * stats(q, rf, assets['SPY'], cfg)['cagr'],
              100 * ((lw.iloc[-1] / lw.iloc[0]) / (qw.iloc[-1] / qw.iloc[0]) - 1)))
    series['SPY'] = assets['SPY'].reindex(days)
    table = pd.DataFrame({k: stats(v, rf, assets['SPY'], cfg) for k, v in series.items()}).T
    out = Path(cfg['output_dir']);out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / 'six_year_stats.csv')
    pd.DataFrame(series).to_csv(out / 'nav.csv')
    (out / 'dropped_weight.json').write_text(json.dumps(dropped, indent=1) + '\n')
    pd.set_option('display.width', 200)
    print(table.round(4).to_string())


if __name__ == '__main__':main()
