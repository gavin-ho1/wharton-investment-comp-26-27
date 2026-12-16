"""Track the strategy since purchase, one trading day at a time.

The portfolio is bought at the purchase-date close. Each run appends the new days' total
returns to a ledger and steps the saved state forward: monthly geometry reviews, annual
rebalances to the weights written by tracking/rebalance.py, and holdings that stop trading
converted to cash.

Run from the repository root:
    python tracking/track.py --config tracking/config.yaml
    python tracking/track.py --config tracking/config.yaml --update
"""
import argparse
import copy
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from portfolio_regime.geometry import RollingGeometry

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'strategy'))
from shared import significance as sig

ROOT = Path(__file__).resolve().parents[1]
KEYS = {'weights_file', 'returns_file', 'state_file', 'purchase_date', 'initial_value', 'cash_buffer',
        'retention', 'parking', 'benchmark', 'risk_free_annual', 'fee_bps', 'slippage_bps', 'initial_risk_off',
        'max_stale_days', 'quote_fallback', 'geometry', 'rebalance', 'statistics', 'output_dir'}
GEOMETRY_KEYS = {'window', 'reference_windows', 'enter_quantile', 'exit_quantile', 'eigenvalue_floor'}
REBALANCE_KEYS = {'month_day', 'sector_config', 'asset_config', 'sector_lookback_years', 'dir'}
STATISTICS_KEYS = {'hac_lags', 'psr_benchmark_sharpe', 'blume_raw_weight', 'vasicek_prior_mean', 'vasicek_prior_sd',
                   'factors_file', 'factors', 'min_factor_days'}


def check_keys(label, have, want):
    missing, unknown = want - set(have), set(have) - want
    if missing or unknown:
        raise ValueError(f'{label}: missing keys={sorted(missing)}, unknown keys={sorted(unknown)}')


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    check_keys('config', cfg, KEYS)
    for label, want in [('geometry', GEOMETRY_KEYS), ('rebalance', REBALANCE_KEYS), ('statistics', STATISTICS_KEYS)]:
        check_keys(label, cfg[label], want)
    if abs(sum(cfg['parking'].values()) - 1) > 1e-12:
        raise ValueError('parking weights must sum to 1')
    print(f'CONFIG SOURCE: {Path(path).resolve()}\n{yaml.safe_dump(cfg, sort_keys=False)}', flush=True)
    return cfg


def read_weights(path):
    w = pd.read_csv(ROOT / path).set_index('ticker')
    if abs(w.weight.sum() - 1) > 1e-9 or w.index.duplicated().any():
        raise ValueError(f'{path}: weights must be unique tickers summing to 1')
    return w[['weight', 'sector']]


def fetch_closes(tickers, start, end):
    """Adjusted closes (dividends reinvested) from Yahoo, end date inclusive."""
    import yfinance as yf
    end = (pd.Timestamp(end) + pd.Timedelta(days=1)).date().isoformat()
    raw = yf.download(list(tickers), start=str(start), end=end, auto_adjust=True, progress=False, threads=True)['Close']
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(list(tickers)[0])
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    return raw.reindex(columns=list(tickers))


def fetch_quote_closes(tickers, day):
    """Official closes for `day` from Yahoo's quotes, which update at the close; the daily history can lag by hours."""
    import yfinance as yf
    out = {}
    for t in tickers:
        try:
            info = yf.Ticker(t).info
            stamp = pd.Timestamp(info['regularMarketTime'], unit='s', tz='UTC').tz_convert('America/New_York')
            if stamp.date() == day:
                out[t] = float(info['regularMarketPrice'])
        except Exception as e:  # one failed quote leaves only that ticker missing
            print(f'QUOTE {t} failed: {e!r}', flush=True)
    return pd.Series(out, dtype=float)


def fill_latest(closes, latest, fetch=fetch_quote_closes):
    """Fill the latest day's missing closes from quotes. On its own date a quote equals the adjusted close,
    since dividend adjustments only rescale earlier days. Tickers still missing follow the stale-price rule."""
    day = pd.Timestamp(latest)
    gaps = list(closes.columns) if day not in closes.index else list(closes.columns[closes.loc[day].isna()])
    if not gaps:
        return closes
    quotes = fetch(gaps, day.date())
    closes = closes.reindex(closes.index.union([day]))
    closes.loc[day, quotes.index] = quotes
    print(f'QUOTE fallback for {day.date()}: filled {len(quotes)} of {len(gaps)} missing closes; '
          f'still missing {sorted(set(gaps) - set(quotes.index))}', flush=True)
    return closes


def append_returns(cfg, latest):
    path = ROOT / cfg['returns_file']
    ledger = pd.read_csv(path, index_col='date', parse_dates=['date'])
    last = ledger.index[-1]
    if pd.Timestamp(latest) <= last:
        print(f'LEDGER already through {last.date()}', flush=True)
        return
    closes = fetch_closes(ledger.columns, (last - pd.Timedelta(days=14)).date(), latest)
    if cfg['quote_fallback']:
        closes = fill_latest(closes, latest)
    closes = closes[closes[cfg['benchmark']].notna()]
    if last not in closes.index:
        raise ValueError(f'Yahoo has no {cfg["benchmark"]} bar for {last.date()}, the last ledger date')
    returns = closes.ffill().pct_change(fill_method=None).where(closes.notna())
    new = returns.loc[returns.index > last]
    new.rename_axis('date').to_csv(path, mode='a', header=False)
    print(f'LEDGER appended {len(new)} day(s): {[str(d.date()) for d in new.index]}', flush=True)


def is_month_change(previous, day):
    return (previous.year, previous.month) != (day.year, day.month)


def anniversary(start, years, month_day):
    month, day = map(int, month_day.split('-'))
    return pd.Timestamp(year=pd.Timestamp(start).year + years, month=month, day=day)


def rebalance_book(book, weights, scale, cfg, delisted):
    live = weights.weight.drop([t for t in delisted if t in weights.index])
    live = live / live.sum()
    total = sum(book['positions'].values()) + book['cash']
    invest = total * (1 - cfg['cash_buffer'])
    new = {t: invest * scale * w for t, w in live.items()}
    for asset, share in cfg['parking'].items():
        if scale < 1:
            new[asset] = new.get(asset, 0.) + invest * (1 - scale) * share
    traded = sum(abs(new.get(t, 0.) - book['positions'].get(t, 0.)) for t in set(new) | set(book['positions']))
    book['positions'] = new
    book['cash'] = total - invest - (cfg['fee_bps'] + cfg['slippage_bps']) / 1e4 * traded
    return traded


def sleeve_returns(history, weights):
    r = history.reindex(columns=weights.index)
    out = {}
    for sector, group in weights.groupby('sector'):
        w = group.weight
        part = r[w.index]
        out[sector] = (part * w).sum(axis=1, min_count=1) / part.notna().mul(w).sum(axis=1)
    return pd.DataFrame(out)


def initial_state(cfg, ledger):
    start = pd.Timestamp(cfg['purchase_date'])
    if start not in ledger.index:
        raise ValueError('returns ledger must include the purchase date')
    weights = read_weights(cfg['weights_file'])
    value0 = cfg['initial_value'] * (1 - cfg['cash_buffer'])
    book = {'positions': {t: value0 * w for t, w in weights.weight.items()},
            'cash': cfg['initial_value'] - value0 - (cfg['fee_bps'] + cfg['slippage_bps']) / 1e4 * value0}
    return {'last_date': str(start.date()), 'weights_file': cfg['weights_file'],
            'strategy': book, 'no_overlay': copy.deepcopy(book), 'spy': float(cfg['initial_value']),
            'risk_off': cfg['initial_risk_off'], 'stale': {}, 'delisted': [],
            'next_rebalance': str(anniversary(start, 1, cfg['rebalance']['month_day']).date()),
            'reviews': [], 'rebalances': [], 'events': []}


def row(day, state):
    value = lambda b: sum(b['positions'].values()) + b['cash']
    return {'date': day.date().isoformat(), 'strategy': round(value(state['strategy']), 4),
            'no_overlay': round(value(state['no_overlay']), 4), 'spy': round(state['spy'], 4),
            'risk_off': state['risk_off']}


def step(day, previous, ledger, state, cfg):
    r = ledger.loc[day]
    if np.isnan(r[cfg['benchmark']]):
        raise ValueError(f'no {cfg["benchmark"]} return on {day.date()}')
    state['spy'] *= 1 + r[cfg['benchmark']]
    held = set(state['strategy']['positions']) | set(state['no_overlay']['positions'])
    for t in sorted(held):
        if np.isnan(r.get(t, np.nan)):
            state['stale'][t] = state['stale'].get(t, 0) + 1
            if state['stale'][t] > cfg['max_stale_days']:
                for name in ('strategy', 'no_overlay'):
                    book = state[name]
                    book['cash'] += book['positions'].pop(t, 0.)
                state['delisted'].append(t)
                state['stale'].pop(t)
                state['events'].append({'date': day.date().isoformat(), 'ticker': t,
                                        'event': f'no price for {cfg["max_stale_days"] + 1} trading days; '
                                                 'converted to cash at its last value'})
                print('DELISTED', t, day.date(), flush=True)
            continue
        state['stale'].pop(t, None)
        for name in ('strategy', 'no_overlay'):
            if t in state[name]['positions']:
                state[name]['positions'][t] *= 1 + r[t]
    weights = read_weights(state['weights_file'])

    if is_month_change(previous, day):
        g = cfg['geometry']
        sleeves = sleeve_returns(ledger.loc[ledger.index < previous], weights).to_numpy()
        detector = RollingGeometry(sleeves, 1, g)
        before = state['risk_off']
        after = bool(detector.review(np.array([before]))[0])
        ref = detector.scores[0, :-1]
        review = {'review_date': previous.date().isoformat(), 'score': float(detector.scores[0, -1]),
                  'enter_threshold': float(np.quantile(ref, g['enter_quantile'])),
                  'exit_threshold': float(np.quantile(ref, g['exit_quantile'])),
                  'risk_off_before': before, 'risk_off_after': after, 'executed': None, 'traded_value': 0.}
        if after != before:
            state['risk_off'] = after
            scale = cfg['retention'] if after else 1.
            review['traded_value'] = rebalance_book(state['strategy'], weights, scale, cfg, state['delisted'])
            review['executed'] = day.date().isoformat()
        state['reviews'].append(review)

    if day >= pd.Timestamp(state['next_rebalance']):
        path = Path(cfg['rebalance']['dir']) / state['next_rebalance'] / 'weights.csv'
        if not (ROOT / path).exists():
            raise FileNotFoundError(f'{path} not found: run tracking/rebalance.py --config <config> --if-due first')
        state['weights_file'] = str(path)
        weights = read_weights(path)
        scale = cfg['retention'] if state['risk_off'] else 1.
        traded = rebalance_book(state['strategy'], weights, scale, cfg, state['delisted'])
        rebalance_book(state['no_overlay'], weights, 1., cfg, state['delisted'])
        state['rebalances'].append({'date': day.date().isoformat(), 'weights_file': str(path), 'traded_value': traded})
        years = len(state['rebalances']) + 1
        state['next_rebalance'] = str(anniversary(cfg['purchase_date'], years, cfg['rebalance']['month_day']).date())
        print('REBALANCED to', path, flush=True)
    state['last_date'] = day.date().isoformat()


def metrics(value, market, cfg):
    r, m = value.pct_change().iloc[1:], market.pct_change().iloc[1:]
    rf = (1 + cfg['risk_free_annual']) ** (1 / 252) - 1
    excess, market_excess = r - rf, m - rf
    beta = float(np.cov(excess, market_excess)[0, 1] / market_excess.var())
    return {'ending_value': float(value.iloc[-1]), 'total_return': float(value.iloc[-1] / cfg['initial_value'] - 1),
            'sharpe': float(excess.mean() / excess.std() * np.sqrt(252)),
            'beta': beta, 'alpha_annual': float((excess.mean() - beta * market_excess.mean()) * 252),
            'alpha_period': float((excess.mean() - beta * market_excess.mean()) * len(r)),
            'max_drawdown': float((value / value.cummax() - 1).min())}


def risk_off_spells(flags):
    spells, start = [], None
    for day, off in flags.items():
        if off and start is None:
            start = day
        elif not off and start is not None:
            spells.append((start, day))
            start = None
    return spells + ([(start, None)] if start is not None else [])


def statistics(daily, cfg):
    s = cfg['statistics']
    rf = (1 + cfg['risk_free_annual']) ** (1 / 252) - 1
    returns = daily[['strategy', 'no_overlay', 'spy']].pct_change().iloc[1:]
    ex = returns - rf
    lags = sig.resolve_lags(s['hac_lags'], len(ex))
    factors = pd.read_csv(ROOT / s['factors_file'], index_col='date', parse_dates=True) / 100
    overlap = ex.index.intersection(factors.index)
    out = {'trading_days': len(ex), 'hac_lags': lags, 'factors_through': str(factors.index[-1].date())}
    for col in ['strategy', 'no_overlay', 'spy']:
        one = {'sharpe': sig.sharpe_stats(ex[col], lags, 252, s['psr_benchmark_sharpe'])}
        if col != 'spy':
            capm = sig.hac_regression(ex[col], ex[['spy']], lags, 252)
            b = capm['loadings']['spy']
            one.update(capm=capm, adjusted_beta=sig.adjusted_betas(b['coef'], b['se'], s['blume_raw_weight'],
                                                                   s['vasicek_prior_mean'], s['vasicek_prior_sd']))
            if len(overlap) >= s['min_factor_days']:
                f = factors.loc[overlap]
                one['fama_french'] = sig.hac_regression(returns.loc[overlap, col] - f.RF, f[s['factors']],
                                                        sig.resolve_lags(s['hac_lags'], len(overlap)), 252)
            else:
                one['fama_french'] = {'status': f'needs {s["min_factor_days"]} days with factor data; '
                                                f'have {len(overlap)} (factors through {out["factors_through"]})'}
        out[col] = one
    out['overlay_gap'] = sig.paired_difference(ex.strategy, ex.no_overlay, lags, 252)
    out['overlay_episodes'] = sig.overlay_episodes(daily, 'strategy', 'no_overlay', risk_off_spells(daily.risk_off))
    return out


# GitHub's own text, border and table colors, so the chart sits naturally in the README.
README_WIDTH_PX = 880  # width GitHub gives an image in a README on a desktop browser
FIGURE_WIDTH = 10  # inches
MAX_HOVER_POINTS = 300  # beyond this, hover markers are spaced out to keep the SVG small
GITHUB_FONTS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
FONTS = ['Helvetica Neue', 'Helvetica', 'Arial', 'Liberation Sans', 'DejaVu Sans']  # used only for layout
THEMES = {
    'light': {'background': '#ffffff', 'ink': '#1f2328', 'muted': '#59636e', 'rule': '#d1d9e0',
              'strategy': '#0969da', 'benchmark': '#59636e', 'band': '#ffebe9'},
    'dark': {'background': '#0d1117', 'ink': '#f0f6fc', 'muted': '#9198a1', 'rule': '#3d444d',
             'strategy': '#4493f8', 'benchmark': '#9198a1', 'band': '#2d1a1f'},
}


def px(size):
    """Points that render at `size` CSS pixels once GitHub fits the figure to its README width."""
    return size * 72 * FIGURE_WIDTH / README_WIDTH_PX


def plot(daily, path, summary, theme):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from matplotlib.transforms import blended_transform_factory, offset_copy
    t = THEMES[theme]
    ink, rule = t['ink'], t['rule']
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': FONTS, 'font.size': px(14),
                         'text.color': ink, 'axes.labelcolor': ink, 'xtick.color': ink, 'ytick.color': ink,
                         'axes.edgecolor': rule, 'xtick.labelsize': px(13), 'ytick.labelsize': px(13),
                         'svg.fonttype': 'none', 'svg.hashsalt': 'tracking'})
    fig = plt.figure(figsize=(FIGURE_WIDTH, 6.7), dpi=180, facecolor='none')
    outer = fig.add_gridspec(2, 1, height_ratios=[3.2, 0.62], hspace=0.38, left=0.09, right=0.95)
    grid = outer[0].subgridspec(2, 1, height_ratios=[1.8, 1], hspace=0.42)
    value_ax = fig.add_subplot(grid[0])
    dd_ax = fig.add_subplot(grid[1], sharex=value_ax)
    stats_ax = fig.add_subplot(outer[1])
    stats_ax.axis('off')
    growth = 100 * (daily[['strategy', 'spy']] / summary['config']['initial_value'] - 1)
    drawdown = 100 * (daily[['strategy', 'spy']] / daily[['strategy', 'spy']].cummax() - 1)
    series = [('strategy', 'Our strategy', t['strategy']), ('spy', 'S&P 500', t['benchmark'])]
    for col, label, color in series[::-1]:
        value_ax.plot(growth.index, growth[col], color=color, lw=1.6, label=label, gid=f'draw-{col}')
        dd_ax.plot(drawdown.index, drawdown[col], color=color, lw=1.6, gid=f'draw-dd-{col}')
    dd_ax.axhline(0, color=t['muted'], lw=0.7)
    off = daily.risk_off.astype(bool)
    for s in daily.index[off & ~off.shift(fill_value=False)]:
        later = daily.index[(daily.index > s) & ~off]
        e = later[0] if len(later) else daily.index[-1]
        for ax in (value_ax, dd_ax):  # behind the grid; the lines carry no fills, so nothing blends
            ax.axvspan(s, e, color=t['band'], lw=0, zorder=0, gid=f'fade-risk-off-{s.date()}')
    percent = FuncFormatter(lambda v, _: f'{v:+g}%'.replace('-', '−') if v else '0%')
    for ax in (value_ax, dd_ax):
        ax.set_facecolor('none')
        ax.spines[['top', 'left', 'right']].set_visible(False)
        ax.yaxis.tick_right()  # values on the right, as financial publications place them
        ax.tick_params(axis='y', length=0, pad=6)
        ax.yaxis.set_major_formatter(percent)
        ax.yaxis.grid(True, color=rule, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(daily.index[0], daily.index[-1])
        ticks = ax.get_yticks()  # end each panel on a gridline, so the shading does too
        if ax is dd_ax:
            ticks = ticks[ticks <= 0]
        ax.set_yticks(ticks)
        ax.set_ylim(ticks[0], ticks[-1])
    value_ax.tick_params(labelbottom=False)
    long = (daily.index[-1] - daily.index[0]).days > 300
    dd_ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=8))
    dd_ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y' if long else '%b %-d'))
    start, end = pd.Timestamp(summary['purchase_date']), pd.Timestamp(summary['end_date'])
    handles, labels = value_ax.get_legend_handles_labels()
    handles, labels = handles[::-1], labels[::-1]
    if off.any():
        handles.append(plt.Rectangle((0, 0), 1, 1, color=t['band'], lw=0))
        labels.append('Risk-off periods')
    renderer = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(renderer) for ax in (value_ax, dd_ax)]
    left, right = min(b.x0 for b in boxes) / fig.bbox.width, max(b.x1 for b in boxes) / fig.bbox.width
    edge = blended_transform_factory(fig.transFigure, value_ax.transAxes)  # flush with the leftmost label
    for ax, heading in [(value_ax, 'Equity Curve'), (dd_ax, 'Drawdown')]:
        ax.annotate(heading, xy=(left, 1), xycoords=blended_transform_factory(fig.transFigure, ax.transAxes),
                    xytext=(0, px(8)), textcoords='offset points', fontsize=px(16), fontweight='bold', va='bottom')
    legend_lift = px(16) * 2.8  # clears the panel heading
    value_ax.legend(handles, labels, frameon=False, ncol=3, loc='lower left', bbox_to_anchor=(left, 1),
                    bbox_transform=offset_copy(edge, fig=fig, y=legend_lift, units='points'),
                    borderaxespad=0, borderpad=0, handlelength=1.6, columnspacing=1.6)
    lift = legend_lift + px(14) * 2.6
    value_ax.annotate(f'Our strategy and the S&P 500 since purchase on {start:%B} {start.day}, {start.year} '
                      f'({summary["trading_days"]} trading days)', xy=(left, 1), xycoords=edge,
                      xytext=(0, lift), textcoords='offset points', fontsize=px(16), color=t['muted'], va='bottom')
    value_ax.annotate(f'Live performance, updated {end:%B} {end.day}, {end.year}', xy=(left, 1),
                      xycoords=edge, xytext=(0, lift + px(16) * 1.7), textcoords='offset points',
                      fontsize=px(20), fontweight='bold', va='bottom')
    row = blended_transform_factory(fig.transFigure, stats_ax.transAxes)
    header, rows = stats_table(summary)
    columns = [left] + [left + (right - left) * (0.16 + 0.84 * (i + 1) / (len(header) - 1)) for i in range(len(header) - 1)]
    for y, cells, color in [(0.86, header, ink)] + [(y, r, ink) for y, r in zip((0.5, 0.16), rows)]:
        for i, (x, text) in enumerate(zip(columns, cells)):
            stats_ax.text(x, y, text, transform=row, ha='left' if i == 0 else 'right', va='center',
                          fontsize=px(14), color=color, gid=f'fade-stat-{y}-{i}')
    for y, colour, width in [(1.04, ink, 0.8), (0.68, rule, 0.6), (0.33, rule, 0.6), (-0.02, rule, 0.6)]:
        stats_ax.plot([left, right], [y, y], color=colour, lw=width, transform=row, clip_on=False)
    add_hover(fig, value_ax, dd_ax, daily, summary['config']['initial_value'], t)
    fig.savefig(path, facecolor='none', bbox_inches='tight', pad_inches=0.25, metadata={'Date': None})
    plt.close(fig)
    animate(path, t)


def add_hover(fig, value_ax, dd_ax, daily, initial_value, t):
    """Hidden per-day markers: a line through both panels, dots on each series and a label.
    animate() groups each day's pieces with a hit area that reveals them on hover."""
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D
    to_figure = fig.transFigure.inverted()
    top, bottom = value_ax.get_position().y1, dd_ax.get_position().y0
    x0, x1 = value_ax.get_position().x0, value_ax.get_position().x1
    days = list(range(0, len(daily), max(1, len(daily) // MAX_HOVER_POINTS)))
    if days[-1] != len(daily) - 1:
        days.append(len(daily) - 1)
    sign = lambda text: text.replace('-', '−')
    for k, i in enumerate(days):
        day, row = daily.index[i], daily.iloc[i]
        x = to_figure.transform(value_ax.transData.transform((mdates.date2num(day), 0)))[0]
        fig.add_artist(Line2D([x, x], [bottom, top], transform=fig.transFigure, color=t['muted'], lw=0.8,
                              zorder=20, gid=f'hover-line-{k}'))
        for col, color in [('strategy', t['strategy']), ('spy', t['benchmark'])]:
            y = to_figure.transform(value_ax.transData.transform(
                (mdates.date2num(day), 100 * (row[col] / initial_value - 1))))[1]
            fig.add_artist(Line2D([x], [y], transform=fig.transFigure, marker='o', ms=5, color=color,
                                  markeredgecolor=t['background'], markeredgewidth=1, zorder=23,
                                  gid=f'hover-dot-{col}-{k}'))
        lines = [f'{day:%b} {day.day}, {day.year}'] + [
            sign(f'{name}  {row[col] / initial_value - 1:+.1%}  ${row[col]:,.0f}')
            for name, col in [('Our strategy', 'strategy'), ('S&P 500', 'spy')]]
        flip = x > x0 + 0.65 * (x1 - x0)
        fig.text(x - 0.008 if flip else x + 0.008, top - 0.01, '\n'.join(lines), ha='right' if flip else 'left',
                 multialignment='left', va='top', fontsize=px(12), color=t['ink'], linespacing=1.5, zorder=22, gid=f'hover-tip-{k}',
                 bbox={'boxstyle': 'round,pad=0.8', 'facecolor': t['background'], 'edgecolor': t['rule'],
                       'linewidth': 0.8})


# Played once when the page loads: the lines wipe in from the left, then the shading and table fade in.
# GitHub shows SVGs as images, so CSS animation runs but scripts would not.
ANIMATION = '''<style>
g[id^="draw-"] { clip-path: inset(-5% 100% -5% 0); animation: draw 1.8s ease-in-out forwards; }
g[id^="fade-"] { opacity: 0; animation: fade 0.8s ease-out 1.2s forwards; }
@keyframes draw { to { clip-path: inset(-5% 0 -5% 0); } }
@keyframes fade { to { opacity: 1; } }
.hover-day > g { visibility: hidden; }
.hover-day:hover > g { visibility: visible; }
@media (prefers-reduced-motion: reduce) {
  g[id^="draw-"], g[id^="fade-"] { animation: none; clip-path: none; opacity: 1; }
}
</style>
'''


def group_hover(path):
    """Wrap each day's hover markers with a transparent hit area so CSS :hover can reveal them."""
    import xml.etree.ElementTree as ET
    ns = 'http://www.w3.org/2000/svg'
    ET.register_namespace('', ns)
    ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
    tree = ET.parse(path)
    parents = {child: parent for parent in tree.iter() for child in parent}
    days = {}
    for el in tree.iter(f'{{{ns}}}g'):
        found = re.fullmatch(r'hover-[a-z-]+-(\d+)', el.get('id', ''))
        if found:
            days.setdefault(int(found.group(1)), []).append(el)
    lines = {k: [float(v) for v in re.findall(r'-?[\d.]+', next(e for e in els if e.get('id').startswith('hover-line'))
                                                          .find(f'.//{{{ns}}}path').get('d'))] for k, els in days.items()}
    xs = [lines[k][0] for k in sorted(days)]
    edges = [xs[0]] + [(a + b) / 2 for a, b in zip(xs, xs[1:])] + [xs[-1]]
    for k in sorted(days):
        els = days[k]
        parent = parents[els[0]]
        group = ET.Element(f'{{{ns}}}g', {'class': 'hover-day'})
        _, y_bottom, _, y_top = lines[k]
        group.append(ET.Element(f'{{{ns}}}rect', {
            'x': f'{edges[k]:.3f}', 'y': f'{min(y_top, y_bottom):.3f}', 'width': f'{max(edges[k + 1] - edges[k], 1):.3f}',
            'height': f'{abs(y_bottom - y_top):.3f}', 'fill': '#000', 'fill-opacity': '0', 'pointer-events': 'all'}))
        parent.insert(list(parent).index(els[0]), group)
        for el in els:
            parents[el].remove(el)
            group.append(el)
    tree.write(path, encoding='unicode')


def animate(path, t):
    """Add the animation, GitHub's font stack and the background."""
    group_hover(path)
    svg = Path(path).read_text()
    svg = re.sub(r"font-family: *'?[^;\"]*", f'font-family: {GITHUB_FONTS}', svg)
    width, height = map(float, re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg).groups())
    frame = f'<rect width="{width:g}" height="{height:g}" fill="{t["background"]}"/>\n'
    head = svg.index('>', svg.index('<svg')) + 1
    Path(path).write_text(svg[:head] + '\n' + ANIMATION + frame + svg[head:])


def stats_table(summary):
    """Header and rows for the table under the chart."""
    pct = lambda v: f'{v:+.1%}'.replace('-', '−')
    rows = []
    for name, col in [('Our strategy', 'strategy'), ('S&P 500', 'spy')]:
        m = summary[col]
        rows.append([name, pct(m['total_return']), f'{m["sharpe"]:.2f}'.replace('-', '−'),
                     '—' if col == 'spy' else f'{m["beta"]:.2f}', '—' if col == 'spy' else pct(m['alpha_period']),
                     f'{m["max_drawdown"]:.1%}'.replace('-', '−'), f'${m["ending_value"]:,.0f}'])
    return ['', 'Return', 'Sharpe', 'Beta', 'Alpha', 'Max drawdown', 'Portfolio value'], rows


def latest_close(benchmark):
    """Most recent completed daily close; today's bar counts only after 16:15 New York time."""
    import yfinance as yf
    from datetime import datetime
    from zoneinfo import ZoneInfo
    now = datetime.now(ZoneInfo('America/New_York'))
    bars = yf.download(benchmark, period='10d', auto_adjust=True, progress=False)
    days = [d.date() for d in bars.index]
    if days and days[-1] == now.date() and (now.hour, now.minute) < (16, 15):
        days = days[:-1]
    if not days:
        raise ValueError('No recent benchmark bars from Yahoo')
    return days[-1].isoformat()



def run(cfg, redraw=False):
    ledger = pd.read_csv(ROOT / cfg['returns_file'], index_col='date', parse_dates=['date'])
    state_path, out = ROOT / cfg['state_file'], ROOT / cfg['output_dir']
    daily_path = out / 'daily_value.csv'
    out.mkdir(parents=True, exist_ok=True)
    if state_path.exists():
        state = json.loads(state_path.read_text())
        rows = pd.read_csv(daily_path).to_dict('records')
    else:
        state = initial_state(cfg, ledger)
        rows = [row(pd.Timestamp(cfg['purchase_date']), state)]
    new_days = ledger.index[ledger.index > pd.Timestamp(state['last_date'])]
    for day in new_days:
        previous = pd.Timestamp(state['last_date'])
        step(day, previous, ledger, state, cfg)
        rows.append(row(day, state))
    print(f'PROCESSED {len(new_days)} new day(s); state through {state["last_date"]}', flush=True)
    charts = {theme: out / f'performance{"" if theme == "light" else "-" + theme}.svg' for theme in THEMES}
    if not len(new_days) and state_path.exists() and all(c.exists() for c in charts.values()) and not redraw:
        print('No new days; outputs left unchanged (use --redraw to rebuild them).', flush=True)
        return json.loads((out / 'summary.json').read_text())
    state_path.write_text(json.dumps(state, indent=2) + '\n')
    daily = pd.DataFrame(rows)
    daily.to_csv(daily_path, index=False)
    daily = daily.assign(date=pd.to_datetime(daily.date)).set_index('date')

    summary = {'purchase_date': cfg['purchase_date'], 'end_date': state['last_date'],
               'trading_days': len(daily) - 1,
               **{col: metrics(daily[col], daily.spy, cfg) for col in ['strategy', 'no_overlay', 'spy']},
               'risk_off_now': bool(state['risk_off']), 'weights_file': state['weights_file'],
               'next_rebalance': state['next_rebalance'], 'reviews': state['reviews'],
               'rebalances': state['rebalances'], 'events': state['events'],
               'statistics': statistics(daily, cfg), 'config': cfg}
    summary['excess_return_vs_spy'] = summary['strategy']['total_return'] - summary['spy']['total_return']
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    weights = read_weights(state['weights_file'])
    book = state['strategy']['positions']
    total = sum(book.values()) + state['strategy']['cash']
    positions = pd.DataFrame({'ticker': list(book) + ['cash'], 'value': list(book.values()) + [state['strategy']['cash']]})
    positions['sector'] = positions.ticker.map(weights.sector).fillna('Parking or cash')
    positions['weight'] = positions.value / total
    positions.sort_values('value', ascending=False).round(6).to_csv(out / 'positions.csv', index=False)
    for theme, chart in charts.items():
        plot(daily, chart, summary, theme)
    s, b = summary['strategy'], summary['spy']
    print(f"{cfg['purchase_date']} to {state['last_date']}: strategy {s['total_return']:+.2%} "
          f"(${s['ending_value']:,.0f}), SPY {b['total_return']:+.2%} (${b['ending_value']:,.0f}), "
          f"risk-off now: {state['risk_off']}")
    for r in state['reviews']:
        print(f"review {r['review_date']}: score {r['score']:.4f}, enter <= {r['enter_threshold']:.4f}, "
              f"exit >= {r['exit_threshold']:.4f}, risk-off {r['risk_off_before']} -> {r['risk_off_after']}")
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--config', required=True)
    ap.add_argument('--update', action='store_true', help='append returns through the latest completed close')
    ap.add_argument('--redraw', action='store_true', help='rebuild summary, positions and chart with no new days')
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.update:
        append_returns(cfg, latest_close(cfg['benchmark']))
    run(cfg, args.redraw)
