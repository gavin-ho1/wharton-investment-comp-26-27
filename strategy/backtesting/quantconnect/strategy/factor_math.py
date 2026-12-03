"""Allocation helpers for QuantConnect."""
# Source: backtesting/selection.py
# SHA256: 1ce44c661fc044f06de2afc8d3b96c5d1b9edcb8ce241cdc1aa46ff6397c530a
import numpy as np
import pandas as pd


def ratio(a, b):
    return float(a / b) if np.isfinite(a) and np.isfinite(b) and b > 0 else np.nan


def beta(stock, market, months):
    pair = pd.concat([stock, market], axis=1).tail(months)
    if len(pair) != months or pair.isna().any().any() or pair.iloc[:, 1].var() <= 0:
        return np.nan
    return float(pair.cov().iloc[0, 1] / pair.iloc[:, 1].var())


def cagr(series, dates, minimum):
    years = (dates.iloc[-1] - dates.iloc[0]).days / 365.25
    if years < minimum or series.iloc[0] <= 0 or series.iloc[-1] <= 0:
        return np.nan
    return float((series.iloc[-1] / series.iloc[0]) ** (1 / years) - 1)


def screen_failures(v, s):
    checks = [('normalized_roe_5y', 'min', s['normalized_roe_5y_min']),
              ('fcf_margin_1y', 'min', s['fcf_margin_1y_min']), ('fcf_margin_5y', 'min', s['fcf_margin_5y_min']),
              ('equity_multiplier', 'max', s['equity_multiplier_max']), ('debt_equity', 'max', s['debt_equity_max']),
              ('quick_ratio', 'min', s['quick_ratio_min']), ('quick_ratio', 'max', s['quick_ratio_max']),
              ('screen_beta', 'min', s['beta_min']), ('screen_beta', 'max', s['beta_max']),
              ('normalized_pe', 'min', s['normalized_pe_min']), ('normalized_pe', 'max', s['normalized_pe_max']),
              ('revenue_growth_1y', 'min', s['revenue_growth_1y_min']), ('market_cap_usd', 'min', s['market_cap_min_usd'])]
    return [f'{key} must be strictly {">" if kind == "min" else "<"} {bound}'
            for key, kind, bound in checks if not np.isfinite(v[key]) or (v[key] <= bound if kind == 'min' else v[key] >= bound)]


def rank(frame, cfg):
    r = cfg['ranking']
    z = pd.DataFrame(index=frame.index)
    for name, direction in r['directions'].items():
        col = frame[name].replace([np.inf, -np.inf], np.nan)
        col = col.clip(col.quantile(r['winsor_lower']), col.quantile(r['winsor_upper']))
        sd = col.std(ddof=0)
        z[name] = direction * (col - col.mean()) / sd if sd > 0 else col * 0
    total = pd.Series(0.0, index=frame.index)
    weight = total.copy()
    for category, members in r['categories'].items():
        ok = z[members].notna().sum(axis=1) >= r['min_metrics_per_category']
        total += z[members].mean(axis=1).fillna(0) * r['category_weights'][category] * ok
        weight += r['category_weights'][category] * ok
    fundamental = (total / weight.replace(0, np.nan)).clip(-r['fundamental_clip'], r['fundamental_clip'])
    members = sum(r['categories'].values(), [])
    fundamental[z[members].notna().sum(axis=1) < r['min_fundamental_metrics']] = np.nan
    quant_names = list(r['quant_weights'])
    # All five quant factors are required for this documented replay.
    quant = z[quant_names].mul(pd.Series(r['quant_weights'])).sum(axis=1, min_count=len(quant_names))
    result = frame.copy()
    result['fundamental_score'], result['quant_score'] = fundamental, quant
    result['final_score'] = r['fundamental_weight'] * fundamental + r['quant_weight'] * quant
    result = result[result.final_score.notna()].reset_index().sort_values(['final_score', 'security_id'], ascending=[False, True])
    return result.drop_duplicates('company_id', keep='first').set_index('security_id')
