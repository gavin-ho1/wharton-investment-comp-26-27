"""Dated fundamentals, the initial hard screen, then cross-sectional factor ranks."""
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


def features(data, sid, date):
    cfg = data.cfg
    s, r = cfg['screen'], cfg['ranking']
    f = data.statements(sid, date)
    annual = f[f.period_type == 'annual'].tail(max(s['annual_years'], r['cagr_target_years']) + 1).copy()
    quarterly = f[f.period_type == 'quarterly'].tail(8)
    if len(annual) < s['annual_years'] + 1 or len(quarterly) != 8:
        raise ValueError('insufficient annual/quarterly point-in-time statements')
    if not annual.period_end.diff().dropna().dt.days.between(300, 430).all() or not quarterly.period_end.diff().dropna().dt.days.between(60, 120).all():
        raise ValueError('nonconsecutive reporting periods; partial TTM is prohibited')
    if (date - quarterly.period_end.iloc[-1]).days > s['max_fundamental_age_days']:
        raise ValueError('stale quarterly fundamentals')
    if (date - annual.period_end.iloc[-1]).days > s['max_fundamental_age_days']:
        raise ValueError('stale annual fundamentals')
    if (quarterly.capital_expenditures > 0).any() or (annual.capital_expenditures > 0).any():
        raise ValueError('capital expenditures must use the negative cash-outflow convention')
    p = data.history(sid, date)
    if date not in p.index or p.loc[date, 'terminal'] or not p.loc[date, 'tradable']:
        raise ValueError('no tradable decision-date observation')
    cap = float(p.loc[date, 'market_cap_usd'])
    q = quarterly.tail(4)
    required = ['revenue', 'net_income', 'normalized_net_income', 'gross_profit', 'operating_cash_flow', 'capital_expenditures', 'ebitda']
    if q[required].isna().any().any():
        raise ValueError('incomplete TTM inputs (including normalized earnings)')
    ttm = q[required].sum()
    if quarterly.iloc[:4].revenue.isna().any():
        raise ValueError('incomplete prior-year revenue')
    last, prior = quarterly.iloc[-1], quarterly.iloc[-5]
    avg_assets = (last.assets + prior.assets) / 2
    annual_roe = annual.normalized_net_income / ((annual.equity + annual.equity.shift(1)) / 2)
    annual_margin = (annual.operating_cash_flow + annual.capital_expenditures) / annual.revenue
    yearly_roe = annual_roe.tail(s['annual_years'])
    yearly_margin = annual_margin.tail(s['annual_years'])
    if not np.isfinite(yearly_roe).all() or not np.isfinite(yearly_margin).all() or (annual.equity <= 0).any() or (annual.revenue <= 0).any():
        raise ValueError('incomplete/invalid five-year ROE or FCF margins')
    # EPS are as reported in units at eps_basis_date. Adjust only for splits known by cutoff.
    annual['split_adjusted_eps'] = [row.diluted_eps / p.loc[p.index > row.eps_basis_date, 'split_factor'].prod()
                                    for row in annual.itertuples()]
    growth = annual.tail(r['cagr_target_years'] + 1)
    fcf = ttm.operating_cash_flow + ttm.capital_expenditures
    values = dict(
        normalized_roe_5y=float(yearly_roe.mean()), fcf_margin_1y=ratio(fcf, ttm.revenue),
        fcf_margin_5y=float(yearly_margin.mean()), equity_multiplier=ratio(last.assets, last.equity),
        debt_equity=ratio(last.total_debt, last.equity),
        quick_ratio=ratio(last.current_assets - last.inventory, last.current_liabilities),
        normalized_pe=ratio(cap, ttm.normalized_net_income),
        revenue_growth_1y=ratio(ttm.revenue, quarterly.iloc[:4].revenue.sum()) - 1,
        market_cap_usd=cap, earnings_yield=ratio(ttm.net_income, cap), fcf_yield=ratio(fcf, cap),
        price_tangible_book=ratio(cap, last.tangible_book),
        revenue_cagr=cagr(growth.revenue, growth.period_end, r['cagr_min_years']),
        eps_cagr=cagr(growth.split_adjusted_eps, growth.period_end, r['cagr_min_years']),
        roa=ratio(ttm.net_income, last.assets), gross_profitability=ratio(ttm.gross_profit, last.assets),
        gross_margin=ratio(ttm.gross_profit, ttm.revenue),
        sloan_accruals=ratio(ttm.net_income - ttm.operating_cash_flow, avg_assets),
        net_debt_ebitda=ratio(last.total_debt - last.cash - last.short_term_investments, ttm.ebitda))
    market = data.benchmark.loc[:date, 'close_tri']
    price = p.close_tri.reindex(market.index)
    # No forward filling or squeezing gaps into artificial multi-day observations.
    stock_log = np.log(price / price.shift(1))
    market_log = np.log(market / market.shift(1))
    monthly_s = price.groupby(price.index.to_period('M')).last()
    monthly_m = market.groupby(market.index.to_period('M')).last()
    monthly_simple_s, monthly_simple_m = monthly_s.pct_change(fill_method=None), monthly_m.pct_change(fill_method=None)
    values['screen_beta'] = beta(monthly_simple_s, monthly_simple_m, s['beta_months'])
    values['beta'] = beta(np.log(monthly_s / monthly_s.shift(1)), np.log(monthly_m / monthly_m.shift(1)), r['beta_months'])
    window = price.tail(r['momentum_lookback_days'] + 1)
    if len(window) != r['momentum_lookback_days'] + 1 or window.isna().any():
        raise ValueError('insufficient contiguous momentum history')
    values['momentum'] = float(window.iloc[-1 - r['momentum_skip_days']] / window.iloc[0] - 1)
    residual = pd.concat([stock_log, market_log], axis=1).tail(r['idiosyncratic_days'])
    if len(residual) != r['idiosyncratic_days'] or residual.isna().any().any():
        raise ValueError('insufficient contiguous residual-volatility history')
    b = beta(residual.iloc[:, 0], residual.iloc[:, 1], len(residual))
    values['idiosyncratic_volatility'] = float((residual.iloc[:, 0] - b * residual.iloc[:, 1]).std(ddof=1) * np.sqrt(cfg['accounting']['trading_days_per_year']))
    sharpe = stock_log.tail(r['sharpe_days'])
    if len(sharpe) != r['sharpe_days'] or sharpe.isna().any():
        raise ValueError('insufficient contiguous two-year Sharpe history')
    # Same log-return Sharpe convention as the stock model, with date-known RF, fixed two-year window.
    days = cfg['accounting']['trading_days_per_year']
    values['sharpe'] = ratio(sharpe.mean() * days - data.rf(date), sharpe.std(ddof=1) * np.sqrt(days))
    drawdown = price.tail(r['drawdown_days'])
    if len(drawdown) != r['drawdown_days'] or drawdown.isna().any():
        raise ValueError('insufficient contiguous drawdown history')
    values['max_drawdown'] = float((drawdown / drawdown.cummax() - 1).min())
    values['latest_release'] = str(f.available_at.max())
    values['source_ids'] = '|'.join(sorted(set(annual.source_id) | set(quarterly.source_id)))
    return values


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
    quant = z[quant_names].mul(pd.Series(r['quant_weights'])).sum(axis=1, min_count=len(quant_names))
    result = frame.copy()
    result['fundamental_score'], result['quant_score'] = fundamental, quant
    result['final_score'] = r['fundamental_weight'] * fundamental + r['quant_weight'] * quant
    result = result[result.final_score.notna()].reset_index().sort_values(['final_score', 'security_id'], ascending=[False, True])
    return result.drop_duplicates('company_id', keep='first').set_index('security_id')


def select(data, date):
    universe = data.universe(date)
    rows, exclusions = [], []
    for sid, meta in universe.iterrows():
        try:
            v = features(data, sid, date)
        except ValueError as exc:
            exclusions.append({'security_id': sid, 'reason': str(exc)})
            continue
        failures = screen_failures(v, data.cfg['screen'])
        if failures:
            exclusions.append({'security_id': sid, 'reason': '; '.join(failures)})
        else:
            # Explicit implementability filter; it uses only history known at this date.
            ac = data.cfg['allocation']
            start = date - pd.DateOffset(years=ac['holding_lookback_years'])
            dates = data.calendar[(data.calendar >= start) & (data.calendar <= date)]
            history = data.history(sid, date).close_tri.reindex(dates)
            if len(dates) < ac['min_observations'] or history.notna().mean() < ac['min_history_fraction']:
                exclusions.append({'security_id': sid, 'reason': 'insufficient trailing holding-allocation history'})
                continue
            rows.append({'security_id': sid, 'company_id': meta.company_id, 'ticker': meta.ticker, 'sector': meta.sector, **v})
    if not rows:
        raise ValueError(f'{date.date()}: no stocks pass the historical screen')
    scores = rank(pd.DataFrame(rows).set_index('security_id'), data.cfg)
    selected = scores.head(data.cfg['ranking']['top_n'])
    if len(selected) != data.cfg['ranking']['top_n']:
        raise ValueError(f'{date.date()}: only {len(selected)} rankable companies; need {data.cfg["ranking"]["top_n"]}')
    return selected, scores, pd.DataFrame(exclusions, columns=['security_id', 'reason'])
