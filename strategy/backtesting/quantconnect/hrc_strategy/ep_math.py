"""Allocation helpers for QuantConnect."""
# Source: sector-allocation/sector_allocation.py
# SHA256: cdead5d63d4b1ceaee4273f8ab345a1f706a9c04e93460b890aef9b68beacdd6
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from arch import arch_model

def views_to_constraints(X: pd.DataFrame, views, vol_fix=None, *, settings):
    """Every view becomes a row a with a @ q (=|<=) b."""
    cols = list(X.columns)
    T = len(X)
    prior_mu = X.mean()
    pinned_mu = {v[1]: v[2] / settings['allocation']['periods_per_year'] for v in views if v[0] == 'mean'}
    vol_fix = vol_fix or {}
    A_eq, b_eq, A_in, b_in = ([], [], [], [])
    for v in views:
        kind = v[0]
        if kind == 'tail_rel>=':
            _, a, b, cond, frac, delta = v
            tail = (X[cond] <= X[cond].quantile(frac)).values
            A_in.append(-(tail * (X[a] - X[b] - delta)).values)
            b_in.append(0.0)
            continue
        if kind == 'event>=':
            _, signs, mult = v
            ev = np.all([(np.sign(X[s]) == sg).values for s, sg in signs.items()], axis=0)
            A_in.append(-ev.astype(float))
            b_in.append(-mult * ev.mean())
            continue
        if kind == 'tail_mean<=':
            _, s, frac = v
            tail = (X[s] <= X[s].quantile(frac)).values
            A_in.append((tail * (X[s] - X[s][tail].mean())).values)
            b_in.append(0.0)
            continue
        if kind == 'corr>=':
            _, a, b = v
            rho = np.corrcoef(X[a], X[b])[0, 1]
            if a not in pinned_mu or b not in pinned_mu or a not in vol_fix or (b not in vol_fix):
                raise ValueError(f'corr view {a}/{b} needs pinned means and vols (stage 2)')
            A_in.append(-(X[a] * X[b]).values)
            b_in.append(-(rho * vol_fix[a] * vol_fix[b] + pinned_mu[a] * pinned_mu[b]))
            continue
        if kind == 'mean':
            A_eq.append(X[v[1]].values)
            b_eq.append(v[2] / settings['allocation']['periods_per_year'])
        elif kind == 'mean>=':
            A_in.append(-X[v[1]].values)
            b_in.append(-v[2] / settings['allocation']['periods_per_year'])
        elif kind == 'mean<=':
            A_in.append(X[v[1]].values)
            b_in.append(v[2] / settings['allocation']['periods_per_year'])
        elif kind == 'rel>=':
            A_in.append(-(X[v[1]] - X[v[2]]).values)
            b_in.append(-v[3] / settings['allocation']['periods_per_year'])
        elif kind == 'vol':
            m = pinned_mu.get(v[1], prior_mu[v[1]])
            if any((w[0] in ('mean>=', 'mean<=') and w[1] == v[1] for w in views)):
                raise ValueError(f'{v[1]}: a vol view needs an equality mean view, not a bound')
            if v[1] not in pinned_mu:
                A_eq.append(X[v[1]].values)
                b_eq.append(m)
            A_eq.append(((X[v[1]] - m) ** 2).values)
            b_eq.append(v[2] ** 2 / settings['allocation']['periods_per_year'])
        else:
            raise ValueError(f'unknown view kind {kind}')
        assert all((s in cols for s in v[1:3] if isinstance(s, str))), v
    to_arr = lambda a: np.array(a) if a else np.zeros((0, T))
    return (to_arr(A_eq), np.array(b_eq), to_arr(A_in), np.array(b_in))

def entropy_pooling(p, A_eq, b_eq, A_in, b_in, *, settings):
    """min_q sum q log(q/p) s.t."""
    if len(b_in) + len(b_eq) == 0:
        return (p.copy(), None)
    n_in = len(b_in)
    A = np.vstack([A_in, A_eq]) if n_in else A_eq
    b = np.concatenate([b_in, b_eq])
    if not np.isfinite(A).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite entropy-pooling constraint')
    for row, target, inequality in zip(A, b, [True] * n_in + [False] * len(b_eq)):
        if inequality and row.min() > target + 1e-10 or (not inequality and (row.min() > target + 1e-10 or row.max() < target - 1e-10)):
            raise ValueError('Entropy view lies outside scenario support')
    constant = A.std(axis=1) <= 1e-14
    if constant.any():
        feasible = np.array([row[0] <= target + 1e-10 if i < n_in else abs(row[0] - target) <= 1e-10 for i, (row, target) in enumerate(zip(A, b))])
        if np.any(constant & ~feasible):
            raise ValueError('Infeasible deterministic entropy constraint')
        keep_in = ~constant[:n_in]
        keep_eq = ~constant[n_in:]
        return entropy_pooling(p, A_eq[keep_eq], b_eq[keep_eq], A_in[keep_in], b_in[keep_in], settings=settings)
    scale = A.std(axis=1, keepdims=True)
    A, b = (A / scale, b / scale.ravel())
    log_p = np.log(p)

    def q_of(x):
        z = log_p - A.T @ x
        z -= z.max()
        w = np.exp(z)
        return (w / w.sum(), z)

    def neg_dual(x):
        q, z = q_of(x)
        log_Z = np.log(np.exp(z).sum()) + (log_p - A.T @ x).max()
        G = -log_Z - x @ b
        return (-G, -(A @ q - b))
    bounds = [(0, None)] * n_in + [(None, None)] * len(b_eq)
    o=settings['allocation']['optimizer']
    options={'maxiter':o['entropy_max_iterations'],'ftol':o['entropy_ftol'],
             'gtol':o['entropy_gtol'],'maxls':o['entropy_max_line_search']}
    res = minimize(neg_dual, np.zeros(len(b)), jac=True, method='L-BFGS-B', bounds=bounds, options=options)
    if not res.success:
        # Deterministic restart from the last iterate, keeping the same dual.
        res = minimize(neg_dual, res.x, jac=True, method='L-BFGS-B', bounds=bounds, options=options)
    return (q_of(res.x)[0], res)

def weighted_moments(X: pd.DataFrame, q, *, settings):
    mu = X.values.T @ q
    D = X.values - mu
    cov = (D * q[:, None]).T @ D
    mu_a = pd.Series(mu * settings['allocation']['periods_per_year'], X.columns)
    cov_a = pd.DataFrame(cov * settings['allocation']['periods_per_year'], X.columns, X.columns)
    return (mu_a, cov_a)

def feasible_start(bounds, rng=None):
    """Floors plus the leftover budget spread (evenly, or randomly) up to each cap."""
    lo, hi = np.array(bounds).T
    if not np.isfinite(lo).all() or not np.isfinite(hi).all() or (lo<0).any() or (hi<lo).any() or lo.sum()>1+1e-12 or hi.sum()<1-1e-12:
        raise ValueError('Infeasible/nonfinite sector starting bounds')
    w = lo.copy()
    share = np.ones(len(w)) if rng is None else rng.dirichlet(np.ones(len(w)))
    while 1 - w.sum() > 1e-12:
        room = hi - w
        if np.sum(share*(room>0))<=0:
            raise ValueError('Sector starting bounds have no remaining capacity')
        add = np.minimum(room, (1 - w.sum()) * share * (room > 0) / (share * (room > 0)).sum())
        w += add
    return w

def max_sharpe(mu, cov, rf, bounds):
    starts = [feasible_start(bounds)] + [feasible_start(bounds, np.random.default_rng(i)) for i in range(15)]
    best = None
    for w0 in starts:
        res = minimize(lambda w: -(w @ mu - rf) / np.sqrt(w @ cov @ w), w0, bounds=bounds, constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}], method='SLSQP', options={'maxiter': 1000, 'ftol': 1e-12})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    return None if best is None else best.x

def fit_sector_garch(daily: pd.DataFrame, market: pd.Series, rf: float, *, settings):
    """One GARCH(1,1)-t per sector."""
    sleeves = list(daily.columns)
    params, resid_std, sig2_next, rows = ({}, {}, {}, [])
    m = market.reindex(daily.index)
    if m.isna().any() or not np.isfinite(m).all() or m.var() <= 0:
        raise ValueError('Invalid aligned market history; no missing-return substitution')
    for s_ in sleeves:
        fit = arch_model(daily[s_] * 100, mean='Constant', vol='GARCH', p=1, q=1, dist='t').fit(disp='off')
        if fit.convergence_flag != 0:
            fit = arch_model(daily[s_] * 100, mean='Constant', vol='GARCH', p=1, q=1, dist='t').fit(disp='off', show_warning=False, options={'maxiter': settings['allocation']['garch_max_iterations']})
        if fit.convergence_flag != 0 or not np.isfinite(fit.params.to_numpy()).all():
            raise RuntimeError('GARCH did not converge for sleeve ' + str(s_))
        p = fit.params
        om, al, be = (p['omega'] / 10000.0, p['alpha[1]'], p['beta[1]'])
        sd = fit.conditional_volatility / 100
        eps = fit.resid / 100
        if not np.isfinite(sd).all() or (sd <= 0).any() or (not np.isfinite(eps).all()):
            raise RuntimeError('Invalid fitted GARCH volatility/residuals for sleeve ' + str(s_))
        resid_std[s_] = eps / sd
        sig2_next[s_] = om + al * eps.iloc[-1] ** 2 + be * sd.iloc[-1] ** 2
        fitted_persistence = al + be
        fitted_lr_vol = np.sqrt(om / max(1 - al - be, 1e-06) * settings['trading_days_per_year'])
        if al + be > settings['allocation']['garch_max_persistence']:
            al, be = (al * settings['allocation']['garch_max_persistence'] / (al + be), be * settings['allocation']['garch_max_persistence'] / (al + be))
        om = daily[s_].var() * (1 - al - be)
        params[s_] = (om, al, be)
        lr = om / (1 - al - be)
        e_sig2 = lr + (al + be) ** np.arange(settings['trading_days_per_year']) * (sig2_next[s_] - lr)
        garch_1y_vol = np.sqrt(e_sig2.mean() * settings['trading_days_per_year'])
        beta_mkt = np.cov(daily[s_], m)[0, 1] / m.var()
        hist_mu = p['mu'] / 100 * settings['trading_days_per_year']
        capm_mu = rf + beta_mkt * settings['allocation']['equity_risk_premium']
        rows.append({'sleeve': s_, 'alpha': al, 'beta': be, 'persistence': al + be, 'fitted_persistence': fitted_persistence, 'nu': p['nu'], 'fitted_long_run_vol': fitted_lr_vol, 'long_run_vol': np.sqrt(om / (1 - al - be) * settings['trading_days_per_year']), 'current_vol': np.sqrt(sig2_next[s_] * settings['trading_days_per_year']), 'garch_1y_vol': garch_1y_vol, 'market_beta': beta_mkt, 'hist_mu': hist_mu, 'capm_mu': capm_mu})
    info = pd.DataFrame(rows).set_index('sleeve')
    Z = pd.DataFrame(resid_std).dropna()
    Z = (Z - Z.mean()) / Z.std()
    ann_mu = info['capm_mu'] if settings['allocation']['sector_drift'] == 'capm' else info['hist_mu']
    model = {'omega': np.array([params[s_][0] for s_ in sleeves]), 'alpha': np.array([params[s_][1] for s_ in sleeves]), 'beta': np.array([params[s_][2] for s_ in sleeves]), 'sig2_0': np.array([sig2_next[s_] for s_ in sleeves]), 'Z': Z[sleeves].values, 'mu_d': ann_mu[sleeves].values / settings['trading_days_per_year']}
    calibrate_correlation(model, np.corrcoef(daily[sleeves].values.T), settings=settings)
    return (model, info)

def _nearest_corr(C, *, settings):
    vals, vecs = np.linalg.eigh((C + C.T) / 2)
    C = vecs @ np.diag(np.maximum(vals, settings['allocation']['correlation_eigenvalue_floor'])) @ vecs.T
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)

def _recolour(Z, C_new, *, settings):
    source = _nearest_corr(np.corrcoef(Z.T), settings=settings)
    target = _nearest_corr(C_new, settings=settings)
    Lz = np.linalg.cholesky(source)
    return Z @ np.linalg.inv(Lz).T @ np.linalg.cholesky(target).T

def calibrate_correlation(model, target, *, settings):
    """Damped fixed-point iteration; keeps whichever recolouring got closest."""
    iters = settings['allocation']['correlation_iterations']
    n = settings['allocation']['correlation_paths']
    step = settings['allocation']['correlation_step']
    Z0 = model['Z']
    k = len(target)
    iu = np.triu_indices(k, 1)
    C_adj, best = (target.copy(), (np.inf, None))
    for it in range(iters):
        Z = _recolour(Z0, C_adj, settings=settings)
        model['Z'] = Z
        R = np.zeros((n, k))
        for r in simulate_days(model, n, settings['trading_days_per_year'], chunk_id=10000 + it, settings=settings):
            R += np.log1p(r)
        err = target - np.corrcoef(np.expm1(R).T)
        if not np.isfinite(err).all():
            raise RuntimeError('Nonfinite annual correlation calibration; inspect sector data')
        max_err = np.abs(err[iu]).max()
        if max_err < best[0]:
            best = (max_err, Z)
        if max_err < 0.03:
            break
        A = np.clip(C_adj + step * err, -0.99, 0.99)
        np.fill_diagonal(A, 1.0)
        C_adj = _nearest_corr(A, settings=settings)
    if best[1] is None:
        raise RuntimeError('No finite annual correlation calibration candidate')
    model['Z'] = best[1]
    print(f'  correlation calibration: max |sim - realised| = {best[0]:.3f} after {it + 1} rounds')

def simulate_days(model, n, days, chunk_id, *, settings):
    """Yield one (n x sectors) array of simple daily returns per simulated day."""
    rng = np.random.default_rng([settings['allocation']['sector_seed'], chunk_id])
    om, al, be, Z = (model['omega'], model['alpha'], model['beta'], model['Z'])
    mu_early, mu_late = (model['mu_d'], model.get('mu_d_late', model['mu_d']))
    sig2 = np.tile(model['sig2_0'], (n, 1))
    for t in range(days):
        mu_d = mu_early if t < settings['trading_days_per_year'] else mu_late
        eps = np.sqrt(sig2) * Z[rng.integers(0, len(Z), n)]
        yield np.maximum(mu_d + eps, -0.99)
        sig2 = om + al * eps ** 2 + be * sig2

def chunks(*, settings):
    for c, start in enumerate(range(0, settings['allocation']['sector_paths'], settings['allocation']['sector_chunk'])):
        yield (c, min(settings['allocation']['sector_chunk'], settings['allocation']['sector_paths'] - start))

def year1_scenarios(model, sleeves, *, settings):
    """Prior scenarios: compounded year-1 return of every sector on every path."""
    out = []
    for c, n in chunks(settings=settings):
        log_g = np.zeros((n, len(sleeves)))
        for r in simulate_days(model, n, settings['trading_days_per_year'], c, settings=settings):
            log_g += np.log1p(r)
        out.append(np.expm1(log_g))
    return pd.DataFrame(np.vstack(out), columns=sleeves)


RELEASE_ID = '2026-11-30-identity-bridge2'
