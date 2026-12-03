"""EP sleeve budgets, followed by ONE joint Bates/Jorion optimization."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import ep_math as ep
import bs_math as bs


def annual_bayes_stein(mu,cov,daily_observations,trading_days,method):
    shrunk,target,phi=bs.bayes_stein(mu/trading_days,cov/trading_days,daily_observations,method)
    return shrunk*trading_days,target*trading_days,phi


def joint_allocation(mu, cov, labels, budgets, limits, floor, optimizer):
    names = mu.index
    labels = labels.reindex(names)
    if labels.isna().any() or set(labels) != set(budgets.index):
        raise ValueError('Sleeve labels and budgets must match')
    if abs(budgets.sum()-1) > 1e-9 or (budgets < 0).any():
        raise ValueError('Budgets must be nonnegative and sum to one')
    S = cov.loc[names, names].to_numpy()
    if not np.isfinite(S).all() or np.linalg.eigvalsh(S).min() <= 0:
        raise ValueError('Joint covariance must be finite positive definite')
    A = np.array([(labels == s).to_numpy(float) for s in budgets.index])
    lo = np.zeros(len(names)); hi = limits.reindex(names).to_numpy(float)
    x0 = np.zeros(len(names))
    for sector, budget in budgets.items():
        mask = (labels == sector).to_numpy()
        n = mask.sum()
        lo[mask] = np.minimum(floor.reindex(names).to_numpy()[mask], .90*budget/n)
        if hi[mask].sum() < budget-1e-9 or lo[mask].sum() > budget+1e-9:
            raise ValueError('Infeasible joint position bounds: '+sector)
        x0[mask] = lo[mask]
        while budget-x0[mask].sum() > 1e-12:
            room = hi[mask]-x0[mask]
            if room.max() < 1e-14:
                raise ValueError('No feasible starting allocation')
            x0[mask] += (budget-x0[mask].sum())*room/room.sum()
    m = mu.to_numpy()
    def fun(w):
        return -(m @ w)/np.sqrt(w @ S @ w)
    def jac(w):
        sd = np.sqrt(w @ S @ w)
        return -m/sd + (m @ w)*(S @ w)/sd**3
    tolerance=optimizer['constraint_tolerance']
    rng=np.random.default_rng(optimizer['seed'])
    messages=[]
    for attempt in range(optimizer['joint_attempts']):
        if attempt:
            x0=lo.copy()
            for sector,budget in budgets.items():
                mask=(labels==sector).to_numpy()
                while budget-x0[mask].sum()>1e-12:
                    room=hi[mask]-x0[mask]
                    share=room*rng.uniform(.1,1.,mask.sum())
                    x0[mask]+=np.minimum(room,(budget-x0[mask].sum())*share/share.sum())
        result = minimize(fun, x0, jac=jac, method='SLSQP', bounds=list(zip(lo,hi)),
            constraints=[{'type':'eq','fun':lambda w:A@w-budgets.to_numpy(),'jac':lambda w:A}],
            options={'maxiter':optimizer['joint_max_iterations'],'ftol':optimizer['joint_ftol']})
        w=result.x
        feasible=(np.isfinite(w).all() and np.max(np.abs(A@w-budgets.to_numpy()))<=tolerance
                  and np.all(w>=lo-tolerance) and np.all(w<=hi+tolerance))
        if result.success and feasible:
            out=pd.Series(w,index=names)
            out.attrs['optimizer_attempts']=attempt+1
            return out
        messages.append(str(result.message))
    raise RuntimeError('Joint optimization failed after deterministic retries: '+'; '.join(messages))


def allocate(prices, labels, proxy_names, market, rf, cutoff, cfg):
    a, td = cfg['allocation'], cfg['trading_days_per_year']
    if prices.index.max() >= cutoff or market.index.max() >= cutoff:
        raise ValueError('Allocation received data at/after decision cutoff')
    if prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
        raise ValueError('Price history must have unique increasing timestamps')
    returns = prices.pct_change(fill_method=None)
    sample = returns.loc[returns.index >= cutoff-pd.DateOffset(years=a['holding_lookback_years'])].dropna()
    if len(sample)<a['min_observations'] or not np.isfinite(sample.to_numpy()).all() or (sample<=-1).any().any():
        raise ValueError('Insufficient complete joint holding history')
    if (sample.std(ddof=1)<=0).any():
        raise ValueError('Zero-volatility asset in joint estimation history')
    market_r = market.pct_change(fill_method=None)
    sector_returns = pd.DataFrame({s:returns[list(labels[labels==s].index)].mean(axis=1,skipna=True)
                                  for s in sorted(set(labels))}).dropna()
    sector_returns = sector_returns.loc[sector_returns.index >= cutoff-pd.DateOffset(years=a['sector_lookback_years'])]
    if len(sector_returns) < a['min_observations'] or market_r.reindex(sector_returns.index).isna().any():
        raise ValueError('Insufficient aligned sector history')
    limits = pd.Series({n:a['proxy_cap'] if n in proxy_names else a['holding_cap'] for n in labels.index})
    floors = pd.Series({n:a['proxy_floor'] if n in proxy_names else a['holding_floor'] for n in labels.index})
    bounds = [(a['sector_member_floor']*int((labels==s).sum()),
               min(a['sector_cap'],limits[labels==s].sum())) for s in sector_returns.columns]
    if any(lo>hi for lo,hi in bounds) or sum(lo for lo,hi in bounds)>1 or sum(hi for lo,hi in bounds)<1:
        raise ValueError('EP sector constraints infeasible; do not relax caps after seeing results')
    model, _ = ep.fit_sector_garch(sector_returns,market_r,rf,settings=cfg)
    scenarios = ep.year1_scenarios(model,list(sector_returns.columns),settings=cfg)
    if not np.isfinite(scenarios.to_numpy()).all():
        raise RuntimeError('Nonfinite EP scenarios')
    for v in a['views']:
        if v[1] not in scenarios or v[2] not in scenarios:
            raise ValueError('Configured view references absent historical sleeve: '+str(v))
    eq,beq,ineq,bineq = ep.views_to_constraints(scenarios,a['views'],settings=cfg)
    q,result = ep.entropy_pooling(np.full(len(scenarios),1/len(scenarios)),eq,beq,ineq,bineq,settings=cfg)
    if result is not None and not result.success:
        raise RuntimeError('Entropy pooling did not converge')
    if (len(beq) and np.max(np.abs(eq@q-beq))>1e-7) or (len(bineq) and np.max(ineq@q-bineq)>1e-7):
        raise RuntimeError('Entropy pooling violated configured view')
    sm,sc = ep.weighted_moments(scenarios,q,settings=cfg)
    sector_w = ep.max_sharpe(sm.to_numpy(),sc.to_numpy(),rf,bounds)
    if sector_w is None or not np.isfinite(sector_w).all():
        raise RuntimeError('EP allocation failed')
    budgets = pd.Series(sector_w,index=sector_returns.columns)
    if abs(budgets.sum()-1)>1e-8 or any(w<lo-1e-8 or w>hi+1e-8 for w,(lo,hi) in zip(budgets,bounds)):
        raise RuntimeError('EP allocation violates sector bounds')
    sample = returns.loc[returns.index >= cutoff-pd.DateOffset(years=a['holding_lookback_years'])].dropna()
    if len(sample)<a['min_observations'] or not np.isfinite(sample.to_numpy()).all() or (sample<=-1).any().any():
        raise ValueError('Insufficient complete joint holding history')
    corr,delta = bs.ledoit_wolf_correlation(sample)
    hist_cov = bs.covariance_from_correlation(corr,sample.std(ddof=1)*np.sqrt(td))
    prior = np.full(len(labels),1/len(labels))
    drift = np.clip(rf+a['risk_aversion']*(hist_cov.to_numpy()@prior),a['equilibrium_return_min'],a['equilibrium_return_max'])
    params = bs.calibrate_bates(sample,td,a['bates_jump_z'],a['bates_ewma_lambda'])
    sim = bs.simulate_bates(params,corr.to_numpy(),drift,td,a['bates_years'],a['bates_paths'],a['bates_seed'],None,True,False)
    mu = pd.Series(sim['mean_annual'],index=sample.columns)
    cov = pd.DataFrame(sim['cov'],index=sample.columns,columns=sample.columns)
    # T is the number of DAILY observations. Shrink DAILY moments, then
    # annualize again; annual moments with daily T overstate the evidence.
    shrunk,target,phi = annual_bayes_stein(mu,cov,len(sample),td,a['bayes_stein_method'])
    weights = joint_allocation(shrunk-rf,cov,labels,budgets,limits,floors,a['optimizer'])
    return weights, {'shrinkage_units':'daily_moments_daily_observations','joint_optimizer_attempts':weights.attrs['optimizer_attempts'],'holding_observations':len(sample),'sector_observations':len(sector_returns),
        'bayes_stein_phi':float(phi),'effective_scenarios':float(np.exp(-(q*np.log(q+1e-300)).sum())),
        'lw_shrinkage':float(delta),'sector_weights':budgets.to_dict()}


def validate_allocator_runtime(cfg):
    """Exercise settings plumbing before any historical screening (no performance)."""
    from inspect import signature, Parameter
    required=['views_to_constraints','weighted_moments','fit_sector_garch','_nearest_corr',
              '_recolour','calibrate_correlation','simulate_days','chunks','year1_scenarios']
    for name in required:
        parameters=signature(getattr(ep,name)).parameters
        if 'settings' not in parameters or parameters['settings'].default is not Parameter.empty:
            raise RuntimeError('Stale/incompatible ep_math.py: '+name+' must require settings')
    matrix=ep._nearest_corr(np.array([[1.,1.],[1.,1.]]),settings=cfg)
    np.linalg.cholesky(matrix)
    residuals=np.array([[-1.,0.],[0.,1.],[1.,-1.],[.2,.4]])
    recoloured=ep._recolour(residuals,np.eye(2),settings=cfg)
    scenarios=pd.DataFrame({'a':[.01,.02,.04],'b':[.02,.01,.03]})
    ep.views_to_constraints(scenarios,[['rel>=','a','b',0.]],settings=cfg)
    mu,cov=ep.weighted_moments(scenarios,np.full(3,1/3),settings=cfg)
    first_chunk=next(ep.chunks(settings=cfg))
    model={'omega':np.full(2,1e-6),'alpha':np.full(2,.05),'beta':np.full(2,.9),
           'sig2_0':np.full(2,.0001),'Z':residuals,'mu_d':np.full(2,.0001)}
    simulated=next(ep.simulate_days(model,3,1,0,settings=cfg))
    if not all(np.isfinite(x).all() for x in [matrix,recoloured,mu.to_numpy(),cov.to_numpy(),simulated]) or first_chunk[1]<=0:
        raise RuntimeError('Allocator settings runtime check produced invalid output')


RELEASE_ID = '2026-11-30-identity-bridge2'
