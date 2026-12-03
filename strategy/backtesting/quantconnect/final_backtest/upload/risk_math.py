"""Past-only portfolio-risk measurements and two-state Gaussian HMM, NumPy only."""
import math
import numpy as np

RELEASE_ID = '2026-12-03-raw-sizing3-gold'


def finite_returns(values,minimum):
    x=np.asarray(values,dtype=float)
    if x.ndim!=1 or len(x)<minimum or not np.isfinite(x).all():
        raise ValueError('Insufficient/nonfinite signal returns')
    return x


def portfolio_volatility(returns,weights,periods):
    x=np.asarray(returns,float);w=np.asarray(weights,float)
    if x.ndim!=2 or x.shape[1]!=len(w) or len(x)<2 or not np.isfinite(x).all():
        raise ValueError('Invalid portfolio risk panel')
    if not np.isfinite(w).all() or np.any(w<0) or not math.isclose(float(w.sum()),1.,abs_tol=1e-8):
        raise ValueError('Risk weights must be normalized and long-only')
    return float(np.std(x@w,ddof=1)*math.sqrt(periods))


def volatility_scale(volatility,cfg):
    if not math.isfinite(volatility) or volatility<0:raise ValueError('Invalid forecast volatility')
    if volatility==0:return 1.0
    return max(cfg['minimum_risk_scale'],min(1.,cfg['target_volatility']/volatility))


def hmm_filter(x,means,variances,transition,initial,density_floor):
    """Scaled forward/backward EM machinery. Returned alpha is FILTERED, not smoothed."""
    emission=np.exp(-.5*(x[:,None]-means)**2/variances)/np.sqrt(2*np.pi*variances)
    emission=np.maximum(emission,density_floor)
    n=len(x);alpha=np.empty((n,2));scales=np.empty(n)
    raw=initial*emission[0];scales[0]=raw.sum();alpha[0]=raw/scales[0]
    for t in range(1,n):
        raw=(alpha[t-1]@transition)*emission[t];scales[t]=raw.sum();alpha[t]=raw/scales[t]
    beta=np.ones((n,2))
    for t in range(n-2,-1,-1):beta[t]=transition@(emission[t+1]*beta[t+1])/scales[t+1]
    gamma=alpha*beta;gamma/=gamma.sum(axis=1,keepdims=True)
    xi=(alpha[:-1,:,None]*transition[None,:,:]*
        (emission[1:]*beta[1:])[:,None,:])
    xi/=xi.sum(axis=(1,2),keepdims=True)
    return alpha,gamma,xi.sum(axis=0),float(np.log(scales).sum())


def fit_hmm_last_probability(observations,cfg):
    """Fit on the trailing AS-OF window; never back-label stored historic decisions."""
    x=finite_returns(observations,cfg['hmm_observations'])[-cfg['hmm_observations']:]
    mean=float(x.mean());deviation=np.abs(x-mean);cut=np.median(deviation)
    low=x[deviation<=cut];high=x[deviation>cut]
    if len(low)<2 or len(high)<2:raise ValueError('HMM cannot identify two states from constant data')
    floor=cfg['hmm_variance_floor'];density=cfg['hmm_density_floor']
    means=np.array([mean,mean]);variances=np.maximum([low.var(),high.var()],floor)
    stay=cfg['hmm_initial_stay'];transition=np.array([[stay,1-stay],[1-stay,stay]])
    initial=np.array([.5,.5]);last=None;converged=False
    prior=np.full((2,2),cfg['hmm_transition_switch_prior']);np.fill_diagonal(prior,cfg['hmm_transition_stay_prior'])
    for iteration in range(cfg['hmm_max_iterations']):
        alpha,gamma,counts,ll=hmm_filter(x,means,variances,transition,initial,density)
        if not math.isfinite(ll):raise RuntimeError('Nonfinite HMM likelihood')
        if last is not None and abs(ll-last)/len(x)<=cfg['hmm_tolerance']:
            converged=True;break
        mass=gamma.sum(axis=0)
        if np.any(mass<=0):raise RuntimeError('Empty HMM state')
        means=(gamma*x[:,None]).sum(axis=0)/mass
        variances=np.maximum((gamma*(x[:,None]-means)**2).sum(axis=0)/mass,floor)
        transition=counts+prior;transition/=transition.sum(axis=1,keepdims=True)
        initial=gamma[0];last=ll
    if not converged:raise RuntimeError('HMM did not converge under frozen iteration limit')
    alpha,_,_,ll=hmm_filter(x,means,variances,transition,initial,density)
    high_state=int(np.argmax(variances));prob=float(alpha[-1,high_state])
    return prob,{'iterations':iteration+1,'variances':variances.tolist(),
                 'transition':transition.tolist(),'log_likelihood':ll,
                 'last_filtered_probability':prob}


def geometry_log_volume(returns,eigen_floor):
    """Centered correlation log-volume, not transaction volume or a new dependence statistic."""
    x=np.asarray(returns,float)
    if x.ndim!=2 or x.shape[0]<=x.shape[1] or not np.isfinite(x).all():
        raise ValueError('Invalid geometric return window')
    sd=x.std(axis=0,ddof=1)
    if np.any(sd<=0):raise ValueError('Zero-variance geometric source')
    z=(x-x.mean(axis=0))/sd;corr=z.T@z/(len(z)-1)
    eigen=np.linalg.eigvalsh(corr)
    return float(.5*np.log(np.maximum(eigen,eigen_floor)).sum())


def geometry_measure(observations,cfg,expected_dimension):
    x=np.asarray(observations,float);window=cfg['geometry_window'];reference=cfg['geometry_reference_windows']
    if x.ndim!=2 or len(x)<window+reference or x.shape[1]!=expected_dimension or expected_dimension<2 or window<=expected_dimension:
        raise ValueError('Insufficient fixed-dimension geometry history')
    x=x[-(window+reference):]
    # Reference excludes the current window; all inputs precede the decision session.
    historical=np.array([geometry_log_volume(x[i:i+window],cfg['geometry_eigenvalue_floor']) for i in range(reference)])
    current=geometry_log_volume(x[-window:],cfg['geometry_eigenvalue_floor'])
    if cfg['geometry_normalization']!='per_dimension':raise ValueError('Unknown geometric normalization')
    historical/=expected_dimension;current/=expected_dimension
    return current,float(np.quantile(historical,cfg['geometry_enter_quantile'])),float(np.quantile(historical,cfg['geometry_exit_quantile']))


def regime_scale(score,enter,exit,was_risk_off,method,cfg):
    if method=='hmm':off=score>exit if was_risk_off else score>=enter
    elif method=='geometry':off=score<exit if was_risk_off else score<=enter
    else:raise ValueError('Unknown regime method')
    return (cfg['regime_risk_scale'] if off else 1.),bool(off)
