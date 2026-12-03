"""Past-only second-study estimators; no selection, allocation optimizer, or trading here."""
import math
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from overlay_config import CONFIG

KEYS=set('study_label window reference_windows lower_enter_quantile lower_exit_quantile upper_enter_quantile upper_exit_quantile eigenvalue_floor absorption_component_fraction riemannian_lag adcc_marginal_model adcc_ewma_decay adcc_initial adcc_stationarity_margin adcc_max_iterations adcc_ftol adcc_logit_bound kelly_window kelly_excess_mean_retained kelly_variance_floor kelly_multipliers main_geometry geometry_estimators method_first_publication_year implementation_protocol_year'.split())
METHODS=('geometry_raw','geometry_lw','absorption','adcc_geometry','riemannian','kelly_full','kelly_half')

def validate(c):
    if not isinstance(c,dict) or set(c)!=KEYS:
        raise ValueError('OVERLAY CONFIG missing='+str(sorted(KEYS-set(c)))+' unknown='+str(sorted(set(c)-KEYS)))
    for key in ['window','reference_windows','riemannian_lag','adcc_max_iterations','kelly_window','implementation_protocol_year','adcc_logit_bound']:
        if type(c[key]) is not int or c[key]<2:raise ValueError(key+' must be integer >= 2')
    for key in ['lower_enter_quantile','lower_exit_quantile','upper_enter_quantile','upper_exit_quantile','eigenvalue_floor','absorption_component_fraction','adcc_ewma_decay','adcc_stationarity_margin','adcc_ftol','kelly_excess_mean_retained','kelly_variance_floor']:
        if isinstance(c[key],bool) or not isinstance(c[key],(int,float)) or not math.isfinite(c[key]) or not 0<c[key]<1:
            raise ValueError(key+' must be finite and strictly between zero and one')
    if not c['lower_enter_quantile']<c['lower_exit_quantile']<c['upper_exit_quantile']<c['upper_enter_quantile']:
        raise ValueError('Invalid hysteresis quantile order')
    if c['main_geometry']!='geometry_raw' or c['geometry_estimators']!=list(METHODS[:5]):raise ValueError('Unknown frozen geometry study')
    if c['adcc_marginal_model']!='causal_ewma':raise ValueError('Unknown ADCC marginal model')
    p=np.asarray(c['adcc_initial'],float)
    if p.shape!=(3,) or not np.isfinite(p).all() or np.any(p<=0) or p.sum()>=1-c['adcc_stationarity_margin']:
        raise ValueError('Invalid adcc_initial')
    if c['kelly_multipliers']!={'kelly_full':1.,'kelly_half':.5}:raise ValueError('Expected full/half Kelly multipliers')
    if set(c['method_first_publication_year'])!=set(METHODS):raise ValueError('Missing/unknown method provenance')
    if any(type(y) is not int or y<1900 for y in c['method_first_publication_year'].values()):raise ValueError('Invalid method provenance years')
    if not isinstance(c['study_label'],str) or not c['study_label']:raise ValueError('Missing study_label')
    return c


def required_observations(c):
    return max(c['window']+c['reference_windows']+c['riemannian_lag'],c['kelly_window'])


def covariance(x,shrink):
    if shrink:return LedoitWolf(assume_centered=False).fit(x).covariance_
    return np.cov(x,rowvar=False,ddof=1)


def correlation(cov):
    d=np.sqrt(np.diag(cov))
    if np.any(d<=0) or not np.isfinite(cov).all():raise ValueError('Invalid covariance')
    return cov/d[:,None]/d[None,:]


def spd(matrix,floor):
    v,u=np.linalg.eigh((matrix+matrix.T)/2)
    return (u*np.maximum(v,floor))@u.T


def log_volume(matrix,floor):
    return float(.5*np.log(np.maximum(np.linalg.eigvalsh(matrix),floor)).mean())


def riemannian_distance(a,b,floor):
    """Affine-invariant SPD distance ||log(A^-1/2 B A^-1/2)||F / sqrt(p)."""
    v,u=np.linalg.eigh(spd(a,floor));root=(u*(1/np.sqrt(v)))@u.T
    eigen=np.linalg.eigvalsh(spd(root@spd(b,floor)@root,floor))
    return float(np.linalg.norm(np.log(eigen))/math.sqrt(len(eigen)))


def adcc_correlation(x,c):
    """Scalar asymmetric DCC QMLE, with explicitly fixed EWMA marginals."""
    d=x.shape[1];decay=c['adcc_ewma_decay'];floor=c['eigenvalue_floor']
    sd=x.std(axis=0,ddof=1)
    if np.any(sd<=0):raise ValueError('Zero ADCC marginal variance')
    y=(x-x.mean(axis=0))/sd
    # Initial unit variance after within-window scaling; variance at t uses t-1.
    variance=np.ones(d);z=[]
    for shock in y:
        z.append(shock/np.sqrt(np.maximum(variance,floor)))
        variance=decay*variance+(1-decay)*shock**2
    z=np.asarray(z);negative=np.minimum(z,0)
    S=spd(z.T@z/len(z),floor);N=negative.T@negative/len(z)
    invroot=np.linalg.inv(np.linalg.cholesky(S))
    asym_bound=float(np.linalg.eigvalsh(invroot@N@invroot.T).max())
    margin=c['adcc_stationarity_margin']
    def evaluate(p,output=False):
        a,b,g=p;intercept=(1-a-b)*S-g*N
        if np.any(p<0) or a+b+g*asym_bound>=1-margin:return 1e15
        Q=S.copy();loss=0.
        for shock,neg in zip(z,negative):
            R=correlation(Q)
            sign,logdet=np.linalg.slogdet(R)
            if sign<=0:return 1e15
            loss+=logdet+float(shock@np.linalg.solve(R,shock))
            Q=intercept+a*np.outer(shock,shock)+b*Q+g*np.outer(neg,neg)
        return correlation(Q) if output else loss/len(z)
    # Softmax stationarity parameterization keeps EVERY optimizer evaluation
    # inside the positive-definite targeting region, including finite differences.
    # This avoids SLSQP crossing a discontinuous SPD rejection boundary.
    def decode(theta):
        logits=np.r_[theta,0.];masses=np.exp(logits-logits.max());masses/=masses.sum()
        return (1-margin)*masses[:3]/np.array([1.,1.,asym_bound])
    initial=np.asarray(c['adcc_initial'],float)*np.array([1.,1.,asym_bound])/(1-margin)
    slack=1-initial.sum()
    if slack<=0 or np.any(initial<=0):raise ValueError('ADCC initial parameters violate fitted targeting stationarity')
    theta=np.log(initial/slack)
    fit=minimize(lambda theta:evaluate(decode(theta)),theta,method='L-BFGS-B',
        bounds=[(-c['adcc_logit_bound'],c['adcc_logit_bound'])]*3,
        options={'maxiter':c['adcc_max_iterations'],'ftol':c['adcc_ftol']})
    if not fit.success or not np.isfinite(fit.fun) or fit.fun>=1e14:
        raise RuntimeError('ADCC QMLE failed: '+str(fit.message))
    result=evaluate(decode(fit.x),True)
    if np.ndim(result)!=2:raise RuntimeError('Invalid fitted ADCC stationarity')
    return result


@lru_cache(maxsize=4096)
def _cached_matrix(data,rows,columns,kind,config_json):
    import json
    c=json.loads(config_json);x=np.frombuffer(data,dtype=np.float64).reshape(rows,columns)
    if kind=='adcc_geometry':return adcc_correlation(x,c)
    return covariance(x,kind!='geometry_raw')


def matrix(x,kind,c):
    import json
    x=np.ascontiguousarray(x,dtype=np.float64)
    return _cached_matrix(x.tobytes(),*x.shape,kind,json.dumps(c,sort_keys=True))


def geometry_signal(observations,method,c):
    validate(c);x=np.asarray(observations,float);w=c['window'];n=c['reference_windows']
    lag=c['riemannian_lag'] if method=='riemannian' else 0
    needed=w+n+lag
    if method not in METHODS[:5] or x.ndim!=2 or x.shape[1]<2 or w<=x.shape[1] or len(x)<needed or not np.isfinite(x).all():
        raise ValueError('Invalid fixed-dimension geometry signal history')
    x=x[-needed:];scores=[]
    for i in range(n+1):
        current=matrix(x[lag+i:lag+i+w],method,c)
        if method=='riemannian':
            anchor=matrix(x[i:i+w],method,c)
            score=riemannian_distance(correlation(anchor),correlation(current),c['eigenvalue_floor'])
        elif method=='absorption':
            eigen=np.linalg.eigvalsh(current);k=math.ceil(len(eigen)*c['absorption_component_fraction'])
            score=float(eigen[-k:].sum()/eigen.sum())
        else:
            corr=current if method=='adcc_geometry' else correlation(current)
            score=log_volume(corr,c['eigenvalue_floor'])
        scores.append(score)
    high=method in {'absorption','riemannian'}
    historical=np.array(scores[:-1])
    enter=float(np.quantile(historical,c['upper_enter_quantile'] if high else c['lower_enter_quantile']))
    exit=float(np.quantile(historical,c['upper_exit_quantile'] if high else c['lower_exit_quantile']))
    return scores[-1],enter,exit,high


def kelly_fraction(risky,parking,method,c):
    if method not in c['kelly_multipliers']:raise ValueError('Unknown Kelly policy')
    a=np.asarray(risky,float);b=np.asarray(parking,float)
    if a.shape!=b.shape or a.ndim!=1 or len(a)<c['kelly_window'] or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid aligned Kelly return history')
    excess=(a-b)[-c['kelly_window']:]
    mean=float(excess.mean())*c['kelly_excess_mean_retained'];variance=float(excess.var(ddof=1))
    if variance<c['kelly_variance_floor']:raise ValueError('Kelly variance below configured floor')
    unconstrained=c['kelly_multipliers'][method]*mean/variance
    return float(np.clip(unconstrained,0.,1.)),{'shrunk_daily_excess_mean':mean,'daily_excess_variance':variance,'unconstrained_fraction':unconstrained}


def advanced_review(manager,cutoff):
    c=CONFIG;method=manager.cfg['risk_method'];weights=manager.base_weights
    symbols=list(weights)
    if method.startswith('kelly_'):
        syms=list(dict.fromkeys(symbols+[manager.parking,manager.a.market]))
        x=manager._panel(syms,c['kelly_window'],cutoff)
        risky=x[symbols].to_numpy()@np.array(list(weights.values()))
        scale,extra=kelly_fraction(risky,x[manager.parking].to_numpy(),method,c)
        return scale,False,{'estimator':'shrunk_mean_variance_Kelly_approximation',**extra}
    syms=[s for s in symbols if s!=manager.parking]
    n=c['window']+c['reference_windows']+(c['riemannian_lag'] if method=='riemannian' else 0)
    x=manager._panel(list(dict.fromkeys(syms+[manager.a.market])),n,cutoff)
    sleeves={}
    for s in syms:
        if s not in manager.sectors:raise RuntimeError('Missing archived sector label')
        label=manager.sectors[s]
        if label not in sleeves:sleeves[label]=[]
        sleeves[label].append(s)
    returns=np.column_stack([x[names].to_numpy()@np.array([weights[s] for s in names])/sum(weights[s] for s in names) for names in sleeves.values()])
    score,enter,exit,high=geometry_signal(returns,method,c)
    off=(score>exit if manager.risk_off else score>=enter) if high else (score<exit if manager.risk_off else score<=enter)
    return manager.cfg['regime_risk_scale'] if off else 1.,bool(off),{
        'score':score,'entry_threshold':enter,'exit_threshold':exit,'high_is_risk':high,
        'dimensions':returns.shape[1],'main_geometry':method==c['main_geometry'],
        'retrospective_method':c['method_first_publication_year'][method]>2016,
        'protocol_year':c['implementation_protocol_year']}

RELEASE_ID = '2026-12-03-raw-sizing3-gold'
