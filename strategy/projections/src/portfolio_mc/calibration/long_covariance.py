"""PSD factor covariance using each security's valid overlap and missing-data residual EM."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def shrunk_correlation_covariance(panel):
    x=np.asarray(panel,float)
    if not np.isfinite(x).all():raise ValueError('complete observations required for common correlation shrinkage')
    sd=x.std(axis=0,ddof=1)
    if (sd<=0).any():raise ValueError('positive marginal volatility required')
    z=(x-x.mean(axis=0))/sd
    cov=LedoitWolf().fit(z).covariance_;d=np.sqrt(np.diag(cov));corr=cov/np.outer(d,d)
    return corr*np.outer(sd,sd)


def em_correlation(z,shrinkage,max_iter,tolerance):
    z=np.asarray(z,float);z=z[np.isfinite(z).any(axis=1)]
    if z.ndim!=2 or len(z)<2 or np.any(np.isfinite(z).sum(axis=0)<2):
        raise ValueError('each residual needs at least two observed values')
    n,p=z.shape;mask=np.isfinite(z);patterns={}
    for i,row in enumerate(mask):patterns.setdefault(tuple(row),[]).append(i)
    R=np.eye(p);delta=np.inf
    for iteration in range(max_iter):
        sufficient=np.zeros((p,p))
        for pattern,indices in patterns.items():
            obs=np.flatnonzero(pattern);missing=np.flatnonzero(~np.array(pattern))
            x=z[np.ix_(indices,obs)];ex=np.zeros((len(indices),p));ex[:,obs]=x
            if len(missing):
                coef=np.linalg.solve(R[np.ix_(obs,obs)],R[np.ix_(obs,missing)]).T
                ex[:,missing]=x@coef.T
                conditional=R[np.ix_(missing,missing)]-coef@R[np.ix_(obs,missing)]
                sufficient[np.ix_(missing,missing)]+=len(indices)*(conditional+conditional.T)/2
            sufficient+=ex.T@ex
        C=sufficient/n;sd=np.sqrt(np.diag(C))
        if not np.isfinite(sd).all() or (sd<=0).any():raise ValueError('invalid EM residual variances')
        C=C/np.outer(sd,sd)
        new=(1-shrinkage)*C+shrinkage*np.eye(p)
        new=(new+new.T)/2;delta=float(np.max(np.abs(new-R)));R=new
        if delta<tolerance:
            return R,{'iterations':iteration+1,'converged':True,'max_change':delta,'observed_months':n,
                      'observations_per_asset':mask.sum(axis=0).tolist(),'shrinkage':shrinkage,
                      'min_eigenvalue':float(np.linalg.eigvalsh(R).min())}
    raise RuntimeError(f'regularized residual EM did not converge after {max_iter} iterations (change {delta:.3g})')


def factor_covariance(assets,factors,lookback_months,residual_method,shrinkage,max_iter,tolerance,min_observations,variance_floor):
    end=min(assets.index.max(),factors.index.max())
    start=None if lookback_months is None else end-(lookback_months-1)
    F=factors.loc[:end] if start is None else factors.loc[start:end]
    F=F.dropna();A=assets.reindex(F.index)
    if len(F)<min_observations:raise ValueError('insufficient factor observations for covariance')
    p=A.shape[1];k=F.shape[1];betas=np.empty((p,k));variances=np.empty(p)
    residuals=pd.DataFrame(np.nan,index=F.index,columns=A.columns);counts=[]
    for j,name in enumerate(A):
        valid=A[name].notna();x=np.column_stack([np.ones(valid.sum()),F.loc[valid].values]);y=A.loc[valid,name].values
        if len(y)<min_observations:raise ValueError(f'{name}: {len(y)} actual observations < {min_observations}')
        theta=np.linalg.lstsq(x,y,rcond=None)[0];e=y-x@theta
        v=float(e@e/(len(e)-k-1))
        if v<variance_floor:v=variance_floor
        betas[j]=theta[1:];variances[j]=v;counts.append(len(y));residuals.loc[valid,name]=e/np.sqrt(v)
    if residual_method=='diagonal':R=np.eye(p);diag={'method':'diagonal','observed_months':int(residuals.notna().any(axis=1).sum())}
    elif residual_method=='em':R,diag=em_correlation(residuals.values,shrinkage,max_iter,tolerance)
    else:raise ValueError(f'unknown residual_method {residual_method}')
    factor_cov=np.atleast_2d(np.cov(F.values,rowvar=False,ddof=1))
    covariance=betas@factor_cov@betas.T+R*np.sqrt(np.outer(variances,variances))
    covariance=(covariance+covariance.T)/2
    eigen=np.linalg.eigvalsh(covariance)
    if not np.isfinite(covariance).all() or eigen.min()<=0:raise ValueError(f'factor covariance not positive definite: {eigen.min()}')
    return covariance,{'method':'factor_'+residual_method,'lookback_months':lookback_months,
        'factor_observations':len(F),'asset_observations':dict(zip(A.columns,counts)),
        'factor_window':[str(F.index[0]),str(F.index[-1])],'betas':betas.tolist(),
        'residual_variances':variances.tolist(),'residual':diag,'min_eigenvalue':float(eigen.min())}
