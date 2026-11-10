import numpy as np
import pandas as pd
from portfolio_mc.calibration.long_covariance import em_correlation,factor_covariance,shrunk_correlation_covariance


def test_correlation_shrinkage_preserves_every_marginal_variance():
    rng=np.random.default_rng(8);x=rng.normal(size=(90,8))*np.arange(1,9)
    C=shrunk_correlation_covariance(x)
    np.testing.assert_allclose(np.diag(C),x.var(axis=0,ddof=1))
    assert np.linalg.eigvalsh(C).min()>0


def test_missing_residual_covariance_is_psd_and_uses_more_than_complete_rows():
    rng=np.random.default_rng(1);common=rng.normal(size=(300,1));z=.6*common+.8*rng.normal(size=(300,6))
    z[:220,5]=np.nan;z[100:120,2]=np.nan
    R,info=em_correlation(z,.25,100,1e-6)
    assert info['observed_months']==300 and info['observations_per_asset'][-1]==80
    assert np.linalg.eigvalsh(R).min()>0
    np.testing.assert_allclose(np.diag(R),1)
    assert R[0,1]>.1


def test_asset_regressions_use_actual_histories_without_pre_ipo_returns():
    rng=np.random.default_rng(2);idx=pd.period_range('2000-01',periods=300,freq='M')
    F=pd.DataFrame(rng.normal(0,.04,(300,2)),index=idx)
    A=pd.DataFrame(F.values@np.array([[1,.5,1.4],[.3,.2,-.1]])+rng.normal(0,.02,(300,3)),index=idx,columns=['old','middle','young'])
    A.loc[idx[:100],'middle']=np.nan;A.loc[idx[:220],'young']=np.nan
    before=A.copy()
    C,info=factor_covariance(A,F,None,'em',.25,100,1e-6,60,1e-12)
    assert info['asset_observations']=={'old':300,'middle':200,'young':80}
    assert np.linalg.eigvalsh(C).min()>0
    pd.testing.assert_frame_equal(A,before)
    # Changing future data cannot affect a covariance estimated at an earlier origin.
    short,_=factor_covariance(A.iloc[:280],F.iloc[:280],None,'em',.25,100,1e-6,60,1e-12)
    A.iloc[280:]*=100
    again,_=factor_covariance(A.iloc[:280],F.iloc[:280],None,'em',.25,100,1e-6,60,1e-12)
    np.testing.assert_allclose(short,again)
