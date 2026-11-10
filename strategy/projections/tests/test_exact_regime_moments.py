import numpy as np
from portfolio_mc.stats.tdist import truncated_projection_log_mgf
from portfolio_mc.models.registry import build_model
from portfolio_mc.simulation.engine import model_rng


def test_quadrature_normalization_variance_and_resolution():
    for nu in [3.,6.,np.inf]:
        for dimension in [1,3]:
            assert abs(truncated_projection_log_mgf(nu,dimension,12.,0.,128))<1e-14
            a=truncated_projection_log_mgf(nu,dimension,12.,.25,128)
            b=truncated_projection_log_mgf(nu,dimension,12.,.25,256)
            np.testing.assert_allclose(a,b,atol=1e-10)
            h=.001
            value=truncated_projection_log_mgf(nu,dimension,12.,h,128)
            np.testing.assert_allclose(2*value/h**2,1.,rtol=1e-4)


def test_regime_moments_are_independent_of_calibration_seed(lc,market):
    _,data=market
    model=build_model(lc,'ms_t_factor').fit(data)
    a=model.stationary_moments(model_rng(1,model.name));model.invalidate_cache()
    b=model.stationary_moments(model_rng(999,model.name))
    np.testing.assert_array_equal(a['mean_gross'],b['mean_gross'])
    assert (a['se_mean_gross']==0).all()
