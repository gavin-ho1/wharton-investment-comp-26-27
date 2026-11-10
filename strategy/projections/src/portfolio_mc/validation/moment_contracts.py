"""Separate finite simple-return mean contracts from lognormal-equivalent drift targets."""
from portfolio_mc.models.regime_switching_t import RegimeSwitchingTFactorModel
from portfolio_mc.models.gaussian import GaussianModel
from portfolio_mc.models.block_bootstrap import BlockBootstrapModel
from portfolio_mc.models.dcc_garch_t import FactorGarchModel
from portfolio_mc.models.ms_garch_t import MSGarchTModel
from portfolio_mc.models.bates import BatesModel


def mean_contract(model):
    if isinstance(model,GaussianModel):
        return {'finite_monthly_mean':True,'status':'finite_exact_lognormal','reason':'Fixed Gaussian log covariance has a finite exponential moment; closed-form mean.'}
    if isinstance(model,BlockBootstrapModel):
        return {'finite_monthly_mean':True,'status':'finite_exact_empirical','reason':'Finite historical support; exact marginal gross mean.'}
    if isinstance(model,RegimeSwitchingTFactorModel):
        return {'finite_monthly_mean':True,'status':'finite_bounded_innovation_regimes','reason':'Finite regimes/covariances and explicitly truncated standardized factor/residual innovations; arithmetic gross moments use deterministic radial/angular quadrature; numerical convergence must be checked.'}
    if isinstance(model,(FactorGarchModel,MSGarchTModel)):
        return {'finite_monthly_mean':False,'status':'exclude_unvalidated_stationary_exponential_mean',
                'reason':'A stationary variance recursion can have unbounded/heavy variance when its random multiplier can exceed one. Bounded shocks do not bound stationary volatility. Finite burn-in/time simulation does not establish an economically usable stationary exponential moment; lognormal-moment matching is not arithmetic matching.'}
    if isinstance(model,BatesModel):
        return {'finite_monthly_mean':False,'status':'exclude_unverified_asset_power_moments',
                'reason':'The market martingale drift does not by itself validate exp(beta*market_log_return) for every mapped asset or the full-truncation discretization. Higher power moments and stationary-initial-variance conditions require additional verification.'}
    return {'finite_monthly_mean':False,'status':'unclassified','reason':'No finite arithmetic-moment contract established for this model.'}


def require_headline_contract(model,reconciliation):
    contract=mean_contract(model)
    if not contract['finite_monthly_mean']:
        raise ValueError(f'{model.name}: excluded from finite-common-mean headlines: {contract["reason"]}')
    if reconciliation!='arithmetic':
        raise ValueError(f'{model.name}: headline comparison requires arithmetic reconciliation; lognormal_moment is only an equivalent log-moment target')
    return contract
