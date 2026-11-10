import numpy as np
import pytest
from portfolio_mc.integration.eligibility import validate_allocation


def check(w):
    names=[f'A{i}' for i in range(72)]
    return validate_allocation(names,w,names,69,.004,3,.05,1e-8)


def test_69_material_positions_and_three_deletions_are_enforced():
    w=np.r_[np.repeat(1/69,69),np.zeros(3)]
    assert check(w)['meaningful_holdings']==69
    w=np.r_[np.repeat(1/68,68),np.zeros(4)]
    with pytest.raises(ValueError,match='meaningful holdings'):check(w)


def test_token_positions_and_new_stocks_do_not_pass():
    w=np.r_[np.repeat((1-4e-6)/68,68),np.repeat(1e-6,4)]
    with pytest.raises(ValueError,match='meaningful holdings'):check(w)
    names=[f'A{i}' for i in range(72)]
    with pytest.raises(ValueError,match='new investments'):
        validate_allocation(names[:-1]+['SPY'],np.repeat(1/72,72),names,69,.004,3,.05,1e-8)
