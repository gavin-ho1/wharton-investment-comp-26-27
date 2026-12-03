"""Position-book repair invariants; native Python/.net setters require the cloud probe."""
import ast,importlib.util,json
from pathlib import Path
from types import SimpleNamespace as NS
from datetime import datetime
from copy import deepcopy
import pytest
R=Path(__file__).parent

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class Holding:
    def __init__(self,q=0,basis=0):self.quantity=q;self.average_price=basis
    @property
    def invested(self):return self.quantity!=0
    def set_holdings(self,basis,q):self.quantity=q;self.average_price=basis

class Book(dict):
    cash=30000.;total_fees=1.
    def invalidate_total_portfolio_value(self):pass
    @property
    def total_portfolio_value(self):return self.cash+sum(h.quantity*self.prices[s].price for s,h in self.items())

@pytest.fixture(params=['hrc_strategy','hrc_strategy_funded'])
def setup(request):
    path=R/request.param;e=load('_bridge_exec_'+request.param,path/'execution.py')
    cfg=deepcopy(load('_bridge_cfg_'+request.param,path/'strategy_config.py').CONFIG)
    old,new='DV R735QTJ8XC9X','CVSA 2T'
    a=NS(time=datetime(2026,2,23,16),pending=None,securities={old:NS(price=98.54)},portfolio=Book({old:Holding(10.123456,80)}),
        transactions=NS(get_open_orders=lambda:[]),log=lambda s:None,set_runtime_statistic=lambda *args:None)
    a.variant=request.param;a.portfolio.prices=a.securities;calls=[]
    def subscribe(symbol):
        calls.append(symbol);a.securities[symbol]=NS(price=99.57);a.portfolio[symbol]=Holding();return NS(id=symbol) if False else symbol
    class Sym(str):
        @property
        def id(self):return str(self)
    c=e.IdentityBridgeController(a,cfg['identity_bridges'],lambda sid,label:Sym(sid),subscribe)
    return a,c,cfg,calls,old,new

def test_effective_date_and_fresh_bar_transfer(setup):
    a,c,cfg,calls,old,new=setup
    c.advance(NS(bars={}));assert not calls
    a.time=datetime(2026,2,24,10,30);c.advance(NS(bars={}))
    assert len(calls)==1 and not c.transfers and c.unresolved_held()
    c.advance(NS(bars={new:NS(end_time=datetime(2026,2,23,16))}));assert not c.transfers
    a.pending=object();c.advance(NS(bars={new:NS(end_time=a.time)}));assert not c.transfers
    a.pending=None;cash=a.portfolio.cash;fees=a.portfolio.total_fees;before=a.portfolio.total_portfolio_value
    c.advance(NS(bars={new:NS(end_time=a.time)}))
    assert a.portfolio[old].quantity==0 and a.portfolio[new].quantity==10.123456
    assert a.portfolio[new].average_price==80 and a.portfolio.cash==cash and a.portfolio.total_fees==fees
    assert a.portfolio.total_portfolio_value-before==pytest.approx(10.123456*(99.57-98.54))
    assert len(c.transfers)==1 and not c.unresolved_held()
    c.advance(NS(bars={new:NS(end_time=a.time)}));assert len(c.transfers)==1

def test_future_bar_and_existing_exposure_rejected(setup):
    a,c,cfg,calls,old,new=setup;a.time=datetime(2026,2,24,10,30)
    with pytest.raises(RuntimeError,match='Future'):c.advance(NS(bars={new:NS(end_time=datetime(2026,2,25))}))
    a.portfolio[new].quantity=1e-10
    with pytest.raises(RuntimeError,match='already held'):c.advance(NS(bars={new:NS(end_time=a.time)}))
    assert a.portfolio[old].quantity==10.123456

def test_bad_nav_rolls_back(setup):
    a,c,cfg,calls,old,new=setup;a.time=datetime(2026,2,24,10,30);c.advance(NS(bars={}))
    def broken(basis,q):a.portfolio[new].quantity=q;a.portfolio[new].average_price=basis+1
    a.portfolio[new].set_holdings=broken
    with pytest.raises(RuntimeError,match='cost basis'):c.advance(NS(bars={new:NS(end_time=a.time)}))
    assert a.portfolio[new].quantity==0 and a.portfolio[old].quantity==10.123456 and not c.transfers

@pytest.mark.parametrize('mutation',[lambda r:r.pop('to_sid'),lambda r:r.update(typo=1),lambda r:r.update(share_ratio=2),lambda r:r.update(effective_date='2025-01-01'),lambda r:r.update(announced_date='2026-03-01')])
def test_config_rejects_unsupported_repair(setup,mutation):
    a,c,cfg,calls,old,new=setup;mutation(cfg['identity_bridges'][0])
    v=load('_bridge_validator',R/a.variant/'config_validation.py')
    with pytest.raises((ValueError,KeyError)):v.validate_identity_bridges(cfg)

@pytest.mark.parametrize('variant',['hrc_strategy','hrc_strategy_funded'])
def test_native_probe_embeds_exact_production_helpers(variant):
    prod=ast.parse((R/variant/'execution.py').read_text());probe=ast.parse((R/'dv_identity_bridge_probe.py').read_text())
    for name in ['IdentityBridgeController','configure_equity_lot_size','fee_amount']:
        get=lambda tree:next(n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==name)
        assert ast.dump(get(prod),include_attributes=False)==ast.dump(get(probe),include_attributes=False)


def test_native_probe_has_independent_clock_to_cross_old_feed_end():
    """Initialize actual probe, then advance on a clock-only effective-date slice."""
    path=R/'dv_identity_bridge_probe.py';tree=ast.parse(path.read_text())
    tree.body=[n for n in tree.body if not isinstance(n,ast.ImportFrom) or n.module!='AlgorithmImports']
    class Symbol(str):
        def __new__(cls,sid,label):return str.__new__(cls,sid)
        @property
        def id(self):return str(self)
    class QC:
        def __init__(self):
            self.live_mode=False;self.time=datetime(2026,2,20);self.securities={};self.portfolio=Book();self.subscriptions=[]
            self.transactions=NS(get_open_orders=lambda:[])
        def log(self,*args):pass
        def set_start_date(self,*args):pass
        def set_end_date(self,*args):pass
        def set_cash(self,*args):pass
        def set_time_zone(self,zone):self.zone=zone
        def set_brokerage_model(self,*args):pass
        def add_security_initializer(self,*args):pass
        def add_security(self,symbol,resolution,**kwargs):
            self.securities[symbol]=NS(price=98.54);self.portfolio[symbol]=Holding();return NS(symbol=symbol)
        def add_equity(self,ticker,resolution,**kwargs):
            self.subscriptions.append((ticker,resolution,kwargs));return NS(symbol=ticker)
    ns={'QCAlgorithm':QC,'FeeModel':object,'Symbol':Symbol,'SecurityIdentifier':NS(parse=lambda sid:sid),
        'SymbolPropertiesDatabase':NS(from_data_folder=lambda:None),'SymbolProperties':object,
        'Market':NS(USA='usa'),'SecurityType':NS(EQUITY='equity'),
        'Resolution':NS(HOUR='hour',MINUTE='minute'),'DataNormalizationMode':NS(RAW='raw'),
        'BrokerageName':NS(QUANT_CONNECT_BROKERAGE='qc'),'AccountType':NS(MARGIN='margin')}
    exec(compile(tree,str(path),'exec'),ns);ns['configure_equity_lot_size']=lambda *args:None
    probe=ns['IdentityBridgeProbe']();probe.initialize()
    assert probe.zone=='America/New_York'
    assert probe.subscriptions==[('SPY','minute',{'fill_forward':False,'data_normalization_mode':'raw'})]
    probe.seeded=True;probe.portfolio[probe.old]=Holding(10.123456,80)
    probe.time=datetime(2026,2,24,9,31)
    probe.on_data(NS(bars={probe.clock:NS(end_time=probe.time)}))
    assert probe.bridge.rules[0]['prepared'] and not probe.bridge.transfers
    assert probe.bridge.rules[0]['new'] in probe.securities


def test_absent_original_position_does_not_create_new_exposure(setup):
    a,c,cfg,calls,old,new=setup;a.time=datetime(2026,2,24,10,30)
    a.portfolio[old].set_holdings(0.,0.)
    c.advance(NS(bars={}))
    assert not calls and not c.transfers and not c.unresolved_held()


def test_open_orders_delay_transfer_until_clear(setup):
    a,c,cfg,calls,old,new=setup;a.time=datetime(2026,2,24,10,30)
    a.transactions.get_open_orders=lambda:['working order']
    c.advance(NS(bars={new:NS(end_time=a.time)}))
    assert calls and not c.transfers and a.portfolio[old].quantity==10.123456
    a.transactions.get_open_orders=lambda:[]
    c.advance(NS(bars={new:NS(end_time=a.time)}))
    assert len(c.transfers)==1


def test_rename_source_cannot_disappear_into_cash_before_migration(setup):
    a,c,cfg,calls,old,new=setup
    c.advance(NS(bars={}))
    a.time=datetime(2026,2,24,9,31);a.portfolio[old].set_holdings(0.,0.)
    with pytest.raises(RuntimeError,match='disappeared'):c.advance(NS(bars={}))
    assert not c.transfers and c.unresolved_held()


def test_native_delisting_sale_of_rename_source_stops_immediately(setup):
    a,c,cfg,calls,old,new=setup
    with pytest.raises(RuntimeError,match='sold before verified transfer'):
        c.check_filled_order(NS(symbol=old,fill_quantity=-10.123456))
    c.check_filled_order(NS(symbol=old,fill_quantity=10.123456))
    c.check_filled_order(NS(symbol='UNRELATED',fill_quantity=-10.))


def test_revised_vendor_old_feed_is_detected_on_effective_date(setup):
    a,c,cfg,calls,old,new=setup;a.time=datetime(2026,2,24,10)
    with pytest.raises(RuntimeError,match='source feed is still active'):
        c.advance(NS(bars={old:NS(end_time=a.time)}))
    assert not calls and not c.transfers
