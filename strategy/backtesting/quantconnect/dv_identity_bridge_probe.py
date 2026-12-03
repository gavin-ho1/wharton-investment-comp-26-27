"""Native same-issuer SID bridge probe. Paste this file alone as main.py; backtest only."""
from AlgorithmImports import *
from datetime import date
import math,json

CONFIG={'clock_ticker': 'SPY', 'time_zone': 'America/New_York', 'start_date': '2026-02-20', 'end_date': '2026-03-05', 'initial_cash': 300000.0, 'probe_quantity': 10.123456, 'quantity_step': 1e-06, 'cash_buffer': 0.02, 'fee_bps': 5.0, 'slippage_bps': 5.0, 'identity_bridges': [{'from_sid': 'DV R735QTJ8XC9X', 'from_label': 'DV', 'to_sid': 'CVSA 2T', 'to_label': 'CVSA', 'announced_date': '2026-02-05', 'effective_date': '2026-02-24', 'share_ratio': 1.0, 'issuer_cik': '730464', 'evidence_url': 'https://www.sec.gov/Archives/edgar/data/730464/000110465926011611/atge-20260205xex99d1.htm', 'cash_tolerance_usd': 0.01, 'nav_tolerance_usd': 0.01, 'quantity_tolerance': 1e-08}]}

def fee_amount(quantity, security_price, fill_price, bps):
    price=security_price if fill_price is None else fill_price
    if not math.isfinite(float(price)) or float(price)<=0 or bps<0:
        raise ValueError('Invalid fee price/rate')
    return abs(float(quantity))*float(price)*bps/10000

def configure_equity_lot_size(database, properties_type, market, equity_type, step):
    """Research-only metadata override before equities are created; no native promise."""
    entries=list(database.get_symbol_properties_list(market,equity_type))
    if not entries:
        raise RuntimeError('No US equity symbol-properties entries to configure')
    for entry in entries:
        old=entry.value
        new=properties_type(old.description,old.quote_currency,old.contract_multiplier,
            old.minimum_price_variation,step,old.market_ticker,old.minimum_order_size,
            old.price_magnifier,old.strike_multiplier)
        key=None if entry.key.symbol=='[*]' else entry.key.symbol
        if not database.set_entry(market,key,equity_type,new):
            raise RuntimeError('Could not override research equity lot size')

class IdentityBridgeController:
    """Explicit data-identity repair, not a sale, purchase, or a stale-price extension."""
    def __init__(self,algorithm,rules,make_symbol,subscribe):
        self.algorithm=algorithm;self.subscribe=subscribe;self.transfers=[]
        self.rules=[{'config':dict(rule),'old':make_symbol(rule['from_sid'],rule['from_label']),
                     'new':make_symbol(rule['to_sid'],rule['to_label']),
                     'prepared':False,'done':False,'held_before_effective':False} for rule in rules]

    def advance(self,data):
        a=self.algorithm
        for item in self.rules:
            rule=item['config'];old=item['old'];new=item['new']
            if item['done']:continue
            held=old in a.securities and a.portfolio[old].invested
            if str(a.time.date())<rule['effective_date']:
                item['held_before_effective']=bool(held)
                continue
            if not held:
                if item['held_before_effective']:
                    raise RuntimeError('Rename source position disappeared before verified transfer: '+rule['from_sid'])
                continue
            if old in data.bars and data.bars[old].end_time>=a.time:
                raise RuntimeError('Rename source feed is still active; vendor identity changed, re-verify bridge: '+rule['from_sid'])
            if not item['prepared']:
                actual=self.subscribe(new)
                if str(actual.id)!=rule['to_sid']:
                    raise RuntimeError('Continuation subscription changed the verified SID')
                item['new']=new=actual;item['prepared']=True
                a.log('IDENTITY_BRIDGE_SUBSCRIBED '+json.dumps({'date':str(a.time.date()),
                    'from_sid':rule['from_sid'],'to_sid':rule['to_sid']},sort_keys=True))
            if new not in data.bars:continue
            bar=data.bars[new]
            if bar.end_time>a.time:raise RuntimeError('Future continuation bar')
            if bar.end_time!=a.time:continue
            if a.pending is not None or a.transactions.get_open_orders():continue
            self._transfer(item)

    def _transfer(self,item):
        a=self.algorithm;rule=item['config'];old=item['old'];new=item['new']
        old_h=a.portfolio[old];new_h=a.portfolio[new]
        if float(new_h.quantity)!=0:raise RuntimeError('Rename continuation already held; refusing double exposure')
        quantity=float(old_h.quantity);basis=float(old_h.average_price)
        old_price=float(a.securities[old].price);new_price=float(a.securities[new].price)
        if not all(math.isfinite(v) and v>0 for v in [quantity,basis,old_price,new_price]):
            raise RuntimeError('Invalid rename quantity/basis/prices')
        a.portfolio.invalidate_total_portfolio_value()
        cash_before=float(a.portfolio.cash);fees_before=float(a.portfolio.total_fees)
        nav_before=float(a.portfolio.total_portfolio_value)
        expected_nav=nav_before+quantity*(new_price-old_price)
        try:
            old_h.set_holdings(0.,0.)
            new_h.set_holdings(basis,quantity)
            a.portfolio.invalidate_total_portfolio_value()
            if abs(float(old_h.quantity))>rule['quantity_tolerance'] or abs(float(new_h.quantity)-quantity)>rule['quantity_tolerance']:
                raise RuntimeError('Rename did not preserve share quantity')
            if abs(float(new_h.average_price)-basis)*quantity>rule['nav_tolerance_usd']:
                raise RuntimeError('Rename changed cost basis')
            if abs(float(a.portfolio.cash)-cash_before)>rule['cash_tolerance_usd']:
                raise RuntimeError('Rename changed cash')
            if abs(float(a.portfolio.total_fees)-fees_before)>rule['cash_tolerance_usd']:
                raise RuntimeError('Rename introduced a trading fee')
            if abs(float(a.portfolio.total_portfolio_value)-expected_nav)>rule['nav_tolerance_usd']:
                raise RuntimeError('Rename NAV does not match the actual continuation price')
        except Exception:
            new_h.set_holdings(0.,0.);old_h.set_holdings(basis,quantity)
            a.portfolio.invalidate_total_portfolio_value()
            raise
        item['done']=True
        record={'time':str(a.time),'from_sid':rule['from_sid'],'to_sid':rule['to_sid'],
                'quantity':quantity,'average_price':basis,'cash_change':float(a.portfolio.cash)-cash_before,
                'fee_change':float(a.portfolio.total_fees)-fees_before,
                'old_mark':old_price,'continuation_mark':new_price,
                'nav_change':float(a.portfolio.total_portfolio_value)-nav_before,
                'expected_market_move':quantity*(new_price-old_price)}
        self.transfers.append(record)
        a.log('IDENTITY_BRIDGE_TRANSFER '+json.dumps(record,sort_keys=True))
        a.set_runtime_statistic('Identity bridges applied',str(len(self.transfers)))

    def check_filled_order(self,event):
        # After the public announcement and final formation, no strategy sale of
        # this source is planned. A native delisting sale must not silently become cash.
        if float(event.fill_quantity)>=0:return
        for item in self.rules:
            if (not item['done'] and event.symbol==item['old']
                    and str(self.algorithm.time.date())>=item['config']['announced_date']):
                raise RuntimeError('Rename source sold before verified transfer: '+item['config']['from_sid'])

    def unresolved_held(self):
        a=self.algorithm
        return any(not item['done'] and str(a.time.date())>=item['config']['effective_date']
                   and (item['held_before_effective'] or (item['old'] in a.securities and a.portfolio[item['old']].invested)) for item in self.rules)

class ProbeFee(FeeModel):
    def get_order_fee(self,p):
        return OrderFee(CashAmount(fee_amount(float(p.order.quantity),float(p.security.price),p.fill_price,CONFIG['fee_bps']),'USD'))

class IdentityBridgeProbe(QCAlgorithm):
    def initialize(self):
        expected={'clock_ticker','time_zone','start_date','end_date','initial_cash','probe_quantity','quantity_step','cash_buffer','fee_bps','slippage_bps','identity_bridges'}
        if set(CONFIG)!=expected:raise ValueError('Probe CONFIG missing/unknown keys: '+str(set(CONFIG)^expected))
        if self.live_mode:raise RuntimeError('Backtest only')
        self.log('CONFIG SOURCE: dv_identity_bridge_probe.py/main.py')
        self.log('CONFIG '+json.dumps(CONFIG,sort_keys=True))
        first=date.fromisoformat(CONFIG['start_date']);last=date.fromisoformat(CONFIG['end_date'])
        self.set_start_date(first.year,first.month,first.day);self.set_end_date(last.year,last.month,last.day)
        self.set_time_zone(CONFIG['time_zone'])
        self.set_cash(CONFIG['initial_cash']);self.pending=None;self.seeded=False;self.fresh_after_bridge=False;self.filled_ids=set();self.latest_fresh_end=None
        self.set_brokerage_model(BrokerageName.QUANT_CONNECT_BROKERAGE,AccountType.MARGIN)
        configure_equity_lot_size(SymbolPropertiesDatabase.from_data_folder(),SymbolProperties,Market.USA,SecurityType.EQUITY,CONFIG['quantity_step'])
        self.add_security_initializer(self._init_security)
        self.bridge=IdentityBridgeController(self,CONFIG['identity_bridges'],
            lambda sid,label:Symbol(SecurityIdentifier.parse(sid),label),self._subscribe)
        self.old=self._subscribe(self.bridge.rules[0]['old'])
        if str(self.old.id)!=CONFIG['identity_bridges'][0]['from_sid']:raise RuntimeError('Seed SID changed')
        # Keep OnData advancing after the old feed stops so the new subscription can activate.
        self.clock=self.add_equity(CONFIG['clock_ticker'],Resolution.MINUTE,fill_forward=False,
            data_normalization_mode=DataNormalizationMode.RAW).symbol
        self.reported_days=set()
        self.log('BRIDGE_PROBE_INITIALIZED clock='+str(self.clock)+' old_sid='+str(self.old.id))

    def _init_security(self,security):
        if abs(float(security.symbol_properties.lot_size)-CONFIG['quantity_step'])>1e-12:
            raise RuntimeError('Research lot override unavailable')
        security.set_leverage(1);security.set_fee_model(ProbeFee())
        security.set_slippage_model(ConstantSlippageModel(CONFIG['slippage_bps']/10000))

    def _subscribe(self,symbol):
        return self.add_security(symbol,Resolution.HOUR,fill_forward=False,
            data_normalization_mode=DataNormalizationMode.RAW).symbol

    def on_data(self,data):
        self.bridge.advance(data)
        day=str(self.time.date())
        if self.clock in data.bars and day not in self.reported_days:
            self.reported_days.add(day)
            self.log('BRIDGE_PROBE_DAY '+json.dumps({'date':day,'seeded':self.seeded,
                'old_quantity':float(self.portfolio[self.old].quantity),
                'subscribed':self.bridge.rules[0]['prepared'],'transfers':len(self.bridge.transfers)}))
            if day>=CONFIG['identity_bridges'][0]['effective_date'] and not self.seeded:
                raise RuntimeError('Original holding was not seeded before rename; inspect old feed')
        if not self.seeded and self.old in data.bars:
            bar=data.bars[self.old]
            if bar.end_time!=self.time:
                raise RuntimeError('Seed bar is not current: bar='+str(bar.end_time)+' algorithm='+str(self.time))
            if str(self.time.date())>=CONFIG['identity_bridges'][0]['effective_date']:
                raise RuntimeError('Could not seed original holding before rename')
            q=CONFIG['probe_quantity']
            if q*float(bar.close)>float(self.portfolio.cash)*(1-CONFIG['cash_buffer']):raise RuntimeError('Probe cash buffer')
            ticket=self.market_order(self.old,q)
            if ticket.status!=OrderStatus.FILLED:raise RuntimeError('Seed order was not filled')
            if abs(float(self.portfolio[self.old].quantity)-q)>1e-8:raise RuntimeError('Seed fractional quantity mismatch')
            self.seeded=True
            self.log('BRIDGE_PROBE_SEEDED '+json.dumps({'time':str(self.time),'quantity':q,
                'average_price':float(self.portfolio[self.old].average_price)}))
        if self.bridge.transfers:
            new=self.bridge.rules[0]['new']
            if new in data.bars and data.bars[new].end_time==self.time:
                self.fresh_after_bridge=True;self.latest_fresh_end=self.time
                self.set_runtime_statistic('Latest continuation',str(self.time))

    def on_order_event(self,event):
        if event.status in {OrderStatus.INVALID,OrderStatus.CANCELED}:raise RuntimeError('Probe order failed')
        if event.status==OrderStatus.FILLED:
            self.bridge.check_filled_order(event)
            self.filled_ids.add(event.order_id)

    def on_end_of_algorithm(self):
        self.log('BRIDGE_PROBE_END '+json.dumps({'time':str(self.time),'seeded':self.seeded,
            'transfers':len(self.bridge.transfers),'latest_fresh':str(self.latest_fresh_end),
            'clock_sessions':len(self.reported_days)}))
        if self.latest_fresh_end is None or str(self.latest_fresh_end.date())!=CONFIG['end_date']:
            raise RuntimeError('Probe did not reach a fresh final continuation session')
        if not self.seeded or len(self.bridge.transfers)!=1 or not self.fresh_after_bridge or self.bridge.unresolved_held():
            raise RuntimeError('Rename bridge probe incomplete')
        if len(self.filled_ids)!=1:raise RuntimeError('Rename unexpectedly created an order')
        new=self.bridge.rules[0]['new']
        if float(self.portfolio[self.old].quantity)!=0 or abs(float(self.portfolio[new].quantity)-CONFIG['probe_quantity'])>1e-8:
            raise RuntimeError('Final position quantity mismatch')
        self.log('PASS: native same-issuer identity bridge; shares/basis/cash/fees checked')
        self.set_runtime_statistic('Rename bridge probe','PASS')
