"""Pure execution planning; all arguments explicit and all prices already observable."""
import math
import json
from datetime import date
from decimal import Decimal, ROUND_FLOOR


def fee_amount(quantity, security_price, fill_price, bps):
    price=security_price if fill_price is None else fill_price
    if not math.isfinite(float(price)) or float(price)<=0 or bps<0:
        raise ValueError('Invalid fee price/rate')
    return abs(float(quantity))*float(price)*bps/10000


def fresh_common_prices(bars, symbols, expected_end):
    out={}
    for symbol in symbols:
        if symbol not in bars:
            return None
        bar=bars[symbol]
        if bar.end_time>expected_end:
            raise ValueError('Future execution/valuation bar')
        if bar.end_time!=expected_end:
            return None
        price=float(bar.close)
        if not math.isfinite(price) or price<=0:
            raise ValueError('Nonpositive/nonfinite execution/valuation close')
        out[symbol]=price
    return out


def target_quantities(nav, weights, prices, cash_buffer, quantity_step):
    if not math.isfinite(nav) or nav<=0 or not 0<=cash_buffer<1:
        raise ValueError('Invalid NAV/cash buffer')
    if abs(sum(weights.values())-1)>1e-8 or any(not math.isfinite(w) or w<0 for w in weights.values()):
        raise ValueError('Target weights must be finite, nonnegative and sum to one')
    if not math.isfinite(quantity_step) or not 0<quantity_step<=1:
        raise ValueError('Invalid share quantity step')
    step=Decimal(str(quantity_step))
    out={}
    for symbol,weight in weights.items():
        price=prices[symbol]
        if not math.isfinite(price) or price<=0:
            raise ValueError('Invalid target-sizing price')
        raw=Decimal(str(nav))*Decimal(str(1-cash_buffer))*Decimal(str(weight))/Decimal(str(price))
        out[symbol]=float((raw/step).to_integral_value(rounding=ROUND_FLOOR)*step)
    return out


def trade_deltas(targets,current):
    symbols=set(targets)|set(current)

    deltas=[(s,float(Decimal(str(targets[s] if s in targets else 0))-Decimal(str(current[s] if s in current else 0)))) for s in symbols]
    return sorted([(s,q) for s,q in deltas if q],key=lambda item:(item[1],str(item[0])))


def required_work_steps(candidates,batch):
    if candidates<0 or batch<=0:
        raise ValueError('Invalid worker capacity inputs')
    return (candidates+batch-1)//batch+2


def observe_market_data(data, now, observed, split_occurred):
    """Preserve last trade and known corporate actions until a fresh bar replaces it."""
    for symbol,event in data.splits.items():
        if event.type!=split_occurred or symbol not in observed:
            continue
        factor=float(event.split_factor)
        if not math.isfinite(factor) or factor<=0:
            raise RuntimeError('Invalid split factor: '+str(symbol))
        mark=observed[symbol]
        if event.time>now:
            raise RuntimeError('Future split event: '+str(symbol))
        if mark['time']>=event.time:
            mark['actions'].append({'kind':'split','effective_at':str(event.time),'applied_to_mark':False})
            continue
        mark['split_close']*=factor
        mark['adjusted_close']*=factor
        mark['actions'].append({'kind':'split','factor':factor,'observed_at':str(now),'effective_at':str(event.time),'applied_to_mark':True})
    for symbol,event in data.dividends.items():
        if symbol not in observed:
            continue
        amount=float(event.distribution)
        if not math.isfinite(amount) or amount<0:
            raise RuntimeError('Invalid dividend distribution: '+str(symbol))
        if event.time>now:
            raise RuntimeError('Future dividend event: '+str(symbol))
        if observed[symbol]['time']>=event.time:
            observed[symbol]['actions'].append({'kind':'dividend','effective_at':str(event.time),'applied_to_mark':False})
            continue
        observed[symbol]['adjusted_close']-=amount
        observed[symbol]['actions'].append({'kind':'dividend','distribution':amount,'observed_at':str(now),'effective_at':str(event.time),'applied_to_mark':True})
    for symbol,bar in data.bars.items():
        if bar.end_time>now:
            raise RuntimeError('Future observed bar: '+str(symbol))
        price=float(bar.close)
        if not math.isfinite(price) or price<=0:
            raise RuntimeError('Invalid observed bar close: '+str(symbol))
        observed[symbol]={'time':bar.end_time,'close':price,'split_close':price,
                          'adjusted_close':price,'actions':[]}


def valuation_prices(bars, symbols, last_observed, securities, expected_end, benchmark, max_age_hours):
    """Audited corporate-action-aware stale marks, never executable synthetic prices."""
    benchmark_price=fresh_common_prices(bars,{benchmark},expected_end)
    if benchmark_price is None:
        raise RuntimeError('Missing fresh benchmark close: '+str(benchmark)+' at '+str(expected_end))
    prices=dict(benchmark_price);stale=[];errors=[]
    for symbol in sorted(set(symbols)-{benchmark},key=str):
        fresh=fresh_common_prices(bars,{symbol},expected_end)
        if fresh is not None:
            prices[symbol]=fresh[symbol]
            continue
        if symbol not in last_observed:
            errors.append(str(symbol)+': no observed bar timestamp/price')
            continue
        mark=last_observed[symbol]
        observed=mark['time']
        age=(expected_end-observed).total_seconds()/3600
        if age<0:
            errors.append(str(symbol)+': future observed bar '+str(observed));continue
        if age>max_age_hours:
            errors.append(str(symbol)+': mark age '+format(age,'.2f')+'h exceeds '+str(max_age_hours)+'h; last='+str(observed));continue
        engine_price=float(securities[symbol].price)
        price=mark['adjusted_close']
        if not math.isfinite(engine_price) or engine_price<=0 or not math.isfinite(price) or price<=0:
            errors.append(str(symbol)+': invalid LEAN/observed mark');continue
        # LEAN may carry the split-adjusted raw close or already apply the ex-date
        # price adjustment. Neither permits an unexplained price-source change.
        if not any(math.isclose(engine_price,v,rel_tol=1e-8,abs_tol=1e-8)
                   for v in [mark['split_close'],price]):
            errors.append(str(symbol)+': unexplained LEAN mark change; observed='+str(mark['close'])+' engine='+str(engine_price));continue
        prices[symbol]=price
        stale.append({'symbol':str(symbol),'last_observed_bar':str(observed),
                      'age_hours':age,'mark_price':price,'engine_mark_price':engine_price,
                      'actions':list(mark['actions']),
                      'mark_source':'corporate_action_adjusted_observed_close' if any(a['applied_to_mark'] for a in mark['actions']) else 'observed_close'})
    if errors:
        raise RuntimeError('Unusable session valuation at '+str(expected_end)+': '+'; '.join(errors))
    return prices,stale


def mark_passive_benchmark(wealth,previous_close,close,distribution,idle_cash,purchase):
    """Initial/deposited capital earns returns only after actual entry time."""
    amount=0.0 if purchase is None else purchase[0]
    invested_before=wealth-idle_cash-amount
    if invested_before<0:
        raise RuntimeError('Benchmark cash exceeds wealth')
    result=invested_before*(close+distribution)/previous_close+idle_cash
    if purchase is not None:
        result+=amount*close/purchase[1]
    return result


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


RELEASE_ID = '2026-12-03-raw-sizing3-gold'


def validate_release_modules(expected,modules):
    """Reject mixed runtime files before price/fundamental history requests."""
    for module in modules:
        if not hasattr(module,'RELEASE_ID'):
            raise RuntimeError('Stale/mixed release: '+module.__name__+'.py has no RELEASE_ID; replace runtime files together')
        if module.RELEASE_ID!=expected:
            raise RuntimeError('Stale/mixed release: '+module.__name__+'.py has '+str(module.RELEASE_ID)+'; expected '+expected)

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
