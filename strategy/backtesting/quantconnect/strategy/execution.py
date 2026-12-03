"""Pure execution planning; all arguments explicit and all prices already observable."""
import math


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


def target_quantities(nav, weights, prices, cash_buffer):
    if not math.isfinite(nav) or nav<=0 or not 0<=cash_buffer<1:
        raise ValueError('Invalid NAV/cash buffer')
    if abs(sum(weights.values())-1)>1e-8 or any(not math.isfinite(w) or w<0 for w in weights.values()):
        raise ValueError('Target weights must be finite, nonnegative and sum to one')
    out={}
    for symbol,weight in weights.items():
        price=prices[symbol]
        if not math.isfinite(price) or price<=0:
            raise ValueError('Invalid target-sizing price')
        out[symbol]=math.floor(nav*(1-cash_buffer)*weight/price)
    return out


def trade_deltas(targets,current):
    symbols=set(targets)|set(current)
    deltas=[(s,(targets[s] if s in targets else 0)-(current[s] if s in current else 0)) for s in symbols]
    return sorted([(s,q) for s,q in deltas if q],key=lambda item:(item[1],str(item[0])))


def required_work_steps(candidates,batch):
    if candidates<0 or batch<=0:
        raise ValueError('Invalid worker capacity inputs')
    return (candidates+batch-1)//batch+2
