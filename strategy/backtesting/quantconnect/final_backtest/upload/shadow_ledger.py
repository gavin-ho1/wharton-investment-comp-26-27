"""Independent cash/position books; alternative fills are simulations, never native orders."""
import math
from execution import fee_amount,trade_deltas
from sizing_rules import quantities

RELEASE_ID = '2026-12-03-raw-sizing3-gold'


class ShadowBook:
    def __init__(self,name,capital,execution,maximum_fills):
        self.name=name;self.cash=float(capital);self.execution=execution;self.maximum_fills=maximum_fills
        self.positions={};self.basis={};self.fees=0.;self.turnover=0.;self.fills=[]
        self.actions=[];self.values=[];self.scales=[];self.exposures=[];self.last_stale_age=0.

    def nav(self,prices):
        total=self.cash
        for s,q in self.positions.items():
            if q:
                price=float(prices[s])
                if not math.isfinite(price) or price<=0:raise RuntimeError('Invalid shadow mark')
                total+=q*price
        if not math.isfinite(total) or total<=0:raise RuntimeError('Invalid shadow NAV')
        return total

    def fill(self,symbol,quantity,price,fee,when,kind):
        zero_settlement=(price==0 and quantity<0 and kind=='native_delisting_unit_settlement')
        if not all(math.isfinite(v) for v in [quantity,price,fee]) or price<0 or (price==0 and not zero_settlement) or fee<0:
            raise RuntimeError('Invalid virtual fill')
        before=self.positions[symbol] if symbol in self.positions else 0.
        after=before+quantity
        if after<-1e-8:raise RuntimeError('Virtual fill would open a short position')
        if quantity>0:
            cost=before*(self.basis[symbol] if symbol in self.basis else 0.)+quantity*price
            self.basis[symbol]=cost/after
        self.positions[symbol]=0. if abs(after)<1e-10 else after
        if self.positions[symbol]==0:self.positions.pop(symbol);self.basis.pop(symbol,None)
        self.cash-=quantity*price+fee;self.fees+=fee;self.turnover+=abs(quantity*price)
        if self.cash<-self.execution['max_negative_cash']:raise RuntimeError('Virtual order exceeded cash buffer')
        self.fills.append({'time':str(when),'sid':str(symbol.id),'ticker':str(symbol),
            'quantity':quantity,'price':price,'fee':fee,'kind':kind,'cash_after':self.cash})
        if len(self.fills)>self.maximum_fills:raise RuntimeError('Virtual fill retention limit exceeded')
        return self.fills[-1]

    def rebalance(self,weights,prices,when,kind):
        targets=quantities(self.nav(prices),weights,prices,
            self.execution['cash_buffer'],self.execution['quantity_step'])
        result=[]
        for symbol,quantity in trade_deltas(targets,self.positions):
            price=prices[symbol]*(1+math.copysign(self.execution['slippage_bps']/10000,quantity))
            fee=fee_amount(quantity,prices[symbol],price,self.execution['fee_bps'])
            result.append(self.fill(symbol,quantity,price,fee,when,kind))
        return result

    def dividend(self,symbol,distribution,when):
        if not math.isfinite(distribution) or distribution<0:raise RuntimeError('Invalid dividend')
        if symbol not in self.positions:return
        amount=self.positions[symbol]*distribution;self.cash+=amount
        self.actions.append({'time':str(when),'kind':'dividend','sid':str(symbol.id),'cash':amount})

    def split(self,symbol,factor,cash_in_lieu_price,when):
        if symbol not in self.positions:return
        if not math.isfinite(factor) or factor<=0 or cash_in_lieu_price<=0:raise RuntimeError('Invalid split')
        # LEAN ApplySplit truncates to INTEGER shares, even with research lot metadata.
        # Match its cash-in-lieu accounting; do not assume fractional split retention.
        unrounded=self.positions[symbol]/factor;quantity=float(int(unrounded))
        credit=(unrounded-quantity)*cash_in_lieu_price
        self.cash+=credit;self.positions[symbol]=quantity;self.basis[symbol]*=factor
        if quantity==0:self.positions.pop(symbol);self.basis.pop(symbol)
        self.actions.append({'time':str(when),'kind':'split','sid':str(symbol.id),'factor':factor,'cash_in_lieu':credit})

    def migrate(self,source,target,when):
        if source not in self.positions:return
        if target in self.positions:raise RuntimeError('Virtual rename would double exposure')
        self.positions[target]=self.positions.pop(source);self.basis[target]=self.basis.pop(source)
        self.actions.append({'time':str(when),'kind':'identity','source':str(source.id),'target':str(target.id)})

    def settle(self,symbol,price,fee_per_share,when):
        if symbol not in self.positions:return None
        quantity=self.positions[symbol]
        return self.fill(symbol,-quantity,price,quantity*fee_per_share,when,'native_delisting_unit_settlement')
