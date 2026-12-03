"""Explicit end-of-session external flows; matched benchmark execution timing."""
from datetime import date
import math


def validate_funding(cfg):
    f=cfg['funding']
    if f['timing']!='formation_session_close' or f['investment_policy']!='next_annual_execution':
        raise ValueError('Unsupported funding timing/investment policy')
    if not isinstance(f['schedule'],list) or not f['schedule']:
        raise ValueError('funding.schedule must be an explicit nonempty list')
    tolerance=f['nav_credit_tolerance_usd']
    if isinstance(tolerance,bool) or not isinstance(tolerance,(int,float)) or not math.isfinite(tolerance) or not 0<tolerance<=.01:
        raise ValueError('Invalid funding.nav_credit_tolerance_usd')
    seen=[]
    for i,event in enumerate(f['schedule']):
        if not isinstance(event,dict) or set(event)!={'date','amount_usd'}:
            raise ValueError('funding.schedule['+str(i)+']: expected only date and amount_usd')
        try:when=date.fromisoformat(event['date'])
        except (TypeError,ValueError) as exc:
            raise ValueError('Invalid funding.schedule date') from exc
        if when.isoformat()!=event['date']:
            raise ValueError('Funding date must use canonical YYYY-MM-DD')
        amount=event['amount_usd']
        if isinstance(amount,bool) or not isinstance(amount,(int,float)) or not math.isfinite(amount) or amount<=0:
            raise ValueError('funding.schedule.amount_usd must be finite and positive')
        if not cfg['start_date']<event['date']<cfg['end_date'] or event['date'] not in cfg['decision_dates']:
            raise ValueError('Funding date must be an annual formation date strictly inside the run')
        seen.append(when)
    if seen!=sorted(set(seen)):
        raise ValueError('funding.schedule dates must be ordered and unique')


class FundingLedger:
    def __init__(self,cfg):
        validate_funding(cfg)
        self.schedule=[(date.fromisoformat(e['date']),float(e['amount_usd'])) for e in cfg['funding']['schedule']]
        self.cursor=0
        self.total_deposits=0.0
        self.benchmark_idle_cash=float(cfg['initial_cash'])
        self.intraday_benchmark_purchase=None

    @property
    def complete(self):return self.cursor==len(self.schedule) and self.intraday_benchmark_purchase is None

    def deposit_at_close(self,when,cash):
        if self.cursor==len(self.schedule):return 0.0
        scheduled,amount=self.schedule[self.cursor]
        if when<scheduled:return 0.0
        if when>scheduled:raise RuntimeError('Missed scheduled funding date: '+str(scheduled))
        cash.add_amount(amount)
        self.benchmark_idle_cash+=amount
        self.total_deposits+=amount
        self.cursor+=1
        return amount

    def invest_benchmark_cash(self,price):
        if not math.isfinite(price) or price<=0:raise ValueError('Invalid benchmark execution price')
        if self.intraday_benchmark_purchase is not None:
            raise RuntimeError('Previous intraday benchmark purchase not marked')
        if self.benchmark_idle_cash:
            self.intraday_benchmark_purchase=(self.benchmark_idle_cash,price)
            self.benchmark_idle_cash=0.0

    def mark_benchmark(self,wealth,previous_close,close,distribution):
        if not all(math.isfinite(v) for v in [wealth,previous_close,close,distribution]) or min(wealth,previous_close,close)<=0:
            raise ValueError('Invalid benchmark valuation inputs')
        # Prior wealth includes any deposit waiting in cash. New shares purchased
        # after the ex-dividend opening do not receive that day's distribution.
        purchase=self.intraday_benchmark_purchase
        amount=0.0 if purchase is None else purchase[0]
        invested_before=wealth-self.benchmark_idle_cash-amount
        if invested_before<0:raise RuntimeError('Benchmark cash exceeds wealth')
        result=invested_before*(close+distribution)/previous_close+self.benchmark_idle_cash
        if purchase is not None:result+=amount*close/purchase[1]
        self.intraday_benchmark_purchase=None
        return result


RELEASE_ID = '2026-11-30-identity-bridge2'
