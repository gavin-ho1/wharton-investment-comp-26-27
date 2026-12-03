"""Annual historical stock selection + EP + joint Bates/Jorion cloud replay."""
from AlgorithmImports import *
from datetime import date, timedelta
from collections import Counter
import json
import importlib
import math
from time import perf_counter
from inspect import signature
from performance import summarize
import numpy as np
import pandas as pd

from strategy_config import CONFIG
from config_validation import validate_config
from fundamentals import value, number, snapshot, cheap_screen, collect_statements, features, MissingData
from factor_math import screen_failures, rank
from execution import fee_amount, fresh_common_prices, target_quantities, trade_deltas, required_work_steps, valuation_prices, observe_market_data, mark_passive_benchmark, configure_equity_lot_size, validate_release_modules, IdentityBridgeController
from portfolio import allocate, validate_allocator_runtime
from selection_engine import HistoricalSelectionEngine
from funding import FundingLedger


RELEASE_ID = '2026-11-30-identity-bridge2'

class ReplayFee(FeeModel):
    def __init__(self,bps):
        self.rate=bps/10000

    def get_order_fee(self,parameters):
        amount=fee_amount(float(parameters.order.quantity),float(parameters.security.price),parameters.fill_price,self.rate*10000)
        return OrderFee(CashAmount(amount,'USD'))


class GlanceHistoricalStrategy(QCAlgorithm):
    def initialize(self):

        self.replay_initialized=False
        self.replay_phase='initializing'
        self.replay_failure=None
        self.submitted=0
        self.completed_orders=0
        self._formation_work=None
        self._last_work_time=None
        self._universe_refresh=None
        self.preflight_complete=False
        self._observed_marks={}
        self._delisting_symbols=set()
        self._expected_close_date=None
        self.valuation_audit={'stale_sessions':0,'stale_marks':0,'max_mark_age_hours':0.0}
        if self.live_mode:
            raise RuntimeError('This project is a historical research replay only')
        self.cfg=validate_config(CONFIG)
        self._funding=FundingLedger(self.cfg)
        self.external_flows=[]
        self.log('CONFIG SOURCE: uploaded strategy_config.py')
        def emit(obj,path):
            if isinstance(obj,dict):
                for k,v in obj.items():
                    emit(v,path+'.'+k)
                if not obj:
                    self.log(path+'={}')
            else:
                self.log(path+'='+json.dumps(obj,sort_keys=True))
        emit(self.cfg,'CONFIG')
        validate_release_modules(RELEASE_ID,[importlib.import_module(name) for name in ['execution', 'selection_engine', 'thematic', 'portfolio', 'ep_math', 'config_validation', 'performance', 'strategy_config', 'funding']])
        self.log('REPLAY_RELEASE '+RELEASE_ID)
        if len(signature(summarize).parameters)!=4:
            raise RuntimeError('Stale performance.py for this variant; replace all release files together')
        validate_allocator_runtime(self.cfg)
        self.log('ALLOCATOR_RUNTIME_CHECK_COMPLETE: helper/config wiring only; no historical performance')
        self.log('REPLAY_SCOPE: HRC client selection + historical thematic STOCK candidates; historical-universe stock ranks; no current reference membership filters; matched dated 12-month financial feeds; SPY broad ETF proxy; separate thematic and defense STOCK selection; qualitative tech >= market view; vendor classification/PIT limitations remain')
        start=date.fromisoformat(self.cfg['start_date']);end=date.fromisoformat(self.cfg['end_date'])
        self.set_start_date(start.year,start.month,start.day)
        self.set_end_date(end.year,end.month,end.day)
        self.set_time_zone(self.cfg['time_zone'])
        self.settings.daily_precise_end_time=self.cfg['execution']['daily_precise_end_time']
        self.set_cash(self.cfg['initial_cash'])
        self.set_brokerage_model(BrokerageName.QUANT_CONNECT_BROKERAGE,AccountType.MARGIN)
        self.set_risk_free_interest_rate_model(InterestRateProvider())
        self.add_security_initializer(self._initialize_security)
        self.universe_settings.resolution=Resolution.HOUR
        self.universe_settings.fill_forward=False
        self.universe_settings.data_normalization_mode=DataNormalizationMode.RAW
        self.universe_settings.leverage=1
        self.universe_settings.asynchronous=False
        self.proxy_symbols={}
        for ticker in self.cfg['proxies']:
            sec=self.add_equity(ticker,Resolution.HOUR,fill_forward=False,data_normalization_mode=DataNormalizationMode.RAW)
            self.proxy_symbols[ticker]=sec.symbol
        self.market=self.proxy_symbols[self.cfg['benchmark']]
        self.clock=self.add_equity(self.cfg['clock_ticker'],Resolution.MINUTE,fill_forward=False,
            data_normalization_mode=DataNormalizationMode.RAW).symbol
        self._session_date=None
        self._session_close=None
        self.set_benchmark(self.market)
        self.decisions=[date.fromisoformat(d) for d in self.cfg['decision_dates']]
        self.next_formation=0
        self.pending=None
        self.formation_date=None
        self.submitted=0
        self.completed_orders=0
        self.strategy_values=[]
        self.benchmark_values=[]
        self.rf_values=[]
        self.previous_benchmark=None
        self.benchmark_wealth=float(self.cfg['initial_cash'])
        self.benchmark_dividends=0.
        self.last_eod=None
        self._identity_bridges=IdentityBridgeController(self,self.cfg['identity_bridges'],
            lambda sid,label:Symbol(SecurityIdentifier.parse(sid),label),self._subscribe_continuation)
        self._selection=HistoricalSelectionEngine(self)
        self._selection.initialize_historical_selection()
        self.add_universe(self._selection._select)

        self.replay_initialized=True
        self.replay_phase='waiting_for_first_universe'
        self.debug('REPLAY_INITIALIZED start='+self.cfg['start_date']+' end='+self.cfg['end_date'])

    def _subscribe_continuation(self,symbol):
        return self.add_security(symbol,Resolution.HOUR,fill_forward=False,
            data_normalization_mode=DataNormalizationMode.RAW).symbol

    def _initialize_security(self,security):
        security.set_leverage(1)
        security.set_fee_model(ReplayFee(self.cfg['execution']['fee_bps']))
        security.set_slippage_model(ConstantSlippageModel(self.cfg['execution']['slippage_bps']/10000))

    def _price_histories(self,symbols,start,cutoff,normalization):
        """One multi-symbol request, with explicit dates and normalization mode."""
        self.price_history_rejections={}
        history=self.history(list(symbols.values()),start.to_pydatetime(),cutoff.to_pydatetime(),Resolution.DAILY,
            fill_forward=False,data_normalization_mode=normalization)
        if history.empty or 'close' not in history:
            raise MissingData('no_price_history')
        out={}
        for name,symbol in symbols.items():
            try:
                series=history.loc[symbol,'close'].copy()
            except KeyError:
                reason='missing_symbol_rows'
                self.price_history_rejections[reason]=self.price_history_rejections[reason]+1 if reason in self.price_history_rejections else 1
                continue
            if isinstance(series.index,pd.MultiIndex):
                series=series.droplevel(0)
            series.index=pd.to_datetime(series.index).tz_localize(None).normalize()
            series=series.loc[series.index<cutoff].sort_index()
            reason=None
            if series.empty:reason='empty_before_cutoff'
            elif series.index.duplicated().any():reason='duplicate_index'
            elif not np.isfinite(series).all():reason='nonfinite'
            elif (series<=0).any():reason='nonpositive'
            if reason is not None:
                self.price_history_rejections[reason]=self.price_history_rejections[reason]+1 if reason in self.price_history_rejections else 1
                continue
            out[name]=series.astype(float)
        return out


    def _work_minutes_before_deadline(self):
        midnight=self.time.replace(hour=0,minute=0,second=0,microsecond=0)
        opening=self.securities[self.clock].exchange.hours.get_next_market_open(midnight,False)
        minutes=int((self._close_for_day()-opening).total_seconds()/60)
        return max(0,minutes-self.cfg['execution']['formation_deadline_minutes_before_close']-1)

    def _close_for_day(self):
        if self._session_date!=self.time.date():
            midnight=self.time.replace(hour=0,minute=0,second=0,microsecond=0)
            self._session_close=self.securities[self.clock].exchange.hours.get_next_market_close(midnight,False)
            self._session_date=self.time.date()
        return self._session_close

    def _next_session_date(self,after):
        midnight=(pd.Timestamp(after)+pd.Timedelta(days=1)).to_pydatetime()
        return self.securities[self.clock].exchange.hours.get_next_market_open(midnight,False).date()

    def _execute_pending(self,data):
        if self.pending is None or self.time.date()<=self.formation_date:
            return
        # A market order at the closing timestamp can become next-day MOO.
        if self.time >= self._close_for_day():
            return
        intended=self._next_session_date(self.formation_date)
        if self.time.date()!=intended:
            raise RuntimeError('Missed intended annual execution session: '+str(intended))
        self.replay_phase='next_session_hourly_execution'
        held={h.symbol:float(h.quantity) for h in self.portfolio.values() if h.invested}
        symbols=set(self.pending)|set(held)|{self.market}
        if self.clock in symbols:
            raise RuntimeError('Untraded clock must not enter portfolio')
        prices=fresh_common_prices(data.bars,symbols,self.time)
        if prices is None:
            return
        for symbol in symbols:
            sec=self.securities[symbol]
            if not sec.is_tradable or not sec.has_data or float(sec.price)<=0:
                raise RuntimeError('Selected execution security is not tradable with observable data')
        if self.transactions.get_open_orders():
            raise RuntimeError('Unexpected outstanding orders before annual execution')
        targets=target_quantities(float(self.portfolio.total_portfolio_value),self.pending,prices,
                                  self.cfg['execution']['cash_buffer'],self.cfg['execution']['quantity_step'])
        for symbol,quantity in trade_deltas(targets,held):
            ticket=self.market_order(symbol,quantity,asynchronous=False,
                tag='annual historical formation; next-session common hourly close')
            if ticket.status!=OrderStatus.FILLED:
                raise RuntimeError('Annual market order did not fully fill; stop before further purchases')
        if float(self.portfolio.cash)<-self.cfg['execution']['max_negative_cash']:
            raise RuntimeError('Annual execution exceeded available cash')
        zero_targets=[str(symbol) for symbol,quantity in targets.items() if quantity==0]
        self.log('EXECUTION_ROUNDING '+json.dumps({'unfunded_targets':zero_targets,
            'cash_after_orders':float(self.portfolio.cash)},sort_keys=True))
        self._funding.invest_benchmark_cash(prices[self.market])
        self.pending=None
        self.submitted+=1
        self.replay_phase='holding_portfolio'
        self.debug('FORMATION_SUBMITTED count='+str(self.submitted))

    def on_order_event(self,event):
        if event.status in {OrderStatus.INVALID,OrderStatus.CANCELED}:
            self.replay_failure='OrderRejectedOrCanceled'
            raise RuntimeError('Order rejected/canceled; inspect cloud order log before using results')
        if event.status==OrderStatus.FILLED:
            try:
                self._identity_bridges.check_filled_order(event)
            except Exception as exc:
                self.replay_failure=type(exc).__name__
                self.replay_phase='identity_bridge_order'
                raise
            if event.symbol in self._delisting_symbols:
                last=self._observed_marks[event.symbol]['time'] if event.symbol in self._observed_marks else None
                self.log('DELISTING_FILL_AUDIT '+json.dumps({'symbol':str(event.symbol),
                    'fill_price':float(event.fill_price),'quantity':float(event.fill_quantity),
                    'last_observed_bar':str(last),'fill_time':str(self.time)},sort_keys=True))
            self.completed_orders+=1
            if not self.transactions.get_open_orders() and float(self.portfolio.cash)<-self.cfg['execution']['max_negative_cash']:
                raise RuntimeError('Opening gap/costs exceeded cash buffer; replay is not an unlevered valid run')

    def on_data(self,data):
        try:
            self._identity_bridges.advance(data)
            for symbol,event in data.delistings.items():
                if self.portfolio[symbol].invested:
                    self._delisting_symbols.add(symbol)
                    self.log('DELISTING_AUDIT '+json.dumps({'symbol':str(symbol),'type':str(event.type),
                        'observed_at':str(self.time)},sort_keys=True))
            observe_market_data(data,self.time,self._observed_marks,SplitType.SPLIT_OCCURRED)
            if (self.market in data.splits and data.splits[self.market].type==SplitType.SPLIT_OCCURRED
                    and self.previous_benchmark is not None):
                self.previous_benchmark*=float(data.splits[self.market].split_factor)
            if self.market in data.dividends:
                self.benchmark_dividends+=float(data.dividends[self.market].distribution)
            if self.clock not in data.bars:
                return
            if self._expected_close_date is None:
                self._expected_close_date=self.time.date()
            if self.time.date()<self._expected_close_date and self.last_eod==self.time.date():
                return
            if self.time.date()!=self._expected_close_date:
                raise RuntimeError('Missing recorded trading-session close: '+str(self._expected_close_date))
            self._selection._advance_formation()
            self._execute_pending(data)
            if self.time==self._close_for_day():
                self._record_session_close(data)
        except Exception as exc:
            self.replay_failure=type(exc).__name__
            self.debug('REPLAY_FAILURE phase='+self.replay_phase+' exception='+self.replay_failure)
            raise

    def _record_session_close(self,data):
        if self.last_eod==self.time.date() or self.previous_benchmark is None:
            return
        held=[h.symbol for h in self.portfolio.values() if h.invested]
        symbols=set(held)|{self.market}
        policy=self.cfg['execution']
        age_limit=(policy['final_max_mark_age_hours'] if str(self.time.date())==self.cfg['end_date']
                   else policy['max_mark_age_hours'])
        prices,stale=valuation_prices(data.bars,symbols,self._observed_marks,
            self.securities,self.time,self.market,age_limit)
        if stale:
            self.valuation_audit['stale_sessions']+=1
            self.valuation_audit['stale_marks']+=len(stale)
            self.valuation_audit['max_mark_age_hours']=max(self.valuation_audit['max_mark_age_hours'],
                max(mark['age_hours'] for mark in stale))
            self.log('VALUATION_STALE_MARKS '+json.dumps({'date':str(self.time.date()),'marks':stale},sort_keys=True))
            for key,value in self.valuation_audit.items():
                self.set_runtime_statistic('Valuation '+key,str(value))
        # Correct only stale marks across distributions; LEAN's cash/quantity
        # corporate-action accounting remains authoritative. No synthetic fills.
        marked_nav=float(self.portfolio.total_portfolio_value)
        stale_symbols={s for s in symbols if s!=self.market and fresh_common_prices(data.bars,{s},self.time) is None}
        for holding in self.portfolio.values():
            if holding.invested and holding.symbol in stale_symbols:
                marked_nav+=float(holding.quantity)*(prices[holding.symbol]-float(self.securities[holding.symbol].price))
        close=prices[self.market]
        self.benchmark_wealth=self._funding.mark_benchmark(
            self.benchmark_wealth,self.previous_benchmark,close,self.benchmark_dividends)
        before_deposit=float(self.portfolio.total_portfolio_value)
        flow=self._funding.deposit_at_close(self.time.date(),self.portfolio.cash_book['USD'])
        after_deposit=float(self.portfolio.total_portfolio_value)
        if abs((after_deposit-before_deposit)-flow)>self.cfg['funding']['nav_credit_tolerance_usd']:
            raise RuntimeError('Deposit not reflected immediately in LEAN portfolio NAV')
        marked_nav+=flow
        self.benchmark_wealth+=flow
        self.external_flows.append(flow)
        if flow:
            self.log('FUNDING_DEPOSIT '+json.dumps({'date':str(self.time.date()),'amount_usd':flow,
                'total_contributed_usd':self.cfg['initial_cash']+self._funding.total_deposits,
                'investment_policy':self.cfg['funding']['investment_policy']},sort_keys=True))
        self.previous_benchmark=close;self.benchmark_dividends=0.
        self.last_eod=self.time.date()
        self.strategy_values.append((self.time.date(),marked_nav))
        self._expected_close_date=self._next_session_date(self.time.date())
        self.benchmark_values.append((self.time.date(),self.benchmark_wealth))
        self.rf_values.append(float(self.risk_free_interest_rate_model.get_interest_rate(self.time)))
        if self.pending is not None and self.time.date()>self.formation_date:
            raise RuntimeError('Annual orders could not execute during the intended next trading session')
        if self.cfg['run_mode']=='preflight' and self.submitted==1:
            self.preflight_complete=True
            self.debug('REPLAY_PREFLIGHT_COMPLETE: first formation, execution and audited close recorded; no ten-year performance claim')
            self.quit()

    def on_end_of_algorithm(self):
        if self.preflight_complete:
            self.set_runtime_statistic('Replay status','PREFLIGHT COMPLETE — no ten-year return results')
            return
        # LEAN can invoke this during error cleanup. A second exception here can
        # overwrite the original failure, so never raise a cleanup/completeness error.
        state={'phase':self.replay_phase,'initialized':self.replay_initialized,
               'submitted':self.submitted,'filled_orders':self.completed_orders,
               'failure_type':self.replay_failure,'stopped_at':str(self.time)}
        if self.replay_initialized:
            state['expected_formations']=len(self.decisions)
            state['observations']=len(self.strategy_values)
            state['configured_end_date']=self.cfg['end_date']
            end_reached=str(self.time.date())>=self.cfg['end_date']
            state['formation_work_pending']=self._formation_work is not None
            incomplete=(self._formation_work is not None or not end_reached or self.submitted!=len(self.decisions) or self.pending is not None
                        or self.completed_orders==0 or len(self.strategy_values)<2 or self._identity_bridges.unresolved_held()
                        or (bool(self.strategy_values) and str(self.strategy_values[-1][0])!=self.cfg['end_date']) or not self._funding.complete)
        else:
            incomplete=True
        if incomplete or self.replay_failure is not None:
            self.debug('REPLAY_INCOMPLETE '+json.dumps(state,sort_keys=True))
            self.set_runtime_statistic('Replay status','INCOMPLETE — no valid performance results')
            return
        if self.transactions.get_open_orders():
            self.debug('REPLAY_INCOMPLETE: outstanding orders at termination')
            self.set_runtime_statistic('Replay status','INCOMPLETE — outstanding orders')
            return
        results={'strategy':summarize(self.strategy_values,self.rf_values,self.cfg,self.external_flows),
                 'SPY_total_return':summarize(self.benchmark_values,self.rf_values,self.cfg,self.external_flows)}
        self.set_runtime_statistic('Replay status','COMPLETE — retrospective proxy study')
        for label,metrics in results.items():
            for key in ['final_value','contributed_capital','investment_gain','total_return','CAGR','annualized_volatility','Sharpe','max_drawdown']:
                value=metrics[key]
                self.set_runtime_statistic(label+' '+key, 'undefined' if value is None else format(value,'.6g'))
        self.log('RETURN_BASIS: time-weighted returns exclude end-of-session deposits; use custom metrics, not unadjusted equity growth')
        results['valuation_audit']=dict(self.valuation_audit)
        results['identity_bridges']=list(self._identity_bridges.transfers)
        self.log('REPLAY_RESULTS '+json.dumps(results,sort_keys=True))
        self.log('REPLAY_COMPLETE: retrospective proxy study; HRC and thematic proxy selection tested; broad ETF ranking not implemented; historical classification and provider vintage require audit')
