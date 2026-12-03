"""Short native twelve-book accounting/rename probe; no screening."""
from AlgorithmImports import *
from datetime import date, timedelta
import json
import importlib
import math
from inspect import signature
from types import SimpleNamespace
from performance import summarize
import numpy as np
import pandas as pd

from strategy_config import CONFIG
from config_validation import validate_config
from fundamentals import MissingData
from execution import fee_amount, fresh_common_prices, target_quantities, trade_deltas, required_work_steps, valuation_prices, observe_market_data, mark_passive_benchmark, configure_equity_lot_size, validate_release_modules, IdentityBridgeController
from portfolio import allocate, validate_allocator_runtime
from selection_engine import HistoricalSelectionEngine
from experiment_config import EXPERIMENT,ABLATION,ALLOCATION_CAPTURE
from allocation_capture import AllocationCapture,validate_capture
from management import validate_experiment,session_close_history
from ablation import AblationController,validate_ablation


PROBE_CONFIG={'start_date':'2026-02-20','end_date':'2026-03-05','decision_dates':['2026-02-20'],'source_weight':0.20,'expected_sessions':10,'source_sid':'DV R735QTJ8XC9X','source_label':'DV','old_ticker':'ATGE','new_ticker':'CVSA','rename_date':'2026-02-24','prior_session':'2026-02-23'}
CONFIG={**CONFIG,'start_date':PROBE_CONFIG['start_date'],'end_date':PROBE_CONFIG['end_date'],'decision_dates':PROBE_CONFIG['decision_dates']}
RELEASE_ID = '2026-12-01-management1'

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
        validate_capture(ALLOCATION_CAPTURE)
        validate_experiment(EXPERIMENT)
        validate_ablation(ABLATION,EXPERIMENT)
        if not hasattr(AblationController,'signal_policy_contract') or AblationController.signal_policy_contract!='retain_previous_scale_v1':
            raise RuntimeError('Stale ablation.py: replace it with the matching missing-signal policy version')
        if not hasattr(AblationController,'allocation_capture_contract') or AblationController.allocation_capture_contract!='durable_insights_v1':
            raise RuntimeError('Stale ablation.py: missing durable allocation capture; replace it before running')
        self.cfg=validate_config(CONFIG)
        self.log('MANAGEMENT CONFIG SOURCE: experiment_config.py '+json.dumps({'common':EXPERIMENT,'ablation':ABLATION,'allocation_capture':ALLOCATION_CAPTURE},sort_keys=True))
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
        validate_release_modules(RELEASE_ID,[importlib.import_module(name) for name in ['execution', 'selection_engine', 'thematic', 'portfolio', 'ep_math', 'config_validation', 'performance', 'strategy_config', 'experiment_config', 'management', 'risk_math', 'shadow_ledger', 'ablation', 'allocation_capture']])
        self.log('REPLAY_RELEASE '+RELEASE_ID)
        if len(signature(summarize).parameters)!=3:
            raise RuntimeError('Stale performance.py for this variant; replace all release files together')
        validate_allocator_runtime(self.cfg)
        self.log('ALLOCATOR_RUNTIME_CHECK_COMPLETE: helper/config wiring only; no historical performance')
        self.log('REPLAY_SCOPE: native accounting and rename probe only')
        start=date.fromisoformat(self.cfg['start_date']);end=date.fromisoformat(self.cfg['end_date'])
        self.set_start_date(start.year,start.month,start.day)
        self.set_end_date(end.year,end.month,end.day)
        self.set_time_zone(self.cfg['time_zone'])
        self.settings.daily_precise_end_time=self.cfg['execution']['daily_precise_end_time']
        self.set_cash(self.cfg['initial_cash'])
        self.set_brokerage_model(BrokerageName.QUANT_CONNECT_BROKERAGE,AccountType.MARGIN)
        self.set_risk_free_interest_rate_model(InterestRateProvider())
        configure_equity_lot_size(SymbolPropertiesDatabase.from_data_folder(),SymbolProperties,
            Market.USA,SecurityType.EQUITY,self.cfg['execution']['quantity_step'])
        self.log('FRACTIONAL_RESEARCH: process-local US-equity lot override; native fractional brokerage support is not claimed; verify short fill probe first')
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
        self._research_last_stale_age=0.
        self.formation_date=None
        self.submitted=0
        self.completed_orders=0
        self.strategy_values=[]
        self.benchmark_values=[]
        self.rf_values=[]
        self.previous_benchmark=None
        self.benchmark_wealth=float(self.cfg['initial_cash'])
        self.benchmark_dividends=0.
        self.benchmark_idle_cash=float(self.cfg['initial_cash'])
        self.benchmark_purchase=None
        self.last_eod=None
        self._identity_bridges=IdentityBridgeController(self,self.cfg['identity_bridges'],
            lambda sid,label:Symbol(SecurityIdentifier.parse(sid),label),self._subscribe_continuation)
        self.set_portfolio_construction(NullPortfolioConstructionModel())
        self.set_execution(NullExecutionModel())
        self._allocation_capture=AllocationCapture(self,ALLOCATION_CAPTURE,Insight,InsightDirection.FLAT)
        parking=self.add_equity(EXPERIMENT['parking_ticker'],Resolution.HOUR,fill_forward=False,
            data_normalization_mode=DataNormalizationMode.RAW).symbol
        signals={}
        for ticker in EXPERIMENT['geometry_tickers']:
            signals[ticker]=self.add_equity(ticker,Resolution.HOUR,fill_forward=False,
                data_normalization_mode=DataNormalizationMode.RAW).symbol
        self._ablation=AblationController(self,ABLATION,EXPERIMENT,self._management_history,parking,signals)
        self.set_runtime_statistic('Ablation native control',ABLATION['native_control'])
        self.set_runtime_statistic('Research requested end',self.cfg['end_date'])
        if set(PROBE_CONFIG)!={'start_date','end_date','decision_dates','source_weight','expected_sessions','source_sid','source_label','old_ticker','new_ticker','rename_date','prior_session'}:raise ValueError('Unexpected native probe config keys')
        if not 0<PROBE_CONFIG['source_weight']<1:raise ValueError('Invalid native probe source weight')
        if self.cfg['identity_bridges']:raise RuntimeError('Native continuity probe requires no manual identity bridge')
        self._probe_seeded=False
        self._probe_source=self._subscribe_continuation(Symbol(SecurityIdentifier.parse(PROBE_CONFIG['source_sid']),PROBE_CONFIG['source_label']))
        self._probe_prior=None;self._probe_rename_events=0;self._probe_fresh_rename=False
        self._selection=SimpleNamespace(_advance_formation=lambda:None)
        self.log('NATIVE ABLATION PROBE ONLY; SOURCE: native_probe.py '+json.dumps(PROBE_CONFIG,sort_keys=True))

        self.replay_initialized=True
        self.replay_phase='waiting_for_first_universe'
        self.debug('REPLAY_INITIALIZED start='+self.cfg['start_date']+' end='+self.cfg['end_date'])

    def _capture_allocation(self,record):
        self._allocation_capture.save(record)

    def _end_close_matches(self,last):
        if last is None or self.time.date()<last:return False
        if self.time.date()==last:return self.time>=self._close_for_day()
        next_midnight=(pd.Timestamp(last)+pd.Timedelta(days=1)).to_pydatetime()
        next_open=self.securities[self.clock].exchange.hours.get_next_market_open(next_midnight,False)
        return pd.Timestamp(self.time)<pd.Timestamp(next_open)

    def _subscribe_continuation(self,symbol):
        return self.add_security(symbol,Resolution.HOUR,fill_forward=False,
            data_normalization_mode=DataNormalizationMode.RAW).symbol

    def _initialize_security(self,security):
        if security.type==SecurityType.EQUITY and abs(float(security.symbol_properties.lot_size)-self.cfg['execution']['quantity_step'])>1e-12:
            raise RuntimeError('Fractional lot override did not reach security '+str(security.symbol))
        security.set_leverage(1)
        security.set_fee_model(ReplayFee(self.cfg['execution']['fee_bps']))
        security.set_slippage_model(ConstantSlippageModel(self.cfg['execution']['slippage_bps']/10000))

    def _price_histories(self,symbols,start,cutoff,normalization):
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


    def _management_session_closes(self,symbol,dates,cutoff):
        return session_close_history(self,symbol,dates,cutoff,Resolution.HOUR,DataNormalizationMode.SCALED_RAW,TradeBar)

    def _management_history(self,symbols,observations,cutoff):
        # Explicit prior-session cutoff: even a close-time decision cannot consume
        # the current session in its estimator. No full-sample fits or back-labeling.
        days=math.ceil(observations*EXPERIMENT['history_calendar_multiplier'])+EXPERIMENT['history_extra_calendar_days']
        end=pd.Timestamp(cutoff);start=end-pd.Timedelta(days=days)
        requested={str(s.id):s for s in symbols}
        bridges=[]
        for item in self._identity_bridges.rules:
            rule=item['config']
            if item['new'] in symbols and str(cutoff)>=rule['effective_date']:
                requested[rule['from_sid']]=item['old']
                bridges.append(item)
        history=self._price_histories(requested,start,end,DataNormalizationMode.SCALED_RAW)
        out={}
        for s in symbols:
            sid=str(s.id)
            if sid not in history:
                # A continuation on its first session has no pre-cutoff bars yet.
                if any(s==b['new'] for b in bridges):out[s]=pd.Series(index=pd.DatetimeIndex([]),dtype=float)
                else:raise RuntimeError('No signal price history for '+sid+' before '+str(cutoff))
            else:out[s]=history[sid]
        for item in bridges:
            rule=item['config'];old_sid=rule['from_sid'];new=item['new'];boundary=pd.Timestamp(rule['effective_date'])
            if old_sid not in history:raise RuntimeError('No verified source history for rename risk splice')
            # Same-issuer one-for-one mapping is explicit in config. SCALED_RAW
            # supplies split-adjusted PRICE returns; dividend total-return timing
            # is accounted for in portfolio NAV, not claimed for this estimator.
            out[new]=pd.concat([history[old_sid].loc[lambda x:x.index<boundary],
                                out[new].loc[lambda x:x.index>=boundary]]).sort_index()
            if out[new].index.duplicated().any():raise RuntimeError('Overlapping rename signal history')
        return out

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
        if self.benchmark_idle_cash:
            self.benchmark_purchase=(self.benchmark_idle_cash,prices[self.market])
            self.benchmark_idle_cash=0.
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
                self._ablation.native_fill(event)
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
            self._probe_native_rename(data)
            self._identity_bridges.advance(data)
            transfers=self._identity_bridges.transfers
            while self._ablation.migrations_seen<len(transfers):
                record=transfers[self._ablation.migrations_seen]
                item=next(v for v in self._identity_bridges.rules if v['config']['from_sid']==record['from_sid'])
                self._ablation.migrate(item['old'],item['new'],self.time)
                self._ablation.migrations_seen+=1
            self._ablation.corporate_actions(data,SplitType.SPLIT_OCCURRED)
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
            if not self._probe_seeded:
                self.formation_date=self.time.date()
                w=PROBE_CONFIG['source_weight']
                self.pending=self._ablation.annual_targets({self._probe_source:w,self.market:1-w},self.formation_date,{self._probe_source:'Education test sleeve',self.market:'Broad market test sleeve'})
                past=self._management_history([self.market],2,self.formation_date)
                self.previous_benchmark=float(past[self.market].iloc[-1])
                self.next_formation=1
                self._probe_seeded=True
            self._selection._advance_formation()
            self._ablation.execute_pending(data)
            if self.pending is None or self._ablation.contexts[ABLATION['native_control']].pending is None:
                self._execute_pending(data)
            if self.time==self._close_for_day():
                self._record_session_close(data)
        except Exception as exc:
            self.replay_failure=type(exc).__name__
            self.set_runtime_statistic('Research failure',self.replay_failure+' '+str(exc))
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
        self._research_last_stale_age=max([mark['age_hours'] for mark in stale],default=0.)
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
        self.benchmark_wealth=mark_passive_benchmark(self.benchmark_wealth,self.previous_benchmark,
            close,self.benchmark_dividends,self.benchmark_idle_cash,self.benchmark_purchase)
        self.benchmark_purchase=None
        self.previous_benchmark=close;self.benchmark_dividends=0.
        self.last_eod=self.time.date()
        self.strategy_values.append((self.time.date(),marked_nav))
        self._expected_close_date=self._next_session_date(self.time.date())
        self.benchmark_values.append((self.time.date(),self.benchmark_wealth))
        self.rf_values.append(float(self.risk_free_interest_rate_model.get_interest_rate(self.time)))
        self._ablation.close(data,marked_nav,self.benchmark_wealth)
        if self.pending is not None and self.time.date()>self.formation_date:
            raise RuntimeError('Annual orders could not execute during the intended next trading session')
        if self.cfg['run_mode']=='preflight' and self.submitted==1:
            self.preflight_complete=True
            self.debug('REPLAY_PREFLIGHT_COMPLETE: first formation, execution and audited close recorded; no ten-year performance claim')
            self.quit()

    def on_end_of_algorithm(self):
        state={'phase':self.replay_phase,'failure':self.replay_failure,'annual_executions':self.submitted,
               'filled_orders':self.completed_orders,'stopped_at':str(self.time)}
        if not self.replay_initialized:
            self.set_runtime_statistic('Replay status','INCOMPLETE — initialization failed')
            self.debug('REPLAY_INCOMPLETE '+json.dumps(state,sort_keys=True));return
        last=self.strategy_values[-1][0] if self.strategy_values else None
        state.update(requested_end=self.cfg['end_date'],last_close=str(last),observations=len(self.strategy_values),
                     expected_annual_executions=sum(d<=last for d in self.decisions) if last is not None else 0,
                     pending_orders=self.pending is not None,formation_pending=self._formation_work is not None,
                     unresolved_identity=self._identity_bridges.unresolved_held(),platform_end=str(self.end_date.date()))
        checks={'no_failure':self.replay_failure is None,'no_formation':self._formation_work is None,
                'no_pending':self.pending is None,'annual_count':self.submitted==state['expected_annual_executions'],
                'orders_filled':self.completed_orders>0,'observations':len(self.strategy_values)>1,
                'session_boundary':self._end_close_matches(last),'no_open_orders':not self.transactions.get_open_orders(),
                'identity_resolved':not state['unresolved_identity'],
                'fresh_marks':self._research_last_stale_age<=self.cfg['execution']['final_max_mark_age_hours']}
        state['integrity_checks']=checks
        valid=all(checks.values())
        if not valid:self.set_runtime_statistic('Failed final checks',','.join(k for k,v in checks.items() if not v))
        if self.preflight_complete:status='PREFLIGHT COMPLETE — no requested-window claim'
        elif not valid:status='INCOMPLETE — failed integrity/completeness checks'
        elif str(last)<self.cfg['end_date']:status='PARTIAL WINDOW — requested end not reached'
        else:status='COMPLETE — requested research window'
        state['status']=status
        self.set_runtime_statistic('Replay status',status)
        self.set_runtime_statistic('Research last close',str(last))
        self.set_runtime_statistic('Research annual executions',str(self.submitted))
        self.set_runtime_statistic('Research failure',str(self.replay_failure))
        comparisons=self._ablation.finish(valid and not self.preflight_complete,status)
        if comparisons=={'valid':False} and not self.preflight_complete:
            valid=False;status='INCOMPLETE — failed integrity/completeness checks'
            state['status']=status;self.set_runtime_statistic('Replay status',status)
        if valid and not self.preflight_complete:
            metrics=summarize(self.benchmark_values,self.rf_values,self.cfg)
            for k in ['final_value','CAGR','annualized_volatility','Sharpe','max_drawdown']:
                v=metrics[k];self.set_runtime_statistic('SPY matched '+k,'undefined' if v is None else format(v,'.7g'))
        self.log('RESEARCH_END '+json.dumps(state,sort_keys=True))
        if (valid and 'annual_control' in comparisons and self._ablation.migrations_seen==0
                and self._probe_rename_events==1 and self._probe_fresh_rename
                and self._ablation.reconciliations==PROBE_CONFIG['expected_sessions']):
            self.set_runtime_statistic('Native ablation probe','PASS — all 12 books and native control reconciled')
        else:
            self.set_runtime_statistic('Native ablation probe','FAIL — inspect ablation status and diagnostics')

    def _probe_position_state(self):
        s=self._probe_source;holding=self.portfolio[s]
        native={'quantity':float(holding.quantity),'basis':float(holding.average_price),
                'cash':float(self.portfolio.cash),'fees':float(self.portfolio.total_fees)}
        virtual={}
        for name,book in self._ablation.books.items():
            if s not in book.positions:raise RuntimeError('Probe source missing in '+name)
            virtual[name]={'quantity':book.positions[s],'basis':book.basis[s],'cash':book.cash,'fees':book.fees}
        return {'native':native,**virtual}

    def _probe_native_rename(self,data):
        s=self._probe_source;day=str(self.time.date())
        if day==PROBE_CONFIG['prior_session'] and self.time==self._close_for_day():
            self._probe_prior=self._probe_position_state()
        for symbol,event in data.symbol_changed_events.items():
            if symbol!=s:continue
            if (str(symbol.id)!=PROBE_CONFIG['source_sid'] or day!=PROBE_CONFIG['rename_date']
                    or str(event.old_symbol)!=PROBE_CONFIG['old_ticker'] or str(event.new_symbol)!=PROBE_CONFIG['new_ticker']):
                raise RuntimeError('Unexpected native rename event in accounting probe')
            if self._probe_prior is None:raise RuntimeError('Missing pre-rename accounting snapshot')
            current=self._probe_position_state()
            for name,prior in self._probe_prior.items():
                for key in ['quantity','basis','cash','fees']:
                    tolerance=(self.cfg['execution']['quantity_step'] if key=='quantity' else ABLATION['cash_tolerance_usd'])
                    difference=abs(current[name][key]-prior[key])
                    if key=='basis':difference*=abs(prior['quantity'])
                    if difference>tolerance:
                        raise RuntimeError('Native rename changed '+name+' '+key)
            self._probe_rename_events+=1
            self.log('NATIVE_RENAME_VERIFIED '+json.dumps({'time':str(self.time),'sid':str(symbol.id),
                'old_ticker':str(event.old_symbol),'new_ticker':str(event.new_symbol),
                'accounts_checked':len(current),'shares_basis_cash_fees_unchanged':True},sort_keys=True))
        if day>=PROBE_CONFIG['rename_date'] and not self._probe_fresh_rename and s in data.bars:
            bar=data.bars[s]
            if bar.end_time!=self.time:return
            if (self._probe_rename_events!=1 or str(bar.symbol.id)!=PROBE_CONFIG['source_sid']
                    or str(bar.symbol.value)!=PROBE_CONFIG['new_ticker'] or bar.is_fill_forward
                    or not math.isfinite(float(bar.close)) or float(bar.close)<=0 or float(bar.volume)<=0):
                raise RuntimeError('No genuine expected CVSA bar on original SID after native rename')
            self._probe_fresh_rename=True
            self.log('NATIVE_RENAME_FRESH_BAR '+json.dumps({'time':str(self.time),'sid':str(bar.symbol.id),
                'ticker':str(bar.symbol.value),'close':float(bar.close),'volume':float(bar.volume)},sort_keys=True))
