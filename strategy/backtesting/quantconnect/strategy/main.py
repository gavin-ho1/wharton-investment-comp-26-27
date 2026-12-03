"""Annual historical stock selection + EP + joint Bates/Jorion cloud replay."""
from AlgorithmImports import *
from datetime import date, timedelta
from collections import Counter
import json
import math
from time import perf_counter
import numpy as np
import pandas as pd

from strategy_config import CONFIG
from config_validation import validate_config
from fundamentals import value, number, snapshot, cheap_screen, collect_statements, features, MissingData
from factor_math import screen_failures, rank
from execution import fee_amount, fresh_common_prices, target_quantities, trade_deltas, required_work_steps
from portfolio import allocate, validate_allocator_runtime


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
        if self.live_mode:
            raise RuntimeError('This project is a historical research replay only')
        self.cfg=validate_config(CONFIG)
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
        validate_allocator_runtime(self.cfg)
        self.log('ALLOCATOR_RUNTIME_CHECK_COMPLETE: helper/config wiring only; no historical performance')
        self.log('REPLAY_SCOPE: historical-universe stock ranks; no current reference membership filters; matched dated 12-month financial feeds; ETF/manual proxies; retrospective technology view; vendor classification/PIT limitations remain')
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
        self.add_universe(self._select)

        self.replay_initialized=True
        self.replay_phase='waiting_for_first_universe'
        self.debug('REPLAY_INITIALIZED start='+self.cfg['start_date']+' end='+self.cfg['end_date'])

    def _initialize_security(self,security):
        security.set_leverage(1)
        security.set_fee_model(ReplayFee(self.cfg['execution']['fee_bps']))
        security.set_slippage_model(ConstantSlippageModel(self.cfg['execution']['slippage_bps']/10000))

    def _price_histories(self,symbols,start,cutoff,normalization):
        history=self.history(list(symbols.values()),start.to_pydatetime(),cutoff.to_pydatetime(),Resolution.DAILY,
            fill_forward=False,data_normalization_mode=normalization)
        if history.empty or 'close' not in history:
            raise MissingData('no_price_history')
        out={}
        for name,symbol in symbols.items():
            try:
                series=history.loc[symbol,'close'].copy()
            except KeyError:
                continue
            if isinstance(series.index,pd.MultiIndex):
                series=series.droplevel(0)
            series.index=pd.to_datetime(series.index).tz_localize(None).normalize()
            series=series.loc[series.index<cutoff].sort_index()
            if (series.empty or series.index.duplicated().any() or (series<=0).any()
                    or not np.isfinite(series).all()):
                continue
            out[name]=series.astype(float)
        return out

    def _select(self,fundamentals):
        try:
            return self._select_at_date(fundamentals)
        except Exception as exc:
            self.replay_failure=type(exc).__name__
            self.debug('REPLAY_FAILURE phase='+self.replay_phase+' exception='+self.replay_failure)
            raise

    def _select_at_date(self,fundamentals):
        if self._universe_refresh is not None:
            selected=self._universe_refresh
            self._universe_refresh=None
            return selected
        if self._formation_work is not None:
            if self.time.date()!=self.formation_date:
                raise RuntimeError('Annual formation did not finish on its decision date')
            return Universe.UNCHANGED
        if self.next_formation>=len(self.decisions) or self.time.date()<self.decisions[self.next_formation]:
            return Universe.UNCHANGED
        if self.pending is not None:
            raise RuntimeError('Previous formation was not submitted')
        cutoff=pd.Timestamp(self.time.date())
        self.formation_date=self.time.date()
        self.replay_phase='freeze_decision_date_candidates'
        self.debug('FORMATION_START date='+str(cutoff.date()))
        a=self.cfg['allocation']
        start=cutoff-pd.DateOffset(years=max(a['sector_lookback_years'],a['holding_lookback_years']))
        counts=Counter();exchange_counts=Counter();candidates=[];symbols={}
        # No history requests in this universe callback. Freeze only primitives:
        # never retain Fundamental objects whose time provider advances later.
        for f in fundamentals:
            counts['universe']+=1
            if not f.has_fundamental_data:
                counts['no_fundamentals']+=1
                continue
            try:
                exchange=str(value(f,'CompanyReference.PrimaryExchangeID',None))
                exchange_counts[exchange]+=1
                if str(f.symbol.value) in self.cfg['pit_watch_symbols']:
                    counts['pit_watch_present']+=1
                    if exchange not in self.cfg['reference_exchange_codes']:
                        counts['pit_watch_reference_unusable']+=1
                # Membership comes from this historical daily universe. Today's exchange,
                # domicile and active/primary reference flags never gate this replay.
                counts['reference_fields_not_used_for_membership']+=1
                if not cheap_screen(f,self.cfg,cutoff):
                    counts['cheap_screen_failed']+=1
                    continue
                counts['cheap_screen_passed']+=1
                current=snapshot(f,self.cfg,cutoff)
                current['market_cap']=number(f,'MarketCap',None)
                for name in ['net_income','gross_profit','ebitda','cash','short_term_investments','tangible_book']:
                    if not np.isfinite(current[name]):
                        counts['optional_rank_input_missing:'+name]+=1
                company_raw=value(f,'CompanyReference.CompanyId',None)
                if company_raw is None or not str(company_raw).strip():
                    raise MissingData('company_or_sector_missing')
                company=str(company_raw)
                code=str(int(number(f,'AssetClassification.MorningstarSectorCode',None)))
                if not company or code not in self.cfg['sector_codes']:
                    raise MissingData('company_or_sector_missing')
                sid=str(f.symbol.id)
                candidates.append({'sid':sid,'current':current,'company':company,
                                   'sector':self.cfg['sector_codes'][code],'symbol':f.symbol})
                symbols[sid]=f.symbol
            except MissingData as exc:
                counts[str(exc)]+=1
        self.debug('FORMATION_EXCHANGE_CODES '+json.dumps(dict(exchange_counts),sort_keys=True))
        self.debug('FORMATION_PRECHECK '+json.dumps(dict(counts),sort_keys=True))
        if not candidates:
            self.debug('FORMATION_COVERAGE '+json.dumps(dict(counts),sort_keys=True))
            raise RuntimeError('No historical preliminary candidates; inspect coverage/mappings')
        work_minutes=self._work_minutes_before_deadline()
        needed=required_work_steps(len(candidates),self.cfg['runtime']['candidates_per_step'])
        if needed>work_minutes:
            raise RuntimeError('Insufficient same-day worker capacity: need '+str(needed)+' minute bars, have '+str(work_minutes))
        self._formation_work={'cutoff':cutoff,'start':start,'candidates':candidates,'symbols':symbols,
            'cursor':0,'rows':[],'prices':{},'counts':counts,'phase':'prices'}
        self._last_work_time=None
        self.replay_phase='queued_historical_screen'
        self.debug('FORMATION_QUEUED candidates='+str(len(candidates))+' cutoff='+str(cutoff.date()))
        return list(symbols.values())

    def _advance_formation(self):
        work=self._formation_work
        if work is None or self._last_work_time==self.time:
            return
        if self.time.date()!=self.formation_date:
            raise RuntimeError('Annual formation work spilled beyond its fixed decision date')
        deadline=self._close_for_day()-timedelta(minutes=self.cfg['execution']['formation_deadline_minutes_before_close'])
        if self.time>=deadline:
            raise RuntimeError('Annual formation unfinished before same-day calculation deadline')
        self._last_work_time=self.time
        started=perf_counter()
        try:
            if work['phase']=='prices':
                self._prepare_formation_prices(work)
            elif work['phase']=='candidates':
                n=self.cfg['runtime']['candidates_per_step']
                for _ in range(n):
                    if work['cursor']>=len(work['candidates']):
                        break
                    candidate=work['candidates'][work['cursor']]
                    self._process_candidate(work,candidate)
                    work['cursor']+=1
                cursor=work['cursor']
                if cursor%self.cfg['runtime']['progress_every_candidates']==0 or cursor==len(work['candidates']):
                    self.debug('FORMATION_PROGRESS processed='+str(cursor)+'/'+str(len(work['candidates']))+
                        ' passed='+str(len(work['rows']))+' step_seconds='+format(perf_counter()-started,'.2f')+
                        ' cutoff='+str(work['cutoff'].date()))
                if cursor==len(work['candidates']):
                    work['phase']='allocation'
            elif work['phase']=='allocation':
                self._finish_formation(work)
            else:
                raise RuntimeError('Unknown annual formation work phase')
        except Exception as exc:
            self.replay_failure=type(exc).__name__
            self.debug('REPLAY_FAILURE phase='+self.replay_phase+' exception='+self.replay_failure)
            raise

    def _prepare_formation_prices(self,work):
        self.replay_phase='bulk_price_history'
        symbols=dict(work['symbols'])
        symbols.update(self.proxy_symbols)
        work['prices']=self._price_histories(symbols,work['start'],work['cutoff'],DataNormalizationMode.SCALED_RAW)
        if any(t not in work['prices'] for t in self.cfg['proxies']):
            raise RuntimeError('Missing historical proxy prices')
        market=work['prices'][self.cfg['benchmark']]
        if len(market)<self.cfg['allocation']['min_observations']:
            raise RuntimeError('Insufficient benchmark warmup')
        work['market']=market
        if self.previous_benchmark is None:
            self.previous_benchmark=float(market.iloc[-1])
        work['rf']=float(self.risk_free_interest_rate_model.get_interest_rate(
            (work['cutoff']-pd.Timedelta(days=1)).to_pydatetime()))
        if not math.isfinite(work['rf']):
            raise RuntimeError('Historical risk-free model returned nonfinite rate')
        work['phase']='candidates'
        self.debug('FORMATION_PRICES_READY candidates='+str(len(work['candidates']))+
                   ' cutoff='+str(work['cutoff'].date()))

    def _process_candidate(self,work,candidate):
        self.replay_phase='historical_stock_screen'
        cutoff,market,counts=work['cutoff'],work['market'],work['counts']
        sid,symbol=candidate['sid'],candidate['symbol']
        try:
            if sid not in work['prices']:
                raise MissingData('no_price_history')
            price=work['prices'][sid]
            a=self.cfg['allocation']
            window=market.loc[market.index>=cutoff-pd.DateOffset(years=a['holding_lookback_years'])]
            if price.reindex(window.index).notna().mean()<a['min_history_fraction']:
                raise MissingData('insufficient_allocation_history')
            fh_start=cutoff-pd.DateOffset(years=self.cfg['fundamental_history_years'])
            hist=self.history[Fundamental](symbol,fh_start.to_pydatetime(),cutoff.to_pydatetime())
            annual,ttm=collect_statements(hist,self.cfg,cutoff)
            v=features(candidate['current'],annual,ttm,price,market,work['rf'],cutoff,self.cfg)
            eps_start=annual.tail(self.cfg['screen']['annual_years']+1).period_end.iloc[0]
            splits=self.history[Split](symbol,eps_start.to_pydatetime(),cutoff.to_pydatetime())
            if any(x.type==SplitType.SPLIT_OCCURRED and pd.Timestamp(x.end_time)<cutoff for x in splits):
                v['eps_cagr']=np.nan
                counts['EPS_omitted_split_window']+=1
            if self._record_screen_failures(v,counts):
                return
            work['rows'].append({'security_id':sid,'company_id':candidate['company'],
                                 'sector':candidate['sector'],**v})
            counts['rankable_candidates']+=1
        except MissingData as exc:
            counts[str(exc)]+=1
            if hasattr(exc,'coverage'):
                for reason,count in exc.coverage.items():
                    counts['history:'+reason]+=count

    def _record_screen_failures(self,features,counts):
        failures=screen_failures(features,self.cfg['screen'])
        if not failures:
            return False
        counts['full_screen_failed']+=1
        for reason in failures:
            name=reason.split(' must be strictly ')[0]
            kind='threshold' if np.isfinite(features[name]) else 'missing_or_nonfinite'
            counts['rule_failure:'+reason+' ['+kind+']']+=1
        return True

    def _select_ranked_holdings(self,ranked):
        requested=self.cfg['ranking']['top_n']
        selected=ranked.head(requested)
        if selected.empty:
            raise RuntimeError('No rankable historical companies after score coverage/share-class consolidation')
        policy=self.cfg['ranking']['selection_policy']
        if policy=='require_top_n' and len(selected)<requested:
            raise RuntimeError('Not enough distinct historical companies for strict top_n policy; see eligibility diagnostics')
        if policy not in {'up_to_top_n','require_top_n'}:
            raise RuntimeError('Unsupported holding-count policy')
        self.debug('FORMATION_ELIGIBILITY '+json.dumps({'policy':policy,'maximum_stocks':requested,
            'ranked_unique_companies':len(ranked),'selected_stocks':len(selected),
            'shortfall':max(requested-len(selected),0)},sort_keys=True))
        return selected

    def _finish_formation(self,work):
        self.replay_phase='ranking_screened_companies'
        for reason,count in sorted(work['counts'].items()):
            if reason.startswith('rule_failure:'):
                self.debug('FORMATION_RULE_FAILURE count='+str(count)+' '+reason.removeprefix('rule_failure:'))
        compact={reason:count for reason,count in work['counts'].items() if not reason.startswith('rule_failure:')}
        self.debug('FORMATION_COVERAGE '+json.dumps(compact,sort_keys=True))
        if not work['rows']:
            raise RuntimeError('No historical screen survivors; inspect coverage/mappings')
        ranked=rank(pd.DataFrame(work['rows']).set_index('security_id'),self.cfg)
        selected=self._select_ranked_holdings(ranked)
        labels=selected.sector.copy()
        panels={sid:work['prices'][sid] for sid in selected.index}
        symbols=dict(work['symbols'])
        for ticker,sector in self.cfg['proxies'].items():
            panels[ticker]=work['prices'][ticker]
            labels.loc[ticker]=sector
            symbols[ticker]=self.proxy_symbols[ticker]
        panel=pd.DataFrame(panels).reindex(work['market'].index)
        self.replay_phase='EP_and_joint_allocation'
        self.debug('FORMATION_ALLOCATION_START cutoff='+str(work['cutoff'].date()))
        weights,diagnostics=allocate(panel,labels,set(self.cfg['proxies']),work['market'],work['rf'],work['cutoff'],self.cfg)
        self.debug('FORMATION_ALLOCATION '+json.dumps(diagnostics,sort_keys=True))
        self.pending={symbols[name]:float(w) for name,w in weights.items()}
        self.replay_phase='waiting_for_order_submission'
        self.next_formation+=1
        self._universe_refresh=[symbols[sid] for sid in selected.index]
        self._formation_work=None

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

    def _execute_pending(self,data):
        if self.pending is None or self.time.date()<=self.formation_date:
            return
        self.replay_phase='next_session_hourly_execution'
        held={h.symbol:int(h.quantity) for h in self.portfolio.values() if h.invested}
        symbols=set(self.pending)|set(held)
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
                                  self.cfg['execution']['cash_buffer'])
        for symbol,quantity in trade_deltas(targets,held):
            ticket=self.market_order(symbol,quantity,asynchronous=False,
                tag='annual historical formation; next-session common hourly close')
            if ticket.status!=OrderStatus.FILLED:
                raise RuntimeError('Annual market order did not fully fill; stop before further purchases')
        if float(self.portfolio.cash)<-self.cfg['execution']['max_negative_cash']:
            raise RuntimeError('Annual execution exceeded available cash')
        self.pending=None
        self.submitted+=1
        self.replay_phase='holding_portfolio'
        self.debug('FORMATION_SUBMITTED count='+str(self.submitted))

    def on_order_event(self,event):
        if event.status in {OrderStatus.INVALID,OrderStatus.CANCELED}:
            raise RuntimeError('Order rejected/canceled; inspect cloud order log before using results')
        if event.status==OrderStatus.FILLED:
            self.completed_orders+=1
            if not self.transactions.get_open_orders() and float(self.portfolio.cash)<-self.cfg['execution']['max_negative_cash']:
                raise RuntimeError('Opening gap/costs exceeded cash buffer; replay is not an unlevered valid run')

    def on_data(self,data):
        try:
            if self.market in data.dividends:
                self.benchmark_dividends+=float(data.dividends[self.market].distribution)
            if self.clock not in data.bars:
                return
            self._advance_formation()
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
        prices=fresh_common_prices(data.bars,symbols,self.time)
        if prices is None:
            raise RuntimeError('Missing aligned session-close bars; stale NAV must not become performance')
        close=prices[self.market]
        self.benchmark_wealth*=(close+self.benchmark_dividends)/self.previous_benchmark
        self.previous_benchmark=close;self.benchmark_dividends=0.
        self.last_eod=self.time.date()
        self.strategy_values.append((self.time.date(),float(self.portfolio.total_portfolio_value)))
        self.benchmark_values.append((self.time.date(),self.benchmark_wealth))
        self.rf_values.append(float(self.risk_free_interest_rate_model.get_interest_rate(self.time)))
        if self.pending is not None and self.time.date()>self.formation_date:
            raise RuntimeError('Annual orders could not execute during the intended next trading session')
        if self.cfg['run_mode']=='preflight' and self.submitted==1:
            self.preflight_complete=True
            self.debug('REPLAY_PREFLIGHT_COMPLETE: first formation, execution and aligned close recorded; no ten-year performance claim')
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
                        or self.completed_orders==0 or len(self.strategy_values)<2)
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
        from performance import summarize
        results={'strategy':summarize(self.strategy_values,self.rf_values,self.cfg),
                 'SPY_total_return':summarize(self.benchmark_values,self.rf_values,self.cfg)}
        self.log('REPLAY_RESULTS '+json.dumps(results,sort_keys=True))
        self.log('REPLAY_COMPLETE: retrospective proxy study; ETF ranking/client selection skill not tested; historical classification and provider vintage require audit')
